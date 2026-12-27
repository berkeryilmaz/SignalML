"""
Canonical Artifact Registry Service for SignalML scientific reporting.

Enumerates every lineage-connected artifact (raw files, dataset NPZs, model weights,
feature matrices, clustering results, and exports), computes SHA-256 digests and
disk integrity status, and surfaces honest discrepancies without altering DB records.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.core.config import DATA_DIR, DATASETS_DIR, resolve_storage_path
from app.core.database import get_db_connection
from app.core.responses import sanitize_for_json
from app.services.reporting.identifiers import (
    REPORT_SCHEMA_VERSION,
    make_artifact_id,
    make_experiment_id,
    make_provenance_report_id,
    safe_json_loads,
    sha256_file,
    stage_label,
)

_FILE_BACKED_ARTIFACT_TYPES = frozenset(
    {"dataset", "model_weights", "feature_matrix", "clustering_result", "export"}
)


def _fetch_rows_by_id(conn: Any, table: str, ids: List[str]) -> Dict[str, Dict[str, Any]]:
    unique_ids = list(dict.fromkeys(str(i) for i in ids if i))
    if not unique_ids:
        return {}
    placeholders = ",".join("?" for _ in unique_ids)
    rows = conn.execute(
        f"SELECT * FROM {table} WHERE id IN ({placeholders})",
        tuple(unique_ids),
    ).fetchall()
    return {str(r["id"]): dict(r) for r in rows}


def _resolve_raw_file_path(orig_filename: str) -> Optional[Path]:
    raw = str(orig_filename or "").strip()
    if not raw:
        return None
    cand = Path(raw)
    if cand.is_absolute():
        return cand if cand.is_file() else None
    try:
        data_root = DATA_DIR.resolve()
        rel_cand = (data_root / raw).resolve()
        rel_cand.relative_to(data_root)
        if rel_cand.is_file():
            return rel_cand
    except (OSError, ValueError):
        return None
    return None


def _inspect_npz_array(path: Optional[Path], preferred_keys: Tuple[str, ...]) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "file_exists": False,
        "file_size_bytes": None,
        "sha256_checksum": None,
        "dtype": None,
        "array_shape": None,
        "unreadable": False,
        "load_error": None,
    }
    if not path:
        return info
    try:
        p = Path(path)
        if not p.exists() or not p.is_file():
            return info
        info["file_exists"] = True
        info["file_size_bytes"] = int(p.stat().st_size)
        info["sha256_checksum"] = sha256_file(p)
        with np.load(str(p), allow_pickle=False) as npz:
            arr_key = next((k for k in preferred_keys if k in npz.files), None)
            if arr_key is not None:
                arr = npz[arr_key]
                info["dtype"] = str(arr.dtype)
                info["array_shape"] = [int(x) for x in arr.shape]
    except Exception as exc:
        info["unreadable"] = True
        info["load_error"] = str(exc)
    return info


class ArtifactRegistryService:
    """Builds canonical, integrity-verified artifact registries from lineage subgraphs."""

    @staticmethod
    def resolve_dataset_path(drow: Dict[str, Any]) -> Optional[Path]:
        """Resolve a dataset NPZ path from DB file_path or DATASETS_DIR fallback."""
        fpath = resolve_storage_path(drow.get("file_path"))
        if fpath and fpath.exists() and fpath.is_file():
            return fpath
        ds_id = str(drow.get("id") or "").strip()
        proj_id = str(drow.get("project_id") or "").strip()
        if ds_id and proj_id:
            cand = DATASETS_DIR / proj_id / f"{ds_id}.npz"
            if cand.exists() and cand.is_file():
                return cand
        return None

    @staticmethod
    def inspect_dataset_npz(path: Optional[Path]) -> Dict[str, Any]:
        """Inspect a dataset NPZ archive for size, SHA-256, dtype, shape, and non-finite counts."""
        exists = False
        if path:
            try:
                p = Path(path)
                exists = p.exists() and p.is_file()
            except OSError:
                exists = False

        info: Dict[str, Any] = {
            "file_exists": exists,
            "file_size_bytes": int(Path(path).stat().st_size) if exists else None,
            "sha256_checksum": sha256_file(path) if exists else None,
            "dtype": None,
            "array_shape": None,
            "missing_values": {
                "nan_count": None,
                "inf_count": None,
                "total_elements": None,
                "missing_ratio": None,
            },
            "unreadable": False,
            "load_error": None,
        }
        if not exists or not path:
            return info
        try:
            with np.load(str(path), allow_pickle=False) as npz:
                arr_key = "data" if "data" in npz.files else ("X_seq" if "X_seq" in npz.files else None)
                if arr_key is not None:
                    arr = npz[arr_key]
                    info["dtype"] = str(arr.dtype)
                    info["array_shape"] = [int(x) for x in arr.shape]
                    total_el = int(arr.size)
                    if np.issubdtype(arr.dtype, np.floating):
                        nan_cnt = int(np.isnan(arr).sum())
                        inf_cnt = int(np.isinf(arr).sum())
                    else:
                        nan_cnt = 0
                        inf_cnt = 0
                    info["missing_values"] = {
                        "nan_count": nan_cnt,
                        "inf_count": inf_cnt,
                        "total_elements": total_el,
                        "missing_ratio": round((nan_cnt + inf_cnt) / total_el, 6) if total_el > 0 else 0.0,
                    }
        except Exception as exc:
            info["unreadable"] = True
            info["load_error"] = str(exc)
        return info

    @staticmethod
    def build_registry(
        lineage: Dict[str, Any],
        db_maps: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Build a canonical artifact registry for a lineage subgraph.

        If `db_maps` is supplied (dict with keys `datasets`, `models`, `training_runs`,
        `features`, `clusterings`, `exports`), those rows are reused without querying SQLite.
        """
        project_id = str(lineage.get("project_id") or "")
        target_node = lineage.get("target_node") or {}
        target_entity_type = str(target_node.get("entity_type") or lineage.get("entity_type") or "entity")
        target_entity_id = str(target_node.get("entity_id") or lineage.get("entity_id") or "")

        experiment_id = make_experiment_id(target_entity_type, target_entity_id)
        provenance_report_id = make_provenance_report_id(target_entity_type, target_entity_id)

        subgraph = lineage.get("subgraph") or {}
        sub_nodes: List[Dict[str, Any]] = list(subgraph.get("nodes") or [])
        sub_edges: List[Dict[str, Any]] = list(subgraph.get("edges") or [])

        ds_ids = [str(n["entity_id"]) for n in sub_nodes if n.get("entity_type") == "dataset" and n.get("entity_id")]
        model_ids = [str(n["entity_id"]) for n in sub_nodes if n.get("entity_type") == "model" and n.get("entity_id")]
        run_ids = [str(n["entity_id"]) for n in sub_nodes if n.get("entity_type") == "training_run" and n.get("entity_id")]
        feat_ids = [str(n["entity_id"]) for n in sub_nodes if n.get("entity_type") == "feature" and n.get("entity_id")]
        clust_ids = [str(n["entity_id"]) for n in sub_nodes if n.get("entity_type") == "clustering" and n.get("entity_id")]
        export_ids = [str(n["entity_id"]) for n in sub_nodes if n.get("entity_type") == "export" and n.get("entity_id")]

        if db_maps is None:
            with get_db_connection() as conn:
                ds_map = _fetch_rows_by_id(conn, "datasets", ds_ids)
                model_map = _fetch_rows_by_id(conn, "models", model_ids)
                run_map = _fetch_rows_by_id(conn, "training_runs", run_ids)
                feat_map = _fetch_rows_by_id(conn, "features", feat_ids)
                clust_map = _fetch_rows_by_id(conn, "clusterings", clust_ids)
                export_map = _fetch_rows_by_id(conn, "exports", export_ids)
        else:
            ds_map = dict(db_maps.get("datasets") or {})
            model_map = dict(db_maps.get("models") or {})
            run_map = dict(db_maps.get("training_runs") or {})
            feat_map = dict(db_maps.get("features") or {})
            clust_map = dict(db_maps.get("clusterings") or {})
            export_map = dict(db_maps.get("exports") or {})

        # Precompute edge relationships and canonical artifact IDs so parent links resolve
        # even if a subgraph lists a downstream node before an upstream dependency.
        parent_ds_by_child: Dict[str, str] = {}
        raw_file_node_by_ds: Dict[str, str] = {}
        source_feat_by_ds: Dict[str, str] = {}
        for edge in sub_edges:
            src = str(edge.get("source") or "")
            tgt = str(edge.get("target") or "")
            if src.startswith("dataset:") and tgt.startswith("dataset:"):
                parent_ds_by_child[tgt.split(":", 1)[1]] = src.split(":", 1)[1]
            elif src.startswith("raw_file:") and tgt.startswith("dataset:"):
                raw_file_node_by_ds[tgt.split(":", 1)[1]] = src
            elif src.startswith("feature:") and tgt.startswith("dataset:"):
                source_feat_by_ds[tgt.split(":", 1)[1]] = src.split(":", 1)[1]

        train_ds_by_model: Dict[str, str] = {}
        for run_id in run_ids:
            rrow = run_map.get(run_id)
            if not rrow:
                continue
            mid = str(rrow.get("model_id") or "").strip()
            did = str(rrow.get("dataset_id") or "").strip()
            if mid and did:
                train_ds_by_model[mid] = did

        raw_file_art_by_node_id: Dict[str, str] = {}
        ds_art_by_id: Dict[str, str] = {}
        model_art_by_id: Dict[str, str] = {}
        feat_art_by_id: Dict[str, str] = {}
        clust_art_by_id: Dict[str, str] = {}
        for node in sub_nodes:
            et = str(node.get("entity_type") or "")
            eid = str(node.get("entity_id") or "")
            nid = str(node.get("id") or "")
            if not eid:
                continue
            if et == "raw_file":
                rf_key = nid.split(":", 1)[1] if nid.startswith("raw_file:") else eid
                raw_file_art_by_node_id[nid] = make_artifact_id("raw_file", rf_key)
            elif et == "dataset" and eid in ds_map:
                ds_art_by_id[eid] = make_artifact_id("dataset", eid)
            elif et == "model" and eid in model_map:
                model_art_by_id[eid] = make_artifact_id("model_weights", eid)
            elif et == "feature" and eid in feat_map:
                feat_art_by_id[eid] = make_artifact_id("feature_matrix", eid)
            elif et == "clustering" and eid in clust_map:
                clust_art_by_id[eid] = make_artifact_id("clustering_result", eid)

        artifacts: List[Dict[str, Any]] = []
        discrepancies: List[Dict[str, Any]] = []
        dataset_inspections: Dict[str, Dict[str, Any]] = {}
        seen_artifact_keys: set = set()

        def _add_missing_discrepancy(artifact_id: str, artifact_type: str, file_path: str) -> None:
            discrepancies.append({
                "severity": "error",
                "code": "artifact_missing_on_disk",
                "artifact_id": artifact_id,
                "message_en": (
                    f"{artifact_type} artifact '{artifact_id}' references '{file_path}', "
                    "which was not found on disk."
                ),
                "message_tr": (
                    f"{artifact_type} artefaktı '{artifact_id}' için kayıtlı '{file_path}' "
                    "dosyası diskte bulunamadı."
                ),
            })

        for node in sub_nodes:
            et = str(node.get("entity_type") or "")
            eid = str(node.get("entity_id") or "")
            nid = str(node.get("id") or "")
            if not eid or (et, eid) in seen_artifact_keys:
                continue

            if et == "raw_file":
                seen_artifact_keys.add((et, eid))
                rf_key = nid.split(":", 1)[1] if nid.startswith("raw_file:") else eid
                art_id = raw_file_art_by_node_id.get(nid) or make_artifact_id("raw_file", rf_key)
                resolved_raw = _resolve_raw_file_path(eid)
                params = node.get("params") if isinstance(node.get("params"), dict) else {}
                fmt = str(params.get("file_format") or Path(eid).suffix.lstrip(".") or "raw").lower()
                if resolved_raw is not None:
                    raw_sha = sha256_file(resolved_raw)
                    try:
                        raw_size: Optional[int] = int(resolved_raw.stat().st_size)
                    except OSError:
                        raw_size = None
                    raw_status = "verified" if raw_sha else "unreadable"
                    raw_exists = True
                    raw_path_out: Optional[str] = str(resolved_raw)
                    raw_notes = "Resolved source file on disk." if raw_sha else "Source file exists on disk but could not be hashed."
                else:
                    raw_sha = None
                    raw_size = None
                    raw_status = "metadata_only"
                    raw_exists = False
                    raw_path_out = eid
                    raw_notes = "Original source file reference (metadata only; file not resolved on disk)."

                artifacts.append({
                    "artifact_id": art_id,
                    "artifact_name": str(node.get("label") or Path(eid).name or eid),
                    "artifact_type": "raw_file",
                    "source_id": eid,
                    "parent_artifact_id": None,
                    "entity_type": "raw_file",
                    "entity_id": eid,
                    "dataset_id": None,
                    "model_id": None,
                    "experiment_id": experiment_id,
                    "shape": None,
                    "data_type": fmt,
                    "file_path": raw_path_out,
                    "file_exists": raw_exists,
                    "file_size_bytes": raw_size,
                    "sha256": raw_sha,
                    "integrity_status": raw_status,
                    "created_at": node.get("created_at"),
                    "notes": raw_notes,
                })

            elif et == "dataset" and eid in ds_map:
                seen_artifact_keys.add((et, eid))
                drow = ds_map[eid]
                dmeta = safe_json_loads(drow.get("metadata_json"), {})
                art_id = ds_art_by_id[eid]
                npz_path = ArtifactRegistryService.resolve_dataset_path(drow)
                npz_info = ArtifactRegistryService.inspect_dataset_npz(npz_path)
                dataset_inspections[eid] = npz_info

                sfid = source_feat_by_ds.get(eid) or str(
                    dmeta.get("source_feature_id") or dmeta.get("feature_id") or ""
                ).strip() or None
                parent_ds_id = parent_ds_by_child.get(eid)
                rf_nid = raw_file_node_by_ds.get(eid)

                if sfid and sfid in feat_art_by_id:
                    parent_art_id: Optional[str] = feat_art_by_id[sfid]
                    source_id: Optional[str] = sfid
                elif parent_ds_id and parent_ds_id in ds_art_by_id:
                    parent_art_id = ds_art_by_id[parent_ds_id]
                    source_id = parent_ds_id
                elif rf_nid and rf_nid in raw_file_art_by_node_id:
                    parent_art_id = raw_file_art_by_node_id[rf_nid]
                    source_id = str(dmeta.get("original_filename") or rf_nid)
                else:
                    parent_art_id = None
                    source_id = str(dmeta.get("original_filename") or "").strip() or None

                db_row_count = int(drow.get("row_count") or 0)
                db_col_count = int(drow.get("col_count") or 0)
                arr_shape = npz_info.get("array_shape")
                if isinstance(arr_shape, list) and arr_shape:
                    shape_val: Any = arr_shape
                elif db_row_count > 0 and db_col_count > 0:
                    shape_val = [db_row_count, db_col_count]
                elif db_row_count > 0:
                    shape_val = [db_row_count]
                else:
                    shape_val = None

                raw_fpath = str(drow.get("file_path") or "").strip() or None
                file_exists = bool(npz_info.get("file_exists"))
                sha_val = npz_info.get("sha256_checksum")
                if file_exists:
                    integrity_status = "unreadable" if (npz_info.get("unreadable") or not sha_val) else "verified"
                elif raw_fpath:
                    integrity_status = "missing_on_disk"
                else:
                    integrity_status = "metadata_only"

                notes_parts = [stage_label(str(node.get("node_kind") or "raw_dataset"), "en")]
                if raw_fpath and not file_exists:
                    _add_missing_discrepancy(art_id, "dataset", raw_fpath)
                    notes_parts.append("NPZ file missing on disk")
                elif npz_info.get("unreadable"):
                    notes_parts.append(f"Unreadable NPZ: {npz_info.get('load_error') or 'load failed'}")

                if isinstance(arr_shape, list) and arr_shape and db_row_count > 0 and int(arr_shape[0]) != db_row_count:
                    discrepancies.append({
                        "severity": "warning",
                        "code": "dataset_row_count_mismatch",
                        "artifact_id": art_id,
                        "message_en": (
                            f"Dataset '{drow.get('name') or eid}' DB row_count ({db_row_count}) "
                            f"differs from NPZ array_shape[0] ({int(arr_shape[0])})."
                        ),
                        "message_tr": (
                            f"Veri seti '{drow.get('name') or eid}' DB row_count ({db_row_count}) "
                            f"değeri NPZ array_shape[0] ({int(arr_shape[0])}) ile uyuşmuyor."
                        ),
                    })
                    notes_parts.append(f"DB rows={db_row_count} vs NPZ rows={int(arr_shape[0])}")

                mv = npz_info.get("missing_values") or {}
                nan_cnt = int(mv.get("nan_count") or 0)
                inf_cnt = int(mv.get("inf_count") or 0)
                if nan_cnt > 0 or inf_cnt > 0:
                    discrepancies.append({
                        "severity": "warning",
                        "code": "dataset_non_finite_values",
                        "artifact_id": art_id,
                        "message_en": (
                            f"Dataset '{drow.get('name') or eid}' contains non-finite values "
                            f"(NaN={nan_cnt}, Inf={inf_cnt})."
                        ),
                        "message_tr": (
                            f"Veri seti '{drow.get('name') or eid}' sonlu olmayan değerler içeriyor "
                            f"(NaN={nan_cnt}, Inf={inf_cnt})."
                        ),
                    })
                    notes_parts.append(f"Non-finite values: NaN={nan_cnt}, Inf={inf_cnt}")

                artifacts.append({
                    "artifact_id": art_id,
                    "artifact_name": str(drow.get("name") or node.get("label") or eid),
                    "artifact_type": "dataset",
                    "source_id": source_id,
                    "parent_artifact_id": parent_art_id,
                    "entity_type": "dataset",
                    "entity_id": eid,
                    "dataset_id": eid,
                    "model_id": None,
                    "experiment_id": experiment_id,
                    "shape": shape_val,
                    "data_type": npz_info.get("dtype") or str(drow.get("file_format") or "npz"),
                    "file_path": str(npz_path) if npz_path is not None else raw_fpath,
                    "file_exists": file_exists,
                    "file_size_bytes": npz_info.get("file_size_bytes"),
                    "sha256": sha_val,
                    "integrity_status": integrity_status,
                    "created_at": drow.get("created_at") or node.get("created_at"),
                    "notes": "; ".join(notes_parts),
                })

            elif et == "model" and eid in model_map:
                seen_artifact_keys.add((et, eid))
                mrow = model_map[eid]
                art_id = model_art_by_id[eid]
                train_ds_id = train_ds_by_model.get(eid)
                raw_wpath = str(mrow.get("weights_path") or "").strip() or None
                wpath = resolve_storage_path(raw_wpath) if raw_wpath else None
                file_exists = bool(wpath and wpath.exists() and wpath.is_file())
                file_size_bytes: Optional[int] = None
                sha_val: Optional[str] = None
                if file_exists and wpath is not None:
                    try:
                        file_size_bytes = int(wpath.stat().st_size)
                    except OSError:
                        file_size_bytes = None
                    sha_val = sha256_file(wpath)
                    integrity_status = "verified" if sha_val else "unreadable"
                elif raw_wpath:
                    integrity_status = "missing_on_disk"
                else:
                    integrity_status = "metadata_only"

                total_params = int(mrow.get("trainable_params") or 0) + int(mrow.get("non_trainable_params") or 0)
                notes_parts = [f"task_type={mrow.get('task_type') or 'unknown'}"]
                if total_params > 0:
                    notes_parts.append(f"params={total_params:,}")
                if raw_wpath and not file_exists:
                    _add_missing_discrepancy(art_id, "model_weights", raw_wpath)
                    notes_parts.append("Weights file missing on disk")
                elif not raw_wpath:
                    notes_parts.append("No weights_path recorded")
                elif not sha_val:
                    notes_parts.append("Weights file exists but could not be hashed")

                artifacts.append({
                    "artifact_id": art_id,
                    "artifact_name": f"{mrow.get('name') or eid} weights",
                    "artifact_type": "model_weights",
                    "source_id": train_ds_id,
                    "parent_artifact_id": ds_art_by_id.get(train_ds_id) if train_ds_id else None,
                    "entity_type": "model",
                    "entity_id": eid,
                    "dataset_id": train_ds_id,
                    "model_id": eid,
                    "experiment_id": experiment_id,
                    "shape": None,
                    "data_type": "keras",
                    "file_path": str(wpath) if (file_exists and wpath is not None) else raw_wpath,
                    "file_exists": file_exists,
                    "file_size_bytes": file_size_bytes,
                    "sha256": sha_val,
                    "integrity_status": integrity_status,
                    "created_at": mrow.get("updated_at") or mrow.get("created_at") or node.get("created_at"),
                    "notes": "; ".join(notes_parts),
                })

            elif et == "feature" and eid in feat_map:
                seen_artifact_keys.add((et, eid))
                frow = feat_map[eid]
                art_id = feat_art_by_id[eid]
                mid = str(frow.get("model_id") or "").strip() or None
                did = str(frow.get("dataset_id") or "").strip() or None
                raw_fpath = str(frow.get("file_path") or "").strip() or None
                fpath = resolve_storage_path(raw_fpath) if raw_fpath else None
                npz_info = _inspect_npz_array(fpath, ("features", "data"))
                file_exists = bool(npz_info["file_exists"])
                sha_val = npz_info["sha256_checksum"]
                if file_exists:
                    integrity_status = "unreadable" if (npz_info["unreadable"] or not sha_val) else "verified"
                elif raw_fpath:
                    integrity_status = "missing_on_disk"
                else:
                    integrity_status = "metadata_only"

                shape_json = safe_json_loads(frow.get("shape_json"), [])
                sample_cnt = int(frow.get("sample_count") or 0)
                feat_dim = int(frow.get("feature_dim") or 0)
                if isinstance(npz_info["array_shape"], list) and npz_info["array_shape"]:
                    shape_val = npz_info["array_shape"]
                elif isinstance(shape_json, list) and shape_json:
                    shape_val = shape_json
                elif sample_cnt > 0 and feat_dim > 0:
                    shape_val = [sample_cnt, feat_dim]
                else:
                    shape_val = None

                if mid and mid in model_art_by_id:
                    parent_art_id = model_art_by_id[mid]
                    source_id = mid
                elif did and did in ds_art_by_id:
                    parent_art_id = ds_art_by_id[did]
                    source_id = did
                else:
                    parent_art_id = None
                    source_id = mid or did

                notes_parts = []
                if frow.get("layer_id"):
                    notes_parts.append(f"layer_id={frow['layer_id']}")
                if npz_info.get("dtype"):
                    notes_parts.append(f"dtype={npz_info['dtype']}")
                if raw_fpath and not file_exists:
                    _add_missing_discrepancy(art_id, "feature_matrix", raw_fpath)
                    notes_parts.append("Feature NPZ missing on disk")
                elif npz_info.get("unreadable"):
                    notes_parts.append(f"Unreadable NPZ: {npz_info.get('load_error') or 'load failed'}")

                artifacts.append({
                    "artifact_id": art_id,
                    "artifact_name": str(node.get("label") or f"Features ({frow.get('layer_id') or eid[:8]})"),
                    "artifact_type": "feature_matrix",
                    "source_id": source_id,
                    "parent_artifact_id": parent_art_id,
                    "entity_type": "feature",
                    "entity_id": eid,
                    "dataset_id": did,
                    "model_id": mid,
                    "experiment_id": experiment_id,
                    "shape": shape_val,
                    "data_type": "npz",
                    "file_path": str(fpath) if (file_exists and fpath is not None) else raw_fpath,
                    "file_exists": file_exists,
                    "file_size_bytes": npz_info["file_size_bytes"],
                    "sha256": sha_val,
                    "integrity_status": integrity_status,
                    "created_at": frow.get("created_at") or node.get("created_at"),
                    "notes": "; ".join(notes_parts),
                })

            elif et == "clustering" and eid in clust_map:
                seen_artifact_keys.add((et, eid))
                crow = clust_map[eid]
                art_id = clust_art_by_id[eid]
                params = safe_json_loads(crow.get("params_json"), {})
                metrics = safe_json_loads(crow.get("metrics_json"), {})
                src_type = str(crow.get("source_type") or "").strip().lower()
                src_id = str(crow.get("source_id") or "").strip() or None
                parent_cid = str(crow.get("parent_clustering_id") or "").strip() or None

                if parent_cid and parent_cid in clust_art_by_id:
                    parent_art_id = clust_art_by_id[parent_cid]
                    source_id = parent_cid
                elif src_type in ("features", "feature") and src_id and src_id in feat_art_by_id:
                    parent_art_id = feat_art_by_id[src_id]
                    source_id = src_id
                elif src_type in ("dataset", "processed") and src_id and src_id in ds_art_by_id:
                    parent_art_id = ds_art_by_id[src_id]
                    source_id = src_id
                else:
                    parent_art_id = None
                    source_id = parent_cid or src_id

                if src_type in ("dataset", "processed"):
                    clust_ds_id: Optional[str] = src_id
                    clust_model_id: Optional[str] = str(params.get("model_id") or "").strip() or None
                elif src_type in ("features", "feature") and src_id and src_id in feat_map:
                    src_feat = feat_map[src_id]
                    clust_ds_id = str(src_feat.get("dataset_id") or "").strip() or None
                    clust_model_id = str(src_feat.get("model_id") or params.get("model_id") or "").strip() or None
                else:
                    clust_ds_id = None
                    clust_model_id = str(params.get("model_id") or "").strip() or None

                raw_rpath = str(crow.get("result_path") or "").strip() or None
                rpath = resolve_storage_path(raw_rpath) if raw_rpath else None
                npz_info = _inspect_npz_array(rpath, ("cluster_labels", "labels"))
                file_exists = bool(npz_info["file_exists"])
                sha_val = npz_info["sha256_checksum"]
                if file_exists:
                    integrity_status = "unreadable" if (npz_info["unreadable"] or not sha_val) else "verified"
                elif raw_rpath:
                    integrity_status = "missing_on_disk"
                else:
                    integrity_status = "metadata_only"

                n_samples = metrics.get("num_samples")
                if n_samples is None:
                    n_samples = metrics.get("n_samples")
                if isinstance(npz_info["array_shape"], list) and npz_info["array_shape"]:
                    shape_val = npz_info["array_shape"]
                elif isinstance(n_samples, (int, float)) and int(n_samples) > 0:
                    shape_val = [int(n_samples)]
                else:
                    shape_val = None

                notes_parts = [
                    f"algorithm={crow.get('algorithm') or 'unknown'}",
                    f"run_kind={crow.get('run_kind') or 'standard'}",
                ]
                if npz_info.get("dtype"):
                    notes_parts.append(f"dtype={npz_info['dtype']}")
                if raw_rpath and not file_exists:
                    _add_missing_discrepancy(art_id, "clustering_result", raw_rpath)
                    notes_parts.append("Clustering NPZ missing on disk")
                elif npz_info.get("unreadable"):
                    notes_parts.append(f"Unreadable NPZ: {npz_info.get('load_error') or 'load failed'}")

                artifacts.append({
                    "artifact_id": art_id,
                    "artifact_name": str(node.get("label") or f"{crow.get('algorithm') or 'clustering'} ({eid[:8]})"),
                    "artifact_type": "clustering_result",
                    "source_id": source_id,
                    "parent_artifact_id": parent_art_id,
                    "entity_type": "clustering",
                    "entity_id": eid,
                    "dataset_id": clust_ds_id,
                    "model_id": clust_model_id,
                    "experiment_id": experiment_id,
                    "shape": shape_val,
                    "data_type": "npz",
                    "file_path": str(rpath) if (file_exists and rpath is not None) else raw_rpath,
                    "file_exists": file_exists,
                    "file_size_bytes": npz_info["file_size_bytes"],
                    "sha256": sha_val,
                    "integrity_status": integrity_status,
                    "created_at": crow.get("created_at") or node.get("created_at"),
                    "notes": "; ".join(notes_parts),
                })

            elif et == "export" and eid in export_map:
                seen_artifact_keys.add((et, eid))
                erow = export_map[eid]
                art_id = make_artifact_id("export", eid)
                raw_epath = str(erow.get("file_path") or "").strip() or None
                epath = resolve_storage_path(raw_epath) if raw_epath else None
                file_exists = bool(epath and epath.exists() and epath.is_file())
                file_size_bytes = None
                sha_val = None
                if file_exists and epath is not None:
                    try:
                        file_size_bytes = int(epath.stat().st_size)
                    except OSError:
                        file_size_bytes = None
                    sha_val = sha256_file(epath)
                    integrity_status = "verified" if sha_val else "unreadable"
                elif raw_epath:
                    integrity_status = "missing_on_disk"
                else:
                    integrity_status = "metadata_only"

                notes_parts = [f"export_type={erow.get('export_type') or 'unknown'}"]
                if raw_epath and not file_exists:
                    _add_missing_discrepancy(art_id, "export", raw_epath)
                    notes_parts.append("Export file missing on disk")

                artifacts.append({
                    "artifact_id": art_id,
                    "artifact_name": str(erow.get("name") or node.get("label") or eid),
                    "artifact_type": "export",
                    "source_id": None,
                    "parent_artifact_id": None,
                    "entity_type": "export",
                    "entity_id": eid,
                    "dataset_id": None,
                    "model_id": None,
                    "experiment_id": experiment_id,
                    "shape": None,
                    "data_type": str(Path(raw_epath).suffix.lstrip(".") or erow.get("export_type") or "file").lower()
                    if raw_epath
                    else str(erow.get("export_type") or "file").lower(),
                    "file_path": str(epath) if (file_exists and epath is not None) else raw_epath,
                    "file_exists": file_exists,
                    "file_size_bytes": file_size_bytes,
                    "sha256": sha_val,
                    "integrity_status": integrity_status,
                    "created_at": erow.get("created_at") or node.get("created_at"),
                    "notes": "; ".join(notes_parts),
                })

        file_backed = [
            a
            for a in artifacts
            if a["artifact_type"] in _FILE_BACKED_ARTIFACT_TYPES
            and a["integrity_status"] in ("verified", "missing_on_disk", "unreadable")
        ]
        verified_files = sum(1 for a in file_backed if a["integrity_status"] == "verified")
        missing_files = sum(1 for a in file_backed if a["integrity_status"] == "missing_on_disk")
        checksum_coverage_ratio = round(verified_files / max(1, len(file_backed)), 6)

        summary = {
            "total_artifacts": len(artifacts),
            "file_backed_artifacts": len(file_backed),
            "verified_files": verified_files,
            "missing_files": missing_files,
            "checksum_coverage_ratio": checksum_coverage_ratio,
        }

        return sanitize_for_json({
            "schema_version": REPORT_SCHEMA_VERSION,
            "project_id": project_id,
            "experiment_id": experiment_id,
            "provenance_report_id": provenance_report_id,
            "summary": summary,
            "artifacts": artifacts,
            "discrepancies": discrepancies,
            "dataset_inspections": dataset_inspections,
        })
