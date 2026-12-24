"""
Computational Methods & Provenance Report Service (Schema v2.0).

Builds deterministic, publication-grade data provenance reports documenting:
  - Dataset provenance, revisions, schema metadata, and missingness audits
  - Dataset derivation lineage chains (parent -> child)
  - Chronological pipeline processing history (with concise ML cross-references)
  - Deterministic transformation parameters (excluding model architectures and
    training epoch histories/metrics, which belong in ML Experiment Records)
  - Canonical upstream provenance DAG summary
  - Full artifact registry and file-level SHA-256 integrity audit
  - Explicit discrepancy reporting and formal reproducibility statement

Strict scientific separation:
  Model layer-by-layer architectures, training configurations, epoch histories,
  and evaluation metrics are intentionally excluded from this report and
  cross-referenced via the companion ML Experiment Record (`EXP-...`).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

from app.core.database import get_db_connection
from app.core.responses import sanitize_for_json
from app.services.reporting.artifact_registry import ArtifactRegistryService
from app.services.reporting.identifiers import (
    REPORT_SCHEMA_VERSION,
    format_md_cell,
    format_scalar,
    format_size_bytes,
    make_artifact_id,
    make_experiment_id,
    make_provenance_report_id,
    normalize_lang,
    safe_json_loads,
    stage_label,
    utc_now_iso,
)


PROVENANCE_REPORT_TYPE = "computational_methods_provenance"

PROVENANCE_SECTION_KEYS: Tuple[str, ...] = (
    "report_identification",
    "executive_summary",
    "dataset_provenance",
    "dataset_lineage",
    "processing_history",
    "transformation_parameters",
    "provenance_lineage_graph",
    "artifact_registry",
    "data_integrity_and_checksums",
    "reproducibility_statement",
)

PROVENANCE_SECTION_TITLES: Dict[str, Dict[str, str]] = {
    "en": {
        "report_identification": "1. Report Identification",
        "executive_summary": "2. Executive Summary",
        "dataset_provenance": "3. Dataset Provenance",
        "dataset_lineage": "4. Dataset Lineage",
        "processing_history": "5. Processing History",
        "transformation_parameters": "6. Transformation Parameters",
        "provenance_lineage_graph": "7. Provenance Lineage Graph (DAG)",
        "artifact_registry": "8. Artifact Registry",
        "data_integrity_and_checksums": "9. Data Integrity & Checksums",
        "reproducibility_statement": "10. Reproducibility Statement",
    },
    "tr": {
        "report_identification": "1. Rapor Kimliği (Report Identification)",
        "executive_summary": "2. Yönetici Özeti (Executive Summary)",
        "dataset_provenance": "3. Veri Seti Kökeni (Dataset Provenance)",
        "dataset_lineage": "4. Veri Seti Soy Ağacı (Dataset Lineage)",
        "processing_history": "5. İşlem Geçmişi (Processing History)",
        "transformation_parameters": "6. Dönüşüm Parametreleri (Transformation Parameters)",
        "provenance_lineage_graph": "7. Köken Akış Diyagramı (Provenance DAG)",
        "artifact_registry": "8. Artefakt Kayıt Defteri (Artifact Registry)",
        "data_integrity_and_checksums": "9. Veri Bütünlüğü ve Doğrulama Özetleri (Data Integrity & Checksums)",
        "reproducibility_statement": "10. Tekrarlanabilirlik Beyanı (Reproducibility Statement)",
    },
}

_DATASET_NODE_KINDS = frozenset({
    "raw_dataset",
    "signal_processing",
    "split",
    "balance",
    "shuffle",
    "workflow_dataset",
    "feature_dataset",
})

_TRANSFORMATION_NODE_KINDS = frozenset({
    "signal_processing",
    "split",
    "balance",
    "shuffle",
    "workflow_dataset",
    "feature_extraction",
    "clustering",
    "subclustering",
    "merged_clustering",
})

_ML_CROSSREF_NODE_KINDS = frozenset({"model", "training_run"})

_FORBIDDEN_TRANSFORMATION_KEYS = frozenset({
    "architecture_layers",
    "connections",
    "layer_types",
    "trainable_params",
    "non_trainable_params",
    "total_params",
    "input_shapes",
    "output_shapes",
    "history",
    "history_json",
    "evaluation",
    "evaluation_json",
    "epoch_history",
    "epochs",
    "learning_rate",
    "batch_size",
    "optimizer",
    "loss",
    "val_loss",
    "accuracy",
    "val_accuracy",
    "metrics",
})

_VERIFIED_STATUSES = frozenset({"verified", "ok", "valid"})
_VIRTUAL_STATUSES = frozenset({"virtual", "metadata_only", "not_applicable", "none"})
_DISCREPANCY_STATUSES = frozenset({
    "missing",
    "missing_on_disk",
    "missing_file",
    "not_found",
    "mismatch",
    "checksum_mismatch",
    "corrupted",
    "error",
    "unreadable",
    "invalid",
    "unverified",
    "unavailable",
    "modified",
})
_SEED_PARAM_NAMES = frozenset({"seed", "random_state", "random_seed"})


def _first_present(*values: Any) -> Any:
    """Return the first value that is not None (preserving 0, False, and empty strings only if non-empty desired)."""
    for v in values:
        if v is not None:
            return v
    return None


def _first_nonempty(*values: Any) -> Any:
    """Return the first value that is not None and not an empty string."""
    for v in values:
        if v is not None and (not isinstance(v, str) or v.strip() != ""):
            return v
    return None


def _format_shape_value(shape: Any, row_count: Any = None, col_count: Any = None) -> Optional[str]:
    if row_count is not None:
        try:
            r = int(row_count)
            if col_count is not None and int(col_count) > 0:
                return f"{r:,} × {int(col_count):,}"
            return f"{r:,}"
        except (TypeError, ValueError):
            pass
    if isinstance(shape, (list, tuple)) and shape:
        try:
            return " × ".join(f"{int(x):,}" for x in shape)
        except (TypeError, ValueError):
            return " × ".join(str(x) for x in shape)
    if isinstance(shape, str) and shape.strip():
        return shape.strip()
    return None


def _format_missing_ratio(ratio: Any) -> str:
    if ratio is None:
        return "—"
    try:
        val = float(ratio)
    except (TypeError, ValueError):
        return str(ratio)
    if val == 0.0:
        return "0%"
    return f"{val * 100.0:.4f}%"


def _safe_mermaid_label(text: str, max_len: int = 44) -> str:
    cleaned = (
        str(text or "")
        .replace("\r", " ")
        .replace("\n", " ")
        .replace('"', "'")
        .replace("<", " ")
        .replace(">", " ")
        .replace("|", "/")
        .strip()
    )
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 1].rstrip() + "…"
    return cleaned or "node"


def _is_file_backed_artifact(artifact: Dict[str, Any]) -> bool:
    if "is_file_backed" in artifact and artifact["is_file_backed"] is not None:
        return bool(artifact["is_file_backed"])
    status = str(artifact.get("integrity_status") or "").strip().lower()
    if status in _VIRTUAL_STATUSES:
        return False
    if _first_nonempty(
        artifact.get("file_path"),
        artifact.get("relative_path"),
        artifact.get("path"),
        artifact.get("sha256"),
        artifact.get("sha256_checksum"),
    ) is not None:
        return True
    if artifact.get("file_exists") is not None:
        return True
    return False


def _artifact_name(artifact: Dict[str, Any]) -> str:
    return str(
        _first_nonempty(
            artifact.get("artifact_name"),
            artifact.get("name"),
            artifact.get("label"),
            artifact.get("entity_id"),
            artifact.get("artifact_id"),
            "—",
        )
    )


def _artifact_type(artifact: Dict[str, Any]) -> str:
    return str(
        _first_nonempty(
            artifact.get("artifact_type"),
            artifact.get("type"),
            artifact.get("entity_type"),
            "artifact",
        )
    )


def _artifact_sha256(artifact: Dict[str, Any]) -> Optional[str]:
    val = _first_nonempty(
        artifact.get("sha256"),
        artifact.get("sha256_checksum"),
        artifact.get("checksum"),
    )
    return str(val).strip() if val is not None else None


def _artifact_size(artifact: Dict[str, Any]) -> Optional[int]:
    raw = _first_present(artifact.get("file_size_bytes"), artifact.get("size_bytes"))
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _artifact_status(artifact: Dict[str, Any]) -> str:
    status = _first_nonempty(artifact.get("integrity_status"), artifact.get("status"))
    if status is not None:
        return str(status).strip().lower()
    if artifact.get("file_exists") is False:
        return "missing"
    if artifact.get("file_exists") is True and _artifact_sha256(artifact):
        return "verified"
    if artifact.get("file_exists") is True:
        return "unverified"
    return "unknown"


def _strip_forbidden_ml_keys(data: Any) -> Any:
    """Recursively strip model-architecture and training-history keys from transformation dicts."""
    if isinstance(data, dict):
        return {
            k: _strip_forbidden_ml_keys(v)
            for k, v in data.items()
            if k not in _FORBIDDEN_TRANSFORMATION_KEYS and v is not None
        }
    if isinstance(data, list):
        return [_strip_forbidden_ml_keys(item) for item in data]
    return data


def _normalize_pipeline_steps(raw_steps: Any) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    if not isinstance(raw_steps, list):
        return normalized
    for idx, step in enumerate(raw_steps, 1):
        if isinstance(step, dict):
            op_name = str(
                _first_nonempty(step.get("name"), step.get("op"), step.get("type"), f"op_{idx}")
            )
            if isinstance(step.get("params"), dict):
                op_params = sanitize_for_json(step["params"])
            else:
                op_params = sanitize_for_json({
                    k: v
                    for k, v in step.items()
                    if k not in ("op", "type", "name", "id", "enabled")
                })
            entry: Dict[str, Any] = {
                "step_index": idx,
                "operation": op_name,
                "params": op_params if isinstance(op_params, dict) else {},
            }
            if "enabled" in step and step["enabled"] is not None:
                entry["enabled"] = bool(step["enabled"])
            normalized.append(entry)
        else:
            normalized.append({
                "step_index": idx,
                "operation": str(step),
                "params": {},
            })
    return normalized


def _extract_seeds_from_obj(
    obj: Any,
    prefix: str = "",
) -> List[Tuple[str, Any]]:
    found: List[Tuple[str, Any]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            full_key = f"{prefix}.{k}" if prefix else str(k)
            if str(k) in _SEED_PARAM_NAMES and v is not None and not isinstance(v, (dict, list)):
                found.append((full_key, v))
            elif isinstance(v, (dict, list)):
                found.extend(_extract_seeds_from_obj(v, full_key))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            if isinstance(item, (dict, list)):
                found.extend(_extract_seeds_from_obj(item, f"{prefix}[{idx}]"))
    return found


class ProvenanceReportService:
    """Service that compiles computational methods & data provenance reports."""

    @staticmethod
    def _load_db_metadata(
        project_id: str,
        dataset_ids: List[str],
        model_ids: List[str],
        training_run_ids: List[str],
    ) -> Dict[str, Any]:
        """Fetch authoritative project, dataset, model, and training-run cross-reference rows."""
        result: Dict[str, Any] = {
            "project_name": None,
            "datasets": {},
            "models": {},
            "training_runs": {},
        }
        with get_db_connection() as conn:
            if project_id:
                proj_row = conn.execute(
                    "SELECT id, name FROM projects WHERE id = ?",
                    (project_id,),
                ).fetchone()
                if proj_row:
                    result["project_name"] = str(proj_row["name"])

            unique_ds = [d for d in dict.fromkeys(dataset_ids) if d]
            if unique_ds:
                placeholders = ",".join("?" for _ in unique_ds)
                for row in conn.execute(
                    f"SELECT * FROM datasets WHERE id IN ({placeholders})",
                    tuple(unique_ds),
                ).fetchall():
                    d = dict(row)
                    result["datasets"][str(d["id"])] = d

            unique_models = [m for m in dict.fromkeys(model_ids) if m]
            if unique_models:
                placeholders = ",".join("?" for _ in unique_models)
                for row in conn.execute(
                    f"SELECT id, name, task_type, created_at FROM models WHERE id IN ({placeholders})",
                    tuple(unique_models),
                ).fetchall():
                    m = dict(row)
                    result["models"][str(m["id"])] = m

            unique_runs = [t for t in dict.fromkeys(training_run_ids) if t]
            if unique_runs:
                placeholders = ",".join("?" for _ in unique_runs)
                for row in conn.execute(
                    f"SELECT id, model_id, dataset_id, status, created_at FROM training_runs WHERE id IN ({placeholders})",
                    tuple(unique_runs),
                ).fetchall():
                    tr = dict(row)
                    result["training_runs"][str(tr["id"])] = tr

        return result

    @staticmethod
    def _index_artifacts(registry: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[Tuple[str, str], Dict[str, Any]]]:
        raw_artifacts = registry.get("artifacts")
        artifacts: List[Dict[str, Any]] = [
            dict(a) for a in raw_artifacts if isinstance(a, dict)
        ] if isinstance(raw_artifacts, list) else []
        by_entity: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for art in artifacts:
            et = str(art.get("entity_type") or "").strip().lower()
            eid = str(art.get("entity_id") or "").strip()
            if et and eid and (et, eid) not in by_entity:
                by_entity[(et, eid)] = art
        return artifacts, by_entity

    @staticmethod
    def _index_dataset_inspections(registry: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        raw = registry.get("dataset_inspections")
        if isinstance(raw, dict):
            return {str(k): dict(v) for k, v in raw.items() if isinstance(v, dict)}
        if isinstance(raw, list):
            indexed: Dict[str, Dict[str, Any]] = {}
            for item in raw:
                if isinstance(item, dict) and item.get("dataset_id"):
                    indexed[str(item["dataset_id"])] = dict(item)
            return indexed
        return {}

    @staticmethod
    def _resolve_artifact_id(
        entity_type: str,
        entity_id: str,
        artifact_by_entity: Dict[Tuple[str, str], Dict[str, Any]],
        inspection: Optional[Dict[str, Any]] = None,
    ) -> str:
        art = artifact_by_entity.get((str(entity_type).lower(), str(entity_id)))
        if art and art.get("artifact_id"):
            return str(art["artifact_id"])
        if inspection and inspection.get("artifact_id"):
            return str(inspection["artifact_id"])
        return make_artifact_id(entity_type, entity_id)

    @staticmethod
    def _build_dataset_provenance(
        sub_nodes: List[Dict[str, Any]],
        ancestor_datasets: List[Dict[str, Any]],
        db_datasets: Dict[str, Dict[str, Any]],
        inspections: Dict[str, Dict[str, Any]],
        artifact_by_entity: Dict[Tuple[str, str], Dict[str, Any]],
        norm_lang: str,
    ) -> List[Dict[str, Any]]:
        anc_by_id = {str(a["dataset_id"]): a for a in ancestor_datasets if a.get("dataset_id")}
        nodes_by_ds_id = {
            str(n.get("entity_id")): n
            for n in sub_nodes
            if str(n.get("entity_type") or "") == "dataset" and n.get("entity_id")
        }

        ordered_ids: List[str] = []
        seen: Set[str] = set()
        for anc in ancestor_datasets:
            did = str(anc.get("dataset_id") or "")
            if did and did not in seen:
                seen.add(did)
                ordered_ids.append(did)
        for n in sub_nodes:
            if str(n.get("entity_type") or "") == "dataset":
                did = str(n.get("entity_id") or "")
                if did and did not in seen:
                    seen.add(did)
                    ordered_ids.append(did)

        rows: List[Dict[str, Any]] = []
        for rev_idx, ds_id in enumerate(ordered_ids, 1):
            anc = anc_by_id.get(ds_id) or {}
            node = nodes_by_ds_id.get(ds_id) or {}
            node_params = node.get("params") if isinstance(node.get("params"), dict) else {}
            db_row = db_datasets.get(ds_id) or {}
            meta = safe_json_loads(db_row.get("metadata_json"), {})
            if not isinstance(meta, dict):
                meta = {}
            insp = inspections.get(ds_id) or {}
            art = artifact_by_entity.get(("dataset", ds_id)) or {}

            node_kind = str(
                _first_nonempty(node.get("node_kind"), anc.get("kind"), "raw_dataset")
            )
            name = str(
                _first_nonempty(db_row.get("name"), node.get("label"), anc.get("name"), ds_id)
            )
            orig_fn = _first_nonempty(
                meta.get("original_filename"),
                node_params.get("original_filename"),
                anc.get("original_filename"),
            )
            file_format = _first_nonempty(
                db_row.get("file_format"),
                insp.get("file_format"),
                art.get("file_format"),
                art.get("format"),
            )

            row_count = _first_present(
                insp.get("row_count"),
                db_row.get("row_count"),
                anc.get("row_count"),
            )
            col_count = _first_present(
                insp.get("col_count"),
                db_row.get("col_count"),
                anc.get("col_count"),
            )
            shape_str = _format_shape_value(
                _first_present(insp.get("shape"), insp.get("array_shape"), node.get("shape")),
                row_count=row_count,
                col_count=col_count,
            )

            columns_count = _first_present(insp.get("columns_count"), col_count)
            if columns_count is None:
                cols_list = meta.get("columns") or meta.get("feature_names")
                if isinstance(cols_list, list) and cols_list:
                    columns_count = len(cols_list)

            mv_raw = insp.get("missing_values") if isinstance(insp.get("missing_values"), dict) else {}
            stats_raw = meta.get("stats") if isinstance(meta.get("stats"), dict) else {}
            missing_values = {
                "nan_count": _first_present(mv_raw.get("nan_count"), insp.get("nan_count"), stats_raw.get("nan_count")),
                "inf_count": _first_present(mv_raw.get("inf_count"), insp.get("inf_count"), stats_raw.get("inf_count")),
                "missing_ratio": _first_present(
                    mv_raw.get("missing_ratio"),
                    insp.get("missing_ratio"),
                    stats_raw.get("missing_ratio"),
                ),
            }

            data_version = str(
                _first_nonempty(
                    insp.get("data_version"),
                    meta.get("data_version"),
                    meta.get("version"),
                    f"rev-{rev_idx}",
                )
            )
            file_size_bytes = _first_present(
                insp.get("file_size_bytes"),
                insp.get("size_bytes"),
                _artifact_size(art),
            )
            sha256_checksum = _first_nonempty(
                insp.get("sha256_checksum"),
                insp.get("sha256"),
                _artifact_sha256(art),
            )

            rows.append({
                "dataset_id": ds_id,
                "artifact_id": ProvenanceReportService._resolve_artifact_id(
                    "dataset", ds_id, artifact_by_entity, insp
                ),
                "name": name,
                "node_kind": node_kind,
                "stage_label": stage_label(node_kind, norm_lang),
                "original_filename": str(orig_fn) if orig_fn is not None else None,
                "file_format": str(file_format) if file_format is not None else None,
                "row_count": int(row_count) if row_count is not None else None,
                "col_count": int(col_count) if col_count is not None else None,
                "shape": shape_str or "—",
                "dtype": _first_nonempty(insp.get("dtype"), meta.get("dtype")),
                "columns_count": int(columns_count) if columns_count is not None else None,
                "label_col": _first_nonempty(
                    db_row.get("label_col"),
                    node_params.get("label_col"),
                    meta.get("label_col"),
                ),
                "missing_values": missing_values,
                "data_version": data_version,
                "file_size_bytes": int(file_size_bytes) if file_size_bytes is not None else None,
                "sha256_checksum": str(sha256_checksum) if sha256_checksum is not None else None,
                "created_at": _first_nonempty(db_row.get("created_at"), node.get("created_at")),
                "is_root_raw": bool(anc.get("is_root_raw")),
                "is_active_source": bool(anc.get("is_active_source")),
            })
        return rows

    @staticmethod
    def _build_dataset_lineage(
        dataset_rows: List[Dict[str, Any]],
        ancestor_datasets: List[Dict[str, Any]],
        sub_edges: List[Dict[str, Any]],
        artifact_by_entity: Dict[Tuple[str, str], Dict[str, Any]],
        norm_lang: str,
    ) -> List[Dict[str, Any]]:
        is_tr = norm_lang == "tr"
        ds_row_by_id = {r["dataset_id"]: r for r in dataset_rows}

        parent_from_edge: Dict[str, Tuple[str, str]] = {}
        for edge in sub_edges:
            src = str(edge.get("source") or "")
            tgt = str(edge.get("target") or "")
            if src.startswith("dataset:") and tgt.startswith("dataset:"):
                parent_id = src.split(":", 1)[1]
                child_id = tgt.split(":", 1)[1]
                if child_id not in parent_from_edge:
                    parent_from_edge[child_id] = (parent_id, str(edge.get("relation") or "derived_from"))

        anc_ids = [str(a["dataset_id"]) for a in ancestor_datasets if a.get("dataset_id")]
        anc_parent: Dict[str, str] = {}
        for idx in range(1, len(anc_ids)):
            anc_parent[anc_ids[idx]] = anc_ids[idx - 1]

        entries: List[Dict[str, Any]] = []
        for idx, ds in enumerate(dataset_rows, 1):
            did = ds["dataset_id"]
            if did in parent_from_edge:
                parent_id, rel = parent_from_edge[did]
            elif did in anc_parent:
                parent_id, rel = anc_parent[did], ds["node_kind"]
            else:
                parent_id, rel = None, "root_ingest" if ds.get("is_root_raw") else "origin"

            role_tags: List[str] = []
            if ds.get("is_root_raw"):
                role_tags.append("Kök Ham" if is_tr else "Root Raw")
            if ds.get("is_active_source"):
                role_tags.append("Aktif Kaynak" if is_tr else "Active Source")
            if not role_tags:
                if ds["node_kind"] == "feature_dataset":
                    role_tags.append("Özellik Veri Seti" if is_tr else "Feature Dataset")
                else:
                    role_tags.append("Türetilmiş" if is_tr else "Derived")

            parent_art_id = (
                ds_row_by_id[parent_id]["artifact_id"]
                if (parent_id and parent_id in ds_row_by_id)
                else (
                    ProvenanceReportService._resolve_artifact_id("dataset", parent_id, artifact_by_entity)
                    if parent_id
                    else None
                )
            )
            arrow = f"{parent_id} -> {did}" if parent_id else f"ORIGIN -> {did}"

            entries.append({
                "step_order": idx,
                "parent_dataset_id": parent_id,
                "dataset_id": did,
                "dataset_name": ds["name"],
                "node_kind": ds["node_kind"],
                "stage_label": ds["stage_label"],
                "relation": rel,
                "shape": ds["shape"],
                "role": ", ".join(role_tags),
                "is_root_raw": bool(ds.get("is_root_raw")),
                "is_active_source": bool(ds.get("is_active_source")),
                "artifact_id": ds["artifact_id"],
                "parent_artifact_id": parent_art_id,
                "lineage_arrow": arrow,
            })
        return entries

    @staticmethod
    def _build_step_provenance_summary(
        node_kind: str,
        title: str,
        params: Dict[str, Any],
        shape: Optional[str],
        cross_ref: Optional[Dict[str, Any]],
        linked_experiment_id: str,
        norm_lang: str,
    ) -> str:
        is_tr = norm_lang == "tr"
        if node_kind == "raw_file":
            fname = _first_nonempty(params.get("original_filename"), title)
            return (
                f"Ham kaynak sinyal dosyası `{fname}` veri köken zincirinin başlangıcı olarak kaydedildi."
                if is_tr
                else f"Source signal file `{fname}` was registered as the origin of the provenance chain."
            )
        if node_kind == "raw_dataset":
            sh = shape or ("bilinmeyen boyut" if is_tr else "unspecified shape")
            return (
                f"'{title}' ham veri seti ({sh}) sisteme kayıt edildi."
                if is_tr
                else f"Raw dataset '{title}' ({sh}) was ingested and registered."
            )
        if node_kind == "signal_processing":
            psteps = _normalize_pipeline_steps(params.get("pipeline_steps"))
            ops_str = ", ".join(s["operation"] for s in psteps) if psteps else ("yok" if is_tr else "none")
            sh = shape or ("işlenmiş sinyaller" if is_tr else "processed signals")
            return (
                f"{len(psteps)} aşamalı sinyal ön işleme hattı ([{ops_str}]) uygulanarak {sh} üretildi."
                if is_tr
                else f"Applied {len(psteps)}-step signal processing pipeline ([{ops_str}]), producing {sh}."
            )
        if node_kind == "split":
            sinfo = params.get("split_info") if isinstance(params.get("split_info"), dict) else {}
            role = sinfo.get("split_role", "split")
            return (
                f"'{role}' alt kümesi ({shape or '—'}) oluşturuldu (tohum={sinfo.get('seed')}, karıştırma={sinfo.get('shuffle')}, tabakalama={sinfo.get('stratify_applied')})."
                if is_tr
                else f"Partitioned dataset into the '{role}' subset ({shape or '—'}) with seed={sinfo.get('seed')}, shuffle={sinfo.get('shuffle')}, stratify={sinfo.get('stratify_applied')}."
            )
        if node_kind == "balance":
            binfo = params.get("balance_info") if isinstance(params.get("balance_info"), dict) else {}
            return (
                f"Sınıf dengeleme '{binfo.get('strategy', 'unknown')}' stratejisi ile uygulandı "
                f"(tohum={binfo.get('seed')}, n_önce={binfo.get('n_before')}, n_sonra={binfo.get('n_after')}, sentetik={binfo.get('n_synthetic', 0)})."
                if is_tr
                else f"Balanced class distribution via '{binfo.get('strategy', 'unknown')}' "
                f"(seed={binfo.get('seed')}, n_before={binfo.get('n_before')}, n_after={binfo.get('n_after')}, synthetic={binfo.get('n_synthetic', 0)})."
            )
        if node_kind == "shuffle":
            shf = params.get("shuffle_info") if isinstance(params.get("shuffle_info"), dict) else {}
            return (
                f"Örnek sırası '{shf.get('mode', 'full')}' modunda {shf.get('n_shuffles', 1)} kez karıştırıldı (tohum={shf.get('seed')})."
                if is_tr
                else f"Permuted sample order {shf.get('n_shuffles', 1)} time(s) under mode='{shf.get('mode', 'full')}' (seed={shf.get('seed')})."
            )
        if node_kind == "workflow_dataset":
            sh = shape or "—"
            return (
                f"İş akışı çıktısı '{title}' ({sh}) veri seti olarak kaydedildi."
                if is_tr
                else f"Workflow output dataset '{title}' ({sh}) was persisted."
            )
        if node_kind == "model" and cross_ref:
            mname = cross_ref.get("model_name") or title
            mid = cross_ref.get("model_id") or "—"
            ttype = cross_ref.get("task_type") or ("model" if is_tr else "model")
            return (
                f"'{mname}' (`{mid}`, görev=`{ttype}`) model bağımlılığı köken kaydına eklendi. Katman bazlı mimari ayrıntıları eşlik eden Makine Öğrenmesi Deney Kaydı (`{linked_experiment_id}`) içindedir."
                if is_tr
                else f"Model dependency '{mname}' (`{mid}`, task=`{ttype}`) recorded for lineage completeness. Layer-by-layer architecture details are documented in companion ML Experiment Record (`{linked_experiment_id}`)."
            )
        if node_kind == "training_run" and cross_ref:
            tid = cross_ref.get("training_run_id") or "—"
            mid = cross_ref.get("model_id") or "—"
            mname = cross_ref.get("model_name") or mid
            return (
                f"Eğitim çalıştırması `{tid}` ('{mname}', `{mid}`) köken bağımlılığı olarak referans verildi. Hiperparametreler, epok geçmişleri ve metrikler eşlik eden Makine Öğrenmesi Deney Kaydı (`{linked_experiment_id}`) içindedir."
                if is_tr
                else f"Training run `{tid}` for model '{mname}' (`{mid}`) referenced for lineage traceability. Hyperparameters, epoch histories, and evaluation metrics are documented in companion ML Experiment Record (`{linked_experiment_id}`)."
            )
        if node_kind == "feature_extraction":
            ly = _first_nonempty(params.get("layer_id"), "—")
            mid = _first_nonempty(params.get("model_id"), "—")
            sh = shape or ("bilinmeyen boyut" if is_tr else "unspecified shape")
            return (
                f"`{mid}` modelinin `{ly}` katmanından gizli öznitelik temsilleri çıkarıldı ({sh}). Model ayrıntıları `{linked_experiment_id}` kaydındadır."
                if is_tr
                else f"Extracted latent feature representations ({sh}) from layer `{ly}` of model `{mid}` (see companion record `{linked_experiment_id}`)."
            )
        if node_kind == "feature_dataset":
            sh = shape or "—"
            return (
                f"Çıkarılan öznitelikler '{title}' veri seti olarak kalıcı hale getirildi ({sh})."
                if is_tr
                else f"Persisted extracted representations as feature dataset '{title}' ({sh})."
            )
        if node_kind in ("clustering", "subclustering", "merged_clustering"):
            algo = str(_first_nonempty(params.get("algorithm"), "clustering"))
            n_cl = _first_present(params.get("n_clusters"), params.get("n_components"))
            p_cl = params.get("parent_clusters")
            extras: List[str] = []
            if n_cl is not None:
                extras.append(f"n_clusters={n_cl}")
            if node_kind == "subclustering" and p_cl not in (None, [], ""):
                extras.append(f"parent_clusters={p_cl}")
            detail = f" ({', '.join(extras)})" if extras else ""
            if is_tr:
                kind_tr = {
                    "clustering": "kümeleme",
                    "subclustering": "alt kümeleme",
                    "merged_clustering": "birleştirilmiş kümeleme",
                }.get(node_kind, node_kind)
                return f"`{algo}` algoritması ile {kind_tr} artefaktı üretildi{detail}."
            return f"Generated {node_kind} artifact using algorithm `{algo}`{detail}."
        return str(title or node_kind)

    @staticmethod
    def _build_processing_history_and_transformations(
        sub_nodes: List[Dict[str, Any]],
        sub_edges: List[Dict[str, Any]],
        steps: List[Dict[str, Any]],
        db_meta: Dict[str, Any],
        artifact_by_entity: Dict[Tuple[str, str], Dict[str, Any]],
        linked_experiment_id: str,
        norm_lang: str,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        nodes_by_id = {str(n["id"]): n for n in sub_nodes if n.get("id")}
        incoming_by_node: Dict[str, List[str]] = {}
        for edge in sub_edges:
            src = str(edge.get("source") or "")
            tgt = str(edge.get("target") or "")
            if src and tgt:
                incoming_by_node.setdefault(tgt, []).append(src)
        for tgt in incoming_by_node:
            incoming_by_node[tgt] = sorted(dict.fromkeys(incoming_by_node[tgt]))

        # Build lookup of ordered steps keyed by (entity_type, entity_id)
        step_by_entity: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for st in steps:
            et = str(st.get("entity_type") or "")
            eid = str(st.get("entity_id") or "")
            if et and eid:
                step_by_entity[(et, eid)] = st

        processing_history: List[Dict[str, Any]] = []
        transformations: List[Dict[str, Any]] = []
        signal_pipelines: List[Dict[str, Any]] = []
        dataset_splits: List[Dict[str, Any]] = []
        dataset_balancing: List[Dict[str, Any]] = []
        dataset_shuffles: List[Dict[str, Any]] = []
        feature_extractions: List[Dict[str, Any]] = []
        clustering_operations: List[Dict[str, Any]] = []
        workflow_operations: List[Dict[str, Any]] = []

        ordered_nodes = list(sub_nodes)
        if not ordered_nodes and steps:
            for st in steps:
                ordered_nodes.append({
                    "id": f"{st.get('entity_type')}:{st.get('entity_id')}",
                    "entity_type": st.get("entity_type"),
                    "entity_id": st.get("entity_id"),
                    "node_kind": st.get("node_kind"),
                    "label": st.get("title"),
                    "created_at": st.get("created_at"),
                    "params": st.get("parameters") or {},
                    "shape": st.get("shape"),
                })

        db_models = db_meta.get("models") or {}
        db_runs = db_meta.get("training_runs") or {}

        for idx, node in enumerate(ordered_nodes, 1):
            nid = str(node.get("id") or "")
            et = str(node.get("entity_type") or "")
            eid = str(node.get("entity_id") or nid)
            nk = str(node.get("node_kind") or "")
            st = step_by_entity.get((et, eid)) or {}
            title = str(_first_nonempty(node.get("label"), st.get("title"), eid))
            created_at = _first_nonempty(node.get("created_at"), st.get("created_at"))
            raw_params = node.get("params") if isinstance(node.get("params"), dict) else {}
            if not raw_params and isinstance(st.get("parameters"), dict):
                raw_params = st["parameters"]
            shape = _first_nonempty(node.get("shape"), st.get("shape"))

            in_node_ids = incoming_by_node.get(nid, [])
            input_ids = [
                str(nodes_by_id[s].get("entity_id") or s) if s in nodes_by_id else s
                for s in in_node_ids
            ]
            art_id = ProvenanceReportService._resolve_artifact_id(et, eid, artifact_by_entity)

            cross_ref: Optional[Dict[str, Any]] = None
            display_shape: Optional[str] = str(shape) if shape is not None else None
            if nk == "model":
                db_m = db_models.get(eid) or {}
                cross_ref = {
                    "model_id": eid,
                    "model_name": str(_first_nonempty(db_m.get("name"), title, eid)),
                    "task_type": _first_nonempty(raw_params.get("task_type"), db_m.get("task_type")),
                    "training_run_id": None,
                    "linked_experiment_id": linked_experiment_id,
                }
                # Omit parameter counts from provenance history table
                display_shape = None
            elif nk == "training_run":
                db_tr = db_runs.get(eid) or {}
                mid = str(_first_nonempty(db_tr.get("model_id"), raw_params.get("model_id"), ""))
                if not mid:
                    for s in in_node_ids:
                        if s.startswith("model:"):
                            mid = s.split(":", 1)[1]
                            break
                m_node = nodes_by_id.get(f"model:{mid}") or {}
                db_m = db_models.get(mid) or {}
                m_name = str(_first_nonempty(db_m.get("name"), m_node.get("label"), mid or "—"))
                m_task = _first_nonempty(
                    db_m.get("task_type"),
                    (m_node.get("params") or {}).get("task_type") if isinstance(m_node.get("params"), dict) else None,
                )
                cross_ref = {
                    "model_id": mid or None,
                    "model_name": m_name if mid else None,
                    "task_type": m_task,
                    "training_run_id": eid,
                    "linked_experiment_id": linked_experiment_id,
                }
                # Omit epoch count/metrics from provenance history table
                display_shape = None

            summary_text = ProvenanceReportService._build_step_provenance_summary(
                node_kind=nk,
                title=title,
                params=raw_params,
                shape=display_shape,
                cross_ref=cross_ref,
                linked_experiment_id=linked_experiment_id,
                norm_lang=norm_lang,
            )

            hist_entry: Dict[str, Any] = {
                "step_number": idx,
                "stage_label": stage_label(nk, norm_lang),
                "node_kind": nk,
                "entity_type": et,
                "entity_id": eid,
                "title": title,
                "input_ids": input_ids,
                "input_node_ids": in_node_ids,
                "output_id": eid,
                "artifact_id": art_id,
                "shape": display_shape,
                "created_at": str(created_at) if created_at is not None else None,
                "summary_text": summary_text,
            }
            if cross_ref is not None:
                hist_entry["cross_reference"] = cross_ref
            processing_history.append(hist_entry)

            # Build deterministic transformation parameter records (never ML architectures/histories)
            if nk in _TRANSFORMATION_NODE_KINDS:
                clean_params = _strip_forbidden_ml_keys(sanitize_for_json(raw_params))
                if not isinstance(clean_params, dict):
                    clean_params = {}

                tx_entry: Dict[str, Any] = {
                    "step_number": idx,
                    "entity_type": et,
                    "entity_id": eid,
                    "artifact_id": art_id,
                    "node_kind": nk,
                    "stage_label": stage_label(nk, norm_lang),
                    "title": title,
                    "transformation_type": nk,
                    "parameters": clean_params,
                }

                if nk == "signal_processing":
                    psteps = _normalize_pipeline_steps(raw_params.get("pipeline_steps"))
                    tx_entry["pipeline_steps"] = psteps
                    clean_params["pipeline_steps"] = psteps
                    signal_pipelines.append({
                        "step_number": idx,
                        "dataset_id": eid,
                        "artifact_id": art_id,
                        "title": title,
                        "pipeline_steps": psteps,
                    })
                elif nk == "split":
                    sinfo = _strip_forbidden_ml_keys(
                        sanitize_for_json(raw_params.get("split_info") or {})
                    )
                    tx_entry["split_info"] = sinfo
                    dataset_splits.append({
                        "step_number": idx,
                        "dataset_id": eid,
                        "artifact_id": art_id,
                        "title": title,
                        "split_info": sinfo,
                    })
                elif nk == "balance":
                    binfo = _strip_forbidden_ml_keys(
                        sanitize_for_json(raw_params.get("balance_info") or {})
                    )
                    tx_entry["balance_info"] = binfo
                    dataset_balancing.append({
                        "step_number": idx,
                        "dataset_id": eid,
                        "artifact_id": art_id,
                        "title": title,
                        "balance_info": binfo,
                    })
                elif nk == "shuffle":
                    shf_info = _strip_forbidden_ml_keys(
                        sanitize_for_json(raw_params.get("shuffle_info") or {})
                    )
                    tx_entry["shuffle_info"] = shf_info
                    dataset_shuffles.append({
                        "step_number": idx,
                        "dataset_id": eid,
                        "artifact_id": art_id,
                        "title": title,
                        "shuffle_info": shf_info,
                    })
                elif nk == "workflow_dataset":
                    workflow_operations.append({
                        "step_number": idx,
                        "dataset_id": eid,
                        "artifact_id": art_id,
                        "title": title,
                        "parameters": clean_params,
                    })
                elif nk == "feature_extraction":
                    fe_rec = {
                        "step_number": idx,
                        "feature_id": eid,
                        "artifact_id": art_id,
                        "title": title,
                        "layer_id": raw_params.get("layer_id"),
                        "model_id": raw_params.get("model_id"),
                        "dataset_id": raw_params.get("dataset_id"),
                        "shape": raw_params.get("shape") or display_shape,
                        "linked_experiment_id": linked_experiment_id,
                    }
                    tx_entry["feature_extraction"] = fe_rec
                    feature_extractions.append(fe_rec)
                elif nk in ("clustering", "subclustering", "merged_clustering"):
                    cl_params = {
                        k: v
                        for k, v in clean_params.items()
                        if k not in ("name",) and v not in (None, "", [], {})
                    }
                    cl_rec = {
                        "step_number": idx,
                        "clustering_id": eid,
                        "artifact_id": art_id,
                        "title": title,
                        "node_kind": nk,
                        "algorithm": raw_params.get("algorithm"),
                        "hyperparameters": cl_params,
                    }
                    tx_entry["clustering"] = cl_rec
                    clustering_operations.append(cl_rec)

                transformations.append(tx_entry)

        note = (
            f"Sinir ağı katman mimarileri, bağlantı grafları ve eğitim epok geçmişleri/metrikleri bu veri köken raporuna bilinçli olarak dahil edilmemiştir; ilgili ayrıntılar eşlik eden Makine Öğrenmesi Deney Kaydı (`{linked_experiment_id}`) içinde belgelenmektedir."
            if norm_lang == "tr"
            else f"Neural network layer architectures, connection graphs, and training epoch histories/metrics are intentionally excluded from this data provenance report; see companion ML Experiment Record (`{linked_experiment_id}`)."
        )

        transformation_section = {
            "transformations": transformations,
            "signal_processing_pipelines": signal_pipelines,
            "dataset_splits": dataset_splits,
            "dataset_balancing": dataset_balancing,
            "dataset_shuffles": dataset_shuffles,
            "workflow_operations": workflow_operations,
            "feature_extractions": feature_extractions,
            "clustering_operations": clustering_operations,
            "excluded_ml_details_note": note,
        }
        return processing_history, transformation_section

    @staticmethod
    def _build_lineage_graph_section(
        sub_nodes: List[Dict[str, Any]],
        sub_edges: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        stages_map: Dict[int, Dict[str, Any]] = {}
        for node in sub_nodes:
            st_idx = int(node.get("stage") or 0)
            bucket = stages_map.setdefault(st_idx, {
                "stage": st_idx,
                "node_count": 0,
                "node_kinds": set(),
                "node_ids": [],
            })
            bucket["node_count"] += 1
            if node.get("node_kind"):
                bucket["node_kinds"].add(str(node["node_kind"]))
            if node.get("id"):
                bucket["node_ids"].append(str(node["id"]))

        stages = [
            {
                "stage": st_idx,
                "node_count": info["node_count"],
                "node_kinds": sorted(info["node_kinds"]),
                "node_ids": info["node_ids"],
            }
            for st_idx, info in sorted(stages_map.items(), key=lambda kv: kv[0])
        ]

        return {
            "node_count": len(sub_nodes),
            "edge_count": len(sub_edges),
            "stages": stages,
            "subgraph": {
                "nodes": sub_nodes,
                "edges": sub_edges,
            },
        }

    @staticmethod
    def _build_integrity_section(
        artifacts: List[Dict[str, Any]],
        registry: Dict[str, Any],
        norm_lang: str = "en",
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        is_tr = norm_lang == "tr"
        audit_entries: List[Dict[str, Any]] = []
        discrepancies: List[Dict[str, Any]] = []
        seen_disc: Set[Tuple[str, str]] = set()
        seen_missing_art_ids: Set[str] = set()
        art_by_id = {
            str(a["artifact_id"]): a
            for a in artifacts
            if isinstance(a, dict) and a.get("artifact_id")
        }

        def _add_discrepancy(entry: Dict[str, Any]) -> None:
            art_id_key = str(entry.get("artifact_id") or "")
            code_or_detail = str(entry.get("code") or entry.get("detail") or entry.get("integrity_status") or "")
            key = (art_id_key, code_or_detail)
            if key not in seen_disc:
                seen_disc.add(key)
                discrepancies.append(entry)

        # Preserve and enrich discrepancies emitted directly by ArtifactRegistryService
        raw_discs = registry.get("discrepancies")
        if isinstance(raw_discs, list):
            for d in raw_discs:
                if isinstance(d, dict):
                    entry = dict(d)
                    aid = str(entry.get("artifact_id") or "")
                    linked_art = art_by_id.get(aid) or {}
                    code = str(entry.get("code") or "")
                    if code == "artifact_missing_on_disk" and aid:
                        seen_missing_art_ids.add(aid)
                    msg = _first_nonempty(
                        entry.get("detail"),
                        entry.get("message_tr") if is_tr else entry.get("message_en"),
                        entry.get("message_en"),
                        entry.get("message_tr"),
                        code or "Discrepancy reported by artifact registry.",
                    )
                    entry.setdefault("artifact_name", _artifact_name(linked_art) if linked_art else "—")
                    entry.setdefault("artifact_type", _artifact_type(linked_art) if linked_art else "—")
                    entry.setdefault("entity_type", linked_art.get("entity_type"))
                    entry.setdefault("entity_id", linked_art.get("entity_id"))
                    entry.setdefault("integrity_status", _artifact_status(linked_art) if linked_art else (code or "discrepancy"))
                    if "file_exists" not in entry:
                        entry["file_exists"] = linked_art.get("file_exists")
                    entry["detail"] = str(msg)
                    _add_discrepancy(entry)
                elif d is not None:
                    _add_discrepancy({
                        "artifact_id": None,
                        "artifact_name": None,
                        "artifact_type": None,
                        "integrity_status": "discrepancy",
                        "file_exists": None,
                        "detail": str(d),
                    })

        verified_count = 0
        missing_count = 0
        mismatch_count = 0
        unverified_count = 0

        for art in artifacts:
            if not _is_file_backed_artifact(art):
                continue
            art_id = str(art.get("artifact_id") or "—")
            art_name = _artifact_name(art)
            art_type = _artifact_type(art)
            file_exists = art.get("file_exists")
            status = _artifact_status(art)
            size_bytes = _artifact_size(art)
            sha256 = _artifact_sha256(art)
            file_path = _first_nonempty(
                art.get("file_path"),
                art.get("relative_path"),
                art.get("path"),
            )

            audit_entries.append({
                "artifact_id": art_id,
                "artifact_name": art_name,
                "artifact_type": art_type,
                "entity_type": art.get("entity_type"),
                "entity_id": art.get("entity_id"),
                "file_path": str(file_path) if file_path is not None else None,
                "file_exists": bool(file_exists) if file_exists is not None else None,
                "integrity_status": status,
                "file_size_bytes": size_bytes,
                "sha256": sha256,
            })

            if status in _VERIFIED_STATUSES:
                verified_count += 1
            elif status in ("missing", "missing_on_disk", "missing_file", "not_found") or file_exists is False:
                missing_count += 1
            elif status in ("mismatch", "checksum_mismatch", "corrupted", "modified"):
                mismatch_count += 1
            else:
                unverified_count += 1

            explicit_note = _first_nonempty(
                art.get("discrepancy"),
                art.get("error"),
                art.get("integrity_error"),
            )
            is_missing = status in ("missing", "missing_on_disk", "missing_file", "not_found") or file_exists is False
            if is_missing and art_id in seen_missing_art_ids and not explicit_note:
                continue
            if explicit_note or status in _DISCREPANCY_STATUSES or file_exists is False:
                detail = str(
                    explicit_note
                    if explicit_note is not None
                    else (
                        "Backing file does not exist on disk."
                        if file_exists is False
                        else f"Integrity status reported as '{status}'."
                    )
                )
                _add_discrepancy({
                    "artifact_id": art_id,
                    "artifact_name": art_name,
                    "artifact_type": art_type,
                    "entity_type": art.get("entity_type"),
                    "entity_id": art.get("entity_id"),
                    "integrity_status": status,
                    "file_exists": bool(file_exists) if file_exists is not None else None,
                    "detail": detail,
                })

        integrity_section = {
            "audit_entries": audit_entries,
            "discrepancies": discrepancies,
            "summary": {
                "total_file_backed": len(audit_entries),
                "verified_count": verified_count,
                "missing_count": missing_count,
                "mismatch_count": mismatch_count,
                "unverified_count": unverified_count,
                "discrepancy_count": len(discrepancies),
            },
        }
        return integrity_section, discrepancies

    @staticmethod
    def _detect_random_seeds(transformation_section: Dict[str, Any]) -> List[Dict[str, Any]]:
        detected: List[Dict[str, Any]] = []
        seen: Set[Tuple[Any, str, str]] = set()
        for tx in transformation_section.get("transformations") or []:
            params = tx.get("parameters") or {}
            for key_path, val in _extract_seeds_from_obj(params):
                dedup_key = (tx.get("step_number"), key_path, str(val))
                if dedup_key in seen:
                    continue
                seen.add(dedup_key)
                detected.append({
                    "step_number": tx.get("step_number"),
                    "entity_id": tx.get("entity_id"),
                    "node_kind": tx.get("node_kind"),
                    "param_name": key_path,
                    "value": val,
                })
        return detected

    @staticmethod
    def _build_executive_narrative(
        target_label: str,
        dataset_rows: List[Dict[str, Any]],
        transformation_section: Dict[str, Any],
        total_artifacts: int,
        verified_artifacts: int,
        total_file_backed: int,
        discrepancy_count: int,
        linked_experiment_id: str,
        norm_lang: str,
    ) -> str:
        is_tr = norm_lang == "tr"
        sentences: List[str] = []

        root_ds = next((d for d in dataset_rows if d.get("is_root_raw")), None)
        if root_ds is None and dataset_rows:
            root_ds = dataset_rows[0]

        if root_ds:
            src = root_ds.get("original_filename") or root_ds.get("name") or root_ds.get("dataset_id")
            rc = root_ds.get("row_count")
            cc = root_ds.get("col_count")
            shape_part = (
                f" ({int(rc):,} × {int(cc):,})"
                if (rc is not None and cc is not None and int(cc) > 0)
                else (f" ({root_ds['shape']})" if root_ds.get("shape") and root_ds["shape"] != "—" else "")
            )
            fmt_part = f" [{root_ds['file_format']}]" if root_ds.get("file_format") else ""
            if is_tr:
                sentences.append(
                    f"Bu veri kökeni raporu, `{target_label}` artefaktına kadar uzanan veri hattını `{src}`{fmt_part} kaynağından (`{root_ds['dataset_id']}`{shape_part}) itibaren deterministik olarak belgelemektedir."
                )
            else:
                sentences.append(
                    f"This provenance report deterministically traces the data pipeline culminating in `{target_label}`, originating from `{src}`{fmt_part} (`{root_ds['dataset_id']}`{shape_part})."
                )
        else:
            if is_tr:
                sentences.append(
                    f"Bu veri kökeni raporu, `{target_label}` artefaktına ait doğrulanabilir veri dönüşümlerini ve dosya bütünlük kayıtlarını belgelemektedir."
                )
            else:
                sentences.append(
                    f"This provenance report documents the verifiable data transformations and file integrity records for `{target_label}`."
                )

        n_ds = len(dataset_rows)
        n_tx = len(transformation_section.get("transformations") or [])
        op_names: List[str] = []
        for pipe in transformation_section.get("signal_processing_pipelines") or []:
            for ps in pipe.get("pipeline_steps") or []:
                op_names.append(str(ps["operation"]))

        if is_tr:
            tx_clause = f"Toplam {n_ds} veri seti sürümü ve {n_tx} veri dönüşüm adımı kaydedilmiştir"
            if op_names:
                tx_clause += f" (sinyal işleme adımları: {', '.join(op_names)})"
            sentences.append(tx_clause + ".")
        else:
            tx_clause = f"The lineage encompasses {n_ds} dataset revision(s) and {n_tx} recorded data transformation step(s)"
            if op_names:
                tx_clause += f" (signal operations: {', '.join(op_names)})"
            sentences.append(tx_clause + ".")

        # Concise mention of downstream feature extraction / clustering without any PCA projection claim
        fe_list = transformation_section.get("feature_extractions") or []
        cl_list = transformation_section.get("clustering_operations") or []
        if fe_list:
            layers = ", ".join(f"`{f.get('layer_id') or '?'}`" for f in fe_list)
            sentences.append(
                f"Öznitelik çıkarımı {layers} katman referansı üzerinden kaydedilmiştir."
                if is_tr
                else f"Feature representations were extracted from layer reference(s) {layers}."
            )
        if cl_list:
            algos = ", ".join(
                dict.fromkeys(str(c.get("algorithm") or "clustering") for c in cl_list)
            )
            sentences.append(
                f"Aşağı akış kümeleme artefaktları `{algos}` algoritması kullanılarak oluşturulmuştur."
                if is_tr
                else f"Downstream clustering artifact(s) were generated using `{algos}`."
            )

        if is_tr:
            disc_txt = (
                f"{discrepancy_count} bütünlük uyuşmazlığı açıkça raporlanmıştır"
                if discrepancy_count > 0
                else "herhangi bir bütünlük uyuşmazlığı tespit edilmemiştir"
            )
            sentences.append(
                f"Kayıt defterinde toplam {total_artifacts} artefakt bulunmakta olup dosya destekli {total_file_backed} artefakttan {verified_artifacts} tanesi SHA-256 doğrulamasından geçmiştir ({disc_txt})."
            )
            sentences.append(
                f"Model mimarisi tabloları, eğitim epok geçmişleri ve nicel performans metrikleri eşlik eden Makine Öğrenmesi Deney Kaydı (`{linked_experiment_id}`) içinde ayrı olarak belgelenmiştir."
            )
        else:
            disc_txt = (
                f"{discrepancy_count} integrity discrepancy/discrepancies explicitly flagged"
                if discrepancy_count > 0
                else "zero integrity discrepancies detected"
            )
            sentences.append(
                f"The artifact registry catalogs {total_artifacts} artifact(s), with {verified_artifacts} of {total_file_backed} file-backed artifact(s) verified by SHA-256 checksum ({disc_txt})."
            )
            sentences.append(
                f"Model architecture specifications, training epoch histories, and evaluation metrics are intentionally documented separately in the companion ML Experiment Record (`{linked_experiment_id}`)."
            )

        return " ".join(sentences)

    @staticmethod
    def build_provenance_report(
        lineage: Dict[str, Any],
        lang: str = "en",
        registry: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Build the structured 10-section Data Provenance Report (Schema v2.0) and Markdown rendering."""
        norm_lang = normalize_lang(lang)
        if registry is None:
            registry = ArtifactRegistryService.build_registry(lineage)
        if not isinstance(registry, dict):
            registry = {"artifacts": [], "summary": {}, "dataset_inspections": {}}

        project_id = str(lineage.get("project_id") or "")
        entity_type = str(lineage.get("entity_type") or "")
        entity_id = str(lineage.get("entity_id") or "")
        target_node = lineage.get("target_node") if isinstance(lineage.get("target_node"), dict) else {}
        subgraph = lineage.get("subgraph") if isinstance(lineage.get("subgraph"), dict) else {}
        sub_nodes: List[Dict[str, Any]] = [
            dict(n) for n in (subgraph.get("nodes") or []) if isinstance(n, dict)
        ]
        sub_edges: List[Dict[str, Any]] = [
            dict(e) for e in (subgraph.get("edges") or []) if isinstance(e, dict)
        ]
        steps: List[Dict[str, Any]] = [
            dict(s) for s in (lineage.get("steps") or []) if isinstance(s, dict)
        ]
        ancestor_datasets: List[Dict[str, Any]] = [
            dict(a) for a in (lineage.get("ancestor_datasets") or []) if isinstance(a, dict)
        ]

        report_id = make_provenance_report_id(entity_type, entity_id)
        linked_experiment_id = make_experiment_id(entity_type, entity_id)
        generated_at_utc = utc_now_iso()

        target_label = str(_first_nonempty(target_node.get("label"), entity_id))
        target_node_kind = str(_first_nonempty(target_node.get("node_kind"), entity_type))

        dataset_ids = [
            str(a.get("dataset_id")) for a in ancestor_datasets if a.get("dataset_id")
        ] + [
            str(n.get("entity_id"))
            for n in sub_nodes
            if str(n.get("entity_type") or "") == "dataset" and n.get("entity_id")
        ]
        model_ids = list(dict.fromkeys(
            str(n.get("entity_id"))
            for n in sub_nodes
            if str(n.get("entity_type") or "") == "model" and n.get("entity_id")
        ))
        training_run_ids = list(dict.fromkeys(
            str(n.get("entity_id"))
            for n in sub_nodes
            if str(n.get("entity_type") or "") == "training_run" and n.get("entity_id")
        ))
        clustering_ids = list(dict.fromkeys(
            str(n.get("entity_id"))
            for n in sub_nodes
            if str(n.get("entity_type") or "") == "clustering" and n.get("entity_id")
        ))

        db_meta = ProvenanceReportService._load_db_metadata(
            project_id=project_id,
            dataset_ids=dataset_ids,
            model_ids=model_ids,
            training_run_ids=training_run_ids,
        )
        project_name = str(
            _first_nonempty(db_meta.get("project_name"), lineage.get("project_name"), project_id)
        )

        # Ensure model_ids also includes models referenced by feature_extraction/training_run if absent as nodes
        for tr_rec in (db_meta.get("training_runs") or {}).values():
            if tr_rec.get("model_id") and str(tr_rec["model_id"]) not in model_ids:
                model_ids.append(str(tr_rec["model_id"]))
        for n in sub_nodes:
            if str(n.get("node_kind") or "") == "feature_extraction":
                mid = (n.get("params") or {}).get("model_id") if isinstance(n.get("params"), dict) else None
                if mid and str(mid) not in model_ids:
                    model_ids.append(str(mid))

        artifacts, artifact_by_entity = ProvenanceReportService._index_artifacts(registry)
        inspections = ProvenanceReportService._index_dataset_inspections(registry)

        dataset_rows = ProvenanceReportService._build_dataset_provenance(
            sub_nodes=sub_nodes,
            ancestor_datasets=ancestor_datasets,
            db_datasets=db_meta.get("datasets") or {},
            inspections=inspections,
            artifact_by_entity=artifact_by_entity,
            norm_lang=norm_lang,
        )
        dataset_lineage = ProvenanceReportService._build_dataset_lineage(
            dataset_rows=dataset_rows,
            ancestor_datasets=ancestor_datasets,
            sub_edges=sub_edges,
            artifact_by_entity=artifact_by_entity,
            norm_lang=norm_lang,
        )
        processing_history, transformation_section = (
            ProvenanceReportService._build_processing_history_and_transformations(
                sub_nodes=sub_nodes,
                sub_edges=sub_edges,
                steps=steps,
                db_meta=db_meta,
                artifact_by_entity=artifact_by_entity,
                linked_experiment_id=linked_experiment_id,
                norm_lang=norm_lang,
            )
        )
        graph_section = ProvenanceReportService._build_lineage_graph_section(sub_nodes, sub_edges)
        integrity_section, discrepancies = ProvenanceReportService._build_integrity_section(
            artifacts=artifacts,
            registry=registry,
            norm_lang=norm_lang,
        )

        raw_summary = registry.get("summary") if isinstance(registry.get("summary"), dict) else {}
        total_artifacts = int(_first_present(raw_summary.get("total_artifacts"), len(artifacts)))
        verified_artifacts = int(
            _first_present(
                raw_summary.get("verified_files"),
                raw_summary.get("verified_artifacts"),
                raw_summary.get("verified_count"),
                sum(1 for a in artifacts if _artifact_status(a) in _VERIFIED_STATUSES),
            )
        )
        artifact_registry_section = {
            "summary": dict(raw_summary) if raw_summary else {
                "total_artifacts": total_artifacts,
                "verified_artifacts": verified_artifacts,
                "file_backed_artifacts": integrity_section["summary"]["total_file_backed"],
                "discrepancy_count": len(discrepancies),
            },
            "artifacts": artifacts,
        }

        root_raw = lineage.get("root_raw_dataset") if isinstance(lineage.get("root_raw_dataset"), dict) else None
        root_dataset_id = _first_nonempty(
            root_raw.get("dataset_id") if root_raw else None,
            next((d["dataset_id"] for d in dataset_rows if d.get("is_root_raw")), None),
            dataset_rows[0]["dataset_id"] if dataset_rows else None,
        )
        active_dataset_id = _first_nonempty(
            next((d["dataset_id"] for d in dataset_rows if d.get("is_active_source")), None),
            entity_id if entity_type == "dataset" else None,
            dataset_rows[-1]["dataset_id"] if dataset_rows else None,
        )

        total_file_backed = integrity_section["summary"]["total_file_backed"]
        verified_file_backed = integrity_section["summary"]["verified_count"]
        narrative = ProvenanceReportService._build_executive_narrative(
            target_label=target_label,
            dataset_rows=dataset_rows,
            transformation_section=transformation_section,
            total_artifacts=total_artifacts,
            verified_artifacts=verified_file_backed if total_file_backed > 0 else verified_artifacts,
            total_file_backed=total_file_backed,
            discrepancy_count=len(discrepancies),
            linked_experiment_id=linked_experiment_id,
            norm_lang=norm_lang,
        )

        detected_seeds = ProvenanceReportService._detect_random_seeds(transformation_section)
        coverage_label = f"{verified_file_backed} / {total_file_backed}"
        repro_statement = (
            f"Bu veri kökeni raporu (`{report_id}`, şema v{REPORT_SCHEMA_VERSION}), SignalML köken grafiğinden (DAG) deterministik olarak oluşturulmuştur. "
            f"Dosya destekli artefaktların SHA-256 doğrulama kapsamı {coverage_label} olup "
            f"{len(discrepancies)} bütünlük uyuşmazlığı kayıt altına alınmıştır. "
            f"Tespit edilen rastgele tohum sayısı: {len(detected_seeds)}. "
            f"Model mimarisi, eğitim konfigürasyonu ve değerlendirme metrikleri için eşlik eden Makine Öğrenmesi Deney Kaydı (`{linked_experiment_id}`) incelenmelidir."
            if norm_lang == "tr"
            else f"This data provenance report (`{report_id}`, schema v{REPORT_SCHEMA_VERSION}) was deterministically compiled from the SignalML provenance DAG. "
            f"SHA-256 checksum verification covers {coverage_label} file-backed artifact(s), with {len(discrepancies)} discrepancy/discrepancies explicitly reported. "
            f"Detected deterministic random seeds across transformation steps: {len(detected_seeds)}. "
            f"For model layer architectures, training histories, and evaluation metrics, refer to the companion ML Experiment Record (`{linked_experiment_id}`)."
        )

        sections: Dict[str, Any] = {
            "report_identification": {
                "report_id": report_id,
                "report_type": PROVENANCE_REPORT_TYPE,
                "report_version": REPORT_SCHEMA_VERSION,
                "linked_experiment_id": linked_experiment_id,
                "project_id": project_id,
                "project_name": project_name,
                "target_entity": {
                    "type": entity_type,
                    "id": entity_id,
                    "label": target_label,
                    "node_kind": target_node_kind,
                    "stage": stage_label(target_node_kind, norm_lang),
                    "stage_index": target_node.get("stage"),
                },
                "root_dataset_id": root_dataset_id,
                "active_dataset_id": active_dataset_id,
                "model_ids": model_ids,
                "training_run_ids": training_run_ids,
                "clustering_ids": clustering_ids,
                "generated_at_utc": generated_at_utc,
                "language": norm_lang,
            },
            "executive_summary": {
                "narrative": narrative,
                "summary_metrics": {
                    "dataset_revisions": len(dataset_rows),
                    "transformation_steps": len(transformation_section["transformations"]),
                    "total_artifacts": total_artifacts,
                    "verified_artifacts": verified_artifacts,
                    "discrepancy_count": len(discrepancies),
                },
                "cross_references": {
                    "root_dataset_id": root_dataset_id,
                    "active_dataset_id": active_dataset_id,
                    "model_ids": model_ids,
                    "training_run_ids": training_run_ids,
                    "clustering_ids": clustering_ids,
                    "linked_experiment_id": linked_experiment_id,
                },
            },
            "dataset_provenance": {
                "dataset_count": len(dataset_rows),
                "datasets": dataset_rows,
            },
            "dataset_lineage": {
                "chain_length": len(dataset_lineage),
                "chain": dataset_lineage,
            },
            "processing_history": {
                "step_count": len(processing_history),
                "steps": processing_history,
            },
            "transformation_parameters": transformation_section,
            "provenance_lineage_graph": graph_section,
            "artifact_registry": artifact_registry_section,
            "data_integrity_and_checksums": integrity_section,
            "reproducibility_statement": {
                "report_id": report_id,
                "linked_experiment_id": linked_experiment_id,
                "schema_version": REPORT_SCHEMA_VERSION,
                "detected_seeds": detected_seeds,
                "checksum_coverage": {
                    "verified": verified_file_backed,
                    "total_file_backed": total_file_backed,
                    "label": coverage_label,
                    "ratio": (
                        round(verified_file_backed / total_file_backed, 4)
                        if total_file_backed > 0
                        else None
                    ),
                },
                "discrepancy_count": len(discrepancies),
                "companion_record": {
                    "record_type": "ml_experiment_record",
                    "experiment_id": linked_experiment_id,
                    "note": (
                        "Model mimarisi, eğitim konfigürasyonu ve değerlendirme metrikleri bu eşlik eden kayıttadır."
                        if norm_lang == "tr"
                        else "Model architecture, training configuration, and evaluation metrics reside in this companion record."
                    ),
                },
                "statement": repro_statement,
            },
        }

        report: Dict[str, Any] = sanitize_for_json({
            "schema_version": REPORT_SCHEMA_VERSION,
            "report_type": PROVENANCE_REPORT_TYPE,
            "report_id": report_id,
            "linked_experiment_id": linked_experiment_id,
            "lang": norm_lang,
            "generated_at_utc": generated_at_utc,
            "project_id": project_id,
            "project_name": project_name,
            "entity_type": entity_type,
            "entity_id": entity_id,
            "target_label": target_label,
            "target_node_kind": target_node_kind,
            "section_titles": dict(PROVENANCE_SECTION_TITLES[norm_lang]),
            "sections": sections,
            "artifact_registry": registry,
            "narrative": narrative,
        })
        report["markdown"] = ProvenanceReportService.render_markdown(report, lang=norm_lang)
        return report

    @staticmethod
    def render_markdown(report: Dict[str, Any], lang: str = "en") -> str:
        """Render a structured provenance report into clean academic Markdown (zero raw JSON dumps)."""
        norm_lang = normalize_lang(lang or report.get("lang"))
        is_tr = norm_lang == "tr"
        titles = PROVENANCE_SECTION_TITLES[norm_lang]
        sections = report.get("sections") or {}

        tbl_word = "Tablo" if is_tr else "Table"
        tbl_num = 0

        def _next_tbl(caption: str) -> str:
            nonlocal tbl_num
            tbl_num += 1
            return f"**{tbl_word} {tbl_num}.** {caption}"

        id_sec = sections.get("report_identification") or {}
        exec_sec = sections.get("executive_summary") or {}
        ds_sec = sections.get("dataset_provenance") or {}
        lin_sec = sections.get("dataset_lineage") or {}
        hist_sec = sections.get("processing_history") or {}
        tx_sec = sections.get("transformation_parameters") or {}
        dag_sec = sections.get("provenance_lineage_graph") or {}
        reg_sec = sections.get("artifact_registry") or {}
        int_sec = sections.get("data_integrity_and_checksums") or {}
        repro_sec = sections.get("reproducibility_statement") or {}

        target_ent = id_sec.get("target_entity") or {}
        target_label = report.get("target_label") or target_ent.get("label") or report.get("entity_id") or "—"
        report_title = (
            f"Hesaplamalı Yöntemler ve Köken Raporu: {target_label}"
            if is_tr
            else f"Computational Methods & Provenance Report: {target_label}"
        )
        gen_ts = report.get("generated_at_utc") or id_sec.get("generated_at_utc") or utc_now_iso()

        # Header block preserves exact Generated (UTC) / Oluşturulma (UTC) line contract
        lines: List[str] = [
            f"# {report_title}",
            "",
            f"- **{'Rapor ID' if is_tr else 'Report ID'}**: `{report.get('report_id') or id_sec.get('report_id') or '—'}`",
            f"- **{'Eşlik Eden Deney Kaydı' if is_tr else 'Linked Experiment ID'}**: `{report.get('linked_experiment_id') or id_sec.get('linked_experiment_id') or '—'}`",
            f"- **{'Proje ID' if is_tr else 'Project ID'}**: `{report.get('project_id') or id_sec.get('project_id') or '—'}`",
            f"- **{'Hedef Varlık' if is_tr else 'Target Entity'}**: `{report.get('entity_type') or target_ent.get('type') or '—'}` (`{report.get('entity_id') or target_ent.get('id') or '—'}`)",
            f"- **{'Aşama' if is_tr else 'Stage'}**: {target_ent.get('stage') or stage_label(str(report.get('target_node_kind') or ''), norm_lang)}",
            f"- **{'Oluşturulma (UTC)' if is_tr else 'Generated (UTC)'}**: `{gen_ts}`",
            "",
        ]

        # Section 1: Report Identification
        lines.extend([
            f"## {titles['report_identification']}",
            "",
            _next_tbl(
                "Rapor kimliği ve çapraz referans özet bilgileri."
                if is_tr
                else "Report identification and cross-reference metadata."
            ),
            "",
            "| Alan | Değer |" if is_tr else "| Field | Value |",
            "|---|---|",
            f"| {'Rapor ID' if is_tr else 'Report ID'} | `{format_md_cell(id_sec.get('report_id'))}` |",
            f"| {'Rapor Sürümü' if is_tr else 'Report Version'} | `{format_md_cell(id_sec.get('report_version') or report.get('schema_version'))}` |",
            f"| {'Rapor Tipi' if is_tr else 'Report Type'} | `{format_md_cell(id_sec.get('report_type') or PROVENANCE_REPORT_TYPE)}` |",
            f"| {'Eşlik Eden Deney Kaydı ID' if is_tr else 'Linked Experiment ID'} | `{format_md_cell(id_sec.get('linked_experiment_id'))}` |",
            f"| {'Proje ID' if is_tr else 'Project ID'} | `{format_md_cell(id_sec.get('project_id'))}` |",
            f"| {'Proje Adı' if is_tr else 'Project Name'} | {format_md_cell(id_sec.get('project_name'))} |",
            f"| {'Hedef Varlık' if is_tr else 'Target Entity'} | `{format_md_cell(target_ent.get('type'))}` / `{format_md_cell(target_ent.get('id'))}` — {format_md_cell(target_ent.get('label'))} |",
            f"| {'Hedef Aşama' if is_tr else 'Target Stage'} | {format_md_cell(target_ent.get('stage'))} |",
            f"| {'Kök Veri Seti ID' if is_tr else 'Root Dataset ID'} | `{format_md_cell(id_sec.get('root_dataset_id'))}` |",
            f"| {'Aktif Veri Seti ID' if is_tr else 'Active Dataset ID'} | `{format_md_cell(id_sec.get('active_dataset_id'))}` |",
            f"| {'Model ID Listesi' if is_tr else 'Model IDs'} | {format_md_cell(id_sec.get('model_ids'))} |",
            f"| {'Eğitim Çalıştırma ID Listesi' if is_tr else 'Training Run IDs'} | {format_md_cell(id_sec.get('training_run_ids'))} |",
            f"| {'Kümeleme ID Listesi' if is_tr else 'Clustering IDs'} | {format_md_cell(id_sec.get('clustering_ids'))} |",
            f"| {'Rapor Tarihi (UTC)' if is_tr else 'Report Date (UTC)'} | `{format_md_cell(str(gen_ts)[:10])}` |",
            "",
        ])

        # Section 2: Executive Summary
        sm = exec_sec.get("summary_metrics") or {}
        lines.extend([
            f"## {titles['executive_summary']}",
            "",
            str(exec_sec.get("narrative") or report.get("narrative") or "—"),
            "",
            _next_tbl(
                "Köken ve bütünlük özet göstergeleri."
                if is_tr
                else "Summary provenance and integrity metrics."
            ),
            "",
            "| Gösterge | Değer |" if is_tr else "| Metric | Value |",
            "|---|---:|",
            f"| {'Veri Seti Sürümleri' if is_tr else 'Dataset Revisions'} | {format_scalar(sm.get('dataset_revisions'))} |",
            f"| {'Dönüşüm Adımları' if is_tr else 'Transformation Steps'} | {format_scalar(sm.get('transformation_steps'))} |",
            f"| {'Toplam Artefakt' if is_tr else 'Total Artifacts'} | {format_scalar(sm.get('total_artifacts'))} |",
            f"| {'Doğrulanmış Artefakt' if is_tr else 'Verified Artifacts'} | {format_scalar(sm.get('verified_artifacts'))} |",
            f"| {'Uyuşmazlık Sayısı' if is_tr else 'Discrepancy Count'} | {format_scalar(sm.get('discrepancy_count'))} |",
            "",
        ])

        # Section 3: Dataset Provenance
        ds_rows = ds_sec.get("datasets") or []
        lines.extend([f"## {titles['dataset_provenance']}", ""])
        if ds_rows:
            lines.append(_next_tbl(
                "Köken grafiğindeki veri setlerinin şema, eksik değer ve doğrulama özeti."
                if is_tr
                else "Dataset provenance, schema, missingness, and checksum summary."
            ))
            lines.append("")
            if is_tr:
                lines.append("| Veri Seti ID | Artefakt ID | Ad | Aşama | Kaynak Dosya | Format | Boyut | Dtype | Sütun | Etiket | NaN / Inf / Oran | Sürüm | Dosya Boyutu | SHA-256 | Oluşturulma |")
            else:
                lines.append("| Dataset ID | Artifact ID | Name | Stage | Original File | Format | Shape | Dtype | Cols | Label Col | NaN / Inf / Ratio | Version | Size | SHA-256 | Created |")
            lines.append("|---|---|---|---|---|---|---:|---|---:|---|---|---|---:|---|---|")
            for d in ds_rows:
                mv = d.get("missing_values") or {}
                nan_s = format_scalar(mv.get("nan_count")) if mv.get("nan_count") is not None else "—"
                inf_s = format_scalar(mv.get("inf_count")) if mv.get("inf_count") is not None else "—"
                ratio_s = _format_missing_ratio(mv.get("missing_ratio"))
                sz_s = format_size_bytes(d["file_size_bytes"]) if d.get("file_size_bytes") is not None else "—"
                sha_s = f"`{d['sha256_checksum']}`" if d.get("sha256_checksum") else "—"
                lines.append(
                    f"| `{format_md_cell(d.get('dataset_id'))}` | `{format_md_cell(d.get('artifact_id'))}` | "
                    f"{format_md_cell(d.get('name'))} | {format_md_cell(d.get('stage_label'))} | "
                    f"{format_md_cell(d.get('original_filename'))} | `{format_md_cell(d.get('file_format'))}` | "
                    f"`{format_md_cell(d.get('shape'))}` | `{format_md_cell(d.get('dtype'))}` | "
                    f"{format_scalar(d.get('columns_count')) if d.get('columns_count') is not None else '—'} | "
                    f"`{format_md_cell(d.get('label_col'))}` | {nan_s} / {inf_s} / {ratio_s} | "
                    f"`{format_md_cell(d.get('data_version'))}` | {sz_s} | {sha_s} | "
                    f"`{format_md_cell(d.get('created_at'))}` |"
                )
            lines.append("")
        else:
            lines.append(("Bu varlık için veri seti kaydı bulunmamaktadır." if is_tr else "No datasets are linked in this entity's provenance subgraph.") + "\n")

        # Section 4: Dataset Lineage
        chain = lin_sec.get("chain") or []
        lines.extend([f"## {titles['dataset_lineage']}", ""])
        if chain:
            lines.append(_next_tbl(
                "Sıralı veri seti türetme zinciri (üst -> alt)."
                if is_tr
                else "Ordered dataset derivation lineage chain (parent -> child)."
            ))
            lines.append("")
            if is_tr:
                lines.append("| # | Üst Veri Seti | Veri Seti | Aşama | Boyut | Rol | Artefakt ID | Üst Artefakt ID |")
            else:
                lines.append("| # | Parent Dataset ID | Dataset ID | Stage | Shape | Role | Artifact ID | Parent Artifact ID |")
            lines.append("|---:|---|---|---|---:|---|---|---|")
            for item in chain:
                p_id = f"`{format_md_cell(item['parent_dataset_id'])}`" if item.get("parent_dataset_id") else "—"
                p_art = f"`{format_md_cell(item['parent_artifact_id'])}`" if item.get("parent_artifact_id") else "—"
                lines.append(
                    f"| {item.get('step_order', '')} | {p_id} | `{format_md_cell(item.get('dataset_id'))}` | "
                    f"{format_md_cell(item.get('stage_label'))} | `{format_md_cell(item.get('shape'))}` | "
                    f"{format_md_cell(item.get('role'))} | `{format_md_cell(item.get('artifact_id'))}` | {p_art} |"
                )
            lines.append("")
        else:
            lines.append(("Türetilmiş veri seti zinciri bulunmamaktadır." if is_tr else "No dataset derivation chain is present.") + "\n")

        # Section 5: Processing History
        p_steps = hist_sec.get("steps") or []
        lines.extend([f"## {titles['processing_history']}", ""])
        if p_steps:
            lines.append(_next_tbl(
                "Kronolojik işlem geçmişi ve model deney çapraz referansları."
                if is_tr
                else "Chronological processing history (ML nodes shown as cross-references only)."
            ))
            lines.append("")
            if is_tr:
                lines.append("| Adım | Aşama | Düğüm Tipi | Başlık | Giriş ID | Çıkış ID | Artefakt ID | Boyut | Oluşturulma | Özet |")
            else:
                lines.append("| Step | Stage | Node Kind | Title | Input IDs | Output ID | Artifact ID | Shape | Created | Summary |")
            lines.append("|---:|---|---|---|---|---|---|---|---|---|")
            for st in p_steps:
                in_ids = ", ".join(f"`{x}`" for x in (st.get("input_ids") or [])) or "—"
                sh = f"`{format_md_cell(st['shape'])}`" if st.get("shape") else "—"
                lines.append(
                    f"| {st.get('step_number', '')} | {format_md_cell(st.get('stage_label'))} | "
                    f"`{format_md_cell(st.get('node_kind'))}` | {format_md_cell(st.get('title'))} | "
                    f"{in_ids} | `{format_md_cell(st.get('output_id'))}` | `{format_md_cell(st.get('artifact_id'))}` | "
                    f"{sh} | `{format_md_cell(st.get('created_at'))}` | {format_md_cell(st.get('summary_text'))} |"
                )
            lines.append("")
        else:
            lines.append(("İşlem adımı bulunmamaktadır." if is_tr else "No processing steps recorded.") + "\n")

        # Section 6: Transformation Parameters
        lines.extend([f"## {titles['transformation_parameters']}", ""])
        if tx_sec.get("excluded_ml_details_note"):
            lines.extend([f"> {tx_sec['excluded_ml_details_note']}", ""])

        any_tx = False
        for pipe in tx_sec.get("signal_processing_pipelines") or []:
            any_tx = True
            psteps = pipe.get("pipeline_steps") or []
            lines.append(
                f"### {'Sinyal Ön İşleme Hattı' if is_tr else 'Signal Processing Pipeline'}: {pipe.get('title')} (`{pipe.get('dataset_id')}`)"
            )
            lines.append("")
            lines.append(_next_tbl(
                f"`{pipe.get('dataset_id')}` için sıralı sinyal ön işleme parametreleri."
                if is_tr
                else f"Ordered signal processing operations for `{pipe.get('dataset_id')}`."
            ))
            lines.append("")
            lines.append("| # | İşlem | Parametreler |" if is_tr else "| # | Operation | Parameters |")
            lines.append("|---:|---|---|")
            for ps in psteps:
                lines.append(
                    f"| {ps.get('step_index', '')} | `{format_md_cell(ps.get('operation'))}` | {format_md_cell(ps.get('params'))} |"
                )
            lines.append("")

        for srec in tx_sec.get("dataset_splits") or []:
            any_tx = True
            lines.append(f"### {'Veri Seti Bölme' if is_tr else 'Dataset Split'}: {srec.get('title')} (`{srec.get('dataset_id')}`)")
            lines.append("")
            lines.append(_next_tbl(
                f"`{srec.get('dataset_id')}` bölme parametreleri."
                if is_tr
                else f"Split configuration parameters for `{srec.get('dataset_id')}`."
            ))
            lines.append("")
            lines.append("| Parametre | Değer |" if is_tr else "| Parameter | Value |")
            lines.append("|---|---|")
            sinfo = srec.get("split_info") or {}
            if sinfo:
                for pk, pv in sinfo.items():
                    lines.append(f"| `{pk}` | {format_md_cell(pv)} |")
            else:
                lines.append("| — | — |")
            lines.append("")

        for brec in tx_sec.get("dataset_balancing") or []:
            any_tx = True
            lines.append(f"### {'Veri Seti Dengeleme' if is_tr else 'Dataset Balancing'}: {brec.get('title')} (`{brec.get('dataset_id')}`)")
            lines.append("")
            lines.append(_next_tbl(
                f"`{brec.get('dataset_id')}` dengeleme parametreleri."
                if is_tr
                else f"Balancing configuration parameters for `{brec.get('dataset_id')}`."
            ))
            lines.append("")
            lines.append("| Parametre | Değer |" if is_tr else "| Parameter | Value |")
            lines.append("|---|---|")
            binfo = brec.get("balance_info") or {}
            if binfo:
                for pk, pv in binfo.items():
                    lines.append(f"| `{pk}` | {format_md_cell(pv)} |")
            else:
                lines.append("| — | — |")
            lines.append("")

        for shrec in tx_sec.get("dataset_shuffles") or []:
            any_tx = True
            lines.append(f"### {'Veri Seti Karıştırma' if is_tr else 'Dataset Shuffle'}: {shrec.get('title')} (`{shrec.get('dataset_id')}`)")
            lines.append("")
            lines.append(_next_tbl(
                f"`{shrec.get('dataset_id')}` karıştırma parametreleri."
                if is_tr
                else f"Shuffle configuration parameters for `{shrec.get('dataset_id')}`."
            ))
            lines.append("")
            lines.append("| Parametre | Değer |" if is_tr else "| Parameter | Value |")
            lines.append("|---|---|")
            shf_info = shrec.get("shuffle_info") or {}
            if shf_info:
                for pk, pv in shf_info.items():
                    lines.append(f"| `{pk}` | {format_md_cell(pv)} |")
            else:
                lines.append("| — | — |")
            lines.append("")

        for frec in tx_sec.get("feature_extractions") or []:
            any_tx = True
            lines.append(f"### {'Özellik Çıkarımı' if is_tr else 'Feature Extraction'}: {frec.get('title')} (`{frec.get('feature_id')}`)")
            lines.append("")
            lines.append(_next_tbl(
                f"`{frec.get('feature_id')}` öznitelik çıkarım referansı."
                if is_tr
                else f"Feature extraction layer reference for `{frec.get('feature_id')}`."
            ))
            lines.append("")
            lines.append("| Parametre | Değer |" if is_tr else "| Parameter | Value |")
            lines.append("|---|---|")
            lines.append(f"| `layer_id` | `{format_md_cell(frec.get('layer_id'))}` |")
            lines.append(f"| `model_id` | `{format_md_cell(frec.get('model_id'))}` |")
            lines.append(f"| `dataset_id` | `{format_md_cell(frec.get('dataset_id'))}` |")
            lines.append(f"| `shape` | `{format_md_cell(frec.get('shape'))}` |")
            lines.append(f"| `linked_experiment_id` | `{format_md_cell(frec.get('linked_experiment_id'))}` |")
            lines.append("")

        for crec in tx_sec.get("clustering_operations") or []:
            any_tx = True
            lines.append(f"### {stage_label(str(crec.get('node_kind') or 'clustering'), norm_lang)}: {crec.get('title')} (`{crec.get('clustering_id')}`)")
            lines.append("")
            lines.append(_next_tbl(
                f"`{crec.get('clustering_id')}` algoritmik hiperparametreleri."
                if is_tr
                else f"Clustering algorithm and hyperparameters for `{crec.get('clustering_id')}`."
            ))
            lines.append("")
            lines.append("| Parametre | Değer |" if is_tr else "| Parameter | Value |")
            lines.append("|---|---|")
            if crec.get("algorithm") is not None:
                lines.append(f"| `algorithm` | `{format_md_cell(crec.get('algorithm'))}` |")
            for pk, pv in (crec.get("hyperparameters") or {}).items():
                if pk == "algorithm":
                    continue
                lines.append(f"| `{pk}` | {format_md_cell(pv)} |")
            lines.append("")

        for wrec in tx_sec.get("workflow_operations") or []:
            any_tx = True
            lines.append(f"### {'İş Akışı Veri Seti' if is_tr else 'Workflow Dataset'}: {wrec.get('title')} (`{wrec.get('dataset_id')}`)")
            lines.append("")
            lines.append(_next_tbl(
                f"`{wrec.get('dataset_id')}` iş akışı parametreleri."
                if is_tr
                else f"Workflow parameters for `{wrec.get('dataset_id')}`."
            ))
            lines.append("")
            lines.append("| Parametre | Değer |" if is_tr else "| Parameter | Value |")
            lines.append("|---|---|")
            wparams = wrec.get("parameters") or {}
            if wparams:
                for pk, pv in wparams.items():
                    lines.append(f"| `{pk}` | {format_md_cell(pv)} |")
            else:
                lines.append("| — | — |")
            lines.append("")

        if not any_tx:
            lines.append(("Bu köken zincirinde parametreli veri dönüşümü bulunmamaktadır." if is_tr else "No parameterized data transformations are present in this lineage.") + "\n")

        # Section 7: Provenance Lineage Graph (DAG)
        sg = dag_sec.get("subgraph") or {}
        sg_nodes = sg.get("nodes") or []
        sg_edges = sg.get("edges") or []
        sg_stages = dag_sec.get("stages") or []
        lines.extend([
            f"## {titles['provenance_lineage_graph']}",
            "",
            f"- **{'Düğüm Sayısı' if is_tr else 'Node Count'}**: `{dag_sec.get('node_count', len(sg_nodes))}`",
            f"- **{'Kenar Sayısı' if is_tr else 'Edge Count'}**: `{dag_sec.get('edge_count', len(sg_edges))}`",
            f"- **{'Aşama Sayısı' if is_tr else 'Stage Count'}**: `{len(sg_stages)}`",
            "",
        ])
        if sg_stages:
            lines.append(_next_tbl(
                "Köken grafiğinin aşama bazlı düğüm dağılımı."
                if is_tr
                else "Stage distribution of nodes in the canonical provenance DAG."
            ))
            lines.append("")
            lines.append("| Aşama | Düğüm Sayısı | Düğüm Türleri |" if is_tr else "| Stage | Node Count | Node Kinds |")
            lines.append("|---:|---:|---|")
            for st_info in sg_stages:
                lines.append(
                    f"| {st_info.get('stage', 0)} | {st_info.get('node_count', 0)} | {format_md_cell(st_info.get('node_kinds'))} |"
                )
            lines.append("")
        if sg_nodes:
            node_alias: Dict[str, str] = {}
            lines.append("```mermaid")
            lines.append("flowchart LR")
            for n_idx, n in enumerate(sg_nodes):
                nid = str(n.get("id") or f"n{n_idx}")
                alias = f"N{n_idx}"
                node_alias[nid] = alias
                lbl = _safe_mermaid_label(f"{n.get('label') or n.get('entity_id') or nid}")
                lines.append(f'    {alias}["{lbl}"]')
            for e in sg_edges:
                s_alias = node_alias.get(str(e.get("source") or ""))
                t_alias = node_alias.get(str(e.get("target") or ""))
                if s_alias and t_alias:
                    rel = _safe_mermaid_label(str(e.get("relation") or e.get("label") or ""), 24)
                    lines.append(f'    {s_alias} -->|"{rel}"| {t_alias}')
            lines.append("```")
            lines.append("")
        if sg_edges:
            lines.append(_next_tbl(
                "Yönlü köken kenar listesi (DAG)."
                if is_tr
                else "Directed edge list of the canonical provenance DAG."
            ))
            lines.append("")
            lines.append("| Kaynak | İlişki | Hedef |" if is_tr else "| Source | Relation | Target |")
            lines.append("|---|---|---|")
            for e in sg_edges:
                lines.append(
                    f"| `{format_md_cell(e.get('source'))}` | `{format_md_cell(e.get('relation'))}` | `{format_md_cell(e.get('target'))}` |"
                )
            lines.append("")

        # Section 8: Artifact Registry
        reg_summary = reg_sec.get("summary") or {}
        reg_artifacts = reg_sec.get("artifacts") or []
        lines.extend([f"## {titles['artifact_registry']}", ""])
        if reg_summary:
            lines.append(
                f"- **{'Toplam Artefakt' if is_tr else 'Total Artifacts'}**: `{format_scalar(_first_present(reg_summary.get('total_artifacts'), len(reg_artifacts)))}`"
            )
            verified_sum = _first_present(
                reg_summary.get("verified_files"),
                reg_summary.get("verified_artifacts"),
                reg_summary.get("verified_count"),
            )
            if verified_sum is not None:
                lines.append(
                    f"- **{'Doğrulanmış Artefakt' if is_tr else 'Verified Artifacts'}**: `{format_scalar(verified_sum)}`"
                )
            if reg_summary.get("file_backed_artifacts") is not None:
                lines.append(
                    f"- **{'Dosya Destekli Artefakt' if is_tr else 'File-Backed Artifacts'}**: `{format_scalar(reg_summary['file_backed_artifacts'])}`"
                )
            if reg_summary.get("total_size_bytes") is not None:
                lines.append(
                    f"- **{'Toplam Boyut' if is_tr else 'Total Size'}**: {format_size_bytes(reg_summary['total_size_bytes'])}"
                )
            lines.append("")
        if reg_artifacts:
            lines.append(_next_tbl(
                "Kayıtlı veri, özellik, model ve kümeleme artefakt envanteri."
                if is_tr
                else "Registered provenance artifact inventory."
            ))
            lines.append("")
            if is_tr:
                lines.append("| Artefakt ID | Tür | Ad | Varlık | Dosya Yolu | Format | Boyut | Durum |")
            else:
                lines.append("| Artifact ID | Type | Name | Entity | Path | Format | Size | Status |")
            lines.append("|---|---|---|---|---|---|---:|---|")
            for art in reg_artifacts:
                ent_ref = f"{art.get('entity_type') or '—'}:{art.get('entity_id') or '—'}"
                path_val = _first_nonempty(art.get("relative_path"), art.get("file_path"), art.get("path"))
                fmt_val = _first_nonempty(art.get("data_type"), art.get("file_format"), art.get("format"))
                sz_val = _artifact_size(art)
                lines.append(
                    f"| `{format_md_cell(art.get('artifact_id'))}` | `{format_md_cell(_artifact_type(art))}` | "
                    f"{format_md_cell(_artifact_name(art))} | `{format_md_cell(ent_ref)}` | "
                    f"`{format_md_cell(path_val)}` | `{format_md_cell(fmt_val)}` | "
                    f"{format_size_bytes(sz_val) if sz_val is not None else '—'} | "
                    f"`{format_md_cell(_artifact_status(art))}` |"
                )
            lines.append("")
        else:
            lines.append(("Kayıtlı artefakt bulunmamaktadır." if is_tr else "No artifacts registered.") + "\n")

        # Section 9: Data Integrity & Checksums
        audit_entries = int_sec.get("audit_entries") or []
        discs = int_sec.get("discrepancies") or []
        int_sum = int_sec.get("summary") or {}
        lines.extend([
            f"## {titles['data_integrity_and_checksums']}",
            "",
            f"- **{'Denetlenen Dosya Destekli Artefakt' if is_tr else 'File-Backed Artifacts Audited'}**: `{format_scalar(int_sum.get('total_file_backed', len(audit_entries)))}`",
            f"- **{'Doğrulanan' if is_tr else 'Verified'}**: `{format_scalar(int_sum.get('verified_count', 0))}`",
            f"- **{'Eksik' if is_tr else 'Missing'}**: `{format_scalar(int_sum.get('missing_count', 0))}`",
            f"- **{'Uyuşmazlık' if is_tr else 'Discrepancies'}**: `{format_scalar(int_sum.get('discrepancy_count', len(discs)))}`",
            "",
        ])
        if audit_entries:
            lines.append(_next_tbl(
                "Dosya destekli artefaktların SHA-256 doğrulama denetim tablosu."
                if is_tr
                else "Cryptographic SHA-256 integrity audit table for file-backed artifacts."
            ))
            lines.append("")
            if is_tr:
                lines.append("| Artefakt ID | Ad | Tür | Dosya Mevcut | Durum | Dosya Boyutu | SHA-256 |")
            else:
                lines.append("| Artifact ID | Name | Type | File Exists | Status | Size | SHA-256 |")
            lines.append("|---|---|---|---|---|---:|---|")
            for row in audit_entries:
                exists_val = row.get("file_exists")
                if exists_val is True:
                    exists_txt = "Evet" if is_tr else "Yes"
                elif exists_val is False:
                    exists_txt = "Hayır" if is_tr else "No"
                else:
                    exists_txt = "—"
                sz_txt = format_size_bytes(row["file_size_bytes"]) if row.get("file_size_bytes") is not None else "—"
                sha_txt = f"`{row['sha256']}`" if row.get("sha256") else "—"
                lines.append(
                    f"| `{format_md_cell(row.get('artifact_id'))}` | {format_md_cell(row.get('artifact_name'))} | "
                    f"`{format_md_cell(row.get('artifact_type'))}` | {exists_txt} | "
                    f"`{format_md_cell(row.get('integrity_status'))}` | {sz_txt} | {sha_txt} |"
                )
            lines.append("")
        else:
            lines.append(("Dosya destekli artefakt bulunmamaktadır." if is_tr else "No file-backed artifacts were present for checksum auditing.") + "\n")

        lines.append(f"### {'Tespit Edilen Bütünlük Uyuşmazlıkları' if is_tr else 'Flagged Integrity Discrepancies'}")
        lines.append("")
        if discs:
            lines.append(_next_tbl(
                "Açıkça raporlanan veri bütünlüğü uyuşmazlıkları."
                if is_tr
                else "Explicitly surfaced data integrity discrepancies."
            ))
            lines.append("")
            lines.append("| Artefakt ID | Ad | Tür | Durum | Açıklama |" if is_tr else "| Artifact ID | Name | Type | Status | Detail |")
            lines.append("|---|---|---|---|---|")
            for d in discs:
                lines.append(
                    f"| `{format_md_cell(d.get('artifact_id'))}` | {format_md_cell(d.get('artifact_name'))} | "
                    f"`{format_md_cell(d.get('artifact_type'))}` | `{format_md_cell(d.get('integrity_status'))}` | "
                    f"{format_md_cell(d.get('detail'))} |"
                )
            lines.append("")
        else:
            lines.append(
                (
                    f"Denetlenen {len(audit_entries)} dosya destekli artefakt genelinde 0 bütünlük uyuşmazlığı tespit edildi."
                    if is_tr
                    else f"0 integrity discrepancies detected across {len(audit_entries)} audited file-backed artifact(s)."
                )
                + "\n"
            )

        # Section 10: Reproducibility Statement
        seeds = repro_sec.get("detected_seeds") or []
        cov = repro_sec.get("checksum_coverage") or {}
        lines.extend([
            f"## {titles['reproducibility_statement']}",
            "",
            str(repro_sec.get("statement") or ""),
            "",
            f"- **{'Rapor ID' if is_tr else 'Report ID'}**: `{format_md_cell(repro_sec.get('report_id') or report.get('report_id'))}`",
            f"- **{'Eşlik Eden Deney Kaydı' if is_tr else 'Companion ML Experiment Record'}**: `{format_md_cell(repro_sec.get('linked_experiment_id') or report.get('linked_experiment_id'))}`",
            f"- **{'Doğrulama Özeti Kapsamı' if is_tr else 'Checksum Verification Coverage'}**: `{format_md_cell(cov.get('label') or '0 / 0')}`",
            "",
        ])
        if seeds:
            lines.append(_next_tbl(
                "Dönüşüm adımlarında tespit edilen deterministik rastgele tohumlar."
                if is_tr
                else "Deterministic random seeds detected across transformation steps."
            ))
            lines.append("")
            lines.append("| Adım | Varlık ID | İşlem | Parametre | Değer |" if is_tr else "| Step | Entity ID | Stage | Parameter | Seed Value |")
            lines.append("|---:|---|---|---|---|")
            for sd in seeds:
                lines.append(
                    f"| {sd.get('step_number', '')} | `{format_md_cell(sd.get('entity_id'))}` | "
                    f"`{format_md_cell(sd.get('node_kind'))}` | `{format_md_cell(sd.get('param_name'))}` | "
                    f"`{format_md_cell(sd.get('value'))}` |"
                )
            lines.append("")

        return "\n".join(lines).strip() + "\n"
