"""
Lineage, Research Flow DAG, Provenance Reporting, and Raw Signal Alignment/Export Service.

Provides:
  - Project-wide Research Flow DAG across raw files, datasets, preprocessing, splits,
    balancing, models, training runs, extracted features, clusterings, sub-clusterings,
    and merged clusterings.
  - Entity-specific upstream provenance subgraphs, chronological step lists, and
    academic Methods & Provenance reports (Markdown + JSON).
  - Exact hop-by-hop row alignment from any clustering/sub-clustering run back to its
    root raw dataset (or any ancestor signal dataset), with full retroactive fallback
    for legacy datasets that lack `source_row_indices`.
  - Raw/ancestor signal export joined with cluster assignments, probabilities,
    ground truth, and extra metadata columns as CSV or compressed NPZ.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from app.core.config import DATASETS_DIR, resolve_storage_path
from app.core.database import get_db_connection
from app.core.responses import sanitize_for_json
from app.services.data_manager import DataManager
from app.services.reporting.provenance_report import ProvenanceReportService


VALID_ENTITY_TYPES = ("clustering", "dataset", "feature", "training_run", "model")

_STAGE_LABELS = {
    "raw_file": "Raw Source File",
    "raw_dataset": "Raw Dataset",
    "signal_processing": "Signal Processing",
    "signal_processed": "Signal Processing",
    "split": "Dataset Split",
    "balance": "Dataset Balancing",
    "balanced": "Dataset Balancing",
    "shuffle": "Dataset Shuffle",
    "shuffled": "Dataset Shuffle",
    "workflow_dataset": "Workflow Dataset",
    "model": "Model Architecture",
    "training_run": "Model Training",
    "feature_extraction": "Feature Extraction",
    "feature_dataset": "Feature Dataset",
    "clustering": "Clustering",
    "subclustering": "Sub-Clustering",
    "merged_clustering": "Merged Clustering",
}

_STAGE_LABELS_TR = {
    "raw_file": "Ham Kaynak Dosya",
    "raw_dataset": "Ham Veri Seti",
    "signal_processing": "Sinyal İşleme",
    "signal_processed": "Sinyal İşleme",
    "split": "Veri Seti Bölme",
    "balance": "Veri Seti Dengeleme",
    "balanced": "Veri Seti Dengeleme",
    "shuffle": "Veri Seti Karıştırma",
    "shuffled": "Veri Seti Karıştırma",
    "workflow_dataset": "İş Akışı Veri Seti",
    "model": "Model Mimarisi",
    "training_run": "Model Eğitimi",
    "feature_extraction": "Özellik Çıkarımı",
    "feature_dataset": "Özellik Veri Seti",
    "clustering": "Kümeleme",
    "subclustering": "Alt Kümeleme",
    "merged_clustering": "Birleştirilmiş Kümeleme",
}


def _normalize_lang(lang: Optional[str]) -> str:
    val = str(lang or "en").strip().lower()
    return "tr" if val.startswith("tr") else "en"


def _stage_label(kind: str, lang: str = "en") -> str:
    table = _STAGE_LABELS_TR if _normalize_lang(lang) == "tr" else _STAGE_LABELS
    return table.get(kind, kind.replace("_", " ").title())


def _safe_json_loads(raw: Any, default: Any = None) -> Any:
    if raw is None:
        return default if default is not None else {}
    if isinstance(raw, (dict, list)):
        return raw
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return default if default is not None else {}
        try:
            return json.loads(s)
        except Exception:
            return default if default is not None else {}
    return default if default is not None else {}


def _raw_file_node_id(filename: str) -> str:
    digest = hashlib.sha1(filename.encode("utf-8")).hexdigest()[:12]
    return f"raw_file:{digest}"


_NON_FIXED_CLUSTER_ALGOS = frozenset(
    {"dbscan", "hdbscan", "optics", "meanshift", "affinity_propagation"}
)


def _format_shape(rows: Optional[int], cols: Optional[int]) -> Optional[str]:
    if rows is None:
        return None
    if cols is not None and cols > 0:
        return f"{int(rows)} × {int(cols)}"
    return f"{int(rows)}"


def _resolve_clustering_counts(
    c_row: Dict[str, Any],
    params: Dict[str, Any],
    metrics: Dict[str, Any],
) -> Tuple[Optional[int], Optional[int], int]:
    """Resolves `(n_clusters, n_samples, noise_count)` from metrics/params or result NPZ labels."""

    def _to_nonneg_int(val: Any) -> Optional[int]:
        if val is None or isinstance(val, bool):
            return None
        try:
            iv = int(val)
            return iv if iv >= 0 else None
        except (TypeError, ValueError):
            return None

    n_clusters: Optional[int] = None
    for cand in (
        metrics.get("n_clusters"),
        metrics.get("num_clusters"),
        params.get("n_clusters"),
        params.get("n_components"),
    ):
        parsed = _to_nonneg_int(cand)
        if parsed is not None:
            n_clusters = parsed
            break

    n_samples: Optional[int] = None
    for cand in (
        metrics.get("n_samples"),
        metrics.get("num_samples"),
    ):
        parsed = _to_nonneg_int(cand)
        if parsed is not None:
            n_samples = parsed
            break

    noise_count = _to_nonneg_int(metrics.get("noise_count")) or 0
    algo = str(c_row.get("algorithm") or "").strip().lower()
    run_kind = str(c_row.get("run_kind") or "standard").strip().lower()

    if (
        n_clusters is None
        or algo in _NON_FIXED_CLUSTER_ALGOS
        or run_kind != "standard"
    ):
        rpath = resolve_storage_path(c_row.get("result_path"))
        if rpath and rpath.exists():
            try:
                with np.load(str(rpath), allow_pickle=False) as npz:
                    if "cluster_labels" in npz.files:
                        labels = np.asarray(npz["cluster_labels"], dtype=np.int64).reshape(-1)
                        n_samples = int(len(labels))
                        label_map: Dict[str, str] = {}
                        if "cluster_label_map_json" in npz.files:
                            try:
                                raw_lm = npz["cluster_label_map_json"].item()
                                if isinstance(raw_lm, (bytes, np.bytes_)):
                                    raw_lm = raw_lm.decode("utf-8", errors="replace")
                                parsed_lm = json.loads(str(raw_lm))
                                if isinstance(parsed_lm, dict):
                                    label_map = {str(k): str(v).strip() for k, v in parsed_lm.items() if v is not None}
                            except Exception:
                                label_map = {}

                        def _is_noise_id(uid: int) -> bool:
                            mapped = label_map.get(str(uid), "").strip().lower()
                            if mapped:
                                return mapped in ("noise", "noise (-1)", "gürültü", "gürültü (-1)") or mapped.endswith(".noise")
                            return uid == -1

                        uniq_ids = [int(u) for u in np.unique(labels)]
                        noise_ids = [u for u in uniq_ids if _is_noise_id(u)]
                        n_clusters = len([u for u in uniq_ids if not _is_noise_id(u)])
                        noise_count = int(np.sum(np.isin(labels, noise_ids))) if noise_ids else 0
            except Exception:
                pass

    return n_clusters, n_samples, noise_count


def _resolve_dataset_npz_path(record: Dict[str, Any]) -> Optional[Path]:
    fpath = resolve_storage_path(record.get("file_path"))
    if fpath and fpath.exists():
        return fpath
    ds_id = str(record.get("id") or record.get("dataset_id") or "")
    proj_id = str(record.get("project_id") or "")
    if ds_id and proj_id:
        cand = DATASETS_DIR / proj_id / f"{ds_id}.npz"
        if cand.exists():
            return cand
    return None


def _decode_str_array(arr: Any) -> List[str]:
    out: List[str] = []
    for item in arr:
        if isinstance(item, (bytes, np.bytes_)):
            out.append(item.decode("utf-8", errors="replace"))
        else:
            out.append(str(item))
    return out


def _dataset_kind_to_node_kind(kind: str) -> str:
    mapping = {
        "raw_dataset": "raw_dataset",
        "signal_processed": "signal_processing",
        "split": "split",
        "balanced": "balance",
        "shuffled": "shuffle",
        "feature_dataset": "feature_dataset",
        "workflow_dataset": "workflow_dataset",
    }
    return mapping.get(kind, "raw_dataset")


def _extract_signal_columns(meta: Dict[str, Any], seq_len: int) -> List[str]:
    candidates = []
    ps = meta.get("pipeline_state")
    if isinstance(ps, dict) and isinstance(ps.get("sequence_columns"), list):
        candidates.append(ps["sequence_columns"])
    if isinstance(meta.get("sequence_columns"), list):
        candidates.append(meta["sequence_columns"])
    if isinstance(meta.get("columns"), list):
        candidates.append(meta["columns"])
    for cand in candidates:
        if len(cand) == seq_len:
            return [str(c) for c in cand]
    return [f"raw_s{i}" for i in range(seq_len)]


def _sanitize_slug(text: str, fallback: str = "export") -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text or "").strip()).strip("._-")
    return clean[:64] if clean else fallback


class LineageService:
    """Builds project research flow DAGs, entity lineage reports, and raw signal alignments."""

    @staticmethod
    def _is_reset_training_run(run_row: Dict[str, Any]) -> bool:
        """Returns True if the training run explicitly reset model weights before training."""
        cfg = _safe_json_loads(run_row.get("config_json"), {})
        if isinstance(cfg, dict) and bool(cfg.get("reset_weights")):
            return True
        ev = _safe_json_loads(run_row.get("evaluation_json"), {})
        if isinstance(ev, dict):
            ts = ev.get("training_summary")
            if isinstance(ts, dict) and bool(ts.get("weights_reset_before_training")):
                return True
        return False

    @staticmethod
    def _extract_model_reset_timestamps(model_row: Optional[Dict[str, Any]]) -> List[str]:
        """Extracts sorted, deduplicated ISO timestamps when model weights were reset or rebuilt."""
        if not model_row:
            return []
        summary = _safe_json_loads(model_row.get("summary_json"), {})
        if not isinstance(summary, dict):
            return []
        ts_set = set()
        raw_list = summary.get("weights_reset_timestamps")
        if isinstance(raw_list, list):
            for item in raw_list:
                if isinstance(item, str) and item.strip():
                    ts_set.add(item.strip())
        last_ts = summary.get("last_weights_reset_at")
        if isinstance(last_ts, str) and last_ts.strip():
            ts_set.add(last_ts.strip())
        return sorted(ts_set)

    @staticmethod
    def _filter_model_runs_for_downstream(
        model_row: Optional[Dict[str, Any]],
        model_runs: List[Dict[str, Any]],
        downstream_created_at: Optional[str] = None,
        pinned_run_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Resolves the effective training run(s) backing a downstream artifact (feature or IDEC clustering),
        respecting explicit training-run pins, reset-weights runs, and standalone reset/rebuild timestamps.
        """
        if pinned_run_id is not None:
            pin = str(pinned_run_id).strip()
            if pin == "":
                return []
        else:
            pin = None

        if not model_runs:
            return []

        sorted_runs = sorted(
            model_runs,
            key=lambda r: (str(r.get("created_at") or ""), str(r.get("id") or "")),
        )
        reset_timestamps = LineageService._extract_model_reset_timestamps(model_row)

        # Explicit non-empty pin: walk backwards along contiguous resume chain
        if pin is not None:
            idx: Optional[int] = None
            for i, r in enumerate(sorted_runs):
                if str(r.get("id")) == pin:
                    idx = i
                    break
            if idx is not None:
                chain: List[Dict[str, Any]] = [sorted_runs[idx]]
                curr_idx = idx
                while curr_idx > 0:
                    curr = sorted_runs[curr_idx]
                    curr_cfg = _safe_json_loads(curr.get("config_json"), {})
                    if (
                        not (isinstance(curr_cfg, dict) and bool(curr_cfg.get("resume", False)))
                        or LineageService._is_reset_training_run(curr)
                    ):
                        break
                    prev_idx: Optional[int] = None
                    for j in range(curr_idx - 1, -1, -1):
                        if str(sorted_runs[j].get("status") or "").lower() in ("completed", "stopped"):
                            prev_idx = j
                            break
                    if prev_idx is None:
                        break
                    prev = sorted_runs[prev_idx]
                    prev_ts = str(prev.get("created_at") or "")
                    curr_ts = str(curr.get("created_at") or "")
                    if any(prev_ts < rt <= curr_ts for rt in reset_timestamps):
                        break
                    chain.append(prev)
                    curr_idx = prev_idx
                return list(reversed(chain))
            # If pinned_run_id was deleted from DB, fall through to timestamp-based logic.

        # Timestamp + reset-boundary resolution (legacy / unpinned)
        ds_ts = str(downstream_created_at or "").strip()
        if ds_ts:
            eligible = [r for r in sorted_runs if str(r.get("created_at") or "") <= ds_ts]
            if not eligible:
                return []
        else:
            eligible = list(sorted_runs)

        preferred = [
            r for r in eligible if str(r.get("status") or "").lower() in ("completed", "stopped")
        ]
        candidates = preferred or eligible

        applicable_resets = [rt for rt in reset_timestamps if (not ds_ts) or rt <= ds_ts]
        if applicable_resets:
            latest_reset_ts = applicable_resets[-1]
            candidates = [r for r in candidates if str(r.get("created_at") or "") >= latest_reset_ts]
            if not candidates:
                return []

        for k in range(len(candidates) - 1, -1, -1):
            if LineageService._is_reset_training_run(candidates[k]):
                candidates = candidates[k:]
                break

        return candidates

    @staticmethod
    def resolve_latest_effective_training_run_id(
        model_id: str,
        as_of_ts: Optional[str] = None,
    ) -> str:
        """
        Resolves the latest effective training run ID for `model_id` (optionally as of `as_of_ts`).
        Returns "" when the model has no effective training run (untrained or reset since last run).
        """
        if not model_id:
            return ""
        with get_db_connection() as conn:
            m_row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
            model_row = dict(m_row) if m_row else None
            run_rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM training_runs WHERE model_id = ? ORDER BY created_at ASC",
                    (model_id,),
                ).fetchall()
            ]
        effective = LineageService._filter_model_runs_for_downstream(
            model_row=model_row,
            model_runs=run_rows,
            downstream_created_at=as_of_ts,
            pinned_run_id=None,
        )
        return str(effective[-1]["id"]) if effective else ""

    @staticmethod
    def _extract_model_architecture(model_row: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extracts full layer-by-layer architecture metadata (shapes, activations,
        parameter counts, trainability, inbound links, and layer config) by merging
        `summary_json` and `graph_json` safely for both modern and legacy model records.
        """
        graph = _safe_json_loads(model_row.get("graph_json"), {})
        summary = _safe_json_loads(model_row.get("summary_json"), {})
        if not isinstance(graph, dict):
            graph = {}
        if not isinstance(summary, dict):
            summary = {}

        graph_nodes = [n for n in (graph.get("nodes") or []) if isinstance(n, dict)]
        graph_links = graph.get("links") or []
        summary_layers = [l for l in (summary.get("layers") or []) if isinstance(l, dict)]

        node_by_id: Dict[str, Dict[str, Any]] = {}
        for gn in graph_nodes:
            nid = str(gn.get("id", "")).strip()
            if nid:
                node_by_id[nid] = gn

        # Reconstruct directed node connections from LiteGraph links or dict links
        inbound_node_ids: Dict[str, List[str]] = {}
        connections: List[Dict[str, str]] = []
        for lnk in graph_links:
            src_id: Optional[str] = None
            tgt_id: Optional[str] = None
            if isinstance(lnk, (list, tuple)) and len(lnk) >= 5:
                src_id = str(lnk[1])
                tgt_id = str(lnk[3])
            elif isinstance(lnk, dict):
                if lnk.get("source") is not None and lnk.get("target") is not None:
                    src_id = str(lnk["source"])
                    tgt_id = str(lnk["target"])
                elif lnk.get("origin_id") is not None and lnk.get("target_id") is not None:
                    src_id = str(lnk["origin_id"])
                    tgt_id = str(lnk["target_id"])
            if src_id and tgt_id:
                inbound_node_ids.setdefault(tgt_id, [])
                if src_id not in inbound_node_ids[tgt_id]:
                    inbound_node_ids[tgt_id].append(src_id)
                connections.append({"source_node_id": src_id, "target_node_id": tgt_id})

        def _clean_layer_props(props: Dict[str, Any]) -> Dict[str, Any]:
            cleaned: Dict[str, Any] = {}
            skip_keys = {"code", "custom_name"}
            for k, v in (props or {}).items():
                if k in skip_keys or v is None or v == "" or v == []:
                    continue
                if isinstance(v, (dict, list)) and len(json.dumps(sanitize_for_json(v))) > 240:
                    continue
                cleaned[str(k)] = v
            return cleaned

        def _strip_batch_dim(shp: Any) -> Any:
            if isinstance(shp, (list, tuple)):
                if not shp:
                    return shp
                if all(isinstance(x, (list, tuple)) for x in shp):
                    return [_strip_batch_dim(sub) for sub in shp]
                items = list(shp)
                if len(items) >= 2 and items[0] in (None, -1, "None", "none", "?"):
                    return items[1:]
                return items
            return shp

        def _format_single_shape(sub: Any) -> str:
            cleaned = _strip_batch_dim(sub)
            if not isinstance(cleaned, (list, tuple)):
                return str(cleaned)
            dims = ["None" if d in (None, -1, "None") else str(d) for d in cleaned]
            if len(dims) == 1:
                return f"({dims[0]},)"
            return "(" + ", ".join(dims) + ")"

        def _format_shape_val(shp: Any) -> Optional[str]:
            if shp is None:
                return None
            if isinstance(shp, str):
                s = shp.strip()
                if not s:
                    return None

                def _clean_match(m: re.Match) -> str:
                    inner = m.group(1)
                    parts = [p.strip() for p in inner.split(",") if p.strip() != ""]
                    if len(parts) >= 2 and parts[0] in ("None", "none", "-1", "?"):
                        parts = parts[1:]
                    if not parts:
                        return "()"
                    if len(parts) == 1:
                        return f"({parts[0]},)"
                    return "(" + ", ".join(parts) + ")"

                if s.startswith("[") and s.endswith("]") and ("[" in s[1:-1] or "(" in s[1:-1]):
                    inner_matches = list(re.finditer(r"[\(\[]([^\(\)\[\]]+)[\)\]]", s[1:-1]))
                    if inner_matches:
                        return ", ".join(_clean_match(m) for m in inner_matches)
                return re.sub(r"[\(\[]([^\(\)\[\]]+)[\)\]]", _clean_match, s)
            if isinstance(shp, (list, tuple)):
                if not shp:
                    return None
                if all(isinstance(x, (list, tuple)) for x in shp):
                    return ", ".join(_format_single_shape(sub) for sub in shp)
                return _format_single_shape(shp)
            return str(shp)

        # First pass: collect output shapes & names by node_id
        output_shape_by_node: Dict[str, Any] = {}
        name_by_node: Dict[str, str] = {}
        for sl in summary_layers:
            nid = str(sl.get("node_id") or "").strip()
            lname = str(sl.get("layer_name") or sl.get("name") or sl.get("custom_name") or nid)
            if nid:
                name_by_node[nid] = lname
                if sl.get("output_shape") is not None:
                    output_shape_by_node[nid] = sl.get("output_shape")

        for gn in graph_nodes:
            nid = str(gn.get("id", "")).strip()
            if not nid:
                continue
            props = gn.get("properties") if isinstance(gn.get("properties"), dict) else {}
            if nid not in name_by_node:
                name_by_node[nid] = str(props.get("custom_name") or gn.get("title") or gn.get("type") or nid)
            if nid not in output_shape_by_node and props.get("shape"):
                output_shape_by_node[nid] = str(props.get("shape"))

        architecture_layers: List[Dict[str, Any]] = []
        if summary_layers:
            for idx, sl in enumerate(summary_layers, 1):
                nid = str(sl.get("node_id") or "").strip()
                gn = node_by_id.get(nid, {})
                props = gn.get("properties") if isinstance(gn.get("properties"), dict) else {}
                raw_type = str(sl.get("layer_type") or gn.get("type") or "Layer")
                clean_type = raw_type.split("/", 1)[-1] if "/" in raw_type else raw_type
                in_nids = inbound_node_ids.get(nid, [])
                inbound_names = [name_by_node.get(i_nid, i_nid) for i_nid in in_nids]

                if sl.get("input_shape") is not None:
                    in_shape = sl.get("input_shape")
                elif in_nids:
                    in_shapes = [output_shape_by_node.get(i_nid) for i_nid in in_nids if output_shape_by_node.get(i_nid) is not None]
                    in_shape = in_shapes[0] if len(in_shapes) == 1 else (in_shapes if in_shapes else None)
                elif clean_type.lower() == "input":
                    in_shape = sl.get("output_shape")
                else:
                    in_shape = None

                activation = sl.get("activation") or props.get("activation")
                cfg = _clean_layer_props(props)
                if sl.get("input_source"):
                    cfg.setdefault("input_source", sl.get("input_source"))
                if sl.get("channels"):
                    cfg.setdefault("channels", sl.get("channels"))

                architecture_layers.append({
                    "index": idx,
                    "node_id": nid or str(idx),
                    "name": str(sl.get("layer_name") or sl.get("name") or f"layer_{idx}"),
                    "custom_name": str(sl.get("custom_name") or props.get("custom_name") or ""),
                    "layer_type": clean_type,
                    "input_shape": _format_shape_val(in_shape),
                    "output_shape": _format_shape_val(sl.get("output_shape")),
                    "activation": str(activation) if activation not in (None, "") else None,
                    "params": int(sl.get("params") or 0),
                    "trainable": bool(sl.get("trainable", True)),
                    "inbound_layers": inbound_names,
                    "config": cfg,
                })
        else:
            for idx, gn in enumerate(graph_nodes, 1):
                nid = str(gn.get("id", idx))
                props = gn.get("properties") if isinstance(gn.get("properties"), dict) else {}
                raw_type = str(gn.get("type") or "Layer")
                clean_type = raw_type.split("/", 1)[-1] if "/" in raw_type else raw_type
                in_nids = inbound_node_ids.get(nid, [])
                inbound_names = [name_by_node.get(i_nid, i_nid) for i_nid in in_nids]
                architecture_layers.append({
                    "index": idx,
                    "node_id": nid,
                    "name": str(props.get("custom_name") or gn.get("title") or f"{clean_type}_{nid}"),
                    "custom_name": str(props.get("custom_name") or ""),
                    "layer_type": clean_type,
                    "input_shape": _format_shape_val(props.get("shape")) if clean_type.lower() == "input" else None,
                    "output_shape": _format_shape_val(props.get("shape")) if clean_type.lower() == "input" else None,
                    "activation": str(props.get("activation")) if props.get("activation") not in (None, "") else None,
                    "params": 0,
                    "trainable": clean_type.lower() != "input",
                    "inbound_layers": inbound_names,
                    "config": _clean_layer_props(props),
                })

        trainable_params = int(model_row.get("trainable_params") or summary.get("trainable_params") or 0)
        non_trainable_params = int(model_row.get("non_trainable_params") or summary.get("non_trainable_params") or 0)
        total_params = int(summary.get("total_params") or (trainable_params + non_trainable_params))

        raw_input_shapes = summary.get("input_shapes")
        if raw_input_shapes is None and summary.get("input_shape") is not None:
            raw_input_shapes = [summary.get("input_shape")]
        raw_output_shapes = summary.get("output_shapes")
        if raw_output_shapes is None and summary.get("output_shape") is not None:
            raw_output_shapes = [summary.get("output_shape")]

        input_shapes = [_strip_batch_dim(s) for s in raw_input_shapes] if isinstance(raw_input_shapes, (list, tuple)) else []
        output_shapes = [_strip_batch_dim(s) for s in raw_output_shapes] if isinstance(raw_output_shapes, (list, tuple)) else []

        return {
            "layer_count": len(architecture_layers),
            "layer_types": [l["layer_type"] for l in architecture_layers],
            "architecture_layers": architecture_layers,
            "connections": connections,
            "input_shapes": input_shapes or [],
            "output_shapes": output_shapes or [],
            "total_params": total_params,
            "trainable_params": trainable_params,
            "non_trainable_params": non_trainable_params,
        }

    @staticmethod
    def get_project_research_flow(project_id: str) -> Dict[str, Any]:
        """
        Queries all artifacts in a project and builds a typed, staged DAG
        connecting raw files -> datasets -> preprocessing/splits/balancing ->
        models/training -> feature extraction -> clustering -> subclustering/merges.
        """
        with get_db_connection() as conn:
            proj = conn.execute("SELECT id, name FROM projects WHERE id = ?", (project_id,)).fetchone()
            if not proj:
                raise ValueError(f"Project '{project_id}' not found.")

            ds_rows = [dict(r) for r in conn.execute(
                "SELECT * FROM datasets WHERE project_id = ? ORDER BY created_at ASC", (project_id,)
            ).fetchall()]
            model_rows = [dict(r) for r in conn.execute(
                "SELECT * FROM models WHERE project_id = ? ORDER BY created_at ASC", (project_id,)
            ).fetchall()]
            run_rows = [dict(r) for r in conn.execute(
                "SELECT * FROM training_runs WHERE project_id = ? ORDER BY created_at ASC", (project_id,)
            ).fetchall()]
            feat_rows = [dict(r) for r in conn.execute(
                "SELECT * FROM features WHERE project_id = ? ORDER BY created_at ASC", (project_id,)
            ).fetchall()]
            clust_rows = [dict(r) for r in conn.execute(
                "SELECT * FROM clusterings WHERE project_id = ? ORDER BY created_at ASC", (project_id,)
            ).fetchall()]
            wf_rows = [dict(r) for r in conn.execute(
                "SELECT * FROM workflows WHERE project_id = ? ORDER BY created_at ASC", (project_id,)
            ).fetchall()]

        nodes: List[Dict[str, Any]] = []
        node_ids: set = set()
        edges: List[Dict[str, Any]] = []
        edge_keys: set = set()

        def _add_node(node: Dict[str, Any]) -> None:
            nid = node["id"]
            if nid not in node_ids:
                node_ids.add(nid)
                nodes.append(node)

        def _add_edge(source: str, target: str, relation: str, label: str = "") -> None:
            if not source or not target or source == target:
                return
            key = (source, target, relation)
            if key in edge_keys:
                return
            edge_keys.add(key)
            edges.append({
                "id": f"e:{source}->{target}:{relation}",
                "source": source,
                "target": target,
                "relation": relation,
                "label": label or relation.replace("_", " "),
            })

        ds_by_id: Dict[str, Dict[str, Any]] = {str(d["id"]): d for d in ds_rows}
        model_by_id: Dict[str, Dict[str, Any]] = {str(m["id"]): m for m in model_rows}
        feat_by_id: Dict[str, Dict[str, Any]] = {str(f["id"]): f for f in feat_rows}
        clust_by_id: Dict[str, Dict[str, Any]] = {str(c["id"]): c for c in clust_rows}

        raw_files_seen: Dict[str, str] = {}
        derived_dataset_targets: List[Dict[str, Any]] = []

        # 1. Datasets (Stage 0 raw_file, Stage 1 raw_dataset, Stage 2 derived, Stage 4 feature_dataset)
        for d in ds_rows:
            ds_id = str(d["id"])
            meta = _safe_json_loads(d.get("metadata_json"), {})
            lineage = DataManager.resolve_full_dataset_lineage(ds_id)
            self_entry = lineage[-1] if lineage else {
                "kind": "raw_dataset",
                "parent_dataset_id": None,
                "parent_link_type": None,
                "is_feature_dataset": False,
                "original_filename": meta.get("original_filename"),
            }
            kind = self_entry.get("kind", "raw_dataset")
            node_kind = _dataset_kind_to_node_kind(kind)
            parent_ds_id = self_entry.get("parent_dataset_id")
            parent_link_type = self_entry.get("parent_link_type")

            if node_kind == "raw_dataset":
                stage = 1
            elif node_kind == "feature_dataset":
                stage = 5
            else:
                stage = 2

            params: Dict[str, Any] = {}
            badges: List[str] = []
            subtitle_parts: List[str] = []

            if d.get("label_col"):
                params["label_col"] = d["label_col"]
            if meta.get("original_filename"):
                params["original_filename"] = meta["original_filename"]

            if node_kind == "signal_processing":
                steps = meta.get("pipeline") or []
                params["pipeline_steps"] = steps
                subtitle_parts.append(f"{len(steps)} signal op(s)")
                badges.append("Processed")
            elif node_kind == "split":
                sinfo = meta.get("split_info") or {}
                params["split_info"] = sinfo
                role = sinfo.get("split_role", "split")
                subtitle_parts.append(f"Split: {role}")
                if sinfo.get("seed") is not None:
                    subtitle_parts.append(f"seed={sinfo['seed']}")
                badges.append(str(role).upper())
            elif node_kind == "balance":
                binfo = meta.get("balance_info") or {}
                params["balance_info"] = binfo
                strat = binfo.get("strategy", "balanced")
                subtitle_parts.append(f"Balance: {strat}")
                if binfo.get("n_synthetic"):
                    badges.append(f"{binfo['n_synthetic']} synth")
                badges.append(str(strat))
            elif node_kind == "shuffle":
                shf_info = meta.get("shuffle_info") or {}
                params["shuffle_info"] = shf_info
                n_shuf = shf_info.get("n_shuffles", 1)
                subtitle_parts.append(f"Shuffle: {n_shuf}x")
                if shf_info.get("seed") is not None:
                    subtitle_parts.append(f"seed={shf_info['seed']}")
                badges.append(str(shf_info.get("mode") or "full"))
                badges.append(f"{n_shuf}x")
            elif node_kind == "feature_dataset":
                feat_id = meta.get("source_feature_id") or meta.get("feature_id")
                if feat_id:
                    params["source_feature_id"] = feat_id
                subtitle_parts.append("Saved feature dataset")
                badges.append("Features")
            elif node_kind == "workflow_dataset":
                subtitle_parts.append("Workflow output")
                badges.append("Workflow")
            else:
                if meta.get("original_filename"):
                    subtitle_parts.append(str(meta["original_filename"]))
                badges.append(str(d.get("file_format") or "npz").upper())

            shape_str = _format_shape(d.get("row_count"), d.get("col_count"))
            ds_node = {
                "id": f"dataset:{ds_id}",
                "entity_id": ds_id,
                "entity_type": "dataset",
                "node_kind": node_kind,
                "label": str(d.get("name") or ds_id),
                "subtitle": " · ".join(subtitle_parts) if subtitle_parts else _STAGE_LABELS.get(node_kind, "Dataset"),
                "stage": stage,
                "created_at": d.get("created_at"),
                "params": params,
                "metrics": meta.get("stats") if isinstance(meta.get("stats"), dict) else {},
                "badges": badges,
                "shape": shape_str,
            }
            _add_node(ds_node)

            # Virtual Stage 0 raw_file node for root datasets with original_filename
            if node_kind == "raw_dataset" and not parent_ds_id:
                orig_fn = str(meta.get("original_filename") or "").strip()
                if orig_fn:
                    rf_id = _raw_file_node_id(orig_fn)
                    if orig_fn not in raw_files_seen:
                        raw_files_seen[orig_fn] = rf_id
                        _add_node({
                            "id": rf_id,
                            "entity_id": orig_fn,
                            "entity_type": "raw_file",
                            "node_kind": "raw_file",
                            "label": Path(orig_fn).name,
                            "subtitle": orig_fn,
                            "stage": 0,
                            "created_at": d.get("created_at"),
                            "params": {"original_filename": orig_fn, "file_format": d.get("file_format")},
                            "metrics": {},
                            "badges": ["Raw File"],
                            "shape": None,
                        })
                    _add_edge(rf_id, f"dataset:{ds_id}", "ingested_as", "ingest")

            # Link dataset -> parent dataset or feature
            if node_kind == "feature_dataset":
                feat_id = str(meta.get("source_feature_id") or meta.get("feature_id") or "").strip()
                if feat_id and feat_id in feat_by_id:
                    _add_edge(f"feature:{feat_id}", f"dataset:{ds_id}", "saved_as_dataset", "save as dataset")
                elif parent_ds_id and parent_ds_id in ds_by_id:
                    _add_edge(f"dataset:{parent_ds_id}", f"dataset:{ds_id}", "derived_from", "derive")
            elif parent_ds_id and parent_ds_id in ds_by_id:
                rel = parent_link_type or "derived_from"
                lbl = {
                    "signal_processing": "preprocess",
                    "split": "split",
                    "balance": "balance",
                    "shuffle": "shuffle",
                    "workflow": "workflow",
                }.get(rel, "derive")
                _add_edge(f"dataset:{parent_ds_id}", f"dataset:{ds_id}", rel, lbl)

            if node_kind != "raw_dataset":
                derived_dataset_targets.append({
                    "entity_type": "dataset",
                    "entity_id": ds_id,
                    "node_id": f"dataset:{ds_id}",
                    "label": ds_node["label"],
                    "subtitle": ds_node["subtitle"],
                    "node_kind": node_kind,
                    "created_at": d.get("created_at"),
                })

        # 2. Models (Stage 3 — Model Architecture precedes Model Training)
        for m in model_rows:
            mid = str(m["id"])
            arch = LineageService._extract_model_architecture(m)
            total_params = arch["total_params"]
            _add_node({
                "id": f"model:{mid}",
                "entity_id": mid,
                "entity_type": "model",
                "node_kind": "model",
                "label": str(m.get("name") or mid),
                "subtitle": f"{m.get('task_type') or 'model'} · {arch['layer_count']} layers",
                "stage": 3,
                "created_at": m.get("created_at"),
                "params": {
                    "task_type": m.get("task_type"),
                    "layer_count": arch["layer_count"],
                    "layer_types": arch["layer_types"],
                    "trainable_params": arch["trainable_params"],
                    "non_trainable_params": arch["non_trainable_params"],
                    "input_shapes": arch["input_shapes"],
                    "output_shapes": arch["output_shapes"],
                    "architecture_layers": arch["architecture_layers"],
                    "connections": arch["connections"],
                },
                "metrics": {
                    "total_params": total_params,
                    "trainable_params": arch["trainable_params"],
                    "non_trainable_params": arch["non_trainable_params"],
                    "input_shape": arch["input_shapes"][0] if len(arch["input_shapes"]) == 1 else (arch["input_shapes"] or None),
                    "output_shape": arch["output_shapes"][0] if len(arch["output_shapes"]) == 1 else (arch["output_shapes"] or None),
                },
                "badges": [str(m.get("task_type") or "model")],
                "shape": f"{total_params:,} params" if total_params else None,
            })

        # Index training runs by model_id for downstream feature/IDEC linking
        runs_by_model: Dict[str, List[Dict[str, Any]]] = {}
        for tr in run_rows:
            runs_by_model.setdefault(str(tr.get("model_id") or ""), []).append(tr)

        def _select_model_runs_for_downstream(
            mid: str,
            downstream_created_at: Optional[str],
            pinned_run_id: Optional[str] = None,
        ) -> List[Dict[str, Any]]:
            return LineageService._filter_model_runs_for_downstream(
                model_row=model_by_id.get(mid),
                model_runs=runs_by_model.get(mid) or [],
                downstream_created_at=downstream_created_at,
                pinned_run_id=pinned_run_id,
            )

        # 3. Training Runs (Stage 4 — Model Training comes after Model Architecture)
        for tr in run_rows:
            tid = str(tr["id"])
            mid = str(tr.get("model_id") or "")
            ds_id = str(tr.get("dataset_id") or "")
            cfg = _safe_json_loads(tr.get("config_json"), {})
            hist = _safe_json_loads(tr.get("history_json"), {})
            eval_res = _safe_json_loads(tr.get("evaluation_json"), {})

            final_metrics: Dict[str, Any] = {}
            if isinstance(hist, dict):
                for mk, mv in hist.items():
                    if isinstance(mv, list) and mv:
                        final_metrics[f"final_{mk}"] = mv[-1]
            if isinstance(eval_res, dict):
                for ek, ev in eval_res.items():
                    if isinstance(ev, (int, float, str, bool)):
                        final_metrics[ek] = ev

            model_name = model_by_id.get(mid, {}).get("name") or mid[:8]
            epochs = cfg.get("epochs")
            lr = cfg.get("learning_rate")
            sub_parts = [str(tr.get("status") or "unknown")]
            if epochs is not None:
                sub_parts.append(f"{epochs} ep")
            if lr is not None:
                sub_parts.append(f"lr={lr}")

            _add_node({
                "id": f"training_run:{tid}",
                "entity_id": tid,
                "entity_type": "training_run",
                "node_kind": "training_run",
                "label": f"Train: {model_name}",
                "subtitle": " · ".join(sub_parts),
                "stage": 4,
                "created_at": tr.get("created_at"),
                "params": cfg,
                "metrics": final_metrics,
                "badges": [str(tr.get("status") or "unknown")],
                "shape": f"{epochs} epochs" if epochs is not None else None,
            })
            if ds_id and ds_id in ds_by_id:
                _add_edge(f"dataset:{ds_id}", f"training_run:{tid}", "trained_on", "train data")
            if mid and mid in model_by_id:
                _add_edge(f"model:{mid}", f"training_run:{tid}", "trains_model", "architecture")

        # 4. Feature Extractions (Stage 5)
        for f in feat_rows:
            fid = str(f["id"])
            mid = str(f.get("model_id") or "")
            ds_id = str(f.get("dataset_id") or "")
            layer_id = str(f.get("layer_id") or "")
            shape_val = _safe_json_loads(f.get("shape_json"), [])
            sample_cnt = int(f.get("sample_count") or 0)
            feat_dim = int(f.get("feature_dim") or 0)
            model_name = model_by_id.get(mid, {}).get("name") or (mid[:8] if mid else "Model")

            feat_params: Dict[str, Any] = {
                "model_id": mid,
                "dataset_id": ds_id,
                "layer_id": layer_id,
                "shape": shape_val,
            }
            if f.get("training_run_id") is not None:
                feat_params["training_run_id"] = f.get("training_run_id")
            if f.get("model_weights_sha256") is not None:
                feat_params["model_weights_sha256"] = f.get("model_weights_sha256")

            _add_node({
                "id": f"feature:{fid}",
                "entity_id": fid,
                "entity_type": "feature",
                "node_kind": "feature_extraction",
                "label": f"Features ({layer_id or 'layer'})",
                "subtitle": f"{model_name} · dim={feat_dim}",
                "stage": 5,
                "created_at": f.get("created_at"),
                "params": feat_params,
                "metrics": {
                    "sample_count": sample_cnt,
                    "feature_dim": feat_dim,
                },
                "badges": [layer_id] if layer_id else ["Features"],
                "shape": _format_shape(sample_cnt, feat_dim),
            })
            if mid and mid in model_by_id:
                linked_runs = _select_model_runs_for_downstream(
                    mid,
                    f.get("created_at"),
                    pinned_run_id=f.get("training_run_id"),
                )
                if linked_runs:
                    for lr_row in linked_runs:
                        _add_edge(f"training_run:{lr_row['id']}", f"feature:{fid}", "extracts_features", "trained model")
                else:
                    _add_edge(f"model:{mid}", f"feature:{fid}", "extracts_features", "model")
            if ds_id and ds_id in ds_by_id:
                _add_edge(f"dataset:{ds_id}", f"feature:{fid}", "feature_input_dataset", "input signals")

        # 5. Clusterings, Sub-clusterings, Merged Clusterings (Stage 6 & 7+)
        clustering_targets: List[Dict[str, Any]] = []
        for c in clust_rows:
            cid = str(c["id"])
            algo = str(c.get("algorithm") or "clustering")
            run_kind = str(c.get("run_kind") or "standard").strip().lower()
            h_depth = int(c.get("hierarchy_depth") or 0)
            params = _safe_json_loads(c.get("params_json"), {})
            metrics = _safe_json_loads(c.get("metrics_json"), {})
            parent_cid = str(c.get("parent_clustering_id") or "").strip() or None
            parent_clusters = _safe_json_loads(c.get("parent_clusters_json"), None)

            if run_kind == "subcluster":
                node_kind = "subclustering"
                stage = 6 + max(1, h_depth)
            elif run_kind in ("merged", "merge", "cluster_merge", "subcluster_merge"):
                node_kind = "merged_clustering"
                stage = 6 + max(1, h_depth)
            else:
                node_kind = "clustering"
                stage = 6

            n_clusters, n_samples, noise_count = _resolve_clustering_counts(c, params, metrics)
            sil = metrics.get("silhouette_score")
            custom_name = params.get("name")
            label = (
                str(custom_name).strip()
                if custom_name
                else (f"{algo.upper()} ({n_clusters} cl)" if n_clusters is not None else algo.upper())
            )

            sub_parts = [algo.upper()]
            if n_clusters is not None:
                sub_parts.append(f"{n_clusters} cl")
            if isinstance(sil, (int, float)):
                sub_parts.append(f"sil={sil:.3f}")

            badges = [algo.upper()]
            if run_kind != "standard":
                badges.append(run_kind)
            if h_depth > 0:
                badges.append(f"depth {h_depth}")

            node_params = {
                **params,
                "algorithm": algo,
                "source_type": c.get("source_type"),
                "source_id": c.get("source_id"),
                "run_kind": run_kind,
                "hierarchy_depth": h_depth,
                "parent_clusters": parent_clusters,
            }
            if n_clusters is not None:
                node_params["n_clusters"] = n_clusters

            node_metrics = dict(metrics)
            if n_clusters is not None and node_metrics.get("n_clusters") is None:
                node_metrics["n_clusters"] = n_clusters
            if n_samples is not None and node_metrics.get("n_samples") is None:
                node_metrics["n_samples"] = n_samples
            if noise_count > 0 and node_metrics.get("noise_count") is None:
                node_metrics["noise_count"] = noise_count

            if n_samples is not None and n_clusters is not None:
                shape_str = f"{n_samples} × {n_clusters} cl"
            elif n_samples is not None:
                shape_str = f"{n_samples} samples"
            elif n_clusters is not None:
                shape_str = f"{n_clusters} cl"
            else:
                shape_str = None

            c_node = {
                "id": f"clustering:{cid}",
                "entity_id": cid,
                "entity_type": "clustering",
                "node_kind": node_kind,
                "label": label,
                "subtitle": " · ".join(sub_parts),
                "stage": stage,
                "created_at": c.get("created_at"),
                "params": node_params,
                "metrics": node_metrics,
                "badges": badges,
                "shape": shape_str,
            }
            _add_node(c_node)

            # Connect clustering to its parent clustering or source dataset/feature
            if parent_cid and parent_cid in clust_by_id:
                rel = "subcluster_of" if node_kind == "subclustering" else "merged_from"
                lbl = f"split {parent_clusters}" if (node_kind == "subclustering" and parent_clusters) else rel.replace("_", " ")
                _add_edge(f"clustering:{parent_cid}", f"clustering:{cid}", rel, lbl)

            src_type = str(c.get("source_type") or "").strip().lower()
            src_id = str(c.get("source_id") or "").strip()
            if not parent_cid:
                if src_type in ("features", "feature") and src_id in feat_by_id:
                    _add_edge(f"feature:{src_id}", f"clustering:{cid}", "clustered_from", "features")
                elif src_type in ("dataset", "processed") and src_id in ds_by_id:
                    _add_edge(f"dataset:{src_id}", f"clustering:{cid}", "clustered_from", "dataset")

            # Also link IDEC model if specified
            idec_model_id = str(params.get("model_id") or "").strip()
            if idec_model_id and idec_model_id in model_by_id:
                idec_runs = _select_model_runs_for_downstream(
                    idec_model_id,
                    c.get("created_at"),
                    pinned_run_id=params.get("training_run_id"),
                )
                if idec_runs:
                    for ir in idec_runs:
                        _add_edge(f"training_run:{ir['id']}", f"clustering:{cid}", "idec_model", "IDEC trained")
                else:
                    _add_edge(f"model:{idec_model_id}", f"clustering:{cid}", "idec_model", "IDEC model")

            clustering_targets.append({
                "entity_type": "clustering",
                "entity_id": cid,
                "node_id": f"clustering:{cid}",
                "label": c_node["label"],
                "subtitle": c_node["subtitle"],
                "node_kind": node_kind,
                "created_at": c.get("created_at"),
            })

        focus_targets = sorted(
            clustering_targets + derived_dataset_targets,
            key=lambda x: str(x.get("created_at") or ""),
            reverse=True,
        )

        summary = {
            "project_name": proj["name"],
            "raw_file_count": len(raw_files_seen),
            "dataset_count": len(ds_rows),
            "model_count": len(model_rows),
            "training_run_count": len(run_rows),
            "feature_count": len(feat_rows),
            "clustering_count": len(clust_rows),
            "workflow_count": len(wf_rows),
            "total_nodes": len(nodes),
            "total_edges": len(edges),
        }

        return sanitize_for_json({
            "project_id": project_id,
            "summary": summary,
            "nodes": nodes,
            "edges": edges,
            "focus_targets": focus_targets,
        })

    @staticmethod
    def _lookup_entity_project_and_active_dataset(
        entity_type: str, entity_id: str
    ) -> Tuple[str, Optional[str]]:
        from app.services.clustering_service import ClusteringService

        table_map = {
            "clustering": "clusterings",
            "dataset": "datasets",
            "feature": "features",
            "training_run": "training_runs",
            "model": "models",
        }
        tbl = table_map[entity_type]
        with get_db_connection() as conn:
            row = conn.execute(f"SELECT * FROM {tbl} WHERE id = ?", (entity_id,)).fetchone()
            if not row:
                raise ValueError(f"{entity_type} '{entity_id}' not found.")
            rec = dict(row)
            project_id = str(rec["project_id"])

            active_ds_id: Optional[str] = None
            if entity_type == "dataset":
                active_ds_id = entity_id
            elif entity_type == "feature":
                active_ds_id = str(rec.get("dataset_id") or "") or None
            elif entity_type == "training_run":
                active_ds_id = str(rec.get("dataset_id") or "") or None
            elif entity_type == "clustering":
                active_ds_id = ClusteringService._resolve_dataset_id(
                    str(rec.get("source_type") or ""), str(rec.get("source_id") or "")
                )
            elif entity_type == "model":
                tr = conn.execute(
                    "SELECT dataset_id FROM training_runs WHERE model_id = ? ORDER BY created_at DESC LIMIT 1",
                    (entity_id,),
                ).fetchone()
                if tr and tr["dataset_id"]:
                    active_ds_id = str(tr["dataset_id"])

        return project_id, active_ds_id

    @staticmethod
    def _format_md_cell(val: Any, max_len: int = 240) -> str:
        if val is None:
            return "—"
        if isinstance(val, bool):
            return "true" if val else "false"
        if isinstance(val, int):
            return f"{val:,}"
        if isinstance(val, float):
            if not np.isfinite(val):
                return str(val)
            if val == 0.0:
                return "0"
            if abs(val) < 1e-4 or abs(val) >= 1e6:
                return f"{val:.4e}"
            return f"{val:.6g}"
        if isinstance(val, (list, tuple)):
            if not val:
                return "—"
            if all(not isinstance(x, (dict, list, tuple)) for x in val):
                s = ", ".join(LineageService._format_md_cell(x, max_len=60) for x in val[:20])
                if len(val) > 20:
                    s += f", … (+{len(val) - 20})"
            else:
                s = json.dumps(sanitize_for_json(val), ensure_ascii=False)
        elif isinstance(val, dict):
            if not val:
                return "—"
            parts = [
                f"{k}={LineageService._format_md_cell(v, max_len=80)}"
                for k, v in list(val.items())[:12]
                if v not in (None, "", [], {})
            ]
            if len(val) > 12:
                parts.append(f"… (+{len(val) - 12})")
            s = "; ".join(parts) if parts else "—"
        else:
            s = str(val)
        s = s.replace("\r", " ").replace("\n", " ").replace("|", "\\|").strip()
        if len(s) > max_len:
            s = s[: max_len - 1].rstrip() + "…"
        return s or "—"

    @staticmethod
    def _build_step_summary_text(node: Dict[str, Any], lang: str = "en") -> str:
        is_tr = _normalize_lang(lang) == "tr"
        nk = node.get("node_kind", "")
        params = node.get("params") or {}
        metrics = node.get("metrics") or {}
        shape = node.get("shape")
        label = node.get("label") or node.get("entity_id") or ""

        if nk == "raw_file":
            fname = params.get("original_filename") or label
            return (
                f"Ham kaynak sinyal dosyası `{fname}` deney köken zincirinin başlangıç noktası olarak kaydedildi."
                if is_tr
                else f"Source signal archive `{fname}` was ingested as the origin of the provenance chain."
            )
        if nk == "raw_dataset":
            sh = shape or ("bilinmeyen boyut" if is_tr else "unspecified shape")
            return (
                f"'{label}' ham veri seti ({sh}) yapılandırılmış sinyal matrisi olarak sisteme kaydedildi."
                if is_tr
                else f"Raw dataset '{label}' ({sh}) was registered as a structured one-dimensional signal matrix."
            )
        if nk == "signal_processing":
            steps = params.get("pipeline_steps") or []
            op_names = [str(s.get("op") or s.get("type") or s.get("name") or "op") for s in steps if isinstance(s, dict)]
            ops_str = ", ".join(op_names) if op_names else ("yok" if is_tr else "none")
            sh = shape or ("işlenmiş sinyaller" if is_tr else "processed signals")
            return (
                f"Sinyal ön işleme hattında {len(steps)} ardışık dönüşüm ([{ops_str}]) uygulanarak {sh} boyutunda veri seti üretildi."
                if is_tr
                else f"A {len(steps)}-stage signal preprocessing pipeline ([{ops_str}]) was applied, yielding {sh}."
            )
        if nk == "split":
            sinfo = params.get("split_info") or {}
            role = sinfo.get("split_role", "split")
            return (
                f"'{role}' alt kümesi ({shape or '—'}) oluşturuldu (tohum={sinfo.get('seed')}, karıştırma={sinfo.get('shuffle')}, tabakalama={sinfo.get('stratify_applied')})."
                if is_tr
                else f"Partitioned dataset into the '{role}' subset ({shape or '—'}) with seed={sinfo.get('seed')}, shuffle={sinfo.get('shuffle')}, and stratify={sinfo.get('stratify_applied')}."
            )
        if nk == "balance":
            binfo = params.get("balance_info") or {}
            return (
                f"Sınıf dengesizliği '{binfo.get('strategy', 'unknown')}' stratejisi ile {binfo.get('balance_columns') or []} kolonları üzerinden giderildi "
                f"(tohum={binfo.get('seed')}, n_önce={binfo.get('n_before')}, n_sonra={binfo.get('n_after')}, sentetik={binfo.get('n_synthetic', 0)})."
                if is_tr
                else f"Class distribution was balanced via '{binfo.get('strategy', 'unknown')}' on columns {binfo.get('balance_columns') or []} "
                f"(seed={binfo.get('seed')}, n_before={binfo.get('n_before')}, n_after={binfo.get('n_after')}, n_synthetic={binfo.get('n_synthetic', 0)})."
            )
        if nk == "shuffle":
            shf_info = params.get("shuffle_info") or {}
            return (
                f"Örnek sırası '{shf_info.get('mode', 'full')}' modunda {shf_info.get('n_shuffles', 1)} kez karıştırıldı "
                f"(tohum={shf_info.get('seed')}, taşınan={shf_info.get('moved_count')}, ortalama yer değiştirme={shf_info.get('displacement_mean')})."
                if is_tr
                else f"Sample ordering was permuted {shf_info.get('n_shuffles', 1)} time(s) under mode='{shf_info.get('mode', 'full')}' "
                f"(seed={shf_info.get('seed')}, moved_count={shf_info.get('moved_count')}, displacement_mean={shf_info.get('displacement_mean')})."
            )
        if nk == "model":
            return (
                f"'{label}' {params.get('task_type') or 'sinir ağı'} mimarisi {params.get('layer_count', 0)} katman ile tanımlandı ({shape or '0 params'})."
                if is_tr
                else f"Constructed {params.get('task_type') or 'neural'} architecture '{label}' comprising {params.get('layer_count', 0)} layer(s) ({shape or '0 params'})."
            )
        if nk == "training_run":
            status = (node.get("badges") or [""])[0]
            return (
                f"Model {params.get('epochs', '?')} epok boyunca optimize edildi "
                f"(yığın boyutu={params.get('batch_size', '?')}, optimizasyon={params.get('optimizer', '?')}, öğrenme oranı={params.get('learning_rate', '?')}, durum={status})."
                if is_tr
                else f"Model parameters were optimized for {params.get('epochs', '?')} epoch(s) "
                f"(batch_size={params.get('batch_size', '?')}, optimizer={params.get('optimizer', '?')}, lr={params.get('learning_rate', '?')}, status={status})."
            )
        if nk == "feature_extraction":
            return (
                f"'{params.get('layer_id', '?')}' katmanından gizli öznitelik temsilleri çıkarıldı ({shape or 'bilinmeyen boyut'})."
                if is_tr
                else f"Latent feature representations were extracted from layer '{params.get('layer_id', '?')}' ({shape or 'unspecified shape'})."
            )
        if nk == "feature_dataset":
            return (
                f"Çıkarılan öznitelikler '{label}' veri seti olarak kalıcı hale getirildi ({shape or '—'})."
                if is_tr
                else f"Extracted representations were persisted as feature dataset '{label}' ({shape or '—'})."
            )
        if nk in ("clustering", "subclustering", "merged_clustering"):
            algo = str(params.get("algorithm", "clustering")).upper()
            n_cl = metrics.get("n_clusters")
            if n_cl is None:
                n_cl = metrics.get("num_clusters")
            if n_cl is None:
                n_cl = params.get("n_clusters")
            if n_cl is None:
                n_cl = params.get("n_components")
            sil = metrics.get("silhouette_score")
            if is_tr:
                kind_tr = {"clustering": "kümeleme", "subclustering": "alt kümeleme", "merged_clustering": "birleştirilmiş kümeleme"}.get(nk, nk)
                detail_parts: List[str] = []
                if n_cl is not None:
                    detail_parts.append(f"küme sayısı={n_cl}")
                if isinstance(sil, (int, float)):
                    detail_parts.append(f"Silhouette={sil:.4f}")
                detail_txt = f" ({', '.join(detail_parts)})" if detail_parts else ""
                return f"{algo} algoritması ile doğrudan öznitelik/sinyal uzayında {kind_tr} gerçekleştirildi{detail_txt}."
            detail_parts = []
            if n_cl is not None:
                detail_parts.append(f"n_clusters={n_cl}")
            if isinstance(sil, (int, float)):
                detail_parts.append(f"Silhouette={sil:.4f}")
            detail_txt = f" ({', '.join(detail_parts)})" if detail_parts else ""
            return f"Performed {nk} via {algo} directly on the feature/signal space{detail_txt}."
        return str(node.get("subtitle") or label or "")

    @staticmethod
    def _build_methods_narrative(
        target_node: Dict[str, Any],
        steps: List[Dict[str, Any]],
        ancestor_datasets: List[Dict[str, Any]],
        lang: str = "en",
    ) -> str:
        """Synthesize a publication-ready Materials & Methods prose paragraph (EN or TR)."""
        is_tr = _normalize_lang(lang) == "tr"
        sentences: List[str] = []

        # 1. Root dataset provenance
        root_ds = ancestor_datasets[0] if ancestor_datasets else None
        if root_ds:
            rc = int(root_ds.get("row_count") or 0)
            cc = int(root_ds.get("col_count") or 0)
            src = root_ds.get("original_filename") or root_ds.get("name") or root_ds.get("dataset_id")
            if is_tr:
                sentences.append(
                    f"Bu çalışmada bir boyutlu sinyal verileri `{src}` kaynağından elde edilmiş olup başlangıç veri seti "
                    f"N = {rc:,} örnek ve L = {cc:,} sinyal noktasından oluşmaktadır."
                )
            else:
                sentences.append(
                    f"One-dimensional signal data were acquired from `{src}`, establishing an initial corpus of "
                    f"N = {rc:,} samples across L = {cc:,} signal points."
                )

        # 2. Preprocessing, Split, Balance, Shuffle
        preproc_ops: List[str] = []
        split_desc: Optional[str] = None
        balance_desc: Optional[str] = None
        shuffle_desc: Optional[str] = None
        model_desc: Optional[str] = None
        train_desc: Optional[str] = None
        feat_desc: Optional[str] = None
        clust_desc: Optional[str] = None

        for st in steps:
            nk = st.get("node_kind", "")
            params = st.get("parameters") or {}
            metrics = st.get("metrics") or {}
            if nk == "signal_processing":
                for pstep in params.get("pipeline_steps") or []:
                    if isinstance(pstep, dict):
                        op_n = str(pstep.get("op") or pstep.get("name") or pstep.get("type") or "op")
                        preproc_ops.append(op_n)
            elif nk == "split":
                sinfo = params.get("split_info") or {}
                role = sinfo.get("split_role") or "subset"
                seed = sinfo.get("seed")
                strat = sinfo.get("stratify_applied")
                if is_tr:
                    split_desc = (
                        f"Veri seti '{role}' alt kümesine ({st.get('shape') or '—'}) "
                        f"tohum={seed} ve tabakalama={strat} ayarlarıyla bölünmüştür."
                    )
                else:
                    split_desc = (
                        f"The dataset was partitioned to obtain the '{role}' subset ({st.get('shape') or '—'}) "
                        f"using random seed={seed} (stratified={strat})."
                    )
            elif nk == "balance":
                binfo = params.get("balance_info") or {}
                if is_tr:
                    balance_desc = (
                        f"Sınıf dağılımı '{binfo.get('strategy', 'unknown')}' yöntemiyle dengelenerek "
                        f"örnek sayısı {binfo.get('n_before')} seviyesinden {binfo.get('n_after')} seviyesine getirilmiştir."
                    )
                else:
                    balance_desc = (
                        f"Class imbalance was mitigated using '{binfo.get('strategy', 'unknown')}', adjusting sample count "
                        f"from {binfo.get('n_before')} to {binfo.get('n_after')} (synthetic={binfo.get('n_synthetic', 0)})."
                    )
            elif nk == "shuffle":
                shf = params.get("shuffle_info") or {}
                if is_tr:
                    shuffle_desc = f"Örnek sıralaması '{shf.get('mode', 'full')}' modunda (tohum={shf.get('seed')}) karıştırılmıştır."
                else:
                    shuffle_desc = f"Sample order was randomized under '{shf.get('mode', 'full')}' mode (seed={shf.get('seed')})."
            elif nk == "model":
                mname = st.get("title") or st.get("entity_id")
                lcnt = params.get("layer_count") or len(params.get("architecture_layers") or [])
                ttype = params.get("task_type") or "neural"
                mshape = st.get("shape") or ""
                if is_tr:
                    model_desc = (
                        f"Temsil öğrenimi için {lcnt} katmanlı `{mname}` ({ttype}; {mshape}) sinir ağı mimarisi oluşturulmuştur."
                    )
                else:
                    model_desc = (
                        f"A {lcnt}-layer {ttype} neural network architecture (`{mname}`; {mshape}) was constructed."
                    )
            elif nk == "training_run":
                opt = params.get("optimizer") or "adam"
                lr = params.get("learning_rate")
                bs = params.get("batch_size")
                ep = params.get("epochs")
                if is_tr:
                    train_desc = (
                        f"Model, {opt} optimizasyon algoritması (öğrenme oranı={lr}, yığın boyutu={bs}) ile "
                        f"{ep} epok boyunca eğitilmiştir."
                    )
                else:
                    train_desc = (
                        f"Training was conducted for {ep} epoch(s) using the {opt} optimizer "
                        f"(learning rate={lr}, batch size={bs})."
                    )
            elif nk == "feature_extraction":
                ly = params.get("layer_id") or "latent"
                fshape = st.get("shape") or "—"
                if is_tr:
                    feat_desc = f"Eğitilen modelin `{ly}` katmanından {fshape} boyutunda gizli öznitelik vektörleri çıkarılmıştır."
                else:
                    feat_desc = f"Latent feature embeddings ({fshape}) were extracted from intermediate layer `{ly}`."
            elif nk in ("clustering", "subclustering", "merged_clustering"):
                algo = str(params.get("algorithm") or "clustering").upper()
                n_cl = metrics.get("n_clusters")
                if n_cl is None:
                    n_cl = metrics.get("num_clusters")
                if n_cl is None:
                    n_cl = params.get("n_clusters")
                if n_cl is None:
                    n_cl = params.get("n_components")
                sil = metrics.get("silhouette_score")
                sil_part = (
                    (f" ve ortalama Silhouette katsayısı {sil:.4f} olarak hesaplanmıştır" if is_tr else f", achieving a mean Silhouette coefficient of {sil:.4f}")
                    if isinstance(sil, (int, float))
                    else ""
                )
                if is_tr:
                    if n_cl is not None:
                        clust_desc = (
                            f"Son aşamada doğrudan öznitelik/sinyal uzayında {algo} kümeleme uygulanarak "
                            f"{n_cl} küme belirlenmiştir{sil_part}."
                        )
                    else:
                        clust_desc = (
                            f"Son aşamada doğrudan öznitelik/sinyal uzayında {algo} kümeleme uygulanmıştır{sil_part}."
                        )
                else:
                    k_part = f" (k = {n_cl})" if n_cl is not None else ""
                    clust_desc = (
                        f"Finally, unsupervised partitioning was executed with {algo}{k_part} "
                        f"directly on the feature/signal space{sil_part}."
                    )

        if preproc_ops:
            ops_joined = ", ".join(preproc_ops)
            if is_tr:
                sentences.append(
                    f"Ham sinyaller sırasıyla şu ön işleme adımlarından geçirilmiştir: {ops_joined}."
                )
            else:
                sentences.append(
                    f"Raw waveforms underwent sequential preprocessing consisting of {ops_joined}."
                )
        for item in (split_desc, balance_desc, shuffle_desc, model_desc, train_desc, feat_desc, clust_desc):
            if item:
                sentences.append(item)

        if not sentences:
            lbl = target_node.get("label") or target_node.get("entity_id") or "artifact"
            return (
                f"Bu rapor, `{lbl}` varlığına ait doğrulanabilir hesaplamalı köken ve deneysel parametreleri belgelemektedir."
                if is_tr
                else f"This report documents the reproducible computational provenance and experimental configuration of `{lbl}`."
            )
        return " ".join(sentences)

    @staticmethod
    def _build_methods_markdown(
        target_node: Dict[str, Any],
        steps: List[Dict[str, Any]],
        ancestor_datasets: List[Dict[str, Any]],
        project_id: str,
        lang: str = "en",
        methods_narrative: Optional[str] = None,
    ) -> str:
        is_tr = _normalize_lang(lang) == "tr"
        title_prefix = "Hesaplamalı Yöntemler ve Köken Raporu" if is_tr else "Computational Methods & Provenance Report"
        lbl_proj = "Proje ID" if is_tr else "Project ID"
        lbl_target = "Hedef Varlık" if is_tr else "Target Entity"
        lbl_stage = "Aşama" if is_tr else "Stage"
        lbl_gen = "Oluşturulma (UTC)" if is_tr else "Generated (UTC)"
        lbl_abs_sec = "## Özet ve Yöntem Anlatımı" if is_tr else "## Abstract & Methods Narrative"
        lbl_ds_sec = "## 1. Sinyal Veri Seti Kökeni" if is_tr else "## 1. Signal Dataset Lineage"
        lbl_steps_sec = "## 2. Kronolojik Deney Protokolü" if is_tr else "## 2. Chronological Experimental Protocol"
        lbl_repro_sec = "## 3. Tekrarlanabilirlik Beyanı" if is_tr else "## 3. Reproducibility Statement"
        lbl_step = "Adım" if is_tr else "Step"
        lbl_shape = "Boyut (Shape)" if is_tr else "Shape"
        lbl_created = "Oluşturulma" if is_tr else "Created"
        lbl_tbl = "Tablo" if is_tr else "Table"

        narrative = methods_narrative or LineageService._build_methods_narrative(
            target_node=target_node,
            steps=steps,
            ancestor_datasets=ancestor_datasets,
            lang=lang,
        )
        tbl_num = 0

        lines: List[str] = [
            f"# {title_prefix}: {target_node.get('label')}",
            "",
            f"- **{lbl_proj}**: `{project_id}`",
            f"- **{lbl_target}**: `{target_node.get('entity_type')}` (`{target_node.get('entity_id')}`)",
            f"- **{lbl_stage}**: {_stage_label(target_node.get('node_kind', ''), lang)}",
            f"- **{lbl_gen}**: `{datetime.now(timezone.utc).isoformat()}`",
            "",
            lbl_abs_sec,
            "",
            narrative,
            "",
        ]

        if ancestor_datasets:
            tbl_num += 1
            lines.append(lbl_ds_sec)
            lines.append("")
            cap = (
                f"**{lbl_tbl} {tbl_num}.** Sinyal veri seti türetme zinciri ve boyut özeti."
                if is_tr
                else f"**{lbl_tbl} {tbl_num}.** Signal dataset derivation lineage and dimensional summary."
            )
            lines.append(cap)
            lines.append("")
            if is_tr:
                lines.append("| # | Veri Seti | Aşama | Boyut | Rol | Kaynak / ID |")
            else:
                lines.append("| # | Dataset | Stage | Shape | Role | Source / ID |")
            lines.append("|---:|---|---|---:|---|---|")
            for idx, ds in enumerate(ancestor_datasets, 1):
                tags = []
                if ds.get("is_root_raw"):
                    tags.append("Kök Ham" if is_tr else "Root Raw")
                if ds.get("is_active_source"):
                    tags.append("Aktif Kaynak" if is_tr else "Active Source")
                role_str = ", ".join(tags) if tags else "—"
                shape_str = f"{int(ds.get('row_count') or 0):,} × {int(ds.get('col_count') or 0):,}"
                src_str = ds.get("original_filename") or ds.get("dataset_id") or "—"
                lines.append(
                    f"| {idx} | {LineageService._format_md_cell(ds.get('name'))} | "
                    f"{_stage_label(ds.get('kind', 'raw_dataset'), lang)} | `{shape_str}` | "
                    f"{role_str} | `{LineageService._format_md_cell(src_str, 80)}` |"
                )
            lines.append("")

        lines.append(lbl_steps_sec)
        lines.append("")
        for st in steps:
            st_num = st["step_number"]
            stage_lbl = _stage_label(st.get("node_kind", ""), lang)
            lines.append(f"### 2.{st_num} {lbl_step} {st_num}: {stage_lbl} — {st['title']}")
            lines.append("")
            lines.append(st["summary_text"])
            meta_parts: List[str] = []
            if st.get("shape"):
                meta_parts.append(f"**{lbl_shape}**: `{st['shape']}`")
            if st.get("created_at"):
                meta_parts.append(f"**{lbl_created}**: `{st['created_at']}`")
            if meta_parts:
                lines.append("")
                lines.append(" · ".join(meta_parts))
            lines.append("")

            params = dict(st.get("parameters") or {})
            nk = st.get("node_kind")
            arch_layers = params.pop("architecture_layers", None) if nk == "model" else None
            if nk == "model":
                params.pop("connections", None)
            pipeline_steps = params.pop("pipeline_steps", None) if nk == "signal_processing" else None

            if isinstance(pipeline_steps, list) and pipeline_steps:
                tbl_num += 1
                cap = (
                    f"**{lbl_tbl} {tbl_num}.** Sinyal ön işleme dönüşüm adımları ({st['title']})."
                    if is_tr
                    else f"**{lbl_tbl} {tbl_num}.** Signal preprocessing operations ({st['title']})."
                )
                lines.append(cap)
                lines.append("")
                lines.append("| # | İşlem | Parametreler |" if is_tr else "| # | Operation | Parameters |")
                lines.append("|---:|---|---|")
                for p_idx, pstep in enumerate(pipeline_steps, 1):
                    if isinstance(pstep, dict):
                        op_n = str(pstep.get("op") or pstep.get("type") or pstep.get("name") or f"op_{p_idx}")
                        op_p = pstep.get("params") if isinstance(pstep.get("params"), dict) else {
                            k: v for k, v in pstep.items() if k not in ("op", "type", "name", "id", "enabled")
                        }
                        lines.append(f"| {p_idx} | `{op_n}` | {LineageService._format_md_cell(op_p)} |")
                    else:
                        lines.append(f"| {p_idx} | `{pstep}` | — |")
                lines.append("")

            if isinstance(arch_layers, list) and arch_layers:
                tbl_num += 1
                cap = (
                    f"**{lbl_tbl} {tbl_num}.** Katman bazlı sinir ağı mimarisi ({st['title']})."
                    if is_tr
                    else f"**{lbl_tbl} {tbl_num}.** Layer-by-layer neural network architecture ({st['title']})."
                )
                lines.append(cap)
                lines.append("")
                if is_tr:
                    lines.append("| # | Katman | Tip | Giriş Şekli | Çıkış Şekli | Aktivasyon | Parametre | Eğitilebilir | Yapılandırma |")
                else:
                    lines.append("| # | Layer | Type | Input Shape | Output Shape | Activation | Params | Trainable | Config |")
                lines.append("|---:|---|---|---|---|---|---:|---|---|")
                for layer in arch_layers:
                    cfg = layer.get("config") or {}
                    cfg_str = ", ".join(f"{k}={v}" for k, v in list(cfg.items())[:6]) if cfg else "—"
                    tr_val = ("Evet" if layer.get("trainable") else "Hayır") if is_tr else ("Yes" if layer.get("trainable") else "No")
                    lines.append(
                        f"| {layer.get('index', '')} | `{layer.get('name', '')}` | `{layer.get('layer_type', '')}` | "
                        f"`{layer.get('input_shape') or '—'}` | `{layer.get('output_shape') or '—'}` | "
                        f"`{layer.get('activation') or '—'}` | {int(layer.get('params') or 0):,} | {tr_val} | {LineageService._format_md_cell(cfg_str, 140)} |"
                    )
                lines.append("")

            clean_params = {k: v for k, v in sanitize_for_json(params).items() if v not in (None, "", [], {})}
            if clean_params:
                tbl_num += 1
                cap = (
                    f"**{lbl_tbl} {tbl_num}.** Adım {st_num} yapılandırma parametreleri."
                    if is_tr
                    else f"**{lbl_tbl} {tbl_num}.** Configuration parameters for Step {st_num}."
                )
                lines.append(cap)
                lines.append("")
                lines.append("| Parametre | Değer |" if is_tr else "| Parameter | Value |")
                lines.append("|---|---|")
                for pk, pv in clean_params.items():
                    lines.append(f"| `{pk}` | {LineageService._format_md_cell(pv)} |")
                lines.append("")

            metrics = {k: v for k, v in sanitize_for_json(st.get("metrics") or {}).items() if v not in (None, "", [], {})}
            if metrics:
                tbl_num += 1
                cap = (
                    f"**{lbl_tbl} {tbl_num}.** Adım {st_num} nicel değerlendirme metrikleri."
                    if is_tr
                    else f"**{lbl_tbl} {tbl_num}.** Quantitative evaluation metrics for Step {st_num}."
                )
                lines.append(cap)
                lines.append("")
                lines.append("| Metrik | Değer |" if is_tr else "| Metric | Value |")
                lines.append("|---|---:|")
                for mk, mv in metrics.items():
                    lines.append(f"| `{mk}` | {LineageService._format_md_cell(mv)} |")
                lines.append("")

        lines.append(lbl_repro_sec)
        lines.append("")
        if is_tr:
            lines.append(
                "Bu hesaplamalı yöntemler raporu, SignalML köken grafiğinden (DAG) deterministik olarak derlenmiştir. "
                "Tüm veri seti sürümleri, ön işleme sıralamaları, rastgele tohum değerleri, katman hiperparametreleri ve "
                "değerlendirme metrikleri bağımsız bilimsel doğrulama için eksiksiz biçimde kayıt altına alınmıştır."
            )
        else:
            lines.append(
                "This computational methods report was deterministically compiled from the SignalML provenance DAG. "
                "All dataset revisions, preprocessing sequences, random seeds, architectural hyperparameters, and "
                "quantitative evaluation metrics are preserved verbatim to support independent scientific verification."
            )
        lines.append("")

        return "\n".join(lines).strip() + "\n"

    @staticmethod
    def get_entity_lineage(entity_type: str, entity_id: str, lang: str = "en") -> Dict[str, Any]:
        """
        Extracts the upstream provenance subgraph, chronological step list,
        ancestor signal datasets, and academic Methods report (Markdown + JSON)
        for a given entity.
        """
        et = str(entity_type or "").strip().lower()
        if et not in VALID_ENTITY_TYPES:
            raise ValueError(
                f"Invalid entity_type '{entity_type}'. Expected one of: {', '.join(VALID_ENTITY_TYPES)}."
            )

        project_id, active_ds_id = LineageService._lookup_entity_project_and_active_dataset(et, entity_id)
        flow = LineageService.get_project_research_flow(project_id)

        nodes_by_id = {n["id"]: n for n in flow["nodes"]}
        target_id = f"{et}:{entity_id}"
        target_node = nodes_by_id.get(target_id)
        if not target_node:
            raise ValueError(f"Entity '{target_id}' not found in project '{project_id}' research flow.")

        # Build reverse adjacency map
        incoming: Dict[str, List[Dict[str, Any]]] = {}
        for e in flow["edges"]:
            incoming.setdefault(e["target"], []).append(e)

        # Traverse all upstream ancestors (BFS)
        visited: set = {target_id}
        queue: deque = deque([target_id])
        while queue:
            curr = queue.popleft()
            for edge in incoming.get(curr, []):
                src = edge["source"]
                if src not in visited:
                    visited.add(src)
                    queue.append(src)

        sub_nodes = [n for n in flow["nodes"] if n["id"] in visited]
        sub_edges = [e for e in flow["edges"] if e["source"] in visited and e["target"] in visited]

        # Topological sort with deterministic (stage, created_at, id) tie-breaking
        indeg: Dict[str, int] = {n["id"]: 0 for n in sub_nodes}
        outgoing: Dict[str, List[str]] = {n["id"]: [] for n in sub_nodes}
        for e in sub_edges:
            if e["source"] in indeg and e["target"] in indeg:
                outgoing[e["source"]].append(e["target"])
                indeg[e["target"]] += 1

        def _sort_key(nid: str) -> Tuple[int, str, str]:
            nd = nodes_by_id[nid]
            return (int(nd.get("stage", 0)), str(nd.get("created_at") or ""), nid)

        ready = sorted([nid for nid, deg in indeg.items() if deg == 0], key=_sort_key)
        ordered_ids: List[str] = []
        while ready:
            nid = ready.pop(0)
            ordered_ids.append(nid)
            for nxt in outgoing.get(nid, []):
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    ready.append(nxt)
                    ready.sort(key=_sort_key)
        # Append any remaining nodes in case of unexpected cycle
        if len(ordered_ids) < len(sub_nodes):
            remaining = sorted([n["id"] for n in sub_nodes if n["id"] not in set(ordered_ids)], key=_sort_key)
            ordered_ids.extend(remaining)

        norm_lang = _normalize_lang(lang)
        steps: List[Dict[str, Any]] = []
        for idx, nid in enumerate(ordered_ids, 1):
            nd = nodes_by_id[nid]
            nk = nd.get("node_kind", "")
            steps.append({
                "step_number": idx,
                "stage_label": _stage_label(nk, norm_lang),
                "node_kind": nk,
                "entity_type": nd.get("entity_type"),
                "entity_id": nd.get("entity_id"),
                "title": nd.get("label"),
                "created_at": nd.get("created_at"),
                "summary_text": LineageService._build_step_summary_text(nd, lang=norm_lang),
                "parameters": nd.get("params") or {},
                "metrics": nd.get("metrics") or {},
                "shape": nd.get("shape"),
            })

        # Ancestor non-feature signal datasets
        ancestor_datasets: List[Dict[str, Any]] = []
        if active_ds_id:
            full_chain = DataManager.resolve_full_dataset_lineage(active_ds_id)
            signal_chain = [item for item in full_chain if not item.get("is_feature_dataset")]
            for i, item in enumerate(signal_chain):
                kind = item.get("kind", "raw_dataset")
                ancestor_datasets.append({
                    "dataset_id": item["dataset_id"],
                    "name": item["name"],
                    "stage_label": _stage_label(kind, norm_lang),
                    "kind": kind,
                    "is_root_raw": (i == 0),
                    "is_active_source": (i == len(signal_chain) - 1),
                    "row_count": item.get("row_count", 0),
                    "col_count": item.get("col_count", 0),
                    "original_filename": item.get("original_filename"),
                })

        root_raw_dataset = ancestor_datasets[0] if ancestor_datasets else None
        base_lineage = {
            "entity_type": et,
            "entity_id": entity_id,
            "project_id": project_id,
            "lang": norm_lang,
            "target_node": target_node,
            "subgraph": {
                "nodes": [nodes_by_id[nid] for nid in ordered_ids],
                "edges": sub_edges,
            },
            "steps": steps,
            "ancestor_datasets": ancestor_datasets,
            "root_raw_dataset": root_raw_dataset,
        }
        provenance_report = ProvenanceReportService.build_provenance_report(
            base_lineage, lang=norm_lang
        )
        methods_narrative = provenance_report["narrative"]
        methods_markdown = provenance_report["markdown"]
        methods_json = {
            "report_id": provenance_report["report_id"],
            "linked_experiment_id": provenance_report["linked_experiment_id"],
            "schema_version": provenance_report["schema_version"],
            "project_id": project_id,
            "lang": norm_lang,
            "entity_type": et,
            "entity_id": entity_id,
            "target_label": target_node.get("label"),
            "target_node_kind": target_node.get("node_kind"),
            "methods_narrative": methods_narrative,
            "root_raw_dataset": root_raw_dataset,
            "ancestor_datasets": ancestor_datasets,
            "steps": steps,
            "sections": provenance_report["sections"],
            "artifact_registry": provenance_report["artifact_registry"],
        }

        return sanitize_for_json({
            **base_lineage,
            "report_id": provenance_report["report_id"],
            "experiment_id": provenance_report["linked_experiment_id"],
            "provenance_report": {
                k: v for k, v in provenance_report.items() if k != "markdown"
            },
            "artifact_registry": provenance_report["artifact_registry"],
            "methods_narrative": methods_narrative,
            "methods_markdown": methods_markdown,
            "methods_json": methods_json,
        })

    @staticmethod
    def _align_child_to_parent_hop(
        child_entry: Dict[str, Any],
        parent_entry: Dict[str, Any],
    ) -> Tuple[np.ndarray, np.ndarray, str]:
        """
        Computes mapping arrays `(child_to_parent_idx, child_is_synthetic, method)` of length `child_n`.
        Uses persisted `source_row_indices` (+ `is_synthetic`) when present, otherwise
        retroactively aligns via exact `sample_ids` FIFO queue matching with positional fallback
        only when lengths match and both sides are default zero-indexed.
        """
        child_id = child_entry["dataset_id"]
        parent_id = parent_entry["dataset_id"]
        child_rec = DataManager.get_dataset(child_id) or child_entry
        parent_rec = DataManager.get_dataset(parent_id) or parent_entry

        child_path = _resolve_dataset_npz_path(child_rec)
        parent_path = _resolve_dataset_npz_path(parent_rec)

        child_n = int(child_rec.get("row_count") or 0)
        parent_n = int(parent_rec.get("row_count") or 0)

        child_sri: Optional[np.ndarray] = None
        child_is_syn: Optional[np.ndarray] = None
        child_sids: Optional[List[str]] = None

        if child_path and child_path.exists():
            with np.load(str(child_path), allow_pickle=False) as cnpz:
                if "data" in cnpz and child_n <= 0:
                    child_n = int(len(cnpz["data"]))
                elif "X_seq" in cnpz and child_n <= 0:
                    child_n = int(len(cnpz["X_seq"]))
                if "source_row_indices" in cnpz:
                    arr = np.asarray(cnpz["source_row_indices"], dtype=np.int64).reshape(-1)
                    if child_n <= 0 or len(arr) == child_n:
                        child_sri = arr
                        child_n = len(arr)
                if "is_synthetic" in cnpz:
                    syn_arr = np.asarray(cnpz["is_synthetic"], dtype=bool).reshape(-1)
                    if len(syn_arr) == child_n:
                        child_is_syn = syn_arr
                if "sample_ids" in cnpz:
                    sids = _decode_str_array(cnpz["sample_ids"])
                    if child_n <= 0 or len(sids) == child_n:
                        child_sids = sids
                        if child_n <= 0:
                            child_n = len(sids)

        parent_sids: Optional[List[str]] = None
        if parent_path and parent_path.exists():
            with np.load(str(parent_path), allow_pickle=False) as pnpz:
                if "data" in pnpz and parent_n <= 0:
                    parent_n = int(len(pnpz["data"]))
                elif "X_seq" in pnpz and parent_n <= 0:
                    parent_n = int(len(pnpz["X_seq"]))
                if "sample_ids" in pnpz:
                    psids = _decode_str_array(pnpz["sample_ids"])
                    if parent_n <= 0 or len(psids) == parent_n:
                        parent_sids = psids
                        if parent_n <= 0:
                            parent_n = len(psids)

        # Fast path: persisted source_row_indices
        if child_sri is not None:
            syn_mask = child_is_syn if child_is_syn is not None else (child_sri < 0)
            valid = (child_sri >= 0) & (child_sri < parent_n) & (~syn_mask)
            mapped = np.where(valid, child_sri, -1).astype(np.int64)
            return mapped, np.asarray(syn_mask, dtype=bool), "source_row_indices"

        # Retroactive path: sample_ids FIFO queue matching
        if child_sids is None:
            try:
                child_sids = DataManager.load_sample_ids(child_id, expected_count=child_n or None)
                child_n = len(child_sids)
            except Exception:
                child_sids = [str(i) for i in range(child_n)]
        if parent_sids is None:
            try:
                parent_sids = DataManager.load_sample_ids(parent_id, expected_count=parent_n or None)
                parent_n = len(parent_sids)
            except Exception:
                parent_sids = [str(i) for i in range(parent_n)]

        child_meta = child_entry.get("metadata") or {}
        is_balanced = bool(
            child_entry.get("kind") == "balanced"
            or (isinstance(child_meta.get("balance_info"), dict) and child_meta["balance_info"])
        )

        # Positional fallback only when lengths match and both are default zero-indexed (and not balanced)
        if (
            not is_balanced
            and len(child_sids) == len(parent_sids)
            and DataManager._is_default_zero_indexed(child_sids)
            and DataManager._is_default_zero_indexed(parent_sids)
        ):
            return np.arange(len(child_sids), dtype=np.int64), np.zeros(len(child_sids), dtype=bool), "positional"

        parent_queues: Dict[str, deque] = {}
        parent_first: Dict[str, int] = {}
        for p_idx, sid in enumerate(parent_sids):
            parent_queues.setdefault(sid, deque()).append(p_idx)
            if sid not in parent_first:
                parent_first[sid] = p_idx

        mapped = np.full(len(child_sids), -1, dtype=np.int64)
        syn_mask = np.zeros(len(child_sids), dtype=bool)
        dup_re = re.compile(r"__dup\d+$")

        for c_idx, sid in enumerate(child_sids):
            if is_balanced and ("__syn" in sid or "_syn_" in sid):
                syn_mask[c_idx] = True
                mapped[c_idx] = -1
                continue
            q = parent_queues.get(sid)
            if q:
                mapped[c_idx] = q.popleft()
                continue
            if is_balanced:
                base_sid = dup_re.sub("", sid)
                if base_sid != sid and base_sid in parent_first:
                    mapped[c_idx] = parent_first[base_sid]
                else:
                    syn_mask[c_idx] = True
                    mapped[c_idx] = -1
            else:
                mapped[c_idx] = -1

        return mapped, syn_mask, "sample_id_match"

    @staticmethod
    def align_clustering_to_dataset(
        clustering_id: str,
        target_dataset_id: Optional[str] = None,
        signal_source: str = "raw",
    ) -> Dict[str, Any]:
        """
        Aligns every row of a clustering/sub-clustering run to a target signal dataset
        (defaulting to the root raw dataset in its lineage chain).
        """
        from app.services.clustering_service import ClusteringService

        with get_db_connection() as conn:
            row = conn.execute("SELECT * FROM clusterings WHERE id = ?", (clustering_id,)).fetchone()
            if not row:
                raise ValueError(f"Clustering run '{clustering_id}' not found.")
            c_data = dict(row)

        project_id = str(c_data["project_id"])
        source_type = str(c_data["source_type"])
        source_id = str(c_data["source_id"])
        active_dataset_id = ClusteringService._resolve_dataset_id(source_type, source_id)
        if not active_dataset_id:
            raise ValueError(f"Could not resolve active dataset for clustering '{clustering_id}'.")

        full_chain = DataManager.resolve_full_dataset_lineage(active_dataset_id)
        signal_chain = [item for item in full_chain if not item.get("is_feature_dataset")]

        available_stages: List[Dict[str, Any]] = []
        for idx, item in enumerate(signal_chain):
            kind = item.get("kind", "raw_dataset")
            available_stages.append({
                "dataset_id": item["dataset_id"],
                "name": item["name"],
                "kind": kind,
                "stage_label": _STAGE_LABELS.get(kind, kind.replace("_", " ").title()),
                "is_root_raw": (idx == 0),
                "is_active_source": (idx == len(signal_chain) - 1),
                "row_count": item.get("row_count", 0),
                "col_count": item.get("col_count", 0),
            })

        mode = str(signal_source or "raw").strip().lower()
        resolved_target_id: Optional[str] = None
        if target_dataset_id and str(target_dataset_id).strip():
            resolved_target_id = str(target_dataset_id).strip()
            t_rec = DataManager.get_dataset(resolved_target_id)
            if not t_rec:
                raise ValueError(f"Target dataset '{resolved_target_id}' not found.")
            if str(t_rec.get("project_id")) != project_id:
                raise ValueError(
                    f"Target dataset '{resolved_target_id}' does not belong to project '{project_id}'."
                )
        elif mode == "raw":
            resolved_target_id = signal_chain[0]["dataset_id"] if signal_chain else active_dataset_id
        elif mode in ("active", "processed"):
            resolved_target_id = active_dataset_id
        elif mode == "dataset":
            raise ValueError("target_dataset_id is required when signal_source='dataset'.")
        else:
            raise ValueError(
                f"Unsupported signal_source '{signal_source}'. Expected 'raw', 'active', 'processed', or 'dataset'."
            )

        # Load clustering NPZ
        result_path = ClusteringService._extract_npz_path(c_data, clustering_id)
        with np.load(str(result_path), allow_pickle=False) as npz:
            cluster_labels = np.asarray(npz["cluster_labels"], dtype=np.int64).reshape(-1)
            n_rows = int(len(cluster_labels))
            c_source_row_indices = (
                np.asarray(npz["source_row_indices"], dtype=np.int64).reshape(-1)
                if "source_row_indices" in npz and len(npz["source_row_indices"]) == n_rows
                else None
            )
            c_sample_ids = (
                _decode_str_array(npz["sample_ids"])
                if "sample_ids" in npz and len(npz["sample_ids"]) == n_rows
                else None
            )
            confidence = (
                np.asarray(npz["confidence"], dtype=np.float64).reshape(-1)
                if "confidence" in npz and len(npz["confidence"]) == n_rows
                else np.full(n_rows, np.nan, dtype=np.float64)
            )
            uncertainty = (
                np.asarray(npz["uncertainty"], dtype=np.float64).reshape(-1)
                if "uncertainty" in npz and len(npz["uncertainty"]) == n_rows
                else np.full(n_rows, np.nan, dtype=np.float64)
            )
            probabilities = (
                np.asarray(npz["probabilities"], dtype=np.float64)
                if "probabilities" in npz and len(npz["probabilities"]) == n_rows
                else None
            )
            cluster_ids = (
                np.asarray(npz["cluster_ids"], dtype=np.int64).reshape(-1).tolist()
                if "cluster_ids" in npz
                else sorted(int(c) for c in np.unique(cluster_labels)) if n_rows > 0 else []
            )
            cluster_path_labels = (
                _decode_str_array(npz["cluster_path_labels"])
                if "cluster_path_labels" in npz and len(npz["cluster_path_labels"]) == n_rows
                else None
            )
            parent_cluster_paths = (
                _decode_str_array(npz["parent_cluster_paths"])
                if "parent_cluster_paths" in npz and len(npz["parent_cluster_paths"]) == n_rows
                else None
            )
            ground_truth = (
                npz["ground_truth"]
                if "ground_truth" in npz and len(npz["ground_truth"]) == n_rows
                else None
            )
            lineage_meta = ClusteringService._parse_lineage_metadata(c_data, npz, None)

        # Load active dataset row count & sample_ids
        active_rec = DataManager.get_dataset(active_dataset_id)
        if not active_rec:
            raise ValueError(f"Active dataset '{active_dataset_id}' not found.")
        active_n = int(active_rec.get("row_count") or 0)
        try:
            active_sids = DataManager.load_sample_ids(active_dataset_id, expected_count=active_n or None)
            if active_n <= 0:
                active_n = len(active_sids)
        except Exception:
            active_sids = [str(i) for i in range(active_n)]

        # Step 0: Map clustering rows -> active_dataset rows
        methods_used: List[str] = []
        synthetic_mask = np.zeros(n_rows, dtype=bool)
        if c_source_row_indices is not None:
            valid0 = (c_source_row_indices >= 0) & (c_source_row_indices < active_n)
            active_row_indices = np.where(valid0, c_source_row_indices, -1).astype(np.int64)
            methods_used.append("source_row_indices")
        elif n_rows == active_n and (
            c_sample_ids is None
            or c_sample_ids == active_sids
            or (DataManager._is_default_zero_indexed(c_sample_ids) and DataManager._is_default_zero_indexed(active_sids))
        ):
            active_row_indices = np.arange(n_rows, dtype=np.int64)
            methods_used.append("positional")
        elif c_sample_ids is not None:
            q_map: Dict[str, deque] = {}
            for a_idx, sid in enumerate(active_sids):
                q_map.setdefault(sid, deque()).append(a_idx)
            active_row_indices = np.full(n_rows, -1, dtype=np.int64)
            for r_idx, sid in enumerate(c_sample_ids):
                q = q_map.get(sid)
                if q:
                    active_row_indices[r_idx] = q.popleft()
            methods_used.append("sample_id_match")
        else:
            active_row_indices = np.where(
                np.arange(n_rows) < active_n, np.arange(n_rows), -1
            ).astype(np.int64)
            methods_used.append("positional")

        # Resolve canonical sample_ids for clustering rows
        if c_sample_ids is not None and not DataManager._is_default_zero_indexed(c_sample_ids):
            canonical_sample_ids = c_sample_ids
        else:
            canonical_sample_ids = []
            for r_idx in range(n_rows):
                a_idx = int(active_row_indices[r_idx])
                if 0 <= a_idx < len(active_sids):
                    canonical_sample_ids.append(str(active_sids[a_idx]))
                elif c_sample_ids is not None and r_idx < len(c_sample_ids):
                    canonical_sample_ids.append(str(c_sample_ids[r_idx]))
                else:
                    canonical_sample_ids.append(str(r_idx))

        # Walk hop-by-hop from active_dataset_id up to resolved_target_id
        chain_ids = [item["dataset_id"] for item in full_chain]
        curr_indices = active_row_indices.copy()

        if resolved_target_id == active_dataset_id:
            if not methods_used:
                methods_used.append("identity")
        elif resolved_target_id in chain_ids and active_dataset_id in chain_ids:
            t_pos = chain_ids.index(resolved_target_id)
            a_pos = chain_ids.index(active_dataset_id)
            if t_pos <= a_pos:
                for hop_i in range(a_pos, t_pos, -1):
                    child_entry = full_chain[hop_i]
                    parent_entry = full_chain[hop_i - 1]
                    hop_map, hop_syn, hop_method = LineageService._align_child_to_parent_hop(
                        child_entry, parent_entry
                    )
                    methods_used.append(hop_method)
                    next_indices = np.full(n_rows, -1, dtype=np.int64)
                    for r_idx in range(n_rows):
                        if synthetic_mask[r_idx]:
                            continue
                        ci = int(curr_indices[r_idx])
                        if 0 <= ci < len(hop_map):
                            if hop_syn[ci]:
                                synthetic_mask[r_idx] = True
                                next_indices[r_idx] = -1
                            else:
                                next_indices[r_idx] = int(hop_map[ci])
                    curr_indices = next_indices
            else:
                # Target is downstream of active — fall back to sample_id matching
                resolved_target_sids = DataManager.load_sample_ids(resolved_target_id)
                q_map = {}
                for t_idx, sid in enumerate(resolved_target_sids):
                    q_map.setdefault(sid, deque()).append(t_idx)
                curr_indices = np.full(n_rows, -1, dtype=np.int64)
                for r_idx, sid in enumerate(canonical_sample_ids):
                    q = q_map.get(sid)
                    if q:
                        curr_indices[r_idx] = q.popleft()
                methods_used.append("sample_id_match")
        else:
            # Target dataset is outside the direct lineage chain (same project): align by sample_ids
            target_sids = DataManager.load_sample_ids(resolved_target_id)
            if (
                len(canonical_sample_ids) == len(target_sids)
                and DataManager._is_default_zero_indexed(canonical_sample_ids)
                and DataManager._is_default_zero_indexed(target_sids)
            ):
                curr_indices = np.arange(n_rows, dtype=np.int64)
                methods_used.append("positional")
            else:
                q_map = {}
                for t_idx, sid in enumerate(target_sids):
                    q_map.setdefault(sid, deque()).append(t_idx)
                curr_indices = np.full(n_rows, -1, dtype=np.int64)
                for r_idx, sid in enumerate(canonical_sample_ids):
                    q = q_map.get(sid)
                    if q:
                        curr_indices[r_idx] = q.popleft()
                methods_used.append("sample_id_match")

        # Load target dataset signal matrix
        sig_data, _, target_rec = DataManager.load_dataset_arrays(resolved_target_id)
        if sig_data.ndim == 1:
            sig_data = sig_data.reshape(1, -1)
        elif sig_data.ndim > 2:
            sig_data = sig_data.reshape(sig_data.shape[0], -1)
        sig_matrix = np.asarray(sig_data, dtype=np.float64)
        target_n, seq_len = int(sig_matrix.shape[0]), int(sig_matrix.shape[1])

        target_meta = target_rec.get("metadata") if isinstance(target_rec.get("metadata"), dict) else _safe_json_loads(target_rec.get("metadata_json"), {})
        signal_columns = _extract_signal_columns(target_meta, seq_len)

        matched_mask = (curr_indices >= 0) & (curr_indices < target_n) & (~synthetic_mask)
        target_row_indices = np.where(matched_mask, curr_indices, -1).astype(np.int64)

        aligned_signals = np.full((n_rows, seq_len), np.nan, dtype=np.float64)
        if np.any(matched_mask):
            aligned_signals[matched_mask] = sig_matrix[target_row_indices[matched_mask]]

        if "sample_id_match" in methods_used:
            alignment_method = "sample_id_match"
        elif "source_row_indices" in methods_used:
            alignment_method = "source_row_indices"
        elif resolved_target_id == active_dataset_id:
            alignment_method = "identity"
        else:
            alignment_method = methods_used[-1] if methods_used else "positional"

        matched_count = int(np.sum(matched_mask))
        synthetic_count = int(np.sum(synthetic_mask))
        unmatched_count = int(n_rows - matched_count)

        is_root_raw = bool(available_stages and available_stages[0]["dataset_id"] == resolved_target_id)
        target_dataset_info = {
            "dataset_id": resolved_target_id,
            "name": str(target_rec.get("name") or resolved_target_id),
            "row_count": target_n,
            "col_count": seq_len,
            "is_root_raw": is_root_raw,
            "is_active_source": (resolved_target_id == active_dataset_id),
            "original_filename": target_meta.get("original_filename"),
        }

        return {
            "clustering_id": clustering_id,
            "project_id": project_id,
            "clustering_record": c_data,
            "active_dataset_id": active_dataset_id,
            "target_dataset": target_dataset_info,
            "available_stages": available_stages,
            "signal_matrix": sig_matrix,
            "aligned_signals": aligned_signals,
            "signal_columns": signal_columns,
            "matched_mask": matched_mask,
            "synthetic_mask": synthetic_mask,
            "target_row_indices": target_row_indices,
            "active_row_indices": active_row_indices,
            "alignment_method": alignment_method,
            "alignment_stats": {
                "total_samples": n_rows,
                "matched_count": matched_count,
                "unmatched_count": unmatched_count,
                "synthetic_count": synthetic_count,
            },
            "cluster_labels": cluster_labels,
            "sample_ids": canonical_sample_ids,
            "confidence": confidence,
            "uncertainty": uncertainty,
            "probabilities": probabilities,
            "cluster_ids": cluster_ids,
            "cluster_path_labels": cluster_path_labels,
            "parent_cluster_paths": parent_cluster_paths,
            "ground_truth": ground_truth,
            "lineage_meta": lineage_meta,
        }

    @staticmethod
    def export_clustering_raw_signals(
        clustering_id: str,
        output_format: str = "csv",
        signal_source: str = "raw",
        target_dataset_id: Optional[str] = None,
        cluster_labels: Optional[List[int]] = None,
        filters: Optional[Dict[str, List[Any]]] = None,
        exclude_filters: Optional[Dict[str, List[Any]]] = None,
        extra_columns: Optional[List[str]] = None,
        include_probabilities: bool = False,
        include_ground_truth: bool = True,
        include_unmatched: bool = False,
    ) -> Tuple[bytes, str, str, Dict[str, Any]]:
        """
        Exports raw (or selected ancestor) signals aligned 1:1 with clustering assignments,
        confidence/uncertainty, optional probabilities, ground truth, and extra columns
        in CSV or compressed NPZ format.
        """
        from app.services.analysis_service import AnalysisService
        from app.services.clustering_service import ClusteringService

        fmt = str(output_format or "csv").strip().lower()
        if fmt not in ("csv", "npz"):
            raise ValueError(f"Unsupported output_format '{output_format}'. Expected 'csv' or 'npz'.")

        aligned = LineageService.align_clustering_to_dataset(
            clustering_id=clustering_id,
            target_dataset_id=target_dataset_id,
            signal_source=signal_source,
        )

        cl_labels: np.ndarray = aligned["cluster_labels"]
        n_total = len(cl_labels)
        matched_mask: np.ndarray = aligned["matched_mask"]
        target_row_indices: np.ndarray = aligned["target_row_indices"]
        active_row_indices: np.ndarray = aligned["active_row_indices"]
        aligned_signals: np.ndarray = aligned["aligned_signals"]
        signal_columns: List[str] = aligned["signal_columns"]
        sample_ids: List[str] = aligned["sample_ids"]
        confidence: np.ndarray = aligned["confidence"]
        uncertainty: np.ndarray = aligned["uncertainty"]
        probabilities: Optional[np.ndarray] = aligned["probabilities"]
        cluster_ids: List[int] = aligned["cluster_ids"]
        cluster_path_labels: Optional[List[str]] = aligned["cluster_path_labels"]
        parent_cluster_paths: Optional[List[str]] = aligned["parent_cluster_paths"]
        ground_truth: Optional[np.ndarray] = aligned["ground_truth"]
        lineage_meta: Dict[str, Any] = aligned["lineage_meta"]
        c_data: Dict[str, Any] = aligned["clustering_record"]
        active_ds_id: str = aligned["active_dataset_id"]

        # 1. Apply optional metadata filters
        if filters or exclude_filters:
            filter_res = AnalysisService.filter_clustering_rows(
                clustering_id=clustering_id,
                filters=filters,
                exclude_filters=exclude_filters,
            )
            sel_indices = np.asarray(filter_res["matched_indices"], dtype=np.int64)
            sel_indices = sel_indices[(sel_indices >= 0) & (sel_indices < n_total)]
        else:
            sel_indices = np.arange(n_total, dtype=np.int64)

        # 2. Apply optional cluster_labels subsetting
        if cluster_labels is not None and len(cluster_labels) > 0:
            wanted = {int(c) for c in cluster_labels}
            sel_indices = sel_indices[np.isin(cl_labels[sel_indices], list(wanted))]

        # 3. Drop unmatched rows unless include_unmatched=True
        if not include_unmatched:
            sel_indices = sel_indices[matched_mask[sel_indices]]

        n_selected = int(len(sel_indices))

        # 4. Resolve extra columns aligned to active dataset / feature NPZ
        feature_npz_path: Optional[Path] = None
        if str(c_data.get("source_type") or "").strip().lower() in ("features", "feature"):
            with get_db_connection() as conn:
                frow = conn.execute(
                    "SELECT file_path FROM features WHERE id = ?", (c_data["source_id"],)
                ).fetchone()
                if frow and frow["file_path"]:
                    feature_npz_path = resolve_storage_path(frow["file_path"])

        active_rec = DataManager.get_dataset(active_ds_id)
        active_n = int(active_rec.get("row_count") or 0) if active_rec else None
        extra_col_names, raw_extra_dict = DataManager.resolve_export_columns(
            dataset_id=active_ds_id,
            requested_extra_cols=extra_columns,
            expected_count=active_n,
            feature_npz_path=feature_npz_path,
        )

        aligned_extra: Dict[str, List[str]] = {}
        for col in extra_col_names:
            vals = raw_extra_dict.get(col, [])
            col_out: List[str] = []
            for r_idx in sel_indices.tolist():
                a_idx = int(active_row_indices[r_idx])
                if 0 <= a_idx < len(vals):
                    col_out.append("" if vals[a_idx] is None else str(vals[a_idx]))
                elif 0 <= r_idx < len(vals) and len(vals) == n_total:
                    col_out.append("" if vals[r_idx] is None else str(vals[r_idx]))
                else:
                    col_out.append("")
            aligned_extra[col] = col_out

        # Hierarchical label metadata
        is_hierarchical = bool(
            cluster_path_labels is not None
            or int(lineage_meta.get("hierarchy_depth") or 0) > 0
            or str(lineage_meta.get("run_kind") or "standard") != "standard"
        )
        label_map = lineage_meta.get("cluster_label_map") or {}

        has_probs = bool(include_probabilities and probabilities is not None and probabilities.ndim == 2)
        has_gt = bool(include_ground_truth and ground_truth is not None)

        target_ds_name = _sanitize_slug(aligned["target_dataset"]["name"], "raw")
        src_slug = _sanitize_slug(signal_source or "raw", "raw")
        filename = f"clustering_{clustering_id[:8]}_{src_slug}_{target_ds_name}.{fmt}"

        summary_meta = {
            "clustering_id": clustering_id,
            "project_id": aligned["project_id"],
            "signal_source": signal_source,
            "target_dataset": aligned["target_dataset"],
            "alignment_method": aligned["alignment_method"],
            "alignment_stats": aligned["alignment_stats"],
            "exported_row_count": n_selected,
            "signal_length": len(signal_columns),
            "extra_columns": extra_col_names,
            "include_probabilities": has_probs,
            "include_ground_truth": has_gt,
            "include_unmatched": bool(include_unmatched),
        }

        if fmt == "csv":
            headers: List[str] = ["input_id"]
            headers.extend(extra_col_names)
            headers.append("cluster_label")
            if is_hierarchical:
                headers.extend(["cluster_display_label", "cluster_path", "parent_cluster"])
            headers.extend(["confidence", "uncertainty"])
            if has_probs:
                n_prob_cols = int(probabilities.shape[1])
                prob_cids = cluster_ids if len(cluster_ids) == n_prob_cols else list(range(n_prob_cols))
                headers.extend([f"prob_cluster_{cid}" for cid in prob_cids])
            if has_gt:
                headers.append("ground_truth")
            headers.extend(["raw_signal_matched", "raw_dataset_row_idx"])
            headers.extend(signal_columns)

            buf = io.StringIO()
            writer = csv.writer(buf, lineterminator="\n")
            writer.writerow(headers)

            for out_pos, r_idx in enumerate(sel_indices.tolist()):
                cl_val = int(cl_labels[r_idx])
                row: List[Any] = [sample_ids[r_idx]]
                for col in extra_col_names:
                    row.append(aligned_extra[col][out_pos])
                row.append(cl_val)
                if is_hierarchical:
                    disp = ClusteringService._resolve_cluster_display_token(cl_val, label_map)
                    cpath = cluster_path_labels[r_idx] if cluster_path_labels is not None else disp
                    ppath = parent_cluster_paths[r_idx] if parent_cluster_paths is not None else ""
                    row.extend([disp, cpath, ppath])

                conf_v = float(confidence[r_idx])
                unc_v = float(uncertainty[r_idx])
                row.append(f"{conf_v:.6f}" if np.isfinite(conf_v) else "")
                row.append(f"{unc_v:.6f}" if np.isfinite(unc_v) else "")

                if has_probs:
                    for p in probabilities[r_idx]:
                        pf = float(p)
                        row.append(f"{pf:.6f}" if np.isfinite(pf) else "")

                if has_gt:
                    gt_v = ground_truth[r_idx]
                    if isinstance(gt_v, (bytes, np.bytes_)):
                        row.append(gt_v.decode("utf-8", errors="replace"))
                    else:
                        row.append(str(gt_v))

                is_m = bool(matched_mask[r_idx])
                row.append(is_m)
                row.append(int(target_row_indices[r_idx]) if is_m else -1)

                sig_row = aligned_signals[r_idx]
                for v in sig_row:
                    vf = float(v)
                    row.append(f"{vf:.6g}" if np.isfinite(vf) else "")
                writer.writerow(row)

            payload_bytes = buf.getvalue().encode("utf-8")
            summary_meta["preview_columns"] = headers[:25]
            return payload_bytes, "text/csv; charset=utf-8", filename, summary_meta

        # NPZ output
        npz_dict: Dict[str, Any] = {
            "signals": aligned_signals[sel_indices],
            "cluster_labels": cl_labels[sel_indices],
            "sample_ids": np.array([sample_ids[i] for i in sel_indices.tolist()], dtype=str),
            "confidence": confidence[sel_indices],
            "uncertainty": uncertainty[sel_indices],
            "raw_signal_matched": matched_mask[sel_indices].astype(bool),
            "raw_dataset_row_idx": target_row_indices[sel_indices].astype(np.int64),
            "signal_columns": np.array(signal_columns, dtype=str),
            "metadata_json": np.array(json.dumps(sanitize_for_json(summary_meta))),
        }
        if has_probs:
            npz_dict["probabilities"] = probabilities[sel_indices]
        if cluster_path_labels is not None:
            npz_dict["cluster_path_labels"] = np.array(
                [cluster_path_labels[i] for i in sel_indices.tolist()], dtype=str
            )
        if has_gt:
            npz_dict["ground_truth"] = ground_truth[sel_indices]
        if aligned_extra:
            npz_dict["extra_columns_json"] = np.array(json.dumps(aligned_extra))

        bio = io.BytesIO()
        np.savez_compressed(bio, **npz_dict)
        summary_meta["preview_columns"] = list(npz_dict.keys())
        return bio.getvalue(), "application/octet-stream", filename, summary_meta
