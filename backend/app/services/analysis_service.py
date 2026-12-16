import json
import math
import re
import threading
from collections import OrderedDict, defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from app.core.config import CLUSTERS_DIR, DATASETS_DIR, resolve_storage_path
from app.core.database import get_db_connection
from app.core.responses import sanitize_for_json
from app.services.clustering_service import ClusteringService
from app.services.data_manager import DataManager


_ANALYSIS_TABLE_CACHE_MAXSIZE = 16
_ANALYSIS_TABLE_CACHE: "OrderedDict[str, Tuple[Tuple[Any, ...], Dict[str, Any]]]" = OrderedDict()
_ANALYSIS_TABLE_CACHE_LOCK = threading.Lock()
_ANALYSIS_TABLE_INFLIGHT_LOCKS: Dict[str, threading.Lock] = {}
_ANALYSIS_TABLE_INFLIGHT_REFS: Dict[str, int] = {}

_NPZ_LIST_META_CACHE_MAXSIZE = 2048
_NPZ_LIST_META_CACHE: "OrderedDict[Tuple[str, int, int], Tuple[Optional[int], Dict[str, Any]]]" = OrderedDict()
_NPZ_LIST_META_CACHE_LOCK = threading.Lock()


def _file_stat_token(path: Optional[Path]) -> Optional[Tuple[str, int, int]]:
    """Returns a lightweight (path, mtime_ns, size) cache validation token, or None if missing."""
    if path is None:
        return None
    try:
        st = path.stat()
        return (str(path), int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return None


MISSING_LABEL = "(Missing)"

VALID_AGGREGATIONS = {
    "count",
    "pct_total",
    "pct_row",
    "pct_col",
    "mean",
    "median",
    "std",
    "min",
    "max",
    "sum",
}

NUMERIC_AGGREGATIONS = {"mean", "median", "std", "min", "max", "sum"}

_COMMA_DECIMAL_RX = re.compile(r"^\s*[+-]?\d+,\d+(?:[eE][+-]?\d+)?\s*$")
_MISSING_STRINGS = {"", "nan", "none", "null", "na", "n/a", "<na>"}


def _is_missing(val: Any) -> bool:
    """Returns True if val represents a missing, empty, NaN, or non-finite value."""
    if val is None:
        return True
    if isinstance(val, (bool, np.bool_)):
        return False
    if isinstance(val, (float, np.floating)):
        return not math.isfinite(float(val))
    if isinstance(val, (int, np.integer)):
        return False
    if isinstance(val, str):
        return val.strip().lower() in _MISSING_STRINGS
    try:
        if pd.isna(val):
            return True
    except Exception:
        pass
    return False


def _to_finite_float(val: Any) -> Optional[float]:
    """Converts scalar or comma-decimal string to a finite float, or None if missing/non-numeric."""
    if _is_missing(val):
        return None
    if isinstance(val, (bool, np.bool_)):
        return None
    if isinstance(val, (int, float, np.integer, np.floating)):
        f = float(val)
        return f if math.isfinite(f) else None
    if isinstance(val, str):
        s = val.strip()
        if not s or s.lower() in _MISSING_STRINGS:
            return None
        if _COMMA_DECIMAL_RX.match(s):
            s = s.replace(",", ".", 1)
        try:
            f = float(s)
            return f if math.isfinite(f) else None
        except ValueError:
            return None
    return None


def _format_group_key(val: Any) -> str:
    """Normalizes any scalar value into a canonical categorical grouping key, mapping missing values to '(Missing)'."""
    if _is_missing(val):
        return MISSING_LABEL
    if isinstance(val, (bool, np.bool_)):
        return "True" if bool(val) else "False"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        f = float(val)
        if not math.isfinite(f):
            return MISSING_LABEL
        if f.is_integer():
            return str(int(f))
        return f"{f:.6g}"
    s = str(val).strip()
    if s.lower() in _MISSING_STRINGS:
        return MISSING_LABEL
    return s


def _natural_sort_key(key: str) -> Tuple[int, float, str]:
    """
    Deterministic sort key for category labels:
    1) Numeric strings sort numerically before non-numeric text.
    2) Text strings sort case-insensitively (tie-broken by exact text).
    3) '(Missing)' always sorts last.
    """
    if key == MISSING_LABEL:
        return (2, 0.0, key)
    f = _to_finite_float(key)
    if f is not None:
        return (0, f, key)
    return (1, 0.0, key.lower() + "\x00" + key)


def _compute_numeric_stats(values: List[float]) -> Dict[str, Optional[float]]:
    """
    Computes descriptive statistics over finite floats using sample std (ddof=1) when n >= 2.
    Returns None for std when n < 2, and None for all metrics when n == 0.
    """
    n = len(values)
    if n == 0:
        return {
            "n_valid": 0,
            "mean": None,
            "median": None,
            "std": None,
            "min": None,
            "max": None,
            "sum": None,
        }
    arr = np.asarray(values, dtype=np.float64)
    std_val = float(np.std(arr, ddof=1)) if n >= 2 else None
    return {
        "n_valid": n,
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": std_val,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "sum": float(np.sum(arr)),
    }


def _build_sample_id_alignment_indices(
    target_sample_ids: List[str],
    source_sample_ids: Optional[List[str]],
    source_length: int,
    source_row_indices: Optional[np.ndarray] = None,
) -> List[Optional[int]]:
    """
    Builds an exact sample_id-aligned index mapping from target_sample_ids (length N)
    into a source array/column of length source_length.
    - If source_row_indices is provided (e.g. for a sub-clustering subset) and valid within bounds,
      uses exact row indices when source_sample_ids agrees (or is absent / default zero-indexed).
    - If source_sample_ids is provided:
      - Fast path: exact positional & ID equality when lengths match (handles duplicate IDs identically).
      - General path: exact sample_id lookup via FIFO queues per ID (preserves duplicate-ID order,
        handles reordered rows, subsets, or dropped rows without ever silently misaligning).
        Missing target IDs map to None (never dropped).
    - If source_sample_ids is absent: falls back to positional alignment only if lengths match
      or target_sample_ids are default zero-indexed indices within bounds.
    """
    n = len(target_sample_ids)
    if source_length <= 0:
        return [None] * n

    if source_row_indices is not None and len(source_row_indices) == n and n > 0:
        max_idx = int(np.max(source_row_indices))
        min_idx = int(np.min(source_row_indices))
        if min_idx >= 0 and max_idx < source_length:
            if source_sample_ids is None or len(source_sample_ids) != source_length:
                return [int(idx) for idx in source_row_indices]
            src_sids_check = [str(s) for s in source_sample_ids]
            tgt_sids_check = [str(s) for s in target_sample_ids]
            if (
                DataManager._is_default_zero_indexed(src_sids_check)
                or DataManager._is_default_zero_indexed(tgt_sids_check)
                or all(src_sids_check[int(source_row_indices[i])] == tgt_sids_check[i] for i in range(n))
            ):
                return [int(idx) for idx in source_row_indices]

    if source_sample_ids is not None and len(source_sample_ids) == source_length:
        src_sids = [str(s) for s in source_sample_ids]
        tgt_sids = [str(s) for s in target_sample_ids]

        if len(src_sids) == n and src_sids == tgt_sids:
            return list(range(n))

        id_queues: Dict[str, deque] = defaultdict(deque)
        for idx, sid in enumerate(src_sids):
            id_queues[sid].append(idx)

        mapping: List[Optional[int]] = []
        for sid in tgt_sids:
            q = id_queues.get(sid)
            if q:
                mapping.append(q.popleft())
            else:
                mapping.append(None)
        return mapping

    # Fallback only when source lacks sample_ids altogether
    if source_length == n:
        return list(range(n))
    if DataManager._is_default_zero_indexed(target_sample_ids):
        return [i if i < source_length else None for i in range(n)]
    return [None] * n


def _apply_row_filters(
    all_rows: List[Dict[str, Any]],
    available_cols: Set[str],
    filters: Optional[Dict[str, List[Any]]] = None,
    exclude_filters: Optional[Dict[str, List[Any]]] = None,
) -> Dict[str, Any]:
    """
    Validates filter columns against `available_cols`, normalizes values via `_format_group_key`,
    and applies AND-across-columns inclusion (`filters`) and exclusion (`exclude_filters`).
    """
    normalized_filters: Dict[str, List[str]] = {}
    if filters:
        for f_col, allowed_vals in filters.items():
            f_col_s = str(f_col).strip()
            if f_col_s not in available_cols:
                raise ValueError(f"Unknown filter column: '{f_col_s}'")
            if allowed_vals is None:
                continue
            if isinstance(allowed_vals, (list, tuple, set)):
                allowed_clean = [_format_group_key(v) for v in allowed_vals]
            else:
                allowed_clean = [_format_group_key(allowed_vals)]
            if allowed_clean:
                normalized_filters[f_col_s] = allowed_clean

    normalized_exclude_filters: Dict[str, List[str]] = {}
    if exclude_filters:
        for f_col, excluded_vals in exclude_filters.items():
            f_col_s = str(f_col).strip()
            if f_col_s not in available_cols:
                raise ValueError(f"Unknown exclude filter column: '{f_col_s}'")
            if excluded_vals is None:
                continue
            if isinstance(excluded_vals, (list, tuple, set)):
                excluded_clean = [_format_group_key(v) for v in excluded_vals]
            else:
                excluded_clean = [_format_group_key(excluded_vals)]
            if excluded_clean:
                normalized_exclude_filters[f_col_s] = excluded_clean

    if normalized_filters or normalized_exclude_filters:
        filter_sets = {k: set(v) for k, v in normalized_filters.items()}
        exclude_sets = {k: set(v) for k, v in normalized_exclude_filters.items()}
        matched_indices: List[int] = []
        filtered_rows: List[Dict[str, Any]] = []
        for idx, r in enumerate(all_rows):
            if all(_format_group_key(r.get(fc)) in fset for fc, fset in filter_sets.items()) and all(
                _format_group_key(r.get(ec)) not in eset for ec, eset in exclude_sets.items()
            ):
                matched_indices.append(idx)
                filtered_rows.append(r)
    else:
        matched_indices = list(range(len(all_rows)))
        filtered_rows = list(all_rows)

    return {
        "matched_indices": matched_indices,
        "filtered_rows": filtered_rows,
        "filters": normalized_filters,
        "exclude_filters": normalized_exclude_filters,
        "total_unfiltered": len(all_rows),
        "filtered_count": len(filtered_rows),
    }


class AnalysisService:
    """
    Academic analysis engine providing exact sample_id-aligned joining between
    clustering runs and source dataset metadata, split/export-only columns,
    numeric/categorical columns, projection coordinates, and per-sample signal
    summary statistics, plus multi-column pivot/cross-tab aggregations.
    """

    _apply_row_filters = staticmethod(_apply_row_filters)

    @staticmethod
    def invalidate_cache(clustering_id: Optional[str] = None) -> None:
        """Clears cached analysis table(s) from the in-memory LRU cache."""
        with _ANALYSIS_TABLE_CACHE_LOCK:
            if clustering_id is None:
                _ANALYSIS_TABLE_CACHE.clear()
                _ANALYSIS_TABLE_INFLIGHT_LOCKS.clear()
                _ANALYSIS_TABLE_INFLIGHT_REFS.clear()
            else:
                _ANALYSIS_TABLE_CACHE.pop(str(clustering_id), None)
        if clustering_id is None:
            with _NPZ_LIST_META_CACHE_LOCK:
                _NPZ_LIST_META_CACHE.clear()

    @staticmethod
    def _load_dataset_npz_path(rec: Dict[str, Any], ds_id: str) -> Optional[Path]:
        fpath = resolve_storage_path(rec.get("file_path"))
        if fpath and fpath.exists():
            return fpath
        cand = DATASETS_DIR / rec.get("project_id", "") / f"{ds_id}.npz"
        if cand.exists():
            return cand
        return None

    @staticmethod
    def list_project_clusterings(project_id: str) -> List[Dict[str, Any]]:
        """
        Lists saved clustering runs for a project enriched with dataset_id,
        dataset_name, source_name, num_samples, and reduction_method.
        """
        with get_db_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM clusterings WHERE project_id = ? ORDER BY created_at DESC",
                (project_id,),
            ).fetchall()
            ds_rows = conn.execute(
                "SELECT id, name, row_count FROM datasets WHERE project_id = ?",
                (project_id,),
            ).fetchall()
            feat_rows = conn.execute(
                "SELECT id, dataset_id, layer_id, sample_count FROM features WHERE project_id = ?",
                (project_id,),
            ).fetchall()

        ds_map = {r["id"]: dict(r) for r in ds_rows}
        feat_map = {r["id"]: dict(r) for r in feat_rows}

        out: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            try:
                params = json.loads(d.get("params_json") or "{}")
            except Exception:
                params = {}
            try:
                metrics = json.loads(d.get("metrics_json") or "{}")
            except Exception:
                metrics = {}

            source_type = (d.get("source_type") or "").strip().lower()
            source_id = d.get("source_id") or ""
            ds_id = ClusteringService._resolve_dataset_id(source_type, source_id)

            ds_info = ds_map.get(ds_id) if ds_id else None
            if ds_info is None and ds_id:
                rec = DataManager.get_dataset(ds_id)
                if rec:
                    ds_info = {"id": ds_id, "name": rec.get("name"), "row_count": rec.get("row_count")}

            dataset_name = ds_info.get("name") if ds_info else ("(Deleted Dataset)" if ds_id else None)
            if source_type in ("features", "feature"):
                f_info = feat_map.get(source_id)
                layer = f_info.get("layer_id") if f_info else None
                source_name = f"{dataset_name or 'Unknown'} · {layer}" if layer else (dataset_name or "(Features)")
            else:
                source_name = dataset_name

            num_samples: Optional[int] = None
            raw_ns = metrics.get("num_samples") if isinstance(metrics, dict) else None
            if raw_ns is None and isinstance(params, dict):
                raw_ns = params.get("num_samples")
            if raw_ns is not None:
                try:
                    num_samples = int(raw_ns)
                except Exception:
                    num_samples = None

            lin_meta = ClusteringService._parse_lineage_metadata(d, None, params)
            need_lineage_from_npz = (
                lin_meta["run_kind"] != "standard" and not lin_meta.get("lineage")
            )

            if num_samples is None or need_lineage_from_npz:
                result_path = resolve_storage_path(d.get("result_path"))
                if not result_path or not result_path.exists():
                    cand = CLUSTERS_DIR / (d.get("project_id") or "") / f"{d['id']}.npz"
                    if cand.exists():
                        result_path = cand
                stat_tok = _file_stat_token(result_path)
                if stat_tok is not None:
                    cached_meta: Optional[Tuple[Optional[int], Dict[str, Any]]] = None
                    with _NPZ_LIST_META_CACHE_LOCK:
                        if stat_tok in _NPZ_LIST_META_CACHE:
                            _NPZ_LIST_META_CACHE.move_to_end(stat_tok)
                            cached_meta = _NPZ_LIST_META_CACHE[stat_tok]
                    if cached_meta is not None:
                        c_ns, c_lin = cached_meta
                        if num_samples is None and c_ns is not None:
                            num_samples = c_ns
                        if need_lineage_from_npz and c_lin:
                            lin_meta = c_lin
                    else:
                        npz_ns: Optional[int] = None
                        npz_lin = lin_meta
                        try:
                            with np.load(str(result_path), allow_pickle=False) as npz:
                                if "cluster_labels" in npz:
                                    npz_ns = int(len(npz["cluster_labels"]))
                                elif "sample_ids" in npz:
                                    npz_ns = int(len(npz["sample_ids"]))
                                if lin_meta["run_kind"] != "standard" or "lineage_json" in npz:
                                    npz_lin = ClusteringService._parse_lineage_metadata(d, npz, params)
                        except Exception:
                            pass
                        if num_samples is None and npz_ns is not None:
                            num_samples = npz_ns
                        if need_lineage_from_npz:
                            lin_meta = npz_lin
                        with _NPZ_LIST_META_CACHE_LOCK:
                            _NPZ_LIST_META_CACHE[stat_tok] = (npz_ns, npz_lin)
                            _NPZ_LIST_META_CACHE.move_to_end(stat_tok)
                            while len(_NPZ_LIST_META_CACHE) > _NPZ_LIST_META_CACHE_MAXSIZE:
                                _NPZ_LIST_META_CACHE.popitem(last=False)
            if num_samples is None and ds_info and ds_info.get("row_count") is not None:
                num_samples = int(ds_info["row_count"])

            out.append(
                {
                    "id": d["id"],
                    "project_id": d.get("project_id"),
                    "source_type": d.get("source_type"),
                    "source_id": source_id,
                    "dataset_id": ds_id,
                    "dataset_name": dataset_name,
                    "source_name": source_name,
                    "algorithm": d.get("algorithm"),
                    "run_kind": lin_meta["run_kind"],
                    "parent_clustering_id": lin_meta["parent_clustering_id"],
                    "root_clustering_id": lin_meta["root_clustering_id"],
                    "parent_clusters": lin_meta["parent_clusters"],
                    "hierarchy_depth": lin_meta["hierarchy_depth"],
                    "label_prefix": lin_meta["label_prefix"],
                    "cluster_label_map": lin_meta["cluster_label_map"],
                    "reduction_method": params.get("reduction_method", "pca"),
                    "num_samples": num_samples,
                    "params": params,
                    "metrics": metrics,
                    "created_at": d.get("created_at"),
                }
            )
        return sanitize_for_json(out)

    @staticmethod
    def _populate_signal_summary_stats(
        rows: List[Dict[str, Any]],
        sig_matrix: np.ndarray,
        valid_row_positions: List[int],
        valid_src_indices: Optional[List[int]] = None,
        prefix: str = "sig_",
    ) -> None:
        """
        Vectorized per-sample signal summary statistics ({prefix}mean, {prefix}std (ddof=1),
        {prefix}min, {prefix}max, {prefix}peak_abs, {prefix}rms).
        Initializes all rows to None first so unmatched or non-finite rows stay explicitly None.
        """
        k_mean = f"{prefix}mean"
        k_std = f"{prefix}std"
        k_min = f"{prefix}min"
        k_max = f"{prefix}max"
        k_peak = f"{prefix}peak_abs"
        k_rms = f"{prefix}rms"

        for r_out in rows:
            r_out[k_mean] = None
            r_out[k_std] = None
            r_out[k_min] = None
            r_out[k_max] = None
            r_out[k_peak] = None
            r_out[k_rms] = None

        if not valid_row_positions:
            return

        if valid_src_indices is not None:
            sig_mat = np.asarray(
                sig_matrix[np.asarray(valid_src_indices, dtype=np.int64)],
                dtype=np.float64,
            )
        else:
            sig_mat = np.asarray(
                sig_matrix[np.asarray(valid_row_positions, dtype=np.int64)],
                dtype=np.float64,
            )

        if sig_mat.ndim != 2 or sig_mat.shape[0] == 0 or sig_mat.shape[1] == 0:
            return

        n_valid_rows, n_cols = sig_mat.shape
        finite_mask = np.isfinite(sig_mat)
        if bool(np.all(finite_mask)):
            means_l = np.mean(sig_mat, axis=1).tolist()
            stds_l = (
                np.std(sig_mat, axis=1, ddof=1).tolist()
                if n_cols >= 2
                else [0.0] * n_valid_rows
            )
            mins_arr = np.min(sig_mat, axis=1)
            maxs_arr = np.max(sig_mat, axis=1)
            mins_l = mins_arr.tolist()
            maxs_l = maxs_arr.tolist()
            peaks_l = np.maximum(np.abs(mins_arr), np.abs(maxs_arr)).tolist()
            rms_l = np.sqrt(
                np.einsum("ij,ij->i", sig_mat, sig_mat) / float(n_cols)
            ).tolist()
            for k, i_row in enumerate(valid_row_positions):
                r_out = rows[i_row]
                r_out[k_mean] = means_l[k]
                r_out[k_std] = stds_l[k]
                r_out[k_min] = mins_l[k]
                r_out[k_max] = maxs_l[k]
                r_out[k_peak] = peaks_l[k]
                r_out[k_rms] = rms_l[k]
        else:
            valid_counts = np.sum(finite_mask, axis=1)
            has_any = valid_counts > 0
            clean = np.where(finite_mask, sig_mat, np.nan)
            means_l: List[Optional[float]] = [None] * n_valid_rows
            stds_l: List[Optional[float]] = [None] * n_valid_rows
            mins_l: List[Optional[float]] = [None] * n_valid_rows
            maxs_l: List[Optional[float]] = [None] * n_valid_rows
            peaks_l: List[Optional[float]] = [None] * n_valid_rows
            rms_l: List[Optional[float]] = [None] * n_valid_rows
            if bool(np.any(has_any)):
                any_positions = np.flatnonzero(has_any)
                sub = clean[any_positions]
                sub_counts = valid_counts[any_positions]
                sub_means = np.nanmean(sub, axis=1).tolist()
                sub_mins_arr = np.nanmin(sub, axis=1)
                sub_maxs_arr = np.nanmax(sub, axis=1)
                sub_mins = sub_mins_arr.tolist()
                sub_maxs = sub_maxs_arr.tolist()
                sub_peaks = np.maximum(
                    np.abs(sub_mins_arr), np.abs(sub_maxs_arr)
                ).tolist()
                sub_rms = np.sqrt(np.nanmean(sub * sub, axis=1)).tolist()
                sub_stds_arr = np.zeros(len(any_positions), dtype=np.float64)
                ge2 = sub_counts >= 2
                if bool(np.any(ge2)):
                    sub_stds_arr[ge2] = np.nanstd(sub[ge2], axis=1, ddof=1)
                sub_stds = sub_stds_arr.tolist()
                for idx_sub, k in enumerate(any_positions.tolist()):
                    means_l[k] = sub_means[idx_sub]
                    stds_l[k] = sub_stds[idx_sub]
                    mins_l[k] = sub_mins[idx_sub]
                    maxs_l[k] = sub_maxs[idx_sub]
                    peaks_l[k] = sub_peaks[idx_sub]
                    rms_l[k] = sub_rms[idx_sub]
            for k, i_row in enumerate(valid_row_positions):
                r_out = rows[i_row]
                r_out[k_mean] = means_l[k]
                r_out[k_std] = stds_l[k]
                r_out[k_min] = mins_l[k]
                r_out[k_max] = maxs_l[k]
                r_out[k_peak] = peaks_l[k]
                r_out[k_rms] = rms_l[k]

    @staticmethod
    def _compute_table_cache_fingerprint(
        c_data: Dict[str, Any],
        result_path: Path,
        source_type: str,
        source_id: str,
        dataset_id: Optional[str],
        feature_fp: Optional[Path],
    ) -> Tuple[Any, ...]:
        """Builds a lightweight fingerprint over DB metadata and file mtime/size tokens."""
        ds_tokens: List[Tuple[Any, ...]] = []
        if dataset_id:
            try:
                chain = list(DataManager.resolve_dataset_chain(dataset_id))
                seen_ids = set(chain)
                try:
                    for lin_entry in DataManager.resolve_full_dataset_lineage(dataset_id):
                        lin_id = str(lin_entry.get("dataset_id") or "").strip()
                        if lin_id and lin_id not in seen_ids:
                            seen_ids.add(lin_id)
                            chain.append(lin_id)
                except Exception:
                    pass
                for ancestor_id in chain:
                    ds_rec = DataManager.get_dataset(ancestor_id)
                    if not ds_rec:
                        ds_tokens.append((ancestor_id, None))
                        continue
                    ds_meta = ds_rec.get("metadata")
                    if not isinstance(ds_meta, str):
                        try:
                            ds_meta = json.dumps(ds_meta, sort_keys=True, default=str)
                        except Exception:
                            ds_meta = str(ds_meta)
                    ds_npz = AnalysisService._load_dataset_npz_path(ds_rec, ancestor_id)
                    ds_tokens.append(
                        (
                            ancestor_id,
                            ds_rec.get("name"),
                            ds_rec.get("row_count"),
                            ds_meta,
                            _file_stat_token(ds_npz),
                        )
                    )
            except Exception:
                ds_tokens.append((dataset_id, "err"))

        return (
            c_data.get("id"),
            c_data.get("project_id"),
            source_type,
            source_id,
            c_data.get("algorithm"),
            c_data.get("params_json"),
            c_data.get("metrics_json"),
            c_data.get("run_kind"),
            c_data.get("parent_clustering_id"),
            c_data.get("root_clustering_id"),
            c_data.get("parent_clusters_json"),
            c_data.get("hierarchy_depth"),
            _file_stat_token(result_path),
            _file_stat_token(feature_fp),
            tuple(ds_tokens),
        )

    @staticmethod
    def get_clustering_analysis_table(clustering_id: str) -> Dict[str, Any]:
        """
        Builds (or returns from mtime-validated LRU cache) a 100% sample_id-aligned
        analysis table joining a clustering run with dataset metadata and signal stats.
        """
        with get_db_connection() as conn:
            row = conn.execute(
                "SELECT * FROM clusterings WHERE id = ?", (clustering_id,)
            ).fetchone()
            if not row:
                raise ValueError(f"Clustering run {clustering_id} not found")
            c_data = dict(row)

        result_path = resolve_storage_path(c_data.get("result_path"))
        if not result_path or not result_path.exists():
            cand = CLUSTERS_DIR / (c_data.get("project_id") or "") / f"{clustering_id}.npz"
            if cand.exists():
                result_path = cand
            else:
                raise FileNotFoundError(
                    f"Clustering result file not found: {c_data.get('result_path')}"
                )

        source_type = (c_data.get("source_type") or "").strip().lower()
        source_id = str(c_data.get("source_id") or "")
        dataset_id = ClusteringService._resolve_dataset_id(source_type, source_id)

        feature_fp: Optional[Path] = None
        if source_type in ("features", "feature") and source_id:
            try:
                with get_db_connection() as conn:
                    frow = conn.execute(
                        "SELECT file_path FROM features WHERE id = ?", (source_id,)
                    ).fetchone()
                if frow:
                    cand_fp = resolve_storage_path(frow["file_path"])
                    if cand_fp and cand_fp.exists():
                        feature_fp = cand_fp
            except Exception:
                feature_fp = None

        fingerprint = AnalysisService._compute_table_cache_fingerprint(
            c_data=c_data,
            result_path=result_path,
            source_type=source_type,
            source_id=source_id,
            dataset_id=dataset_id,
            feature_fp=feature_fp,
        )

        # Fast path: check LRU cache
        with _ANALYSIS_TABLE_CACHE_LOCK:
            cached = _ANALYSIS_TABLE_CACHE.get(clustering_id)
            if cached is not None and cached[0] == fingerprint:
                _ANALYSIS_TABLE_CACHE.move_to_end(clustering_id)
                return cached[1]
            inflight_lock = _ANALYSIS_TABLE_INFLIGHT_LOCKS.get(clustering_id)
            if inflight_lock is None:
                inflight_lock = threading.Lock()
                _ANALYSIS_TABLE_INFLIGHT_LOCKS[clustering_id] = inflight_lock
                _ANALYSIS_TABLE_INFLIGHT_REFS[clustering_id] = 0
            _ANALYSIS_TABLE_INFLIGHT_REFS[clustering_id] = _ANALYSIS_TABLE_INFLIGHT_REFS.get(clustering_id, 0) + 1

        # Coalesce concurrent cold loads for the same clustering_id (e.g. parallel /schema + /rows)
        try:
            with inflight_lock:
                with _ANALYSIS_TABLE_CACHE_LOCK:
                    cached = _ANALYSIS_TABLE_CACHE.get(clustering_id)
                    if cached is not None and cached[0] == fingerprint:
                        _ANALYSIS_TABLE_CACHE.move_to_end(clustering_id)
                        return cached[1]

                table = AnalysisService._build_clustering_analysis_table(
                    clustering_id=clustering_id,
                    c_data=c_data,
                    result_path=result_path,
                    source_type=source_type,
                    source_id=source_id,
                    dataset_id=dataset_id,
                    feature_fp=feature_fp,
                )

                with _ANALYSIS_TABLE_CACHE_LOCK:
                    _ANALYSIS_TABLE_CACHE[clustering_id] = (fingerprint, table)
                    _ANALYSIS_TABLE_CACHE.move_to_end(clustering_id)
                    while len(_ANALYSIS_TABLE_CACHE) > _ANALYSIS_TABLE_CACHE_MAXSIZE:
                        _ANALYSIS_TABLE_CACHE.popitem(last=False)
                return table
        finally:
            with _ANALYSIS_TABLE_CACHE_LOCK:
                ref_cnt = _ANALYSIS_TABLE_INFLIGHT_REFS.get(clustering_id, 0) - 1
                if ref_cnt <= 0:
                    _ANALYSIS_TABLE_INFLIGHT_REFS.pop(clustering_id, None)
                    if _ANALYSIS_TABLE_INFLIGHT_LOCKS.get(clustering_id) is inflight_lock:
                        _ANALYSIS_TABLE_INFLIGHT_LOCKS.pop(clustering_id, None)
                else:
                    _ANALYSIS_TABLE_INFLIGHT_REFS[clustering_id] = ref_cnt

    @staticmethod
    def _build_clustering_analysis_table(
        clustering_id: str,
        c_data: Dict[str, Any],
        result_path: Path,
        source_type: str,
        source_id: str,
        dataset_id: Optional[str],
        feature_fp: Optional[Path],
    ) -> Dict[str, Any]:
        """
        Builds a 100% sample_id-aligned analysis table joining a clustering run with:
        - Clustering outputs: cluster_label, confidence, uncertainty, prob_cluster_*,
          projection coordinates (proj_x, proj_y, proj_z), and ground_truth.
        - Source dataset / feature columns: split columns, export_only metadata columns,
          extra/categorical/numeric columns across the dataset lineage chain.
        - Per-sample signal summary statistics: sig_mean, sig_std (ddof=1), sig_min,
          sig_max, sig_peak_abs, sig_rms.

        Never drops samples; missing/unmatched values are preserved explicitly.
        """
        try:
            params = json.loads(c_data.get("params_json") or "{}")
        except Exception:
            params = {}
        try:
            metrics = json.loads(c_data.get("metrics_json") or "{}")
        except Exception:
            metrics = {}

        with np.load(str(result_path), allow_pickle=False) as npz:
            cluster_labels = np.asarray(npz["cluster_labels"]).reshape(-1)
            probabilities = npz["probabilities"] if "probabilities" in npz else None
            confidence = npz["confidence"] if "confidence" in npz else None
            uncertainty = npz["uncertainty"] if "uncertainty" in npz else None
            cluster_ids = (
                [int(c) for c in npz["cluster_ids"]]
                if "cluster_ids" in npz
                else sorted([int(c) for c in np.unique(cluster_labels) if int(c) >= 0])
            )
            raw_sample_ids = (
                [s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in npz["sample_ids"]]
                if "sample_ids" in npz
                else None
            )
            source_row_indices = (
                np.asarray(npz["source_row_indices"], dtype=np.int64).reshape(-1)
                if "source_row_indices" in npz and len(npz["source_row_indices"]) == len(cluster_labels)
                else None
            )
            cluster_path_labels = (
                [s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in npz["cluster_path_labels"]]
                if "cluster_path_labels" in npz and len(npz["cluster_path_labels"]) == len(cluster_labels)
                else None
            )
            parent_cluster_paths = (
                [s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in npz["parent_cluster_paths"]]
                if "parent_cluster_paths" in npz and len(npz["parent_cluster_paths"]) == len(cluster_labels)
                else None
            )
            root_cluster_labels = (
                [s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in npz["root_cluster_labels"]]
                if "root_cluster_labels" in npz and len(npz["root_cluster_labels"]) == len(cluster_labels)
                else None
            )
            pca_2d = npz["pca_2d"] if "pca_2d" in npz else None
            pca_3d = npz["pca_3d"] if "pca_3d" in npz else None
            raw_gt = npz["ground_truth"] if "ground_truth" in npz else None
            reduction_method = (
                str(npz["reduction_method"].item()).strip().lower()
                if "reduction_method" in npz
                else str(params.get("reduction_method", "pca")).strip().lower()
            )
            lineage_meta = ClusteringService._parse_lineage_metadata(c_data, npz, params)

        num_samples = int(len(cluster_labels))
        is_hierarchical = lineage_meta["run_kind"] in ("subcluster", "merged") or cluster_path_labels is not None

        # Resolve canonical sample_ids for clustering rows (subset-safe via source_row_indices)
        sample_ids: Optional[List[str]] = None
        if (
            raw_sample_ids is not None
            and len(raw_sample_ids) == num_samples
            and (is_hierarchical or not DataManager._is_default_zero_indexed(raw_sample_ids))
        ):
            sample_ids = raw_sample_ids
            if (
                is_hierarchical
                and source_row_indices is not None
                and dataset_id
                and num_samples > 0
                and DataManager._is_default_zero_indexed(raw_sample_ids)
            ):
                try:
                    full_sids = DataManager.load_sample_ids(dataset_id, expected_count=None)
                    if full_sids and int(np.max(source_row_indices)) < len(full_sids) and not DataManager._is_default_zero_indexed(full_sids):
                        sample_ids = [str(full_sids[int(idx)]) for idx in source_row_indices]
                except Exception:
                    pass
        else:
            if feature_fp is not None:
                try:
                    with np.load(str(feature_fp), allow_pickle=False) as fnpz:
                        if "sample_ids" in fnpz:
                            fsids = [
                                s.decode("utf-8") if isinstance(s, bytes) else str(s)
                                for s in fnpz["sample_ids"]
                            ]
                            if source_row_indices is not None and num_samples > 0 and int(np.max(source_row_indices)) < len(fsids):
                                candidate = [fsids[int(idx)] for idx in source_row_indices]
                                if not DataManager._is_default_zero_indexed(fsids):
                                    sample_ids = candidate
                            elif len(fsids) == num_samples and not DataManager._is_default_zero_indexed(fsids):
                                sample_ids = fsids
                except Exception:
                    pass
            if sample_ids is None and dataset_id:
                try:
                    if source_row_indices is not None and num_samples > 0:
                        full_sids = DataManager.load_sample_ids(dataset_id, expected_count=None)
                        if full_sids and int(np.max(source_row_indices)) < len(full_sids):
                            sample_ids = [str(full_sids[int(idx)]) for idx in source_row_indices]
                    else:
                        loaded_sids = DataManager.load_sample_ids(dataset_id, expected_count=num_samples)
                        if loaded_sids and len(loaded_sids) == num_samples:
                            sample_ids = [str(s) for s in loaded_sids]
                except Exception:
                    pass
            if sample_ids is None:
                if raw_sample_ids is not None and len(raw_sample_ids) == num_samples:
                    sample_ids = raw_sample_ids
                else:
                    sample_ids = [str(i) for i in range(num_samples)]

        # Sanitize ground truth from clustering .npz
        ground_truth = ClusteringService._sanitize_ground_truth(
            raw_gt, num_samples, include_ground_truth=True
        )

        # Build base rows with clustering columns
        rows: List[Dict[str, Any]] = []
        has_prob_cols = (
            probabilities is not None
            and probabilities.ndim == 2
            and probabilities.shape[0] == num_samples
            and probabilities.shape[1] > 0
        )
        prob_col_names: List[str] = []
        if has_prob_cols:
            prob_cids = (
                cluster_ids
                if len(cluster_ids) == probabilities.shape[1]
                else list(range(probabilities.shape[1]))
            )
            prob_col_names = [f"prob_cluster_{c}" for c in prob_cids]

        has_proj = (pca_2d is not None and len(pca_2d) == num_samples) or (
            pca_3d is not None and len(pca_3d) == num_samples
        )

        has_root_cluster_col = bool(
            is_hierarchical
            and root_cluster_labels is not None
            and (
                int(lineage_meta.get("hierarchy_depth") or 0) >= 2
                or (parent_cluster_paths is not None and any(root_cluster_labels[i] != parent_cluster_paths[i] for i in range(num_samples)))
            )
        )
        label_map = lineage_meta.get("cluster_label_map") or {}

        for i in range(num_samples):
            conf_val: Optional[float] = 1.0
            if confidence is not None and i < len(confidence):
                c_f = float(confidence[i])
                conf_val = c_f if math.isfinite(c_f) else None
            unc_val: Optional[float] = 0.0
            if uncertainty is not None and i < len(uncertainty):
                u_f = float(uncertainty[i])
                unc_val = u_f if math.isfinite(u_f) else None

            rec_row: Dict[str, Any] = {
                "sample_id": str(sample_ids[i]),
                "cluster_label": int(cluster_labels[i]),
                "confidence": conf_val,
                "uncertainty": unc_val,
            }
            if is_hierarchical:
                rec_row["cluster_path"] = (
                    str(cluster_path_labels[i])
                    if (cluster_path_labels is not None and i < len(cluster_path_labels))
                    else ClusteringService._resolve_cluster_display_token(int(cluster_labels[i]), label_map)
                )
                if parent_cluster_paths is not None and i < len(parent_cluster_paths):
                    rec_row["parent_cluster"] = str(parent_cluster_paths[i])
                if has_root_cluster_col and root_cluster_labels is not None and i < len(root_cluster_labels):
                    rec_row["root_cluster"] = str(root_cluster_labels[i])

            if has_prob_cols:
                for p_idx, p_col in enumerate(prob_col_names):
                    pv = float(probabilities[i, p_idx])
                    rec_row[p_col] = pv if math.isfinite(pv) else None

            if has_proj:
                if pca_3d is not None and i < len(pca_3d):
                    x3, y3, z3 = float(pca_3d[i, 0]), float(pca_3d[i, 1]), float(pca_3d[i, 2])
                else:
                    x3 = y3 = z3 = 0.0
                if pca_2d is not None and i < len(pca_2d):
                    x2, y2 = float(pca_2d[i, 0]), float(pca_2d[i, 1])
                else:
                    x2, y2 = x3, y3
                if reduction_method == "pca":
                    px, py, pz = x3, y3, z3
                else:
                    px, py, pz = x2, y2, z3
                rec_row["proj_x"] = px if math.isfinite(px) else None
                rec_row["proj_y"] = py if math.isfinite(py) else None
                rec_row["proj_z"] = pz if math.isfinite(pz) else None

            if ground_truth is not None and i < len(ground_truth):
                gt_raw = ground_truth[i]
                if _is_missing(gt_raw):
                    rec_row["ground_truth"] = None
                else:
                    rec_row["ground_truth"] = ClusteringService._format_gt_scalar(gt_raw)

            rows.append(rec_row)

        # Reserved names so dataset columns never silently overwrite core clustering columns
        reserved_core = {
            "sample_id", "cluster_label", "confidence", "uncertainty", "proj_x", "proj_y", "proj_z",
            "raw_sig_mean", "raw_sig_std", "raw_sig_min", "raw_sig_max", "raw_sig_peak_abs", "raw_sig_rms",
        }
        if is_hierarchical:
            reserved_core.add("cluster_path")
            if parent_cluster_paths is not None:
                reserved_core.add("parent_cluster")
            if has_root_cluster_col:
                reserved_core.add("root_cluster")
        reserved_core.update(prob_col_names)

        # Collect dataset metadata, export_only cols, extra columns, tabular cols, and signal stats
        dataset_name: Optional[str] = None
        export_only_set = set(DataManager.get_export_only_columns(dataset_id)) if dataset_id else set()
        schema_col_types: Dict[str, str] = {}
        joined_extra_cols: Dict[str, List[Any]] = {}
        extra_col_order: List[str] = []
        tabular_numeric_cols: Dict[str, List[Optional[float]]] = {}
        tabular_col_order: List[str] = []
        signal_stats_added = False
        raw_signal_stats_added = False
        gt_from_dataset = ground_truth is not None

        def _add_extra_col(col_name: str, aligned_vals: List[Any]) -> None:
            clean_name = str(col_name).strip()
            if not clean_name or clean_name in reserved_core or clean_name == "ground_truth":
                return
            if clean_name in joined_extra_cols:
                return
            joined_extra_cols[clean_name] = aligned_vals
            extra_col_order.append(clean_name)

        # 1) Feature .npz extra_columns_json (exact sample_id alignment against feature npz)
        if feature_fp is not None:
            try:
                with np.load(str(feature_fp), allow_pickle=False) as fnpz:
                    f_sids = (
                        [s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in fnpz["sample_ids"]]
                        if "sample_ids" in fnpz
                        else None
                    )
                    if "export_only_columns_json" in fnpz:
                        try:
                            for ec in json.loads(str(fnpz["export_only_columns_json"].item())):
                                export_only_set.add(str(ec))
                        except Exception:
                            pass
                    if "extra_columns_json" in fnpz:
                        parsed = json.loads(str(fnpz["extra_columns_json"].item()))
                        if isinstance(parsed, dict):
                            for col_name, col_vals in parsed.items():
                                if not isinstance(col_vals, list):
                                    continue
                                idx_map = _build_sample_id_alignment_indices(
                                    sample_ids, f_sids, len(col_vals), source_row_indices=source_row_indices
                                )
                                aligned = [
                                    col_vals[src_i] if src_i is not None else None
                                    for src_i in idx_map
                                ]
                                _add_extra_col(col_name, aligned)
            except Exception:
                pass

        # 2) Dataset lineage chain: exact sample_id-aligned join for extra_columns, labels,
        #    tabular columns, and per-sample signal summary statistics
        if dataset_id:
            chain = DataManager.resolve_dataset_chain(dataset_id)
            for ds_idx, ancestor_id in enumerate(chain):
                ds_rec = DataManager.get_dataset(ancestor_id)
                if not ds_rec:
                    continue
                if ds_idx == 0:
                    dataset_name = ds_rec.get("name")

                ds_meta = ds_rec.get("metadata") or {}
                if isinstance(ds_meta, str):
                    try:
                        ds_meta = json.loads(ds_meta)
                    except Exception:
                        ds_meta = {}

                # Collect declared column types from schema_config
                sc_cols = (ds_meta.get("schema_config") or {}).get("columns") or {}
                if isinstance(sc_cols, list):
                    sc_cols = {c["name"]: c for c in sc_cols if isinstance(c, dict) and "name" in c}
                if isinstance(sc_cols, dict):
                    for c_name, c_cfg in sc_cols.items():
                        if isinstance(c_cfg, dict) and c_cfg.get("type") and c_name not in schema_col_types:
                            schema_col_types[str(c_name)] = str(c_cfg["type"]).lower()

                for ec in ds_meta.get("export_only_columns") or []:
                    export_only_set.add(str(ec))

                ds_npz_path = AnalysisService._load_dataset_npz_path(ds_rec, ancestor_id)
                ds_sids: Optional[List[str]] = None

                if ds_npz_path and ds_npz_path.exists():
                    try:
                        with np.load(str(ds_npz_path), allow_pickle=False) as dnpz:
                            if "sample_ids" in dnpz:
                                ds_sids = [
                                    s.decode("utf-8") if isinstance(s, bytes) else str(s)
                                    for s in dnpz["sample_ids"]
                                ]
                            if "export_only_columns_json" in dnpz:
                                try:
                                    for ec in json.loads(str(dnpz["export_only_columns_json"].item())):
                                        export_only_set.add(str(ec))
                                except Exception:
                                    pass

                            # If dataset's own sample_ids are default zero-indexed, try resolving real sample_ids
                            if ds_sids is not None and DataManager._is_default_zero_indexed(ds_sids):
                                try:
                                    real_sids = DataManager.load_sample_ids(ancestor_id, expected_count=len(ds_sids))
                                    if real_sids and len(real_sids) == len(ds_sids):
                                        ds_sids = [str(s) for s in real_sids]
                                except Exception:
                                    pass

                            # Extra columns (includes split columns, export_only cols, non-sequence metadata)
                            if "extra_columns_json" in dnpz:
                                parsed_extra = json.loads(str(dnpz["extra_columns_json"].item()))
                                if isinstance(parsed_extra, dict):
                                    for col_name, col_vals in parsed_extra.items():
                                        if not isinstance(col_vals, list):
                                            continue
                                        idx_map = _build_sample_id_alignment_indices(
                                            sample_ids, ds_sids, len(col_vals), source_row_indices=source_row_indices
                                        )
                                        aligned = [
                                            col_vals[src_i] if src_i is not None else None
                                            for src_i in idx_map
                                        ]
                                        _add_extra_col(col_name, aligned)

                            # Fallback ground_truth from dataset labels if absent from clustering .npz
                            if not gt_from_dataset and "labels" in dnpz:
                                ds_lbls = np.asarray(dnpz["labels"])
                                if ds_lbls.ndim == 2 and ds_lbls.shape[1] == 1:
                                    ds_lbls = ds_lbls.squeeze(1)
                                if ds_lbls.ndim == 1 and len(ds_lbls) > 0:
                                    idx_map = _build_sample_id_alignment_indices(
                                        sample_ids, ds_sids, len(ds_lbls), source_row_indices=source_row_indices
                                    )
                                    for i_row, src_i in enumerate(idx_map):
                                        if src_i is None or _is_missing(ds_lbls[src_i]):
                                            rows[i_row]["ground_truth"] = None
                                        else:
                                            rows[i_row]["ground_truth"] = ClusteringService._format_gt_scalar(
                                                ds_lbls[src_i]
                                            )
                                    gt_from_dataset = True

                            # Per-sample signal summary statistics from the primary dataset's signal matrix
                            if not signal_stats_added and "data" in dnpz:
                                raw_data = np.asarray(dnpz["data"])
                                if raw_data.ndim == 1:
                                    raw_data = raw_data.reshape(1, -1)
                                elif raw_data.ndim > 2:
                                    raw_data = raw_data.reshape(raw_data.shape[0], -1)

                                if raw_data.ndim == 2 and raw_data.shape[0] > 0 and raw_data.shape[1] > 0:
                                    idx_map = _build_sample_id_alignment_indices(
                                        sample_ids, ds_sids, raw_data.shape[0], source_row_indices=source_row_indices
                                    )
                                    valid_row_positions: List[int] = []
                                    valid_src_indices: List[int] = []
                                    for i_row, src_i in enumerate(idx_map):
                                        if src_i is not None:
                                            valid_row_positions.append(i_row)
                                            valid_src_indices.append(src_i)

                                    AnalysisService._populate_signal_summary_stats(
                                        rows=rows,
                                        sig_matrix=raw_data,
                                        valid_row_positions=valid_row_positions,
                                        valid_src_indices=valid_src_indices,
                                        prefix="sig_",
                                    )
                                    signal_stats_added = True

                                    # Expose named tabular numeric columns for non-sequence tabular datasets
                                    meta_cols = [str(c) for c in (ds_meta.get("columns") or [])]
                                    has_seq = bool(ds_meta.get("has_sequence"))
                                    seq_groups = DataManager.detect_sequence_groups(meta_cols) if meta_cols else []
                                    if (
                                        not has_seq
                                        and not seq_groups
                                        and meta_cols
                                        and len(meta_cols) == raw_data.shape[1]
                                        and raw_data.shape[1] <= 30
                                    ):
                                        for c_idx, col_name in enumerate(meta_cols):
                                            if (
                                                col_name in reserved_core
                                                or col_name == "ground_truth"
                                                or col_name in joined_extra_cols
                                                or col_name in tabular_numeric_cols
                                            ):
                                                continue
                                            col_vals_num: List[Optional[float]] = []
                                            for src_i in idx_map:
                                                if src_i is None:
                                                    col_vals_num.append(None)
                                                else:
                                                    v = float(raw_data[src_i, c_idx])
                                                    col_vals_num.append(v if math.isfinite(v) else None)
                                            tabular_numeric_cols[col_name] = col_vals_num
                                            tabular_col_order.append(col_name)
                    except Exception:
                        pass

                # Fallback to source CSV extra columns if none found yet in this dataset
                if not joined_extra_cols:
                    csv_extra = DataManager._extract_extra_columns_from_source_csv(ds_rec)
                    if csv_extra:
                        for col_name, col_vals in csv_extra.items():
                            idx_map = _build_sample_id_alignment_indices(
                                sample_ids, ds_sids, len(col_vals), source_row_indices=source_row_indices
                            )
                            aligned = [
                                col_vals[src_i] if src_i is not None else None
                                for src_i in idx_map
                            ]
                            _add_extra_col(col_name, aligned)

        # 3) Root raw signal summary stats when clustering runs on a derived/processed/split/balanced/feature dataset
        if dataset_id and num_samples > 0:
            try:
                full_lineage = DataManager.resolve_full_dataset_lineage(dataset_id)
                root_raw_entry = next(
                    (item for item in full_lineage if not item.get("is_feature_dataset")),
                    None,
                )
                root_raw_id = str(root_raw_entry.get("dataset_id") or "").strip() if root_raw_entry else ""
                if root_raw_id and root_raw_id != str(dataset_id).strip():
                    from app.services.lineage_service import LineageService

                    raw_align = LineageService.align_clustering_to_dataset(
                        clustering_id=clustering_id,
                        target_dataset_id=root_raw_id,
                        signal_source="raw",
                    )
                    aligned_raw = raw_align.get("aligned_signals")
                    matched_mask = raw_align.get("matched_mask")
                    if (
                        aligned_raw is not None
                        and matched_mask is not None
                        and aligned_raw.ndim == 2
                        and aligned_raw.shape[0] == num_samples
                        and aligned_raw.shape[1] > 0
                    ):
                        matched_positions = [
                            i_row for i_row, is_m in enumerate(matched_mask.tolist()) if bool(is_m)
                        ]
                        if matched_positions:
                            AnalysisService._populate_signal_summary_stats(
                                rows=rows,
                                sig_matrix=aligned_raw,
                                valid_row_positions=matched_positions,
                                valid_src_indices=None,
                                prefix="raw_sig_",
                            )
                            raw_signal_stats_added = True
            except Exception:
                raw_signal_stats_added = False

        # Merge extra columns into rows with clean numeric vs categorical type parsing
        inferred_extra_kinds: Dict[str, str] = {}
        for col_name in extra_col_order:
            raw_vals = joined_extra_cols[col_name]
            declared_type = schema_col_types.get(col_name)
            parsed_floats: List[Optional[float]] = []
            non_missing_count = 0
            numeric_ok_count = 0

            for rv in raw_vals:
                if _is_missing(rv):
                    parsed_floats.append(None)
                else:
                    non_missing_count += 1
                    fv = _to_finite_float(rv)
                    parsed_floats.append(fv)
                    if fv is not None:
                        numeric_ok_count += 1

            is_numeric_col = False
            if declared_type == "numeric" and (non_missing_count == 0 or numeric_ok_count == non_missing_count):
                is_numeric_col = True
            elif declared_type != "categorical" and non_missing_count > 0 and numeric_ok_count == non_missing_count:
                is_numeric_col = True

            inferred_extra_kinds[col_name] = "numeric" if is_numeric_col else "categorical"

            for i_row in range(num_samples):
                if is_numeric_col:
                    rows[i_row][col_name] = parsed_floats[i_row]
                else:
                    rv = raw_vals[i_row]
                    if _is_missing(rv):
                        rows[i_row][col_name] = None
                    else:
                        rows[i_row][col_name] = str(rv).strip()

        # Merge tabular numeric columns into rows
        for col_name in tabular_col_order:
            col_vals_num = tabular_numeric_cols[col_name]
            for i_row in range(num_samples):
                rows[i_row][col_name] = col_vals_num[i_row]

        # Build ordered column schema descriptors
        proj_label_prefix = {"pca": "PCA", "tsne": "t-SNE", "umap": "UMAP"}.get(
            reduction_method, "Proj"
        )
        col_specs: List[Tuple[str, str, str, str]] = [
            ("sample_id", "Sample ID", "id", "clustering"),
            ("cluster_label", "Cluster Label", "categorical", "clustering"),
        ]
        if is_hierarchical:
            col_specs.append(("cluster_path", "Cluster Path", "categorical", "clustering"))
            if parent_cluster_paths is not None:
                col_specs.append(("parent_cluster", "Parent Cluster", "categorical", "clustering"))
            if has_root_cluster_col:
                col_specs.append(("root_cluster", "Root Cluster", "categorical", "clustering"))
        if gt_from_dataset:
            gt_vals = [r.get("ground_truth") for r in rows]
            gt_non_missing = [v for v in gt_vals if not _is_missing(v)]
            gt_all_num = len(gt_non_missing) > 0 and all(_to_finite_float(v) is not None for v in gt_non_missing)
            gt_unique = len({_format_group_key(v) for v in gt_non_missing})
            gt_kind = "numeric" if (gt_all_num and gt_unique > 50) else "categorical"
            col_specs.append(("ground_truth", "Ground Truth", gt_kind, "clustering"))

        # Export-only & split columns first, then other dataset metadata, then tabular numeric
        eo_ordered = [c for c in extra_col_order if c in export_only_set]
        other_extra_ordered = [c for c in extra_col_order if c not in export_only_set]
        for col_name in eo_ordered:
            col_specs.append((col_name, col_name, inferred_extra_kinds[col_name], "export_only"))
        for col_name in other_extra_ordered:
            col_specs.append((col_name, col_name, inferred_extra_kinds[col_name], "metadata"))
        for col_name in tabular_col_order:
            col_specs.append((col_name, col_name, "numeric", "tabular"))

        # Clustering confidence / uncertainty / probabilities
        col_specs.append(("confidence", "Confidence", "numeric", "clustering"))
        col_specs.append(("uncertainty", "Uncertainty", "numeric", "clustering"))
        for p_col in prob_col_names:
            col_specs.append((p_col, p_col.replace("_", " ").title(), "numeric", "clustering"))

        # Signal summary stats
        if signal_stats_added:
            col_specs.extend(
                [
                    ("sig_mean", "Signal Mean", "numeric", "signal_stats"),
                    ("sig_std", "Signal Std (ddof=1)", "numeric", "signal_stats"),
                    ("sig_min", "Signal Min", "numeric", "signal_stats"),
                    ("sig_max", "Signal Max", "numeric", "signal_stats"),
                    ("sig_peak_abs", "Signal Peak |x|", "numeric", "signal_stats"),
                    ("sig_rms", "Signal RMS", "numeric", "signal_stats"),
                ]
            )

        # Raw signal summary stats (when active dataset is derived from a root raw signal)
        if raw_signal_stats_added:
            col_specs.extend(
                [
                    ("raw_sig_mean", "Raw Signal Mean", "numeric", "raw_signal_stats"),
                    ("raw_sig_std", "Raw Signal Std (ddof=1)", "numeric", "raw_signal_stats"),
                    ("raw_sig_min", "Raw Signal Min", "numeric", "raw_signal_stats"),
                    ("raw_sig_max", "Raw Signal Max", "numeric", "raw_signal_stats"),
                    ("raw_sig_peak_abs", "Raw Signal Peak |x|", "numeric", "raw_signal_stats"),
                    ("raw_sig_rms", "Raw Signal RMS", "numeric", "raw_signal_stats"),
                ]
            )

        # Projection coordinates
        if has_proj:
            col_specs.extend(
                [
                    ("proj_x", f"{proj_label_prefix} X", "numeric", "projection"),
                    ("proj_y", f"{proj_label_prefix} Y", "numeric", "projection"),
                    ("proj_z", f"{proj_label_prefix} Z", "numeric", "projection"),
                ]
            )

        columns_schema: List[Dict[str, Any]] = []
        categorical_columns: List[str] = []
        numeric_columns: List[str] = []

        for col_name, col_label, col_kind, col_group in col_specs:
            vals = [r.get(col_name) for r in rows]
            missing_count = sum(1 for v in vals if _is_missing(v))
            formatted_keys = [_format_group_key(v) for v in vals]
            unique_keys = sorted(set(formatted_keys), key=_natural_sort_key)

            col_min: Optional[float] = None
            col_max: Optional[float] = None
            if col_kind == "numeric":
                num_vals = [f for v in vals if (f := _to_finite_float(v)) is not None]
                if num_vals:
                    col_min = float(min(num_vals))
                    col_max = float(max(num_vals))
                numeric_columns.append(col_name)
            elif col_kind == "categorical":
                categorical_columns.append(col_name)

            distinct_values = unique_keys if len(unique_keys) <= 200 else unique_keys[:200]
            columns_schema.append(
                {
                    "name": col_name,
                    "label": col_label,
                    "kind": col_kind,
                    "group": col_group,
                    "unique_count": len(unique_keys),
                    "missing_count": missing_count,
                    "distinct_values": distinct_values,
                    "sample_values": unique_keys[:10],
                    "min": col_min,
                    "max": col_max,
                }
            )

        return sanitize_for_json(
            {
                "clustering_id": clustering_id,
                "project_id": c_data.get("project_id"),
                "source_type": c_data.get("source_type"),
                "source_id": source_id,
                "dataset_id": dataset_id,
                "dataset_name": dataset_name,
                "algorithm": c_data.get("algorithm"),
                "run_kind": lineage_meta["run_kind"],
                "parent_clustering_id": lineage_meta["parent_clustering_id"],
                "root_clustering_id": lineage_meta["root_clustering_id"],
                "parent_clusters": lineage_meta["parent_clusters"],
                "hierarchy_depth": lineage_meta["hierarchy_depth"],
                "label_prefix": lineage_meta["label_prefix"],
                "cluster_label_map": lineage_meta["cluster_label_map"],
                "lineage": lineage_meta["lineage"],
                "reduction_method": reduction_method,
                "created_at": c_data.get("created_at"),
                "num_samples": num_samples,
                "params": params,
                "metrics": metrics,
                "default_row_cols": ["cluster_path"] if is_hierarchical else ["cluster_label"],
                "categorical_columns": categorical_columns,
                "numeric_columns": numeric_columns,
                "columns": columns_schema,
                "rows": rows,
            }
        )

    @staticmethod
    def compute_pivot_table(
        clustering_id: str,
        row_cols: Optional[List[str]] = None,
        col_col: Optional[str] = None,
        value_col: Optional[str] = None,
        agg: str = "count",
        filters: Optional[Dict[str, List[Any]]] = None,
        exclude_filters: Optional[Dict[str, List[Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Computes a multi-column pivot / cross-tab table over the sample_id-aligned
        clustering analysis table.

        Academic rigor guarantees:
        - Missing/NaN values in grouping keys are explicitly labeled '(Missing)' and never dropped.
        - Sample standard deviation uses ddof=1 for n >= 2 (and None for n < 2).
        - Row totals, column totals, and grand totals for numeric aggregations (mean, median,
          std, min, max, sum) are computed over the exact underlying pooled sample values,
          never by averaging cell averages.
        """
        table = AnalysisService.get_clustering_analysis_table(clustering_id)
        all_rows: List[Dict[str, Any]] = table["rows"]
        col_schema_map = {c["name"]: c for c in table["columns"]}
        available_cols = set(col_schema_map.keys())

        # Validate and normalize row_cols
        clean_row_cols: List[str] = []
        if row_cols:
            for c in row_cols:
                cs = str(c).strip()
                if cs and cs not in clean_row_cols:
                    clean_row_cols.append(cs)
        if not clean_row_cols:
            clean_row_cols = ["cluster_label"]

        for rc in clean_row_cols:
            if rc not in available_cols:
                raise ValueError(f"Unknown row grouping column: '{rc}'")

        clean_col_col: Optional[str] = None
        if col_col is not None and str(col_col).strip() != "":
            clean_col_col = str(col_col).strip()
            if clean_col_col not in available_cols:
                raise ValueError(f"Unknown pivot column: '{clean_col_col}'")

        agg_norm = str(agg or "count").strip().lower()
        if agg_norm not in VALID_AGGREGATIONS:
            raise ValueError(
                f"Unsupported aggregation '{agg}'. Must be one of: {', '.join(sorted(VALID_AGGREGATIONS))}"
            )

        clean_value_col: Optional[str] = None
        if value_col is not None and str(value_col).strip() != "":
            clean_value_col = str(value_col).strip()
            if clean_value_col not in available_cols:
                raise ValueError(f"Unknown value column: '{clean_value_col}'")

        if agg_norm in NUMERIC_AGGREGATIONS:
            if not clean_value_col:
                raise ValueError(f"Aggregation '{agg_norm}' requires a numeric 'value_col'.")

        # Apply explicit column filters (never drop samples unless excluded by user filter)
        filter_res = _apply_row_filters(all_rows, available_cols, filters, exclude_filters)
        normalized_filters = filter_res["filters"]
        normalized_exclude_filters = filter_res["exclude_filters"]
        filtered_rows = filter_res["filtered_rows"]
        total_unfiltered = filter_res["total_unfiltered"]
        grand_n = filter_res["filtered_count"]

        # Group rows by row key tuple (and optional pivot column key)
        row_groups: Dict[Tuple[str, ...], List[Dict[str, Any]]] = defaultdict(list)
        col_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        cell_groups: Dict[Tuple[Tuple[str, ...], str], List[Dict[str, Any]]] = defaultdict(list)

        for r in filtered_rows:
            r_key = tuple(_format_group_key(r.get(rc)) for rc in clean_row_cols)
            row_groups[r_key].append(r)
            if clean_col_col is not None:
                c_key = _format_group_key(r.get(clean_col_col))
                col_groups[c_key].append(r)
                cell_groups[(r_key, c_key)].append(r)

        sorted_row_keys = sorted(
            row_groups.keys(),
            key=lambda tup: tuple(_natural_sort_key(k) for k in tup),
        )
        sorted_col_keys = (
            sorted(col_groups.keys(), key=_natural_sort_key)
            if clean_col_col is not None
            else []
        )

        def _extract_numeric(subset: List[Dict[str, Any]], col_name: str) -> List[float]:
            out_vals: List[float] = []
            for r in subset:
                fv = _to_finite_float(r.get(col_name))
                if fv is not None:
                    out_vals.append(fv)
            return out_vals

        def _eval_agg(
            subset: List[Dict[str, Any]],
            row_n: int,
            col_n: int,
        ) -> Tuple[Optional[float], int, int]:
            cell_n = len(subset)
            if agg_norm == "count":
                return float(cell_n), cell_n, cell_n
            if agg_norm == "pct_total":
                val = (100.0 * cell_n / grand_n) if grand_n > 0 else 0.0
                return float(val), cell_n, cell_n
            if agg_norm == "pct_row":
                val = (100.0 * cell_n / row_n) if row_n > 0 else 0.0
                return float(val), cell_n, cell_n
            if agg_norm == "pct_col":
                val = (100.0 * cell_n / col_n) if col_n > 0 else 0.0
                return float(val), cell_n, cell_n

            # Numeric aggregation
            assert clean_value_col is not None
            nums = _extract_numeric(subset, clean_value_col)
            stats = _compute_numeric_stats(nums)
            return stats[agg_norm], cell_n, int(stats["n_valid"])

        pivot_rows: List[Dict[str, Any]] = []
        col_totals: Dict[str, Any] = {}

        if clean_col_col is None:
            # 1D multi-column grouped summary table
            for r_key in sorted_row_keys:
                subset = row_groups[r_key]
                r_n = len(subset)
                pct_tot = (100.0 * r_n / grand_n) if grand_n > 0 else 0.0
                conf_stats = _compute_numeric_stats(_extract_numeric(subset, "confidence"))
                unc_stats = _compute_numeric_stats(_extract_numeric(subset, "uncertainty"))

                primary_val, _, n_valid = _eval_agg(subset, r_n, grand_n)
                val_stats = (
                    _compute_numeric_stats(_extract_numeric(subset, clean_value_col))
                    if clean_value_col is not None
                    else None
                )

                row_entry: Dict[str, Any] = {
                    "row_keys": {rc: r_key[i] for i, rc in enumerate(clean_row_cols)},
                    "row_label": " / ".join(r_key),
                    "count": r_n,
                    "pct_total": pct_tot,
                    "value": int(r_n) if agg_norm == "count" else primary_val,
                    "n_valid": n_valid,
                    "mean_confidence": conf_stats["mean"],
                    "std_confidence": conf_stats["std"],
                    "mean_uncertainty": unc_stats["mean"],
                    "std_uncertainty": unc_stats["std"],
                }
                if val_stats is not None:
                    row_entry["value_stats"] = val_stats
                pivot_rows.append(row_entry)

            grand_conf = _compute_numeric_stats(_extract_numeric(filtered_rows, "confidence"))
            grand_unc = _compute_numeric_stats(_extract_numeric(filtered_rows, "uncertainty"))
            grand_primary, _, grand_n_valid = _eval_agg(filtered_rows, grand_n, grand_n)
            grand_val_stats = (
                _compute_numeric_stats(_extract_numeric(filtered_rows, clean_value_col))
                if clean_value_col is not None
                else None
            )
            grand_total: Dict[str, Any] = {
                "count": grand_n,
                "pct_total": 100.0 if grand_n > 0 else 0.0,
                "value": int(grand_n) if agg_norm == "count" else grand_primary,
                "n_valid": grand_n_valid,
                "mean_confidence": grand_conf["mean"],
                "std_confidence": grand_conf["std"],
                "mean_uncertainty": grand_unc["mean"],
                "std_uncertainty": grand_unc["std"],
            }
            if grand_val_stats is not None:
                grand_total["value_stats"] = grand_val_stats
        else:
            # 2D Cross-Tab Pivot Table
            for r_key in sorted_row_keys:
                r_subset = row_groups[r_key]
                r_n = len(r_subset)
                cells: Dict[str, Any] = {}
                cell_counts: Dict[str, int] = {}
                cell_n_valid: Dict[str, int] = {}

                for c_key in sorted_col_keys:
                    c_n = len(col_groups[c_key])
                    c_subset = cell_groups.get((r_key, c_key), [])
                    val, c_cnt, c_valid = _eval_agg(c_subset, r_n, c_n)
                    cells[c_key] = int(c_cnt) if agg_norm == "count" else val
                    cell_counts[c_key] = c_cnt
                    cell_n_valid[c_key] = c_valid

                # Row total computed over exact pooled row subset
                if agg_norm == "count":
                    row_total_val: Any = r_n
                    row_valid = r_n
                elif agg_norm in ("pct_total", "pct_col"):
                    row_total_val = (100.0 * r_n / grand_n) if grand_n > 0 else 0.0
                    row_valid = r_n
                elif agg_norm == "pct_row":
                    row_total_val = 100.0 if r_n > 0 else 0.0
                    row_valid = r_n
                else:
                    row_total_val, _, row_valid = _eval_agg(r_subset, r_n, grand_n)

                pivot_rows.append(
                    {
                        "row_keys": {rc: r_key[i] for i, rc in enumerate(clean_row_cols)},
                        "row_label": " / ".join(r_key),
                        "cells": cells,
                        "cell_counts": cell_counts,
                        "cell_n_valid": cell_n_valid,
                        "row_total": row_total_val,
                        "count": r_n,
                        "pct_total": (100.0 * r_n / grand_n) if grand_n > 0 else 0.0,
                        "n_valid": row_valid,
                    }
                )

            # Column totals computed over exact pooled column subsets
            col_counts: Dict[str, int] = {}
            for c_key in sorted_col_keys:
                c_subset = col_groups[c_key]
                c_n = len(c_subset)
                col_counts[c_key] = c_n
                if agg_norm == "count":
                    col_totals[c_key] = c_n
                elif agg_norm in ("pct_total", "pct_row"):
                    col_totals[c_key] = (100.0 * c_n / grand_n) if grand_n > 0 else 0.0
                elif agg_norm == "pct_col":
                    col_totals[c_key] = 100.0 if c_n > 0 else 0.0
                else:
                    c_val, _, _ = _eval_agg(c_subset, grand_n, c_n)
                    col_totals[c_key] = c_val

            # Grand total computed over exact pooled filtered dataset
            if agg_norm == "count":
                grand_val: Any = grand_n
                grand_valid = grand_n
            elif agg_norm in ("pct_total", "pct_row", "pct_col"):
                grand_val = 100.0 if grand_n > 0 else 0.0
                grand_valid = grand_n
            else:
                grand_val, _, grand_valid = _eval_agg(filtered_rows, grand_n, grand_n)

            grand_total = {
                "count": grand_n,
                "pct_total": 100.0 if grand_n > 0 else 0.0,
                "value": grand_val,
                "n_valid": grand_valid,
                "col_counts": col_counts,
            }

        return sanitize_for_json(
            {
                "clustering_id": clustering_id,
                "algorithm": table.get("algorithm"),
                "dataset_name": table.get("dataset_name"),
                "row_cols": clean_row_cols,
                "col_col": clean_col_col,
                "value_col": clean_value_col,
                "agg": agg_norm,
                "filters": normalized_filters,
                "exclude_filters": normalized_exclude_filters,
                "is_crosstab": clean_col_col is not None,
                "total_unfiltered_rows": total_unfiltered,
                "total_rows": grand_n,
                "col_keys": sorted_col_keys,
                "rows": pivot_rows,
                "col_totals": col_totals,
                "grand_total": grand_total,
            }
        )

    @staticmethod
    def filter_clustering_rows(
        clustering_id: str,
        filters: Optional[Dict[str, List[Any]]] = None,
        exclude_filters: Optional[Dict[str, List[Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Applies inclusion/exclusion filters over the cached clustering analysis table
        and returns matched 0-based row indices alongside sample IDs.
        """
        table = AnalysisService.get_clustering_analysis_table(clustering_id)
        all_rows: List[Dict[str, Any]] = table["rows"]
        available_cols = {c["name"] for c in table["columns"]}
        res = _apply_row_filters(all_rows, available_cols, filters, exclude_filters)
        res["sample_ids"] = [str(all_rows[i].get("sample_id", i)) for i in res["matched_indices"]]
        res["all_sample_ids"] = [str(r.get("sample_id", idx)) for idx, r in enumerate(all_rows)]
        return res
