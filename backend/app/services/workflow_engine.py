import io
import json
import time
import uuid
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime, timezone
import numpy as np
import pandas as pd

from app.core.config import EXPORTS_DIR
from app.core.database import get_db_connection
from app.core.responses import sanitize_for_json
from app.services.node_engine import NodeEngine, NodeValidationError
from app.services.data_manager import DataManager
from app.services.signal_processing import (
    to_fixed_length,
    truncate_signals,
    pad_signals,
    first_n,
    last_n,
    slice_signals,
    align_starts,
    align_ends,
    peak_asymmetric_window,
    normalize_zscore,
    normalize_minmax,
    normalize_l1,
    normalize_l2,
    transpose_signals,
    subtract_median,
    subtract_mode,
    subtract_gaussian_peak,
    subtract_mean,
    subtract_first_n_median,
    subtract_first_n_mean,
    subtract_last_n_median,
    subtract_linear_baseline,
    subtract_polynomial_baseline,
    subtract_rolling_baseline,
    savgol_filter,
    moving_average_filter,
    moving_median_filter,
    gaussian_smooth_filter,
    round_precision,
    handle_missing,
    run_pipeline_with_indices,
    reverse_signals,
    scale_min,
    scale_max,
    export_signals,
)
from app.services.feature_extraction import FeatureExtractor
from app.services import workflow_model_ops as model_ops


def _unwrap_signal_input(val: Any, meta: Dict[str, Any], sanitize: bool = True) -> Tuple[np.ndarray, Dict[str, Any]]:
    def _coerce_arr(x: Any) -> np.ndarray:
        if sanitize:
            return model_ops.sanitize_matrix(x)
        arr = np.asarray(x)
        if arr.dtype == object:
            arr = arr.astype(np.float32)
        return arr.astype(np.float32, copy=False)

    if isinstance(val, dict) and "data" in val:
        merged = {
            **meta,
            "source_dataset_id": val.get("dataset_id") or meta.get("source_dataset_id"),
            "dataset_id": val.get("dataset_id") or meta.get("dataset_id"),
            "labels": val.get("labels") if val.get("labels") is not None else meta.get("labels"),
            "sample_ids": val.get("sample_ids") if val.get("sample_ids") is not None else meta.get("sample_ids"),
        }
        if val.get("X_seq") is not None:
            merged["X_seq"] = val["X_seq"]
        if val.get("channel_names") is not None:
            merged["channel_names"] = val["channel_names"]
        return _coerce_arr(val["data"]), merged
    if isinstance(val, str) and val.strip():
        feats, labs, rec = FeatureExtractor.load_feature_matrix(val.strip())
        merged = {
            **meta,
            "feature_id": val.strip(),
            "source_dataset_id": rec.get("dataset_id") or meta.get("source_dataset_id"),
            "labels": labs if labs is not None else meta.get("labels"),
        }
        return feats, merged
    return _coerce_arr(val), meta


class WorkflowEngine:
    @staticmethod
    def execute_workflow(project_id: str, graph_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Executes a general-purpose workflow DAG step by step.
        Resolves dependencies and passes data through typed slots.
        """
        validation = NodeEngine.validate_graph(graph_data)
        if not validation.valid:
            raise NodeValidationError("; ".join(validation.errors))

        nodes_by_id, links = NodeEngine.parse_graph(graph_data)
        exec_order = validation.execution_order

        # link_map: (target_node_id, target_slot) -> (origin_node_id, origin_slot)
        link_map: Dict[Tuple[str, int], Tuple[str, int]] = {}
        for link in links:
            link_map[(link["target_id"], link["target_slot"])] = (link["origin_id"], link["origin_slot"])

        # Runtime storage: node_id -> dict of slot_idx -> output_value
        runtime_outputs: Dict[str, Dict[int, Any]] = {}
        runtime_meta: Dict[str, Dict[str, Any]] = {}
        runtime_slot_meta: Dict[Tuple[str, int], Dict[str, Any]] = {}
        node_status: Dict[str, Dict[str, Any]] = {}

        total_start = time.time()

        for nid in exec_order:
            node = nodes_by_id[nid]
            ntype = node.get("type", "")
            props = node.get("properties") or {}
            runtime_outputs[nid] = {}
            runtime_meta[nid] = {}

            node_start = time.time()
            status_entry: Dict[str, Any] = {
                "node_id": nid,
                "node_type": ntype,
                "status": "running",
                "preview": None,
                "metrics": None,
                "error": None,
            }

            try:
                def get_input(slot_idx: int) -> Any:
                    key = (nid, slot_idx)
                    if key not in link_map:
                        return None
                    src_id, src_slot = link_map[key]
                    if src_id not in runtime_outputs or src_slot not in runtime_outputs[src_id]:
                        return None
                    return runtime_outputs[src_id][src_slot]

                def get_input_meta(slot_idx: int) -> Dict[str, Any]:
                    key = (nid, slot_idx)
                    if key not in link_map:
                        return {}
                    src_id, src_slot = link_map[key]
                    if (src_id, src_slot) in runtime_slot_meta:
                        return dict(runtime_slot_meta[(src_id, src_slot)])
                    return dict(runtime_meta.get(src_id) or {})

                def propagate_signal_meta(src_meta: Dict[str, Any]) -> Dict[str, Any]:
                    return {
                        "source_dataset_id": src_meta.get("source_dataset_id"),
                        "labels": src_meta.get("labels"),
                        "sample_ids": src_meta.get("sample_ids"),
                    }

                def slice_signal_meta(src_meta: Dict[str, Any], kept_indices: np.ndarray, out_rows: int) -> Dict[str, Any]:
                    if kept_indices is None or len(kept_indices) == 0 or len(kept_indices) != out_rows:
                        return {}
                    max_idx = int(np.max(kept_indices))
                    raw_labels = src_meta.get("labels")
                    sliced_labels = None
                    if raw_labels is not None:
                        try:
                            lbl_arr = np.asarray(raw_labels)
                            if lbl_arr.ndim >= 1 and len(lbl_arr) > max_idx:
                                sliced_labels = lbl_arr[kept_indices]
                        except Exception:
                            sliced_labels = None
                    raw_sids = src_meta.get("sample_ids")
                    sliced_sids = None
                    if isinstance(raw_sids, (list, tuple, np.ndarray)) and len(raw_sids) > max_idx:
                        sliced_sids = [str(raw_sids[int(i)]) for i in kept_indices]
                    return {
                        "source_dataset_id": src_meta.get("source_dataset_id"),
                        "labels": sliced_labels,
                        "sample_ids": sliced_sids,
                    }

                # 1. Data Source Node
                if ntype in ("data_source", "DataSource"):
                    ds_id = props.get("dataset_id")
                    if not ds_id:
                        with get_db_connection() as conn:
                            proj = conn.execute("SELECT active_dataset_id FROM projects WHERE id = ?", (project_id,)).fetchone()
                            if proj and proj["active_dataset_id"]:
                                ds_id = proj["active_dataset_id"]
                    if not ds_id:
                        raise ValueError("Data Source node requires a dataset selection.")

                    data, labels, record = DataManager.load_dataset_arrays(ds_id)
                    X_seq_3d = None
                    channel_names = None
                    try:
                        from app.core.config import resolve_storage_path
                        fp = resolve_storage_path(record.get("file_path"))
                        if fp and fp.exists() and str(fp).lower().endswith(".npz"):
                            with np.load(str(fp), allow_pickle=False) as npz:
                                if "X_seq" in npz and npz["X_seq"].ndim == 3:
                                    X_seq_3d = npz["X_seq"].astype(np.float32)
                    except Exception:
                        X_seq_3d = None
                    rec_meta = record.get("metadata") or {}
                    if isinstance(rec_meta, str):
                        try:
                            rec_meta = json.loads(rec_meta)
                        except Exception:
                            rec_meta = {}
                    if isinstance(rec_meta, dict):
                        pstate = rec_meta.get("pipeline_state") or {}
                        if isinstance(pstate, dict) and pstate.get("sequence_group_names"):
                            channel_names = [str(c) for c in pstate["sequence_group_names"]]
                        elif rec_meta.get("sequence_group_names"):
                            channel_names = [str(c) for c in rec_meta["sequence_group_names"]]
                    if X_seq_3d is not None and channel_names is None:
                        channel_names = [f"ch_{i}" for i in range(int(X_seq_3d.shape[2]))]
                    try:
                        sample_ids = DataManager.load_sample_ids(ds_id, expected_count=len(data))
                    except Exception:
                        sample_ids = [str(i) for i in range(len(data))]
                    ds_out_payload = {"data": data, "labels": labels, "dataset_id": ds_id, "name": record["name"]}
                    if X_seq_3d is not None:
                        ds_out_payload["X_seq"] = X_seq_3d
                    if channel_names is not None:
                        ds_out_payload["channel_names"] = channel_names
                    runtime_outputs[nid][0] = ds_out_payload
                    runtime_meta[nid] = {
                        "source_dataset_id": ds_id,
                        "dataset_id": ds_id,
                        "labels": labels,
                        "sample_ids": sample_ids,
                        "X_seq": X_seq_3d,
                        "channel_names": channel_names,
                    }
                    n_ch = int(X_seq_3d.shape[2]) if (X_seq_3d is not None and X_seq_3d.ndim == 3) else 1
                    dim_str = f"{data.shape[1]}x{n_ch}" if n_ch > 1 and data.ndim >= 2 else (f"{data.shape[1]} dims" if data.ndim >= 2 else "1D")
                    status_entry["preview"] = f"Loaded '{record['name']}': {len(data)} samples ({dim_str})"
                    status_entry["metrics"] = {"dataset_id": ds_id, "samples": int(len(data)), "dims": int(data.shape[1]) if data.ndim >= 2 else 1, "channels": n_ch}

                # 2. CSV Parser Node
                elif ntype in ("csv_parser", "CSVParser"):
                    inp = get_input(0)
                    if inp is None:
                        raise ValueError("CSV Parser requires a Data Source connection.")
                    src_meta = get_input_meta(0)
                    raw_delim = props.get("delimiter", ",")
                    delim = "\t" if str(raw_delim) in ("\\t", "tab") else (str(raw_delim) if raw_delim else ",")
                    has_hdr = model_ops.to_bool(props.get("has_header"), False)
                    lbl_col = str(props.get("label_col") or "").strip()

                    sample_ids = src_meta.get("sample_ids")
                    ds_id = inp.get("dataset_id") if isinstance(inp, dict) else None
                    ds_id = ds_id or src_meta.get("source_dataset_id")

                    if isinstance(inp, str) or (
                        isinstance(inp, dict)
                        and (
                            "raw_text" in inp
                            or "csv_text" in inp
                            or ("file_path" in inp and not str(inp["file_path"]).lower().endswith(".npz"))
                        )
                    ):
                        if isinstance(inp, dict) and inp.get("file_path"):
                            from app.core.security import resolve_allowed_input_path
                            safe_csv = resolve_allowed_input_path(str(inp["file_path"]))
                            data, labels, _ = DataManager.load_raw_data(
                                safe_csv,
                                delimiter=delim,
                                has_header=has_hdr,
                                label_col=lbl_col or None,
                            )
                        elif isinstance(inp, str) and "\n" not in inp and delim not in inp and Path(inp).exists():
                            from app.core.security import resolve_allowed_input_path
                            safe_csv = resolve_allowed_input_path(inp)
                            data, labels, _ = DataManager.load_raw_data(
                                safe_csv,
                                delimiter=delim,
                                has_header=has_hdr,
                                label_col=lbl_col or None,
                            )
                        else:
                            raw_text = inp if isinstance(inp, str) else str(inp.get("raw_text") or inp.get("csv_text") or "")
                            df_parsed = pd.read_csv(
                                io.StringIO(raw_text),
                                sep=delim,
                                header=0 if has_hdr else None,
                                engine="python" if len(delim) > 1 else "c",
                            )
                            data, labels, _ = DataManager._process_tabular_df_to_raw(
                                df_parsed,
                                has_header=has_hdr,
                                label_col=lbl_col or None,
                            )
                        if not sample_ids or len(sample_ids) != len(data):
                            sample_ids = [str(i) for i in range(len(data))]
                    else:
                        data = np.asarray(inp["data"])
                        labels = inp.get("labels")
                        ds_rec = DataManager.get_dataset(ds_id) if ds_id else None
                        if data.ndim == 1 and data.dtype.kind in ("U", "S", "O"):
                            text_blob = "\n".join(
                                r.decode("utf-8", errors="ignore") if isinstance(r, (bytes, np.bytes_)) else str(r)
                                for r in data.tolist()
                            )
                            df_parsed = pd.read_csv(
                                io.StringIO(text_blob),
                                sep=delim,
                                header=0 if has_hdr else None,
                                engine="python" if len(delim) > 1 else "c",
                            )
                            data, labels, _ = DataManager._process_tabular_df_to_raw(
                                df_parsed,
                                has_header=has_hdr,
                                label_col=lbl_col or None,
                            )
                        else:
                            if (
                                "has_header" in props
                                and has_hdr
                                and ds_rec is not None
                                and not bool(ds_rec.get("has_header"))
                                and len(data) > 1
                            ):
                                data = data[1:]
                                if labels is not None and len(labels) == len(data) + 1:
                                    labels = labels[1:]
                                if isinstance(sample_ids, list) and len(sample_ids) == len(data) + 1:
                                    sample_ids = sample_ids[1:]

                            if lbl_col:
                                ds_label_col = (ds_rec.get("label_col") if ds_rec else None) or (
                                    (ds_rec.get("metadata") or {}).get("label_col") if ds_rec else None
                                )
                                if ds_label_col and str(ds_label_col).strip() == lbl_col and labels is not None:
                                    pass
                                else:
                                    matched_from_extra = False
                                    if ds_id:
                                        try:
                                            extra_cols = DataManager.load_extra_columns(ds_id, expected_count=len(data)) or {}
                                        except Exception:
                                            extra_cols = {}
                                        matched_extra_key = next(
                                            (k for k in extra_cols if k == lbl_col or k.lower() == lbl_col.lower()),
                                            None,
                                        )
                                        if matched_extra_key is not None:
                                            raw_vals = extra_cols[matched_extra_key]
                                            try:
                                                num_vals = [float(v) for v in raw_vals]
                                                if all(np.isfinite(v) for v in num_vals):
                                                    if all(v.is_integer() for v in num_vals):
                                                        labels = np.asarray([int(v) for v in num_vals], dtype=np.int64)
                                                    else:
                                                        labels = np.asarray(num_vals, dtype=np.float32)
                                                else:
                                                    labels = np.asarray([str(v) for v in raw_vals], dtype=str)
                                            except (TypeError, ValueError):
                                                labels = np.asarray([str(v) for v in raw_vals], dtype=str)
                                            matched_from_extra = True

                                    if not matched_from_extra:
                                        meta_cols = ((ds_rec.get("metadata") or {}).get("columns") or []) if ds_rec else []
                                        col_idx: Optional[int] = None
                                        if data.ndim >= 2 and len(meta_cols) == data.shape[1]:
                                            for idx_c, cname in enumerate(meta_cols):
                                                if str(cname) == lbl_col or str(cname).lower() == lbl_col.lower():
                                                    col_idx = idx_c
                                                    break
                                        if col_idx is None and data.ndim >= 2:
                                            if lbl_col.lstrip("-").isdigit():
                                                cand_idx = int(lbl_col)
                                                if -data.shape[1] <= cand_idx < data.shape[1]:
                                                    col_idx = cand_idx if cand_idx >= 0 else data.shape[1] + cand_idx
                                            elif lbl_col.lower().startswith("sample_") and lbl_col[7:].isdigit():
                                                cand_idx = int(lbl_col[7:])
                                                if 0 <= cand_idx < data.shape[1]:
                                                    col_idx = cand_idx
                                        if col_idx is not None:
                                            labels = data[:, col_idx].copy()
                                            if data.shape[1] > 1:
                                                data = np.delete(data, col_idx, axis=1)
                                        elif not (lbl_col.lower() == "label" and labels is not None):
                                            raise ValueError(f"Label column '{lbl_col}' not found in dataset.")

                    runtime_outputs[nid][0] = data
                    runtime_outputs[nid][1] = labels
                    runtime_meta[nid] = {
                        **src_meta,
                        "source_dataset_id": ds_id,
                        "dataset_id": ds_id,
                        "labels": labels,
                        "sample_ids": sample_ids,
                        "delimiter": delim,
                        "has_header": has_hdr,
                        "label_col": lbl_col or src_meta.get("label_col"),
                    }
                    status_entry["metrics"] = {"delimiter": delim, "has_header": has_hdr, "label_col": lbl_col or None, "shape": list(data.shape)}
                    status_entry["preview"] = f"Signals: {tuple(data.shape)}, Labels: {'Yes' if labels is not None else 'None'}"

                # 2b. Train / Test Split Node
                elif ntype in ("train_test_split", "TrainTestSplit"):
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("Train / Test Split node requires input signals on slot 0.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0))
                    if signals.ndim == 1:
                        signals = signals.reshape(-1, 1)
                    n_total = int(signals.shape[0])
                    if n_total < 2:
                        raise ValueError("Train / Test Split requires at least 2 samples.")

                    raw_labels = get_input(1)
                    if raw_labels is None:
                        raw_labels = src_meta.get("labels")
                    labels_arr = model_ops.coerce_labels(raw_labels, expected=n_total)

                    test_size = min(max(model_ops.to_float(props.get("test_size"), 0.2), 0.05), 0.8)
                    raw_seed = props.get("seed", props.get("random_state", 42))
                    seed_val = None if (raw_seed is None or raw_seed == "") else model_ops.to_int(raw_seed, 42)
                    shuffle_val = model_ops.to_bool(props.get("shuffle"), True)
                    stratify_val = model_ops.to_bool(props.get("stratify"), False)

                    from app.services.split_utils import compute_train_val_test_split
                    train_idx, _, test_idx, split_info = compute_train_val_test_split(
                        n_samples=n_total,
                        val_split=0.0,
                        test_split=test_size,
                        shuffle=shuffle_val,
                        seed=seed_val,
                        stratify=stratify_val,
                        labels=labels_arr if stratify_val else None,
                    )
                    if test_idx is None or len(test_idx) == 0:
                        raise ValueError("Train / Test Split produced an empty test set; increase sample count or test_size.")

                    train_signals = signals[train_idx]
                    test_signals = signals[test_idx]
                    train_labels = labels_arr[train_idx] if labels_arr is not None else None
                    test_labels = labels_arr[test_idx] if labels_arr is not None else None

                    src_sids = src_meta.get("sample_ids")
                    if isinstance(src_sids, list) and len(src_sids) >= n_total:
                        train_sids = [src_sids[int(i)] for i in train_idx]
                        test_sids = [src_sids[int(i)] for i in test_idx]
                    else:
                        train_sids = [str(int(i)) for i in train_idx]
                        test_sids = [str(int(i)) for i in test_idx]

                    runtime_outputs[nid][0] = train_signals
                    runtime_outputs[nid][1] = train_labels
                    runtime_outputs[nid][2] = test_signals
                    runtime_outputs[nid][3] = test_labels

                    train_meta = {
                        "source_dataset_id": src_meta.get("source_dataset_id"),
                        "labels": train_labels,
                        "sample_ids": train_sids,
                        "split_role": "train",
                    }
                    test_meta = {
                        "source_dataset_id": src_meta.get("source_dataset_id"),
                        "labels": test_labels,
                        "sample_ids": test_sids,
                        "split_role": "test",
                    }
                    runtime_meta[nid] = train_meta
                    runtime_slot_meta[(nid, 0)] = train_meta
                    runtime_slot_meta[(nid, 1)] = train_meta
                    runtime_slot_meta[(nid, 2)] = test_meta
                    runtime_slot_meta[(nid, 3)] = test_meta

                    status_entry["metrics"] = sanitize_for_json({
                        **split_info,
                        "train_shape": list(train_signals.shape),
                        "test_shape": list(test_signals.shape),
                    })
                    status_entry["preview"] = (
                        f"Split {n_total} -> Train {len(train_idx)} / Test {len(test_idx)} "
                        f"(seed={split_info['seed']})"
                    )

                # 2c. Balance Classes Node
                elif ntype in ("balance_classes", "BalanceClasses"):
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("Balance Classes node requires input signals on slot 0.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0))
                    if signals.ndim == 1:
                        signals = signals.reshape(-1, 1)
                    n_total = int(signals.shape[0])
                    if n_total < 1:
                        raise ValueError("Balance Classes requires at least 1 sample.")

                    raw_labels = get_input(1)
                    if raw_labels is None:
                        raw_labels = src_meta.get("labels")
                    labels_arr = model_ops.coerce_labels(raw_labels, expected=n_total)

                    raw_bcols = props.get("balance_columns", "")
                    if isinstance(raw_bcols, (list, tuple)):
                        bal_cols = [str(c).strip() for c in raw_bcols if str(c).strip()]
                    else:
                        bal_cols = [c.strip() for c in str(raw_bcols or "").split(",") if c.strip()]

                    from app.services.balance_utils import (
                        compute_group_keys,
                        balance_samples,
                        make_unique_sample_ids,
                    )

                    src_sids = src_meta.get("sample_ids")
                    if not bal_cols or [c.lower() for c in bal_cols] == ["label"]:
                        if labels_arr is None:
                            raise ValueError(
                                "Balance Classes requires connected labels on slot 1 (or specify extra balance_columns from the source dataset)."
                            )
                        group_keys, _ = compute_group_keys(
                            {"label": labels_arr.tolist()},
                            ["label"],
                            n_samples=n_total,
                        )
                        effective_bal_cols = ["label"]
                    else:
                        columns_data: Dict[str, List[Any]] = {}
                        need_extra = [c for c in bal_cols if c.lower() != "label"]
                        for col in bal_cols:
                            if col.lower() == "label":
                                if labels_arr is None:
                                    raise ValueError(
                                        "Balance Classes column 'label' was requested, but no labels are available."
                                    )
                                columns_data[col] = labels_arr.tolist()

                        if need_extra:
                            src_ds_id = src_meta.get("source_dataset_id")
                            if not src_ds_id:
                                raise ValueError(
                                    "Balance Classes requires a source dataset to load extra balance_columns."
                                )
                            ds_extra = DataManager.load_extra_columns(
                                src_ds_id,
                                selected_columns=need_extra,
                            )
                            sid_to_idx: Optional[Dict[str, int]] = None
                            if isinstance(src_sids, list) and len(src_sids) == n_total and ds_extra:
                                ds_len = len(next(iter(ds_extra.values())))
                                try:
                                    ds_sids = DataManager.load_sample_ids(src_ds_id, expected_count=ds_len)
                                except Exception:
                                    ds_sids = [str(i) for i in range(ds_len)]
                                tmp_map: Dict[str, int] = {}
                                for idx_i, sid_val in enumerate(ds_sids):
                                    tmp_map.setdefault(str(sid_val), idx_i)
                                if all(str(s) in tmp_map for s in src_sids):
                                    sid_to_idx = tmp_map

                            for col in need_extra:
                                if col not in ds_extra:
                                    continue
                                vals = ds_extra[col]
                                if sid_to_idx is not None and all(sid_to_idx[str(s)] < len(vals) for s in src_sids):
                                    columns_data[col] = [vals[sid_to_idx[str(s)]] for s in src_sids]
                                elif len(vals) >= n_total:
                                    columns_data[col] = vals[:n_total]
                                else:
                                    columns_data[col] = vals + [""] * (n_total - len(vals))

                        group_keys, _ = compute_group_keys(columns_data, bal_cols, n_samples=n_total)
                        effective_bal_cols = bal_cols

                    strategy = str(props.get("strategy", "undersample") or "undersample").strip().lower()
                    target_count_raw = model_ops.to_int(props.get("target_count"), 0)
                    target_count = target_count_raw if target_count_raw > 0 else None
                    raw_seed = props.get("seed", props.get("random_state", 42))
                    seed_val = None if (raw_seed is None or raw_seed == "") else model_ops.to_int(raw_seed, 42)
                    noise_std = max(0.0, model_ops.to_float(props.get("noise_std"), 0.01))
                    k_neighbors = max(1, model_ops.to_int(props.get("k_neighbors"), 5))
                    shuffle_val = model_ops.to_bool(props.get("shuffle"), True)

                    bal_res = balance_samples(
                        signals,
                        group_keys,
                        strategy=strategy,
                        target_count=target_count,
                        seed=seed_val,
                        noise_std=noise_std,
                        k_neighbors=k_neighbors,
                        shuffle=shuffle_val,
                    )

                    bal_signals = bal_res["X_balanced"]
                    source_indices = bal_res["source_indices"]
                    is_synthetic = bal_res["is_synthetic"]
                    bal_labels = labels_arr[source_indices] if labels_arr is not None else None

                    if isinstance(src_sids, list) and len(src_sids) >= n_total:
                        base_sids = [str(s) for s in src_sids[:n_total]]
                    else:
                        base_sids = [str(i) for i in range(n_total)]
                    bal_sids = make_unique_sample_ids(base_sids, source_indices, is_synthetic)

                    balance_info = {
                        "strategy": bal_res["strategy"],
                        "balance_columns": effective_bal_cols,
                        "target_count": bal_res["target_count"],
                        "n_before": bal_res["n_before"],
                        "n_after": bal_res["n_after"],
                        "n_synthetic": bal_res["n_synthetic"],
                        "n_duplicated": bal_res["n_duplicated"],
                        "before_distribution": bal_res["before_distribution"],
                        "after_distribution": bal_res["after_distribution"],
                        "seed": bal_res["seed"],
                    }

                    runtime_outputs[nid][0] = bal_signals
                    runtime_outputs[nid][1] = bal_labels

                    bal_meta = {
                        "source_dataset_id": src_meta.get("source_dataset_id"),
                        "labels": bal_labels,
                        "sample_ids": bal_sids,
                        "balance_info": balance_info,
                    }
                    runtime_meta[nid] = bal_meta
                    runtime_slot_meta[(nid, 0)] = bal_meta
                    runtime_slot_meta[(nid, 1)] = bal_meta

                    status_entry["metrics"] = sanitize_for_json({
                        **balance_info,
                        "output_shape": list(bal_signals.shape),
                    })
                    status_entry["preview"] = (
                        f"Balanced {bal_res['n_before']} -> {bal_res['n_after']} samples "
                        f"({bal_res['strategy']}, target={bal_res['target_count']})"
                    )

                # 2d. Shuffle Dataset Node
                elif ntype in ("shuffle_dataset", "ShuffleDataset"):
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("Shuffle Dataset node requires input signals on slot 0.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0), sanitize=False)
                    if signals.ndim == 1:
                        signals = signals.reshape(-1, 1)
                    n_total = int(signals.shape[0])

                    raw_labels = get_input(1)
                    if raw_labels is None:
                        raw_labels = src_meta.get("labels")
                    labels_arr = model_ops.coerce_labels(raw_labels, expected=n_total)

                    from app.services.shuffle_utils import (
                        compute_shuffle_permutation,
                        apply_permutation_to_array,
                    )

                    n_shuffles_val = model_ops.to_int(props.get("n_shuffles"), 1)
                    raw_seed = props.get("seed", props.get("random_state", 42))
                    seed_val = None if (raw_seed is None or raw_seed == "") else model_ops.to_int(raw_seed, 42)
                    mode_val = str(props.get("mode", "full") or "full").strip().lower()
                    block_size_val = model_ops.to_int(props.get("block_size"), 10)
                    shuffle_within_blocks_val = model_ops.to_bool(props.get("shuffle_within_blocks"), False)
                    shuffle_group_order_val = model_ops.to_bool(props.get("shuffle_group_order"), False)
                    preserve_head_val = model_ops.to_int(props.get("preserve_head"), 0)
                    preserve_tail_val = model_ops.to_int(props.get("preserve_tail"), 0)
                    avoid_identity_val = model_ops.to_bool(props.get("avoid_identity"), False)
                    group_by_val = str(props.get("group_by") or "").strip()

                    src_sids = src_meta.get("sample_ids")
                    src_extra = src_meta.get("extra_columns") if isinstance(src_meta.get("extra_columns"), dict) else None
                    aligned_extra: Dict[str, List[Any]] = {}
                    if src_extra:
                        for col_name, col_vals in src_extra.items():
                            if isinstance(col_vals, list) and len(col_vals) == n_total:
                                aligned_extra[col_name] = col_vals
                    elif src_meta.get("source_dataset_id"):
                        src_ds_id = src_meta.get("source_dataset_id")
                        try:
                            ds_extra = DataManager.load_extra_columns(src_ds_id)
                        except Exception:
                            ds_extra = {}
                        if ds_extra:
                            sid_to_idx: Optional[Dict[str, int]] = None
                            if isinstance(src_sids, list) and len(src_sids) == n_total:
                                ds_len = len(next(iter(ds_extra.values())))
                                try:
                                    ds_sids = DataManager.load_sample_ids(src_ds_id, expected_count=ds_len)
                                except Exception:
                                    ds_sids = [str(i) for i in range(ds_len)]
                                tmp_map: Dict[str, int] = {}
                                for idx_i, sid_val in enumerate(ds_sids):
                                    tmp_map.setdefault(str(sid_val), idx_i)
                                if all(str(s) in tmp_map for s in src_sids):
                                    sid_to_idx = tmp_map
                            for col_name, col_vals in ds_extra.items():
                                if sid_to_idx is not None and all(sid_to_idx[str(s)] < len(col_vals) for s in src_sids):
                                    aligned_extra[col_name] = [col_vals[sid_to_idx[str(s)]] for s in src_sids]
                                elif len(col_vals) == n_total:
                                    aligned_extra[col_name] = list(col_vals)

                    group_keys: Optional[List[Any]] = None
                    resolved_group_by: Optional[str] = None
                    if mode_val == "within_groups":
                        if group_by_val.lower() in ("", "label", "labels"):
                            if labels_arr is None:
                                raise ValueError(
                                    "Shuffle Dataset mode='within_groups' requires connected labels on slot 1 (or specify group_by from extra columns)."
                                )
                            if labels_arr.ndim == 2 and labels_arr.shape[1] == 1:
                                group_keys = labels_arr.reshape(-1).tolist()
                            elif labels_arr.ndim == 1:
                                group_keys = labels_arr.tolist()
                            else:
                                raise ValueError(
                                    f"Shuffle Dataset labels shape {tuple(labels_arr.shape)} cannot be used as group keys."
                                )
                            resolved_group_by = "label"
                        else:
                            if group_by_val not in aligned_extra:
                                raise ValueError(
                                    f"Shuffle Dataset group_by column '{group_by_val}' not found in extra columns."
                                )
                            group_keys = aligned_extra[group_by_val]
                            resolved_group_by = group_by_val

                    shuf_res = compute_shuffle_permutation(
                        n_samples=n_total,
                        n_shuffles=n_shuffles_val,
                        seed=seed_val,
                        mode=mode_val,
                        group_keys=group_keys,
                        shuffle_group_order=shuffle_group_order_val,
                        block_size=block_size_val,
                        shuffle_within_blocks=shuffle_within_blocks_val,
                        preserve_head=preserve_head_val,
                        preserve_tail=preserve_tail_val,
                        avoid_identity=avoid_identity_val,
                    )
                    perm = shuf_res["permutation"]

                    shuf_signals = apply_permutation_to_array(signals, perm)
                    shuf_labels = apply_permutation_to_array(labels_arr, perm) if labels_arr is not None else None

                    if isinstance(src_sids, list) and len(src_sids) >= n_total:
                        shuf_sids = [str(src_sids[int(i)]) for i in perm]
                    else:
                        shuf_sids = [str(int(i)) for i in perm]

                    shuf_extra = {
                        col_name: [col_vals[int(i)] for i in perm]
                        for col_name, col_vals in aligned_extra.items()
                    }

                    prev_sri = src_meta.get("source_row_indices")
                    if prev_sri is not None:
                        prev_sri_arr = np.asarray(prev_sri, dtype=np.int64).reshape(-1)
                        if len(prev_sri_arr) == n_total:
                            composed_sri = prev_sri_arr[perm]
                        else:
                            composed_sri = perm.astype(np.int64)
                    else:
                        composed_sri = perm.astype(np.int64)

                    shuffle_info = {
                        "n_shuffles": shuf_res["n_shuffles"],
                        "seed": shuf_res["seed"],
                        "mode": shuf_res["mode"],
                        "group_by": resolved_group_by,
                        "shuffle_group_order": bool(shuffle_group_order_val) if mode_val == "within_groups" else False,
                        "block_size": shuf_res["block_size"],
                        "shuffle_within_blocks": bool(shuffle_within_blocks_val) if mode_val == "block" else False,
                        "preserve_head": shuf_res["preserve_head"],
                        "preserve_tail": shuf_res["preserve_tail"],
                        "avoid_identity": bool(avoid_identity_val),
                        "group_count": shuf_res["group_count"],
                        "n_samples": shuf_res["n_samples"],
                        "moved_count": shuf_res["moved_count"],
                        "fixed_points": shuf_res["fixed_points"],
                        "displacement_mean": shuf_res["displacement_mean"],
                        "is_identity": shuf_res["is_identity"],
                    }

                    runtime_outputs[nid][0] = shuf_signals
                    runtime_outputs[nid][1] = shuf_labels

                    shuf_meta = {
                        "source_dataset_id": src_meta.get("source_dataset_id"),
                        "labels": shuf_labels,
                        "sample_ids": shuf_sids,
                        "extra_columns": shuf_extra,
                        "source_row_indices": composed_sri,
                        "shuffle_info": shuffle_info,
                    }
                    runtime_meta[nid] = shuf_meta
                    runtime_slot_meta[(nid, 0)] = shuf_meta
                    runtime_slot_meta[(nid, 1)] = shuf_meta

                    status_entry["metrics"] = sanitize_for_json({
                        **shuffle_info,
                        "output_shape": list(shuf_signals.shape),
                    })
                    status_entry["preview"] = (
                        f"Shuffled {n_total} samples {shuf_res['n_shuffles']}x "
                        f"({shuf_res['mode']}, seed={shuf_res['seed']}, moved={shuf_res['moved_count']})"
                    )

                # 3. Fixed Length / Signal Pad / Truncate / Preprocessing
                elif ntype in ("fixed_length", "to_fixed_length"):
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("Fixed Length node requires input signals.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0))
                    target_len = int(props.get("target_length", 512))
                    pad_mode = props.get("pad_mode", "constant")
                    trunc_pos = props.get("truncate_pos", "end")
                    processed = to_fixed_length(signals, target_len, pad_mode=pad_mode, truncate_pos=trunc_pos)
                    runtime_outputs[nid][0] = processed
                    runtime_meta[nid] = propagate_signal_meta(src_meta)
                    status_entry["preview"] = f"Resized to {tuple(processed.shape)}"

                elif ntype == "signal_truncate":
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("Signal Truncate requires input signals.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0))
                    target_len = int(props.get("target_length", 512))
                    pos = props.get("position", "end")
                    processed = truncate_signals(signals, target_len, position=pos)
                    runtime_outputs[nid][0] = processed
                    runtime_meta[nid] = propagate_signal_meta(src_meta)
                    status_entry["preview"] = f"Truncated to {tuple(processed.shape)}"

                elif ntype == "signal_pad":
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("Signal Pad requires input signals.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0))
                    target_len = int(props.get("target_length", 1024))
                    mode = props.get("mode", "constant")
                    cval = float(props.get("constant_value", 0.0))
                    processed = pad_signals(signals, target_len, mode=mode, constant_values=cval)
                    runtime_outputs[nid][0] = processed
                    runtime_meta[nid] = propagate_signal_meta(src_meta)
                    status_entry["preview"] = f"Padded to {tuple(processed.shape)}"

                elif ntype == "peak_window":
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("Peak Window requires input signals.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0))
                    left_m = int(props.get("left_m", 100))
                    right_k = int(props.get("right_k", 200))
                    mode = props.get("mode", "max_abs")
                    processed = peak_asymmetric_window(signals, left_m, right_k, mode=mode)
                    runtime_outputs[nid][0] = processed
                    runtime_meta[nid] = propagate_signal_meta(src_meta)
                    status_entry["preview"] = f"Window shape: {tuple(processed.shape)}"

                elif ntype == "first_n":
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("First N requires input signals.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0))
                    n_val = int(props.get("n", 256))
                    processed = first_n(signals, n_val)
                    runtime_outputs[nid][0] = processed
                    runtime_meta[nid] = propagate_signal_meta(src_meta)
                    status_entry["preview"] = f"Selected first {processed.shape[1]} samples: {tuple(processed.shape)}"

                elif ntype == "last_n":
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("Last N requires input signals.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0))
                    n_val = int(props.get("n", 256))
                    processed = last_n(signals, n_val)
                    runtime_outputs[nid][0] = processed
                    runtime_meta[nid] = propagate_signal_meta(src_meta)
                    status_entry["preview"] = f"Selected last {processed.shape[1]} samples: {tuple(processed.shape)}"

                elif ntype == "slice":
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("Slice requires input signals.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0))
                    start_val = int(props.get("start", 0))
                    raw_stop = props.get("stop")
                    stop_val = int(raw_stop) if raw_stop is not None and str(raw_stop).strip() != "" else None
                    stride_val = int(props.get("stride", 1))
                    processed = slice_signals(signals, start=start_val, stop=stop_val, stride=stride_val)
                    runtime_outputs[nid][0] = processed
                    runtime_meta[nid] = propagate_signal_meta(src_meta)
                    status_entry["preview"] = f"Sliced to {tuple(processed.shape)}"

                elif ntype == "align_starts":
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("Align Starts requires input signals.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0))
                    ratio = float(props.get("threshold_ratio", 0.1))
                    processed = align_starts(signals, threshold_ratio=ratio)
                    runtime_outputs[nid][0] = processed
                    runtime_meta[nid] = propagate_signal_meta(src_meta)
                    status_entry["preview"] = f"Aligned onsets {tuple(processed.shape)} (ratio={ratio})"

                elif ntype == "align_ends":
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("Align Ends requires input signals.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0))
                    ratio = float(props.get("threshold_ratio", 0.1))
                    processed = align_ends(signals, threshold_ratio=ratio)
                    runtime_outputs[nid][0] = processed
                    runtime_meta[nid] = propagate_signal_meta(src_meta)
                    status_entry["preview"] = f"Aligned offsets {tuple(processed.shape)} (ratio={ratio})"

                elif ntype in ("savgol_filter", "savgol", "savitzky_golay"):
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("Savitzky-Golay Filter requires input signals.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0))
                    win_len = int(props.get("window_length", 11))
                    poly_ord = int(props.get("polyorder", 3))
                    deriv_val = int(props.get("deriv", 0))
                    sg_mode = str(props.get("mode", "interp"))
                    processed = savgol_filter(signals, window_length=win_len, polyorder=poly_ord, deriv=deriv_val, mode=sg_mode)
                    runtime_outputs[nid][0] = processed
                    runtime_meta[nid] = propagate_signal_meta(src_meta)
                    status_entry["preview"] = f"SavGol filtered {tuple(processed.shape)} (w={win_len}, p={poly_ord})"

                elif ntype in ("moving_average", "moving_mean", "moving_avg"):
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("Moving Average Filter requires input signals.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0))
                    win_sz = int(props.get("window_size", 11))
                    ma_mode = str(props.get("mode", "nearest"))
                    processed = moving_average_filter(signals, window_size=win_sz, mode=ma_mode)
                    runtime_outputs[nid][0] = processed
                    runtime_meta[nid] = propagate_signal_meta(src_meta)
                    status_entry["preview"] = f"Moving average {tuple(processed.shape)} (w={win_sz})"

                elif ntype in ("moving_median", "median_filter"):
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("Moving Median Filter requires input signals.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0))
                    win_sz = int(props.get("window_size", 11))
                    mm_mode = str(props.get("mode", "nearest"))
                    processed = moving_median_filter(signals, window_size=win_sz, mode=mm_mode)
                    runtime_outputs[nid][0] = processed
                    runtime_meta[nid] = propagate_signal_meta(src_meta)
                    status_entry["preview"] = f"Moving median {tuple(processed.shape)} (w={win_sz})"

                elif ntype in ("gaussian_filter", "gaussian_smooth"):
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("Gaussian Filter requires input signals.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0))
                    sig_val = float(props.get("sigma", 2.0))
                    trunc_val = float(props.get("truncate", 4.0))
                    gs_mode = str(props.get("mode", "nearest"))
                    processed = gaussian_smooth_filter(signals, sigma=sig_val, truncate=trunc_val, mode=gs_mode)
                    runtime_outputs[nid][0] = processed
                    runtime_meta[nid] = propagate_signal_meta(src_meta)
                    status_entry["preview"] = f"Gaussian smoothed {tuple(processed.shape)} (sigma={sig_val})"

                elif ntype in ("round_precision", "precision", "round"):
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("Precision / Rounding requires input signals.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0))
                    dec_val = int(props.get("decimals", 4))
                    rp_mode = str(props.get("mode", "round"))
                    processed = round_precision(signals, decimals=dec_val, mode=rp_mode)
                    runtime_outputs[nid][0] = processed
                    runtime_meta[nid] = propagate_signal_meta(src_meta)
                    status_entry["preview"] = f"Rounded {tuple(processed.shape)} (decimals={dec_val}, mode={rp_mode})"

                elif ntype == "handle_missing":
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("Missing Value Handler requires input signals.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0), sanitize=False)
                    strat = str(props.get("strategy", "interpolate"))
                    fval = float(props.get("fill_value", 0.0))
                    processed, kept_idx = handle_missing(signals, strategy=strat, fill_value=fval, return_indices=True)
                    runtime_outputs[nid][0] = processed
                    runtime_meta[nid] = slice_signal_meta(src_meta, kept_idx, processed.shape[0])
                    status_entry["preview"] = f"Handled missing {tuple(processed.shape)} (strategy={strat})"

                elif ntype == "saved_pipeline":
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("Apply Saved Pipeline requires input signals.")
                    pid_sel = str(props.get("pipeline_id") or "").strip()
                    if not pid_sel:
                        raise ValueError("Apply Saved Pipeline node requires a saved pipeline selection.")
                    with get_db_connection() as conn:
                        prow = conn.execute(
                            "SELECT name, steps_json FROM signal_pipelines WHERE id = ?",
                            (pid_sel,),
                        ).fetchone()
                    if not prow:
                        raise ValueError(f"Saved pipeline '{pid_sel}' not found.")
                    p_steps = json.loads(prow["steps_json"] or "[]")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0), sanitize=False)
                    processed, kept_idx = run_pipeline_with_indices(signals, p_steps)
                    runtime_outputs[nid][0] = processed
                    runtime_meta[nid] = slice_signal_meta(src_meta, kept_idx, processed.shape[0])
                    status_entry["preview"] = f"Applied '{prow['name']}' ({len(p_steps)} steps) -> {tuple(processed.shape)}"

                elif ntype == "normalize":
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("Normalize requires input signals.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0))
                    method = str(props.get("method", "zscore")).lower()
                    per_sig = model_ops.to_bool(props.get("per_signal", True), True)
                    scope = props.get("scope", props.get("axis"))

                    if method == "minmax":
                        raw_fr = props.get("feature_range")
                        if isinstance(raw_fr, (list, tuple)) and len(raw_fr) >= 2:
                            frange = (float(raw_fr[0]), float(raw_fr[1]))
                        elif isinstance(raw_fr, str) and "," in raw_fr:
                            parts = [p_s.strip() for p_s in raw_fr.split(",") if p_s.strip()]
                            frange = (float(parts[0]), float(parts[1])) if len(parts) >= 2 else (float(props.get("min", 0.0)), float(props.get("max", 1.0)))
                        else:
                            frange = (float(props.get("min", 0.0)), float(props.get("max", 1.0)))
                        if frange[0] >= frange[1]:
                            raise ValueError(f"Invalid feature_range {frange}: min must be < max.")
                        processed = normalize_minmax(signals, feature_range=frange, per_signal=per_sig, scope=scope)
                    elif method in ("l1", "normalize_l1", "l1_norm"):
                        processed = normalize_l1(signals, per_signal=per_sig, scope=scope)
                    elif method in ("l2", "normalize_l2", "l2_norm"):
                        processed = normalize_l2(signals, per_signal=per_sig, scope=scope)
                    elif method in ("mean", "subtract_mean", "dc_offset"):
                        processed = subtract_mean(signals, per_signal=per_sig)
                    elif method in ("median", "subtract_median"):
                        processed = subtract_median(signals, per_signal=per_sig)
                    elif method in ("first_n_median", "subtract_first_n_median"):
                        processed = subtract_first_n_median(signals, n=int(props.get("n", 50)), per_signal=per_sig)
                    elif method in ("first_n_mean", "subtract_first_n_mean"):
                        processed = subtract_first_n_mean(signals, n=int(props.get("n", 50)), per_signal=per_sig)
                    elif method in ("last_n_median", "subtract_last_n_median"):
                        processed = subtract_last_n_median(signals, n=int(props.get("n", 50)), stat=str(props.get("stat", "median")), per_signal=per_sig)
                    elif method in ("mode", "subtract_mode"):
                        processed = subtract_mode(signals, per_signal=per_sig)
                    elif method in ("gaussian_peak", "subtract_gaussian_peak", "gaussian"):
                        processed = subtract_gaussian_peak(signals, per_signal=per_sig)
                    elif method in ("linear_baseline", "subtract_linear_baseline"):
                        processed = subtract_linear_baseline(signals, mode=str(props.get("mode", "edge")), n_edge=int(props.get("n_edge", 50)), stat=str(props.get("stat", "median")))
                    elif method in ("polynomial_baseline", "subtract_polynomial_baseline"):
                        processed = subtract_polynomial_baseline(signals, degree=int(props.get("degree", 2)), exclude_peak_sigma=float(props.get("exclude_peak_sigma", 2.0)))
                    elif method in ("rolling_baseline", "subtract_rolling_baseline"):
                        processed = subtract_rolling_baseline(signals, window_size=int(props.get("window_size", 101)), method=str(props.get("method", "median")))
                    elif method in ("scale_min", "min_scaler"):
                        processed = scale_min(signals, per_signal=per_sig, scope=scope)
                    elif method in ("scale_max", "max_scaler"):
                        processed = scale_max(signals, per_signal=per_sig, scope=scope)
                    else:
                        processed = normalize_zscore(signals, per_signal=per_sig, scope=scope)
                    runtime_outputs[nid][0] = processed
                    runtime_meta[nid] = propagate_signal_meta(src_meta)
                    status_entry["preview"] = f"Normalized {tuple(processed.shape)} (method={method}, scope={scope or ('row' if per_sig else 'global')})"

                elif ntype in ("transpose", "transpose_signals"):
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("Transpose requires input signals.")
                    signals, _src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0))
                    processed = transpose_signals(signals)
                    runtime_outputs[nid][0] = processed
                    runtime_meta[nid] = {}
                    status_entry["preview"] = f"Transposed {tuple(processed.shape)}"

                elif ntype in ("normalize_l1", "l1_normalize"):
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("L1 Normalization requires input signals.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0))
                    per_sig = model_ops.to_bool(props.get("per_signal", True), True)
                    scope = props.get("scope", props.get("axis"))
                    processed = normalize_l1(signals, per_signal=per_sig, scope=scope)
                    runtime_outputs[nid][0] = processed
                    runtime_meta[nid] = propagate_signal_meta(src_meta)
                    status_entry["preview"] = f"L1 normalized {tuple(processed.shape)} (scope={scope or ('row' if per_sig else 'global')})"

                elif ntype in ("normalize_l2", "l2_normalize"):
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("L2 Normalization requires input signals.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0))
                    per_sig = model_ops.to_bool(props.get("per_signal", True), True)
                    scope = props.get("scope", props.get("axis"))
                    processed = normalize_l2(signals, per_signal=per_sig, scope=scope)
                    runtime_outputs[nid][0] = processed
                    runtime_meta[nid] = propagate_signal_meta(src_meta)
                    status_entry["preview"] = f"L2 normalized {tuple(processed.shape)} (scope={scope or ('row' if per_sig else 'global')})"

                elif ntype in ("reverse_signals", "reverse"):
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("Reverse Filter requires input signals.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0))
                    mode = str(props.get("mode", "polarity"))
                    processed = reverse_signals(signals, mode=mode)
                    runtime_outputs[nid][0] = processed
                    runtime_meta[nid] = propagate_signal_meta(src_meta)
                    status_entry["preview"] = f"Reversed {tuple(processed.shape)} (mode={mode})"

                elif ntype in ("scale_min", "min_scaler"):
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("Min Scaler requires input signals.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0))
                    mode = str(props.get("mode", "divide_abs_min"))
                    per_sig = model_ops.to_bool(props.get("per_signal", True), True)
                    scope = props.get("scope", props.get("axis"))
                    processed = scale_min(signals, mode=mode, per_signal=per_sig, scope=scope)
                    runtime_outputs[nid][0] = processed
                    runtime_meta[nid] = propagate_signal_meta(src_meta)
                    status_entry["preview"] = f"Min scaled {tuple(processed.shape)} (mode={mode})"

                elif ntype in ("scale_max", "max_scaler"):
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("Max Scaler requires input signals.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0))
                    mode = str(props.get("mode", "divide_max"))
                    per_sig = model_ops.to_bool(props.get("per_signal", True), True)
                    scope = props.get("scope", props.get("axis"))
                    processed = scale_max(signals, mode=mode, per_signal=per_sig, scope=scope)
                    runtime_outputs[nid][0] = processed
                    runtime_meta[nid] = propagate_signal_meta(src_meta)
                    status_entry["preview"] = f"Max scaled {tuple(processed.shape)} (mode={mode})"

                elif ntype in ("subtract_median", "baseline_median"):
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("Median Baseline Subtraction requires input signals.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0))
                    per_sig = model_ops.to_bool(props.get("per_signal", True), True)
                    processed = subtract_median(signals, per_signal=per_sig)
                    runtime_outputs[nid][0] = processed
                    runtime_meta[nid] = propagate_signal_meta(src_meta)
                    status_entry["preview"] = f"Median baseline subtracted {tuple(processed.shape)}"

                elif ntype in ("subtract_mode", "baseline_mode"):
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("Mode Baseline Subtraction requires input signals.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0))
                    bins = int(props.get("bins", 100))
                    per_sig = model_ops.to_bool(props.get("per_signal", True), True)
                    processed = subtract_mode(signals, bins=bins, per_signal=per_sig)
                    runtime_outputs[nid][0] = processed
                    runtime_meta[nid] = propagate_signal_meta(src_meta)
                    status_entry["preview"] = f"Mode baseline subtracted {tuple(processed.shape)} (bins={bins})"

                elif ntype in ("subtract_gaussian_peak", "gaussian_baseline"):
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("Gaussian Peak Baseline requires input signals.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0))
                    bins = int(props.get("bins", 100))
                    fit_win = int(props.get("fit_window_bins", 5))
                    per_sig = model_ops.to_bool(props.get("per_signal", True), True)
                    processed = subtract_gaussian_peak(signals, bins=bins, fit_window_bins=fit_win, per_signal=per_sig)
                    runtime_outputs[nid][0] = processed
                    runtime_meta[nid] = propagate_signal_meta(src_meta)
                    status_entry["preview"] = f"Gaussian peak baseline subtracted {tuple(processed.shape)}"

                elif ntype in ("subtract_mean", "baseline_mean"):
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("Mean Baseline Subtraction requires input signals.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0))
                    per_sig = model_ops.to_bool(props.get("per_signal", True), True)
                    processed = subtract_mean(signals, per_signal=per_sig)
                    runtime_outputs[nid][0] = processed
                    runtime_meta[nid] = propagate_signal_meta(src_meta)
                    status_entry["preview"] = f"Mean baseline subtracted {tuple(processed.shape)}"

                elif ntype in ("subtract_first_n_median", "first_n_median", "baseline_first_n_median"):
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("First N Median Baseline requires input signals.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0))
                    n_val = int(props.get("n", 50))
                    per_sig = model_ops.to_bool(props.get("per_signal", True), True)
                    processed = subtract_first_n_median(signals, n=n_val, per_signal=per_sig)
                    runtime_outputs[nid][0] = processed
                    runtime_meta[nid] = propagate_signal_meta(src_meta)
                    status_entry["preview"] = f"First N median baseline subtracted {tuple(processed.shape)} (n={n_val})"

                elif ntype in ("subtract_first_n_mean", "first_n_mean", "baseline_first_n_mean"):
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("First N Mean Baseline requires input signals.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0))
                    n_val = int(props.get("n", 50))
                    per_sig = model_ops.to_bool(props.get("per_signal", True), True)
                    processed = subtract_first_n_mean(signals, n=n_val, per_signal=per_sig)
                    runtime_outputs[nid][0] = processed
                    runtime_meta[nid] = propagate_signal_meta(src_meta)
                    status_entry["preview"] = f"First N mean baseline subtracted {tuple(processed.shape)} (n={n_val})"

                elif ntype in ("subtract_last_n_median", "last_n_median", "baseline_last_n_median"):
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("Last N Tail Baseline requires input signals.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0))
                    n_val = int(props.get("n", 50))
                    stat = str(props.get("stat", "median"))
                    per_sig = model_ops.to_bool(props.get("per_signal", True), True)
                    processed = subtract_last_n_median(signals, n=n_val, stat=stat, per_signal=per_sig)
                    runtime_outputs[nid][0] = processed
                    runtime_meta[nid] = propagate_signal_meta(src_meta)
                    status_entry["preview"] = f"Last N tail baseline subtracted {tuple(processed.shape)} (n={n_val})"

                elif ntype in ("subtract_linear_baseline", "linear_baseline", "baseline_linear"):
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("Linear Baseline Detrend requires input signals.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0))
                    mode = str(props.get("mode", "edge"))
                    n_edge = int(props.get("n_edge", 50))
                    stat = str(props.get("stat", "median"))
                    processed = subtract_linear_baseline(signals, mode=mode, n_edge=n_edge, stat=stat)
                    runtime_outputs[nid][0] = processed
                    runtime_meta[nid] = propagate_signal_meta(src_meta)
                    status_entry["preview"] = f"Linear baseline detrended {tuple(processed.shape)}"

                elif ntype in ("subtract_polynomial_baseline", "polynomial_baseline", "baseline_polynomial"):
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("Polynomial Baseline Fit requires input signals.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0))
                    degree = int(props.get("degree", 2))
                    exclude_peak_sigma = float(props.get("exclude_peak_sigma", 2.0))
                    processed = subtract_polynomial_baseline(signals, degree=degree, exclude_peak_sigma=exclude_peak_sigma)
                    runtime_outputs[nid][0] = processed
                    runtime_meta[nid] = propagate_signal_meta(src_meta)
                    status_entry["preview"] = f"Polynomial baseline subtracted {tuple(processed.shape)} (deg={degree})"

                elif ntype in ("subtract_rolling_baseline", "rolling_baseline", "baseline_rolling"):
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("Rolling Baseline Removal requires input signals.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0))
                    win_size = int(props.get("window_size", 101))
                    method = str(props.get("method", "median"))
                    processed = subtract_rolling_baseline(signals, window_size=win_size, method=method)
                    runtime_outputs[nid][0] = processed
                    runtime_meta[nid] = propagate_signal_meta(src_meta)
                    status_entry["preview"] = f"Rolling baseline subtracted {tuple(processed.shape)} (win={win_size})"

                # 4. Save Processed Dataset Node
                elif ntype in ("save_dataset", "SaveDataset"):
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("Save Processed Dataset requires input signals.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0))
                    x_seq_meta = src_meta.get("X_seq")
                    save_arr = x_seq_meta if (x_seq_meta is not None and getattr(x_seq_meta, "ndim", 0) == 3 and x_seq_meta.shape[2] > 1) else signals
                    labels = get_input(1)
                    if labels is None:
                        labels = src_meta.get("labels")
                    ds_name = str(props.get("dataset_name") or "").strip() or f"Workflow Dataset {datetime.now().strftime('%Y-%m-%d %H:%M')}"
                    extra_meta = {"workflow_node": nid, "purpose": "save_dataset"}
                    if src_meta.get("channel_names"):
                        extra_meta["sequence_group_names"] = src_meta["channel_names"]
                    ds_info = model_ops.persist_signal_dataset(
                        project_id=project_id,
                        data=save_arr,
                        name=ds_name,
                        labels=labels,
                        sample_ids=src_meta.get("sample_ids"),
                        parent_dataset_id=src_meta.get("source_dataset_id"),
                        extra_metadata=extra_meta,
                    )
                    out_payload = {
                        "data": save_arr[:, :, 0] if getattr(save_arr, "ndim", 0) == 3 else signals,
                        "labels": model_ops.coerce_labels(labels, expected=len(save_arr)),
                        "dataset_id": ds_info["dataset_id"],
                        "name": ds_info["name"],
                    }
                    if getattr(save_arr, "ndim", 0) == 3:
                        out_payload["X_seq"] = save_arr
                    if src_meta.get("channel_names"):
                        out_payload["channel_names"] = src_meta["channel_names"]
                    runtime_outputs[nid][0] = out_payload
                    runtime_meta[nid] = {
                        **src_meta,
                        "source_dataset_id": ds_info["dataset_id"],
                        "dataset_id": ds_info["dataset_id"],
                    }
                    status_entry["metrics"] = sanitize_for_json(ds_info)
                    status_entry["preview"] = f"Saved dataset '{ds_info['name']}' ({ds_info['row_count']}x{ds_info['col_count']})"

                # 5. Neural Network Load / Train / Predict / Evaluate / Feature Extractor
                elif ntype in ("nn_model", "NNModel"):
                    model_id = props.get("model_id")
                    if not model_id:
                        with get_db_connection() as conn:
                            proj = conn.execute("SELECT active_model_id FROM projects WHERE id = ?", (project_id,)).fetchone()
                            if proj and proj["active_model_id"]:
                                model_id = proj["active_model_id"]
                    if not model_id:
                        raise ValueError("Load Saved Model requires a model selection.")
                    model, record = model_ops.load_keras_model(str(model_id))
                    ref = model_ops.model_ref_from_record(record, model)
                    runtime_outputs[nid][0] = ref
                    status_entry["metrics"] = sanitize_for_json(ref)
                    status_entry["preview"] = f"Loaded '{ref['name']}' ({ref.get('task_type')}, {ref.get('num_layers')} layers)"

                elif ntype in ("model_train", "ModelTrain"):
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("Train Model requires input signals on slot 0.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0))
                    x_seq_meta = src_meta.get("X_seq")
                    model_sig = x_seq_meta if (x_seq_meta is not None and getattr(x_seq_meta, "ndim", 0) == 3 and x_seq_meta.shape[2] > 1) else signals
                    labels = get_input(1)
                    model_in = get_input(2)
                    ref, metrics = model_ops.train_model(
                        project_id=project_id,
                        signals=model_sig,
                        props=props,
                        labels=labels,
                        model_input=model_in,
                        source_dataset_id=src_meta.get("source_dataset_id"),
                        sample_ids=src_meta.get("sample_ids"),
                        node_id=nid,
                        channel_names=src_meta.get("channel_names"),
                    )
                    runtime_outputs[nid][0] = ref
                    runtime_outputs[nid][1] = metrics
                    status_entry["metrics"] = metrics
                    loss_val = metrics.get("final_loss")
                    loss_str = f"{loss_val:.4f}" if isinstance(loss_val, (int, float)) else "n/a"
                    ev = metrics.get("evaluation") or {}
                    extra = ""
                    if "accuracy" in ev:
                        extra = f", acc={ev['accuracy'] * 100:.1f}%"
                    elif "r2" in ev:
                        extra = f", R²={ev['r2']:.4f}"
                    status_entry["preview"] = (
                        f"Trained {metrics['architecture']} ({metrics['epochs']} ep): loss={loss_str}{extra}"
                    )

                elif ntype in ("model_predict", "ModelPredict"):
                    model_in = get_input(0)
                    raw_sig = get_input(1)
                    if raw_sig is None:
                        raise ValueError("Model Predict requires input signals on slot 1.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(1))
                    x_seq_meta = src_meta.get("X_seq")
                    model_sig = x_seq_meta if (x_seq_meta is not None and getattr(x_seq_meta, "ndim", 0) == 3 and x_seq_meta.shape[2] > 1) else signals
                    preds, info = model_ops.predict(model_in, model_sig, props, channel_names=src_meta.get("channel_names"))
                    runtime_outputs[nid][0] = preds
                    runtime_meta[nid] = propagate_signal_meta(src_meta)
                    status_entry["metrics"] = sanitize_for_json(info)
                    status_entry["preview"] = f"Predicted {preds.shape[0]}x{preds.shape[1]} via '{info.get('model_name')}'"

                elif ntype in ("model_evaluate", "ModelEvaluate"):
                    model_in = get_input(0)
                    raw_sig = get_input(1)
                    if raw_sig is None:
                        raise ValueError("Model Evaluate requires input signals on slot 1.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(1))
                    x_seq_meta = src_meta.get("X_seq")
                    model_sig = x_seq_meta if (x_seq_meta is not None and getattr(x_seq_meta, "ndim", 0) == 3 and x_seq_meta.shape[2] > 1) else signals
                    labels = get_input(2)
                    metrics, preds = model_ops.evaluate(model_in, model_sig, labels, props, channel_names=src_meta.get("channel_names"))
                    runtime_outputs[nid][0] = metrics
                    runtime_outputs[nid][1] = preds
                    runtime_meta[nid] = propagate_signal_meta(src_meta)
                    status_entry["metrics"] = metrics
                    if metrics.get("task") == "classification":
                        status_entry["preview"] = (
                            f"Acc={metrics['accuracy'] * 100:.2f}%, Macro-P={metrics['macro_precision']:.4f}, "
                            f"R={metrics['macro_recall']:.4f}, F1={metrics['macro_f1']:.4f} (n={metrics['n_samples']})"
                        )
                    else:
                        status_entry["preview"] = (
                            f"MSE={metrics['mse']:.5f}, MAE={metrics['mae']:.5f}, "
                            f"RMSE={metrics['rmse']:.5f}, R²={metrics['r2']:.4f} (n={metrics['n_samples']})"
                        )

                elif ntype in ("feature_extractor", "FeatureExtractor"):
                    model_in = get_input(0)
                    raw_sig = get_input(1)
                    if raw_sig is None:
                        raise ValueError("Feature Extractor requires input signals on slot 1.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(1))
                    x_seq_meta = src_meta.get("X_seq")
                    model_sig = x_seq_meta if (x_seq_meta is not None and getattr(x_seq_meta, "ndim", 0) == 3 and x_seq_meta.shape[2] > 1) else signals
                    feats, info = model_ops.extract_features(
                        project_id=project_id,
                        model_input=model_in,
                        signals=model_sig,
                        props=props,
                        source_dataset_id=src_meta.get("source_dataset_id"),
                        labels=src_meta.get("labels"),
                        sample_ids=src_meta.get("sample_ids"),
                        node_id=nid,
                        channel_names=src_meta.get("channel_names"),
                    )
                    runtime_outputs[nid][0] = feats
                    runtime_meta[nid] = {
                        **propagate_signal_meta(src_meta),
                        "feature_id": info.get("feature_id"),
                    }
                    status_entry["metrics"] = info
                    auto_tag = " (auto)" if info.get("auto_layer") else ""
                    status_entry["preview"] = f"Extracted {tuple(feats.shape)} from '{info['layer_name']}'{auto_tag}"

                # 6. Clustering Nodes
                elif ntype in model_ops.CLUSTER_NODE_ALGOS:
                    feat_input = get_input(0)
                    if feat_input is None:
                        raise ValueError("Clustering requires an input feature matrix or signals.")
                    feat_meta = get_input_meta(0)
                    model_in = get_input(1) if ntype == "clustering_idec" else None
                    res = model_ops.run_clustering(
                        project_id=project_id,
                        ntype=ntype,
                        feat_input=feat_input,
                        props=props,
                        input_meta=feat_meta,
                        model_input=model_in,
                        node_id=nid,
                    )
                    runtime_outputs[nid][0] = res
                    m = res.get("metrics") or {}
                    sil = m.get("silhouette_score")
                    sil_str = f", Sil={sil:.3f}" if isinstance(sil, (int, float)) else ""
                    status_entry["metrics"] = sanitize_for_json({
                        "clustering_id": res.get("clustering_id"),
                        "num_clusters": res.get("num_clusters"),
                        "cluster_distribution": res.get("cluster_distribution"),
                        **m,
                    })
                    status_entry["preview"] = f"{res['algorithm'].upper()}: {res['num_clusters']} clusters{sil_str}"

                # 7. PCA Analysis Node
                elif ntype == "pca_analysis":
                    feat_input = get_input(0)
                    if feat_input is None:
                        raise ValueError("PCA Analysis requires input features or signals.")
                    X_raw, _ = _unwrap_signal_input(feat_input, get_input_meta(0))
                    X = model_ops.as_2d(X_raw)
                    if model_ops.to_bool(props.get("standardize", True), True) and X.shape[0] > 1:
                        from sklearn.preprocessing import StandardScaler
                        X = np.nan_to_num(StandardScaler().fit_transform(X), nan=0.0, posinf=0.0, neginf=0.0)
                    from sklearn.decomposition import PCA
                    n_comp = int(props.get("n_components", 3))
                    n_c = max(1, min(n_comp, X.shape[1], X.shape[0])) if (X.shape[0] > 0 and X.shape[1] > 0) else 0
                    if n_c >= 1:
                        pca = PCA(n_components=n_c)
                        coords = np.nan_to_num(pca.fit_transform(X), nan=0.0, posinf=0.0, neginf=0.0)
                        exp_var = [round(float(v), 4) if np.isfinite(v) else 0.0 for v in pca.explained_variance_ratio_]
                        runtime_outputs[nid][0] = coords
                        status_entry["metrics"] = {"shape": list(coords.shape), "explained_variance_ratio": exp_var}
                        status_entry["preview"] = f"PCA {tuple(coords.shape)}, exp var: {exp_var}"
                    else:
                        runtime_outputs[nid][0] = np.zeros((X.shape[0], 1), dtype=np.float32)
                        status_entry["preview"] = "PCA completed (empty/zero components)"

                # 8. Signal Export Node
                elif ntype in ("signal_export", "SignalExport"):
                    raw_sig = get_input(0)
                    if raw_sig is None:
                        raise ValueError("Signal Export node requires input signals.")
                    signals, src_meta = _unwrap_signal_input(raw_sig, get_input_meta(0))
                    if signals.ndim == 1:
                        signals = signals.reshape(-1, 1)
                    elif signals.ndim > 2:
                        signals = signals.reshape(signals.shape[0], -1)
                    raw_labels = get_input(1)
                    labels = model_ops.coerce_labels(raw_labels, expected=len(signals))

                    target_len = int(props.get("target_length", signals.shape[1]))
                    fmt = str(props.get("output_format", "csv")).lower()
                    filename = model_ops.safe_filename(props.get("filename", "exported_signals"), "exported_signals")

                    raw_sids = src_meta.get("sample_ids")
                    sample_ids = [str(s) for s in raw_sids] if isinstance(raw_sids, (list, tuple, np.ndarray)) else None
                    include_id = model_ops.to_bool(props.get("include_id"), bool(sample_ids))
                    content_bytes, mime, verif = export_signals(
                        signals,
                        labels=labels,
                        output_format=fmt,
                        target_length=target_len,
                        include_id=include_id,
                        sample_ids=sample_ids,
                    )

                    export_id = str(uuid.uuid4())
                    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
                    dest_file = EXPORTS_DIR / f"{filename}_{export_id}.{fmt}"
                    with open(dest_file, "wb") as f:
                        f.write(content_bytes)

                    now = datetime.now(timezone.utc).isoformat()
                    try:
                        with get_db_connection() as conn:
                            conn.execute(
                                """
                                INSERT INTO exports (
                                    id, project_id, export_type, name, file_path,
                                    size_bytes, metadata_json, created_at
                                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    export_id, project_id, fmt, dest_file.name, str(dest_file),
                                    len(content_bytes), json.dumps(sanitize_for_json(verif)), now,
                                ),
                            )
                            conn.commit()
                    except Exception:
                        pass

                    status_entry["metrics"] = {
                        "export_id": export_id,
                        "filename": dest_file.name,
                        "download_url": f"/api/exports/download/{dest_file.name}",
                        "num_rows": verif["num_rows"],
                        "num_cols": verif["num_cols"],
                        "format": fmt,
                    }
                    status_entry["preview"] = f"Exported {verif['num_rows']} rows x {verif['num_cols']} cols ({fmt})"

                else:
                    raise ValueError(f"Unsupported workflow node type '{ntype}'.")

                status_entry["status"] = "success"
                status_entry["duration_ms"] = int((time.time() - node_start) * 1000)

            except Exception as e:
                status_entry["status"] = "error"
                status_entry["error"] = str(e)
                status_entry["duration_ms"] = int((time.time() - node_start) * 1000)
                node_status[nid] = status_entry
                break

            node_status[nid] = status_entry

        total_duration = time.time() - total_start
        overall_success = bool(node_status) and all(s["status"] == "success" for s in node_status.values())

        return sanitize_for_json({
            "success": overall_success,
            "total_duration_seconds": round(total_duration, 3),
            "execution_order": exec_order,
            "node_results": node_status,
        })
