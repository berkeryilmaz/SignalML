import io
import json
import uuid
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional
from fastapi import APIRouter, HTTPException, Response, Query
import numpy as np

from app.core.config import EXPORTS_DIR, DATASETS_DIR
from app.core.database import get_db_connection
from app.services.data_manager import DataManager
from app.services.signal_processing import (
    run_pipeline,
    run_pipeline_with_indices,
    export_signals,
    to_fixed_length
)
from app.schemas.signal import (
    SignalWaveformRequest,
    SignalProcessRequest,
    SignalExportRequest,
    SavedPipelineRequest,
)

router = APIRouter(prefix="/api/signals", tags=["Signal Processing"])


@router.post("/waveform")
def get_waveforms(payload: SignalWaveformRequest):
    """
    Returns time series waveform points for the specified sample row indices.
    Supports downsampling for responsive browser rendering.
    """
    try:
        data, labels, record = DataManager.load_dataset_arrays(payload.dataset_id)
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))

    if data.ndim == 1:
        data = data.reshape(1, -1)
    elif data.ndim == 0 or data.size == 0:
        return {
            "dataset_id": payload.dataset_id,
            "total_samples": 0,
            "sequence_length": 0,
            "waveforms": []
        }

    num_samples, seq_len = data.shape
    max_points = max(1, min(int(payload.max_points if payload.max_points is not None else 1000), 50000))
    max_waveforms = max(1, min(int(getattr(payload, "max_waveforms", 100) if getattr(payload, "max_waveforms", None) is not None else 100), 500))
    waveforms = []

    valid_indices = [idx for idx in payload.sample_indices if 0 <= idx < num_samples][:max_waveforms]
    for idx in valid_indices:
        sig = np.nan_to_num(data[idx], copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        finite_sig = sig[np.isfinite(sig)]
        # Downsample if length exceeds max_points
        if seq_len > max_points:
            step = int(np.ceil(seq_len / max_points))
            raw_pts = sig[::step]
            x_axis = list(range(0, seq_len, step))
        else:
            raw_pts = sig
            x_axis = list(range(seq_len))

        points = [float(v) if np.isfinite(v) else 0.0 for v in raw_pts]

        label_val = None
        if labels is not None and idx < len(labels):
            raw_l = labels[idx]
            label_val = int(raw_l) if np.issubdtype(type(raw_l), np.integer) else str(raw_l)

        min_v = float(np.min(finite_sig)) if len(finite_sig) > 0 and np.isfinite(np.min(finite_sig)) else 0.0
        max_v = float(np.max(finite_sig)) if len(finite_sig) > 0 and np.isfinite(np.max(finite_sig)) else 0.0
        mean_v = float(np.mean(finite_sig)) if len(finite_sig) > 0 and np.isfinite(np.mean(finite_sig)) else 0.0
        std_v = float(np.std(finite_sig)) if len(finite_sig) > 0 and np.isfinite(np.std(finite_sig)) else 0.0

        waveforms.append({
            "sample_index": idx,
            "label": label_val,
            "length": seq_len,
            "x": x_axis,
            "y": points,
            "min": min_v,
            "max": max_v,
            "mean": mean_v,
            "std": std_v
        })

    return {
        "dataset_id": payload.dataset_id,
        "total_samples": num_samples,
        "sequence_length": seq_len,
        "waveforms": waveforms
    }


def _pipeline_needs_full_dataset(steps: List[Dict[str, Any]]) -> bool:
    """Returns True if any step depends on cross-row statistics, drops rows, or changes the row axis."""
    for step in steps:
        name = str(step.get("name", "")).strip().lower()
        params = step.get("params", {}) or {}
        if name in ("transpose", "transpose_signals", "t"):
            return True
        if name == "handle_missing":
            strat = str(params.get("strategy", "interpolate")).strip().lower()
            if strat == "drop":
                return True
        scope = params.get("scope", params.get("axis"))
        if scope is not None:
            raw_scope = str(scope).strip().lower()
            if raw_scope in ("column", "columns", "col", "cols", "per_column", "per_col", "feature", "features", "per_feature", "axis0", "0", "global", "all", "dataset", "matrix", "none"):
                return True
        per_sig = params.get("per_signal")
        if per_sig is False or (isinstance(per_sig, str) and per_sig.strip().lower() in ("false", "0", "no", "off")):
            return True
    return False


def _pipeline_invalidates_row_mapping(steps: List[Dict[str, Any]]) -> bool:
    """Mirrors run_pipeline_with_indices row-identity tracking (odd transpose or length change while transposed)."""
    is_transposed = False
    invalidated = False
    length_changing_steps = {
        "first_n",
        "last_n",
        "pad",
        "truncate",
        "to_fixed_length",
        "fixed_length",
        "peak_asymmetric_window",
        "peak_window",
        "slice",
    }
    for step in steps:
        name = str(step.get("name", "")).strip().lower()
        if is_transposed and name in length_changing_steps:
            invalidated = True
        if name in ("transpose", "transpose_signals", "t"):
            is_transposed = not is_transposed
    return is_transposed or invalidated


def _load_preview_channel_data(
    dataset_id: str,
    channel_index: Optional[int],
) -> tuple[np.ndarray, Optional[np.ndarray], int, int]:
    """Loads dataset array for preview, resolving 3D X_seq or 3D data channel selection."""
    data, labels, _record = DataManager.load_dataset_arrays(dataset_id)
    requested_channel = 0 if channel_index is None else int(channel_index)
    num_channels = 1

    if data.ndim == 3:
        num_channels = max(1, int(data.shape[2]))
        if requested_channel < 0 or requested_channel >= num_channels:
            raise HTTPException(
                status_code=400,
                detail=f"channel_index {requested_channel} out of range [0, {num_channels - 1}]",
            )
        data = data[:, :, requested_channel]
    else:
        if data.ndim == 1:
            data = data.reshape(1, -1)
        x_seq = None
        try:
            tensors = DataManager.load_dataset_tensors(dataset_id)
            x_seq = tensors.get("X_seq")
        except Exception:
            x_seq = None

        if x_seq is not None and x_seq.ndim == 3 and x_seq.shape[0] == data.shape[0]:
            num_channels = max(1, int(x_seq.shape[2]))
            if requested_channel < 0 or requested_channel >= num_channels:
                raise HTTPException(
                    status_code=400,
                    detail=f"channel_index {requested_channel} out of range [0, {num_channels - 1}]",
                )
            if requested_channel != 0:
                data = x_seq[:, :, requested_channel]
        else:
            if requested_channel < 0 or requested_channel >= num_channels:
                raise HTTPException(
                    status_code=400,
                    detail=f"channel_index {requested_channel} out of range [0, {num_channels - 1}]",
                )

    return data, labels, num_channels, requested_channel


def _resolve_preview_indices(
    payload: SignalProcessRequest,
    total_samples: int,
) -> tuple[List[int], bool]:
    """Resolves deduplicated, validated 0-based preview sample indices (capped at 25)."""
    if payload.sample_indices is not None and len(payload.sample_indices) > 0:
        seen = set()
        resolved: List[int] = []
        for raw_idx in payload.sample_indices:
            idx = int(raw_idx)
            if idx < 0 or idx >= total_samples:
                raise HTTPException(
                    status_code=400,
                    detail=f"sample_index {idx} out of range [0, {total_samples - 1}]",
                )
            if idx not in seen:
                seen.add(idx)
                resolved.append(idx)
        return resolved[:25], True

    if payload.sample_index is not None:
        idx = int(payload.sample_index)
        if idx < 0 or idx >= total_samples:
            raise HTTPException(
                status_code=400,
                detail=f"sample_index {idx} out of range [0, {total_samples - 1}]",
            )
        return [idx], True

    default_indices = [0, 1, 2] if total_samples >= 3 else list(range(total_samples))
    return default_indices, False


@router.post("/process_preview")
def process_preview(payload: SignalProcessRequest):
    """
    Applies preprocessing pipeline to sample signals and returns before/after waveforms.
    """
    try:
        data, labels, num_channels, requested_channel = _load_preview_channel_data(
            payload.dataset_id, payload.channel_index
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))

    total_samples = 0 if (data.ndim == 0 or data.size == 0) else int(data.shape[0])

    if total_samples == 0:
        if (payload.sample_indices is not None and len(payload.sample_indices) > 0) or payload.sample_index is not None:
            raise HTTPException(status_code=400, detail="sample_index out of range for empty dataset")
        return {
            "dataset_id": payload.dataset_id,
            "preview_count": 0,
            "pipeline_steps_applied": 0,
            "original_shape": [0, 0],
            "processed_shape": [0, 0],
            "total_samples": 0,
            "processed_total_samples": 0,
            "row_mapping_changed": False,
            "num_channels": num_channels,
            "channel_index": requested_channel,
            "results": [],
        }

    preview_indices, explicit_selection = _resolve_preview_indices(payload, total_samples)

    steps = [s.model_dump() for s in payload.pipeline]
    has_handle_missing = any(str(s.get("name", "")).strip().lower() == "handle_missing" for s in steps)
    needs_full = _pipeline_needs_full_dataset(steps)
    row_mapping_invalidated = _pipeline_invalidates_row_mapping(steps)

    proc_full = None
    proc_signals = None
    kept_indices = None
    try:
        if needs_full:
            full_input = (
                data.copy()
                if has_handle_missing
                else np.nan_to_num(data, copy=True, nan=0.0, posinf=0.0, neginf=0.0)
            )
            proc_full, kept_indices = run_pipeline_with_indices(full_input, steps)
            if proc_full.ndim == 1:
                proc_full = proc_full.reshape(1, -1)
            proc_full = np.nan_to_num(proc_full, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            processed_total_samples = int(proc_full.shape[0])
            processed_shape = [processed_total_samples, int(proc_full.shape[1])]
        else:
            orig_slice = (
                data[preview_indices].copy()
                if has_handle_missing
                else np.nan_to_num(data[preview_indices], copy=True, nan=0.0, posinf=0.0, neginf=0.0)
            )
            proc_signals = run_pipeline(orig_slice, steps)
            if proc_signals.ndim == 1:
                proc_signals = proc_signals.reshape(1, -1)
            proc_signals = np.nan_to_num(proc_signals, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            processed_total_samples = total_samples
            processed_shape = [total_samples, int(proc_signals.shape[1])]
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Pipeline error: {str(e)}")

    row_mapping_changed = False
    orig_to_proc: Optional[Dict[int, int]] = None
    if needs_full:
        if (
            not row_mapping_invalidated
            and kept_indices is not None
            and len(kept_indices) == processed_total_samples
            and len(kept_indices) > 0
        ):
            orig_to_proc = {int(orig): pos for pos, orig in enumerate(kept_indices)}
        elif row_mapping_invalidated:
            row_mapping_changed = True
        else:
            orig_to_proc = {}

    # Detect trailing precision step (allowing precision-preserving steps like slice/transpose/reverse after it)
    precision_preserving = {
        "first_n", "last_n", "pad", "truncate", "to_fixed_length", "fixed_length",
        "align_starts", "align_ends", "peak_asymmetric_window", "peak_window",
        "slice", "reverse", "reverse_signal", "reverse_signals", "invert",
        "transpose", "transpose_signals", "t",
    }
    active_round_decimals: Optional[int] = None
    for st in steps:
        sname = str(st.get("name", "")).strip().lower()
        if sname in ("round_precision", "precision", "round", "round_decimals", "quantize_precision"):
            sparams = st.get("params", {}) or {}
            smode = str(sparams.get("mode", "round")).strip().lower()
            if smode != "significant":
                active_round_decimals = max(-6, min(10, int(sparams.get("decimals", 4))))
            else:
                active_round_decimals = None
        elif sname not in precision_preserving:
            active_round_decimals = None

    def _to_clean_float_list(row_arr: np.ndarray, round_dec: Optional[int] = None) -> List[float]:
        out_list: List[float] = []
        is_f32 = row_arr.dtype == np.float32
        for v in row_arr:
            if not np.isfinite(v):
                out_list.append(0.0)
                continue
            fv = float(str(v)) if is_f32 else float(v)
            if round_dec is not None:
                fv = float(round(fv, round_dec))
            out_list.append(fv)
        return out_list

    sample_ids: Optional[List[str]] = None
    try:
        sample_ids = DataManager.load_sample_ids(payload.dataset_id, expected_count=total_samples)
    except Exception:
        sample_ids = None

    results = []
    for pos, idx in enumerate(preview_indices):
        proc_row: Optional[np.ndarray] = None
        dropped = False
        if needs_full and proc_full is not None:
            if orig_to_proc is not None:
                mapped_pos = orig_to_proc.get(idx)
                if mapped_pos is not None and mapped_pos < processed_total_samples:
                    proc_row = proc_full[mapped_pos]
                else:
                    dropped = True
            else:
                if not explicit_selection and idx >= processed_total_samples:
                    continue
                if idx < processed_total_samples:
                    proc_row = proc_full[idx]
        elif proc_signals is not None and pos < proc_signals.shape[0]:
            proc_row = proc_signals[pos]

        orig_clean = np.nan_to_num(data[idx], copy=True, nan=0.0, posinf=0.0, neginf=0.0)
        orig_y = _to_clean_float_list(orig_clean)
        orig_finite = [v for v in orig_y if np.isfinite(v)]

        processed_obj: Optional[Dict[str, Any]] = None
        if proc_row is not None:
            proc_y = _to_clean_float_list(proc_row, round_dec=active_round_decimals)
            proc_finite = [v for v in proc_y if np.isfinite(v)]
            processed_obj = {
                "length": int(len(proc_y)),
                "y": proc_y,
                "min": float(np.min(proc_finite)) if proc_finite else 0.0,
                "max": float(np.max(proc_finite)) if proc_finite else 0.0,
            }

        sid = sample_ids[idx] if (sample_ids is not None and idx < len(sample_ids)) else str(idx)
        label_val: Optional[Any] = None
        if labels is not None and idx < len(labels):
            raw_l = labels[idx]
            if np.issubdtype(type(raw_l), np.integer):
                label_val = int(raw_l)
            elif np.issubdtype(type(raw_l), np.floating):
                label_val = float(raw_l) if np.isfinite(raw_l) else None
            else:
                label_val = str(raw_l)

        results.append({
            "sample_index": idx,
            "sample_id": sid,
            "label": label_val,
            "dropped": dropped,
            "original": {
                "length": int(data.shape[1]),
                "y": orig_y,
                "min": float(np.min(orig_finite)) if orig_finite else 0.0,
                "max": float(np.max(orig_finite)) if orig_finite else 0.0,
            },
            "processed": processed_obj,
        })

    return {
        "dataset_id": payload.dataset_id,
        "preview_count": len(results),
        "pipeline_steps_applied": len(steps),
        "original_shape": [total_samples, int(data.shape[1])],
        "processed_shape": processed_shape,
        "total_samples": total_samples,
        "processed_total_samples": processed_total_samples,
        "row_mapping_changed": row_mapping_changed,
        "num_channels": num_channels,
        "channel_index": requested_channel,
        "results": results,
    }


def _slice_extra_columns(
    full_extra: Optional[Dict[str, List[str]]],
    kept_indices: Optional[np.ndarray],
    orig_rows: int,
    target_rows: int,
    has_valid_indices: bool,
    ordered_cols: Optional[List[str]] = None
) -> Dict[str, List[str]]:
    """Slices loaded extra columns to match processed/kept signal rows in 1-to-1 order."""
    if not full_extra:
        return {}
    if has_valid_indices and kept_indices is not None:
        sliced = {
            k: [v[int(idx)] for idx in kept_indices]
            for k, v in full_extra.items()
            if len(v) == orig_rows
        }
    else:
        sliced = {
            k: v[:target_rows]
            for k, v in full_extra.items()
            if len(v) >= target_rows
        }
    if ordered_cols is not None:
        return {k: sliced[k] for k in ordered_cols if k in sliced}
    return sliced


@router.post("/apply_and_save")
def apply_and_save_pipeline(payload: SignalProcessRequest):
    """
    Applies the preprocessing pipeline to the entire dataset and saves as a new dataset.
    """
    try:
        data, labels, record = DataManager.load_dataset_arrays(payload.dataset_id)
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))

    steps = [s.model_dump() for s in payload.pipeline]
    orig_rows = data.shape[0]
    try:
        processed_data, kept_indices = run_pipeline_with_indices(data, steps)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Pipeline processing failed: {str(e)}")

    project_id = record["project_id"]
    new_name = payload.new_dataset_name or f"{record['name']} (Processed)"

    new_id = str(uuid.uuid4())
    dest_path = DATASETS_DIR / project_id / f"{new_id}.npz"
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    row_identity_invalidated = (
        kept_indices is not None
        and len(kept_indices) == 0
        and processed_data.shape[0] > 0
    )
    has_valid_indices = (
        kept_indices is not None
        and not row_identity_invalidated
        and len(kept_indices) == processed_data.shape[0]
        and (len(kept_indices) == 0 or int(np.max(kept_indices)) < orig_rows)
    )

    save_dict = {"data": processed_data}
    if has_valid_indices and kept_indices is not None:
        save_dict["source_row_indices"] = np.asarray(kept_indices, dtype=np.int64)
    if labels is not None and not row_identity_invalidated:
        if has_valid_indices and len(labels) == orig_rows:
            save_dict["labels"] = labels[kept_indices]
        elif len(labels) == processed_data.shape[0]:
            save_dict["labels"] = labels

    sids = None
    if not row_identity_invalidated:
        try:
            full_sids = DataManager.load_sample_ids(payload.dataset_id, expected_count=orig_rows)
            if full_sids and has_valid_indices and len(full_sids) == orig_rows:
                sids = [full_sids[int(idx)] for idx in kept_indices]
            elif full_sids and len(full_sids) == processed_data.shape[0]:
                sids = full_sids
            if sids:
                save_dict["sample_ids"] = np.array(sids, dtype=str)
        except Exception:
            pass

    export_only_cols: List[str] = []
    if not row_identity_invalidated:
        try:
            export_only_cols = DataManager.get_export_only_columns(payload.dataset_id)
        except Exception:
            export_only_cols = []

    extra_cols = {}
    if not row_identity_invalidated:
        try:
            full_extra = DataManager.load_extra_columns(payload.dataset_id, expected_count=orig_rows) or {}
            if export_only_cols:
                missing_eo = [c for c in export_only_cols if c not in full_extra]
                if missing_eo:
                    _, eo_extra = DataManager.resolve_export_columns(
                        payload.dataset_id,
                        requested_extra_cols=missing_eo,
                        expected_count=orig_rows,
                    )
                    for col, vals in eo_extra.items():
                        if col not in full_extra:
                            full_extra[col] = vals
            extra_cols = _slice_extra_columns(
                full_extra, kept_indices, orig_rows, processed_data.shape[0], has_valid_indices
            )
            if extra_cols:
                save_dict["extra_columns_json"] = np.array(json.dumps(extra_cols))
        except Exception:
            pass

    if export_only_cols:
        save_dict["export_only_columns_json"] = np.array(json.dumps(export_only_cols))

    np.savez_compressed(str(dest_path), **save_dict)

    now = datetime.now(timezone.utc).isoformat()
    meta = {
        "original_dataset_id": payload.dataset_id,
        "parent_dataset_id": payload.dataset_id,
        "pipeline": steps,
        "shape": list(processed_data.shape),
        "extra_columns": list(extra_cols.keys()) if extra_cols else [],
        "export_only_columns": export_only_cols
    }

    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO datasets (
                id, project_id, name, file_path, file_format,
                row_count, col_count, has_header, label_col, created_at, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                new_id, project_id, new_name, str(dest_path), "npz",
                processed_data.shape[0], processed_data.shape[1], 0, record.get("label_col"),
                now, json.dumps(meta)
            )
        )
        conn.execute(
            "UPDATE projects SET active_dataset_id = ?, updated_at = ? WHERE id = ?",
            (new_id, now, project_id)
        )
        conn.commit()

    return {
        "new_dataset_id": new_id,
        "name": new_name,
        "row_count": processed_data.shape[0],
        "col_count": processed_data.shape[1]
    }


@router.post("/export")
def export_signal_dataset(payload: SignalExportRequest):
    """
    Exports signals with exact N sample points per row.
    Guarantees no extraneous index columns and verifies exact row/column dimensions.
    """
    try:
        data, labels, record = DataManager.load_dataset_arrays(payload.dataset_id)
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))

    # Apply pipeline if provided
    orig_rows = data.shape[0]
    kept_indices = np.arange(orig_rows, dtype=int)
    if payload.pipeline:
        steps = [s.model_dump() for s in payload.pipeline]
        data, kept_indices = run_pipeline_with_indices(data, steps)

    if payload.target_length is not None and payload.target_length > 0:
        data = to_fixed_length(data, payload.target_length)

    num_rows = data.shape[0]
    row_identity_invalidated = (
        kept_indices is not None
        and len(kept_indices) == 0
        and num_rows > 0
    )
    has_valid_indices = (
        kept_indices is not None
        and not row_identity_invalidated
        and len(kept_indices) == num_rows
        and (len(kept_indices) == 0 or int(np.max(kept_indices)) < orig_rows)
    )

    if labels is not None:
        if row_identity_invalidated:
            labels = None
        elif has_valid_indices and len(labels) == orig_rows:
            labels = labels[kept_indices]
        elif len(labels) != num_rows:
            labels = None

    sample_ids = None
    if payload.include_id:
        if row_identity_invalidated:
            sample_ids = [str(i) for i in range(num_rows)]
        else:
            try:
                full_sids = DataManager.load_sample_ids(payload.dataset_id, expected_count=orig_rows)
                if full_sids and has_valid_indices and len(full_sids) == orig_rows:
                    sample_ids = [full_sids[int(idx)] for idx in kept_indices]
                elif full_sids and len(full_sids) == num_rows:
                    sample_ids = full_sids
                else:
                    sample_ids = [str(i) for i in range(num_rows)]
            except Exception:
                sample_ids = [str(i) for i in range(num_rows)]

    export_only_cols: List[str] = []
    if not row_identity_invalidated:
        try:
            export_only_cols = DataManager.get_export_only_columns(payload.dataset_id)
        except Exception:
            export_only_cols = []
    req_extra_cols = [str(c).strip() for c in (payload.extra_columns or []) if str(c).strip()]
    merged_extra_cols = [] if row_identity_invalidated else list(dict.fromkeys(export_only_cols + req_extra_cols))

    extra_cols_dict = None
    if merged_extra_cols:
        try:
            full_extra = DataManager.load_extra_columns(
                payload.dataset_id,
                selected_columns=merged_extra_cols,
                expected_count=orig_rows
            )
            sliced = _slice_extra_columns(
                full_extra,
                kept_indices,
                orig_rows,
                num_rows,
                has_valid_indices,
                ordered_cols=merged_extra_cols,
            )
            extra_cols_dict = sliced or None
        except Exception:
            extra_cols_dict = None

    content_bytes, mime, verification = export_signals(
        signals=data,
        labels=labels,
        output_format=payload.output_format,
        target_length=payload.target_length,
        separate_labels=payload.separate_labels,
        include_id=payload.include_id,
        sample_ids=sample_ids,
        extra_columns_dict=extra_cols_dict
    )

    filename = f"signals_export_{payload.target_length or data.shape[1]}_{uuid.uuid4().hex[:6]}.{payload.output_format}"
    return Response(
        content=content_bytes,
        media_type=mime,
        headers={
            "Content-Disposition": f"attachment; filename={filename}",
            "X-Signal-Rows": str(verification["num_rows"]),
            "X-Signal-Cols": str(verification["num_cols"])
        }
    )


@router.post("/group_waveform_analysis")
def group_waveform_analysis(payload: Dict[str, Any]):
    """
    Computes faded waveforms and prominent average for a set of sample indices or label class.
    """
    dataset_id = payload.get("dataset_id")
    if not dataset_id:
        raise HTTPException(status_code=400, detail="dataset_id is required")

    try:
        data, labels, record = DataManager.load_dataset_arrays(dataset_id)
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))

    if data.ndim == 1:
        data = data.reshape(1, -1)

    num_samples, seq_len = data.shape
    sample_indices = payload.get("sample_indices")
    label_value = payload.get("label_value")

    if sample_indices is not None:
        indices = [int(i) for i in sample_indices if 0 <= int(i) < num_samples]
    elif label_value is not None and labels is not None:
        indices = [i for i, l in enumerate(labels) if str(l) == str(label_value)]
    else:
        indices = list(range(min(num_samples, 50)))

    if len(indices) == 0:
        raise HTTPException(status_code=400, detail="No matching samples found")

    group_signals = data[indices]
    clean_signals = np.nan_to_num(group_signals, nan=0.0, posinf=0.0, neginf=0.0)
    mean_wf = np.mean(clean_signals, axis=0)
    std_wf = np.std(clean_signals, axis=0)
    min_wf = np.min(clean_signals, axis=0)
    max_wf = np.max(clean_signals, axis=0)

    raw_max_points = payload.get("max_points")
    raw_max_wfs = payload.get("max_waveforms")
    try:
        max_points = max(1, min(int(raw_max_points if raw_max_points is not None else 1000), 50000))
        max_wfs = max(1, min(int(raw_max_wfs if raw_max_wfs is not None else 100), 500))
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid max_points or max_waveforms: {exc}")

    if seq_len > max_points:
        step = int(np.ceil(seq_len / max_points))
        x_axis = list(range(0, seq_len, step))
        mean_y = [float(v) if np.isfinite(v) else 0.0 for v in mean_wf[::step]]
        std_y = [float(v) if np.isfinite(v) else 0.0 for v in std_wf[::step]]
        min_y = [float(v) if np.isfinite(v) else 0.0 for v in min_wf[::step]]
        max_y = [float(v) if np.isfinite(v) else 0.0 for v in max_wf[::step]]
    else:
        step = 1
        x_axis = list(range(seq_len))
        mean_y = [float(v) if np.isfinite(v) else 0.0 for v in mean_wf]
        std_y = [float(v) if np.isfinite(v) else 0.0 for v in std_wf]
        min_y = [float(v) if np.isfinite(v) else 0.0 for v in min_wf]
        max_y = [float(v) if np.isfinite(v) else 0.0 for v in max_wf]

    if len(indices) > max_wfs:
        sub_indices = np.linspace(0, len(indices) - 1, max_wfs, dtype=int)
        sampled_signals = group_signals[sub_indices]
        sampled_indices = [indices[i] for i in sub_indices]
    else:
        sampled_signals = group_signals
        sampled_indices = indices

    rendered = []
    for s_idx, sig in zip(sampled_indices, sampled_signals):
        sig_down = sig[::step] if step > 1 else sig
        rendered.append({
            "sample_index": int(s_idx),
            "y": [float(v) if np.isfinite(v) else 0.0 for v in sig_down.tolist()]
        })

    return {
        "dataset_id": dataset_id,
        "sample_count": len(indices),
        "sequence_length": seq_len,
        "x": x_axis,
        "mean": [float(v) if np.isfinite(v) else 0.0 for v in mean_y],
        "std": [float(v) if np.isfinite(v) else 0.0 for v in std_y],
        "upper_std": [float(m + s) if np.isfinite(m + s) else 0.0 for m, s in zip(mean_y, std_y)],
        "lower_std": [float(m - s) if np.isfinite(m - s) else 0.0 for m, s in zip(mean_y, std_y)],
        "min": [float(v) if np.isfinite(v) else 0.0 for v in min_y],
        "max": [float(v) if np.isfinite(v) else 0.0 for v in max_y],
        "waveforms": rendered
    }


def _serialize_saved_pipeline_row(row: Any) -> Dict[str, Any]:
    d = dict(row)
    try:
        steps = json.loads(d.get("steps_json") or "[]")
        if not isinstance(steps, list):
            steps = []
    except Exception:
        steps = []
    return {
        "id": d["id"],
        "project_id": d["project_id"],
        "name": d["name"],
        "description": d.get("description") or "",
        "steps": steps,
        "step_count": len(steps),
        "created_at": d.get("created_at"),
        "updated_at": d.get("updated_at"),
    }


@router.get("/pipelines/{project_id}")
def list_saved_pipelines(project_id: str):
    """Lists all saved signal preprocessing pipelines for a project."""
    with get_db_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM signal_pipelines WHERE project_id = ? ORDER BY updated_at DESC",
            (project_id,),
        ).fetchall()
    return [_serialize_saved_pipeline_row(r) for r in rows]


@router.get("/pipelines/detail/{pipeline_id}")
def get_saved_pipeline(pipeline_id: str):
    """Returns a single saved preprocessing pipeline by ID."""
    with get_db_connection() as conn:
        row = conn.execute(
            "SELECT * FROM signal_pipelines WHERE id = ?",
            (pipeline_id,),
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail=f"Saved pipeline {pipeline_id} not found")
    return _serialize_saved_pipeline_row(row)


@router.post("/pipelines")
def save_signal_pipeline(payload: SavedPipelineRequest):
    """Creates or updates a saved preprocessing pipeline preset for a project."""
    clean_name = (payload.name or "").strip()
    if not clean_name:
        raise HTTPException(status_code=400, detail="Pipeline name is required")

    steps_list = [s.model_dump() for s in payload.steps]
    steps_json = json.dumps(steps_list)
    now = datetime.now(timezone.utc).isoformat()

    with get_db_connection() as conn:
        proj = conn.execute("SELECT id FROM projects WHERE id = ?", (payload.project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail=f"Project {payload.project_id} not found")

        existing = None
        if payload.pipeline_id:
            existing = conn.execute(
                "SELECT * FROM signal_pipelines WHERE id = ? AND project_id = ?",
                (payload.pipeline_id, payload.project_id),
            ).fetchone()
        if existing is None:
            existing = conn.execute(
                "SELECT * FROM signal_pipelines WHERE project_id = ? AND lower(name) = lower(?)",
                (payload.project_id, clean_name),
            ).fetchone()

        if existing is not None:
            pid = existing["id"]
            conn.execute(
                """
                UPDATE signal_pipelines
                SET name = ?, description = ?, steps_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (clean_name, payload.description or "", steps_json, now, pid),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM signal_pipelines WHERE id = ?", (pid,)).fetchone()
            return _serialize_saved_pipeline_row(row)

        pid = str(uuid.uuid4())
        conn.execute(
            """
            INSERT INTO signal_pipelines (id, project_id, name, description, steps_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (pid, payload.project_id, clean_name, payload.description or "", steps_json, now, now),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM signal_pipelines WHERE id = ?", (pid,)).fetchone()
        return _serialize_saved_pipeline_row(row)


@router.delete("/pipelines/{pipeline_id}")
def delete_saved_pipeline(pipeline_id: str):
    """Deletes a saved preprocessing pipeline."""
    with get_db_connection() as conn:
        cur = conn.execute("DELETE FROM signal_pipelines WHERE id = ?", (pipeline_id,))
        conn.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail=f"Saved pipeline {pipeline_id} not found")
    return {"status": "deleted", "pipeline_id": pipeline_id}
