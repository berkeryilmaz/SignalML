"""
Shared helpers, exception translation, DB readiness, safety guards,
and ToolAnnotations presets for the SignalML MCP Server.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple, Union

import anyio
from fastapi import HTTPException
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from app.core import config as app_config
from app.core.database import ensure_default_project, init_database
from app.core.responses import sanitize_for_json
from app.core.security import SecurityError
from app.services.data_manager import DatasetNotFoundError
from app.services.feature_extraction import FeatureExtractionError
from app.services.keras_model_builder import KerasGraphError
from app.services.node_engine import NodeValidationError


# ToolAnnotations presets for consistent MCP client UX / safety hints
READ_ONLY_ANNOTATIONS = ToolAnnotations(
    readOnlyHint=True,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=False,
)

CREATE_ANNOTATIONS = ToolAnnotations(
    readOnlyHint=False,
    destructiveHint=False,
    idempotentHint=False,
    openWorldHint=False,
)

UPDATE_ANNOTATIONS = ToolAnnotations(
    readOnlyHint=False,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=False,
)

DESTRUCTIVE_ANNOTATIONS = ToolAnnotations(
    readOnlyHint=False,
    destructiveHint=True,
    idempotentHint=True,
    openWorldHint=False,
)

_INITIALIZED_DB_PATH: Optional[str] = None


def is_read_only_mode() -> bool:
    """Returns True when SIGNALML_MCP_READ_ONLY enables read-only MCP mode."""
    return os.getenv("SIGNALML_MCP_READ_ONLY", "").strip().lower() in ("1", "true", "yes", "on")


def ensure_db_ready() -> None:
    """
    Ensures SQLite tables and the default project exist for the current SQLITE_DB_PATH.
    Re-initializes automatically if SQLITE_DB_PATH changed (e.g. during isolated tests).
    """
    global _INITIALIZED_DB_PATH
    current_db = str(app_config.SQLITE_DB_PATH)
    if _INITIALIZED_DB_PATH != current_db or not app_config.SQLITE_DB_PATH.exists():
        init_database()
        ensure_default_project()
        _INITIALIZED_DB_PATH = current_db


def register_tool(
    mcp: FastMCP,
    fn: Callable[..., Any],
    *,
    name: Optional[str] = None,
    description: Optional[str] = None,
    annotations: Optional[ToolAnnotations] = None,
    mutating: bool = False,
) -> Optional[Callable[..., Any]]:
    """
    Registers a tool on FastMCP unless mutating=True and read-only mode is active.
    """
    if mutating and is_read_only_mode():
        return None
    return mcp.tool(
        name=name,
        description=description,
        annotations=annotations,
    )(fn)


def sanitize_result(data: Any) -> Any:
    """Sanitizes NaN, +/-Inf, NumPy scalars/arrays, Paths, and UUIDs for JSON compliance."""
    return sanitize_for_json(data, nan_value=None)


def translate_exception(exc: Exception) -> Exception:
    """Converts internal SignalML / FastAPI exceptions into concise ValueError/RuntimeError."""
    if isinstance(exc, HTTPException):
        detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
        return ValueError(f"[{exc.status_code}] {detail}")
    if isinstance(
        exc,
        (
            SecurityError,
            KerasGraphError,
            FeatureExtractionError,
            NodeValidationError,
            DatasetNotFoundError,
            FileNotFoundError,
            ValueError,
        ),
    ):
        return ValueError(str(exc))
    return RuntimeError(str(exc))


async def run_sync(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """
    Ensures database readiness, runs blocking service/DB work in a worker thread,
    translates exceptions cleanly, and returns JSON-safe results.
    """
    ensure_db_ready()
    try:
        result = await anyio.to_thread.run_sync(lambda: fn(*args, **kwargs))
        return sanitize_result(result)
    except Exception as exc:
        raise translate_exception(exc) from exc


def sanitize_export_filename(filename: Optional[str], default_filename: str) -> str:
    """Sanitizes an export filename, rejecting path separators and traversal tokens."""
    candidate = (filename or "").strip()
    if not candidate:
        candidate = default_filename
    if "/" in candidate or "\\" in candidate or ".." in candidate:
        raise ValueError(f"Invalid export filename '{candidate}': path separators or '..' are not allowed.")
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", candidate).strip("._")
    if not clean:
        clean = default_filename
    return clean


def save_export_artifact(
    content: Union[bytes, str],
    default_filename: str,
    custom_filename: Optional[str] = None,
    preview_rows: int = 10,
) -> Dict[str, Any]:
    """
    Writes an exported artifact safely into EXPORTS_DIR and returns file metadata
    plus an optional bounded text preview.
    """
    app_config.EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_export_filename(custom_filename, default_filename)
    target_path = (app_config.EXPORTS_DIR / safe_name).resolve()
    exports_root = app_config.EXPORTS_DIR.resolve()
    try:
        target_path.relative_to(exports_root)
    except ValueError as exc:
        raise ValueError("Access denied: export path escapes EXPORTS_DIR.") from exc

    if isinstance(content, str):
        raw_bytes = content.encode("utf-8")
        text_content: Optional[str] = content
    else:
        raw_bytes = content
        text_content = None
        if safe_name.lower().endswith((".csv", ".txt", ".tsv", ".json", ".py")):
            try:
                text_content = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                text_content = None

    target_path.write_bytes(raw_bytes)

    result: Dict[str, Any] = {
        "filename": safe_name,
        "file_path": str(target_path),
        "download_url": f"/api/exports/download/{safe_name}",
        "size_bytes": len(raw_bytes),
    }
    if text_content is not None and preview_rows > 0:
        lines = text_content.splitlines()
        result["total_lines"] = len(lines)
        result["preview_lines"] = lines[:preview_rows]
        result["preview_truncated"] = len(lines) > preview_rows
    return result


def resolve_safe_input_path(file_path: str) -> Path:
    """
    Resolves an input file path safely within DATA_DIR, STORAGE_DIR, or EXPORTS_DIR.
    Supports:
    - Relative paths inside DATA_DIR (e.g. 'sample_ecg_signals.csv' or 'subdir/file.csv')
    - Relative paths inside STORAGE_DIR (e.g. 'temp/<proj>/file.csv')
    - Absolute paths that resolve inside DATA_DIR, STORAGE_DIR, or EXPORTS_DIR
    """
    raw = (file_path or "").strip()
    if not raw:
        raise ValueError("file_path must not be empty.")

    allowed_roots = [
        app_config.DATA_DIR.resolve(),
        app_config.STORAGE_DIR.resolve(),
        app_config.EXPORTS_DIR.resolve(),
    ]

    candidate = Path(raw)
    if candidate.is_absolute():
        resolved = candidate.resolve()
        for root in allowed_roots:
            try:
                resolved.relative_to(root)
                if resolved.exists():
                    return resolved
            except ValueError:
                continue
        # Fallback for container/host path mapping (e.g. /app/storage/... -> STORAGE_DIR/...)
        mapped = app_config.resolve_storage_path(raw)
        if mapped is not None:
            mapped_resolved = mapped.resolve()
            for root in allowed_roots:
                try:
                    mapped_resolved.relative_to(root)
                    if mapped_resolved.exists():
                        return mapped_resolved
                except ValueError:
                    continue
        if any(
            _is_within(resolved, root) for root in allowed_roots
        ):
            raise FileNotFoundError(f"File not found: {raw}")
        raise SecurityError(f"Access denied: path '{file_path}' is outside allowed DATA_DIR/STORAGE_DIR.")

    # Relative path: check DATA_DIR, STORAGE_DIR, EXPORTS_DIR in priority order
    if ".." in Path(raw).parts:
        raise SecurityError(f"Access denied: path traversal attempt detected for '{file_path}'")

    for root in allowed_roots:
        rel_candidate = (root / raw).resolve()
        if _is_within(rel_candidate, root) and rel_candidate.exists():
            return rel_candidate

    raise FileNotFoundError(f"File not found under DATA_DIR or STORAGE_DIR: {file_path}")


def _is_within(target: Path, root: Path) -> bool:
    try:
        target.relative_to(root)
        return True
    except ValueError:
        return False


def unwrap_response_data(resp: Any) -> Any:
    """Extracts Python dict/list if a router helper returned a Starlette/SafeJSONResponse."""
    import json

    if hasattr(resp, "body") and isinstance(getattr(resp, "body", None), (bytes, bytearray)):
        return json.loads(resp.body.decode("utf-8"))
    return resp


SIGNAL_PIPELINE_OPERATIONS: Dict[str, Any] = {
    "description": "Supported operations for SignalML sequential signal processing pipelines (signal_processing.run_pipeline).",
    "step_format": {"name": "<operation_name>", "params": {"<param_name>": "<value>"}},
    "operations": [
        {
            "name": "to_fixed_length",
            "aliases": ["fixed_length"],
            "category": "length_standardization",
            "description": "Pad or truncate every waveform to an exact target length.",
            "params": {
                "target_length": {"type": "int", "default": 256, "description": "Output sample count"},
                "pad_mode": {"type": "str", "default": "constant", "enum": ["constant", "edge", "mean", "reflect"]},
                "pad_value": {"type": "float", "default": 0.0},
                "truncate_pos": {"type": "str", "default": "end", "enum": ["end", "start", "center"]},
            },
        },
        {
            "name": "first_n",
            "aliases": [],
            "category": "length_standardization",
            "description": "Keep the first N samples of each waveform.",
            "params": {"n": {"type": "int", "default": 100}},
        },
        {
            "name": "last_n",
            "aliases": [],
            "category": "length_standardization",
            "description": "Keep the last N samples of each waveform.",
            "params": {"n": {"type": "int", "default": 100}},
        },
        {
            "name": "pad",
            "aliases": [],
            "category": "length_standardization",
            "description": "Pad shorter signals to target_length.",
            "params": {
                "target_length": {"type": "int", "default": 256},
                "mode": {"type": "str", "default": "constant"},
                "constant_values": {"type": "float", "default": 0.0},
            },
        },
        {
            "name": "truncate",
            "aliases": [],
            "category": "length_standardization",
            "description": "Truncate longer signals to target_length.",
            "params": {
                "target_length": {"type": "int", "default": 256},
                "position": {"type": "str", "default": "end", "enum": ["end", "start", "center"]},
            },
        },
        {
            "name": "slice",
            "aliases": [],
            "category": "length_standardization",
            "description": "Slice signals from start to stop with stride.",
            "params": {
                "start": {"type": "int", "default": 0},
                "stop": {"type": "int|null", "default": None},
                "stride": {"type": "int", "default": 1},
            },
        },
        {
            "name": "align_starts",
            "aliases": [],
            "category": "alignment_windowing",
            "description": "Shift waveforms so threshold crossings align at index 0.",
            "params": {"threshold_ratio": {"type": "float", "default": 0.1}},
        },
        {
            "name": "align_ends",
            "aliases": [],
            "category": "alignment_windowing",
            "description": "Right-align waveforms based on last threshold crossing.",
            "params": {"threshold_ratio": {"type": "float", "default": 0.1}},
        },
        {
            "name": "peak_window",
            "aliases": [],
            "category": "alignment_windowing",
            "description": "Extract a symmetric window centered around the signal peak.",
            "params": {
                "window_size": {"type": "int", "default": 100},
                "mode": {"type": "str", "default": "max_abs", "enum": ["max_abs", "max", "min"]},
            },
        },
        {
            "name": "peak_asymmetric_window",
            "aliases": [],
            "category": "alignment_windowing",
            "description": "Extract an asymmetric window [peak - left_m, peak + right_k] around the peak.",
            "params": {
                "left_m": {"type": "int", "default": 50},
                "right_k": {"type": "int", "default": 150},
                "mode": {"type": "str", "default": "max_abs", "enum": ["max_abs", "max", "min"]},
            },
        },
        {
            "name": "transpose",
            "aliases": ["transpose_signals", "t"],
            "category": "matrix_shape",
            "description": "Transpose the 2D signal/feature matrix, swapping rows and columns: (N, D) -> (D, N).",
            "params": {},
        },
        {
            "name": "normalize_zscore",
            "aliases": ["zscore"],
            "category": "normalization_scaling",
            "description": "Zero-mean unit-variance standardization along row (per-waveform), column (per-feature), or global dataset.",
            "params": {
                "scope": {"type": "str", "default": "row", "enum": ["row", "column", "global"]},
                "eps": {"type": "float", "default": 1e-8},
                "per_signal": {"type": "bool", "default": True},
            },
        },
        {
            "name": "normalize_minmax",
            "aliases": ["minmax"],
            "category": "normalization_scaling",
            "description": "Rescale values into [min, max] range along row (per-waveform), column (per-feature), or global dataset.",
            "params": {
                "min": {"type": "float", "default": 0.0},
                "max": {"type": "float", "default": 1.0},
                "scope": {"type": "str", "default": "row", "enum": ["row", "column", "global"]},
                "per_signal": {"type": "bool", "default": True},
            },
        },
        {
            "name": "normalize_l1",
            "aliases": ["l1", "l1_norm", "l1_normalize"],
            "category": "normalization_scaling",
            "description": "L1 normalization (unit Manhattan norm) along row (per-waveform), column (per-feature), or global dataset.",
            "params": {
                "scope": {"type": "str", "default": "row", "enum": ["row", "column", "global"]},
                "eps": {"type": "float", "default": 1e-8},
                "per_signal": {"type": "bool", "default": True},
            },
        },
        {
            "name": "normalize_l2",
            "aliases": ["l2", "l2_norm", "l2_normalize"],
            "category": "normalization_scaling",
            "description": "L2 normalization (unit Euclidean norm) along row (per-waveform), column (per-feature), or global dataset.",
            "params": {
                "scope": {"type": "str", "default": "row", "enum": ["row", "column", "global"]},
                "eps": {"type": "float", "default": 1e-8},
                "per_signal": {"type": "bool", "default": True},
            },
        },
        {
            "name": "scale_min",
            "aliases": ["min_scaler"],
            "category": "normalization_scaling",
            "description": "Scale values relative to minimum value along row, column, or global dataset.",
            "params": {
                "mode": {"type": "str", "default": "divide_abs_min", "enum": ["divide_abs_min", "divide_min", "subtract_min"]},
                "scope": {"type": "str", "default": "row", "enum": ["row", "column", "global"]},
                "per_signal": {"type": "bool", "default": True},
                "eps": {"type": "float", "default": 1e-8},
            },
        },
        {
            "name": "scale_max",
            "aliases": ["max_scaler"],
            "category": "normalization_scaling",
            "description": "Scale values relative to maximum value along row, column, or global dataset.",
            "params": {
                "mode": {"type": "str", "default": "divide_max", "enum": ["divide_max", "divide_max_abs", "max_abs"]},
                "scope": {"type": "str", "default": "row", "enum": ["row", "column", "global"]},
                "per_signal": {"type": "bool", "default": True},
                "eps": {"type": "float", "default": 1e-8},
            },
        },
        {
            "name": "subtract_median",
            "aliases": ["baseline_median", "median_baseline"],
            "category": "baseline_polarity",
            "description": "Subtract signal median baseline.",
            "params": {"per_signal": {"type": "bool", "default": True}},
        },
        {
            "name": "subtract_mean",
            "aliases": ["baseline_mean", "mean_baseline", "dc_offset"],
            "category": "baseline_polarity",
            "description": "Subtract signal mean (DC offset).",
            "params": {"per_signal": {"type": "bool", "default": True}},
        },
        {
            "name": "subtract_mode",
            "aliases": ["baseline_mode", "mode_baseline"],
            "category": "baseline_polarity",
            "description": "Subtract histogram mode baseline.",
            "params": {
                "bins": {"type": "int", "default": 100},
                "per_signal": {"type": "bool", "default": True},
            },
        },
        {
            "name": "subtract_gaussian_peak",
            "aliases": ["gaussian_baseline", "baseline_gaussian", "histogram_gaussian_baseline"],
            "category": "baseline_polarity",
            "description": "Fit Gaussian around histogram peak and subtract fitted baseline.",
            "params": {
                "bins": {"type": "int", "default": 100},
                "fit_window_bins": {"type": "int", "default": 5},
                "per_signal": {"type": "bool", "default": True},
            },
        },
        {
            "name": "subtract_first_n_median",
            "aliases": ["first_n_median", "baseline_first_n_median", "pretrigger_median"],
            "category": "baseline_polarity",
            "description": "Subtract median of the first N pre-trigger samples.",
            "params": {"n": {"type": "int", "default": 50}, "per_signal": {"type": "bool", "default": True}},
        },
        {
            "name": "subtract_first_n_mean",
            "aliases": ["first_n_mean", "baseline_first_n_mean", "pretrigger_mean"],
            "category": "baseline_polarity",
            "description": "Subtract mean of the first N pre-trigger samples.",
            "params": {"n": {"type": "int", "default": 50}, "per_signal": {"type": "bool", "default": True}},
        },
        {
            "name": "subtract_last_n_median",
            "aliases": ["last_n_median", "baseline_last_n_median", "subtract_last_n_baseline", "tail_baseline"],
            "category": "baseline_polarity",
            "description": "Subtract median/mean of the last N tail samples.",
            "params": {
                "n": {"type": "int", "default": 50},
                "stat": {"type": "str", "default": "median", "enum": ["median", "mean"]},
                "per_signal": {"type": "bool", "default": True},
            },
        },
        {
            "name": "subtract_linear_baseline",
            "aliases": ["linear_baseline", "baseline_linear", "linear_detrend", "detrend_linear"],
            "category": "baseline_polarity",
            "description": "Subtract linear baseline fitted from edge anchors or OLS.",
            "params": {
                "mode": {"type": "str", "default": "edge", "enum": ["edge", "ols"]},
                "n_edge": {"type": "int", "default": 50},
                "stat": {"type": "str", "default": "median", "enum": ["median", "mean"]},
            },
        },
        {
            "name": "subtract_polynomial_baseline",
            "aliases": ["polynomial_baseline", "baseline_polynomial", "poly_baseline"],
            "category": "baseline_polarity",
            "description": "Fit and subtract polynomial baseline while excluding high-amplitude peaks.",
            "params": {
                "degree": {"type": "int", "default": 2},
                "exclude_peak_sigma": {"type": "float", "default": 2.0},
            },
        },
        {
            "name": "subtract_rolling_baseline",
            "aliases": ["rolling_baseline", "baseline_rolling", "moving_median_baseline"],
            "category": "baseline_polarity",
            "description": "Subtract rolling median, mean, or morphological opening baseline.",
            "params": {
                "window_size": {"type": "int", "default": 101},
                "method": {"type": "str", "default": "median", "enum": ["median", "mean", "min_opening"]},
            },
        },
        {
            "name": "savgol_filter",
            "aliases": ["savgol", "savitzky_golay", "savgol_smooth"],
            "category": "filtering",
            "description": "Apply 1D Savitzky-Golay polynomial smoothing or derivative filter per waveform.",
            "params": {
                "window_length": {"type": "int", "default": 11},
                "polyorder": {"type": "int", "default": 3},
                "deriv": {"type": "int", "default": 0},
                "mode": {"type": "str", "default": "interp", "enum": ["interp", "mirror", "nearest", "constant", "wrap"]},
            },
        },
        {
            "name": "moving_average",
            "aliases": ["moving_mean", "moving_avg", "smooth_moving_average", "smooth_mean"],
            "category": "filtering",
            "description": "Apply 1D moving average (boxcar mean) smoothing filter per waveform.",
            "params": {
                "window_size": {"type": "int", "default": 11},
                "mode": {"type": "str", "default": "nearest", "enum": ["nearest", "reflect", "mirror", "constant", "wrap"]},
            },
        },
        {
            "name": "moving_median",
            "aliases": ["median_filter", "smooth_moving_median", "smooth_median"],
            "category": "filtering",
            "description": "Apply 1D moving median smoothing filter per waveform (robust to spikes and impulse noise).",
            "params": {
                "window_size": {"type": "int", "default": 11},
                "mode": {"type": "str", "default": "nearest", "enum": ["nearest", "reflect", "mirror", "constant", "wrap"]},
            },
        },
        {
            "name": "gaussian_filter",
            "aliases": ["gaussian_smooth", "smooth_gaussian"],
            "category": "filtering",
            "description": "Apply 1D Gaussian smoothing filter per waveform.",
            "params": {
                "sigma": {"type": "float", "default": 2.0},
                "truncate": {"type": "float", "default": 4.0},
                "mode": {"type": "str", "default": "nearest", "enum": ["nearest", "reflect", "mirror", "constant", "wrap"]},
            },
        },
        {
            "name": "reverse",
            "aliases": ["reverse_signal", "reverse_signals", "invert"],
            "category": "baseline_polarity",
            "description": "Invert polarity (-x), reverse time axis, or both.",
            "params": {"mode": {"type": "str", "default": "polarity", "enum": ["polarity", "time", "both"]}},
        },
        {
            "name": "handle_missing",
            "aliases": [],
            "category": "cleaning",
            "description": "Handle NaN/Inf values via interpolation, fill value, mean, or row drop.",
            "params": {
                "strategy": {"type": "str", "default": "interpolate", "enum": ["interpolate", "fill_value", "fill_mean", "drop"]},
                "fill_value": {"type": "float", "default": 0.0},
            },
        },
        {
            "name": "round_precision",
            "aliases": ["precision", "round", "round_decimals", "quantize_precision"],
            "category": "cleaning",
            "description": "Round or quantize signal values to a specified number of decimal places or significant figures.",
            "params": {
                "decimals": {"type": "int", "default": 4},
                "mode": {"type": "str", "default": "round", "enum": ["round", "floor", "ceil", "trunc", "significant"]},
            },
        },
    ],
}
