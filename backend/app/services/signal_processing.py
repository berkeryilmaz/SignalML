import io
import re
from typing import List, Dict, Any, Optional, Tuple, Union
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d, binary_dilation, median_filter, grey_opening, gaussian_filter1d
from scipy.signal import detrend as scipy_detrend, savgol_filter as scipy_savgol_filter


def ensure_2d_array(signals: Union[np.ndarray, List[List[float]], List[float]]) -> np.ndarray:
    """Ensures input is a 2D float32 numpy array of shape (num_samples, seq_len)."""
    arr = np.asarray(signals, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    elif arr.ndim > 2:
        arr = arr.reshape(arr.shape[0], -1)
    return arr


def first_n(signals: np.ndarray, n: int) -> np.ndarray:
    """Selects the first n samples along the sequence length."""
    arr = ensure_2d_array(signals)
    n = max(1, min(n, arr.shape[1]))
    return arr[:, :n]


def last_n(signals: np.ndarray, n: int) -> np.ndarray:
    """Selects the last n samples along the sequence length."""
    arr = ensure_2d_array(signals)
    n = max(1, min(n, arr.shape[1]))
    return arr[:, -n:]


def pad_signals(
    signals: np.ndarray,
    target_length: int,
    mode: str = "constant",
    constant_values: float = 0.0
) -> np.ndarray:
    """
    Pads signals to target_length.
    Supports mode: 'constant', 'edge', 'reflect'.
    """
    arr = ensure_2d_array(signals)
    num_samples, current_length = arr.shape
    if current_length >= target_length:
        return arr

    pad_width = target_length - current_length
    if mode == "constant":
        return np.pad(arr, ((0, 0), (0, pad_width)), mode="constant", constant_values=constant_values)
    elif mode in ("edge", "reflect"):
        return np.pad(arr, ((0, 0), (0, pad_width)), mode=mode)
    else:
        return np.pad(arr, ((0, 0), (0, pad_width)), mode="constant", constant_values=constant_values)


def truncate_signals(
    signals: np.ndarray,
    target_length: int,
    position: str = "end"
) -> np.ndarray:
    """
    Truncates signals to target_length.
    position can be: 'end' (keep start), 'start' (keep end), or 'center'.
    """
    arr = ensure_2d_array(signals)
    num_samples, current_length = arr.shape
    if current_length <= target_length:
        return arr

    diff = current_length - target_length
    if position == "end":
        return arr[:, :target_length]
    elif position == "start":
        return arr[:, diff:]
    elif position == "center":
        start_idx = diff // 2
        return arr[:, start_idx : start_idx + target_length]
    else:
        return arr[:, :target_length]


def to_fixed_length(
    signals: np.ndarray,
    target_length: int,
    pad_mode: str = "constant",
    pad_value: float = 0.0,
    truncate_pos: str = "end"
) -> np.ndarray:
    """Brings all signals to exact length target_length by either truncating or padding."""
    arr = ensure_2d_array(signals)
    current_length = arr.shape[1]
    if current_length == target_length:
        return arr
    elif current_length > target_length:
        return truncate_signals(arr, target_length, position=truncate_pos)
    else:
        return pad_signals(arr, target_length, mode=pad_mode, constant_values=pad_value)


def align_starts(signals: np.ndarray, threshold_ratio: float = 0.1) -> np.ndarray:
    """
    Aligns signal onsets: for each signal, finds the first sample where absolute amplitude
    exceeds threshold_ratio * max_abs, and shifts the signal so onset starts at index 0.
    """
    arr = ensure_2d_array(signals)
    num_samples, seq_len = arr.shape
    aligned = np.zeros_like(arr)
    ratio = float(threshold_ratio) if np.isfinite(threshold_ratio) else 0.1
    finite_arr = np.nan_to_num(arr, copy=True, nan=0.0, posinf=0.0, neginf=0.0)

    for i in range(num_samples):
        sig = arr[i]
        sig_det = finite_arr[i]
        max_val = float(np.max(np.abs(sig_det))) if seq_len > 0 else 0.0
        if max_val == 0.0:
            aligned[i] = sig
            continue

        threshold = ratio * max_val
        indices = np.where(np.abs(sig_det) >= threshold)[0]
        if len(indices) == 0:
            aligned[i] = sig
        else:
            first_idx = int(indices[0])
            shifted = sig[first_idx:]
            aligned[i, :len(shifted)] = shifted

    return aligned


def align_ends(signals: np.ndarray, threshold_ratio: float = 0.1) -> np.ndarray:
    """
    Aligns signal offsets: finds last sample exceeding threshold and shifts so offset is at the end.
    """
    arr = ensure_2d_array(signals)
    num_samples, seq_len = arr.shape
    aligned = np.zeros_like(arr)
    ratio = float(threshold_ratio) if np.isfinite(threshold_ratio) else 0.1
    finite_arr = np.nan_to_num(arr, copy=True, nan=0.0, posinf=0.0, neginf=0.0)

    for i in range(num_samples):
        sig = arr[i]
        sig_det = finite_arr[i]
        max_val = float(np.max(np.abs(sig_det))) if seq_len > 0 else 0.0
        if max_val == 0.0:
            aligned[i] = sig
            continue

        threshold = ratio * max_val
        indices = np.where(np.abs(sig_det) >= threshold)[0]
        if len(indices) == 0:
            aligned[i] = sig
        else:
            last_idx = int(indices[-1])
            trimmed = sig[:last_idx + 1]
            aligned[i, -len(trimmed):] = trimmed

    return aligned


def peak_asymmetric_window(
    signals: np.ndarray,
    left_m: int,
    right_k: int,
    mode: str = "max_abs"
) -> np.ndarray:
    """
    Extracts an asymmetric window [peak - left_m : peak + right_k + 1] around the peak.
    If the window extends outside signal boundaries, it is zero-padded.
    The resulting signal length is exactly left_m + right_k + 1.
    """
    left_m = max(0, int(left_m))
    right_k = max(0, int(right_k))
    arr = ensure_2d_array(signals)
    num_samples, seq_len = arr.shape
    window_length = left_m + right_k + 1
    result = np.zeros((num_samples, window_length), dtype=np.float32)
    if seq_len == 0:
        return result

    finite_arr = np.nan_to_num(arr, copy=True, nan=0.0, posinf=0.0, neginf=0.0)

    for i in range(num_samples):
        sig = arr[i]
        sig_det = finite_arr[i]
        if mode == "max_abs":
            peak_idx = int(np.argmax(np.abs(sig_det)))
        else:
            peak_idx = int(np.argmax(sig_det))

        start_idx = peak_idx - left_m
        end_idx = peak_idx + right_k + 1

        # Calculate overlap with original signal
        src_start = max(0, start_idx)
        src_end = min(seq_len, end_idx)

        dest_start = src_start - start_idx
        dest_end = dest_start + (src_end - src_start)

        result[i, dest_start:dest_end] = sig[src_start:src_end]

    return result


def peak_window(
    signals: np.ndarray,
    window_size: int,
    mode: str = "max_abs"
) -> np.ndarray:
    """Symmetric peak window around the maximum or max_abs peak."""
    half = window_size // 2
    left_m = half
    right_k = window_size - 1 - half
    return peak_asymmetric_window(signals, left_m, right_k, mode=mode)


def slice_signals(
    signals: np.ndarray,
    start: int = 0,
    stop: Optional[int] = None,
    stride: int = 1
) -> np.ndarray:
    """Slices signals with start, stop, and stride."""
    arr = ensure_2d_array(signals)
    stride = max(1, stride)
    return arr[:, start:stop:stride]


def _resolve_scope(scope: Optional[Union[str, int]] = None, per_signal: bool = True) -> str:
    """
    Resolves normalization/scaling scope into one of:
    - 'row': per-waveform / per-sample along axis=1
    - 'column': per-feature / per-column along axis=0
    - 'global': entire 2D matrix as a single distribution
    When `scope` is None or empty, falls back to legacy `per_signal` boolean.
    """
    if scope is not None:
        if isinstance(scope, int) and not isinstance(scope, bool):
            if scope == 0:
                return "column"
            if scope == 1:
                return "row"
            raise ValueError(f"Unsupported normalization scope/axis: {scope}")
        raw = str(scope).strip().lower()
        if raw:
            if raw in ("row", "rows", "per_row", "signal", "per_signal", "waveform", "per_waveform", "sample", "samples", "per_sample", "axis1", "1"):
                return "row"
            if raw in ("column", "columns", "col", "cols", "per_column", "per_col", "feature", "features", "per_feature", "axis0", "0"):
                return "column"
            if raw in ("global", "all", "dataset", "matrix", "none"):
                return "global"
            raise ValueError(f"Unsupported normalization scope: {scope}")
    return "row" if per_signal else "global"


def transpose_signals(signals: np.ndarray) -> np.ndarray:
    """Transposes a 2D signal/feature matrix from shape (N, D) to (D, N)."""
    arr = ensure_2d_array(signals)
    return np.ascontiguousarray(arr.T, dtype=np.float32)


def normalize_minmax(
    signals: np.ndarray,
    feature_range: Tuple[float, float] = (0.0, 1.0),
    per_signal: bool = True,
    scope: Optional[Union[str, int]] = None
) -> np.ndarray:
    """Applies min-max scaling to feature_range along row (axis=1), column (axis=0), or global."""
    arr = np.nan_to_num(ensure_2d_array(signals), copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    low, high = feature_range
    span = high - low
    resolved = _resolve_scope(scope=scope, per_signal=per_signal)

    if resolved == "row":
        mins = np.min(arr, axis=1, keepdims=True)
        maxs = np.max(arr, axis=1, keepdims=True)
        diff = maxs - mins
        diff[diff == 0] = 1.0
        return (low + (arr - mins) / diff * span).astype(np.float32)
    elif resolved == "column":
        mins = np.min(arr, axis=0, keepdims=True)
        maxs = np.max(arr, axis=0, keepdims=True)
        diff = maxs - mins
        diff[diff == 0] = 1.0
        return (low + (arr - mins) / diff * span).astype(np.float32)
    else:
        min_val = np.min(arr)
        max_val = np.max(arr)
        diff = max_val - min_val
        if diff == 0:
            diff = 1.0
        return (low + (arr - min_val) / diff * span).astype(np.float32)


def normalize_zscore(
    signals: np.ndarray,
    eps: float = 1e-8,
    per_signal: bool = True,
    scope: Optional[Union[str, int]] = None
) -> np.ndarray:
    """Applies Z-score standardization (mean=0, std=1) along row (axis=1), column (axis=0), or global."""
    arr = np.nan_to_num(ensure_2d_array(signals), copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    resolved = _resolve_scope(scope=scope, per_signal=per_signal)

    if resolved == "row":
        means = np.mean(arr, axis=1, keepdims=True)
        stds = np.std(arr, axis=1, keepdims=True)
        stds[stds < eps] = 1.0
        return ((arr - means) / stds).astype(np.float32)
    elif resolved == "column":
        means = np.mean(arr, axis=0, keepdims=True)
        stds = np.std(arr, axis=0, keepdims=True)
        stds[stds < eps] = 1.0
        return ((arr - means) / stds).astype(np.float32)
    else:
        mean_val = np.mean(arr)
        std_val = np.std(arr)
        if std_val < eps:
            std_val = 1.0
        return ((arr - mean_val) / std_val).astype(np.float32)


def normalize_l1(
    signals: np.ndarray,
    eps: float = 1e-8,
    per_signal: bool = True,
    scope: Optional[Union[str, int]] = None
) -> np.ndarray:
    """Applies L1 normalization (unit Manhattan norm) along row (axis=1), column (axis=0), or global."""
    arr = np.nan_to_num(ensure_2d_array(signals), copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    resolved = _resolve_scope(scope=scope, per_signal=per_signal)

    if resolved == "row":
        norms = np.sum(np.abs(arr), axis=1, keepdims=True)
        denom = np.where(norms < eps, 1.0, norms)
        return (arr / denom).astype(np.float32)
    elif resolved == "column":
        norms = np.sum(np.abs(arr), axis=0, keepdims=True)
        denom = np.where(norms < eps, 1.0, norms)
        return (arr / denom).astype(np.float32)
    else:
        norm_val = float(np.sum(np.abs(arr)))
        denom = norm_val if norm_val >= eps else 1.0
        return (arr / denom).astype(np.float32)


def normalize_l2(
    signals: np.ndarray,
    eps: float = 1e-8,
    per_signal: bool = True,
    scope: Optional[Union[str, int]] = None
) -> np.ndarray:
    """Applies L2 normalization (unit Euclidean norm) along row (axis=1), column (axis=0), or global."""
    arr = np.nan_to_num(ensure_2d_array(signals), copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    resolved = _resolve_scope(scope=scope, per_signal=per_signal)

    if resolved == "row":
        norms = np.sqrt(np.sum(arr ** 2, axis=1, keepdims=True))
        denom = np.where(norms < eps, 1.0, norms)
        return (arr / denom).astype(np.float32)
    elif resolved == "column":
        norms = np.sqrt(np.sum(arr ** 2, axis=0, keepdims=True))
        denom = np.where(norms < eps, 1.0, norms)
        return (arr / denom).astype(np.float32)
    else:
        norm_val = float(np.sqrt(np.sum(arr ** 2)))
        denom = norm_val if norm_val >= eps else 1.0
        return (arr / denom).astype(np.float32)


def subtract_median(
    signals: np.ndarray,
    per_signal: bool = True
) -> np.ndarray:
    """Subtracts the median value from each signal (or across dataset) to shift baseline to 0."""
    arr = np.nan_to_num(ensure_2d_array(signals), copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    if per_signal:
        medians = np.median(arr, axis=1, keepdims=True)
        return (arr - medians).astype(np.float32)
    else:
        median_val = float(np.median(arr))
        return (arr - median_val).astype(np.float32)


def _estimate_mode_1d(sig: np.ndarray, bins: int = 100) -> float:
    """
    Estimates the baseline mode (most frequent amplitude) of a 1D signal.
    Uses exact value counts when the signal is discrete/quantized, or histogram
    dominant-bin sample average for continuous signals.
    """
    if sig.size == 0:
        return 0.0
    s_min = float(np.min(sig))
    s_max = float(np.max(sig))
    if s_max <= s_min:
        return s_min

    vals, counts = np.unique(sig, return_counts=True)
    max_count = int(np.max(counts))
    # If an exact value repeats frequently (quantized ADC / flat baseline) or bins <= 0
    if bins <= 0 or vals.size <= 32 or (max_count >= max(3, int(0.15 * sig.size))):
        return float(vals[int(np.argmax(counts))])

    n_bins = max(10, int(bins))
    hist, edges = np.histogram(sig, bins=n_bins, range=(s_min, s_max))
    k_max = int(np.argmax(hist))
    lo, hi = edges[k_max], edges[k_max + 1]
    if k_max == n_bins - 1:
        in_bin = sig[(sig >= lo) & (sig <= hi)]
    else:
        in_bin = sig[(sig >= lo) & (sig < hi)]
    if in_bin.size > 0:
        return float(np.mean(in_bin))
    return float(0.5 * (lo + hi))


def subtract_mode(
    signals: np.ndarray,
    bins: int = 100,
    per_signal: bool = True
) -> np.ndarray:
    """
    Subtracts the most frequent amplitude (mode) from each signal (or across dataset)
    to shift baseline to 0.
    """
    arr = np.nan_to_num(ensure_2d_array(signals), copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    if per_signal:
        modes = np.array([[_estimate_mode_1d(arr[i], bins=bins)] for i in range(arr.shape[0])], dtype=np.float32)
        return (arr - modes).astype(np.float32)
    else:
        mode_val = _estimate_mode_1d(arr.ravel(), bins=bins)
        return (arr - mode_val).astype(np.float32)


def _estimate_gaussian_peak_1d(sig: np.ndarray, bins: int = 100, fit_window_bins: int = 5) -> float:
    """
    Builds an amplitude histogram of `sig`, isolates the dominant baseline lobe around
    the histogram maximum, fits a 1D Gaussian curve A * exp(-(x - mu)^2 / (2 * sigma^2)),
    and returns the fitted Gaussian peak center `mu` as the baseline offset.
    """
    if sig.size == 0:
        return 0.0
    s_min = float(np.min(sig))
    s_max = float(np.max(sig))
    if s_max <= s_min:
        return s_min

    n_bins = max(16, int(bins))
    hist, edges = np.histogram(sig, bins=n_bins, range=(s_min, s_max))
    centers = 0.5 * (edges[:-1] + edges[1:])
    bin_width = float(edges[1] - edges[0])

    k_max = int(np.argmax(hist))
    win = max(2, int(fit_window_bins))
    start_k = max(0, k_max - win)
    end_k = min(n_bins, k_max + win + 1)

    x_loc = centers[start_k:end_k]
    y_loc = hist[start_k:end_k].astype(np.float64)

    # Keep bins that belong to the main baseline lobe (>10% of peak height)
    mask = y_loc >= (0.10 * float(hist[k_max]))
    if np.sum(mask) >= 3:
        x_fit = x_loc[mask]
        y_fit = y_loc[mask]
    else:
        x_fit = x_loc
        y_fit = y_loc

    w_sum = float(np.sum(y_fit))
    if w_sum <= 0:
        return float(centers[k_max])

    # Initial moment estimates in the peak window
    mu0 = float(np.sum(x_fit * y_fit) / w_sum)
    var0 = float(np.sum(y_fit * (x_fit - mu0) ** 2) / w_sum)
    sigma0 = max(np.sqrt(max(var0, 0.0)), bin_width * 0.5)
    a0 = float(hist[k_max])

    # Weighted log-parabolic Gaussian estimate as a fast, exact closed-form initializer
    pos = y_fit > 0
    if np.sum(pos) >= 3:
        xp = x_fit[pos]
        yp = y_fit[pos]
        try:
            coeffs = np.polyfit(xp, np.log(yp), deg=2, w=yp)
            if coeffs[0] < -1e-12:
                mu_quad = float(-coeffs[1] / (2.0 * coeffs[0]))
                if float(x_fit[0]) <= mu_quad <= float(x_fit[-1]):
                    mu0 = mu_quad
        except Exception:
            pass

    # Nonlinear least-squares Gaussian refinement via scipy.optimize.curve_fit
    if x_fit.size >= 3:
        try:
            from scipy.optimize import curve_fit

            def _gauss(x, a, mu, sigma):
                return a * np.exp(-0.5 * ((x - mu) / sigma) ** 2)

            lo_bound = [0.0, float(x_fit[0]), bin_width * 0.1]
            hi_bound = [float(hist[k_max]) * 2.5 + 1.0, float(x_fit[-1]), (s_max - s_min) + bin_width]
            mu0_clamped = min(max(mu0, lo_bound[1]), hi_bound[1])
            sigma0_clamped = min(max(sigma0, lo_bound[2]), hi_bound[2])

            popt, _ = curve_fit(
                _gauss,
                x_fit,
                y_fit,
                p0=[a0, mu0_clamped, sigma0_clamped],
                bounds=(lo_bound, hi_bound),
                maxfev=400
            )
            mu_fit = float(popt[1])
            if np.isfinite(mu_fit):
                return mu_fit
        except Exception:
            pass

    return mu0


def subtract_gaussian_peak(
    signals: np.ndarray,
    bins: int = 100,
    fit_window_bins: int = 5,
    per_signal: bool = True
) -> np.ndarray:
    """
    Computes an amplitude histogram, fits a Gaussian curve around the dominant peak,
    and subtracts the Gaussian peak center (mu) so the baseline is centered at 0.
    """
    arr = np.nan_to_num(ensure_2d_array(signals), copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    if per_signal:
        peaks = np.array(
            [[_estimate_gaussian_peak_1d(arr[i], bins=bins, fit_window_bins=fit_window_bins)] for i in range(arr.shape[0])],
            dtype=np.float32
        )
        return (arr - peaks).astype(np.float32)
    else:
        peak_val = _estimate_gaussian_peak_1d(arr.ravel(), bins=bins, fit_window_bins=fit_window_bins)
        return (arr - peak_val).astype(np.float32)


def subtract_mean(
    signals: np.ndarray,
    per_signal: bool = True
) -> np.ndarray:
    """
    Subtracts the arithmetic mean (DC offset) from each signal (or across dataset)
    to shift baseline to 0.
    """
    arr = np.nan_to_num(ensure_2d_array(signals), copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    if arr.shape[1] == 0:
        return arr.astype(np.float32)
    if per_signal:
        means = np.mean(arr, axis=1, keepdims=True)
        return (arr - means).astype(np.float32)
    else:
        mean_val = float(np.mean(arr))
        return (arr - mean_val).astype(np.float32)


def subtract_first_n_median(
    signals: np.ndarray,
    n: int = 50,
    per_signal: bool = True
) -> np.ndarray:
    """
    Computes the median of the first n samples and subtracts it from the entire signal.
    Preserves the full signal length.
    """
    arr = np.nan_to_num(ensure_2d_array(signals), copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    if arr.shape[1] == 0:
        return arr.astype(np.float32)
    n_clamped = max(1, min(int(n), arr.shape[1]))
    sub = arr[:, :n_clamped]
    if per_signal:
        base = np.median(sub, axis=1, keepdims=True)
        return (arr - base).astype(np.float32)
    else:
        base_val = float(np.median(sub))
        return (arr - base_val).astype(np.float32)


def subtract_first_n_mean(
    signals: np.ndarray,
    n: int = 50,
    per_signal: bool = True
) -> np.ndarray:
    """
    Computes the arithmetic mean of the first n samples and subtracts it from the entire signal.
    Preserves the full signal length.
    """
    arr = np.nan_to_num(ensure_2d_array(signals), copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    if arr.shape[1] == 0:
        return arr.astype(np.float32)
    n_clamped = max(1, min(int(n), arr.shape[1]))
    sub = arr[:, :n_clamped]
    if per_signal:
        base = np.mean(sub, axis=1, keepdims=True)
        return (arr - base).astype(np.float32)
    else:
        base_val = float(np.mean(sub))
        return (arr - base_val).astype(np.float32)


def subtract_last_n_median(
    signals: np.ndarray,
    n: int = 50,
    stat: str = "median",
    per_signal: bool = True
) -> np.ndarray:
    """
    Computes baseline from the last n samples using median or mean,
    and subtracts it from the entire signal. Preserves full signal length.
    """
    arr = np.nan_to_num(ensure_2d_array(signals), copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    if arr.shape[1] == 0:
        return arr.astype(np.float32)
    n_clamped = max(1, min(int(n), arr.shape[1]))
    sub = arr[:, -n_clamped:]
    use_mean = str(stat).strip().lower() == "mean"
    if per_signal:
        base = np.mean(sub, axis=1, keepdims=True) if use_mean else np.median(sub, axis=1, keepdims=True)
        return (arr - base).astype(np.float32)
    else:
        base_val = float(np.mean(sub)) if use_mean else float(np.median(sub))
        return (arr - base_val).astype(np.float32)


def subtract_linear_baseline(
    signals: np.ndarray,
    mode: str = "edge",
    n_edge: int = 50,
    stat: str = "median"
) -> np.ndarray:
    """
    Removes a linear baseline ramp/drift from each signal:
    - mode in ('ols', 'detrend', 'linear_fit'): fits a least-squares linear trend across the full signal.
    - mode == 'edge' (default): computes baseline at start and end edge windows and subtracts the connecting ramp.
    """
    arr = np.nan_to_num(ensure_2d_array(signals), copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    num_samples, seq_len = arr.shape
    if seq_len == 0:
        return arr.astype(np.float32)

    m = (mode or "edge").lower()
    if m in ("ols", "detrend", "linear_fit"):
        if seq_len < 2:
            return (arr - arr).astype(np.float32)
        try:
            return scipy_detrend(arr, axis=1, type="linear").astype(np.float32)
        except Exception:
            t = np.linspace(0.0, 1.0, seq_len, dtype=np.float32)
            t_mean = 0.5
            t_dev = t - t_mean
            var_t = float(np.sum(t_dev ** 2))
            if var_t <= 1e-12:
                return (arr - arr).astype(np.float32)
            slope = np.sum(arr * t_dev[None, :], axis=1, keepdims=True) / var_t
            intercept = np.mean(arr, axis=1, keepdims=True) - slope * t_mean
            trend = intercept + slope * t[None, :]
            return (arr - trend).astype(np.float32)
    else:
        k = max(1, min(int(n_edge), seq_len))
        use_mean = str(stat).strip().lower() == "mean"
        if use_mean:
            y_start = np.mean(arr[:, :k], axis=1, keepdims=True)
            y_end = np.mean(arr[:, -k:], axis=1, keepdims=True)
        else:
            y_start = np.median(arr[:, :k], axis=1, keepdims=True)
            y_end = np.median(arr[:, -k:], axis=1, keepdims=True)

        if seq_len == 1:
            return (arr - y_start).astype(np.float32)

        t_ramp = np.linspace(0.0, 1.0, seq_len, dtype=np.float32)[None, :]
        ramp = y_start + (y_end - y_start) * t_ramp
        return (arr - ramp).astype(np.float32)


def subtract_polynomial_baseline(
    signals: np.ndarray,
    degree: int = 2,
    exclude_peak_sigma: float = 2.0
) -> np.ndarray:
    """
    Fits and subtracts a polynomial baseline of degree `degree` per signal along
    x = np.linspace(-1.0, 1.0, seq_len, dtype=np.float64).
    Uses iterative sigma clipping when exclude_peak_sigma > 0 to prevent large peaks
    from distorting the baseline fit.
    """
    arr = np.nan_to_num(ensure_2d_array(signals), copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    num_samples, seq_len = arr.shape
    if seq_len <= 2:
        return subtract_median(arr, per_signal=True)

    deg = max(1, min(int(degree), 8, seq_len - 1))
    x = np.linspace(-1.0, 1.0, seq_len, dtype=np.float64)
    out = np.empty((num_samples, seq_len), dtype=np.float32)

    for i in range(num_samples):
        sig = arr[i].astype(np.float64)
        mask = np.ones(seq_len, dtype=bool)

        if exclude_peak_sigma > 0:
            for _ in range(2):
                try:
                    coeffs = np.polyfit(x[mask], sig[mask], deg)
                    baseline = np.polyval(coeffs, x)
                except Exception:
                    break
                res = sig - baseline
                res_med = float(np.median(res))
                mad_std = 1.4826 * float(np.median(np.abs(res - res_med)))
                sigma = mad_std if mad_std > 1e-8 else float(np.std(res))
                if sigma <= 1e-8:
                    break
                new_mask = np.abs(res - res_med) <= float(exclude_peak_sigma) * sigma
                if int(np.sum(new_mask)) >= deg + 2:
                    mask = new_mask
                else:
                    break

        try:
            coeffs = np.polyfit(x[mask], sig[mask], deg)
            baseline = np.polyval(coeffs, x)
        except Exception:
            try:
                coeffs = np.polyfit(x, sig, deg)
                baseline = np.polyval(coeffs, x)
            except Exception:
                baseline = float(np.median(sig))

        out[i] = (sig - baseline).astype(np.float32)

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def subtract_rolling_baseline(
    signals: np.ndarray,
    window_size: int = 101,
    method: str = "median"
) -> np.ndarray:
    """
    Estimates and subtracts a local moving baseline per signal using a rolling filter
    (median, uniform mean, or morphological opening).
    """
    arr = np.nan_to_num(ensure_2d_array(signals), copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    seq_len = arr.shape[1]
    if seq_len == 0:
        return arr.astype(np.float32)
    if seq_len <= 2:
        return subtract_median(arr, per_signal=True)

    win = max(3, min(int(window_size), max(3, seq_len)))
    m = (method or "median").lower()

    if m == "mean":
        win = min(win, seq_len)
        baseline = uniform_filter1d(arr, size=win, axis=1, mode="nearest")
    elif m in ("min_opening", "opening", "tophat"):
        win = min(win, seq_len)
        baseline = grey_opening(arr, size=(1, win), mode="nearest")
    else:
        if win % 2 == 0:
            win += 1
        if win > seq_len:
            win = seq_len if seq_len % 2 == 1 else max(1, seq_len - 1)
        baseline = median_filter(arr, size=(1, win), mode="nearest")

    return (arr - baseline).astype(np.float32)


def savgol_filter(
    signals: np.ndarray,
    window_length: int = 11,
    polyorder: int = 3,
    deriv: int = 0,
    mode: str = "interp",
) -> np.ndarray:
    """
    Applies a 1D Savitzky-Golay polynomial smoothing (or derivative) filter along axis=1.
    Automatically ensures window_length is an odd integer >= 3 and <= seq_len,
    and clamps polyorder to [max(0, deriv), window_length - 1].
    """
    arr = np.nan_to_num(ensure_2d_array(signals), copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    seq_len = arr.shape[1]
    if seq_len < 3:
        return arr.astype(np.float32)

    win = max(3, int(window_length))
    if win % 2 == 0:
        win += 1
    max_odd = seq_len if seq_len % 2 == 1 else seq_len - 1
    if max_odd < 3:
        return arr.astype(np.float32)
    win = min(win, max_odd)

    deriv_int = max(0, int(deriv))
    poly = max(1, int(polyorder))
    if poly >= win:
        poly = win - 1
    if deriv_int > poly:
        deriv_int = poly

    valid_modes = {"interp", "mirror", "nearest", "constant", "wrap"}
    m = str(mode or "interp").strip().lower()
    if m not in valid_modes:
        m = "interp"

    out = scipy_savgol_filter(
        arr.astype(np.float64),
        window_length=win,
        polyorder=poly,
        deriv=deriv_int,
        axis=1,
        mode=m,
    )
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def moving_average_filter(
    signals: np.ndarray,
    window_size: int = 11,
    mode: str = "nearest",
) -> np.ndarray:
    """Applies a 1D moving average (boxcar mean) smoothing filter along axis=1."""
    arr = np.nan_to_num(ensure_2d_array(signals), copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    seq_len = arr.shape[1]
    if seq_len < 2:
        return arr.astype(np.float32)

    win = max(1, min(int(window_size), seq_len))
    if win <= 1:
        return arr.astype(np.float32)

    valid_modes = {"nearest", "reflect", "mirror", "constant", "wrap"}
    m = str(mode or "nearest").strip().lower()
    if m not in valid_modes:
        m = "nearest"

    out = uniform_filter1d(arr.astype(np.float64), size=win, axis=1, mode=m)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def moving_median_filter(
    signals: np.ndarray,
    window_size: int = 11,
    mode: str = "nearest",
) -> np.ndarray:
    """Applies a 1D moving median smoothing filter along axis=1 (robust to spikes/impulses)."""
    arr = np.nan_to_num(ensure_2d_array(signals), copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    seq_len = arr.shape[1]
    if seq_len < 3:
        return arr.astype(np.float32)

    win = max(3, int(window_size))
    if win % 2 == 0:
        win += 1
    max_odd = seq_len if seq_len % 2 == 1 else seq_len - 1
    if max_odd < 3:
        return arr.astype(np.float32)
    win = min(win, max_odd)

    valid_modes = {"nearest", "reflect", "mirror", "constant", "wrap"}
    m = str(mode or "nearest").strip().lower()
    if m not in valid_modes:
        m = "nearest"

    out = median_filter(arr.astype(np.float64), size=(1, win), mode=m)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def gaussian_smooth_filter(
    signals: np.ndarray,
    sigma: float = 2.0,
    truncate: float = 4.0,
    mode: str = "nearest",
) -> np.ndarray:
    """Applies a 1D Gaussian smoothing filter along axis=1."""
    arr = np.nan_to_num(ensure_2d_array(signals), copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    seq_len = arr.shape[1]
    sig = float(sigma)
    if seq_len < 2 or not np.isfinite(sig) or sig <= 0.0:
        return arr.astype(np.float32)

    trunc = float(truncate)
    if not np.isfinite(trunc) or trunc <= 0.0:
        trunc = 4.0

    valid_modes = {"nearest", "reflect", "mirror", "constant", "wrap"}
    m = str(mode or "nearest").strip().lower()
    if m not in valid_modes:
        m = "nearest"

    out = gaussian_filter1d(arr.astype(np.float64), sigma=sig, axis=1, mode=m, truncate=trunc)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def round_precision(
    signals: np.ndarray,
    decimals: int = 4,
    mode: str = "round",
) -> np.ndarray:
    """
    Rounds/quantizes signal values to the specified decimal precision or significant figures.
    Modes:
    - 'round' (default): nearest decimal place (np.round)
    - 'floor': round down to decimal place
    - 'ceil': round up to decimal place
    - 'trunc': truncate toward zero at decimal place
    - 'significant': round to max(1, decimals) significant digits
    """
    arr = np.nan_to_num(ensure_2d_array(signals), copy=True, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
    dec = max(-6, min(10, int(decimals)))
    m = str(mode or "round").strip().lower()

    if m in ("significant", "sigfigs", "sig"):
        sig_n = max(1, min(10, int(decimals)))
        out = np.zeros_like(arr, dtype=np.float64)
        nz = arr != 0.0
        if np.any(nz):
            vals = arr[nz]
            mag = np.floor(np.log10(np.abs(vals)))
            scale = np.power(10.0, (sig_n - 1) - mag)
            out[nz] = np.round(vals * scale) / scale
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    if m == "round":
        out = np.round(arr, decimals=dec)
    else:
        scale = 10.0 ** dec
        if m == "floor":
            out = np.floor(arr * scale) / scale
        elif m == "ceil":
            out = np.ceil(arr * scale) / scale
        elif m in ("trunc", "truncate"):
            out = np.trunc(arr * scale) / scale
        else:
            out = np.round(arr, decimals=dec)

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def reverse_signals(
    signals: np.ndarray,
    mode: str = "polarity"
) -> np.ndarray:
    """
    Reverses signals according to `mode`:
    - 'polarity' (default): Inverts signal amplitude (x' = -x), preserving 0 baseline.
    - 'time': Reverses sample order along the time axis (x'[t] = x[N - 1 - t]).
    - 'both': Inverts polarity and reverses time axis (-x[:, ::-1]).
    """
    arr = np.nan_to_num(ensure_2d_array(signals), copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    m = (mode or "polarity").lower()
    if m in ("time", "temporal", "horizontal"):
        return np.ascontiguousarray(arr[:, ::-1], dtype=np.float32)
    elif m == "both":
        return np.ascontiguousarray(-arr[:, ::-1], dtype=np.float32)
    else:
        return (-arr).astype(np.float32)


def scale_min(
    signals: np.ndarray,
    mode: str = "divide_abs_min",
    per_signal: bool = True,
    eps: float = 1e-8,
    scope: Optional[Union[str, int]] = None
) -> np.ndarray:
    """
    Scales signals using their minimum value along row (axis=1), column (axis=0), or global:
    - 'divide_abs_min' (default): x' = x / |min(x)| (preserves 0 baseline, scales negative peak to -1).
    - 'divide_min': x' = x / min(x) (preserves 0 baseline, scales negative minimum to +1).
    - 'subtract_min': x' = x - min(x) (shifts minimum value to 0).
    """
    arr = np.nan_to_num(ensure_2d_array(signals), copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    m = (mode or "divide_abs_min").lower()
    resolved = _resolve_scope(scope=scope, per_signal=per_signal)

    if resolved in ("row", "column"):
        axis = 1 if resolved == "row" else 0
        mins = np.min(arr, axis=axis, keepdims=True)
        if m == "subtract_min":
            return (arr - mins).astype(np.float32)
        elif m == "divide_min":
            denom = np.where(np.abs(mins) < eps, 1.0, mins)
            return (arr / denom).astype(np.float32)
        else:
            denom = np.where(np.abs(mins) < eps, 1.0, np.abs(mins))
            return (arr / denom).astype(np.float32)
    else:
        min_val = float(np.min(arr))
        if m == "subtract_min":
            return (arr - min_val).astype(np.float32)
        elif m == "divide_min":
            denom = min_val if abs(min_val) >= eps else 1.0
            return (arr / denom).astype(np.float32)
        else:
            denom = abs(min_val) if abs(min_val) >= eps else 1.0
            return (arr / denom).astype(np.float32)


def scale_max(
    signals: np.ndarray,
    mode: str = "divide_max",
    per_signal: bool = True,
    eps: float = 1e-8,
    scope: Optional[Union[str, int]] = None
) -> np.ndarray:
    """
    Scales signals using their maximum value along row (axis=1), column (axis=0), or global while preserving 0 baseline:
    - 'divide_max' (default): x' = x / max(x) (scales positive maximum to +1.0).
    - 'divide_max_abs': x' = x / max(|x|) (scales largest magnitude to +/-1.0).
    """
    arr = np.nan_to_num(ensure_2d_array(signals), copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    m = (mode or "divide_max").lower()
    resolved = _resolve_scope(scope=scope, per_signal=per_signal)

    if resolved in ("row", "column"):
        axis = 1 if resolved == "row" else 0
        if m in ("divide_max_abs", "max_abs", "maxabs"):
            maxs = np.max(np.abs(arr), axis=axis, keepdims=True)
        else:
            maxs = np.max(arr, axis=axis, keepdims=True)
        denom = np.where(np.abs(maxs) < eps, 1.0, maxs)
        return (arr / denom).astype(np.float32)
    else:
        if m in ("divide_max_abs", "max_abs", "maxabs"):
            max_val = float(np.max(np.abs(arr)))
        else:
            max_val = float(np.max(arr))
        denom = max_val if abs(max_val) >= eps else 1.0
        return (arr / denom).astype(np.float32)


def handle_missing(
    signals: np.ndarray,
    strategy: str = "interpolate",
    fill_value: float = 0.0,
    return_indices: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """
    Handles missing values (NaN or Inf).
    Strategies: 'interpolate', 'fill_value', 'fill_mean', 'drop'.
    When return_indices=True, returns (processed_array, kept_row_indices).
    """
    arr = ensure_2d_array(signals).copy()
    all_indices = np.arange(arr.shape[0], dtype=int)
    # Replace infinities with NaN
    arr[~np.isfinite(arr)] = np.nan

    if strategy == "drop":
        valid_rows = ~np.isnan(arr).any(axis=1)
        if valid_rows.any():
            res = arr[valid_rows]
            kept = all_indices[valid_rows]
        else:
            res = np.zeros((1, arr.shape[1]), dtype=np.float32)
            kept = np.array([], dtype=int)
        return (res, kept) if return_indices else res

    if not np.isnan(arr).any():
        return (arr, all_indices) if return_indices else arr

    if strategy == "fill_value":
        res = np.nan_to_num(arr, nan=fill_value)
        return (res, all_indices) if return_indices else res

    if strategy == "fill_mean":
        for i in range(arr.shape[0]):
            sig = arr[i]
            nans = np.isnan(sig)
            if nans.all():
                arr[i] = fill_value
            elif nans.any():
                mean_val = np.nanmean(sig)
                arr[i, nans] = mean_val
        return (arr, all_indices) if return_indices else arr

    if strategy == "interpolate":
        # Linear interpolation per signal
        for i in range(arr.shape[0]):
            sig = arr[i]
            nans = np.isnan(sig)
            if nans.all():
                arr[i] = fill_value
            elif nans.any():
                x = np.arange(len(sig))
                sig[nans] = np.interp(x[nans], x[~nans], sig[~nans])
                arr[i] = sig
        return (arr, all_indices) if return_indices else arr

    res = np.nan_to_num(arr, nan=fill_value)
    return (res, all_indices) if return_indices else res


def _parse_bool_param(val: Any, default: bool = True) -> bool:
    if val is None:
        return default
    if isinstance(val, str):
        return val.strip().lower() in ("true", "1", "yes", "on")
    return bool(val)


def run_pipeline_with_indices(
    signals: np.ndarray,
    steps: List[Dict[str, Any]]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sequentially applies a list of transformation steps to the signals array
    and returns both the transformed array and the 1D array of original row indices kept.
    If the matrix ends up transposed or sample-axis identity is invalidated while transposed,
    returns an empty kept_indices array.
    """
    arr = ensure_2d_array(signals)
    kept_indices = np.arange(arr.shape[0], dtype=int)
    is_transposed = False
    indices_valid = True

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
        name = step.get("name", "").lower()
        params = step.get("params", {}) or {}

        if is_transposed and name in length_changing_steps:
            indices_valid = False

        if name in ("transpose", "transpose_signals", "t"):
            arr = transpose_signals(arr)
            is_transposed = not is_transposed
        elif name == "first_n":
            n = int(params.get("n", arr.shape[1]))
            arr = first_n(arr, n)
        elif name == "last_n":
            n = int(params.get("n", arr.shape[1]))
            arr = last_n(arr, n)
        elif name == "pad":
            target_len = int(params.get("target_length", arr.shape[1]))
            mode = params.get("mode", "constant")
            cval = float(params.get("constant_values", 0.0))
            arr = pad_signals(arr, target_len, mode=mode, constant_values=cval)
        elif name == "truncate":
            target_len = int(params.get("target_length", arr.shape[1]))
            pos = params.get("position", "end")
            arr = truncate_signals(arr, target_len, position=pos)
        elif name in ("to_fixed_length", "fixed_length"):
            target_len = int(params.get("target_length", 512))
            pad_mode = params.get("pad_mode", "constant")
            pad_val = float(params.get("pad_value", 0.0))
            trunc_pos = params.get("truncate_pos", "end")
            arr = to_fixed_length(arr, target_len, pad_mode=pad_mode, pad_value=pad_val, truncate_pos=trunc_pos)
        elif name == "align_starts":
            ratio = float(params.get("threshold_ratio", 0.1))
            arr = align_starts(arr, threshold_ratio=ratio)
        elif name == "align_ends":
            ratio = float(params.get("threshold_ratio", 0.1))
            arr = align_ends(arr, threshold_ratio=ratio)
        elif name == "peak_asymmetric_window":
            left_m = int(params.get("left_m", 100))
            right_k = int(params.get("right_k", 200))
            mode = params.get("mode", "max_abs")
            arr = peak_asymmetric_window(arr, left_m, right_k, mode=mode)
        elif name == "peak_window":
            win_size = int(params.get("window_size", 256))
            mode = params.get("mode", "max_abs")
            arr = peak_window(arr, win_size, mode=mode)
        elif name == "slice":
            start = int(params.get("start", 0))
            stop = int(params.get("stop")) if params.get("stop") is not None else None
            stride = int(params.get("stride", 1))
            arr = slice_signals(arr, start=start, stop=stop, stride=stride)
        elif name in ("normalize_minmax", "minmax"):
            frange = (float(params.get("min", 0.0)), float(params.get("max", 1.0)))
            per_sig = _parse_bool_param(params.get("per_signal", True), True)
            scope = params.get("scope", params.get("axis"))
            arr = normalize_minmax(arr, feature_range=frange, per_signal=per_sig, scope=scope)
        elif name in ("normalize_zscore", "zscore"):
            per_sig = _parse_bool_param(params.get("per_signal", True), True)
            scope = params.get("scope", params.get("axis"))
            eps = float(params.get("eps", 1e-8))
            arr = normalize_zscore(arr, eps=eps, per_signal=per_sig, scope=scope)
        elif name in ("normalize_l1", "l1", "l1_norm", "l1_normalize"):
            per_sig = _parse_bool_param(params.get("per_signal", True), True)
            scope = params.get("scope", params.get("axis"))
            eps = float(params.get("eps", 1e-8))
            arr = normalize_l1(arr, eps=eps, per_signal=per_sig, scope=scope)
        elif name in ("normalize_l2", "l2", "l2_norm", "l2_normalize"):
            per_sig = _parse_bool_param(params.get("per_signal", True), True)
            scope = params.get("scope", params.get("axis"))
            eps = float(params.get("eps", 1e-8))
            arr = normalize_l2(arr, eps=eps, per_signal=per_sig, scope=scope)
        elif name in ("subtract_median", "baseline_median", "median_baseline"):
            per_sig_raw = params.get("per_signal", True)
            per_sig = per_sig_raw.lower() in ("true", "1", "yes") if isinstance(per_sig_raw, str) else bool(per_sig_raw)
            arr = subtract_median(arr, per_signal=per_sig)
        elif name in ("subtract_mode", "baseline_mode", "mode_baseline"):
            bins = int(params.get("bins", 100))
            per_sig_raw = params.get("per_signal", True)
            per_sig = per_sig_raw.lower() in ("true", "1", "yes") if isinstance(per_sig_raw, str) else bool(per_sig_raw)
            arr = subtract_mode(arr, bins=bins, per_signal=per_sig)
        elif name in ("subtract_gaussian_peak", "gaussian_baseline", "baseline_gaussian", "histogram_gaussian_baseline"):
            bins = int(params.get("bins", 100))
            fit_win = int(params.get("fit_window_bins", 5))
            per_sig_raw = params.get("per_signal", True)
            per_sig = per_sig_raw.lower() in ("true", "1", "yes") if isinstance(per_sig_raw, str) else bool(per_sig_raw)
            arr = subtract_gaussian_peak(arr, bins=bins, fit_window_bins=fit_win, per_signal=per_sig)
        elif name in ("subtract_mean", "baseline_mean", "mean_baseline", "dc_offset"):
            per_sig_raw = params.get("per_signal", True)
            per_sig = per_sig_raw.lower() in ("true", "1", "yes") if isinstance(per_sig_raw, str) else bool(per_sig_raw)
            arr = subtract_mean(arr, per_signal=per_sig)
        elif name in ("subtract_first_n_median", "first_n_median", "baseline_first_n_median", "pretrigger_median"):
            n = int(params.get("n", 50))
            per_sig_raw = params.get("per_signal", True)
            per_sig = per_sig_raw.lower() in ("true", "1", "yes") if isinstance(per_sig_raw, str) else bool(per_sig_raw)
            arr = subtract_first_n_median(arr, n=n, per_signal=per_sig)
        elif name in ("subtract_first_n_mean", "first_n_mean", "baseline_first_n_mean", "pretrigger_mean"):
            n = int(params.get("n", 50))
            per_sig_raw = params.get("per_signal", True)
            per_sig = per_sig_raw.lower() in ("true", "1", "yes") if isinstance(per_sig_raw, str) else bool(per_sig_raw)
            arr = subtract_first_n_mean(arr, n=n, per_signal=per_sig)
        elif name in ("subtract_last_n_median", "last_n_median", "baseline_last_n_median", "subtract_last_n_baseline", "tail_baseline"):
            n = int(params.get("n", 50))
            stat = str(params.get("stat", "median"))
            per_sig_raw = params.get("per_signal", True)
            per_sig = per_sig_raw.lower() in ("true", "1", "yes") if isinstance(per_sig_raw, str) else bool(per_sig_raw)
            arr = subtract_last_n_median(arr, n=n, stat=stat, per_signal=per_sig)
        elif name in ("subtract_linear_baseline", "linear_baseline", "baseline_linear", "linear_detrend", "detrend_linear"):
            mode = str(params.get("mode", "edge"))
            n_edge = int(params.get("n_edge", 50))
            stat = str(params.get("stat", "median"))
            arr = subtract_linear_baseline(arr, mode=mode, n_edge=n_edge, stat=stat)
        elif name in ("subtract_polynomial_baseline", "polynomial_baseline", "baseline_polynomial", "poly_baseline"):
            degree = int(params.get("degree", 2))
            exclude_peak_sigma = float(params.get("exclude_peak_sigma", 2.0))
            arr = subtract_polynomial_baseline(arr, degree=degree, exclude_peak_sigma=exclude_peak_sigma)
        elif name in ("subtract_rolling_baseline", "rolling_baseline", "baseline_rolling", "moving_median_baseline"):
            window_size = int(params.get("window_size", 101))
            method = str(params.get("method", "median"))
            arr = subtract_rolling_baseline(arr, window_size=window_size, method=method)
        elif name in ("savgol_filter", "savgol", "savitzky_golay", "savgol_smooth"):
            win_len = int(params.get("window_length", 11))
            poly_ord = int(params.get("polyorder", 3))
            deriv_val = int(params.get("deriv", 0))
            sg_mode = str(params.get("mode", "interp"))
            arr = savgol_filter(arr, window_length=win_len, polyorder=poly_ord, deriv=deriv_val, mode=sg_mode)
        elif name in ("moving_average", "moving_mean", "moving_avg", "smooth_moving_average", "smooth_mean"):
            win_sz = int(params.get("window_size", 11))
            ma_mode = str(params.get("mode", "nearest"))
            arr = moving_average_filter(arr, window_size=win_sz, mode=ma_mode)
        elif name in ("moving_median", "median_filter", "smooth_moving_median", "smooth_median"):
            win_sz = int(params.get("window_size", 11))
            mm_mode = str(params.get("mode", "nearest"))
            arr = moving_median_filter(arr, window_size=win_sz, mode=mm_mode)
        elif name in ("gaussian_filter", "gaussian_smooth", "smooth_gaussian"):
            sig_val = float(params.get("sigma", 2.0))
            trunc_val = float(params.get("truncate", 4.0))
            gs_mode = str(params.get("mode", "nearest"))
            arr = gaussian_smooth_filter(arr, sigma=sig_val, truncate=trunc_val, mode=gs_mode)
        elif name in ("round_precision", "precision", "round", "round_decimals", "quantize_precision"):
            dec_val = int(params.get("decimals", 4))
            rp_mode = str(params.get("mode", "round"))
            arr = round_precision(arr, decimals=dec_val, mode=rp_mode)
        elif name in ("reverse", "reverse_signal", "reverse_signals", "invert"):
            mode = str(params.get("mode", "polarity"))
            arr = reverse_signals(arr, mode=mode)
        elif name in ("scale_min", "min_scaler"):
            mode = str(params.get("mode", "divide_abs_min"))
            per_sig = _parse_bool_param(params.get("per_signal", True), True)
            scope = params.get("scope", params.get("axis"))
            eps = float(params.get("eps", 1e-8))
            arr = scale_min(arr, mode=mode, per_signal=per_sig, eps=eps, scope=scope)
        elif name in ("scale_max", "max_scaler"):
            mode = str(params.get("mode", "divide_max"))
            per_sig = _parse_bool_param(params.get("per_signal", True), True)
            scope = params.get("scope", params.get("axis"))
            eps = float(params.get("eps", 1e-8))
            arr = scale_max(arr, mode=mode, per_signal=per_sig, eps=eps, scope=scope)
        elif name == "handle_missing":
            strat = params.get("strategy", "interpolate")
            fval = float(params.get("fill_value", 0.0))
            if strat == "drop":
                tmp = ensure_2d_array(arr).copy()
                tmp[~np.isfinite(tmp)] = np.nan
                valid_rows = ~np.isnan(tmp).any(axis=1)
                if valid_rows.any():
                    arr = tmp[valid_rows]
                    if not is_transposed:
                        kept_indices = kept_indices[valid_rows]
                else:
                    arr = np.zeros((1, tmp.shape[1]), dtype=np.float32)
                    if not is_transposed:
                        kept_indices = np.array([], dtype=int)
            else:
                arr = handle_missing(arr, strategy=strat, fill_value=fval)

    if is_transposed or not indices_valid:
        return arr, np.array([], dtype=int)
    return arr, kept_indices


def run_pipeline(signals: np.ndarray, steps: List[Dict[str, Any]]) -> np.ndarray:
    """
    Sequentially applies a list of transformation steps to the signals array.
    Each step is a dict: {"name": str, "params": dict}.
    """
    arr, _ = run_pipeline_with_indices(signals, steps)
    return arr


def export_signals(
    signals: np.ndarray,
    labels: Optional[np.ndarray] = None,
    output_format: str = "csv",
    target_length: Optional[int] = None,
    separate_labels: bool = False,
    include_id: bool = False,
    sample_ids: Optional[List[str]] = None,
    extra_columns_dict: Optional[Dict[str, List[str]]] = None
) -> Tuple[bytes, str, Dict[str, Any]]:
    """
    Exports signals verifying exact row count and exact N column count.
    No extraneous index columns are added.
    When include_id=True or extra_columns_dict is provided, prepends id and extra columns with a header row.
    Returns:
        (file_bytes, mime_type, verification_metadata)
    """
    arr = ensure_2d_array(signals)
    if target_length is not None and target_length > 0:
        arr = to_fixed_length(arr, target_length)

    num_rows, num_cols = arr.shape
    verification = {
        "num_rows": num_rows,
        "num_cols": num_cols,
        "format": output_format.lower(),
        "has_labels": labels is not None,
        "separate_labels": separate_labels,
        "include_id": include_id,
        "extra_columns": list(extra_columns_dict.keys()) if extra_columns_dict else []
    }

    fmt = output_format.lower()
    if fmt in ("csv", "txt", "tsv"):
        sep = "\t" if fmt in ("txt", "tsv") else ","

        if include_id or (extra_columns_dict and len(extra_columns_dict) > 0):
            df_dict: Dict[str, Any] = {}
            if include_id:
                if sample_ids is not None and len(sample_ids) >= num_rows:
                    df_dict["id"] = sample_ids[:num_rows]
                else:
                    df_dict["id"] = [str(i) for i in range(num_rows)]

            if extra_columns_dict:
                for col_name, col_vals in extra_columns_dict.items():
                    if len(col_vals) >= num_rows:
                        df_dict[col_name] = col_vals[:num_rows]
                    else:
                        df_dict[col_name] = col_vals + [""] * (num_rows - len(col_vals))

            for j in range(num_cols):
                df_dict[f"s{j}"] = arr[:, j]

            if labels is not None and not separate_labels:
                df_dict["label"] = labels

            df = pd.DataFrame(df_dict)
            buf = io.StringIO()
            df.to_csv(buf, sep=sep, header=True, index=False)
            content_bytes = buf.getvalue().encode("utf-8")
            mime = "text/csv" if fmt == "csv" else "text/plain"
            return content_bytes, mime, verification
        else:
            df = pd.DataFrame(arr)
            if labels is not None and not separate_labels:
                df["label"] = labels

            buf = io.StringIO()
            # header=False, index=False ensures pure data rows with no index column
            df.to_csv(buf, sep=sep, header=False, index=False)
            content_bytes = buf.getvalue().encode("utf-8")
            mime = "text/csv" if fmt == "csv" else "text/plain"
            return content_bytes, mime, verification

    elif fmt == "npy":
        buf = io.BytesIO()
        np.save(buf, arr)
        content_bytes = buf.getvalue()
        return content_bytes, "application/octet-stream", verification

    elif fmt == "npz":
        buf = io.BytesIO()
        save_dict = {"signals": arr}
        if labels is not None:
            save_dict["labels"] = labels
        if include_id and sample_ids is not None:
            save_dict["sample_ids"] = np.array(sample_ids[:num_rows], dtype=str)
        if extra_columns_dict:
            import json
            save_dict["extra_columns_json"] = np.array(json.dumps(extra_columns_dict))
        np.savez_compressed(buf, **save_dict)
        content_bytes = buf.getvalue()
        return content_bytes, "application/octet-stream", verification

    else:
        raise ValueError(f"Unsupported export format: {output_format}")


def compute_regional_labels(
    base_signal: np.ndarray,
    threshold_sigma: float = 1.5,
    existing_region_labels: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Computes or formats a pointwise regional event mask of shape (N, seq_len, 1).
    
    If existing_region_labels is provided, it is adapted to shape (N, seq_len, 1).
    Otherwise, computes an automatic regional event mask per signal where amplitude
    exceeds mean + threshold_sigma * std, with morphological dilation so contiguous
    events form solid regions marked 1.0, and background 0.0.
    """
    arr = np.asarray(base_signal, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim == 3:
        sig = arr[:, :, 0]
    else:
        sig = arr

    N, seq_len = sig.shape

    if existing_region_labels is not None:
        reg = np.asarray(existing_region_labels, dtype=np.float32)
        if reg.ndim == 1:
            reg = reg.reshape(1, -1)
        if reg.ndim == 3:
            reg = reg[:, :, 0]
        # Align rows and seq_len
        if reg.shape[0] != N or reg.shape[1] != seq_len:
            out_reg = np.zeros((N, seq_len), dtype=np.float32)
            n_copy = min(N, reg.shape[0])
            l_copy = min(seq_len, reg.shape[1])
            out_reg[:n_copy, :l_copy] = reg[:n_copy, :l_copy]
            reg = out_reg
        return np.expand_dims(reg, axis=-1).astype(np.float32)

    # Automatic event detection
    means = np.mean(sig, axis=1, keepdims=True)
    stds = np.std(sig, axis=1, keepdims=True)
    stds = np.where(stds < 1e-8, 1.0, stds)

    # Active points exceeding mean + threshold_sigma * std
    threshold = means + float(threshold_sigma) * stds
    raw_mask = (sig >= threshold)

    # Baseline expansion / dilation window (radius ~ seq_len // 64, min 2)
    radius = max(2, seq_len // 64)
    structure = np.ones((1, 2 * radius + 1), dtype=bool)
    dilated_mask = binary_dilation(raw_mask, structure=structure)

    mask_float = dilated_mask.astype(np.float32)
    return np.expand_dims(mask_float, axis=-1)


def _canonical_channel_op(ch: str) -> str:
    """Normalizes a channel or derived-operation token to its canonical identifier."""
    c = str(ch).strip().lower().replace("-", "_")
    if c in ("raw", "original", "sig", "signal", "x"):
        return "raw"
    if c in ("raw_all", "all_raw"):
        return "raw_all"
    if c in ("derivative_1", "d1", "dx_dt", "first_derivative", "diff1", "deriv1"):
        return "derivative_1"
    if c in ("derivative_2", "d2", "d2x_dt2", "second_derivative", "diff2", "deriv2"):
        return "derivative_2"
    if c in ("region_mask", "regional_labels", "region_labels", "mask", "segmentation", "regions"):
        return "region_mask"
    if c in ("envelope_rms", "rms", "envelope"):
        return "envelope_rms"
    if c in ("rolling_mean", "smooth", "moving_average", "mean"):
        return "rolling_mean"
    if c in ("rolling_std", "rolling_sigma", "moving_std", "std"):
        return "rolling_std"
    if c in ("fft_magnitude", "fft", "spectrum", "rfft"):
        return "fft_magnitude"
    return c


def resolve_channel_count(channels: Optional[List[str]], raw_channels: int = 1) -> int:
    """
    Computes the expanded channel count produced by a list of channel specifications.
    Counts 'raw_all' (and 'raw_all:<op>') as max(1, raw_channels), and every other spec as 1.
    """
    if not channels:
        return 1
    raw_c = max(1, int(raw_channels or 1))
    total = 0
    for item in channels:
        tok = str(item).strip()
        if not tok:
            continue
        base = tok.split(":", 1)[0]
        if _canonical_channel_op(base) == "raw_all":
            total += raw_c
        else:
            total += 1
    return max(1, total)


def build_signal_channels(
    base_signal: np.ndarray,
    channels: Optional[List[str]] = None,
    normalize_channels: bool = False,
    region_threshold: float = 2.0,
    existing_region_labels: Optional[np.ndarray] = None,
    channel_names: Optional[List[str]] = None,
) -> np.ndarray:
    """
    Constructs multi-channel 1D signal array from a base 1D/2D/3D signal.

    Parameters:
        base_signal: shape (N, seq_len) or (N, seq_len, C).
        channels: list of requested channel IDs. Supported:
            - 'raw': Raw primary 1D signal x(t) (channel 0 when 3D)
            - 'raw_all': All channels from base_signal (0..C-1)
            - 'group:<name>': Named channel lookup in channel_names (case-insensitive fallback)
            - 'ch:<idx>' / 'channel:<idx>' / 'channel_<idx>': 0-based channel index with bounds check
            - 'derivative_1' ('d1', 'dx_dt', 'first_derivative'): 1st derivative along axis 1 (np.gradient)
            - 'derivative_2' ('d2', 'd2x_dt2', 'second_derivative'): 2nd derivative along axis 1 (np.gradient twice)
            - 'region_mask' ('regional_labels', 'region_labels'): Binary event mask (N, seq_len)
            - 'envelope_rms' ('rms'): Moving RMS envelope along axis 1
            - 'rolling_mean' ('smooth'): Moving average along axis 1
            - 'rolling_std' ('rolling_sigma'): Moving standard deviation along axis 1
            - 'fft_magnitude' ('fft'): Real FFT magnitude profile interpolated to seq_len
            - Per-channel derivation '<base_spec>:<derived_op>', e.g. 'group:a:derivative_1',
              'ch:1:derivative_2', or 'raw_all:derivative_1'
        normalize_channels: If True, z-score normalize every channel except binary region_mask.
        region_threshold: Sigma threshold for automatic regional event mask.
        existing_region_labels: Optional pre-computed regional labels (N, seq_len) or (N, seq_len, 1).
        channel_names: Optional list of dataset channel/group names corresponding to axis 2.

    Returns:
        float32 numpy array of shape (N, seq_len, expanded_channel_count).
    """
    arr = np.asarray(base_signal, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim == 2:
        sig = arr
        N, seq_len = sig.shape
        num_raw_ch = 1
    elif arr.ndim == 3:
        N, seq_len, num_raw_ch = arr.shape
        sig = arr[:, :, 0]
    else:
        arr = arr.reshape(arr.shape[0], -1)
        sig = arr
        N, seq_len = sig.shape
        num_raw_ch = 1

    if not channels:
        channels = ["raw"]

    known_ops = {
        "raw",
        "derivative_1",
        "derivative_2",
        "region_mask",
        "envelope_rms",
        "rolling_mean",
        "rolling_std",
        "fft_magnitude",
    }

    channel_arrays: List[np.ndarray] = []
    w = max(3, seq_len // 32) if seq_len > 0 else 1

    def _get_raw_channel(idx: int) -> np.ndarray:
        if idx < 0 or idx >= num_raw_ch:
            raise ValueError(
                f"Channel index {idx} out of bounds for signal with {num_raw_ch} channel(s)."
            )
        if arr.ndim == 3:
            return arr[:, :, idx].copy()
        return sig.copy()

    def _resolve_group_index(group_name: str) -> int:
        if not channel_names:
            raise ValueError(
                f"Channel group '{group_name}' cannot be resolved because dataset has no channel_names."
            )
        if group_name in channel_names:
            idx = channel_names.index(group_name)
        else:
            lower_map = {str(n).strip().lower(): i for i, n in enumerate(channel_names)}
            g_low = group_name.strip().lower()
            if g_low not in lower_map:
                raise ValueError(
                    f"Unknown channel group '{group_name}'. Available groups: {list(channel_names)}"
                )
            idx = lower_map[g_low]
        if idx < 0 or idx >= num_raw_ch:
            raise ValueError(
                f"Channel group '{group_name}' resolves to index {idx}, out of bounds for {num_raw_ch} channel(s)."
            )
        return idx

    def _derive_op(base_2d: np.ndarray, op_key: str, use_existing_reg: bool = False) -> np.ndarray:
        if op_key == "raw":
            return base_2d.copy()
        if op_key == "derivative_1":
            if seq_len < 2:
                return np.zeros_like(base_2d, dtype=np.float32)
            return np.gradient(base_2d, axis=1).astype(np.float32)
        if op_key == "derivative_2":
            if seq_len < 2:
                return np.zeros_like(base_2d, dtype=np.float32)
            return np.gradient(np.gradient(base_2d, axis=1), axis=1).astype(np.float32)
        if op_key == "region_mask":
            return compute_regional_labels(
                base_signal=base_2d,
                threshold_sigma=region_threshold,
                existing_region_labels=existing_region_labels if use_existing_reg else None,
            )[:, :, 0]
        if op_key == "envelope_rms":
            if seq_len == 0:
                return np.zeros_like(base_2d, dtype=np.float32)
            sig_sq = base_2d ** 2
            mean_sq = uniform_filter1d(sig_sq, size=w, axis=1, mode="reflect")
            return np.sqrt(np.maximum(0.0, mean_sq)).astype(np.float32)
        if op_key == "rolling_mean":
            if seq_len == 0:
                return np.zeros_like(base_2d, dtype=np.float32)
            return uniform_filter1d(base_2d, size=w, axis=1, mode="reflect").astype(np.float32)
        if op_key == "rolling_std":
            if seq_len == 0:
                return np.zeros_like(base_2d, dtype=np.float32)
            mu = uniform_filter1d(base_2d, size=w, axis=1, mode="reflect")
            mu2 = uniform_filter1d(base_2d ** 2, size=w, axis=1, mode="reflect")
            return np.sqrt(np.maximum(0.0, mu2 - mu ** 2)).astype(np.float32)
        if op_key == "fft_magnitude":
            if seq_len == 0:
                return np.zeros_like(base_2d, dtype=np.float32)
            rfft = np.abs(np.fft.rfft(base_2d, axis=1))
            rfft_len = rfft.shape[1]
            if rfft_len == seq_len:
                return rfft.astype(np.float32)
            x_in = np.linspace(0.0, 1.0, rfft_len, endpoint=True)
            x_out = np.linspace(0.0, 1.0, seq_len, endpoint=True)
            out_fft = np.empty((N, seq_len), dtype=np.float32)
            for i in range(N):
                out_fft[i] = np.interp(x_out, x_in, rfft[i])
            return out_fft
        raise ValueError(f"Unknown derived channel operation: '{op_key}'")

    def _finalize_channel(ch_data: np.ndarray, op_key: str) -> np.ndarray:
        ch_data = np.nan_to_num(ch_data, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        if normalize_channels and op_key != "region_mask":
            m = np.mean(ch_data, axis=1, keepdims=True)
            s = np.std(ch_data, axis=1, keepdims=True)
            s = np.where(s < 1e-8, 1.0, s)
            ch_data = (ch_data - m) / s
            ch_data = np.nan_to_num(ch_data, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return ch_data

    for raw_key in channels:
        tok = str(raw_key).strip()
        if not tok:
            continue
        tok_low = tok.lower()

        # 1. Named group channel: group:<name> or group:<name>:<derived_op>
        if tok_low.startswith("group:"):
            rest = tok[6:]
            if ":" in rest:
                group_name, op_part = rest.split(":", 1)
                op_key = _canonical_channel_op(op_part)
            else:
                group_name, op_key = rest, "raw"
            idx = _resolve_group_index(group_name.strip())
            base_2d = _get_raw_channel(idx)
            ch_data = _derive_op(base_2d, op_key, use_existing_reg=(idx == 0))
            channel_arrays.append(_finalize_channel(ch_data, op_key))
            continue

        # 2. Indexed channel: ch:<idx>[:<op>] or channel:<idx>[:<op>]
        if tok_low.startswith("ch:") or tok_low.startswith("channel:"):
            prefix_len = 3 if tok_low.startswith("ch:") else 8
            rest = tok[prefix_len:]
            if ":" in rest:
                idx_part, op_part = rest.split(":", 1)
                op_key = _canonical_channel_op(op_part)
            else:
                idx_part, op_key = rest, "raw"
            try:
                idx = int(idx_part.strip())
            except ValueError as exc:
                raise ValueError(f"Invalid channel index in '{tok}'") from exc
            base_2d = _get_raw_channel(idx)
            ch_data = _derive_op(base_2d, op_key, use_existing_reg=(idx == 0))
            channel_arrays.append(_finalize_channel(ch_data, op_key))
            continue

        # 3. Underscore indexed channel: channel_<idx>[:<op>]
        m_ch = re.match(r"^channel_(-?\d+)(?::(.+))?$", tok_low)
        if m_ch:
            idx = int(m_ch.group(1))
            op_key = _canonical_channel_op(m_ch.group(2)) if m_ch.group(2) else "raw"
            base_2d = _get_raw_channel(idx)
            ch_data = _derive_op(base_2d, op_key, use_existing_reg=(idx == 0))
            channel_arrays.append(_finalize_channel(ch_data, op_key))
            continue

        # 4. Colon-derived spec on raw_all or raw: e.g. raw_all:derivative_1
        if ":" in tok:
            base_part, op_part = tok.split(":", 1)
            base_key = _canonical_channel_op(base_part)
            op_key = _canonical_channel_op(op_part)
            if base_key == "raw_all":
                for c in range(num_raw_ch):
                    base_2d = _get_raw_channel(c)
                    ch_data = _derive_op(base_2d, op_key, use_existing_reg=(c == 0))
                    channel_arrays.append(_finalize_channel(ch_data, op_key))
                continue
            if base_key == "raw":
                ch_data = _derive_op(sig, op_key, use_existing_reg=True)
                channel_arrays.append(_finalize_channel(ch_data, op_key))
                continue
            raise ValueError(f"Unsupported channel specification: '{tok}'")

        # 5. Plain token: raw_all, raw, or derived operation on channel 0
        key = _canonical_channel_op(tok)
        if key == "raw_all":
            for c in range(num_raw_ch):
                base_2d = _get_raw_channel(c)
                channel_arrays.append(_finalize_channel(base_2d, "raw"))
        elif key in known_ops:
            ch_data = _derive_op(sig, key, use_existing_reg=True)
            channel_arrays.append(_finalize_channel(ch_data, key))
        else:
            channel_arrays.append(_finalize_channel(sig.copy(), "raw"))

    if not channel_arrays:
        channel_arrays.append(_finalize_channel(sig.copy(), "raw"))

    stacked = np.stack(channel_arrays, axis=-1).astype(np.float32)
    return np.nan_to_num(stacked, nan=0.0, posinf=0.0, neginf=0.0)

