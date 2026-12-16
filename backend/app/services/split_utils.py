import random
from typing import Any, Dict, Optional, Tuple
import numpy as np
from sklearn.model_selection import train_test_split


def apply_random_seed(seed: Optional[int]) -> Optional[int]:
    """
    Sets deterministic random seeds across Python, NumPy, TensorFlow, and Keras (if available).
    Returns the integer seed applied, or None if unseeded.
    """
    if seed is None or seed == "":
        return None
    seed_int = int(seed)
    random.seed(seed_int)
    np.random.seed(seed_int)
    try:
        import keras
        keras.utils.set_random_seed(seed_int)
    except Exception:
        try:
            import tensorflow as tf
            tf.random.set_seed(seed_int)
        except Exception:
            pass
    return seed_int


def _extract_stratify_1d(labels: Any, n_samples: int) -> Optional[np.ndarray]:
    """Extracts a 1D discrete label vector suitable for stratification, or None if unsuitable."""
    if labels is None:
        return None
    if isinstance(labels, list):
        cand = next(
            (arr for arr in labels if isinstance(arr, np.ndarray) and len(arr) == n_samples and arr.ndim <= 2),
            None,
        )
        if cand is None:
            return None
        arr = cand
    else:
        try:
            arr = np.asarray(labels)
        except Exception:
            return None
    if arr.ndim == 0 or len(arr) != n_samples:
        return None
    if arr.ndim == 2:
        if arr.shape[1] == 1:
            arr = arr.reshape(-1)
        elif arr.shape[1] > 1:
            arr = np.argmax(arr, axis=1)
        else:
            return None
    elif arr.ndim > 2:
        return None
    return arr


def _resolve_stratify_target(
    indices_pool: np.ndarray,
    labels_1d: Optional[np.ndarray],
    n_out: int,
    shuffle: bool,
) -> Optional[np.ndarray]:
    """Returns stratified label slice if valid for train_test_split, else None."""
    if not shuffle or labels_1d is None or n_out <= 0:
        return None
    n_pool = len(indices_pool)
    n_keep = n_pool - n_out
    if n_keep <= 0:
        return None
    sub = labels_1d[indices_pool]
    try:
        if np.issubdtype(sub.dtype, np.floating):
            finite = sub[np.isfinite(sub)]
            if len(finite) != len(sub) or not np.all(finite == np.floor(finite)):
                return None
            sub = sub.astype(np.int64)
        uniq, counts = np.unique(sub, return_counts=True)
    except Exception:
        return None
    n_classes = len(uniq)
    if n_classes < 2:
        return None
    if np.any(counts < 2):
        return None
    if n_out < n_classes or n_keep < n_classes:
        return None
    return sub


def compute_train_val_test_split(
    n_samples: int,
    val_split: float = 0.2,
    test_split: float = 0.0,
    shuffle: bool = True,
    seed: Optional[int] = 42,
    stratify: bool = False,
    labels: Any = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Dict[str, Any]]:
    """
    Computes deterministic 2-way or 3-way (Train / Validation / Test) sample indices.
    Carves out the held-out Test set first (if test_split > 0), then Validation from the
    remaining pool (if val_split > 0), matching exact total dataset proportions.
    Gracefully falls back to non-stratified splitting if labels are absent or unsuitable.
    """
    val_r = float(val_split or 0.0)
    test_r = float(test_split or 0.0)
    if val_r < 0.0 or test_r < 0.0 or (val_r + test_r) >= 1.0:
        raise ValueError(
            f"Invalid split ratios: val_split={val_r}, test_split={test_r}. "
            "Both must be >= 0 and their sum must be < 1.0."
        )

    seed_int = int(seed) if (seed is not None and seed != "") else None
    indices = np.arange(n_samples, dtype=np.int64)

    if n_samples == 0:
        return indices, None, None, {
            "total_samples": 0,
            "train_count": 0,
            "val_count": 0,
            "test_count": 0,
            "train_ratio": 0.0,
            "val_ratio": 0.0,
            "test_ratio": 0.0,
            "requested_val_split": val_r,
            "requested_test_split": test_r,
            "seed": seed_int,
            "shuffle": bool(shuffle),
            "stratify_requested": bool(stratify),
            "stratify_applied": False,
            "evaluated_on": "train",
        }

    labels_1d = _extract_stratify_1d(labels, n_samples) if stratify else None
    stratify_applied = False

    remaining_idx = indices
    test_idx: Optional[np.ndarray] = None
    val_idx: Optional[np.ndarray] = None

    # 1. Carve out Test split first
    if test_r > 0.0 and n_samples >= 2:
        n_test = max(1, min(n_samples - 1, int(round(n_samples * test_r))))
        if val_r > 0.0 and (n_samples - n_test) < 2 and n_samples >= 3:
            n_test = max(1, n_samples - 2)
        strat_arr = _resolve_stratify_target(remaining_idx, labels_1d, n_test, bool(shuffle))
        if strat_arr is not None:
            stratify_applied = True
        try:
            remaining_idx, test_idx = train_test_split(
                remaining_idx,
                test_size=n_test,
                shuffle=bool(shuffle),
                random_state=seed_int if shuffle else None,
                stratify=strat_arr,
            )
        except ValueError:
            remaining_idx, test_idx = train_test_split(
                remaining_idx,
                test_size=n_test,
                shuffle=bool(shuffle),
                random_state=seed_int if shuffle else None,
                stratify=None,
            )
            stratify_applied = False

    # 2. Carve out Validation split from remaining pool
    if val_r > 0.0 and len(remaining_idx) >= 2:
        n_val = max(1, min(len(remaining_idx) - 1, int(round(n_samples * val_r))))
        strat_arr = _resolve_stratify_target(remaining_idx, labels_1d, n_val, bool(shuffle))
        if strat_arr is not None:
            stratify_applied = True
        else:
            stratify_applied = False
        val_seed = (seed_int + 1) if (seed_int is not None and test_idx is not None) else seed_int
        try:
            train_idx, val_idx = train_test_split(
                remaining_idx,
                test_size=n_val,
                shuffle=bool(shuffle),
                random_state=val_seed if shuffle else None,
                stratify=strat_arr,
            )
        except ValueError:
            train_idx, val_idx = train_test_split(
                remaining_idx,
                test_size=n_val,
                shuffle=bool(shuffle),
                random_state=val_seed if shuffle else None,
                stratify=None,
            )
            stratify_applied = False
    else:
        train_idx = remaining_idx

    train_count = int(len(train_idx))
    val_count = int(len(val_idx)) if val_idx is not None else 0
    test_count = int(len(test_idx)) if test_idx is not None else 0

    split_info = {
        "total_samples": int(n_samples),
        "train_count": train_count,
        "val_count": val_count,
        "test_count": test_count,
        "train_ratio": round(train_count / n_samples, 4),
        "val_ratio": round(val_count / n_samples, 4),
        "test_ratio": round(test_count / n_samples, 4),
        "requested_val_split": val_r,
        "requested_test_split": test_r,
        "seed": seed_int,
        "shuffle": bool(shuffle),
        "stratify_requested": bool(stratify),
        "stratify_applied": bool(stratify_applied),
        "evaluated_on": "test" if test_idx is not None else ("val" if val_idx is not None else "train"),
    }
    return train_idx, val_idx, test_idx, split_info


def slice_array_or_list(data: Any, idx: np.ndarray) -> Any:
    """Slices a single ndarray or a list of ndarrays (preserving None entries) by index array."""
    if data is None:
        return None
    if isinstance(data, list):
        return [arr[idx] if arr is not None else None for arr in data]
    return data[idx]
