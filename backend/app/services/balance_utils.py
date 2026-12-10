"""
Deterministic class / group distribution balancing utilities for SignalML.

Supports balancing 1D/2D/3D signal arrays across single or multi-column group keys
(e.g. ground-truth labels or metadata/extra columns extracted via Column Split)
using five strategies:
  - undersample: randomly reduce majority groups down to target_count (default: min group size)
  - oversample: randomly duplicate minority groups up to target_count (default: max group size)
  - hybrid: reduce groups > target_count and duplicate groups < target_count (default: median size)
  - signal_jitter: synthesize minority signal variants with relative Gaussian noise + mild amplitude scaling
  - smote: k-NN linear interpolation within each minority group (pure NumPy + scikit-learn)

All strategies return `source_indices` and `is_synthetic` so labels, extra_columns,
and sample_ids stay strictly aligned with zero external dependencies beyond NumPy/scikit-learn.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

VALID_BALANCE_STRATEGIES = ("undersample", "oversample", "hybrid", "signal_jitter", "smote")


def normalize_group_value(val: Any) -> str:
    """Normalizes a scalar label/extra-column value into a clean canonical group token."""
    if val is None:
        return "(Missing)"
    if isinstance(val, (np.floating, float)):
        if np.isnan(val) or np.isinf(val):
            return "(Missing)"
        if float(val).is_integer():
            return str(int(val))
        return f"{float(val):g}"
    if isinstance(val, (np.integer, int)):
        return str(int(val))
    s = str(val).strip()
    return s if s else "(Missing)"


def compute_group_keys(
    columns_data: Dict[str, Sequence[Any]],
    column_names: Sequence[str],
    n_samples: Optional[int] = None,
) -> Tuple[List[str], Dict[str, int]]:
    """
    Builds per-sample composite group keys from one or more columns and computes
    their frequency distribution.
    """
    cols = [str(c).strip() for c in column_names if str(c).strip()]
    if not cols:
        raise ValueError("At least one balance column must be specified.")

    for col in cols:
        if col not in columns_data:
            raise ValueError(f"Balance column '{col}' not found in dataset.")

    inferred_n = n_samples if n_samples is not None else len(columns_data[cols[0]])
    for col in cols:
        if len(columns_data[col]) != inferred_n:
            raise ValueError(
                f"Balance column '{col}' length ({len(columns_data[col])}) does not match sample count ({inferred_n})."
            )

    if len(cols) == 1:
        col_vals = columns_data[cols[0]]
        keys = [normalize_group_value(col_vals[i]) for i in range(inferred_n)]
    else:
        col_lists = [columns_data[c] for c in cols]
        keys = [
            " | ".join(normalize_group_value(col_lists[j][i]) for j in range(len(cols)))
            for i in range(inferred_n)
        ]

    dist: Dict[str, int] = {}
    for k in keys:
        dist[k] = dist.get(k, 0) + 1

    # Deterministic sort by key name
    sorted_dist = {k: dist[k] for k in sorted(dist.keys())}
    return keys, sorted_dist


def _resolve_target_count(
    counts: Sequence[int],
    strategy: str,
    target_count: Optional[int],
) -> int:
    if not counts:
        raise ValueError("Cannot balance an empty dataset.")
    if target_count is not None and int(target_count) > 0:
        return int(target_count)
    if strategy == "undersample":
        return int(min(counts))
    if strategy == "hybrid":
        return max(1, int(round(float(np.median(counts)))))
    # oversample, signal_jitter, smote
    return int(max(counts))


def _synthesize_jitter(
    X_group: np.ndarray,
    group_indices: np.ndarray,
    n_needed: int,
    rng: np.random.Generator,
    noise_std: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Synthesizes `n_needed` signal variants via relative Gaussian noise + mild amplitude scaling."""
    chosen_local = rng.integers(0, len(group_indices), size=n_needed)
    anchors = X_group[chosen_local].astype(np.float64, copy=True)
    parent_idx = group_indices[chosen_local].astype(np.int64)

    if noise_std > 0.0:
        # Per-sample standard deviation along feature/time axes
        axes = tuple(range(1, anchors.ndim)) if anchors.ndim > 1 else None
        if axes:
            sample_std = np.std(anchors, axis=axes, keepdims=True)
            sample_std = np.where(sample_std > 1e-12, sample_std, 1.0)
        else:
            s = float(np.std(anchors))
            sample_std = s if s > 1e-12 else 1.0
        noise = rng.normal(0.0, noise_std, size=anchors.shape) * sample_std
        # Mild amplitude scaling bounded to +/- min(noise_std, 0.25)
        scale_sigma = min(noise_std, 0.25)
        scale_shape = (n_needed,) + (1,) * (anchors.ndim - 1)
        scales = 1.0 + rng.normal(0.0, scale_sigma, size=scale_shape)
        scales = np.clip(scales, 0.5, 1.5)
        synth = anchors * scales + noise
    else:
        synth = anchors

    return synth.astype(X_group.dtype, copy=False), parent_idx


def _synthesize_smote(
    X_group: np.ndarray,
    group_indices: np.ndarray,
    n_needed: int,
    rng: np.random.Generator,
    k_neighbors: int,
    noise_std: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Synthesizes `n_needed` minority samples via k-NN linear interpolation (SMOTE)."""
    n_grp = len(group_indices)
    if n_grp < 2:
        # Cannot interpolate with a single point; fall back to jitter/duplication
        return _synthesize_jitter(X_group, group_indices, n_needed, rng, noise_std=noise_std)

    orig_shape = X_group.shape[1:]
    X_flat = np.nan_to_num(
        X_group.reshape(n_grp, -1).astype(np.float64, copy=False),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    k_eff = min(max(1, int(k_neighbors)), n_grp - 1)

    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean")
    nn.fit(X_flat)
    _, indices = nn.kneighbors(X_flat)
    # Column 0 is the point itself; columns 1..k_eff are its nearest neighbors
    neighbor_indices = indices[:, 1:]

    anchor_local = rng.integers(0, n_grp, size=n_needed)
    nbr_slot = rng.integers(0, k_eff, size=n_needed)
    nbr_local = neighbor_indices[anchor_local, nbr_slot]
    alphas = rng.random(size=(n_needed, 1))

    synth_flat = X_flat[anchor_local] + alphas * (X_flat[nbr_local] - X_flat[anchor_local])
    synth = synth_flat.reshape((n_needed,) + orig_shape).astype(X_group.dtype, copy=False)
    parent_idx = group_indices[anchor_local].astype(np.int64)
    return synth, parent_idx


def make_unique_sample_ids(
    base_sample_ids: Sequence[str],
    source_indices: np.ndarray,
    is_synthetic: np.ndarray,
) -> List[str]:
    """
    Produces unique sample IDs aligned with `source_indices`:
    first occurrence keeps the original sample_id; duplicates/synthetics get
    deterministic `__dup{k}` or `__syn{k}` suffixes.
    """
    seen_counts: Dict[str, int] = {}
    used_ids: set = set()
    out: List[str] = []
    for pos, src_i in enumerate(source_indices):
        raw_id = str(base_sample_ids[int(src_i)])
        syn = bool(is_synthetic[pos])
        cnt = seen_counts.get(raw_id, 0)
        seen_counts[raw_id] = cnt + 1
        if cnt == 0 and not syn and raw_id not in used_ids:
            candidate = raw_id
        else:
            prefix = "__syn" if syn else "__dup"
            suffix_num = cnt if cnt > 0 else 1
            candidate = f"{raw_id}{prefix}{suffix_num}"
            while candidate in used_ids:
                suffix_num += 1
                candidate = f"{raw_id}{prefix}{suffix_num}"
        used_ids.add(candidate)
        out.append(candidate)
    return out


def balance_samples(
    X: np.ndarray,
    group_keys: Sequence[str],
    strategy: str = "undersample",
    target_count: Optional[int] = None,
    seed: Optional[int] = 42,
    noise_std: float = 0.01,
    k_neighbors: int = 5,
    shuffle: bool = True,
) -> Dict[str, Any]:
    """
    Balances sample array `X` across `group_keys` using the requested strategy.

    Returns a dictionary containing:
      - X_balanced: np.ndarray
      - source_indices: np.ndarray (int64, maps each output row to an original row index)
      - is_synthetic: np.ndarray (bool)
      - balanced_group_keys: List[str]
      - before_distribution: Dict[str, int]
      - after_distribution: Dict[str, int]
      - target_count: int
      - strategy: str
      - n_before: int
      - n_after: int
      - n_synthetic: int
      - n_duplicated: int
    """
    X_arr = np.asarray(X)
    n_samples = int(X_arr.shape[0])
    if n_samples == 0:
        raise ValueError("Cannot balance an empty dataset (0 samples).")
    if len(group_keys) != n_samples:
        raise ValueError(
            f"group_keys length ({len(group_keys)}) does not match X sample count ({n_samples})."
        )

    strat = str(strategy or "undersample").strip().lower()
    if strat not in VALID_BALANCE_STRATEGIES:
        raise ValueError(
            f"Unsupported balance strategy '{strategy}'. Expected one of: {', '.join(VALID_BALANCE_STRATEGIES)}."
        )

    if noise_std < 0.0:
        raise ValueError("noise_std must be >= 0.0.")
    if k_neighbors < 1:
        raise ValueError("k_neighbors must be >= 1.")

    # Group row indices deterministically by sorted group key
    groups: Dict[str, List[int]] = {}
    for i, gk in enumerate(group_keys):
        key = str(gk)
        groups.setdefault(key, []).append(i)

    if len(groups) < 2 and target_count is None:
        raise ValueError("Dataset has fewer than 2 distinct groups; nothing to balance unless target_count is specified.")

    sorted_keys = sorted(groups.keys())
    before_dist = {k: len(groups[k]) for k in sorted_keys}
    resolved_target = _resolve_target_count(list(before_dist.values()), strat, target_count)

    rng = np.random.default_rng(int(seed) if seed is not None else None)

    out_X_parts: List[np.ndarray] = []
    out_src_parts: List[np.ndarray] = []
    out_syn_parts: List[np.ndarray] = []
    out_keys: List[str] = []
    n_synthetic_total = 0
    n_duplicated_total = 0

    for k in sorted_keys:
        idx_arr = np.asarray(groups[k], dtype=np.int64)
        cnt = len(idx_arr)

        if strat == "undersample":
            if cnt > resolved_target:
                chosen = rng.choice(idx_arr, size=resolved_target, replace=False)
                chosen.sort()
            else:
                chosen = idx_arr
            out_X_parts.append(X_arr[chosen])
            out_src_parts.append(chosen)
            out_syn_parts.append(np.zeros(len(chosen), dtype=bool))
            out_keys.extend([k] * len(chosen))

        elif strat == "oversample":
            if cnt < resolved_target:
                n_extra = resolved_target - cnt
                extra_idx = rng.choice(idx_arr, size=n_extra, replace=True)
                combined = np.concatenate([idx_arr, extra_idx])
                n_duplicated_total += n_extra
            elif target_count is not None and cnt > resolved_target:
                combined = rng.choice(idx_arr, size=resolved_target, replace=False)
                combined.sort()
            else:
                combined = idx_arr
            out_X_parts.append(X_arr[combined])
            out_src_parts.append(combined)
            out_syn_parts.append(np.zeros(len(combined), dtype=bool))
            out_keys.extend([k] * len(combined))

        elif strat == "hybrid":
            if cnt > resolved_target:
                chosen = rng.choice(idx_arr, size=resolved_target, replace=False)
                chosen.sort()
            elif cnt < resolved_target:
                n_extra = resolved_target - cnt
                extra_idx = rng.choice(idx_arr, size=n_extra, replace=True)
                chosen = np.concatenate([idx_arr, extra_idx])
                n_duplicated_total += n_extra
            else:
                chosen = idx_arr
            out_X_parts.append(X_arr[chosen])
            out_src_parts.append(chosen)
            out_syn_parts.append(np.zeros(len(chosen), dtype=bool))
            out_keys.extend([k] * len(chosen))

        elif strat in ("signal_jitter", "smote"):
            if cnt > resolved_target:
                chosen = rng.choice(idx_arr, size=resolved_target, replace=False)
                chosen.sort()
                out_X_parts.append(X_arr[chosen])
                out_src_parts.append(chosen)
                out_syn_parts.append(np.zeros(len(chosen), dtype=bool))
                out_keys.extend([k] * len(chosen))
            elif cnt < resolved_target:
                n_needed = resolved_target - cnt
                X_grp = X_arr[idx_arr]
                if strat == "smote":
                    synth_X, synth_parents = _synthesize_smote(
                        X_grp, idx_arr, n_needed, rng, k_neighbors=k_neighbors, noise_std=noise_std
                    )
                else:
                    synth_X, synth_parents = _synthesize_jitter(
                        X_grp, idx_arr, n_needed, rng, noise_std=noise_std
                    )
                out_X_parts.append(X_grp)
                out_X_parts.append(synth_X)
                out_src_parts.append(idx_arr)
                out_src_parts.append(synth_parents)
                out_syn_parts.append(np.zeros(cnt, dtype=bool))
                out_syn_parts.append(np.ones(n_needed, dtype=bool))
                out_keys.extend([k] * (cnt + n_needed))
                n_synthetic_total += n_needed
            else:
                out_X_parts.append(X_arr[idx_arr])
                out_src_parts.append(idx_arr)
                out_syn_parts.append(np.zeros(cnt, dtype=bool))
                out_keys.extend([k] * cnt)

    X_bal = np.concatenate(out_X_parts, axis=0)
    src_bal = np.concatenate(out_src_parts, axis=0)
    syn_bal = np.concatenate(out_syn_parts, axis=0)

    if shuffle and len(src_bal) > 1:
        perm = rng.permutation(len(src_bal))
        X_bal = X_bal[perm]
        src_bal = src_bal[perm]
        syn_bal = syn_bal[perm]
        out_keys = [out_keys[int(i)] for i in perm]

    after_dist: Dict[str, int] = {}
    for k in out_keys:
        after_dist[k] = after_dist.get(k, 0) + 1
    after_dist = {k: after_dist[k] for k in sorted(after_dist.keys())}

    return {
        "X_balanced": X_bal,
        "source_indices": src_bal,
        "is_synthetic": syn_bal,
        "balanced_group_keys": out_keys,
        "before_distribution": before_dist,
        "after_distribution": after_dist,
        "target_count": int(resolved_target),
        "strategy": strat,
        "seed": int(seed) if seed is not None else None,
        "n_before": n_samples,
        "n_after": int(len(src_bal)),
        "n_synthetic": int(n_synthetic_total),
        "n_duplicated": int(n_duplicated_total),
    }
