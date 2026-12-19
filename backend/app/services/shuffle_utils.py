"""
Stateless NumPy utilities for deterministic N-pass dataset row shuffling.

Supports three shuffling modes over an optional active slice [preserve_head : n_samples - preserve_tail]:
  - "full": standard full permutation repeated n_shuffles times.
  - "within_groups": shuffles rows within each group key (and optionally shuffles group order).
  - "block": splits the active slice into contiguous blocks of block_size and shuffles block order
    (and optionally shuffles rows inside each block).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence
import numpy as np


VALID_SHUFFLE_MODES = ("full", "within_groups", "block")


def _normalize_group_key(val: Any) -> str:
    """Normalizes arbitrary scalar group values to a stable string key."""
    if val is None:
        return ""
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode("utf-8", errors="replace")
    if isinstance(val, (float, np.floating)):
        if np.isnan(val):
            return "__nan__"
        if float(val).is_integer():
            return str(int(val))
        return str(float(val))
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    return str(val)


def _validate_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    try:
        ival = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}.") from exc
    if str(value).strip() != str(ival) and not isinstance(value, (int, np.integer)):
        if float(value) != ival:
            raise ValueError(f"{name} must be an integer, got {value!r}.")
    return ival


def _run_shuffle_passes(
    active_len: int,
    n_shuffles: int,
    rng: np.random.Generator,
    mode: str,
    active_group_keys: Optional[List[str]],
    shuffle_group_order: bool,
    block_size: int,
    shuffle_within_blocks: bool,
) -> np.ndarray:
    """Applies n_shuffles sequential permutation passes to local indices [0 .. active_len - 1]."""
    perm = np.arange(active_len, dtype=np.int64)
    if active_len <= 1:
        return perm

    if mode == "block":
        # Partition into contiguous blocks once so block membership stays intact
        # across all n_shuffles passes even when active_len % block_size != 0.
        blocks: List[np.ndarray] = [
            perm[i : i + block_size]
            for i in range(0, active_len, block_size)
        ]
        for _ in range(n_shuffles):
            block_order = rng.permutation(len(blocks))
            next_blocks: List[np.ndarray] = []
            for b_idx in block_order:
                blk = blocks[int(b_idx)]
                if shuffle_within_blocks and len(blk) > 1:
                    blk = blk[rng.permutation(len(blk))]
                next_blocks.append(blk)
            blocks = next_blocks
        return np.concatenate(blocks, axis=0).astype(np.int64, copy=False)

    for _ in range(n_shuffles):
        if mode == "full":
            perm = perm[rng.permutation(active_len)]
        elif mode == "within_groups":
            assert active_group_keys is not None
            # Group current positions according to each element's original group key
            grouped_positions: Dict[str, List[int]] = {}
            group_order: List[str] = []
            for pos, orig_local_idx in enumerate(perm):
                key = active_group_keys[int(orig_local_idx)]
                if key not in grouped_positions:
                    grouped_positions[key] = []
                    group_order.append(key)
                grouped_positions[key].append(pos)

            if shuffle_group_order:
                order_perm = rng.permutation(len(group_order))
                rebuilt: List[int] = []
                for g_idx in order_perm:
                    positions = grouped_positions[group_order[int(g_idx)]]
                    arr_pos = np.asarray(positions, dtype=np.int64)
                    member_vals = perm[arr_pos]
                    if len(member_vals) > 1:
                        member_vals = member_vals[rng.permutation(len(member_vals))]
                    rebuilt.extend(member_vals.tolist())
                perm = np.asarray(rebuilt, dtype=np.int64)
            else:
                next_perm = perm.copy()
                for key in group_order:
                    positions = grouped_positions[key]
                    if len(positions) <= 1:
                        continue
                    arr_pos = np.asarray(positions, dtype=np.int64)
                    member_vals = perm[arr_pos]
                    next_perm[arr_pos] = member_vals[rng.permutation(len(member_vals))]
                perm = next_perm

    return perm


def compute_shuffle_permutation(
    n_samples: int,
    n_shuffles: int = 1,
    seed: Optional[int] = 42,
    mode: str = "full",
    group_keys: Optional[Sequence[Any]] = None,
    shuffle_group_order: bool = False,
    block_size: int = 10,
    shuffle_within_blocks: bool = False,
    preserve_head: int = 0,
    preserve_tail: int = 0,
    avoid_identity: bool = False,
) -> Dict[str, Any]:
    """
    Computes a deterministic row permutation over n_samples using a single NumPy RNG stream
    across all n_shuffles sequential passes.

    Args:
        n_samples: Total number of rows (>= 0).
        n_shuffles: Number of sequential shuffle passes (1..10000).
        seed: Non-negative integer RNG seed, or None for unseeded entropy.
        mode: One of "full", "within_groups", or "block".
        group_keys: Sequence of length n_samples required when mode == "within_groups".
        shuffle_group_order: When mode == "within_groups", also shuffle order of groups.
        block_size: Block length (>= 2) used when mode == "block".
        shuffle_within_blocks: When mode == "block", also shuffle rows inside each block.
        preserve_head: Number of leading rows to leave fixed in place.
        preserve_tail: Number of trailing rows to leave fixed in place.
        avoid_identity: If True and active slice length > 1, retry up to 16 times if the
            resulting permutation equals np.arange(n_samples).

    Returns:
        Dictionary containing `permutation` (int64 ndarray) and shuffle diagnostics.
    """
    n_samples_int = _validate_int("n_samples", n_samples)
    if n_samples_int < 0:
        raise ValueError(f"n_samples must be >= 0, got {n_samples_int}.")

    n_shuffles_int = _validate_int("n_shuffles", n_shuffles)
    if n_shuffles_int < 1 or n_shuffles_int > 10000:
        raise ValueError(f"n_shuffles must be between 1 and 10000, got {n_shuffles_int}.")

    norm_mode = str(mode or "").strip().lower()
    if norm_mode not in VALID_SHUFFLE_MODES:
        raise ValueError(
            f"Invalid shuffle mode {mode!r}. Must be one of: {', '.join(VALID_SHUFFLE_MODES)}."
        )

    block_size_int = _validate_int("block_size", block_size)
    if block_size_int < 2:
        raise ValueError(f"block_size must be >= 2, got {block_size_int}.")

    head_int = _validate_int("preserve_head", preserve_head)
    tail_int = _validate_int("preserve_tail", preserve_tail)
    if head_int < 0:
        raise ValueError(f"preserve_head must be >= 0, got {head_int}.")
    if tail_int < 0:
        raise ValueError(f"preserve_tail must be >= 0, got {tail_int}.")
    if head_int + tail_int > n_samples_int:
        raise ValueError(
            f"preserve_head ({head_int}) + preserve_tail ({tail_int}) "
            f"cannot exceed n_samples ({n_samples_int})."
        )

    if seed is None or seed == "":
        seed_val: Optional[int] = None
    else:
        seed_val = _validate_int("seed", seed)
        if seed_val < 0:
            raise ValueError(f"seed must be >= 0 or None, got {seed_val}.")

    start = head_int
    end = n_samples_int - tail_int
    active_len = end - start

    active_group_keys: Optional[List[str]] = None
    group_count: Optional[int] = None
    if norm_mode == "within_groups":
        if group_keys is None:
            raise ValueError("group_keys is required when mode='within_groups'.")
        if len(group_keys) != n_samples_int:
            raise ValueError(
                f"group_keys length ({len(group_keys)}) must match n_samples ({n_samples_int})."
            )
        active_group_keys = [_normalize_group_key(k) for k in group_keys[start:end]]
        group_count = len(set(active_group_keys))

    identity = np.arange(n_samples_int, dtype=np.int64)
    rng = np.random.default_rng(seed_val)

    max_attempts = 17 if (avoid_identity and active_len > 1) else 1
    perm = identity.copy()
    for _ in range(max_attempts):
        active_perm = _run_shuffle_passes(
            active_len=active_len,
            n_shuffles=n_shuffles_int,
            rng=rng,
            mode=norm_mode,
            active_group_keys=active_group_keys,
            shuffle_group_order=bool(shuffle_group_order),
            block_size=block_size_int,
            shuffle_within_blocks=bool(shuffle_within_blocks),
        )
        candidate = identity.copy()
        if active_len > 0:
            candidate[start:end] = active_perm + start
        perm = candidate
        if not (avoid_identity and active_len > 1 and np.array_equal(perm, identity)):
            break

    if n_samples_int > 0:
        disp = np.abs(perm - identity)
        moved_count = int(np.sum(perm != identity))
        fixed_points = int(n_samples_int - moved_count)
        displacement_mean = round(float(np.mean(disp)), 4)
        is_identity = bool(moved_count == 0)
    else:
        moved_count = 0
        fixed_points = 0
        displacement_mean = 0.0
        is_identity = True

    return {
        "permutation": perm.astype(np.int64, copy=False),
        "n_shuffles": n_shuffles_int,
        "seed": seed_val,
        "mode": norm_mode,
        "n_samples": n_samples_int,
        "moved_count": moved_count,
        "fixed_points": fixed_points,
        "displacement_mean": displacement_mean,
        "is_identity": is_identity,
        "preserve_head": head_int,
        "preserve_tail": tail_int,
        "block_size": block_size_int if norm_mode == "block" else None,
        "group_count": group_count,
    }


def apply_permutation_to_array(arr: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """Applies a 1D int64 row permutation to a 1D, 2D, or 3D (or N-D) NumPy array along axis 0."""
    target = np.asarray(arr)
    idx = np.asarray(perm, dtype=np.int64).reshape(-1)
    if target.ndim == 0:
        return target
    if target.shape[0] != len(idx):
        raise ValueError(
            f"Array leading dimension ({target.shape[0]}) does not match permutation length ({len(idx)})."
        )
    return target[idx]
