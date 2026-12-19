"""Literature-standard density-based and partition clustering quality metrics.

Pure NumPy / SciPy / scikit-learn implementation with zero extra dependencies.
Every returned metric is guaranteed to be a finite Python ``float`` (rounded to
4 decimal places) or ``None`` — never ``NaN``, ``±Inf``, or NumPy scalar types.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist
from scipy.special import logsumexp
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)

_EPS = 1e-12
_SILHOUETTE_SUBSAMPLE_THRESHOLD = 5000


def _safe_round(value: Any, decimals: int = 4) -> Optional[float]:
    """Convert numeric scalar to rounded finite Python float, or None."""
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    r = round(f, decimals)
    if r == 0.0:
        return 0.0
    return float(r)


def _sanitize_inputs(X: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return contiguous float64 2D feature matrix and 1D int64 label array."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(-1, 1)
    elif X_arr.ndim > 2:
        X_arr = X_arr.reshape(X_arr.shape[0], -1)
    if X_arr.size > 0 and not np.all(np.isfinite(X_arr)):
        X_arr = np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0)

    labels_arr = np.asarray(labels)
    if labels_arr.ndim != 1:
        labels_arr = labels_arr.ravel()
    if labels_arr.dtype.kind not in ("i", "u"):
        try:
            labels_arr = labels_arr.astype(np.int64)
        except (TypeError, ValueError):
            labels_arr = np.array(
                [int(round(float(v))) if np.isfinite(float(v)) else -1 for v in labels_arr],
                dtype=np.int64,
            )
    else:
        labels_arr = labels_arr.astype(np.int64, copy=False)

    if X_arr.shape[0] != labels_arr.shape[0]:
        return np.empty((0, X_arr.shape[1] if X_arr.ndim == 2 else 0), dtype=np.float64), np.empty(0, dtype=np.int64)
    return X_arr, labels_arr


def _stratified_subsample(
    X: np.ndarray,
    labels: np.ndarray,
    max_samples: int,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministically subsample (X, labels) preserving label proportions."""
    n = len(labels)
    if max_samples is None or max_samples <= 0 or n <= max_samples:
        return X, labels

    rng = np.random.default_rng(seed)
    unique_labels, counts = np.unique(labels, return_counts=True)
    n_classes = len(unique_labels)

    if n_classes >= max_samples:
        chosen = rng.choice(n, size=max_samples, replace=False)
        chosen.sort()
        return X[chosen], labels[chosen]

    raw_quotas = (counts.astype(np.float64) / float(n)) * float(max_samples)
    alloc = np.maximum(1, np.floor(raw_quotas).astype(np.int64))
    alloc = np.minimum(alloc, counts)

    # Trim if minimum-1 guarantee pushed sum above max_samples.
    while int(alloc.sum()) > max_samples:
        eligible = np.where(alloc > 1)[0]
        if len(eligible) == 0:
            break
        idx = eligible[int(np.argmax(alloc[eligible]))]
        alloc[idx] -= 1

    # Distribute remaining budget by largest fractional remainder.
    remainder = int(max_samples - alloc.sum())
    if remainder > 0:
        frac = raw_quotas - alloc
        order = np.argsort(-frac, kind="stable")
        for idx in order:
            if remainder <= 0:
                break
            cap = int(counts[idx] - alloc[idx])
            if cap <= 0:
                continue
            add = min(cap, remainder)
            alloc[idx] += add
            remainder -= add

    chosen_parts = []
    for cls, k in zip(unique_labels, alloc):
        if k <= 0:
            continue
        cls_idx = np.flatnonzero(labels == cls)
        if k >= len(cls_idx):
            chosen_parts.append(cls_idx)
        else:
            chosen_parts.append(rng.choice(cls_idx, size=int(k), replace=False))

    if not chosen_parts:
        return X[:0], labels[:0]
    chosen = np.concatenate(chosen_parts)
    chosen.sort()
    return X[chosen], labels[chosen]


def _all_points_core_distances(dist_matrix: np.ndarray, dim: int) -> np.ndarray:
    """Compute DBCV all-points core distances in log-space via logsumexp.

    Avoids float64 overflow/underflow for high-dimensional signal waveforms
    (e.g., d = 256..2000) where raising distances to ``-d`` overflows directly.
    """
    n_i = dist_matrix.shape[0]
    d = float(max(dim, 1))
    # Extract the (n_i - 1) off-diagonal distances for each row.
    mask = ~np.eye(n_i, dtype=bool)
    off_diag = dist_matrix[mask].reshape(n_i, n_i - 1)
    log_dists = np.log(np.maximum(off_diag, _EPS))
    log_core = -(1.0 / d) * (logsumexp(-d * log_dists, axis=1) - math.log(n_i - 1))
    log_core = np.clip(log_core, math.log(_EPS), 700.0)
    return np.exp(log_core)


def compute_dbcv(
    X: np.ndarray,
    labels: np.ndarray,
    max_samples: int = 1500,
    seed: int = 42,
) -> Optional[float]:
    """Compute DBCV (Moulavi et al., SDM 2014). Range [-1, 1], higher is better."""
    X_arr, labels_arr = _sanitize_inputs(X, labels)
    if len(labels_arr) < 4 or X_arr.shape[1] == 0:
        return None

    X_sub, labels_sub = _stratified_subsample(X_arr, labels_arr, max_samples=max_samples, seed=seed)
    n_total = len(labels_sub)
    if n_total < 4:
        return None

    # Strictly identical rows carry zero geometric information.
    if not np.any(X_sub != X_sub[0]):
        return None

    unique_clusters = [int(c) for c in np.unique(labels_sub) if c != -1]
    valid_clusters = []
    for c in unique_clusters:
        idx = np.flatnonzero(labels_sub == c)
        if len(idx) >= 2:
            valid_clusters.append((c, idx))

    if len(valid_clusters) < 2:
        return None

    dim = X_sub.shape[1]
    cluster_points = []
    cluster_cores = []
    cluster_internal_idx = []
    cluster_dsc = []
    cluster_sizes = []

    try:
        for _, idx in valid_clusters:
            Xi = X_sub[idx]
            n_i = len(idx)
            d_ii = cdist(Xi, Xi, metric="euclidean")
            core_i = _all_points_core_distances(d_ii, dim)

            mrd_ii = np.maximum(d_ii, np.maximum(core_i[:, None], core_i[None, :]))
            mrd_ii = np.maximum(mrd_ii, _EPS)
            np.fill_diagonal(mrd_ii, 0.0)

            mst = minimum_spanning_tree(mrd_ii).tocoo()
            if mst.nnz == 0:
                return None

            rows = mst.row
            cols = mst.col
            weights = mst.data
            deg = np.zeros(n_i, dtype=np.int64)
            np.add.at(deg, rows, 1)
            np.add.at(deg, cols, 1)

            is_internal = deg > 1
            internal_edge_mask = is_internal[rows] & is_internal[cols]
            if np.any(internal_edge_mask):
                dsc_i = float(np.max(weights[internal_edge_mask]))
                int_nodes = np.flatnonzero(is_internal)
            else:
                dsc_i = float(np.max(weights))
                int_nodes = np.flatnonzero(is_internal) if np.any(is_internal) else np.arange(n_i)

            cluster_points.append(Xi)
            cluster_cores.append(core_i)
            cluster_internal_idx.append(int_nodes)
            cluster_dsc.append(dsc_i)
            cluster_sizes.append(n_i)

        k = len(valid_clusters)
        dspc_matrix = np.full((k, k), np.inf, dtype=np.float64)
        for i in range(k):
            int_i = cluster_internal_idx[i]
            Xi_int = cluster_points[i][int_i]
            ci_int = cluster_cores[i][int_i]
            for j in range(i + 1, k):
                int_j = cluster_internal_idx[j]
                Xj_int = cluster_points[j][int_j]
                cj_int = cluster_cores[j][int_j]
                d_ij = cdist(Xi_int, Xj_int, metric="euclidean")
                mrd_ij = np.maximum(d_ij, np.maximum(ci_int[:, None], cj_int[None, :]))
                mrd_ij = np.maximum(mrd_ij, _EPS)
                min_ij = float(np.min(mrd_ij))
                dspc_matrix[i, j] = min_ij
                dspc_matrix[j, i] = min_ij

        dbcv = 0.0
        for i in range(k):
            dspc_i = float(np.min(dspc_matrix[i]))
            dsc_i = cluster_dsc[i]
            denom = max(dspc_i, dsc_i)
            if not math.isfinite(denom) or denom <= 0.0:
                vc_i = 0.0
            else:
                vc_i = (dspc_i - dsc_i) / denom
            dbcv += (float(cluster_sizes[i]) / float(n_total)) * vc_i

        dbcv = float(np.clip(dbcv, -1.0, 1.0))
        return _safe_round(dbcv, 4)
    except Exception:
        return None


def compute_s_dbw(
    X: np.ndarray,
    labels: np.ndarray,
    max_samples: int = 2500,
    seed: int = 42,
) -> Optional[float]:
    """Compute S_Dbw (Halkidi & Vazirgiannis, ICDM 2001). Range [0, inf), lower is better."""
    X_arr, labels_arr = _sanitize_inputs(X, labels)
    if len(labels_arr) < 3 or X_arr.shape[1] == 0:
        return None

    mask = labels_arr != -1
    X_v = X_arr[mask]
    labels_v = labels_arr[mask]
    if len(labels_v) < 3:
        return None

    X_v, labels_v = _stratified_subsample(X_v, labels_v, max_samples=max_samples, seed=seed)
    unique_clusters = np.unique(labels_v)
    k = len(unique_clusters)
    if k < 2 or len(labels_v) <= k:
        return None

    try:
        var_x = np.var(X_v, axis=0, ddof=0)
        norm_var_x = float(np.linalg.norm(var_x))
        if not math.isfinite(norm_var_x) or norm_var_x <= _EPS:
            return None

        clusters = []
        centers = []
        norm_var_c = []
        for c in unique_clusters:
            Xc = X_v[labels_v == c]
            clusters.append(Xc)
            centers.append(np.mean(Xc, axis=0))
            vc = np.var(Xc, axis=0, ddof=0)
            norm_var_c.append(float(np.linalg.norm(vc)))

        scat = float(np.mean([nvc / norm_var_x for nvc in norm_var_c]))
        stdev = float(math.sqrt(sum(norm_var_c)) / float(k))
        if not math.isfinite(stdev) or stdev <= _EPS:
            return None

        # Density at each cluster center within radius `stdev`.
        center_dens = []
        for Xc, mu in zip(clusters, centers):
            dists = np.linalg.norm(Xc - mu, axis=1)
            center_dens.append(int(np.sum(dists <= stdev)))

        dens_bw_sum = 0.0
        for i in range(k):
            for j in range(i + 1, k):
                denom = max(center_dens[i], center_dens[j])
                if denom <= 0:
                    continue
                midpoint = 0.5 * (centers[i] + centers[j])
                d_i = np.linalg.norm(clusters[i] - midpoint, axis=1)
                d_j = np.linalg.norm(clusters[j] - midpoint, axis=1)
                dens_mid = int(np.sum(d_i <= stdev)) + int(np.sum(d_j <= stdev))
                dens_bw_sum += float(dens_mid) / float(denom)

        # Multiply by 2 because loop visits unordered pairs (i < j).
        dens_bw = (2.0 * dens_bw_sum) / float(k * (k - 1))
        val = scat + dens_bw
        if not math.isfinite(val) or val < 0.0:
            return None
        return _safe_round(val, 4)
    except Exception:
        return None


def _farthest_first_representatives(Xc: np.ndarray, centroid: np.ndarray, n_reps: int) -> np.ndarray:
    """Select up to `n_reps` well-spread representatives via farthest-first traversal."""
    n_c = Xc.shape[0]
    r = min(max(1, n_reps), n_c)
    if r == n_c:
        return Xc.copy()

    # First representative: point farthest from the centroid.
    dists_to_centroid = np.linalg.norm(Xc - centroid, axis=1)
    first_idx = int(np.argmax(dists_to_centroid))
    selected = [first_idx]
    min_dists = np.linalg.norm(Xc - Xc[first_idx], axis=1)
    min_dists[first_idx] = -1.0

    for _ in range(1, r):
        next_idx = int(np.argmax(min_dists))
        selected.append(next_idx)
        new_dists = np.linalg.norm(Xc - Xc[next_idx], axis=1)
        min_dists = np.minimum(min_dists, new_dists)
        min_dists[next_idx] = -1.0

    return Xc[selected]


def compute_cdbw(
    X: np.ndarray,
    labels: np.ndarray,
    n_reps: int = 10,
    max_samples: int = 2500,
    seed: int = 42,
) -> Optional[float]:
    """Compute CDbw (Halkidi & Vazirgiannis, TKDD 2008). Range [0, inf), higher is better."""
    X_arr, labels_arr = _sanitize_inputs(X, labels)
    if len(labels_arr) < 3 or X_arr.shape[1] == 0:
        return None

    mask = labels_arr != -1
    X_v = X_arr[mask]
    labels_v = labels_arr[mask]
    if len(labels_v) < 3:
        return None

    X_v, labels_v = _stratified_subsample(X_v, labels_v, max_samples=max_samples, seed=seed)
    unique_clusters = np.unique(labels_v)
    k = len(unique_clusters)
    if k < 2 or len(labels_v) <= k:
        return None

    try:
        norm_var_x = float(np.linalg.norm(np.var(X_v, axis=0, ddof=0)))
        if not math.isfinite(norm_var_x) or norm_var_x <= _EPS:
            return None

        clusters = []
        centroids = []
        cluster_stds = []
        reps_list = []

        for c in unique_clusters:
            Xc = X_v[labels_v == c]
            mu = np.mean(Xc, axis=0)
            std_norm = float(np.linalg.norm(np.std(Xc, axis=0, ddof=0)))
            reps = _farthest_first_representatives(Xc, mu, n_reps=n_reps)
            clusters.append(Xc)
            centroids.append(mu)
            cluster_stds.append(std_norm)
            reps_list.append(reps)

        stdev = float(np.mean(cluster_stds))
        if not math.isfinite(stdev) or stdev <= _EPS:
            return None

        # Intra-cluster density across shrinking radii toward each centroid.
        shrink_factors = (0.0, 0.2, 0.4, 0.6, 0.8)
        intra_dens_levels = []
        for s in shrink_factors:
            level_sum = 0.0
            for Xc, mu, reps in zip(clusters, centroids, reps_list):
                shrunk = reps + s * (mu - reps)
                d_mat = cdist(Xc, shrunk, metric="euclidean")
                rep_dens = np.mean(d_mat <= stdev, axis=0)
                level_sum += float(np.mean(rep_dens))
            intra_dens_levels.append(level_sum / float(k))

        compactness = float(np.mean(intra_dens_levels))
        intra_change = float(
            np.mean([abs(intra_dens_levels[i] - intra_dens_levels[i - 1]) for i in range(1, len(intra_dens_levels))])
        )
        cohesion = compactness / (1.0 + intra_change)

        # Density-weighted inter-cluster separation using closest representatives.
        pair_min_dist = np.full((k, k), np.inf, dtype=np.float64)
        pair_mid_dens = np.zeros((k, k), dtype=np.float64)
        pair_std = np.full((k, k), stdev, dtype=np.float64)

        for i in range(k):
            for j in range(i + 1, k):
                d_reps = cdist(reps_list[i], reps_list[j], metric="euclidean")
                flat_idx = int(np.argmin(d_reps))
                ri, rj = divmod(flat_idx, d_reps.shape[1])
                min_d = float(d_reps[ri, rj])

                midpoint = 0.5 * (reps_list[i][ri] + reps_list[j][rj])
                std_ij = 0.5 * (cluster_stds[i] + cluster_stds[j])
                if std_ij <= _EPS:
                    std_ij = stdev

                n_ij = float(len(clusters[i]) + len(clusters[j]))
                d_ci = np.linalg.norm(clusters[i] - midpoint, axis=1)
                d_cj = np.linalg.norm(clusters[j] - midpoint, axis=1)
                dens_ij = (float(np.sum(d_ci <= std_ij)) + float(np.sum(d_cj <= std_ij))) / n_ij

                pair_min_dist[i, j] = pair_min_dist[j, i] = min_d
                pair_mid_dens[i, j] = pair_mid_dens[j, i] = dens_ij
                pair_std[i, j] = pair_std[j, i] = std_ij

        inter_dens_sum = 0.0
        min_sep_sum = 0.0
        for i in range(k):
            best_norm_sep = np.inf
            for j in range(k):
                if i == j:
                    continue
                norm_sep = pair_min_dist[i, j] / max(2.0 * pair_std[i, j], _EPS)
                inter_dens_sum += norm_sep * pair_mid_dens[i, j]
                if norm_sep < best_norm_sep:
                    best_norm_sep = norm_sep
            if math.isfinite(best_norm_sep):
                min_sep_sum += best_norm_sep

        inter_dens = inter_dens_sum / float(k)
        sep = (min_sep_sum / float(k)) / (1.0 + inter_dens)
        cdbw = compactness * cohesion * sep
        if not math.isfinite(cdbw) or cdbw < 0.0:
            return None
        return _safe_round(cdbw, 4)
    except Exception:
        return None


def compute_dunn_index(
    X: np.ndarray,
    labels: np.ndarray,
    max_samples: int = 2000,
    seed: int = 42,
) -> Optional[float]:
    """Compute Dunn Index (Dunn 1974). Range [0, inf), higher is better."""
    X_arr, labels_arr = _sanitize_inputs(X, labels)
    if len(labels_arr) < 2 or X_arr.shape[1] == 0:
        return None

    mask = labels_arr != -1
    X_v = X_arr[mask]
    labels_v = labels_arr[mask]
    if len(labels_v) < 2:
        return None

    X_v, labels_v = _stratified_subsample(X_v, labels_v, max_samples=max_samples, seed=seed)
    unique_clusters = np.unique(labels_v)
    k = len(unique_clusters)
    if k < 2:
        return None

    try:
        cluster_pts = [X_v[labels_v == c] for c in unique_clusters]
        max_diameter = 0.0
        for pts in cluster_pts:
            if len(pts) < 2:
                continue
            d_intra = cdist(pts, pts, metric="euclidean")
            diam = float(np.max(d_intra))
            if diam > max_diameter:
                max_diameter = diam

        if not math.isfinite(max_diameter) or max_diameter <= _EPS:
            return None

        min_inter = np.inf
        for i in range(k):
            for j in range(i + 1, k):
                d_inter = cdist(cluster_pts[i], cluster_pts[j], metric="euclidean")
                md = float(np.min(d_inter))
                if md < min_inter:
                    min_inter = md

        if not math.isfinite(min_inter) or min_inter < 0.0:
            return None
        return _safe_round(min_inter / max_diameter, 4)
    except Exception:
        return None


def compute_xie_beni_index(X: np.ndarray, labels: np.ndarray) -> Optional[float]:
    """Compute Xie-Beni Index (Xie & Beni 1991). Range [0, inf), lower is better."""
    X_arr, labels_arr = _sanitize_inputs(X, labels)
    if len(labels_arr) < 2 or X_arr.shape[1] == 0:
        return None

    mask = labels_arr != -1
    X_v = X_arr[mask]
    labels_v = labels_arr[mask]
    n_valid = len(labels_v)
    unique_clusters = np.unique(labels_v)
    k = len(unique_clusters)
    if k < 2 or n_valid < 2:
        return None

    try:
        centroids = np.empty((k, X_v.shape[1]), dtype=np.float64)
        wcss = 0.0
        for i, c in enumerate(unique_clusters):
            pts = X_v[labels_v == c]
            mu = np.mean(pts, axis=0)
            centroids[i] = mu
            diff = pts - mu
            wcss += float(np.sum(diff * diff))

        d_cent = cdist(centroids, centroids, metric="sqeuclidean")
        np.fill_diagonal(d_cent, np.inf)
        min_sep_sq = float(np.min(d_cent))
        if not math.isfinite(min_sep_sq) or min_sep_sq <= _EPS:
            return None

        xb = wcss / (float(n_valid) * min_sep_sq)
        if not math.isfinite(xb) or xb < 0.0:
            return None
        return _safe_round(xb, 4)
    except Exception:
        return None


def compute_pbm_index(X: np.ndarray, labels: np.ndarray) -> Optional[float]:
    """Compute PBM Index (Pakhira et al., 2004). Range [0, inf), higher is better."""
    X_arr, labels_arr = _sanitize_inputs(X, labels)
    if len(labels_arr) < 2 or X_arr.shape[1] == 0:
        return None

    mask = labels_arr != -1
    X_v = X_arr[mask]
    labels_v = labels_arr[mask]
    unique_clusters = np.unique(labels_v)
    k = len(unique_clusters)
    if k < 2 or len(labels_v) < 2:
        return None

    try:
        global_center = np.mean(X_v, axis=0)
        e_1 = float(np.sum(np.linalg.norm(X_v - global_center, axis=1)))

        centroids = np.empty((k, X_v.shape[1]), dtype=np.float64)
        e_k = 0.0
        for i, c in enumerate(unique_clusters):
            pts = X_v[labels_v == c]
            mu = np.mean(pts, axis=0)
            centroids[i] = mu
            e_k += float(np.sum(np.linalg.norm(pts - mu, axis=1)))

        if not math.isfinite(e_k) or e_k <= _EPS:
            return None

        d_cent = cdist(centroids, centroids, metric="euclidean")
        d_k = float(np.max(d_cent))
        if not math.isfinite(d_k) or d_k < 0.0:
            return None

        base = (1.0 / float(k)) * (e_1 / e_k) * d_k
        if not math.isfinite(base):
            return None
        pbm = base * base
        if not math.isfinite(pbm) or pbm < 0.0:
            return None
        return _safe_round(pbm, 4)
    except Exception:
        return None


def compute_inertia_wcss(X: np.ndarray, labels: np.ndarray) -> Tuple[Optional[float], Optional[float]]:
    """Compute within-cluster sum of squares (matches KMeans.inertia_) and mean intra-distance."""
    X_arr, labels_arr = _sanitize_inputs(X, labels)
    if len(labels_arr) == 0 or X_arr.shape[1] == 0:
        return None, None

    mask = labels_arr != -1
    X_v = X_arr[mask]
    labels_v = labels_arr[mask]
    n_valid = len(labels_v)
    if n_valid == 0:
        return None, None

    try:
        unique_clusters = np.unique(labels_v)
        sq_dists_sum = 0.0
        dists_sum = 0.0
        for c in unique_clusters:
            pts = X_v[labels_v == c]
            mu = np.mean(pts, axis=0)
            diff = pts - mu
            sq = np.sum(diff * diff, axis=1)
            sq_dists_sum += float(np.sum(sq))
            dists_sum += float(np.sum(np.sqrt(np.maximum(sq, 0.0))))

        wcss = _safe_round(sq_dists_sum, 4)
        mean_intra = _safe_round(dists_sum / float(n_valid), 4)
        return wcss, mean_intra
    except Exception:
        return None, None


def compute_clustering_quality_metrics(
    eval_features: np.ndarray,
    cluster_labels: np.ndarray,
    ground_truth: Optional[np.ndarray] = None,
    algo_lower: str = "",
    confidence: Optional[np.ndarray] = None,
    exclude_noise_silhouette: bool = True,
) -> Dict[str, Optional[float]]:
    """Compute full suite of internal, density-based, partition, and external clustering metrics."""
    X_arr, labels_arr = _sanitize_inputs(eval_features, cluster_labels)
    num_samples = len(labels_arr)

    metrics: Dict[str, Optional[float]] = {
        "silhouette_score": None,
        "silhouette_score_excl_noise": None,
        "silhouette_score_incl_noise": None,
        "adjusted_rand_index": None,
        "normalized_mutual_info": None,
        "davies_bouldin_index": None,
        "calinski_harabasz_score": None,
        "dbcv_score": None,
        "cdbw_score": None,
        "s_dbw_score": None,
        "noise_ratio": None,
        "dunn_index": None,
        "xie_beni_index": None,
        "pbm_index": None,
        "inertia_wcss": None,
        "mean_intra_distance": None,
    }

    if algo_lower == "idec":
        mean_conf: Optional[float] = None
        if confidence is not None and len(confidence) > 0:
            conf_arr = np.asarray(confidence, dtype=np.float64)
            finite_conf = conf_arr[np.isfinite(conf_arr)]
            if len(finite_conf) > 0:
                mean_conf = _safe_round(float(np.mean(finite_conf)), 4)
        metrics["mean_cluster_confidence"] = mean_conf

    if num_samples == 0:
        return metrics

    metrics["noise_ratio"] = _safe_round(float(np.mean(labels_arr == -1)), 4)

    non_noise_mask = labels_arr != -1
    has_noise = bool(np.any(~non_noise_mask))
    valid_labels = labels_arr[non_noise_mask]
    n_valid = int(np.sum(non_noise_mask))
    num_unique_valid = len(np.unique(valid_labels))
    has_features = X_arr.shape[1] > 0

    sil_excl: Optional[float] = None
    if has_features and num_unique_valid >= 2 and n_valid > num_unique_valid:
        X_valid = X_arr[non_noise_mask]
        try:
            if n_valid > _SILHOUETTE_SUBSAMPLE_THRESHOLD:
                sil = silhouette_score(
                    X_valid,
                    valid_labels,
                    sample_size=_SILHOUETTE_SUBSAMPLE_THRESHOLD,
                    random_state=42,
                )
            else:
                sil = silhouette_score(X_valid, valid_labels)
            sil_excl = _safe_round(sil, 4)
        except Exception:
            sil_excl = None

        try:
            metrics["davies_bouldin_index"] = _safe_round(davies_bouldin_score(X_valid, valid_labels), 4)
        except Exception:
            metrics["davies_bouldin_index"] = None

        try:
            metrics["calinski_harabasz_score"] = _safe_round(calinski_harabasz_score(X_valid, valid_labels), 4)
        except Exception:
            metrics["calinski_harabasz_score"] = None

    if has_noise:
        sil_incl: Optional[float] = None
        num_unique_all = len(np.unique(labels_arr))
        if has_features and num_unique_all >= 2 and num_samples > num_unique_all:
            try:
                if num_samples > _SILHOUETTE_SUBSAMPLE_THRESHOLD:
                    sil_all = silhouette_score(
                        X_arr,
                        labels_arr,
                        sample_size=_SILHOUETTE_SUBSAMPLE_THRESHOLD,
                        random_state=42,
                    )
                else:
                    sil_all = silhouette_score(X_arr, labels_arr)
                sil_incl = _safe_round(sil_all, 4)
            except Exception:
                sil_incl = None
    else:
        sil_incl = sil_excl

    metrics["silhouette_score_excl_noise"] = sil_excl
    metrics["silhouette_score_incl_noise"] = sil_incl
    metrics["silhouette_score"] = sil_excl if exclude_noise_silhouette else sil_incl

    if has_features:
        # Density-based metrics.
        metrics["dbcv_score"] = compute_dbcv(X_arr, labels_arr)
        metrics["cdbw_score"] = compute_cdbw(X_arr, labels_arr)
        metrics["s_dbw_score"] = compute_s_dbw(X_arr, labels_arr)

        # Partition / K-Means metrics.
        metrics["dunn_index"] = compute_dunn_index(X_arr, labels_arr)
        metrics["xie_beni_index"] = compute_xie_beni_index(X_arr, labels_arr)
        metrics["pbm_index"] = compute_pbm_index(X_arr, labels_arr)
        wcss, mean_intra = compute_inertia_wcss(X_arr, labels_arr)
        metrics["inertia_wcss"] = wcss
        metrics["mean_intra_distance"] = mean_intra

    # External ground-truth metrics.
    if ground_truth is not None and len(ground_truth) == num_samples:
        gt_arr = np.asarray(ground_truth)
        try:
            gt_unique = len(np.unique(gt_arr))
            cl_unique = len(np.unique(labels_arr))
        except Exception:
            gt_unique = 0
            cl_unique = 0
        if gt_unique >= 2 and cl_unique >= 2:
            try:
                metrics["adjusted_rand_index"] = _safe_round(adjusted_rand_score(gt_arr, labels_arr), 4)
            except Exception:
                metrics["adjusted_rand_index"] = None

            try:
                metrics["normalized_mutual_info"] = _safe_round(normalized_mutual_info_score(gt_arr, labels_arr), 4)
            except Exception:
                metrics["normalized_mutual_info"] = None

    # Final guarantee: strictly finite Python float or None.
    for key, val in list(metrics.items()):
        metrics[key] = _safe_round(val, 4)

    return metrics
