import os
import re
import io
import csv
import json
import uuid
import inspect
import warnings
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np
from scipy.sparse import coo_matrix
from scipy.optimize import curve_fit
from sklearn.cluster import KMeans, DBSCAN, HDBSCAN, OPTICS
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from app.services.clustering_metrics import compute_clustering_quality_metrics
import keras
from app.services.keras_model_builder import KerasModelBuilder, ClusteringLayer

from app.core.responses import sanitize_for_json
from app.core.config import CLUSTERS_DIR, DATASETS_DIR, resolve_storage_path
from app.core.database import get_db_connection
from app.services.data_manager import DataManager
from app.services.feature_extraction import FeatureExtractor
from app.services.environment_info import collect_execution_environment
from datetime import datetime, timezone


def safe_explained_variance(pca_model: Optional[PCA], target_dim: int) -> List[float]:
    """
    Safely extracts explained variance ratio from a fitted PCA model.
    Guarantees no NaNs or Infs, pads with 0.0 up to target_dim if necessary.
    """
    if pca_model is None:
        return [0.0] * target_dim
    evr = getattr(pca_model, "explained_variance_ratio_", None)
    if evr is None or len(evr) == 0:
        return [0.0] * target_dim

    out: List[float] = []
    for v in evr:
        val = float(v)
        if np.isfinite(val) and val >= 0.0:
            out.append(float(round(val, 4)))
        else:
            out.append(0.0)

    while len(out) < target_dim:
        out.append(0.0)
    return out[:target_dim]


def _hdbscan_tree_to_labels_safe(
    single_linkage_tree: np.ndarray,
    min_cluster_size: int,
    cluster_selection_method: str = "eom",
    allow_single_cluster: bool = False,
    cluster_selection_epsilon: float = 0.0,
    max_cluster_size: int = 0,
) -> np.ndarray:
    """
    NumPy 2.x-safe cluster extraction from an HDBSCAN single-linkage tree.
    Works around a scikit-learn 1.9.x Cython bug in
    `sklearn/cluster/_hdbscan/_tree.pyx:traverse_upwards` where a 1-element
    1D ndarray is returned as a C scalar, raising:
    `TypeError: only 0-dimensional arrays can be converted to Python scalars`.
    """
    from sklearn.cluster._hdbscan import _tree

    condensed_tree = _tree._condense_tree(single_linkage_tree, int(min_cluster_size))
    parents = condensed_tree["parent"]
    values = condensed_tree["value"]
    sizes = condensed_tree["cluster_size"]

    smallest_cluster = int(parents.min())
    largest_cluster = int(parents.max())
    num_clusters = largest_cluster - smallest_cluster + 1

    births = np.zeros(num_clusters, dtype=np.float64)
    root_mask = parents == smallest_cluster
    if np.any(root_mask):
        births[0] = float(values[root_mask].min())

    cluster_tree = condensed_tree[sizes > 1]
    children_map: Dict[int, List[int]] = {}
    parent_map: Dict[int, int] = {}
    child_birth_val: Dict[int, float] = {}
    if len(cluster_tree) > 0:
        ct_parents = cluster_tree["parent"]
        ct_children = cluster_tree["child"]
        ct_values = cluster_tree["value"]
        births[ct_children - smallest_cluster] = ct_values
        for p, ch, v in zip(ct_parents.tolist(), ct_children.tolist(), ct_values.tolist()):
            children_map.setdefault(p, []).append(ch)
            parent_map[ch] = p
            child_birth_val[ch] = float(v)

    contrib = (values - births[parents - smallest_cluster]) * sizes
    stability_arr = np.bincount(
        parents - smallest_cluster, weights=contrib, minlength=num_clusters
    )
    stability: Dict[int, float] = {
        smallest_cluster + i: float(stability_arr[i]) for i in range(num_clusters)
    }

    def bfs_descendants(root_node: int) -> List[int]:
        out: List[int] = []
        queue: deque[int] = deque([root_node])
        while queue:
            cur = queue.popleft()
            out.append(cur)
            queue.extend(children_map.get(cur, ()))
        return out

    if cluster_selection_method == "eom":
        node_list = list(range(largest_cluster, smallest_cluster - 1, -1))
        if not allow_single_cluster:
            node_list = [n for n in node_list if n != smallest_cluster]
        cluster_sizes: Dict[int, int] = {}
        if max_cluster_size > 0 and len(cluster_tree) > 0:
            for ch, sz in zip(cluster_tree["child"].tolist(), cluster_tree["cluster_size"].tolist()):
                cluster_sizes[ch] = int(sz)
        is_cluster = {n: True for n in node_list}
        for node in node_list:
            ch_list = children_map.get(node, ())
            subtree_stability = sum(stability[ch] for ch in ch_list)
            if (max_cluster_size > 0 and cluster_sizes.get(node, 0) > max_cluster_size) or (
                subtree_stability > stability[node]
            ):
                is_cluster[node] = False
                stability[node] = subtree_stability
            else:
                for sub_node in bfs_descendants(node):
                    if sub_node != node:
                        is_cluster[sub_node] = False
        clusters = {c for c, flag in is_cluster.items() if flag}
    elif cluster_selection_method == "leaf":
        leaves = {int(x) for x in _tree.get_cluster_tree_leaves(cluster_tree)}
        if not leaves:
            clusters = {smallest_cluster} if allow_single_cluster else set()
        else:
            clusters = leaves
    else:
        raise ValueError(f"Invalid cluster_selection_method: {cluster_selection_method}")

    eps_thresh = float(cluster_selection_epsilon)
    if eps_thresh != 0.0 and len(cluster_tree) > 0:
        root_id = int(cluster_tree["parent"].min())

        def traverse_upwards(leaf: int) -> int:
            cur = leaf
            while True:
                p = parent_map.get(cur)
                if p is None:
                    return cur
                if p == root_id:
                    return p if allow_single_cluster else cur
                p_val = child_birth_val.get(p)
                if p_val is None:
                    return p
                p_eps = (1.0 / p_val) if p_val > 0.0 else np.inf
                if p_eps > eps_thresh:
                    return p
                cur = p

        selected: List[int] = []
        processed: set[int] = set()
        for leaf in sorted(clusters):
            if leaf in processed:
                continue
            val = child_birth_val.get(leaf)
            if val is None:
                selected.append(leaf)
                continue
            leaf_eps = (1.0 / val) if val > 0.0 else np.inf
            if leaf_eps < eps_thresh:
                eps_child = traverse_upwards(leaf)
                selected.append(eps_child)
                for sub_node in bfs_descendants(eps_child):
                    if sub_node != eps_child:
                        processed.add(sub_node)
            else:
                selected.append(leaf)

        selected_set = set(selected)
        final_clusters: set[int] = set()
        for node in selected_set:
            anc = parent_map.get(node)
            has_selected_anc = False
            while anc is not None:
                if anc in selected_set:
                    has_selected_anc = True
                    break
                anc = parent_map.get(anc)
            if not has_selected_anc:
                final_clusters.add(node)
        clusters = final_clusters

    cluster_list = sorted(clusters)
    cluster_label_map = {c: idx for idx, c in enumerate(cluster_list)}
    labels = _tree._do_labelling(
        condensed_tree,
        clusters,
        cluster_label_map,
        allow_single_cluster,
        eps_thresh,
    )
    return np.asarray(labels, dtype=np.intp)


def fit_predict_hdbscan_safe(
    X_proc: np.ndarray,
    *,
    min_cluster_size: int,
    min_samples: Optional[int],
    cluster_selection_epsilon: float = 0.0,
    cluster_selection_method: str = "eom",
    metric: str = "euclidean",
    allow_single_cluster: bool = False,
    max_cluster_size: Optional[int] = None,
) -> np.ndarray:
    """
    Runs scikit-learn HDBSCAN and safely recovers from the NumPy 2.x
    `traverse_upwards` scalar-conversion TypeError when
    `cluster_selection_epsilon > 0`, reusing the already-computed
    `_single_linkage_tree_` without recomputing the MST.
    """
    clusterer = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        cluster_selection_epsilon=cluster_selection_epsilon,
        cluster_selection_method=cluster_selection_method,
        metric=metric,
        allow_single_cluster=allow_single_cluster,
        max_cluster_size=max_cluster_size,
        copy=True,
    )
    try:
        return clusterer.fit_predict(X_proc)
    except TypeError as exc:
        if (
            float(cluster_selection_epsilon) > 0.0
            and "only 0-dimensional arrays can be converted to Python scalars" in str(exc)
            and hasattr(clusterer, "_single_linkage_tree_")
        ):
            return _hdbscan_tree_to_labels_safe(
                clusterer._single_linkage_tree_,
                min_cluster_size=min_cluster_size,
                cluster_selection_method=cluster_selection_method,
                allow_single_cluster=allow_single_cluster,
                cluster_selection_epsilon=cluster_selection_epsilon,
                max_cluster_size=int(max_cluster_size or 0),
            )
        raise


class ClusteringService:
    @staticmethod
    def _find_umap_ab_params(min_dist: float, spread: float = 1.0) -> Tuple[float, float]:
        """Fits smooth curve parameters (a, b) for UMAP low-dimensional similarity."""
        md = float(np.clip(min_dist, 0.0, 0.99))
        sp = max(float(spread), 1e-3)
        try:
            def curve(x: np.ndarray, a: float, b: float) -> np.ndarray:
                return 1.0 / (1.0 + a * np.power(x, 2.0 * b))

            xv = np.linspace(0.0, sp * 3.0, 300)
            yv = np.where(xv < md, 1.0, np.exp(-(xv - md) / sp))
            popt, _ = curve_fit(curve, xv, yv, p0=[1.0, 1.0], maxfev=5000)
            a_val, b_val = float(popt[0]), float(popt[1])
            if np.isfinite(a_val) and np.isfinite(b_val) and a_val > 0 and b_val > 0:
                return a_val, b_val
        except Exception:
            pass
        return 1.5769, 0.8951

    @staticmethod
    def _build_umap_fuzzy_graph(X: np.ndarray, n_neighbors: int, metric: str):
        """Constructs the symmetric fuzzy simplicial set graph via smooth k-NN search."""
        n_samples = X.shape[0]
        k = max(2, min(int(n_neighbors), n_samples - 1))
        nn = NearestNeighbors(n_neighbors=min(k + 1, n_samples), metric=metric)
        nn.fit(X)
        knn_dists, knn_idx = nn.kneighbors(X)

        dists = np.empty((n_samples, k), dtype=np.float64)
        indices = np.empty((n_samples, k), dtype=np.int64)
        for i in range(n_samples):
            mask = knn_idx[i] != i
            row_idx = knn_idx[i][mask][:k]
            row_d = knn_dists[i][mask][:k]
            if len(row_idx) < k:
                pad = k - len(row_idx)
                row_idx = np.concatenate([row_idx, knn_idx[i][:pad]])
                row_d = np.concatenate([row_d, knn_dists[i][:pad]])
            indices[i] = row_idx
            dists[i] = np.maximum(np.nan_to_num(row_d, nan=0.0, posinf=1e6, neginf=0.0), 0.0)

        rho = dists[:, 0]
        target = np.log2(float(k))
        lo = np.zeros(n_samples, dtype=np.float64)
        hi = np.full(n_samples, np.inf, dtype=np.float64)
        mid = np.ones(n_samples, dtype=np.float64)
        diff = np.maximum(dists - rho[:, None], 0.0)

        for _ in range(64):
            psum = np.sum(np.exp(-diff / np.maximum(mid[:, None], 1e-12)), axis=1)
            too_high = psum > target
            hi = np.where(too_high, mid, hi)
            lo = np.where(~too_high, mid, lo)
            mid = np.where(np.isinf(hi), mid * 2.0, 0.5 * (lo + hi))

        sigma = np.maximum(mid, 1e-6)
        weights = np.exp(-diff / sigma[:, None])
        weights = np.nan_to_num(weights, nan=0.0, posinf=1.0, neginf=0.0)

        rows = np.repeat(np.arange(n_samples), k)
        cols = indices.ravel()
        vals = weights.ravel()
        P = coo_matrix((vals, (rows, cols)), shape=(n_samples, n_samples)).tocsr()
        P_T = P.transpose()
        graph = P + P_T - P.multiply(P_T)
        graph.eliminate_zeros()
        return graph

    @staticmethod
    def _builtin_umap(
        X: np.ndarray,
        n_components: int = 2,
        n_neighbors: int = 15,
        min_dist: float = 0.1,
        metric: str = "euclidean",
        random_state: int = 42,
        graph: Optional[Any] = None,
    ) -> np.ndarray:
        """
        Pure NumPy/SciPy/scikit-learn UMAP implementation using fuzzy simplicial sets
        and vectorized SGD layout optimization with attractive/repulsive forces.
        """
        X_arr = np.asarray(X, dtype=np.float64)
        n_samples, feature_dim = X_arr.shape
        seed = int(random_state) if random_state is not None else 42
        rng = np.random.default_rng(seed)

        if graph is None:
            graph = ClusteringService._build_umap_fuzzy_graph(X_arr, n_neighbors, metric)

        coo = graph.tocoo()
        mask_ut = coo.row < coo.col
        heads = coo.row[mask_ut]
        tails = coo.col[mask_ut]
        edge_w = coo.data[mask_ut]

        a, b = ClusteringService._find_umap_ab_params(min_dist=min_dist)

        # PCA initialization scaled to [-10, 10]
        n_pca = min(n_components, n_samples, feature_dim)
        if n_pca >= 1:
            try:
                init_coords = PCA(n_components=n_pca, random_state=seed).fit_transform(X_arr)
                init_coords = np.nan_to_num(init_coords, nan=0.0, posinf=0.0, neginf=0.0)
            except Exception:
                init_coords = rng.normal(0.0, 1.0, size=(n_samples, n_pca))
        else:
            init_coords = np.zeros((n_samples, 0), dtype=np.float64)

        if init_coords.shape[1] < n_components:
            pad = rng.normal(0.0, 1e-2, size=(n_samples, n_components - init_coords.shape[1]))
            init_coords = np.hstack([init_coords, pad])

        max_abs = float(np.max(np.abs(init_coords))) if init_coords.size > 0 else 0.0
        if max_abs > 1e-12:
            Y = (init_coords / max_abs) * 10.0
        else:
            Y = rng.uniform(-10.0, 10.0, size=(n_samples, n_components))
        Y = np.asarray(Y, dtype=np.float64)

        if len(heads) > 0:
            n_epochs = 200 if n_samples <= 1000 else 150
            max_w = float(np.max(edge_w))
            edge_probs = edge_w / max(max_w, 1e-12)
            n_neg = 5

            for ep in range(n_epochs):
                alpha = 1.0 * (1.0 - float(ep) / n_epochs)
                active = rng.random(len(heads)) < edge_probs
                if not np.any(active):
                    continue
                u = heads[active]
                v = tails[active]

                d_uv = Y[u] - Y[v]
                dist_sq = np.sum(d_uv * d_uv, axis=1) + 1e-6
                dist_sq_b = np.power(dist_sq, b)
                grad_coeff = (-2.0 * a * b * np.power(dist_sq, b - 1.0)) / (1.0 + a * dist_sq_b)
                grad = np.clip(grad_coeff[:, None] * d_uv, -4.0, 4.0) * alpha
                np.add.at(Y, u, grad)
                np.add.at(Y, v, -grad)

                u_rep = np.repeat(u, n_neg)
                neg = rng.integers(0, n_samples, size=len(u_rep))
                valid_neg = neg != u_rep
                if np.any(valid_neg):
                    u_r = u_rep[valid_neg]
                    neg_r = neg[valid_neg]
                    d_un = Y[u_r] - Y[neg_r]
                    dsq_r = np.sum(d_un * d_un, axis=1)
                    dsq_r_b = np.power(np.maximum(dsq_r, 1e-8), b)
                    g_r = (2.0 * b) / ((0.001 + dsq_r) * (1.0 + a * dsq_r_b))
                    grad_r = np.clip(g_r[:, None] * d_un, -4.0, 4.0) * alpha
                    np.add.at(Y, u_r, grad_r)

        Y = np.nan_to_num(Y, nan=0.0, posinf=0.0, neginf=0.0)
        if len(Y) > 0:
            Y = Y - np.mean(Y, axis=0, keepdims=True)
        return Y.astype(np.float32)

    @staticmethod
    def _compute_pca_projection(
        X: np.ndarray,
        seed: int
    ) -> Tuple[np.ndarray, np.ndarray, List[float], List[float]]:
        """Computes 2D and 3D PCA projections with edge-case guards."""
        num_samples, feature_dim = X.shape
        total_variance = float(np.var(X, axis=0).sum())
        has_variance = np.isfinite(total_variance) and total_variance > 1e-12

        if not has_variance:
            return (
                np.zeros((num_samples, 2), dtype=np.float32),
                np.zeros((num_samples, 3), dtype=np.float32),
                [0.0, 0.0],
                [0.0, 0.0, 0.0],
            )
        if feature_dim == 1:
            try:
                pca1 = PCA(n_components=1, random_state=seed)
                c1 = np.nan_to_num(pca1.fit_transform(X), nan=0.0, posinf=0.0, neginf=0.0)
                c2d = np.column_stack([c1, np.zeros((num_samples, 1), dtype=np.float32)]).astype(np.float32)
                c3d = np.column_stack([c1, np.zeros((num_samples, 2), dtype=np.float32)]).astype(np.float32)
                return c2d, c3d, [1.0, 0.0], [1.0, 0.0, 0.0]
            except Exception:
                return (
                    np.zeros((num_samples, 2), dtype=np.float32),
                    np.zeros((num_samples, 3), dtype=np.float32),
                    [0.0, 0.0],
                    [0.0, 0.0, 0.0],
                )
        if feature_dim == 2:
            try:
                pca2 = PCA(n_components=2, random_state=seed)
                c2d = np.nan_to_num(pca2.fit_transform(X), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
                var2 = safe_explained_variance(pca2, 2)
                c3d = np.column_stack([c2d, np.zeros((num_samples, 1), dtype=np.float32)]).astype(np.float32)
                return c2d, c3d, var2, var2 + [0.0]
            except Exception:
                return (
                    np.zeros((num_samples, 2), dtype=np.float32),
                    np.zeros((num_samples, 3), dtype=np.float32),
                    [0.0, 0.0],
                    [0.0, 0.0, 0.0],
                )

        try:
            pca2 = PCA(n_components=2, random_state=seed)
            c2d = np.nan_to_num(pca2.fit_transform(X), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            var2 = safe_explained_variance(pca2, 2)
        except Exception:
            c2d = np.zeros((num_samples, 2), dtype=np.float32)
            var2 = [0.0, 0.0]

        if min(num_samples, feature_dim) < 3:
            c3d = np.column_stack([c2d, np.zeros((num_samples, 1), dtype=np.float32)]).astype(np.float32)
            var3 = var2 + [0.0]
        else:
            try:
                pca3 = PCA(n_components=3, random_state=seed)
                c3d = np.nan_to_num(pca3.fit_transform(X), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
                var3 = safe_explained_variance(pca3, 3)
            except Exception:
                c3d = np.column_stack([c2d, np.zeros((num_samples, 1), dtype=np.float32)]).astype(np.float32)
                var3 = var2 + [0.0]

        return c2d, c3d, var2, var3

    @staticmethod
    def _compute_projection(
        matrix: np.ndarray,
        method: str = "pca",
        random_state: int = 42,
        tsne_perplexity: float = 30.0,
        tsne_max_iter: int = 500,
        umap_n_neighbors: int = 15,
        umap_min_dist: float = 0.1,
        reduction_metric: str = "euclidean",
    ) -> Tuple[np.ndarray, np.ndarray, List[float], List[float], Dict[str, Any]]:
        """
        Computes 2D and 3D embeddings via PCA, t-SNE, or UMAP with safe edge-case fallbacks.
        Returns (coords_2d, coords_3d, var_2d, var_3d, reduction_info).
        """
        method_norm = str(method or "pca").strip().lower()
        if method_norm not in ("pca", "tsne", "umap"):
            raise ValueError(
                f"Unsupported reduction method '{method}'. Expected 'pca', 'tsne', or 'umap'."
            )

        X = np.asarray(matrix, dtype=np.float64)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        n_samples, feature_dim = X.shape
        seed = int(random_state) if random_state is not None else 42
        metric = str(reduction_metric or "euclidean").strip().lower() or "euclidean"

        total_variance = float(np.var(X, axis=0).sum()) if n_samples > 0 and feature_dim > 0 else 0.0
        has_variance = np.isfinite(total_variance) and total_variance > 1e-12

        if method_norm == "pca":
            c2d, c3d, var2, var3 = ClusteringService._compute_pca_projection(X, seed)
            return c2d, c3d, var2, var3, {"method": "pca"}

        if method_norm == "tsne":
            if not has_variance:
                return (
                    np.zeros((n_samples, 2), dtype=np.float32),
                    np.zeros((n_samples, 3), dtype=np.float32),
                    [0.0, 0.0],
                    [0.0, 0.0, 0.0],
                    {
                        "method": "tsne",
                        "perplexity": float(round(float(tsne_perplexity), 2)),
                        "max_iter": int(tsne_max_iter),
                        "metric": metric,
                        "kl_divergence_2d": 0.0,
                        "kl_divergence_3d": 0.0,
                    },
                )

            eff_perp = min(float(tsne_perplexity), max(2.0, (n_samples - 1) / 3.0))
            eff_perp = max(1.0, min(eff_perp, max(1.0, float(n_samples) - 1e-3)))

            if n_samples < 4:
                c2d, c3d, _, _ = ClusteringService._compute_pca_projection(X, seed)
                return (
                    c2d,
                    c3d,
                    [0.0, 0.0],
                    [0.0, 0.0, 0.0],
                    {
                        "method": "tsne",
                        "perplexity": float(round(eff_perp, 2)),
                        "max_iter": int(tsne_max_iter),
                        "metric": metric,
                        "kl_divergence_2d": None,
                        "kl_divergence_3d": None,
                    },
                )

            X_in = X
            if feature_dim > 50 and n_samples > 50:
                pre_dim = min(50, n_samples - 1, feature_dim)
                X_in = PCA(n_components=pre_dim, random_state=seed).fit_transform(X)
                X_in = np.nan_to_num(X_in, nan=0.0, posinf=0.0, neginf=0.0)

            tsne_sig = inspect.signature(TSNE.__init__).parameters
            iter_param = "max_iter" if "max_iter" in tsne_sig else "n_iter"
            # scikit-learn's TSNE runs 250 exploration iterations first; >250 ensures a finite kl_divergence_
            fit_iter = max(251, int(tsne_max_iter))

            def _run_tsne(n_comp: int) -> Tuple[np.ndarray, Optional[float]]:
                init_mode = "pca" if min(n_samples, X_in.shape[1]) >= n_comp else "random"
                kwargs_base = {
                    "n_components": n_comp,
                    "perplexity": eff_perp,
                    "metric": metric,
                    "learning_rate": "auto",
                    "random_state": seed,
                    iter_param: fit_iter,
                }
                try:
                    model = TSNE(init=init_mode, **kwargs_base)
                    coords = model.fit_transform(X_in)
                except Exception:
                    model = TSNE(init="random", **kwargs_base)
                    coords = model.fit_transform(X_in)
                coords = np.nan_to_num(coords, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
                kl_raw = getattr(model, "kl_divergence_", None)
                kl_clean = None
                if kl_raw is not None:
                    kl_f = float(kl_raw)
                    if np.isfinite(kl_f) and abs(kl_f) < 1e12:
                        kl_clean = float(round(kl_f, 4))
                return coords, kl_clean

            coords_2d, kl_2d = _run_tsne(2)
            coords_3d, kl_3d = _run_tsne(3)
            return (
                coords_2d,
                coords_3d,
                [0.0, 0.0],
                [0.0, 0.0, 0.0],
                {
                    "method": "tsne",
                    "perplexity": float(round(eff_perp, 2)),
                    "max_iter": int(tsne_max_iter),
                    "metric": metric,
                    "kl_divergence_2d": kl_2d,
                    "kl_divergence_3d": kl_3d,
                },
            )

        # method_norm == "umap"
        try:
            import umap as umap_pkg  # type: ignore
            has_umap_learn = hasattr(umap_pkg, "UMAP")
        except Exception:
            umap_pkg = None
            has_umap_learn = False

        backend_name = "umap-learn" if has_umap_learn else "builtin_umap"

        if not has_variance:
            eff_neighbors = max(2, min(int(umap_n_neighbors), max(2, n_samples - 1)))
            return (
                np.zeros((n_samples, 2), dtype=np.float32),
                np.zeros((n_samples, 3), dtype=np.float32),
                [0.0, 0.0],
                [0.0, 0.0, 0.0],
                {
                    "method": "umap",
                    "n_neighbors": eff_neighbors,
                    "min_dist": float(umap_min_dist),
                    "metric": metric,
                    "backend": backend_name,
                },
            )

        if n_samples < 4:
            eff_neighbors = max(1, min(int(umap_n_neighbors), max(1, n_samples - 1)))
            c2d, c3d, _, _ = ClusteringService._compute_pca_projection(X, seed)
            return (
                c2d,
                c3d,
                [0.0, 0.0],
                [0.0, 0.0, 0.0],
                {
                    "method": "umap",
                    "n_neighbors": eff_neighbors,
                    "min_dist": float(umap_min_dist),
                    "metric": metric,
                    "backend": backend_name,
                },
            )

        eff_neighbors = max(2, min(int(umap_n_neighbors), n_samples - 1))
        if has_umap_learn:
            reducer2 = umap_pkg.UMAP(
                n_components=2,
                n_neighbors=eff_neighbors,
                min_dist=float(umap_min_dist),
                metric=metric,
                random_state=seed,
            )
            coords_2d = np.nan_to_num(reducer2.fit_transform(X), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

            reducer3 = umap_pkg.UMAP(
                n_components=3,
                n_neighbors=eff_neighbors,
                min_dist=float(umap_min_dist),
                metric=metric,
                random_state=seed,
            )
            coords_3d = np.nan_to_num(reducer3.fit_transform(X), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        else:
            fuzzy_graph = ClusteringService._build_umap_fuzzy_graph(X, eff_neighbors, metric)
            coords_2d = ClusteringService._builtin_umap(
                X,
                n_components=2,
                n_neighbors=eff_neighbors,
                min_dist=float(umap_min_dist),
                metric=metric,
                random_state=seed,
                graph=fuzzy_graph,
            )
            coords_3d = ClusteringService._builtin_umap(
                X,
                n_components=3,
                n_neighbors=eff_neighbors,
                min_dist=float(umap_min_dist),
                metric=metric,
                random_state=seed,
                graph=fuzzy_graph,
            )

        return (
            coords_2d,
            coords_3d,
            [0.0, 0.0],
            [0.0, 0.0, 0.0],
            {
                "method": "umap",
                "n_neighbors": eff_neighbors,
                "min_dist": float(umap_min_dist),
                "metric": metric,
                "backend": backend_name,
            },
        )

    @staticmethod
    def _build_points_list(
        num_samples: int,
        cluster_labels: np.ndarray,
        sample_ids: List[str],
        probabilities: Optional[np.ndarray],
        confidence: Optional[np.ndarray],
        uncertainty: Optional[np.ndarray],
        cluster_ids: List[int],
        coords_2d: Optional[np.ndarray],
        coords_3d: Optional[np.ndarray],
        reduction_method: str,
        ground_truth: Optional[np.ndarray],
        cluster_path_labels: Optional[List[str]] = None,
        parent_cluster_paths: Optional[List[str]] = None,
        source_row_indices: Optional[np.ndarray] = None,
    ) -> List[Dict[str, Any]]:
        """Builds serialized point records with both 2D and 3D projection coordinates."""
        def _r4(val: float) -> float:
            return float(round(val, 4)) if np.isfinite(val) else 0.0

        method = str(reduction_method or "pca").strip().lower()
        points: List[Dict[str, Any]] = []
        for i in range(num_samples):
            if coords_3d is not None and i < len(coords_3d):
                x3 = float(coords_3d[i, 0])
                y3 = float(coords_3d[i, 1])
                z3 = float(coords_3d[i, 2])
            else:
                x3 = y3 = z3 = 0.0

            if coords_2d is not None and i < len(coords_2d):
                x2 = float(coords_2d[i, 0])
                y2 = float(coords_2d[i, 1])
            else:
                x2, y2 = x3, y3

            if method == "pca":
                x_val, y_val, z_val = x3, y3, z3
            else:
                x_val, y_val, z_val = x2, y2, z3

            prob_dict: Dict[str, float] = {}
            if probabilities is not None and i < len(probabilities):
                for idx, c in enumerate(cluster_ids):
                    if idx < probabilities.shape[1]:
                        prob_dict[str(c)] = float(round(float(probabilities[i, idx]), 4))

            conf_val = float(round(float(confidence[i]), 4)) if (confidence is not None and i < len(confidence)) else 1.0
            unc_val = float(round(float(uncertainty[i]), 4)) if (uncertainty is not None and i < len(uncertainty)) else 0.0

            pt: Dict[str, Any] = {
                "sample_id": i,
                "input_id": str(sample_ids[i]),
                "cluster": int(cluster_labels[i]),
                "confidence": conf_val,
                "uncertainty": unc_val,
                "probabilities": prob_dict,
                "x": _r4(x_val),
                "y": _r4(y_val),
                "z": _r4(z_val),
                "x_2d": _r4(x2),
                "y_2d": _r4(y2),
                "x_3d": _r4(x3),
                "y_3d": _r4(y3),
                "z_3d": _r4(z3),
            }
            if source_row_indices is not None and i < len(source_row_indices):
                pt["source_row_index"] = int(source_row_indices[i])
            if cluster_path_labels is not None and i < len(cluster_path_labels):
                pt["cluster_path"] = str(cluster_path_labels[i])
            if parent_cluster_paths is not None and i < len(parent_cluster_paths):
                pt["parent_cluster"] = str(parent_cluster_paths[i])
            if ground_truth is not None and i < len(ground_truth):
                gt_scalar = ClusteringService._format_gt_scalar(ground_truth[i])
                if gt_scalar is not None:
                    pt["ground_truth"] = gt_scalar
            points.append(pt)
        return points

    @staticmethod
    def _format_cluster_token(cluster_id: int) -> str:
        c = int(cluster_id)
        return "Noise" if c == -1 else str(c)

    @staticmethod
    def _resolve_cluster_display_token(
        cluster_id: int,
        label_map: Optional[Dict[str, str]] = None,
    ) -> str:
        key = str(int(cluster_id))
        if label_map and key in label_map and str(label_map[key]).strip():
            return str(label_map[key]).strip()
        return ClusteringService._format_cluster_token(cluster_id)

    @staticmethod
    def _build_subcluster_label_map(unique_labels: List[int], label_prefix: str) -> Dict[str, str]:
        prefix = str(label_prefix).strip()
        out: Dict[str, str] = {}
        for c in unique_labels:
            ci = int(c)
            token = "Noise" if ci == -1 else str(ci)
            out[str(ci)] = f"{prefix}.{token}" if prefix else token
        return out

    @staticmethod
    def _hierarchical_path_sort_key(path_str: str) -> Tuple[Tuple[int, int, str], ...]:
        """Deterministic natural sort key for hierarchical paths like '0.0', '0.1.2', '0+2.0', '0.Noise', 'Noise'."""
        parts = str(path_str).split(".")
        key_parts: List[Tuple[int, int, str]] = []
        for part in parts:
            p = part.strip()
            if p.lower() == "noise" or p == "-1":
                key_parts.append((2, 0, p.lower()))
            else:
                try:
                    key_parts.append((0, int(p), p))
                except ValueError:
                    # Pooled token like '0+2' -> sort by first numeric component when possible
                    first = p.split("+")[0].strip()
                    try:
                        key_parts.append((1, int(first), p))
                    except ValueError:
                        key_parts.append((1, 10**9, p.lower()))
        return tuple(key_parts)

    @staticmethod
    def _decode_str_array(arr: Any) -> List[str]:
        return [s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in arr]

    @staticmethod
    def _extract_npz_path(c_data: Dict[str, Any], clustering_id: str) -> Path:
        result_path = resolve_storage_path(c_data.get("result_path"))
        if result_path and result_path.exists():
            return result_path
        cand = CLUSTERS_DIR / str(c_data.get("project_id") or "") / f"{clustering_id}.npz"
        if cand.exists():
            return cand
        raise FileNotFoundError(f"Clustering result file not found: {c_data.get('result_path')}")

    @staticmethod
    def _align_rows_by_sample_ids(
        target_ids: List[str],
        source_ids: Optional[List[str]],
        source_length: int,
    ) -> List[Optional[int]]:
        """FIFO-queue exact sample_id alignment from target_ids into a source array."""
        n = len(target_ids)
        if source_length <= 0:
            return [None] * n
        if source_ids is not None and len(source_ids) == source_length:
            src = [str(s) for s in source_ids]
            tgt = [str(s) for s in target_ids]
            if len(src) == n and src == tgt:
                return list(range(n))
            queues: Dict[str, deque] = defaultdict(deque)
            for idx, sid in enumerate(src):
                queues[sid].append(idx)
            mapping: List[Optional[int]] = []
            for sid in tgt:
                q = queues.get(sid)
                mapping.append(q.popleft() if q else None)
            return mapping
        if source_length == n:
            return list(range(n))
        return [None] * n

    @staticmethod
    def _compute_soft_probabilities(
        X_proc: np.ndarray,
        cluster_labels: np.ndarray,
        unique_valid: List[int],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Computes Student's t-distribution soft probabilities, confidence, and normalized entropy uncertainty."""
        num_samples = len(cluster_labels)
        feature_dim = X_proc.shape[1] if X_proc.ndim == 2 else 1
        num_valid_clusters = len(unique_valid)

        if num_valid_clusters > 0:
            centroids = []
            for c in unique_valid:
                mask = (cluster_labels == c)
                if np.any(mask):
                    centroids.append(np.mean(X_proc[mask], axis=0))
                else:
                    centroids.append(np.zeros(feature_dim, dtype=np.float64))
            centroids_arr = np.vstack(centroids)

            diff = X_proc[:, np.newaxis, :] - centroids_arr[np.newaxis, :, :]
            dist_sq = np.sum(diff ** 2, axis=2)
            num = 1.0 / (1.0 + dist_sq)
            denom = np.sum(num, axis=1, keepdims=True)
            probabilities = num / np.maximum(denom, 1e-12)

            cluster_to_idx = {c: idx for idx, c in enumerate(unique_valid)}
            confidence = np.zeros(num_samples, dtype=np.float64)
            for i in range(num_samples):
                c = int(cluster_labels[i])
                if c in cluster_to_idx:
                    confidence[i] = float(probabilities[i, cluster_to_idx[c]])
                else:
                    confidence[i] = float(np.max(probabilities[i]))

            if num_valid_clusters > 1:
                prob_safe = np.clip(probabilities, 1e-12, 1.0)
                entropy = -np.sum(probabilities * np.log(prob_safe), axis=1)
                uncertainty = np.clip(entropy / np.log(num_valid_clusters), 0.0, 1.0)
            else:
                uncertainty = np.zeros(num_samples, dtype=np.float64)
            return probabilities, confidence, uncertainty

        return (
            np.zeros((num_samples, 0), dtype=np.float64),
            np.zeros(num_samples, dtype=np.float64),
            np.zeros(num_samples, dtype=np.float64),
        )

    @staticmethod
    def _compute_clustering_metrics(
        eval_features: np.ndarray,
        cluster_labels: np.ndarray,
        ground_truth: Optional[np.ndarray],
        algo_lower: str,
        confidence: Optional[np.ndarray],
        exclude_noise_silhouette: bool = True,
    ) -> Dict[str, Optional[float]]:
        """Computes density-based, partition, silhouette, ARI, NMI, and IDEC metrics safely."""
        return compute_clustering_quality_metrics(
            eval_features=eval_features,
            cluster_labels=cluster_labels,
            ground_truth=ground_truth,
            algo_lower=algo_lower,
            confidence=confidence,
            exclude_noise_silhouette=exclude_noise_silhouette,
        )

    @staticmethod
    def _parse_lineage_metadata(
        c_data: Dict[str, Any],
        npz: Optional[Any] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Extracts normalized lineage fields from DB row, .npz archive, and params_json."""
        run_kind = str(c_data.get("run_kind") or "standard").strip().lower() or "standard"
        parent_clustering_id = c_data.get("parent_clustering_id") or None
        root_clustering_id = c_data.get("root_clustering_id") or None
        try:
            hierarchy_depth = int(c_data.get("hierarchy_depth") or 0)
        except Exception:
            hierarchy_depth = 0

        parent_clusters: List[int] = []
        raw_pc = c_data.get("parent_clusters_json")
        if raw_pc:
            try:
                parsed_pc = json.loads(raw_pc)
                if isinstance(parsed_pc, list):
                    parent_clusters = [int(x) for x in parsed_pc]
            except Exception:
                parent_clusters = []

        lineage: Dict[str, Any] = {}
        if npz is not None and "lineage_json" in npz:
            try:
                parsed_lin = json.loads(str(npz["lineage_json"].item()))
                if isinstance(parsed_lin, dict):
                    lineage = parsed_lin
            except Exception:
                lineage = {}

        if not lineage and isinstance(params, dict) and isinstance(params.get("lineage"), dict):
            lineage = dict(params["lineage"])

        cluster_label_map: Dict[str, str] = {}
        if npz is not None and "cluster_label_map_json" in npz:
            try:
                parsed_map = json.loads(str(npz["cluster_label_map_json"].item()))
                if isinstance(parsed_map, dict):
                    cluster_label_map = {str(k): str(v) for k, v in parsed_map.items()}
            except Exception:
                cluster_label_map = {}

        if not parent_clusters and isinstance(lineage.get("parent_clusters"), list):
            try:
                parent_clusters = [int(x) for x in lineage["parent_clusters"]]
            except Exception:
                pass
        if run_kind == "standard" and lineage.get("run_kind"):
            run_kind = str(lineage["run_kind"]).strip().lower()
        if not parent_clustering_id and lineage.get("parent_clustering_id"):
            parent_clustering_id = str(lineage["parent_clustering_id"])
        if not root_clustering_id and lineage.get("root_clustering_id"):
            root_clustering_id = str(lineage["root_clustering_id"])
        if hierarchy_depth == 0 and lineage.get("hierarchy_depth"):
            try:
                hierarchy_depth = int(lineage["hierarchy_depth"])
            except Exception:
                pass

        label_prefix = lineage.get("label_prefix")
        if label_prefix is None and parent_clusters and run_kind == "subcluster":
            label_prefix = "+".join(ClusteringService._format_cluster_token(c) for c in parent_clusters)

        return {
            "run_kind": run_kind,
            "parent_clustering_id": parent_clustering_id,
            "root_clustering_id": root_clustering_id,
            "parent_clusters": parent_clusters,
            "hierarchy_depth": hierarchy_depth,
            "label_prefix": label_prefix,
            "cluster_label_map": cluster_label_map,
            "lineage": lineage,
        }

    @staticmethod
    def _build_lineage_breadcrumbs(
        clustering_id: str,
        c_data: Dict[str, Any],
        lineage_meta: Dict[str, Any],
        num_samples: int,
    ) -> List[Dict[str, Any]]:
        """Builds root -> ... -> current breadcrumb list, gracefully handling deleted ancestors."""
        ancestors_snapshot = lineage_meta.get("lineage", {}).get("ancestors")
        snapshot_by_id: Dict[str, Dict[str, Any]] = {}
        if isinstance(ancestors_snapshot, list):
            for anc in ancestors_snapshot:
                if isinstance(anc, dict) and anc.get("clustering_id"):
                    snapshot_by_id[str(anc["clustering_id"])] = anc

        chain: List[Dict[str, Any]] = []
        visited = {str(clustering_id)}
        cur_parent_id = lineage_meta.get("parent_clustering_id")

        with get_db_connection() as conn:
            while cur_parent_id and str(cur_parent_id) not in visited:
                pid = str(cur_parent_id)
                visited.add(pid)
                prow = conn.execute("SELECT * FROM clusterings WHERE id = ?", (pid,)).fetchone()
                if not prow:
                    snap = snapshot_by_id.get(pid)
                    chain.append({
                        "clustering_id": pid,
                        "algorithm": snap.get("algorithm") if snap else None,
                        "run_kind": snap.get("run_kind", "standard") if snap else "standard",
                        "hierarchy_depth": snap.get("hierarchy_depth", 0) if snap else 0,
                        "label_prefix": snap.get("label_prefix") if snap else None,
                        "num_samples": snap.get("num_samples") if snap else None,
                        "deleted": True,
                    })
                    # Continue via snapshot if earlier ancestors exist
                    if isinstance(ancestors_snapshot, list):
                        idx_match = next(
                            (i for i, a in enumerate(ancestors_snapshot) if isinstance(a, dict) and str(a.get("clustering_id")) == pid),
                            None,
                        )
                        if idx_match is not None and idx_match > 0:
                            for prev in reversed(ancestors_snapshot[:idx_match]):
                                if isinstance(prev, dict) and prev.get("clustering_id") and str(prev["clustering_id"]) not in visited:
                                    prev_id = str(prev["clustering_id"])
                                    visited.add(prev_id)
                                    live_prev = conn.execute("SELECT id, algorithm, run_kind, hierarchy_depth FROM clusterings WHERE id = ?", (prev_id,)).fetchone()
                                    chain.append({
                                        "clustering_id": prev_id,
                                        "algorithm": live_prev["algorithm"] if live_prev else prev.get("algorithm"),
                                        "run_kind": (live_prev["run_kind"] or "standard") if live_prev else prev.get("run_kind", "standard"),
                                        "hierarchy_depth": int(live_prev["hierarchy_depth"] or 0) if live_prev else int(prev.get("hierarchy_depth") or 0),
                                        "label_prefix": prev.get("label_prefix"),
                                        "num_samples": prev.get("num_samples"),
                                        "deleted": live_prev is None,
                                    })
                    break

                pd_row = dict(prow)
                p_params = {}
                try:
                    p_params = json.loads(pd_row.get("params_json") or "{}")
                except Exception:
                    pass
                p_lin = ClusteringService._parse_lineage_metadata(pd_row, None, p_params)
                p_num = None
                try:
                    p_path = ClusteringService._extract_npz_path(pd_row, pid)
                    with np.load(str(p_path), allow_pickle=False) as pnpz:
                        if "cluster_labels" in pnpz:
                            p_num = int(len(pnpz["cluster_labels"]))
                        if "lineage_json" in pnpz:
                            p_lin = ClusteringService._parse_lineage_metadata(pd_row, pnpz, p_params)
                except Exception:
                    snap = snapshot_by_id.get(pid)
                    if snap:
                        p_num = snap.get("num_samples")

                chain.append({
                    "clustering_id": pid,
                    "algorithm": pd_row.get("algorithm"),
                    "run_kind": p_lin["run_kind"],
                    "hierarchy_depth": p_lin["hierarchy_depth"],
                    "label_prefix": p_lin["label_prefix"],
                    "parent_clusters": p_lin["parent_clusters"],
                    "num_samples": p_num,
                    "deleted": False,
                })
                cur_parent_id = p_lin.get("parent_clustering_id")

        chain.reverse()
        chain.append({
            "clustering_id": str(clustering_id),
            "algorithm": c_data.get("algorithm"),
            "run_kind": lineage_meta["run_kind"],
            "hierarchy_depth": lineage_meta["hierarchy_depth"],
            "label_prefix": lineage_meta["label_prefix"],
            "parent_clusters": lineage_meta["parent_clusters"],
            "num_samples": int(num_samples),
            "deleted": False,
            "current": True,
        })
        return chain

    @staticmethod
    def _list_direct_children(clustering_id: str) -> List[Dict[str, Any]]:
        """Returns lightweight summaries of direct child sub-clusterings and merged runs for a clustering run."""
        with get_db_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM clusterings WHERE parent_clustering_id = ? ORDER BY created_at DESC",
                (str(clustering_id),),
            ).fetchall()

        children: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            cid = str(d["id"])
            params = {}
            metrics = {}
            try:
                params = json.loads(d.get("params_json") or "{}")
            except Exception:
                pass
            try:
                metrics = json.loads(d.get("metrics_json") or "{}")
            except Exception:
                pass

            num_samples = None
            dist: Dict[int, int] = {}
            lin_meta = ClusteringService._parse_lineage_metadata(d, None, params)
            try:
                p_path = ClusteringService._extract_npz_path(d, cid)
                with np.load(str(p_path), allow_pickle=False) as npz:
                    if "cluster_labels" in npz:
                        lbls = npz["cluster_labels"]
                        num_samples = int(len(lbls))
                        ul, cnts = np.unique(lbls, return_counts=True)
                        dist = {int(k): int(v) for k, v in zip(ul, cnts)}
                    lin_meta = ClusteringService._parse_lineage_metadata(d, npz, params)
            except Exception:
                pass

            children.append({
                "clustering_id": cid,
                "id": cid,
                "algorithm": d.get("algorithm"),
                "run_kind": lin_meta["run_kind"],
                "hierarchy_depth": lin_meta["hierarchy_depth"],
                "parent_clusters": lin_meta["parent_clusters"],
                "label_prefix": lin_meta["label_prefix"],
                "cluster_label_map": lin_meta["cluster_label_map"],
                "num_samples": num_samples,
                "cluster_distribution": dist,
                "metrics": metrics,
                "name": lin_meta.get("lineage", {}).get("name") or params.get("name"),
                "created_at": d.get("created_at"),
            })
        return children

    @staticmethod
    def _resolve_dataset_id(source_type: str, source_id: str) -> Optional[str]:
        """
        Resolves the underlying dataset_id from source_type and source_id.
        Returns source_id if source_type in ('dataset', 'processed'),
        or queries features table if source_type in ('features', 'feature').
        """
        if not source_id:
            return None
        st = (source_type or "").lower().strip()
        if st in ("dataset", "processed"):
            return str(source_id)
        elif st in ("features", "feature"):
            try:
                with get_db_connection() as conn:
                    row = conn.execute("SELECT dataset_id FROM features WHERE id = ?", (str(source_id),)).fetchone()
                    if row and row["dataset_id"]:
                        return str(row["dataset_id"])
            except Exception:
                pass
        return None

    @staticmethod
    def load_source_matrix(
        source_type: str,
        source_id: str
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
        """
        Loads numerical data from either a dataset or an extracted feature set.
        Returns a 2D numpy array (num_samples, num_features) and optional labels.
        Also attempts to load sample_ids into record["sample_ids"].
        """
        sample_ids: Optional[List[str]] = None
        if source_type in ("dataset", "processed"):
            data, labels, record = DataManager.load_dataset_arrays(source_id)
            if data.ndim > 2:
                data = data.reshape(data.shape[0], -1)
            elif data.ndim == 1:
                data = data.reshape(data.shape[0], 1)
            data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

            try:
                fpath = resolve_storage_path(record.get("file_path"))
                if not fpath or not fpath.exists():
                    cand = DATASETS_DIR / record.get("project_id", "") / f"{source_id}.npz"
                    if cand.exists():
                        fpath = cand
                if fpath and fpath.exists():
                    with np.load(str(fpath), allow_pickle=False) as npz:
                        if "sample_ids" in npz:
                            sample_ids = [str(s) for s in npz["sample_ids"]]
            except Exception:
                pass

            dataset_id = ClusteringService._resolve_dataset_id(source_type, source_id)
            if sample_ids is None or DataManager._is_default_zero_indexed(sample_ids):
                if dataset_id:
                    try:
                        loaded_sids = DataManager.load_sample_ids(dataset_id, expected_count=len(data))
                        if loaded_sids and len(loaded_sids) == len(data):
                            sample_ids = loaded_sids
                    except Exception:
                        pass

            record["sample_ids"] = sample_ids
            record["dataset_id"] = dataset_id
            record["available_extra_columns"] = DataManager.get_available_extra_columns(dataset_id) if dataset_id else []
            return data, labels, record
        elif source_type in ("features", "feature"):
            data, labels, record = FeatureExtractor.load_feature_matrix(source_id)
            if data.ndim > 2:
                data = data.reshape(data.shape[0], -1)
            elif data.ndim == 1:
                data = data.reshape(data.shape[0], 1)
            data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

            try:
                fpath = resolve_storage_path(record.get("file_path"))
                if fpath and fpath.exists():
                    with np.load(str(fpath), allow_pickle=False) as npz:
                        if "sample_ids" in npz:
                            sample_ids = [str(s) for s in npz["sample_ids"]]
                if sample_ids is None and record.get("dataset_id"):
                    _, _, ds_record = DataManager.load_dataset_arrays(record["dataset_id"])
                    ds_path = resolve_storage_path(ds_record.get("file_path"))
                    if ds_path and ds_path.exists():
                        with np.load(str(ds_path), allow_pickle=False) as npz:
                            if "sample_ids" in npz:
                                sample_ids = [str(s) for s in npz["sample_ids"]]
            except Exception:
                pass

            dataset_id = record.get("dataset_id") or ClusteringService._resolve_dataset_id(source_type, source_id)
            if sample_ids is None or DataManager._is_default_zero_indexed(sample_ids):
                if dataset_id:
                    try:
                        loaded_sids = DataManager.load_sample_ids(dataset_id, expected_count=len(data))
                        if loaded_sids and len(loaded_sids) == len(data):
                            sample_ids = loaded_sids
                    except Exception:
                        pass

            record["sample_ids"] = sample_ids
            record["dataset_id"] = dataset_id
            record["available_extra_columns"] = DataManager.get_available_extra_columns(dataset_id) if dataset_id else []
            return data, labels, record
        else:
            raise ValueError(f"Unknown source type: {source_type}")

    @staticmethod
    def _sanitize_ground_truth(
        gt: Optional[Any],
        num_samples: int,
        include_ground_truth: bool = True
    ) -> Optional[np.ndarray]:
        """
        Sanitizes ground-truth labels:
        - If not include_ground_truth or gt is None: return None.
        - Converts gt to numpy array and squeezes (N, 1) -> (N,).
        - If not 1D or len != num_samples: return None.
        - Sanitizes None/missing/NaN/bytes/object values so np.unique and
          allow_pickle=False serialization never fail.
        """
        if not include_ground_truth or gt is None:
            return None
        try:
            gt_arr = np.asarray(gt)
            if gt_arr.ndim == 2 and gt_arr.shape[1] == 1:
                gt_arr = gt_arr.squeeze(1)
            if gt_arr.ndim != 1 or len(gt_arr) != num_samples:
                return None

            if np.issubdtype(gt_arr.dtype, np.integer) or np.issubdtype(gt_arr.dtype, np.bool_):
                return gt_arr

            if np.issubdtype(gt_arr.dtype, np.floating):
                finite_mask = np.isfinite(gt_arr)
                if finite_mask.all():
                    return gt_arr
                if not finite_mask.any():
                    return None
                cleaned = [
                    str(float(v)) if np.isfinite(v) else "(Missing)"
                    for v in gt_arr
                ]
                return np.array(cleaned, dtype=str)

            if np.issubdtype(gt_arr.dtype, np.bytes_):
                decoded = [
                    v.decode("utf-8", errors="ignore").strip() or "(Missing)"
                    for v in gt_arr.tolist()
                ]
                return np.array(decoded, dtype=str)

            if np.issubdtype(gt_arr.dtype, np.str_):
                return gt_arr

            # Object or mixed dtype: sanitize None / NaN / Inf / bytes cleanly
            raw_list = gt_arr.tolist()
            has_missing = False
            has_str = False
            for v in raw_list:
                if v is None:
                    has_missing = True
                elif isinstance(v, (float, np.floating)) and not np.isfinite(float(v)):
                    has_missing = True
                elif isinstance(v, (str, bytes, np.bytes_)):
                    has_str = True
                    s_v = v.decode("utf-8", errors="ignore").strip() if isinstance(v, (bytes, np.bytes_)) else v.strip()
                    if s_v == "" or s_v.lower() in ("nan", "none", "null"):
                        has_missing = True

            if not has_missing and not has_str:
                try:
                    if all(isinstance(v, (bool, int, np.integer)) and not isinstance(v, bool) for v in raw_list):
                        return np.asarray(raw_list, dtype=np.int64)
                    num_arr = np.asarray(raw_list, dtype=np.float64)
                    if np.isfinite(num_arr).all():
                        return num_arr
                except Exception:
                    pass

            cleaned_strs: List[str] = []
            non_missing_count = 0
            for v in raw_list:
                if v is None:
                    cleaned_strs.append("(Missing)")
                elif isinstance(v, (bytes, np.bytes_)):
                    s_v = v.decode("utf-8", errors="ignore").strip()
                    if not s_v or s_v.lower() in ("nan", "none", "null"):
                        cleaned_strs.append("(Missing)")
                    else:
                        cleaned_strs.append(s_v)
                        non_missing_count += 1
                elif isinstance(v, (float, np.floating)):
                    if not np.isfinite(float(v)):
                        cleaned_strs.append("(Missing)")
                    else:
                        cleaned_strs.append(str(int(v)) if float(v).is_integer() else str(float(v)))
                        non_missing_count += 1
                elif isinstance(v, (int, np.integer)) and not isinstance(v, bool):
                    cleaned_strs.append(str(int(v)))
                    non_missing_count += 1
                else:
                    s_v = str(v).strip()
                    if not s_v or s_v.lower() in ("nan", "none", "null"):
                        cleaned_strs.append("(Missing)")
                    else:
                        cleaned_strs.append(s_v)
                        non_missing_count += 1

            if non_missing_count == 0:
                return None
            return np.array(cleaned_strs, dtype=str)
        except Exception:
            return None

    @staticmethod
    def _format_gt_scalar(gt_val: Any) -> Optional[Union[int, float, str]]:
        """Formats a single ground truth value as a clean scalar (int, float, or str)."""
        if isinstance(gt_val, np.ndarray):
            if gt_val.size == 1:
                gt_val = gt_val.item()
            else:
                return None
        if isinstance(gt_val, (np.integer, int)):
            return int(gt_val)
        elif isinstance(gt_val, (np.floating, float)):
            return float(round(float(gt_val), 4)) if np.isfinite(gt_val) else 0.0
        elif gt_val is not None:
            s = str(gt_val).strip()
            return s[:64]
        return None

    @staticmethod
    def run_clustering(
        project_id: str,
        source_type: str,
        source_id: str,
        algorithm: str = "kmeans",
        # KMeans parameters
        n_clusters: int = 3,
        init: str = "k-means++",
        n_init: int = 10,
        # DBSCAN parameters
        eps: float = 0.5,
        min_samples: Optional[int] = 5,
        metric: str = "euclidean",
        # HDBSCAN parameters
        min_cluster_size: int = 5,
        cluster_selection_epsilon: float = 0.0,
        cluster_selection_method: str = "eom",
        # OPTICS parameters
        max_eps: Optional[float] = None,
        xi: float = 0.05,
        # General parameters
        standardize: bool = True,
        random_state: int = 42,
        compute_pca: bool = True,
        reduction_method: str = "pca",
        tsne_perplexity: float = 30.0,
        tsne_max_iter: int = 500,
        umap_n_neighbors: int = 15,
        umap_min_dist: float = 0.1,
        reduction_metric: str = "euclidean",
        include_ground_truth: bool = True,
        exclude_noise_silhouette: bool = True,
        # IDEC parameters
        model_id: Optional[str] = None,
        epochs: int = 15,
        pretrain_epochs: int = 5,
        gamma: float = 0.1,
        update_interval: int = 1,
        params: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Executes clustering and PCA dimension reduction on the input data matrix.
        Returns coordinates, cluster labels, soft probabilities, metrics, and saves persistently.
        """
        if params is not None:
            if "include_ground_truth" in params:
                include_ground_truth = bool(params["include_ground_truth"])
            if "exclude_noise_silhouette" in params:
                exclude_noise_silhouette = bool(params["exclude_noise_silhouette"])
            if "model_id" in params and not model_id:
                model_id = params["model_id"]
            if "n_clusters" in params:
                try:
                    n_clusters = int(params["n_clusters"])
                except Exception:
                    pass
            if "epochs" in params:
                try:
                    epochs = int(params["epochs"])
                except Exception:
                    pass
            if "pretrain_epochs" in params:
                try:
                    pretrain_epochs = int(params["pretrain_epochs"])
                except Exception:
                    pass
            if "gamma" in params:
                try:
                    gamma = float(params["gamma"])
                except Exception:
                    pass
            if "update_interval" in params:
                try:
                    update_interval = int(params["update_interval"])
                except Exception:
                    pass
            if "reduction_method" in params and params["reduction_method"] is not None:
                reduction_method = str(params["reduction_method"])
            if "tsne_perplexity" in params and params["tsne_perplexity"] is not None:
                try:
                    tsne_perplexity = float(params["tsne_perplexity"])
                except Exception:
                    pass
            if "tsne_max_iter" in params and params["tsne_max_iter"] is not None:
                try:
                    tsne_max_iter = int(params["tsne_max_iter"])
                except Exception:
                    pass
            if "umap_n_neighbors" in params and params["umap_n_neighbors"] is not None:
                try:
                    umap_n_neighbors = int(params["umap_n_neighbors"])
                except Exception:
                    pass
            if "umap_min_dist" in params and params["umap_min_dist"] is not None:
                try:
                    umap_min_dist = float(params["umap_min_dist"])
                except Exception:
                    pass
            if "reduction_metric" in params and params["reduction_metric"] is not None:
                reduction_metric = str(params["reduction_metric"])
            if "random_state" in params and params["random_state"] is not None:
                try:
                    random_state = int(params["random_state"])
                except Exception:
                    pass

        method_norm = str(reduction_method or "pca").strip().lower()
        if method_norm not in ("pca", "tsne", "umap"):
            raise ValueError(
                f"Unsupported reduction_method '{reduction_method}'. Must be one of: pca, tsne, umap."
            )
        metric_norm = str(reduction_metric or "euclidean").strip().lower() or "euclidean"

        X, ground_truth, source_meta = ClusteringService.load_source_matrix(source_type, source_id)
        num_samples, feature_dim = X.shape

        if num_samples < 2:
            raise ValueError("Clustering requires at least 2 samples.")

        ground_truth = ClusteringService._sanitize_ground_truth(
            ground_truth, num_samples, include_ground_truth=include_ground_truth
        )
        has_ground_truth = ground_truth is not None
        ground_truth_unique_count = int(len(np.unique(ground_truth))) if has_ground_truth else 0
        is_discrete_ground_truth = bool(has_ground_truth and ground_truth_unique_count <= 50)

        # Input ID Traceability: load sample_ids if present or generate fallback indices
        sample_ids_raw = source_meta.get("sample_ids")
        resolved_ds_id = ClusteringService._resolve_dataset_id(source_type, source_id)
        if sample_ids_raw and len(sample_ids_raw) == num_samples and not DataManager._is_default_zero_indexed([str(s) for s in sample_ids_raw]):
            sample_ids = [str(s) for s in sample_ids_raw]
        else:
            if resolved_ds_id:
                try:
                    sample_ids = DataManager.load_sample_ids(resolved_ds_id, expected_count=num_samples)
                except Exception:
                    sample_ids = [str(s) for s in sample_ids_raw] if sample_ids_raw else [str(i) for i in range(num_samples)]
            else:
                sample_ids = [str(s) for s in sample_ids_raw] if sample_ids_raw else [str(i) for i in range(num_samples)]

        source_row_indices = np.arange(num_samples, dtype=np.int64)
        return ClusteringService._execute_clustering_on_matrix(
            project_id=project_id,
            source_type=source_type,
            source_id=source_id,
            resolved_ds_id=resolved_ds_id,
            X=X,
            ground_truth=ground_truth,
            sample_ids=sample_ids,
            source_row_indices=source_row_indices,
            algorithm=algorithm,
            n_clusters=n_clusters,
            init=init,
            n_init=n_init,
            eps=eps,
            min_samples=min_samples,
            metric=metric,
            min_cluster_size=min_cluster_size,
            cluster_selection_epsilon=cluster_selection_epsilon,
            cluster_selection_method=cluster_selection_method,
            max_eps=max_eps,
            xi=xi,
            standardize=standardize,
            random_state=random_state,
            compute_pca=compute_pca,
            reduction_method=method_norm,
            tsne_perplexity=tsne_perplexity,
            tsne_max_iter=tsne_max_iter,
            umap_n_neighbors=umap_n_neighbors,
            umap_min_dist=umap_min_dist,
            reduction_metric=metric_norm,
            include_ground_truth=include_ground_truth,
            exclude_noise_silhouette=exclude_noise_silhouette,
            model_id=model_id,
            epochs=epochs,
            pretrain_epochs=pretrain_epochs,
            gamma=gamma,
            update_interval=update_interval,
        )

    @staticmethod
    def _execute_clustering_on_matrix(
        project_id: str,
        source_type: str,
        source_id: str,
        resolved_ds_id: Optional[str],
        X: np.ndarray,
        ground_truth: Optional[np.ndarray],
        sample_ids: List[str],
        source_row_indices: np.ndarray,
        algorithm: str = "kmeans",
        n_clusters: int = 3,
        init: str = "k-means++",
        n_init: int = 10,
        eps: float = 0.5,
        min_samples: Optional[int] = 5,
        metric: str = "euclidean",
        min_cluster_size: int = 5,
        cluster_selection_epsilon: float = 0.0,
        cluster_selection_method: str = "eom",
        max_eps: Optional[float] = None,
        xi: float = 0.05,
        standardize: bool = True,
        random_state: int = 42,
        compute_pca: bool = True,
        reduction_method: str = "pca",
        tsne_perplexity: float = 30.0,
        tsne_max_iter: int = 500,
        umap_n_neighbors: int = 15,
        umap_min_dist: float = 0.1,
        reduction_metric: str = "euclidean",
        include_ground_truth: bool = True,
        exclude_noise_silhouette: bool = True,
        model_id: Optional[str] = None,
        epochs: int = 15,
        pretrain_epochs: int = 5,
        gamma: float = 0.1,
        update_interval: int = 1,
        # Lineage / sub-clustering metadata
        run_kind: str = "standard",
        parent_clustering_id: Optional[str] = None,
        root_clustering_id: Optional[str] = None,
        parent_clusters: Optional[List[int]] = None,
        hierarchy_depth: int = 0,
        label_prefix: Optional[str] = None,
        parent_cluster_labels: Optional[np.ndarray] = None,
        parent_cluster_paths: Optional[List[str]] = None,
        root_cluster_labels: Optional[List[str]] = None,
        lineage_info: Optional[Dict[str, Any]] = None,
        run_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Core clustering, projection, metrics, and persistence routine shared by standard & sub-clustering runs."""
        method_norm = str(reduction_method or "pca").strip().lower()
        metric_norm = str(reduction_metric or "euclidean").strip().lower() or "euclidean"

        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        elif X.ndim > 2:
            X = X.reshape(X.shape[0], -1)
        num_samples, feature_dim = X.shape
        if num_samples < 2:
            raise ValueError("Clustering requires at least 2 samples.")

        source_row_indices = np.asarray(source_row_indices, dtype=np.int64).reshape(-1)
        if len(source_row_indices) != num_samples:
            source_row_indices = np.arange(num_samples, dtype=np.int64)

        ground_truth = ClusteringService._sanitize_ground_truth(
            ground_truth, num_samples, include_ground_truth=include_ground_truth
        )
        has_ground_truth = ground_truth is not None
        ground_truth_unique_count = int(len(np.unique(ground_truth))) if has_ground_truth else 0
        is_discrete_ground_truth = bool(has_ground_truth and ground_truth_unique_count <= 50)

        # Handle NaNs or Infs if any in raw inputs
        if np.isnan(X).any() or np.isinf(X).any():
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        # Standardize if requested
        if standardize:
            scaler = StandardScaler()
            X_proc = scaler.fit_transform(X)
            if np.isnan(X_proc).any() or np.isinf(X_proc).any():
                X_proc = np.nan_to_num(X_proc, nan=0.0, posinf=0.0, neginf=0.0)
            scaler_info: Dict[str, Any] = {
                "type": "StandardScaler",
                "applied": True,
                "n_features": int(X.shape[1]),
                "mean_preview": [round(float(v), 6) for v in scaler.mean_[:10]],
                "scale_preview": [round(float(v), 6) for v in scaler.scale_[:10]],
            }
        else:
            X_proc = np.asarray(X, dtype=np.float64)
            scaler_info = {"type": None, "applied": False}

        Z: Optional[np.ndarray] = None
        probabilities: Optional[np.ndarray] = None
        confidence: Optional[np.ndarray] = None
        uncertainty: Optional[np.ndarray] = None
        cluster_labels: Optional[np.ndarray] = None

        # Run clustering algorithm
        algo_lower = algorithm.lower()
        if algo_lower == "kmeans":
            actual_clusters = min(n_clusters, num_samples)
            clusterer = KMeans(
                n_clusters=actual_clusters,
                init=init,
                n_init=n_init,
                random_state=random_state
            )
            # Catch duplicate-point ConvergenceWarning gracefully
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                warnings.filterwarnings("ignore", message=".*Number of distinct clusters.*")
                cluster_labels = clusterer.fit_predict(X_proc)

            params = {
                "n_clusters": actual_clusters,
                "init": init,
                "n_init": n_init,
                "random_state": random_state
            }
        elif algo_lower == "dbscan":
            actual_min_samples = max(1, min(min_samples if min_samples is not None else 5, num_samples))
            clusterer = DBSCAN(eps=eps, min_samples=actual_min_samples, metric=metric)
            cluster_labels = clusterer.fit_predict(X_proc)
            params = {
                "eps": eps,
                "min_samples": actual_min_samples,
                "metric": metric
            }
        elif algo_lower == "hdbscan":
            actual_min_cluster_size = max(2, min(min_cluster_size, num_samples))
            actual_min_samples = max(1, min(min_samples, num_samples)) if min_samples is not None else None
            cluster_labels = fit_predict_hdbscan_safe(
                X_proc,
                min_cluster_size=actual_min_cluster_size,
                min_samples=actual_min_samples,
                cluster_selection_epsilon=cluster_selection_epsilon,
                cluster_selection_method=cluster_selection_method,
                metric=metric,
            )
            params = {
                "min_cluster_size": actual_min_cluster_size,
                "min_samples": actual_min_samples,
                "cluster_selection_epsilon": cluster_selection_epsilon,
                "cluster_selection_method": cluster_selection_method,
                "metric": metric
            }
        elif algo_lower == "optics":
            actual_min_samples = max(2, min(min_samples if min_samples is not None else 5, num_samples))
            optics_max_eps = max_eps if (max_eps is not None and max_eps > 0) else np.inf
            clusterer = OPTICS(
                min_samples=actual_min_samples,
                max_eps=optics_max_eps,
                xi=xi,
                metric=metric
            )
            cluster_labels = clusterer.fit_predict(X_proc)
            params = {
                "min_samples": actual_min_samples,
                "max_eps": max_eps,
                "xi": xi,
                "metric": metric
            }
        elif algo_lower == "idec":
            from app.services.split_utils import apply_random_seed
            from app.services.training_service import TrainingService, acquire_tf_session, release_tf_session_if_idle

            if n_clusters < 1:
                raise ValueError(f"IDEC clustering requires n_clusters >= 1, got {n_clusters}.")
            if num_samples < n_clusters:
                raise ValueError(f"IDEC clustering requires at least n_clusters ({n_clusters}) samples, got {num_samples}.")

            apply_random_seed(random_state)

            model = None
            idec_model = None
            encoder = None
            ae_model = None
            acquire_tf_session()
            try:
                # 1. Retrieve model_id if not explicitly provided
                if not model_id:
                    with get_db_connection() as conn:
                        p_row = conn.execute("SELECT active_model_id FROM projects WHERE id = ?", (project_id,)).fetchone()
                        if p_row and p_row["active_model_id"]:
                            model_id = p_row["active_model_id"]
                        if not model_id:
                            m_row = conn.execute("SELECT id FROM models WHERE project_id = ? ORDER BY created_at DESC LIMIT 1", (project_id,)).fetchone()
                            if m_row:
                                model_id = m_row["id"]
                            else:
                                m_row = conn.execute("SELECT id FROM models ORDER BY created_at DESC LIMIT 1").fetchone()
                                if m_row:
                                    model_id = m_row["id"]

                if not model_id:
                    raise ValueError("No model found for IDEC clustering. Please select or train a model first.")

                with get_db_connection() as conn:
                    model_row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
                    if not model_row:
                        raise ValueError(f"Model '{model_id}' not found in database.")
                    model_record = dict(model_row)

                # 2. Load model from weights or rebuild from graph_json
                weights_path = resolve_storage_path(model_record.get("weights_path"))
                if weights_path and weights_path.exists():
                    try:
                        model = keras.models.load_model(
                            str(weights_path),
                            custom_objects=TrainingService._build_custom_objects(model_record),
                        )
                    except Exception:
                        model = None

                if model is None:
                    graph_json_str = model_record.get("graph_json")
                    if graph_json_str:
                        graph_json = json.loads(graph_json_str)
                        model, _ = KerasModelBuilder.build_model(graph_json)
                    else:
                        raise ValueError(f"Could not load model '{model_id}': weights not found and graph_json missing.")

                # 3. Prepare input array matching model.input_shape (including multi-channel & multi-input + subset slicing)
                X_input = None
                ds_id_for_idec = source_id if source_type in ("dataset", "processed") else resolved_ds_id
                if ds_id_for_idec:
                    try:
                        prep_idec = TrainingService.prepare_model_inputs(model, ds_id_for_idec, model_record=model_record)
                        X_input = prep_idec.X
                        # Align X_input strictly via source_row_indices (subset-safe for sub-clustering!)
                        max_row_idx = int(np.max(source_row_indices)) if len(source_row_indices) > 0 else -1
                        if isinstance(X_input, list):
                            if len(X_input) > 0:
                                if max_row_idx >= 0 and max_row_idx < len(X_input[0]):
                                    X_input = [arr[source_row_indices] for arr in X_input]
                                elif len(X_input[0]) > num_samples:
                                    X_input = [arr[:num_samples] for arr in X_input]
                        elif X_input is not None:
                            if max_row_idx >= 0 and max_row_idx < len(X_input):
                                X_input = X_input[source_row_indices]
                            elif len(X_input) > num_samples:
                                X_input = X_input[:num_samples]
                    except Exception:
                        X_input = None

                model_in_shape = model.input_shape
                is_multi_model_input = isinstance(model_in_shape, list) and len(model_in_shape) > 1
                if isinstance(model_in_shape, list) and not is_multi_model_input:
                    model_in_shape = model_in_shape[0]

                if X_input is None:
                    X_input = np.asarray(X, dtype=np.float32)

                if not isinstance(X_input, list):
                    X_input = np.asarray(X_input, dtype=np.float32)
                    if len(model_in_shape) == 3:
                        target_seq = model_in_shape[1]
                        target_ch = model_in_shape[2]
                        if X_input.ndim == 2:
                            if target_seq is not None and target_ch is not None and target_ch > 1 and X_input.shape[1] == target_seq * target_ch:
                                X_input = X_input.reshape(X_input.shape[0], target_seq, target_ch)
                            else:
                                if target_seq is not None:
                                    if X_input.shape[1] < target_seq:
                                        X_input = np.pad(X_input, ((0, 0), (0, target_seq - X_input.shape[1])), mode="constant")
                                    elif X_input.shape[1] > target_seq:
                                        X_input = X_input[:, :target_seq]
                                X_input = np.expand_dims(X_input, axis=-1)
                        elif X_input.ndim == 3:
                            if target_seq is not None:
                                if X_input.shape[1] < target_seq:
                                    X_input = np.pad(X_input, ((0, 0), (0, target_seq - X_input.shape[1]), (0, 0)), mode="constant")
                                elif X_input.shape[1] > target_seq:
                                    X_input = X_input[:, :target_seq, :]

                        if target_ch is not None and X_input.ndim == 3 and X_input.shape[2] != target_ch:
                            if X_input.shape[2] > target_ch:
                                X_input = X_input[:, :, :target_ch]
                            elif X_input.shape[2] == 1 and target_ch > 1:
                                X_input = np.repeat(X_input, target_ch, axis=-1)
                            else:
                                X_input = np.pad(X_input, ((0, 0), (0, 0), (0, target_ch - X_input.shape[2])), mode="constant")
                    elif len(model_in_shape) == 2:
                        target_dim = model_in_shape[1]
                        if X_input.ndim > 2:
                            X_input = X_input.reshape(X_input.shape[0], -1)
                        if target_dim is not None:
                            if X_input.shape[1] < target_dim:
                                X_input = np.pad(X_input, ((0, 0), (0, target_dim - X_input.shape[1])), mode="constant")
                            elif X_input.shape[1] > target_dim:
                                X_input = X_input[:, :target_dim]

                # 4. Locate or attach ClusteringLayer
                clustering_layer = None
                for layer in model.layers:
                    if isinstance(layer, ClusteringLayer) or layer.__class__.__name__ == "ClusteringLayer" or "clustering" in getattr(layer, "name", "").lower():
                        clustering_layer = layer
                        break

                outputs = model.outputs if isinstance(model.outputs, list) else [model.output]

                if clustering_layer is not None and getattr(clustering_layer, "n_clusters", None) == n_clusters:
                    bottleneck_tensor = clustering_layer.input
                    if isinstance(bottleneck_tensor, list):
                        bottleneck_tensor = bottleneck_tensor[0]

                    clustering_out_idx = 0
                    for idx, out_t in enumerate(outputs):
                        layer = None
                        if hasattr(out_t, "_keras_history"):
                            hist = out_t._keras_history
                            layer = hist[0] if isinstance(hist, tuple) else getattr(hist, "operation", None)
                        if layer is not None and (isinstance(layer, ClusteringLayer) or layer.__class__.__name__ == "ClusteringLayer" or "clustering" in getattr(layer, "name", "").lower()):
                            clustering_out_idx = idx
                            break

                    if len(outputs) == 2:
                        idec_model = model
                        clustering_out = outputs[clustering_out_idx]
                        recon_out = outputs[1 - clustering_out_idx]
                    else:
                        clustering_out = outputs[0]
                        recon_out = outputs[0]
                        idec_model = model
                else:
                    candidate_layers = []
                    for layer in model.layers[1:-1]:
                        l_cls = layer.__class__.__name__.lower()
                        if "dense" in l_cls:
                            units = getattr(layer, "units", None)
                            if units is not None:
                                candidate_layers.append((units, layer))
                            elif hasattr(layer, "output_shape") and layer.output_shape:
                                shape = layer.output_shape
                                if isinstance(shape, tuple) and len(shape) >= 2 and shape[-1] is not None:
                                    candidate_layers.append((shape[-1], layer))

                    if candidate_layers:
                        candidate_layers.sort(key=lambda item: item[0])
                        bottleneck_layer = candidate_layers[0][1]
                    else:
                        mid_idx = len(model.layers) // 2
                        bottleneck_layer = model.layers[mid_idx]

                    bottleneck_tensor = bottleneck_layer.output
                    if isinstance(bottleneck_tensor, list):
                        bottleneck_tensor = bottleneck_tensor[0]
                    if len(bottleneck_tensor.shape) > 2:
                        bottleneck_tensor = keras.layers.Flatten(name="latent_flatten")(bottleneck_tensor)

                    clustering_layer = ClusteringLayer(n_clusters=n_clusters, name="clustering_idec")
                    clustering_out = clustering_layer(bottleneck_tensor)
                    recon_out = outputs[0]
                    idec_model = keras.Model(inputs=model.inputs, outputs=[clustering_out, recon_out])
                    clustering_out_idx = 0

                # 5. Build encoder for latent representations
                encoder = keras.Model(inputs=model.inputs, outputs=bottleneck_tensor)

                # 6. Pre-train reconstruction branch if requested
                base_recon_src = X_input[0] if isinstance(X_input, list) else X_input
                target_recon = np.copy(base_recon_src)
                recon_shape = recon_out.shape
                if len(recon_shape) == 2 and target_recon.ndim == 3:
                    if target_recon.shape[-1] == 1:
                        target_recon = target_recon.squeeze(-1)
                    else:
                        target_recon = target_recon[:, :, 0]
                elif len(recon_shape) == 3 and target_recon.ndim == 2:
                    target_recon = np.expand_dims(target_recon, axis=-1)

                if len(recon_shape) >= 2 and recon_shape[1] is not None and target_recon.shape[1] != recon_shape[1]:
                    diff = recon_shape[1] - target_recon.shape[1]
                    if diff > 0:
                        pad_cfg = ((0, 0), (0, diff)) if target_recon.ndim == 2 else ((0, 0), (0, diff), (0, 0))
                        target_recon = np.pad(target_recon, pad_cfg, mode="constant")
                    else:
                        target_recon = target_recon[:, :recon_shape[1]]

                if len(recon_shape) == 3 and recon_shape[2] is not None and target_recon.ndim == 3 and target_recon.shape[2] != recon_shape[2]:
                    r_ch = recon_shape[2]
                    if target_recon.shape[2] > r_ch:
                        target_recon = target_recon[:, :, :r_ch]
                    elif target_recon.shape[2] == 1 and r_ch > 1:
                        target_recon = np.repeat(target_recon, r_ch, axis=-1)
                    else:
                        target_recon = np.pad(target_recon, ((0, 0), (0, 0), (0, r_ch - target_recon.shape[2])), mode="constant")

                if pretrain_epochs > 0:
                    try:
                        ae_model = keras.Model(inputs=model.inputs, outputs=recon_out)
                        ae_model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), loss="mse")
                        ae_model.fit(X_input, target_recon, batch_size=32, epochs=pretrain_epochs, verbose=0, shuffle=True)
                    except Exception as e:
                        warnings.warn(f"Autoencoder pre-training skipped: {e}")

                # 7. Extract bottleneck features Z and initialize ClusteringLayer with KMeans
                Z = encoder.predict(X_input, verbose=0)
                if Z.ndim > 2:
                    Z = Z.reshape(Z.shape[0], -1)

                if len(Z) < n_clusters:
                    raise ValueError(
                        f"IDEC clustering requires at least n_clusters ({n_clusters}) latent samples, got {len(Z)}."
                    )

                kmeans_init = KMeans(n_clusters=n_clusters, n_init=20, random_state=random_state)
                kmeans_init.fit(Z)
                clustering_layer.set_weights([kmeans_init.cluster_centers_])

                # 8. Iterative IDEC training loop if epochs > 0
                def compute_target_distribution(q: np.ndarray) -> np.ndarray:
                    weight = q ** 2 / np.maximum(q.sum(axis=0), 1e-10)
                    return (weight.T / np.maximum(weight.sum(axis=1), 1e-10)).T

                if epochs > 0:
                    losses = ["kld", "mse"] if clustering_out_idx == 0 else ["mse", "kld"]
                    loss_weights = [gamma, 1.0] if clustering_out_idx == 0 else [1.0, gamma]
                    idec_model.compile(
                        optimizer=keras.optimizers.Adam(learning_rate=0.001),
                        loss=losses,
                        loss_weights=loss_weights
                    )

                    current_P = None
                    for ep in range(epochs):
                        if ep % max(1, update_interval) == 0 or current_P is None:
                            curr_preds = idec_model.predict(X_input, verbose=0)
                            curr_Q = curr_preds[clustering_out_idx] if isinstance(curr_preds, list) else curr_preds
                            current_P = compute_target_distribution(curr_Q)

                        y_targets = [current_P, target_recon] if clustering_out_idx == 0 else [target_recon, current_P]
                        idec_model.fit(X_input, y_targets, batch_size=32, epochs=1, verbose=0, shuffle=True)

                # 9. Compute final soft probabilities Q and cluster assignments
                final_preds = idec_model.predict(X_input, verbose=0)
                Q = final_preds[clustering_out_idx] if isinstance(final_preds, list) else final_preds
                probabilities = np.asarray(Q, dtype=np.float64)
                cluster_labels = np.argmax(probabilities, axis=1).astype(int)
                confidence = np.max(probabilities, axis=1)
                if n_clusters <= 1:
                    uncertainty = np.zeros(len(probabilities), dtype=np.float64)
                else:
                    prob_safe = np.clip(probabilities, 1e-12, 1.0)
                    entropy = -np.sum(prob_safe * np.log(prob_safe), axis=1)
                    uncertainty = np.clip(entropy / np.log(n_clusters), 0.0, 1.0)

                Z = encoder.predict(X_input, verbose=0)
                if Z.ndim > 2:
                    Z = Z.reshape(Z.shape[0], -1)
                Z = np.asarray(Z, dtype=np.float64)

                training_run_id: Optional[str] = None
                try:
                    from app.services.lineage_service import LineageService
                    training_run_id = LineageService.resolve_latest_effective_training_run_id(model_id)
                except Exception:
                    training_run_id = None

                model_weights_sha256: Optional[str] = None
                try:
                    from app.services.reporting.identifiers import sha256_file
                    model_weights_sha256 = sha256_file(weights_path)
                except Exception:
                    model_weights_sha256 = None

                params = {
                    "model_id": model_id,
                    "n_clusters": n_clusters,
                    "epochs": epochs,
                    "pretrain_epochs": pretrain_epochs,
                    "gamma": gamma,
                    "update_interval": update_interval
                }
                if training_run_id is not None:
                    params["training_run_id"] = training_run_id
                if model_weights_sha256:
                    params["model_weights_sha256"] = model_weights_sha256
            finally:
                model = None
                idec_model = None
                encoder = None
                ae_model = None
                release_tf_session_if_idle(decrement=True)
        else:
            raise ValueError(f"Unsupported clustering algorithm: {algorithm}")

        params["standardize"] = bool(standardize)
        params["exclude_noise_silhouette"] = bool(exclude_noise_silhouette)
        params.setdefault("random_state", int(random_state) if random_state is not None else 42)
        params["reduction_method"] = method_norm
        params["reduction_metric"] = metric_norm
        if method_norm == "tsne":
            params["tsne_perplexity"] = float(tsne_perplexity)
            params["tsne_max_iter"] = int(tsne_max_iter)
        elif method_norm == "umap":
            params["umap_n_neighbors"] = int(umap_n_neighbors)
            params["umap_min_dist"] = float(umap_min_dist)
        if run_name and str(run_name).strip():
            params["name"] = str(run_name).strip()

        # Compute cluster distribution
        unique_labels, counts = np.unique(cluster_labels, return_counts=True)
        distribution = {int(k): int(v) for k, v in zip(unique_labels, counts)}

        # Soft Cluster Probabilities for non-IDEC algorithms (Student's t-distribution kernel)
        if algo_lower != "idec":
            unique_valid = sorted([int(c) for c in unique_labels if c >= 0])
            probabilities, confidence, uncertainty = ClusteringService._compute_soft_probabilities(
                X_proc, cluster_labels, unique_valid
            )
        else:
            unique_valid = list(range(n_clusters))

        eval_features = Z if algo_lower == "idec" and Z is not None else X_proc
        metrics = ClusteringService._compute_clustering_metrics(
            eval_features=eval_features,
            cluster_labels=cluster_labels,
            ground_truth=ground_truth,
            algo_lower=algo_lower,
            confidence=confidence,
            exclude_noise_silhouette=exclude_noise_silhouette,
        )

        # Compute Dimensionality Reduction Projection (PCA / t-SNE / UMAP, 2D and 3D)
        proj_input_matrix = Z if algo_lower == "idec" and Z is not None else X_proc

        pca_2d_coords: Optional[np.ndarray] = None
        pca_3d_coords: Optional[np.ndarray] = None
        explained_variance_2d: List[float] = []
        explained_variance_3d: List[float] = []
        reduction_info: Dict[str, Any] = {"method": method_norm}

        if compute_pca:
            pca_2d_coords, pca_3d_coords, explained_variance_2d, explained_variance_3d, reduction_info = (
                ClusteringService._compute_projection(
                    proj_input_matrix,
                    method=method_norm,
                    random_state=random_state,
                    tsne_perplexity=tsne_perplexity,
                    tsne_max_iter=tsne_max_iter,
                    umap_n_neighbors=umap_n_neighbors,
                    umap_min_dist=umap_min_dist,
                    reduction_metric=metric_norm,
                )
            )

        # Build hierarchical label map & per-sample path labels if sub-clustering
        cluster_label_map: Dict[str, str] = {}
        cluster_path_labels: Optional[List[str]] = None
        if run_kind == "subcluster" and label_prefix is not None:
            all_u = sorted([int(c) for c in unique_labels])
            cluster_label_map = ClusteringService._build_subcluster_label_map(all_u, label_prefix)
            cluster_path_labels = [
                cluster_label_map.get(str(int(c)), f"{label_prefix}.{ClusteringService._format_cluster_token(int(c))}")
                for c in cluster_labels
            ]

        prob_cluster_ids = list(range(probabilities.shape[1])) if algo_lower == "idec" and probabilities is not None else unique_valid
        points = ClusteringService._build_points_list(
            num_samples=num_samples,
            cluster_labels=cluster_labels,
            sample_ids=sample_ids,
            probabilities=probabilities,
            confidence=confidence,
            uncertainty=uncertainty,
            cluster_ids=prob_cluster_ids,
            coords_2d=pca_2d_coords if compute_pca else None,
            coords_3d=pca_3d_coords if compute_pca else None,
            reduction_method=method_norm,
            ground_truth=ground_truth,
            cluster_path_labels=cluster_path_labels,
            parent_cluster_paths=parent_cluster_paths,
            source_row_indices=source_row_indices,
        )

        # Save clustering results to persistent storage
        clustering_id = str(uuid.uuid4())
        effective_root_id = root_clustering_id or (clustering_id if run_kind == "standard" else parent_clustering_id)
        dest_dir = CLUSTERS_DIR / project_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        result_file = dest_dir / f"{clustering_id}.npz"

        reduction_info["scaler"] = scaler_info
        reduction_info["execution_environment"] = collect_execution_environment()

        save_dict: Dict[str, Any] = {
            "cluster_labels": cluster_labels,
            "distribution": np.array(list(distribution.items())),
            "probabilities": probabilities,
            "confidence": confidence,
            "uncertainty": uncertainty,
            "cluster_ids": np.array(unique_valid, dtype=int),
            "sample_ids": np.array(sample_ids, dtype=str),
            "source_row_indices": source_row_indices,
            "reduction_method": np.array(method_norm),
            "reduction_info_json": np.array(json.dumps(sanitize_for_json(reduction_info))),
            "proj_input_matrix": np.asarray(proj_input_matrix, dtype=np.float64),
        }
        if compute_pca and pca_2d_coords is not None and pca_3d_coords is not None:
            save_dict["pca_2d"] = pca_2d_coords
            save_dict["pca_3d"] = pca_3d_coords
            save_dict["explained_variance_2d"] = np.array(explained_variance_2d, dtype=np.float64)
            save_dict["explained_variance_3d"] = np.array(explained_variance_3d, dtype=np.float64)
        if ground_truth is not None:
            save_dict["ground_truth"] = ground_truth

        final_lineage: Dict[str, Any] = dict(lineage_info or {})
        if run_kind != "standard":
            final_lineage.update({
                "run_kind": run_kind,
                "hierarchy_depth": int(hierarchy_depth),
                "parent_clustering_id": parent_clustering_id,
                "root_clustering_id": effective_root_id,
                "parent_clusters": [int(c) for c in (parent_clusters or [])],
                "label_prefix": label_prefix,
            })
            if run_name and str(run_name).strip():
                final_lineage["name"] = str(run_name).strip()
            save_dict["cluster_label_map_json"] = np.array(json.dumps(sanitize_for_json(cluster_label_map)))
            save_dict["lineage_json"] = np.array(json.dumps(sanitize_for_json(final_lineage)))
            if cluster_path_labels is not None:
                save_dict["cluster_path_labels"] = np.array(cluster_path_labels, dtype=str)
            if parent_cluster_labels is not None:
                save_dict["parent_cluster_labels"] = np.asarray(parent_cluster_labels, dtype=int)
            if parent_cluster_paths is not None:
                save_dict["parent_cluster_paths"] = np.array([str(x) for x in parent_cluster_paths], dtype=str)
            if root_cluster_labels is not None:
                save_dict["root_cluster_labels"] = np.array([str(x) for x in root_cluster_labels], dtype=str)

        np.savez_compressed(str(result_file), **save_dict)

        metrics["num_samples"] = int(len(save_dict["cluster_labels"]))
        now = datetime.now(timezone.utc).isoformat()
        parent_clusters_json_val = json.dumps([int(c) for c in parent_clusters]) if parent_clusters is not None else None
        with get_db_connection() as conn:
            conn.execute(
                """
                INSERT INTO clusterings (
                    id, project_id, source_type, source_id, algorithm,
                    params_json, result_path, pca_path, metrics_json, created_at,
                    parent_clustering_id, root_clustering_id, parent_clusters_json,
                    hierarchy_depth, run_kind
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clustering_id, project_id, source_type, source_id, algo_lower,
                    json.dumps(sanitize_for_json(params)),
                    str(result_file),
                    str(result_file),
                    json.dumps(sanitize_for_json(metrics)),
                    now,
                    parent_clustering_id,
                    effective_root_id if run_kind != "standard" else None,
                    parent_clusters_json_val,
                    int(hierarchy_depth),
                    run_kind,
                )
            )
            conn.commit()

        c_row_stub = {
            "id": clustering_id,
            "project_id": project_id,
            "source_type": source_type,
            "source_id": source_id,
            "algorithm": algo_lower,
            "run_kind": run_kind,
            "parent_clustering_id": parent_clustering_id,
            "root_clustering_id": effective_root_id if run_kind != "standard" else None,
            "parent_clusters_json": parent_clusters_json_val,
            "hierarchy_depth": int(hierarchy_depth),
        }
        lin_meta = {
            "run_kind": run_kind,
            "parent_clustering_id": parent_clustering_id,
            "root_clustering_id": effective_root_id if run_kind != "standard" else None,
            "parent_clusters": [int(c) for c in (parent_clusters or [])],
            "hierarchy_depth": int(hierarchy_depth),
            "label_prefix": label_prefix,
            "cluster_label_map": cluster_label_map,
            "lineage": final_lineage,
        }
        breadcrumbs = ClusteringService._build_lineage_breadcrumbs(
            clustering_id=clustering_id,
            c_data=c_row_stub,
            lineage_meta=lin_meta,
            num_samples=num_samples,
        )

        return sanitize_for_json({
            "clustering_id": clustering_id,
            "project_id": project_id,
            "source_type": source_type,
            "source_id": source_id,
            "algorithm": algo_lower,
            "run_kind": run_kind,
            "parent_clustering_id": parent_clustering_id,
            "root_clustering_id": effective_root_id if run_kind != "standard" else None,
            "parent_clusters": [int(c) for c in (parent_clusters or [])],
            "hierarchy_depth": int(hierarchy_depth),
            "label_prefix": label_prefix,
            "cluster_label_map": cluster_label_map,
            "lineage": final_lineage,
            "lineage_breadcrumbs": breadcrumbs,
            "children": [],
            "reduction_method": method_norm,
            "reduction_info": reduction_info,
            "params": params,
            "num_samples": num_samples,
            "feature_dim": feature_dim,
            "cluster_distribution": distribution,
            "metrics": metrics,
            "has_ground_truth": has_ground_truth,
            "ground_truth_unique_count": ground_truth_unique_count,
            "is_discrete_ground_truth": is_discrete_ground_truth,
            "explained_variance_2d": explained_variance_2d,
            "explained_variance_3d": explained_variance_3d,
            "points": points,
            "available_extra_columns": DataManager.get_available_extra_columns(resolved_ds_id) if resolved_ds_id else []
        })

    @staticmethod
    def _load_subcluster_feature_matrix(
        parent_row: Dict[str, Any],
        parent_npz_arrays: Dict[str, np.ndarray],
        parent_source_row_indices: np.ndarray,
        parent_sample_ids: List[str],
        parent_ds_id: Optional[str],
        feature_space: str = "auto",
        override_source_type: Optional[str] = None,
        override_source_id: Optional[str] = None,
    ) -> Tuple[np.ndarray, str, str, Optional[str], str]:
        """
        Resolves the feature matrix aligned 1-to-1 with all rows of the parent clustering run.
        Returns (X_parent_aligned, effective_source_type, effective_source_id, resolved_ds_id, feature_space_used).
        """
        fs = str(feature_space or "auto").strip().lower()
        if fs not in ("auto", "source", "parent_representation", "override"):
            raise ValueError(
                f"Unsupported feature_space '{feature_space}'. Expected 'auto', 'source', 'parent_representation', or 'override'."
            )

        parent_n = len(parent_source_row_indices)
        parent_src_type = str(parent_row.get("source_type") or "dataset")
        parent_src_id = str(parent_row.get("source_id") or "")
        parent_algo = str(parent_row.get("algorithm") or "").strip().lower()
        project_id = str(parent_row.get("project_id") or "")

        # 1. Explicit override feature set / dataset
        if override_source_id is not None and str(override_source_id).strip():
            ov_id = str(override_source_id).strip()
            ov_type = str(override_source_type or "features").strip().lower()
            if ov_type not in ("dataset", "processed", "features", "feature"):
                raise ValueError(f"Unsupported override_source_type '{ov_type}'.")

            with get_db_connection() as conn:
                if ov_type in ("dataset", "processed"):
                    rec = conn.execute("SELECT id, project_id FROM datasets WHERE id = ?", (ov_id,)).fetchone()
                else:
                    rec = conn.execute("SELECT id, project_id, dataset_id FROM features WHERE id = ?", (ov_id,)).fetchone()
            if not rec:
                raise ValueError(f"Override source ({ov_type}: {ov_id}) not found.")
            if project_id and rec["project_id"] and str(rec["project_id"]) != project_id:
                raise ValueError("Override source belongs to a different project.")

            ov_ds_id = ClusteringService._resolve_dataset_id(ov_type, ov_id)
            if parent_ds_id and ov_ds_id and str(ov_ds_id) != str(parent_ds_id):
                raise ValueError(
                    "Override source belongs to a different dataset than the parent clustering run."
                )

            X_ov, _, ov_meta = ClusteringService.load_source_matrix(ov_type, ov_id)
            ov_sids_raw = ov_meta.get("sample_ids")
            ov_sids = [str(s) for s in ov_sids_raw] if ov_sids_raw is not None else None
            max_idx = int(np.max(parent_source_row_indices)) if parent_n > 0 else -1

            if max_idx >= 0 and max_idx < len(X_ov):
                # Prefer direct source_row_indices when sample IDs agree or are default zero-indexed
                ids_agree = True
                if ov_sids is not None and len(ov_sids) == len(X_ov) and not DataManager._is_default_zero_indexed(ov_sids):
                    if not DataManager._is_default_zero_indexed(parent_sample_ids):
                        ids_agree = all(
                            ov_sids[int(parent_source_row_indices[i])] == str(parent_sample_ids[i])
                            for i in range(parent_n)
                        )
                if ids_agree:
                    return (
                        np.asarray(X_ov[parent_source_row_indices], dtype=np.float64),
                        ov_type,
                        ov_id,
                        ov_ds_id or parent_ds_id,
                        "override",
                    )

            # Fallback to strict sample_id alignment
            if ov_sids is not None and len(ov_sids) == len(X_ov):
                idx_map = ClusteringService._align_rows_by_sample_ids(parent_sample_ids, ov_sids, len(X_ov))
                if all(idx is not None for idx in idx_map):
                    chosen = np.array([int(idx) for idx in idx_map], dtype=np.int64)
                    return (
                        np.asarray(X_ov[chosen], dtype=np.float64),
                        ov_type,
                        ov_id,
                        ov_ds_id or parent_ds_id,
                        "override",
                    )

            raise ValueError(
                f"Override source ({ov_type}: {ov_id}) has {len(X_ov)} samples and does not cover all samples required by the parent clustering."
            )
        elif fs == "override":
            raise ValueError("feature_space='override' requires 'override_source_id'.")

        # 2. Parent representation (mandatory when requested; default for IDEC)
        use_parent_rep = (fs == "parent_representation") or (fs == "auto" and parent_algo == "idec")
        if use_parent_rep:
            if "proj_input_matrix" in parent_npz_arrays:
                mat = np.asarray(parent_npz_arrays["proj_input_matrix"], dtype=np.float64)
                if mat.ndim == 1:
                    mat = mat.reshape(-1, 1)
                elif mat.ndim > 2:
                    mat = mat.reshape(mat.shape[0], -1)
                if mat.shape[0] == parent_n:
                    return mat, parent_src_type, parent_src_id, parent_ds_id, "parent_representation"
            if parent_algo == "idec" or fs == "parent_representation":
                raise ValueError(
                    "Parent clustering run does not have a persisted representation matrix (proj_input_matrix). "
                    "Use feature_space='source' or re-run the parent clustering."
                )

        # 3. Load original source matrix sliced by parent_source_row_indices (with graceful fallback if source deleted)
        try:
            X_full, _, _ = ClusteringService.load_source_matrix(parent_src_type, parent_src_id)
            max_idx = int(np.max(parent_source_row_indices)) if parent_n > 0 else -1
            if max_idx >= 0 and max_idx < len(X_full):
                return (
                    np.asarray(X_full[parent_source_row_indices], dtype=np.float64),
                    parent_src_type,
                    parent_src_id,
                    parent_ds_id,
                    "source",
                )
        except Exception:
            pass

        # Fallback to parent's saved proj_input_matrix if original dataset/features were deleted
        if "proj_input_matrix" in parent_npz_arrays:
            mat = np.asarray(parent_npz_arrays["proj_input_matrix"], dtype=np.float64)
            if mat.ndim == 1:
                mat = mat.reshape(-1, 1)
            elif mat.ndim > 2:
                mat = mat.reshape(mat.shape[0], -1)
            if mat.shape[0] == parent_n:
                return mat, parent_src_type, parent_src_id, parent_ds_id, "parent_representation_fallback"

        raise ValueError(
            "Could not load source matrix or saved representation for parent clustering run."
        )

    @staticmethod
    def run_subclustering(
        parent_clustering_id: str,
        parent_clusters: List[int],
        split_mode: str = "pooled",
        feature_space: str = "auto",
        override_source_type: Optional[str] = None,
        override_source_id: Optional[str] = None,
        auto_merge: bool = False,
        name: Optional[str] = None,
        algorithm: str = "kmeans",
        n_clusters: int = 3,
        init: str = "k-means++",
        n_init: int = 10,
        eps: float = 0.5,
        min_samples: Optional[int] = 5,
        metric: str = "euclidean",
        min_cluster_size: int = 5,
        cluster_selection_epsilon: float = 0.0,
        cluster_selection_method: str = "eom",
        max_eps: Optional[float] = None,
        xi: float = 0.05,
        standardize: bool = True,
        random_state: int = 42,
        compute_pca: bool = True,
        reduction_method: str = "pca",
        tsne_perplexity: float = 30.0,
        tsne_max_iter: int = 500,
        umap_n_neighbors: int = 15,
        umap_min_dist: float = 0.1,
        reduction_metric: str = "euclidean",
        include_ground_truth: bool = True,
        exclude_noise_silhouette: bool = True,
        model_id: Optional[str] = None,
        epochs: int = 15,
        pretrain_epochs: int = 5,
        gamma: float = 0.1,
        update_interval: int = 1,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Splits one or more clusters from an existing saved clustering run into sub-clusters.
        Supports:
          - Single cluster, multi-cluster pooled (`split_mode='pooled'`), or per-cluster batch (`split_mode='separate'`).
          - Noise (-1) re-clustering.
          - Unlimited recursive sub-clustering depth with exact `source_row_indices` composition.
          - Feature space selection (`auto`, `source`, `parent_representation`, `override`).
          - Optional `auto_merge=True` to also materialize a full-dataset merged hierarchical run.
        """
        mode_norm = str(split_mode or "pooled").strip().lower()
        if mode_norm not in ("pooled", "separate"):
            raise ValueError(f"Unsupported split_mode '{split_mode}'. Expected 'pooled' or 'separate'.")

        method_norm = str(reduction_method or "pca").strip().lower()
        if method_norm not in ("pca", "tsne", "umap"):
            raise ValueError(
                f"Unsupported reduction_method '{reduction_method}'. Must be one of: pca, tsne, umap."
            )
        metric_norm = str(reduction_metric or "euclidean").strip().lower() or "euclidean"

        if not parent_clusters:
            raise ValueError("At least one parent cluster label must be selected for sub-clustering.")
        # Deduplicate while preserving order
        selected_clusters: List[int] = []
        for c in parent_clusters:
            ci = int(c)
            if ci not in selected_clusters:
                selected_clusters.append(ci)

        with get_db_connection() as conn:
            prow = conn.execute("SELECT * FROM clusterings WHERE id = ?", (str(parent_clustering_id),)).fetchone()
            if not prow:
                raise ValueError(f"Parent clustering run {parent_clustering_id} not found")
            parent_data = dict(prow)

        parent_path = ClusteringService._extract_npz_path(parent_data, str(parent_clustering_id))
        parent_params: Dict[str, Any] = {}
        try:
            parent_params = json.loads(parent_data.get("params_json") or "{}")
        except Exception:
            parent_params = {}

        parent_arrays: Dict[str, np.ndarray] = {}
        with np.load(str(parent_path), allow_pickle=False) as pnpz:
            for k in pnpz.files:
                parent_arrays[k] = pnpz[k]

        if "cluster_labels" not in parent_arrays:
            raise ValueError(f"Parent clustering run {parent_clustering_id} is missing cluster_labels.")

        parent_labels = np.asarray(parent_arrays["cluster_labels"], dtype=int).reshape(-1)
        parent_n = len(parent_labels)
        available_parent_clusters = set(int(c) for c in np.unique(parent_labels))
        missing_clusters = [c for c in selected_clusters if c not in available_parent_clusters]
        if missing_clusters:
            raise ValueError(
                f"Invalid parent cluster label(s) {missing_clusters} for clustering {parent_clustering_id}. "
                f"Available clusters: {sorted(available_parent_clusters)}."
            )

        parent_lin_meta = ClusteringService._parse_lineage_metadata(parent_data, parent_arrays, parent_params)
        parent_label_map = parent_lin_meta["cluster_label_map"]
        parent_depth = int(parent_lin_meta["hierarchy_depth"])
        root_id = parent_lin_meta["root_clustering_id"] or str(parent_clustering_id)
        project_id = str(parent_data["project_id"])
        parent_ds_id = ClusteringService._resolve_dataset_id(
            parent_data.get("source_type", ""), parent_data.get("source_id", "")
        )

        # Resolve parent's exact source_row_indices & canonical sample_ids
        if "source_row_indices" in parent_arrays and len(parent_arrays["source_row_indices"]) == parent_n:
            parent_source_row_indices = np.asarray(parent_arrays["source_row_indices"], dtype=np.int64).reshape(-1)
        else:
            parent_source_row_indices = np.arange(parent_n, dtype=np.int64)

        if "sample_ids" in parent_arrays and len(parent_arrays["sample_ids"]) == parent_n:
            parent_sample_ids = ClusteringService._decode_str_array(parent_arrays["sample_ids"])
        else:
            parent_sample_ids = [str(i) for i in range(parent_n)]
            if parent_ds_id:
                try:
                    full_sids = DataManager.load_sample_ids(parent_ds_id, expected_count=None)
                    if full_sids and len(full_sids) > int(np.max(parent_source_row_indices)):
                        parent_sample_ids = [str(full_sids[int(idx)]) for idx in parent_source_row_indices]
                except Exception:
                    pass

        parent_gt = parent_arrays.get("ground_truth")
        if parent_gt is not None:
            parent_gt = ClusteringService._sanitize_ground_truth(parent_gt, parent_n, include_ground_truth=True)

        # Parent per-sample display paths and root cluster labels
        if "cluster_path_labels" in parent_arrays and len(parent_arrays["cluster_path_labels"]) == parent_n:
            parent_sample_paths = ClusteringService._decode_str_array(parent_arrays["cluster_path_labels"])
        else:
            parent_sample_paths = [
                ClusteringService._resolve_cluster_display_token(int(c), parent_label_map)
                for c in parent_labels
            ]

        if "root_cluster_labels" in parent_arrays and len(parent_arrays["root_cluster_labels"]) == parent_n:
            parent_root_labels = ClusteringService._decode_str_array(parent_arrays["root_cluster_labels"])
        else:
            parent_root_labels = [
                ClusteringService._format_cluster_token(int(c))
                for c in parent_labels
            ]

        # Build ancestor snapshot chain for self-contained child resilience if parent is deleted later
        prev_ancestors = list(parent_lin_meta.get("lineage", {}).get("ancestors") or [])
        parent_snapshot = {
            "clustering_id": str(parent_clustering_id),
            "algorithm": parent_data.get("algorithm"),
            "run_kind": parent_lin_meta["run_kind"],
            "hierarchy_depth": parent_depth,
            "label_prefix": parent_lin_meta["label_prefix"],
            "num_samples": parent_n,
        }
        ancestors_for_child = prev_ancestors + [parent_snapshot]

        # Resolve feature matrix aligned with parent rows
        X_parent, eff_src_type, eff_src_id, eff_ds_id, feature_space_used = (
            ClusteringService._load_subcluster_feature_matrix(
                parent_row=parent_data,
                parent_npz_arrays=parent_arrays,
                parent_source_row_indices=parent_source_row_indices,
                parent_sample_ids=parent_sample_ids,
                parent_ds_id=parent_ds_id,
                feature_space=feature_space,
                override_source_type=override_source_type,
                override_source_id=override_source_id,
            )
        )

        def _run_for_cluster_group(target_group: List[int]) -> Dict[str, Any]:
            mask = np.isin(parent_labels, target_group)
            local_idx = np.where(mask)[0]
            if len(local_idx) < 2:
                raise ValueError(
                    f"Selected cluster(s) {target_group} contain fewer than 2 samples ({len(local_idx)}); "
                    "sub-clustering requires at least 2 samples."
                )
            display_tokens = [
                ClusteringService._resolve_cluster_display_token(c, parent_label_map)
                for c in target_group
            ]
            prefix = "+".join(display_tokens)

            sub_X = X_parent[local_idx]
            sub_gt = parent_gt[local_idx] if parent_gt is not None else None
            sub_sids = [parent_sample_ids[int(i)] for i in local_idx]
            sub_row_indices = parent_source_row_indices[local_idx]
            sub_parent_labels = parent_labels[local_idx]
            sub_parent_paths = [parent_sample_paths[int(i)] for i in local_idx]
            sub_root_labels = [parent_root_labels[int(i)] for i in local_idx]

            lineage_payload = {
                "parent_cluster_display": display_tokens,
                "feature_space": feature_space_used,
                "split_mode": mode_norm,
                "override_source_type": override_source_type if feature_space_used == "override" else None,
                "override_source_id": override_source_id if feature_space_used == "override" else None,
                "ancestors": ancestors_for_child,
            }

            return ClusteringService._execute_clustering_on_matrix(
                project_id=project_id,
                source_type=eff_src_type,
                source_id=eff_src_id,
                resolved_ds_id=eff_ds_id,
                X=sub_X,
                ground_truth=sub_gt,
                sample_ids=sub_sids,
                source_row_indices=sub_row_indices,
                algorithm=algorithm,
                n_clusters=n_clusters,
                init=init,
                n_init=n_init,
                eps=eps,
                min_samples=min_samples,
                metric=metric,
                min_cluster_size=min_cluster_size,
                cluster_selection_epsilon=cluster_selection_epsilon,
                cluster_selection_method=cluster_selection_method,
                max_eps=max_eps,
                xi=xi,
                standardize=standardize,
                random_state=random_state,
                compute_pca=compute_pca,
                reduction_method=method_norm,
                tsne_perplexity=tsne_perplexity,
                tsne_max_iter=tsne_max_iter,
                umap_n_neighbors=umap_n_neighbors,
                umap_min_dist=umap_min_dist,
                reduction_metric=metric_norm,
                include_ground_truth=include_ground_truth,
                exclude_noise_silhouette=exclude_noise_silhouette,
                model_id=model_id,
                epochs=epochs,
                pretrain_epochs=pretrain_epochs,
                gamma=gamma,
                update_interval=update_interval,
                run_kind="subcluster",
                parent_clustering_id=str(parent_clustering_id),
                root_clustering_id=str(root_id),
                parent_clusters=target_group,
                hierarchy_depth=parent_depth + 1,
                label_prefix=prefix,
                parent_cluster_labels=sub_parent_labels,
                parent_cluster_paths=sub_parent_paths,
                root_cluster_labels=sub_root_labels,
                lineage_info=lineage_payload,
                run_name=name,
            )

        created_results: List[Dict[str, Any]] = []
        skipped_clusters: List[Dict[str, Any]] = []

        if mode_norm == "pooled" or len(selected_clusters) == 1:
            created_results.append(_run_for_cluster_group(selected_clusters))
        else:
            for c_id in selected_clusters:
                cnt = int(np.sum(parent_labels == c_id))
                if cnt < 2:
                    skipped_clusters.append({
                        "cluster": int(c_id),
                        "display": ClusteringService._resolve_cluster_display_token(c_id, parent_label_map),
                        "sample_count": cnt,
                        "reason": "Fewer than 2 samples",
                    })
                    continue
                created_results.append(_run_for_cluster_group([c_id]))
            if not created_results:
                raise ValueError(
                    "None of the selected clusters contain at least 2 samples; sub-clustering requires at least 2 samples per cluster."
                )

        child_ids = [r["clustering_id"] for r in created_results]
        child_summaries = [
            {
                "clustering_id": r["clustering_id"],
                "parent_clusters": r["parent_clusters"],
                "label_prefix": r["label_prefix"],
                "cluster_label_map": r["cluster_label_map"],
                "num_samples": r["num_samples"],
                "cluster_distribution": r["cluster_distribution"],
                "metrics": r["metrics"],
            }
            for r in created_results
        ]

        merged_run: Optional[Dict[str, Any]] = None
        if auto_merge and child_ids:
            merged_run = ClusteringService.merge_subclusters(
                base_clustering_id=str(parent_clustering_id),
                child_clustering_ids=child_ids,
                recompute_projection=False,
                name=f"{name} (Merged)" if (name and str(name).strip()) else None,
            )

        # Choose primary payload: for separate+auto_merge return merged view; otherwise first child run
        primary = dict(merged_run if (mode_norm == "separate" and merged_run is not None) else created_results[0])
        primary["split_mode"] = mode_norm
        primary["feature_space_used"] = feature_space_used
        primary["child_clustering_ids"] = child_ids
        primary["child_runs"] = child_summaries
        primary["skipped_clusters"] = skipped_clusters
        primary["merged_clustering_id"] = merged_run["clustering_id"] if merged_run is not None else None
        if merged_run is not None and primary.get("clustering_id") != merged_run["clustering_id"]:
            primary["merged_run"] = merged_run

        return sanitize_for_json(primary)

    @staticmethod
    def merge_subclusters(
        base_clustering_id: str,
        child_clustering_ids: Optional[List[str]] = None,
        recompute_projection: bool = False,
        reduction_method: Optional[str] = None,
        tsne_perplexity: float = 30.0,
        tsne_max_iter: int = 500,
        umap_n_neighbors: int = 15,
        umap_min_dist: float = 0.1,
        reduction_metric: str = "euclidean",
        random_state: Optional[int] = None,
        name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Merges one or more non-overlapping descendant sub-clustering runs back into the base
        clustering run's full sample set, producing a persistent full-dataset hierarchical clustering run
        (`run_kind='merged'`).
        """
        with get_db_connection() as conn:
            base_row = conn.execute(
                "SELECT * FROM clusterings WHERE id = ?", (str(base_clustering_id),)
            ).fetchone()
            if not base_row:
                raise ValueError(f"Base clustering run {base_clustering_id} not found")
            base_data = dict(base_row)
            project_id = str(base_data["project_id"])
            all_proj_rows = {
                str(r["id"]): dict(r)
                for r in conn.execute(
                    "SELECT * FROM clusterings WHERE project_id = ?", (project_id,)
                ).fetchall()
            }

        base_path = ClusteringService._extract_npz_path(base_data, str(base_clustering_id))
        base_params: Dict[str, Any] = {}
        try:
            base_params = json.loads(base_data.get("params_json") or "{}")
        except Exception:
            base_params = {}

        base_arrays: Dict[str, np.ndarray] = {}
        with np.load(str(base_path), allow_pickle=False) as bnpz:
            for k in bnpz.files:
                base_arrays[k] = bnpz[k]

        if "cluster_labels" not in base_arrays:
            raise ValueError(f"Base clustering run {base_clustering_id} is missing cluster_labels.")

        base_labels = np.asarray(base_arrays["cluster_labels"], dtype=int).reshape(-1)
        base_n = len(base_labels)
        base_lin_meta = ClusteringService._parse_lineage_metadata(base_data, base_arrays, base_params)
        base_label_map = base_lin_meta["cluster_label_map"]
        base_root_id = base_lin_meta["root_clustering_id"] or str(base_clustering_id)
        base_depth = int(base_lin_meta["hierarchy_depth"])
        base_algo = str(base_data.get("algorithm") or "kmeans").strip().lower()
        base_src_type = str(base_data.get("source_type") or "dataset")
        base_src_id = str(base_data.get("source_id") or "")
        resolved_ds_id = ClusteringService._resolve_dataset_id(base_src_type, base_src_id)

        if "source_row_indices" in base_arrays and len(base_arrays["source_row_indices"]) == base_n:
            base_row_indices = np.asarray(base_arrays["source_row_indices"], dtype=np.int64).reshape(-1)
        else:
            base_row_indices = np.arange(base_n, dtype=np.int64)

        if "sample_ids" in base_arrays and len(base_arrays["sample_ids"]) == base_n:
            base_sample_ids = ClusteringService._decode_str_array(base_arrays["sample_ids"])
        else:
            base_sample_ids = [str(i) for i in range(base_n)]

        base_gt = base_arrays.get("ground_truth")
        if base_gt is not None:
            base_gt = ClusteringService._sanitize_ground_truth(base_gt, base_n, include_ground_truth=True)

        if "cluster_path_labels" in base_arrays and len(base_arrays["cluster_path_labels"]) == base_n:
            base_paths = ClusteringService._decode_str_array(base_arrays["cluster_path_labels"])
        else:
            base_paths = [
                ClusteringService._resolve_cluster_display_token(int(c), base_label_map)
                for c in base_labels
            ]

        if "root_cluster_labels" in base_arrays and len(base_arrays["root_cluster_labels"]) == base_n:
            base_root_labels = ClusteringService._decode_str_array(base_arrays["root_cluster_labels"])
        else:
            base_root_labels = [ClusteringService._format_cluster_token(int(c)) for c in base_labels]

        # Build fast lookup from source_row_index -> base position
        row_idx_to_base_pos: Dict[int, int] = {int(r_idx): pos for pos, r_idx in enumerate(base_row_indices)}

        # Helper to compute ancestor chain from base -> node_id (exclusive of base, inclusive of node_id)
        def _path_from_base(target_id: str) -> Optional[List[str]]:
            chain: List[str] = []
            cur = str(target_id)
            seen = set()
            while cur and cur != str(base_clustering_id):
                if cur in seen or cur not in all_proj_rows:
                    return None
                seen.add(cur)
                chain.append(cur)
                cur = str(all_proj_rows[cur].get("parent_clustering_id") or "")
            if cur != str(base_clustering_id):
                return None
            chain.reverse()
            return chain

        # Determine which sub-clusterings to merge
        requested_ids: List[str] = []
        if child_clustering_ids:
            for cid in child_clustering_ids:
                cs = str(cid).strip()
                if cs and cs not in requested_ids:
                    requested_ids.append(cs)
        else:
            # Auto-select latest non-overlapping direct sub-cluster children of base
            direct_subs = [
                r for r in all_proj_rows.values()
                if str(r.get("parent_clustering_id") or "") == str(base_clustering_id)
                and str(r.get("run_kind") or "standard").lower() == "subcluster"
            ]
            direct_subs.sort(key=lambda r: str(r.get("created_at") or ""), reverse=True)
            claimed_parent_clusters: set = set()
            for r in direct_subs:
                pcs: List[int] = []
                try:
                    pcs = [int(x) for x in json.loads(r.get("parent_clusters_json") or "[]")]
                except Exception:
                    pcs = []
                if not pcs or any(c in claimed_parent_clusters for c in pcs):
                    continue
                claimed_parent_clusters.update(pcs)
                requested_ids.append(str(r["id"]))

        if not requested_ids:
            raise ValueError(
                f"No child sub-clustering runs found to merge for clustering {base_clustering_id}."
            )

        # Validate descendants and expand intermediate ancestors between base and any nested grandchild
        ordered_plan_ids: List[str] = []
        ancestors_map: Dict[str, set] = {}
        for tid in requested_ids:
            if tid not in all_proj_rows:
                raise ValueError(f"Child clustering run {tid} not found in project.")
            row_t = all_proj_rows[tid]
            rk = str(row_t.get("run_kind") or "standard").lower()
            if rk != "subcluster":
                raise ValueError(f"Clustering run {tid} is not a sub-clustering run (run_kind='{rk}').")
            path_chain = _path_from_base(tid)
            if not path_chain:
                raise ValueError(
                    f"Clustering run {tid} is not a descendant of base clustering {base_clustering_id}."
                )
            for idx_in_chain, node_id in enumerate(path_chain):
                if node_id not in ordered_plan_ids:
                    ordered_plan_ids.append(node_id)
                ancestors_map.setdefault(node_id, set()).update(path_chain[:idx_in_chain])

        # Load each planned sub-cluster's arrays & sort by hierarchy_depth ascending
        plan_items: List[Dict[str, Any]] = []
        for nid in ordered_plan_ids:
            nd = all_proj_rows[nid]
            np_path = ClusteringService._extract_npz_path(nd, nid)
            n_params = {}
            try:
                n_params = json.loads(nd.get("params_json") or "{}")
            except Exception:
                pass
            with np.load(str(np_path), allow_pickle=False) as nnpz:
                n_labels = np.asarray(nnpz["cluster_labels"], dtype=int).reshape(-1)
                n_row_indices = (
                    np.asarray(nnpz["source_row_indices"], dtype=np.int64).reshape(-1)
                    if "source_row_indices" in nnpz
                    else None
                )
                n_sids = ClusteringService._decode_str_array(nnpz["sample_ids"]) if "sample_ids" in nnpz else None
                n_lin = ClusteringService._parse_lineage_metadata(nd, nnpz, n_params)
                if "cluster_path_labels" in nnpz and len(nnpz["cluster_path_labels"]) == len(n_labels):
                    n_paths = ClusteringService._decode_str_array(nnpz["cluster_path_labels"])
                else:
                    lmap = n_lin["cluster_label_map"]
                    pref = n_lin["label_prefix"] or ""
                    n_paths = [
                        lmap.get(str(int(c)), f"{pref}.{ClusteringService._format_cluster_token(int(c))}" if pref else ClusteringService._format_cluster_token(int(c)))
                        for c in n_labels
                    ]
            if n_row_indices is None or len(n_row_indices) != len(n_labels):
                if n_sids is None:
                    raise ValueError(f"Sub-clustering {nid} lacks source_row_indices and sample_ids.")
                aligned = ClusteringService._align_rows_by_sample_ids(n_sids, base_sample_ids, base_n)
                if any(a is None for a in aligned):
                    raise ValueError(f"Sub-clustering {nid} contains samples not present in base clustering.")
                n_row_indices = np.array([int(base_row_indices[int(a)]) for a in aligned], dtype=np.int64)

            plan_items.append({
                "id": nid,
                "depth": int(n_lin["hierarchy_depth"]),
                "parent_clusters": n_lin["parent_clusters"],
                "row_indices": n_row_indices,
                "paths": n_paths,
            })

        plan_items.sort(key=lambda item: (item["depth"], ordered_plan_ids.index(item["id"])))

        # Apply refinements in depth order, rejecting sibling/non-ancestor overlaps
        merged_paths = list(base_paths)
        refined_by: List[Optional[str]] = [None] * base_n
        split_parent_clusters_set: set = set()
        max_merged_depth = base_depth

        for item in plan_items:
            nid = item["id"]
            nid_ancestors = ancestors_map.get(nid, set())
            max_merged_depth = max(max_merged_depth, int(item["depth"]))
            for local_i, r_idx in enumerate(item["row_indices"]):
                pos = row_idx_to_base_pos.get(int(r_idx))
                if pos is None:
                    raise ValueError(
                        f"Sub-clustering {nid} references row index {int(r_idx)} not present in base clustering {base_clustering_id}."
                    )
                prev_owner = refined_by[pos]
                if prev_owner is not None and prev_owner not in nid_ancestors:
                    raise ValueError(
                        f"Conflicting sub-clustering runs ({prev_owner} and {nid}) overlap on the same samples. "
                        "Please select non-overlapping child sub-clusterings to merge."
                    )
                refined_by[pos] = nid
                merged_paths[pos] = str(item["paths"][local_i])
                split_parent_clusters_set.add(int(base_labels[pos]))

        # Deterministically assign canonical integer cluster_labels from merged paths
        unique_paths = sorted(set(merged_paths), key=ClusteringService._hierarchical_path_sort_key)
        path_to_int: Dict[str, int] = {}
        cluster_label_map: Dict[str, str] = {}
        next_int = 0
        for p_str in unique_paths:
            if p_str == "Noise":
                path_to_int[p_str] = -1
                cluster_label_map["-1"] = "Noise"
            else:
                path_to_int[p_str] = next_int
                cluster_label_map[str(next_int)] = p_str
                next_int += 1

        merged_cluster_labels = np.array([path_to_int[p] for p in merged_paths], dtype=int)
        unique_labels, counts = np.unique(merged_cluster_labels, return_counts=True)
        distribution = {int(k): int(v) for k, v in zip(unique_labels, counts)}
        unique_valid = sorted([int(c) for c in unique_labels if c >= 0])

        # Resolve representation matrix for probabilities, metrics, and optional re-projection
        if "proj_input_matrix" in base_arrays and len(base_arrays["proj_input_matrix"]) == base_n:
            proj_input_matrix = np.asarray(base_arrays["proj_input_matrix"], dtype=np.float64)
            if proj_input_matrix.ndim == 1:
                proj_input_matrix = proj_input_matrix.reshape(-1, 1)
            elif proj_input_matrix.ndim > 2:
                proj_input_matrix = proj_input_matrix.reshape(proj_input_matrix.shape[0], -1)
        else:
            X_src, _, _ = ClusteringService.load_source_matrix(base_src_type, base_src_id)
            X_sub = np.asarray(X_src[base_row_indices], dtype=np.float64)
            X_sub = np.nan_to_num(X_sub, nan=0.0, posinf=0.0, neginf=0.0)
            if bool(base_params.get("standardize", True)):
                X_sub = np.nan_to_num(StandardScaler().fit_transform(X_sub), nan=0.0, posinf=0.0, neginf=0.0)
            proj_input_matrix = X_sub

        probabilities, confidence, uncertainty = ClusteringService._compute_soft_probabilities(
            proj_input_matrix, merged_cluster_labels, unique_valid
        )
        exclude_noise_sil = bool(base_params.get("exclude_noise_silhouette", True))
        metrics = ClusteringService._compute_clustering_metrics(
            eval_features=proj_input_matrix,
            cluster_labels=merged_cluster_labels,
            ground_truth=base_gt,
            algo_lower="merged",
            confidence=confidence,
            exclude_noise_silhouette=exclude_noise_sil,
        )

        # Projection: preserve parent's global coordinates unless recompute_projection=True
        base_red_method = (
            str(base_arrays["reduction_method"].item()).strip().lower()
            if "reduction_method" in base_arrays
            else str(base_params.get("reduction_method", "pca")).strip().lower()
        )
        method_norm = str(reduction_method or base_red_method or "pca").strip().lower()
        if method_norm not in ("pca", "tsne", "umap"):
            raise ValueError(f"Unsupported reduction_method '{method_norm}'.")
        metric_norm = str(reduction_metric or base_params.get("reduction_metric") or "euclidean").strip().lower() or "euclidean"

        if (
            not recompute_projection
            and "pca_2d" in base_arrays
            and "pca_3d" in base_arrays
            and len(base_arrays["pca_2d"]) == base_n
            and len(base_arrays["pca_3d"]) == base_n
        ):
            pca_2d_coords = np.asarray(base_arrays["pca_2d"], dtype=np.float32)
            pca_3d_coords = np.asarray(base_arrays["pca_3d"], dtype=np.float32)
            explained_variance_2d = (
                [float(v) for v in base_arrays["explained_variance_2d"]]
                if "explained_variance_2d" in base_arrays
                else []
            )
            explained_variance_3d = (
                [float(v) for v in base_arrays["explained_variance_3d"]]
                if "explained_variance_3d" in base_arrays
                else []
            )
            method_norm = base_red_method
            if "reduction_info_json" in base_arrays:
                try:
                    reduction_info = json.loads(str(base_arrays["reduction_info_json"].item()))
                except Exception:
                    reduction_info = {"method": method_norm}
            else:
                reduction_info = {"method": method_norm}
        else:
            seed = int(random_state) if random_state is not None else int(base_params.get("random_state") or 42)
            pca_2d_coords, pca_3d_coords, explained_variance_2d, explained_variance_3d, reduction_info = (
                ClusteringService._compute_projection(
                    proj_input_matrix,
                    method=method_norm,
                    random_state=seed,
                    tsne_perplexity=float(tsne_perplexity),
                    tsne_max_iter=int(tsne_max_iter),
                    umap_n_neighbors=int(umap_n_neighbors),
                    umap_min_dist=float(umap_min_dist),
                    reduction_metric=metric_norm,
                )
            )

        split_parent_clusters = sorted(split_parent_clusters_set)
        split_display = [
            ClusteringService._resolve_cluster_display_token(c, base_label_map)
            for c in split_parent_clusters
        ]
        label_prefix = f"Merged({','.join(split_display)})" if split_display else "Merged"

        prev_ancestors = list(base_lin_meta.get("lineage", {}).get("ancestors") or [])
        base_snapshot = {
            "clustering_id": str(base_clustering_id),
            "algorithm": base_algo,
            "run_kind": base_lin_meta["run_kind"],
            "hierarchy_depth": base_depth,
            "label_prefix": base_lin_meta["label_prefix"],
            "num_samples": base_n,
        }
        merged_lineage = {
            "run_kind": "merged",
            "hierarchy_depth": int(max_merged_depth),
            "parent_clustering_id": str(base_clustering_id),
            "root_clustering_id": str(base_root_id),
            "base_clustering_id": str(base_clustering_id),
            "parent_clusters": split_parent_clusters,
            "parent_cluster_display": split_display,
            "label_prefix": label_prefix,
            "merged_child_ids": requested_ids,
            "applied_plan_ids": [item["id"] for item in plan_items],
            "ancestors": prev_ancestors + [base_snapshot],
        }
        if name and str(name).strip():
            merged_lineage["name"] = str(name).strip()

        merged_params = {
            "merged_from": str(base_clustering_id),
            "merged_children": len(requested_ids),
            "split_clusters": split_parent_clusters,
            "standardize": bool(base_params.get("standardize", True)),
            "exclude_noise_silhouette": exclude_noise_sil,
            "random_state": int(random_state) if random_state is not None else int(base_params.get("random_state") or 42),
            "reduction_method": method_norm,
            "reduction_metric": metric_norm,
        }
        if name and str(name).strip():
            merged_params["name"] = str(name).strip()

        merged_id = str(uuid.uuid4())
        dest_dir = CLUSTERS_DIR / project_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        result_file = dest_dir / f"{merged_id}.npz"

        save_dict: Dict[str, Any] = {
            "cluster_labels": merged_cluster_labels,
            "distribution": np.array(list(distribution.items())),
            "probabilities": probabilities,
            "confidence": confidence,
            "uncertainty": uncertainty,
            "cluster_ids": np.array(unique_valid, dtype=int),
            "sample_ids": np.array(base_sample_ids, dtype=str),
            "source_row_indices": base_row_indices,
            "parent_cluster_labels": base_labels,
            "parent_cluster_paths": np.array(base_paths, dtype=str),
            "root_cluster_labels": np.array(base_root_labels, dtype=str),
            "cluster_path_labels": np.array(merged_paths, dtype=str),
            "cluster_label_map_json": np.array(json.dumps(sanitize_for_json(cluster_label_map))),
            "lineage_json": np.array(json.dumps(sanitize_for_json(merged_lineage))),
            "reduction_method": np.array(method_norm),
            "reduction_info_json": np.array(json.dumps(sanitize_for_json(reduction_info))),
            "proj_input_matrix": np.asarray(proj_input_matrix, dtype=np.float64),
            "pca_2d": pca_2d_coords,
            "pca_3d": pca_3d_coords,
            "explained_variance_2d": np.array(explained_variance_2d, dtype=np.float64),
            "explained_variance_3d": np.array(explained_variance_3d, dtype=np.float64),
        }
        if base_gt is not None:
            save_dict["ground_truth"] = base_gt

        np.savez_compressed(str(result_file), **save_dict)

        metrics["num_samples"] = int(len(save_dict["cluster_labels"]))
        now = datetime.now(timezone.utc).isoformat()
        with get_db_connection() as conn:
            conn.execute(
                """
                INSERT INTO clusterings (
                    id, project_id, source_type, source_id, algorithm,
                    params_json, result_path, pca_path, metrics_json, created_at,
                    parent_clustering_id, root_clustering_id, parent_clusters_json,
                    hierarchy_depth, run_kind
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    merged_id, project_id, base_src_type, base_src_id, base_algo,
                    json.dumps(sanitize_for_json(merged_params)),
                    str(result_file),
                    str(result_file),
                    json.dumps(sanitize_for_json(metrics)),
                    now,
                    str(base_clustering_id),
                    str(base_root_id),
                    json.dumps(split_parent_clusters),
                    int(max_merged_depth),
                    "merged",
                ),
            )
            conn.commit()

        return ClusteringService.get_clustering_detail(merged_id)

    @staticmethod
    def merge_clusters(
        base_clustering_id: str,
        merge_groups: Optional[List[List[int]]] = None,
        group_labels: Optional[List[Optional[str]]] = None,
        min_cluster_size: Optional[int] = None,
        include_noise: bool = False,
        strategy: str = "combine",
        recompute_projection: bool = False,
        reduction_method: Optional[str] = None,
        tsne_perplexity: float = 30.0,
        tsne_max_iter: int = 500,
        umap_n_neighbors: int = 15,
        umap_min_dist: float = 0.1,
        reduction_metric: str = "euclidean",
        random_state: Optional[int] = None,
        name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Manually merges selected cluster groups (or automatically merges micro-clusters with
        count < min_cluster_size) within an existing clustering run, producing a new persistent
        clustering run (`run_kind='merged'`) with recomputed metrics and preserved lineage.

        Supported strategies:
        - "combine": merge all clusters in each group (or all micro-clusters) into one cluster.
        - "nearest": absorb each selected/micro cluster into its nearest remaining non-noise cluster.
        - "noise": reassign all selected/micro clusters to Noise (-1).
        """
        strategy_norm = str(strategy or "combine").strip().lower()
        if strategy_norm not in ("combine", "nearest", "noise"):
            raise ValueError(f"Unsupported merge strategy '{strategy}'. Expected 'combine', 'nearest', or 'noise'.")

        with get_db_connection() as conn:
            base_row = conn.execute(
                "SELECT * FROM clusterings WHERE id = ?", (str(base_clustering_id),)
            ).fetchone()
            if not base_row:
                raise ValueError(f"Base clustering run {base_clustering_id} not found")
            base_data = dict(base_row)
            project_id = str(base_data["project_id"])

        base_path = ClusteringService._extract_npz_path(base_data, str(base_clustering_id))
        base_params: Dict[str, Any] = {}
        try:
            base_params = json.loads(base_data.get("params_json") or "{}")
        except Exception:
            base_params = {}

        base_arrays: Dict[str, np.ndarray] = {}
        with np.load(str(base_path), allow_pickle=False) as bnpz:
            for k in bnpz.files:
                base_arrays[k] = bnpz[k]

        if "cluster_labels" not in base_arrays:
            raise ValueError(f"Base clustering run {base_clustering_id} is missing cluster_labels.")

        base_labels = np.asarray(base_arrays["cluster_labels"], dtype=int).reshape(-1)
        base_n = len(base_labels)
        base_lin_meta = ClusteringService._parse_lineage_metadata(base_data, base_arrays, base_params)
        base_label_map = base_lin_meta["cluster_label_map"]
        base_root_id = base_lin_meta["root_clustering_id"] or str(base_clustering_id)
        base_depth = int(base_lin_meta["hierarchy_depth"])
        base_algo = str(base_data.get("algorithm") or "kmeans").strip().lower()
        base_src_type = str(base_data.get("source_type") or "dataset")
        base_src_id = str(base_data.get("source_id") or "")

        if "source_row_indices" in base_arrays and len(base_arrays["source_row_indices"]) == base_n:
            base_row_indices = np.asarray(base_arrays["source_row_indices"], dtype=np.int64).reshape(-1)
        else:
            base_row_indices = np.arange(base_n, dtype=np.int64)

        if "sample_ids" in base_arrays and len(base_arrays["sample_ids"]) == base_n:
            base_sample_ids = ClusteringService._decode_str_array(base_arrays["sample_ids"])
        else:
            base_sample_ids = [str(i) for i in range(base_n)]

        base_gt = base_arrays.get("ground_truth")
        if base_gt is not None:
            base_gt = ClusteringService._sanitize_ground_truth(base_gt, base_n, include_ground_truth=True)

        if "cluster_path_labels" in base_arrays and len(base_arrays["cluster_path_labels"]) == base_n:
            base_paths = ClusteringService._decode_str_array(base_arrays["cluster_path_labels"])
        else:
            base_paths = [
                ClusteringService._resolve_cluster_display_token(int(c), base_label_map)
                for c in base_labels
            ]

        if "root_cluster_labels" in base_arrays and len(base_arrays["root_cluster_labels"]) == base_n:
            base_root_labels = ClusteringService._decode_str_array(base_arrays["root_cluster_labels"])
        else:
            base_root_labels = [ClusteringService._format_cluster_token(int(c)) for c in base_labels]

        base_unique, base_counts = np.unique(base_labels, return_counts=True)
        base_dist: Dict[int, int] = {int(k): int(v) for k, v in zip(base_unique, base_counts)}

        # Resolve target merge groups from explicit merge_groups or min_cluster_size shortcut
        resolved_groups: List[List[int]] = []
        used_min_size_shortcut = False
        if merge_groups is not None and len(merge_groups) > 0:
            seen_cids: set = set()
            for g_idx, raw_grp in enumerate(merge_groups):
                cleaned: List[int] = []
                for c in raw_grp:
                    ci = int(c)
                    if ci not in base_dist:
                        raise ValueError(f"Cluster {ci} does not exist in clustering run {base_clustering_id}.")
                    if ci not in cleaned:
                        cleaned.append(ci)
                if strategy_norm == "combine" and len(cleaned) < 2:
                    raise ValueError(
                        f"Merge group #{g_idx + 1} must contain at least 2 distinct clusters for strategy='combine'."
                    )
                if len(cleaned) < 1:
                    raise ValueError(f"Merge group #{g_idx + 1} cannot be empty.")
                overlap = [c for c in cleaned if c in seen_cids]
                if overlap:
                    raise ValueError(f"Cluster(s) {overlap} appear in multiple merge groups.")
                seen_cids.update(cleaned)
                resolved_groups.append(cleaned)
        elif min_cluster_size is not None:
            used_min_size_shortcut = True
            threshold = int(min_cluster_size)
            if threshold < 2:
                raise ValueError("min_cluster_size must be at least 2.")
            micro_ids = sorted(
                cid for cid, cnt in base_dist.items()
                if cnt < threshold and (include_noise or cid != -1)
            )
            if not micro_ids:
                raise ValueError(f"No clusters found with count < {threshold}.")
            if strategy_norm == "combine" and len(micro_ids) < 2:
                raise ValueError(
                    f"Only 1 cluster (Cluster {micro_ids[0]}) has count < {threshold}. "
                    "Use strategy='nearest' or 'noise', or increase min_cluster_size."
                )
            resolved_groups = [micro_ids]
        else:
            raise ValueError("Provide either merge_groups or min_cluster_size to merge clusters.")

        # Resolve representation matrix for nearest-centroid distance, probabilities, metrics, and projection
        if "proj_input_matrix" in base_arrays and len(base_arrays["proj_input_matrix"]) == base_n:
            proj_input_matrix = np.asarray(base_arrays["proj_input_matrix"], dtype=np.float64)
            if proj_input_matrix.ndim == 1:
                proj_input_matrix = proj_input_matrix.reshape(-1, 1)
            elif proj_input_matrix.ndim > 2:
                proj_input_matrix = proj_input_matrix.reshape(proj_input_matrix.shape[0], -1)
        else:
            X_src, _, _ = ClusteringService.load_source_matrix(base_src_type, base_src_id)
            X_sub = np.asarray(X_src[base_row_indices], dtype=np.float64)
            X_sub = np.nan_to_num(X_sub, nan=0.0, posinf=0.0, neginf=0.0)
            if bool(base_params.get("standardize", True)):
                X_sub = np.nan_to_num(StandardScaler().fit_transform(X_sub), nan=0.0, posinf=0.0, neginf=0.0)
            proj_input_matrix = X_sub

        merged_paths = list(base_paths)
        all_selected_cids = sorted({cid for grp in resolved_groups for cid in grp})
        all_selected_set = set(all_selected_cids)
        absorbed_map: Dict[str, int] = {}
        applied_group_labels: List[str] = []

        if strategy_norm == "combine":
            for g_idx, grp in enumerate(resolved_groups):
                custom_lbl = None
                if group_labels and g_idx < len(group_labels) and group_labels[g_idx]:
                    custom_lbl = str(group_labels[g_idx]).strip()
                if custom_lbl:
                    target_label = custom_lbl
                elif used_min_size_shortcut and len(grp) > 4:
                    target_label = f"Micro(<{min_cluster_size})"
                else:
                    disp_tokens = [
                        ClusteringService._resolve_cluster_display_token(cid, base_label_map)
                        for cid in grp
                    ]
                    target_label = "+".join(disp_tokens)
                applied_group_labels.append(target_label)
                grp_set = set(grp)
                for pos in range(base_n):
                    if int(base_labels[pos]) in grp_set:
                        merged_paths[pos] = target_label

        elif strategy_norm == "noise":
            applied_group_labels.append("Noise")
            for pos in range(base_n):
                if int(base_labels[pos]) in all_selected_set:
                    merged_paths[pos] = "Noise"

        elif strategy_norm == "nearest":
            candidate_targets = sorted(
                cid for cid in base_dist.keys()
                if cid >= 0 and cid not in all_selected_set
            )
            if not candidate_targets:
                raise ValueError(
                    "No remaining non-noise clusters available to absorb selected clusters into."
                )
            target_centroids: Dict[int, np.ndarray] = {
                tid: np.mean(proj_input_matrix[base_labels == tid], axis=0)
                for tid in candidate_targets
            }
            cid_to_target_display: Dict[int, str] = {}
            for sid in all_selected_cids:
                s_centroid = np.mean(proj_input_matrix[base_labels == sid], axis=0)
                best_tid = min(
                    candidate_targets,
                    key=lambda tid: float(np.linalg.norm(s_centroid - target_centroids[tid])),
                )
                absorbed_map[str(sid)] = int(best_tid)
                cid_to_target_display[sid] = ClusteringService._resolve_cluster_display_token(
                    best_tid, base_label_map
                )
            for pos in range(base_n):
                cid = int(base_labels[pos])
                if cid in cid_to_target_display:
                    merged_paths[pos] = cid_to_target_display[cid]

        # Deterministically assign canonical integer cluster_labels from merged paths
        unique_paths = sorted(set(merged_paths), key=ClusteringService._hierarchical_path_sort_key)
        path_to_int: Dict[str, int] = {}
        cluster_label_map: Dict[str, str] = {}
        next_int = 0
        for p_str in unique_paths:
            if p_str == "Noise":
                path_to_int[p_str] = -1
                cluster_label_map["-1"] = "Noise"
            else:
                path_to_int[p_str] = next_int
                cluster_label_map[str(next_int)] = p_str
                next_int += 1

        merged_cluster_labels = np.array([path_to_int[p] for p in merged_paths], dtype=int)
        unique_labels, counts = np.unique(merged_cluster_labels, return_counts=True)
        distribution = {int(k): int(v) for k, v in zip(unique_labels, counts)}
        unique_valid = sorted([int(c) for c in unique_labels if c >= 0])

        probabilities, confidence, uncertainty = ClusteringService._compute_soft_probabilities(
            proj_input_matrix, merged_cluster_labels, unique_valid
        )
        exclude_noise_sil = bool(base_params.get("exclude_noise_silhouette", True))
        metrics = ClusteringService._compute_clustering_metrics(
            eval_features=proj_input_matrix,
            cluster_labels=merged_cluster_labels,
            ground_truth=base_gt,
            algo_lower="merged",
            confidence=confidence,
            exclude_noise_silhouette=exclude_noise_sil,
        )

        # Preserve parent's global coordinates unless recompute_projection=True
        base_red_method = (
            str(base_arrays["reduction_method"].item()).strip().lower()
            if "reduction_method" in base_arrays
            else str(base_params.get("reduction_method", "pca")).strip().lower()
        )
        method_norm = str(reduction_method or base_red_method or "pca").strip().lower()
        if method_norm not in ("pca", "tsne", "umap"):
            raise ValueError(f"Unsupported reduction_method '{method_norm}'.")
        metric_norm = str(reduction_metric or base_params.get("reduction_metric") or "euclidean").strip().lower() or "euclidean"

        if (
            not recompute_projection
            and "pca_2d" in base_arrays
            and "pca_3d" in base_arrays
            and len(base_arrays["pca_2d"]) == base_n
            and len(base_arrays["pca_3d"]) == base_n
        ):
            pca_2d_coords = np.asarray(base_arrays["pca_2d"], dtype=np.float32)
            pca_3d_coords = np.asarray(base_arrays["pca_3d"], dtype=np.float32)
            explained_variance_2d = (
                [float(v) for v in base_arrays["explained_variance_2d"]]
                if "explained_variance_2d" in base_arrays
                else []
            )
            explained_variance_3d = (
                [float(v) for v in base_arrays["explained_variance_3d"]]
                if "explained_variance_3d" in base_arrays
                else []
            )
            method_norm = base_red_method
            if "reduction_info_json" in base_arrays:
                try:
                    reduction_info = json.loads(str(base_arrays["reduction_info_json"].item()))
                except Exception:
                    reduction_info = {"method": method_norm}
            else:
                reduction_info = {"method": method_norm}
        else:
            seed = int(random_state) if random_state is not None else int(base_params.get("random_state") or 42)
            pca_2d_coords, pca_3d_coords, explained_variance_2d, explained_variance_3d, reduction_info = (
                ClusteringService._compute_projection(
                    proj_input_matrix,
                    method=method_norm,
                    random_state=seed,
                    tsne_perplexity=float(tsne_perplexity),
                    tsne_max_iter=int(tsne_max_iter),
                    umap_n_neighbors=int(umap_n_neighbors),
                    umap_min_dist=float(umap_min_dist),
                    reduction_metric=metric_norm,
                )
            )

        selected_display = [
            ClusteringService._resolve_cluster_display_token(c, base_label_map)
            for c in all_selected_cids
        ]
        if used_min_size_shortcut:
            label_prefix = f"MergeMicro(<{min_cluster_size},{strategy_norm})"
        elif strategy_norm == "nearest":
            label_prefix = f"Absorb({','.join(selected_display[:4])}{'...' if len(selected_display) > 4 else ''})"
        elif strategy_norm == "noise":
            label_prefix = f"ToNoise({','.join(selected_display[:4])}{'...' if len(selected_display) > 4 else ''})"
        else:
            label_prefix = f"Merged({','.join(applied_group_labels[:3])}{'...' if len(applied_group_labels) > 3 else ''})"

        prev_ancestors = list(base_lin_meta.get("lineage", {}).get("ancestors") or [])
        base_snapshot = {
            "clustering_id": str(base_clustering_id),
            "algorithm": base_algo,
            "run_kind": base_lin_meta["run_kind"],
            "hierarchy_depth": base_depth,
            "label_prefix": base_lin_meta["label_prefix"],
            "num_samples": base_n,
        }
        merged_lineage: Dict[str, Any] = {
            "run_kind": "merged",
            "merge_type": "cluster_merge",
            "strategy": strategy_norm,
            "hierarchy_depth": int(base_depth),
            "parent_clustering_id": str(base_clustering_id),
            "root_clustering_id": str(base_root_id),
            "base_clustering_id": str(base_clustering_id),
            "parent_clusters": all_selected_cids,
            "parent_cluster_display": selected_display,
            "merge_groups": resolved_groups,
            "label_prefix": label_prefix,
            "ancestors": prev_ancestors + [base_snapshot],
        }
        if used_min_size_shortcut:
            merged_lineage["min_cluster_size"] = int(min_cluster_size)
        if absorbed_map:
            merged_lineage["absorbed_map"] = absorbed_map
        if name and str(name).strip():
            merged_lineage["name"] = str(name).strip()

        merged_params: Dict[str, Any] = {
            "merged_from": str(base_clustering_id),
            "merge_type": "cluster_merge",
            "strategy": strategy_norm,
            "merge_groups": resolved_groups,
            "standardize": bool(base_params.get("standardize", True)),
            "exclude_noise_silhouette": exclude_noise_sil,
            "random_state": int(random_state) if random_state is not None else int(base_params.get("random_state") or 42),
            "reduction_method": method_norm,
            "reduction_metric": metric_norm,
        }
        if used_min_size_shortcut:
            merged_params["min_cluster_size"] = int(min_cluster_size)
        if absorbed_map:
            merged_params["absorbed_map"] = absorbed_map
        if name and str(name).strip():
            merged_params["name"] = str(name).strip()

        merged_id = str(uuid.uuid4())
        dest_dir = CLUSTERS_DIR / project_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        result_file = dest_dir / f"{merged_id}.npz"

        save_dict: Dict[str, Any] = {
            "cluster_labels": merged_cluster_labels,
            "distribution": np.array(list(distribution.items())),
            "probabilities": probabilities,
            "confidence": confidence,
            "uncertainty": uncertainty,
            "cluster_ids": np.array(unique_valid, dtype=int),
            "sample_ids": np.array(base_sample_ids, dtype=str),
            "source_row_indices": base_row_indices,
            "parent_cluster_labels": base_labels,
            "parent_cluster_paths": np.array(base_paths, dtype=str),
            "root_cluster_labels": np.array(base_root_labels, dtype=str),
            "cluster_path_labels": np.array(merged_paths, dtype=str),
            "cluster_label_map_json": np.array(json.dumps(sanitize_for_json(cluster_label_map))),
            "lineage_json": np.array(json.dumps(sanitize_for_json(merged_lineage))),
            "reduction_method": np.array(method_norm),
            "reduction_info_json": np.array(json.dumps(sanitize_for_json(reduction_info))),
            "proj_input_matrix": np.asarray(proj_input_matrix, dtype=np.float64),
            "pca_2d": pca_2d_coords,
            "pca_3d": pca_3d_coords,
            "explained_variance_2d": np.array(explained_variance_2d, dtype=np.float64),
            "explained_variance_3d": np.array(explained_variance_3d, dtype=np.float64),
        }
        if base_gt is not None:
            save_dict["ground_truth"] = base_gt

        np.savez_compressed(str(result_file), **save_dict)

        metrics["num_samples"] = int(len(save_dict["cluster_labels"]))
        now = datetime.now(timezone.utc).isoformat()
        with get_db_connection() as conn:
            conn.execute(
                """
                INSERT INTO clusterings (
                    id, project_id, source_type, source_id, algorithm,
                    params_json, result_path, pca_path, metrics_json, created_at,
                    parent_clustering_id, root_clustering_id, parent_clusters_json,
                    hierarchy_depth, run_kind
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    merged_id, project_id, base_src_type, base_src_id, base_algo,
                    json.dumps(sanitize_for_json(merged_params)),
                    str(result_file),
                    str(result_file),
                    json.dumps(sanitize_for_json(metrics)),
                    now,
                    str(base_clustering_id),
                    str(base_root_id),
                    json.dumps(all_selected_cids),
                    int(base_depth),
                    "merged",
                ),
            )
            conn.commit()

        return ClusteringService.get_clustering_detail(merged_id)

    @staticmethod
    def get_clustering_tree(clustering_id: str) -> Dict[str, Any]:
        """
        Returns the full parent/child sub-clustering hierarchy containing `clustering_id`,
        including ordered ancestor breadcrumbs, nested child tree, and associated merged runs.
        """
        with get_db_connection() as conn:
            row = conn.execute("SELECT * FROM clusterings WHERE id = ?", (str(clustering_id),)).fetchone()
            if not row:
                raise ValueError(f"Clustering run {clustering_id} not found")
            target_row = dict(row)
            project_id = str(target_row["project_id"])
            all_rows = {
                str(r["id"]): dict(r)
                for r in conn.execute(
                    "SELECT * FROM clusterings WHERE project_id = ? ORDER BY created_at ASC",
                    (project_id,),
                ).fetchall()
            }

        # Walk upward to find the topmost existing ancestor in DB
        root_id = str(clustering_id)
        seen = {root_id}
        while True:
            parent_id = all_rows[root_id].get("parent_clustering_id")
            if not parent_id or str(parent_id) not in all_rows or str(parent_id) in seen:
                break
            root_id = str(parent_id)
            seen.add(root_id)

        # Collect all runs belonging to this tree (BFS from root_id + any matching root_clustering_id)
        children_by_parent: Dict[str, List[str]] = defaultdict(list)
        for rid, rdata in all_rows.items():
            pid = rdata.get("parent_clustering_id")
            if pid and str(pid) in all_rows:
                children_by_parent[str(pid)].append(rid)

        def _summarize_node(rid: str) -> Dict[str, Any]:
            d = all_rows[rid]
            params = {}
            metrics = {}
            try:
                params = json.loads(d.get("params_json") or "{}")
            except Exception:
                pass
            try:
                metrics = json.loads(d.get("metrics_json") or "{}")
            except Exception:
                pass

            num_samples = None
            dist: Dict[int, int] = {}
            lin_meta = ClusteringService._parse_lineage_metadata(d, None, params)
            try:
                p_path = ClusteringService._extract_npz_path(d, rid)
                with np.load(str(p_path), allow_pickle=False) as npz:
                    if "cluster_labels" in npz:
                        lbls = npz["cluster_labels"]
                        num_samples = int(len(lbls))
                        ul, cnts = np.unique(lbls, return_counts=True)
                        dist = {int(k): int(v) for k, v in zip(ul, cnts)}
                    lin_meta = ClusteringService._parse_lineage_metadata(d, npz, params)
            except Exception:
                pass

            return {
                "clustering_id": rid,
                "id": rid,
                "algorithm": d.get("algorithm"),
                "run_kind": lin_meta["run_kind"],
                "hierarchy_depth": lin_meta["hierarchy_depth"],
                "parent_clustering_id": lin_meta["parent_clustering_id"],
                "root_clustering_id": lin_meta["root_clustering_id"],
                "parent_clusters": lin_meta["parent_clusters"],
                "label_prefix": lin_meta["label_prefix"],
                "cluster_label_map": lin_meta["cluster_label_map"],
                "num_samples": num_samples,
                "cluster_distribution": dist,
                "metrics": metrics,
                "name": lin_meta.get("lineage", {}).get("name") or params.get("name"),
                "created_at": d.get("created_at"),
                "is_current": rid == str(clustering_id),
            }

        merged_runs: List[Dict[str, Any]] = []
        visited_build: set = set()

        def _build_subtree(rid: str) -> Dict[str, Any]:
            visited_build.add(rid)
            node = _summarize_node(rid)
            sub_children: List[Dict[str, Any]] = []
            for cid in children_by_parent.get(rid, []):
                if cid in visited_build:
                    continue
                c_kind = str(all_rows[cid].get("run_kind") or "standard").lower()
                if c_kind == "merged":
                    merged_runs.append(_summarize_node(cid))
                else:
                    sub_children.append(_build_subtree(cid))
            node["children"] = sub_children
            return node

        tree_root = _build_subtree(root_id)

        # Build ancestors breadcrumbs for the requested clustering_id
        t_params = {}
        try:
            t_params = json.loads(target_row.get("params_json") or "{}")
        except Exception:
            pass
        t_num = 0
        t_lin = ClusteringService._parse_lineage_metadata(target_row, None, t_params)
        try:
            t_path = ClusteringService._extract_npz_path(target_row, str(clustering_id))
            with np.load(str(t_path), allow_pickle=False) as tnpz:
                if "cluster_labels" in tnpz:
                    t_num = int(len(tnpz["cluster_labels"]))
                t_lin = ClusteringService._parse_lineage_metadata(target_row, tnpz, t_params)
        except Exception:
            pass

        ancestors = ClusteringService._build_lineage_breadcrumbs(
            clustering_id=str(clustering_id),
            c_data=target_row,
            lineage_meta=t_lin,
            num_samples=t_num,
        )

        return sanitize_for_json({
            "current_id": str(clustering_id),
            "root_id": root_id,
            "project_id": project_id,
            "ancestors": ancestors,
            "tree": tree_root,
            "merged_runs": merged_runs,
        })

    @staticmethod
    def reproject_clustering(
        clustering_id: str,
        reduction_method: str,
        tsne_perplexity: float = 30.0,
        tsne_max_iter: int = 500,
        umap_n_neighbors: int = 15,
        umap_min_dist: float = 0.1,
        reduction_metric: str = "euclidean",
        random_state: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Re-computes ONLY the 2D/3D dimensionality reduction projection (PCA, t-SNE, UMAP)
        for an existing saved clustering run WITHOUT re-running clustering.
        Cluster labels, cluster distribution, soft probabilities, confidence, uncertainty,
        and evaluation metrics remain 100% identical.
        """
        method_norm = str(reduction_method or "pca").strip().lower()
        if method_norm not in ("pca", "tsne", "umap"):
            raise ValueError(
                f"Unsupported reduction_method '{reduction_method}'. Must be one of: pca, tsne, umap."
            )
        metric_norm = str(reduction_metric or "euclidean").strip().lower() or "euclidean"

        with get_db_connection() as conn:
            row = conn.execute("SELECT * FROM clusterings WHERE id = ?", (clustering_id,)).fetchone()
            if not row:
                raise ValueError(f"Clustering run {clustering_id} not found")
            c_data = dict(row)

        result_path = resolve_storage_path(c_data["result_path"])
        if not result_path or not result_path.exists():
            cand = CLUSTERS_DIR / c_data.get("project_id", "") / f"{clustering_id}.npz"
            if cand.exists():
                result_path = cand
            else:
                raise FileNotFoundError(f"Clustering result file not found: {c_data['result_path']}")

        params: Dict[str, Any] = {}
        try:
            params = json.loads(c_data.get("params_json", "{}") or "{}")
        except Exception:
            params = {}

        # Load ALL existing arrays so cluster_labels, distribution, probabilities,
        # confidence, uncertainty, cluster_ids, sample_ids, ground_truth, etc. are preserved verbatim.
        existing_arrays: Dict[str, np.ndarray] = {}
        with np.load(str(result_path), allow_pickle=False) as npz:
            for key in npz.files:
                existing_arrays[key] = npz[key]

        if "cluster_labels" not in existing_arrays:
            raise ValueError(f"Clustering run {clustering_id} is missing cluster_labels.")

        cluster_labels = existing_arrays["cluster_labels"]
        num_samples = len(cluster_labels)
        algo_lower = str(c_data.get("algorithm") or "").strip().lower()

        # Resolve exact representation space used during clustering
        if "proj_input_matrix" in existing_arrays:
            proj_input_matrix = np.asarray(existing_arrays["proj_input_matrix"], dtype=np.float64)
            if proj_input_matrix.ndim == 1:
                proj_input_matrix = proj_input_matrix.reshape(-1, 1)
            elif proj_input_matrix.ndim > 2:
                proj_input_matrix = proj_input_matrix.reshape(proj_input_matrix.shape[0], -1)
            if proj_input_matrix.shape[0] != num_samples:
                raise ValueError(
                    f"Saved projection input matrix row count ({proj_input_matrix.shape[0]}) "
                    f"does not match saved cluster labels ({num_samples})."
                )
        else:
            if algo_lower == "idec":
                raise ValueError(
                    "Cannot re-project this legacy IDEC clustering run because its learned latent "
                    "representation (proj_input_matrix) was not persisted when the run was created. "
                    "Please re-run IDEC clustering once to persist the latent space for projection switching."
                )
            # Legacy non-IDEC run: reconstruct X_cluster from source matrix + saved standardize setting
            X_raw, _, _ = ClusteringService.load_source_matrix(
                c_data.get("source_type", "dataset"),
                c_data.get("source_id", ""),
            )
            if (
                "source_row_indices" in existing_arrays
                and len(existing_arrays["source_row_indices"]) == num_samples
                and num_samples > 0
                and int(np.max(existing_arrays["source_row_indices"])) < len(X_raw)
            ):
                X_raw = X_raw[np.asarray(existing_arrays["source_row_indices"], dtype=np.int64)]
            if len(X_raw) != num_samples:
                raise ValueError(
                    f"Cannot re-project legacy clustering run: source matrix sample count ({len(X_raw)}) "
                    f"does not match saved cluster labels ({num_samples})."
                )
            if np.isnan(X_raw).any() or np.isinf(X_raw).any():
                X_raw = np.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0)

            standardize_flag = bool(params.get("standardize", True))
            if standardize_flag:
                scaler = StandardScaler()
                X_cluster = scaler.fit_transform(X_raw)
                if np.isnan(X_cluster).any() or np.isinf(X_cluster).any():
                    X_cluster = np.nan_to_num(X_cluster, nan=0.0, posinf=0.0, neginf=0.0)
            else:
                X_cluster = np.asarray(X_raw, dtype=np.float64)
            proj_input_matrix = np.asarray(X_cluster, dtype=np.float64)

        # Deterministic random_state defaulting to the run's saved random_state
        if random_state is not None:
            seed = int(random_state)
        elif params.get("random_state") is not None:
            try:
                seed = int(params["random_state"])
            except Exception:
                seed = 42
        else:
            seed = 42

        coords_2d, coords_3d, explained_variance_2d, explained_variance_3d, reduction_info = (
            ClusteringService._compute_projection(
                proj_input_matrix,
                method=method_norm,
                random_state=seed,
                tsne_perplexity=float(tsne_perplexity),
                tsne_max_iter=int(tsne_max_iter),
                umap_n_neighbors=int(umap_n_neighbors),
                umap_min_dist=float(umap_min_dist),
                reduction_metric=metric_norm,
            )
        )

        # Update ONLY projection arrays in the .npz while preserving all clustering arrays
        existing_arrays["pca_2d"] = coords_2d
        existing_arrays["pca_3d"] = coords_3d
        existing_arrays["explained_variance_2d"] = np.array(explained_variance_2d, dtype=np.float64)
        existing_arrays["explained_variance_3d"] = np.array(explained_variance_3d, dtype=np.float64)
        existing_arrays["reduction_method"] = np.array(method_norm)
        existing_arrays["reduction_info_json"] = np.array(json.dumps(sanitize_for_json(reduction_info)))
        existing_arrays["proj_input_matrix"] = np.asarray(proj_input_matrix, dtype=np.float64)

        tmp_file = result_path.with_name(f"{result_path.stem}.{uuid.uuid4().hex[:8]}.tmp.npz")
        try:
            np.savez_compressed(str(tmp_file), **existing_arrays)
            os.replace(str(tmp_file), str(result_path))
        except Exception:
            if tmp_file.exists():
                try:
                    tmp_file.unlink()
                except Exception:
                    pass
            raise

        # Update ONLY projection fields in params_json (never touch metrics_json)
        params["reduction_method"] = method_norm
        params["reduction_metric"] = metric_norm
        if method_norm == "tsne":
            params["tsne_perplexity"] = float(tsne_perplexity)
            params["tsne_max_iter"] = int(tsne_max_iter)
            params.pop("umap_n_neighbors", None)
            params.pop("umap_min_dist", None)
        elif method_norm == "umap":
            params["umap_n_neighbors"] = int(umap_n_neighbors)
            params["umap_min_dist"] = float(umap_min_dist)
            params.pop("tsne_perplexity", None)
            params.pop("tsne_max_iter", None)
        else:
            params.pop("tsne_perplexity", None)
            params.pop("tsne_max_iter", None)
            params.pop("umap_n_neighbors", None)
            params.pop("umap_min_dist", None)

        with get_db_connection() as conn:
            conn.execute(
                "UPDATE clusterings SET params_json = ? WHERE id = ?",
                (json.dumps(sanitize_for_json(params)), clustering_id)
            )
            conn.commit()

        return ClusteringService.get_clustering_detail(clustering_id)

    @staticmethod
    def recompute_clustering_metrics(
        clustering_id: str,
        exclude_noise_silhouette: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Recomputes all quality metrics for an existing saved clustering run and updates
        ONLY clusterings.metrics_json in SQLite without altering labels or projections.
        """
        with get_db_connection() as conn:
            row = conn.execute("SELECT * FROM clusterings WHERE id = ?", (clustering_id,)).fetchone()
            if not row:
                raise ValueError(f"Clustering run {clustering_id} not found")
            c_data = dict(row)

        result_path = resolve_storage_path(c_data["result_path"])
        if not result_path or not result_path.exists():
            cand = CLUSTERS_DIR / c_data.get("project_id", "") / f"{clustering_id}.npz"
            if cand.exists():
                result_path = cand
            else:
                raise FileNotFoundError(f"Clustering result file not found: {c_data['result_path']}")

        params: Dict[str, Any] = {}
        try:
            params = json.loads(c_data.get("params_json", "{}") or "{}")
            if not isinstance(params, dict):
                params = {}
        except Exception:
            params = {}

        existing_metrics: Dict[str, Any] = {}
        try:
            existing_metrics = json.loads(c_data.get("metrics_json", "{}") or "{}")
            if not isinstance(existing_metrics, dict):
                existing_metrics = {}
        except Exception:
            existing_metrics = {}

        with np.load(str(result_path), allow_pickle=False) as npz:
            if "cluster_labels" not in npz:
                raise ValueError(f"Clustering run {clustering_id} is missing cluster_labels.")
            cluster_labels = np.asarray(npz["cluster_labels"])
            ground_truth = np.asarray(npz["ground_truth"]) if "ground_truth" in npz else None
            confidence = np.asarray(npz["confidence"]) if "confidence" in npz else None
            has_proj_input = "proj_input_matrix" in npz
            proj_input_raw = np.asarray(npz["proj_input_matrix"]) if has_proj_input else None
            source_row_indices = (
                np.asarray(npz["source_row_indices"], dtype=np.int64)
                if "source_row_indices" in npz
                else None
            )

        num_samples = int(len(cluster_labels))
        algorithm = c_data.get("algorithm") or ""
        algo_lower = str(algorithm).strip().lower()

        if has_proj_input and proj_input_raw is not None:
            eval_features = np.asarray(proj_input_raw, dtype=np.float64)
            if eval_features.ndim == 1:
                eval_features = eval_features.reshape(-1, 1)
            elif eval_features.ndim > 2:
                eval_features = eval_features.reshape(eval_features.shape[0], -1)
            if eval_features.shape[0] != num_samples:
                raise ValueError(
                    f"Saved projection input matrix row count ({eval_features.shape[0]}) "
                    f"does not match saved cluster labels ({num_samples})."
                )
        else:
            if algo_lower == "idec":
                raise ValueError(
                    "Cannot recompute metrics for this legacy IDEC clustering run because its learned latent "
                    "representation (proj_input_matrix) was not persisted when the run was created. "
                    "Please re-run IDEC clustering once to persist the latent space."
                )
            # Legacy non-IDEC run: reconstruct X_cluster matching reproject_clustering fallback logic
            X_raw, _, _ = ClusteringService.load_source_matrix(
                c_data.get("source_type", "dataset"),
                c_data.get("source_id", ""),
            )
            if (
                source_row_indices is not None
                and len(source_row_indices) == num_samples
                and num_samples > 0
                and int(np.max(source_row_indices)) < len(X_raw)
            ):
                X_raw = X_raw[source_row_indices]
            if len(X_raw) != num_samples:
                raise ValueError(
                    f"Cannot recompute metrics for legacy clustering run: source matrix sample count ({len(X_raw)}) "
                    f"does not match saved cluster labels ({num_samples})."
                )
            if np.isnan(X_raw).any() or np.isinf(X_raw).any():
                X_raw = np.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0)

            standardize_flag = bool(params.get("standardize", True))
            if standardize_flag:
                scaler = StandardScaler()
                X_cluster = scaler.fit_transform(X_raw)
                if np.isnan(X_cluster).any() or np.isinf(X_cluster).any():
                    X_cluster = np.nan_to_num(X_cluster, nan=0.0, posinf=0.0, neginf=0.0)
            else:
                X_cluster = np.asarray(X_raw, dtype=np.float64)
            eval_features = np.asarray(X_cluster, dtype=np.float64)

        excl_noise = (
            bool(params.get("exclude_noise_silhouette", True))
            if exclude_noise_silhouette is None
            else bool(exclude_noise_silhouette)
        )
        metrics = ClusteringService._compute_clustering_metrics(
            eval_features=eval_features,
            cluster_labels=cluster_labels,
            ground_truth=ground_truth,
            algo_lower=algo_lower,
            confidence=confidence,
            exclude_noise_silhouette=excl_noise,
        )
        if (
            algo_lower == "idec"
            and metrics.get("mean_cluster_confidence") is None
            and existing_metrics.get("mean_cluster_confidence") is not None
        ):
            metrics["mean_cluster_confidence"] = existing_metrics["mean_cluster_confidence"]
        metrics["num_samples"] = num_samples

        metrics_sanitized = sanitize_for_json(metrics)
        with get_db_connection() as conn:
            conn.execute(
                "UPDATE clusterings SET metrics_json = ? WHERE id = ?",
                (json.dumps(metrics_sanitized), clustering_id),
            )
            conn.commit()

        return {
            "clustering_id": clustering_id,
            "algorithm": algorithm,
            "metrics": metrics_sanitized,
            "num_samples": num_samples,
        }

    @staticmethod
    def recompute_project_clustering_metrics(
        project_id: str,
        only_missing: bool = True,
    ) -> Dict[str, Any]:
        """
        Batch-recomputes quality metrics for saved clustering runs in a project.
        When only_missing=True, skips runs that already contain the keys
        'dbcv_score', 'dunn_index', and 'inertia_wcss' (even if their values are None).
        """
        required_keys = ("dbcv_score", "dunn_index", "inertia_wcss")
        with get_db_connection() as conn:
            rows = conn.execute(
                "SELECT id, metrics_json FROM clusterings WHERE project_id = ? ORDER BY created_at DESC",
                (project_id,),
            ).fetchall()

        updated_ids: List[str] = []
        skipped_count = 0
        errors: List[Dict[str, str]] = []

        for row in rows:
            run_id = str(row["id"])
            if only_missing:
                try:
                    existing = json.loads(row["metrics_json"] or "{}")
                except Exception:
                    existing = {}
                if isinstance(existing, dict) and all(k in existing for k in required_keys):
                    skipped_count += 1
                    continue

            try:
                ClusteringService.recompute_clustering_metrics(run_id)
                updated_ids.append(run_id)
            except Exception as exc:
                errors.append({"clustering_id": run_id, "error": str(exc)})

        return {
            "project_id": project_id,
            "updated_count": len(updated_ids),
            "skipped_count": skipped_count,
            "failed_count": len(errors),
            "updated_ids": updated_ids,
            "errors": errors,
        }

    @staticmethod
    def get_clustering_detail(clustering_id: str) -> Dict[str, Any]:
        """
        Reloads a saved clustering run from DB and .npz file.
        Reconstructs points, cluster distribution, projection coordinates, soft probabilities, and metrics.
        """
        with get_db_connection() as conn:
            row = conn.execute("SELECT * FROM clusterings WHERE id = ?", (clustering_id,)).fetchone()
            if not row:
                raise ValueError(f"Clustering run {clustering_id} not found")
            c_data = dict(row)

        result_path = resolve_storage_path(c_data["result_path"])
        if not result_path or not result_path.exists():
            raise FileNotFoundError(f"Clustering result file not found: {c_data['result_path']}")

        params = {}
        try:
            params = json.loads(c_data.get("params_json", "{}"))
        except Exception:
            pass

        metrics = {}
        try:
            metrics = json.loads(c_data.get("metrics_json", "{}"))
        except Exception:
            pass

        with np.load(str(result_path), allow_pickle=False) as npz:
            cluster_labels = npz["cluster_labels"]
            distribution_arr = npz["distribution"] if "distribution" in npz else None
            pca_2d = npz["pca_2d"] if "pca_2d" in npz else None
            pca_3d = npz["pca_3d"] if "pca_3d" in npz else None
            ground_truth = npz["ground_truth"] if "ground_truth" in npz else None
            probabilities = npz["probabilities"] if "probabilities" in npz else None
            confidence = npz["confidence"] if "confidence" in npz else None
            uncertainty = npz["uncertainty"] if "uncertainty" in npz else None
            cluster_ids = [int(c) for c in npz["cluster_ids"]] if "cluster_ids" in npz else sorted([int(c) for c in np.unique(cluster_labels) if c >= 0])
            sample_ids = ClusteringService._decode_str_array(npz["sample_ids"]) if "sample_ids" in npz else [str(i) for i in range(len(cluster_labels))]
            source_row_indices = (
                np.asarray(npz["source_row_indices"], dtype=np.int64).reshape(-1)
                if "source_row_indices" in npz and len(npz["source_row_indices"]) == len(cluster_labels)
                else None
            )
            cluster_path_labels = (
                ClusteringService._decode_str_array(npz["cluster_path_labels"])
                if "cluster_path_labels" in npz and len(npz["cluster_path_labels"]) == len(cluster_labels)
                else None
            )
            parent_cluster_paths = (
                ClusteringService._decode_str_array(npz["parent_cluster_paths"])
                if "parent_cluster_paths" in npz and len(npz["parent_cluster_paths"]) == len(cluster_labels)
                else None
            )
            explained_variance_2d = [float(v) for v in npz["explained_variance_2d"]] if "explained_variance_2d" in npz else []
            explained_variance_3d = [float(v) for v in npz["explained_variance_3d"]] if "explained_variance_3d" in npz else []
            reduction_method = str(npz["reduction_method"].item()).strip().lower() if "reduction_method" in npz else str(params.get("reduction_method", "pca")).strip().lower()
            if "reduction_info_json" in npz:
                try:
                    reduction_info = json.loads(str(npz["reduction_info_json"].item()))
                except Exception:
                    reduction_info = {"method": reduction_method}
            else:
                reduction_info = {"method": reduction_method}
            lineage_meta = ClusteringService._parse_lineage_metadata(c_data, npz, params)

        num_samples = len(cluster_labels)
        dataset_id = ClusteringService._resolve_dataset_id(c_data.get("source_type", ""), c_data.get("source_id", ""))
        if sample_ids is None or len(sample_ids) != num_samples or (
            lineage_meta["run_kind"] == "standard" and DataManager._is_default_zero_indexed(sample_ids)
        ):
            if dataset_id:
                try:
                    if source_row_indices is not None and num_samples > 0:
                        full_sids = DataManager.load_sample_ids(dataset_id, expected_count=None)
                        if full_sids and int(np.max(source_row_indices)) < len(full_sids):
                            sample_ids = [str(full_sids[int(idx)]) for idx in source_row_indices]
                    else:
                        loaded_sids = DataManager.load_sample_ids(dataset_id, expected_count=num_samples)
                        if loaded_sids and len(loaded_sids) == num_samples:
                            sample_ids = loaded_sids
                except Exception:
                    pass
        elif (
            source_row_indices is not None
            and dataset_id
            and num_samples > 0
            and DataManager._is_default_zero_indexed(sample_ids)
        ):
            try:
                full_sids = DataManager.load_sample_ids(dataset_id, expected_count=None)
                if full_sids and int(np.max(source_row_indices)) < len(full_sids) and not DataManager._is_default_zero_indexed(full_sids):
                    sample_ids = [str(full_sids[int(idx)]) for idx in source_row_indices]
            except Exception:
                pass
        ground_truth = ClusteringService._sanitize_ground_truth(ground_truth, num_samples, include_ground_truth=True)
        has_ground_truth = ground_truth is not None
        ground_truth_unique_count = int(len(np.unique(ground_truth))) if has_ground_truth else 0
        is_discrete_ground_truth = bool(has_ground_truth and ground_truth_unique_count <= 50)

        if distribution_arr is not None:
            distribution = {int(k): int(v) for k, v in distribution_arr}
        else:
            unique_labels, counts = np.unique(cluster_labels, return_counts=True)
            distribution = {int(k): int(v) for k, v in zip(unique_labels, counts)}

        points = ClusteringService._build_points_list(
            num_samples=num_samples,
            cluster_labels=cluster_labels,
            sample_ids=sample_ids,
            probabilities=probabilities,
            confidence=confidence,
            uncertainty=uncertainty,
            cluster_ids=cluster_ids,
            coords_2d=pca_2d,
            coords_3d=pca_3d,
            reduction_method=reduction_method,
            ground_truth=ground_truth,
            cluster_path_labels=cluster_path_labels,
            parent_cluster_paths=parent_cluster_paths,
            source_row_indices=source_row_indices,
        )

        breadcrumbs = ClusteringService._build_lineage_breadcrumbs(
            clustering_id=clustering_id,
            c_data=c_data,
            lineage_meta=lineage_meta,
            num_samples=num_samples,
        )
        direct_children = ClusteringService._list_direct_children(clustering_id)

        return sanitize_for_json({
            "clustering_id": clustering_id,
            "project_id": c_data.get("project_id"),
            "source_type": c_data.get("source_type"),
            "source_id": c_data.get("source_id"),
            "algorithm": c_data.get("algorithm"),
            "run_kind": lineage_meta["run_kind"],
            "parent_clustering_id": lineage_meta["parent_clustering_id"],
            "root_clustering_id": lineage_meta["root_clustering_id"],
            "parent_clusters": lineage_meta["parent_clusters"],
            "hierarchy_depth": lineage_meta["hierarchy_depth"],
            "label_prefix": lineage_meta["label_prefix"],
            "cluster_label_map": lineage_meta["cluster_label_map"],
            "lineage": lineage_meta["lineage"],
            "lineage_breadcrumbs": breadcrumbs,
            "children": direct_children,
            "reduction_method": reduction_method,
            "reduction_info": reduction_info,
            "params": params,
            "metrics": metrics,
            "has_ground_truth": has_ground_truth,
            "ground_truth_unique_count": ground_truth_unique_count,
            "is_discrete_ground_truth": is_discrete_ground_truth,
            "num_samples": num_samples,
            "cluster_distribution": distribution,
            "explained_variance_2d": explained_variance_2d,
            "explained_variance_3d": explained_variance_3d,
            "points": points,
            "available_extra_columns": DataManager.get_available_extra_columns(dataset_id) if dataset_id else []
        })

    @staticmethod
    def export_clustering_csv(
        clustering_id: str,
        include_ground_truth: Optional[bool] = None,
        include_probabilities: bool = True,
        include_pca: bool = True,
        extra_columns: Optional[List[str]] = None
    ) -> str:
        """
        Exports a CSV string with format:
        input_id,[extra_cols...],cluster_label,confidence,uncertainty,[prob_cluster_0,...],[{pca|tsne|umap}_x,{...}_y,{...}_z],[ground_truth]
        """
        import io
        import csv

        with get_db_connection() as conn:
            row = conn.execute("SELECT * FROM clusterings WHERE id = ?", (clustering_id,)).fetchone()
            if not row:
                raise ValueError(f"Clustering run {clustering_id} not found")
            c_data = dict(row)

        result_path = resolve_storage_path(c_data["result_path"])
        if not result_path or not result_path.exists():
            cand = CLUSTERS_DIR / c_data.get("project_id", "") / f"{clustering_id}.npz"
            if cand.exists():
                result_path = cand
            else:
                raise FileNotFoundError(f"Clustering result file not found: {c_data['result_path']}")

        params = {}
        try:
            params = json.loads(c_data.get("params_json", "{}"))
        except Exception:
            pass

        with np.load(str(result_path), allow_pickle=False) as npz:
            cluster_labels = npz["cluster_labels"]
            probabilities = npz["probabilities"] if "probabilities" in npz else None
            confidence = npz["confidence"] if "confidence" in npz else None
            uncertainty = npz["uncertainty"] if "uncertainty" in npz else None
            cluster_ids = [int(c) for c in npz["cluster_ids"]] if "cluster_ids" in npz else sorted([int(c) for c in np.unique(cluster_labels) if c >= 0])
            sample_ids = ClusteringService._decode_str_array(npz["sample_ids"]) if "sample_ids" in npz else [str(i) for i in range(len(cluster_labels))]
            source_row_indices = (
                np.asarray(npz["source_row_indices"], dtype=np.int64).reshape(-1)
                if "source_row_indices" in npz and len(npz["source_row_indices"]) == len(cluster_labels)
                else None
            )
            cluster_path_labels = (
                ClusteringService._decode_str_array(npz["cluster_path_labels"])
                if "cluster_path_labels" in npz and len(npz["cluster_path_labels"]) == len(cluster_labels)
                else None
            )
            parent_cluster_paths = (
                ClusteringService._decode_str_array(npz["parent_cluster_paths"])
                if "parent_cluster_paths" in npz and len(npz["parent_cluster_paths"]) == len(cluster_labels)
                else None
            )
            pca_2d = npz["pca_2d"] if "pca_2d" in npz else None
            pca_3d = npz["pca_3d"] if "pca_3d" in npz else None
            raw_gt = npz["ground_truth"] if "ground_truth" in npz else None
            reduction_method = str(npz["reduction_method"].item()).strip().lower() if "reduction_method" in npz else str(params.get("reduction_method", "pca")).strip().lower()
            lineage_meta = ClusteringService._parse_lineage_metadata(c_data, npz, params)

        num_samples = len(cluster_labels)
        is_hierarchical = lineage_meta["run_kind"] in ("subcluster", "merged") or cluster_path_labels is not None
        dataset_id = ClusteringService._resolve_dataset_id(c_data.get("source_type", ""), c_data.get("source_id", ""))
        if sample_ids is None or len(sample_ids) != num_samples or (
            lineage_meta["run_kind"] == "standard" and DataManager._is_default_zero_indexed(sample_ids)
        ):
            if dataset_id:
                try:
                    if source_row_indices is not None and num_samples > 0:
                        full_sids = DataManager.load_sample_ids(dataset_id, expected_count=None)
                        if full_sids and int(np.max(source_row_indices)) < len(full_sids):
                            sample_ids = [str(full_sids[int(idx)]) for idx in source_row_indices]
                    else:
                        loaded_sids = DataManager.load_sample_ids(dataset_id, expected_count=num_samples)
                        if loaded_sids and len(loaded_sids) == num_samples:
                            sample_ids = loaded_sids
                except Exception:
                    pass

        feature_fp: Optional[Path] = None
        if c_data.get("source_type") in ("features", "feature") and c_data.get("source_id"):
            try:
                with get_db_connection() as conn:
                    frow = conn.execute("SELECT file_path FROM features WHERE id = ?", (c_data["source_id"],)).fetchone()
                if frow:
                    cand_fp = resolve_storage_path(frow["file_path"])
                    if cand_fp and cand_fp.exists():
                        feature_fp = cand_fp
            except Exception:
                feature_fp = None

        if is_hierarchical and source_row_indices is not None and num_samples > 0:
            # Subset-safe alignment: load FULL extra columns and slice strictly via source_row_indices / sample_ids
            extra_cols_to_use, raw_extra_dict = DataManager.resolve_export_columns(
                dataset_id,
                requested_extra_cols=extra_columns,
                expected_count=None,
                feature_npz_path=feature_fp,
            )
            extra_dict: Dict[str, List[str]] = {}
            full_sids_for_align: Optional[List[str]] = None
            if dataset_id:
                try:
                    full_sids_for_align = DataManager.load_sample_ids(dataset_id, expected_count=None)
                except Exception:
                    full_sids_for_align = None
            max_ridx = int(np.max(source_row_indices))
            for col in extra_cols_to_use:
                col_vals = raw_extra_dict.get(col, [])
                if max_ridx < len(col_vals):
                    extra_dict[col] = [str(col_vals[int(r_i)]) for r_i in source_row_indices]
                elif full_sids_for_align is not None and len(full_sids_for_align) == len(col_vals):
                    idx_map = ClusteringService._align_rows_by_sample_ids(sample_ids, full_sids_for_align, len(col_vals))
                    extra_dict[col] = [str(col_vals[m_i]) if m_i is not None else "" for m_i in idx_map]
                else:
                    extra_dict[col] = [str(col_vals[i]) if i < len(col_vals) else "" for i in range(num_samples)]
        else:
            extra_cols_to_use, extra_dict = DataManager.resolve_export_columns(
                dataset_id,
                requested_extra_cols=extra_columns,
                expected_count=num_samples,
                feature_npz_path=feature_fp
            )

        inc_gt = True if include_ground_truth is None else bool(include_ground_truth)
        ground_truth = ClusteringService._sanitize_ground_truth(raw_gt, num_samples, include_ground_truth=inc_gt)

        output = io.StringIO()
        writer = csv.writer(output, lineterminator="\n")

        coord_prefix = {"pca": "pca", "tsne": "tsne", "umap": "umap"}.get(reduction_method, "pca")
        if is_hierarchical:
            headers = ["input_id"] + extra_cols_to_use + ["cluster_label", "cluster_path", "parent_cluster", "confidence", "uncertainty"]
        else:
            headers = ["input_id"] + extra_cols_to_use + ["cluster_label", "confidence", "uncertainty"]
        if include_probabilities:
            for c in cluster_ids:
                headers.append(f"prob_cluster_{c}")
        if include_pca:
            headers.extend([f"{coord_prefix}_x", f"{coord_prefix}_y", f"{coord_prefix}_z"])
        if inc_gt:
            headers.append("ground_truth")
        writer.writerow(headers)

        label_map = lineage_meta["cluster_label_map"]
        for i in range(num_samples):
            s_id = str(sample_ids[i])
            c_lbl = int(cluster_labels[i])
            conf_val = f"{float(confidence[i]):.4f}" if (confidence is not None and i < len(confidence)) else "1.0000"
            unc_val = f"{float(uncertainty[i]):.4f}" if (uncertainty is not None and i < len(uncertainty)) else "0.0000"

            row = [s_id]
            for col in extra_cols_to_use:
                col_vals = extra_dict.get(col, [])
                row.append(str(col_vals[i]) if i < len(col_vals) else "")

            if is_hierarchical:
                c_path = (
                    str(cluster_path_labels[i])
                    if (cluster_path_labels is not None and i < len(cluster_path_labels))
                    else ClusteringService._resolve_cluster_display_token(c_lbl, label_map)
                )
                p_lbl = (
                    str(parent_cluster_paths[i])
                    if (parent_cluster_paths is not None and i < len(parent_cluster_paths))
                    else ""
                )
                row.extend([c_lbl, c_path, p_lbl, conf_val, unc_val])
            else:
                row.extend([c_lbl, conf_val, unc_val])

            if include_probabilities:
                for idx, c in enumerate(cluster_ids):
                    if probabilities is not None and i < len(probabilities) and idx < probabilities.shape[1]:
                        row.append(f"{float(probabilities[i, idx]):.4f}")
                    else:
                        row.append("0.0000")

            if include_pca:
                if pca_3d is not None and i < len(pca_3d):
                    row.append(f"{float(pca_3d[i, 0]):.4f}")
                    row.append(f"{float(pca_3d[i, 1]):.4f}")
                    row.append(f"{float(pca_3d[i, 2]):.4f}")
                elif pca_2d is not None and i < len(pca_2d):
                    row.append(f"{float(pca_2d[i, 0]):.4f}")
                    row.append(f"{float(pca_2d[i, 1]):.4f}")
                    row.append("0.0000")
                else:
                    row.extend(["0.0000", "0.0000", "0.0000"])

            if inc_gt:
                if ground_truth is not None and i < len(ground_truth):
                    gt_scalar = ClusteringService._format_gt_scalar(ground_truth[i])
                    row.append(str(gt_scalar) if gt_scalar is not None else "")
                else:
                    row.append("")

            writer.writerow(row)

        return output.getvalue()

    @staticmethod
    def delete_clustering(clustering_id: str) -> bool:
        """
        Deletes the clustering record from DB and its result/pca .npz files from disk.
        """
        with get_db_connection() as conn:
            row = conn.execute("SELECT * FROM clusterings WHERE id = ?", (clustering_id,)).fetchone()
            if not row:
                raise ValueError(f"Clustering run {clustering_id} not found")
            result_path_str = row["result_path"]
            pca_path_str = row["pca_path"]
            conn.execute("DELETE FROM clusterings WHERE id = ?", (clustering_id,))
            conn.commit()

        seen_paths = set()
        for path_str in (result_path_str, pca_path_str):
            if not path_str:
                continue
            file_path = resolve_storage_path(path_str)
            if file_path and str(file_path) not in seen_paths:
                seen_paths.add(str(file_path))
                if file_path.exists():
                    try:
                        file_path.unlink()
                    except Exception:
                        pass

        try:
            from app.services.analysis_service import AnalysisService
            AnalysisService.invalidate_cache(clustering_id)
        except Exception:
            pass
        return True

    @staticmethod
    def get_cluster_group_waveforms(
        clustering_id: str,
        cluster_label: int,
        max_waveforms: int = 100,
        max_points: int = 1000
    ) -> Dict[str, Any]:
        """
        Retrieves waveforms for a specific cluster group.
        Returns:
          - group sample count
          - all (or sampled) waveforms in the cluster (for faded spaghetti plot)
          - exact mean/average waveform (prominent)
          - std deviation (for confidence envelope)
          - min and max boundaries
        """
        with get_db_connection() as conn:
            row = conn.execute("SELECT * FROM clusterings WHERE id = ?", (clustering_id,)).fetchone()
            if not row:
                raise ValueError(f"Clustering run {clustering_id} not found")

            c_data = dict(row)
            source_type = c_data["source_type"]
            source_id = c_data["source_id"]
            result_path = resolve_storage_path(c_data["result_path"])

            # Find dataset to load raw waveforms from
            if source_type in ("dataset", "processed"):
                dataset_id = source_id
            else:
                feat_row = conn.execute("SELECT dataset_id FROM features WHERE id = ?", (source_id,)).fetchone()
                if not feat_row:
                    raise ValueError(f"Features {source_id} not found")
                dataset_id = feat_row["dataset_id"]

        if not result_path or not result_path.exists():
            raise FileNotFoundError(f"Clustering result file not found: {c_data['result_path']}")

        # Load cluster assignments & subset row mapping
        with np.load(str(result_path), allow_pickle=False) as npz:
            cluster_labels = npz["cluster_labels"]
            source_row_indices = (
                np.asarray(npz["source_row_indices"], dtype=np.int64).reshape(-1)
                if "source_row_indices" in npz and len(npz["source_row_indices"]) == len(cluster_labels)
                else None
            )
            raw_sample_ids = (
                ClusteringService._decode_str_array(npz["sample_ids"])
                if "sample_ids" in npz and len(npz["sample_ids"]) == len(cluster_labels)
                else None
            )
            lineage_meta = ClusteringService._parse_lineage_metadata(c_data, npz, None)

        # Load raw waveforms
        data, labels, record = DataManager.load_dataset_arrays(dataset_id)
        if data.ndim == 1:
            data = data.reshape(1, -1)
        data = np.nan_to_num(data, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        num_samples, seq_len = data.shape

        # Find sample indices belonging to cluster_label (subset-safe mapping via source_row_indices!)
        try:
            target_label = int(cluster_label)
        except (ValueError, TypeError):
            target_label = cluster_label
        local_indices = np.where(cluster_labels == target_label)[0]
        if len(local_indices) == 0:
            raise ValueError(f"No samples found for cluster label {cluster_label}")

        _, dataset_indices = ClusteringService._resolve_dataset_indices_for_local(
            local_indices=local_indices,
            source_row_indices=source_row_indices,
            cluster_labels_len=len(cluster_labels),
            raw_sample_ids=raw_sample_ids,
            dataset_id=dataset_id,
            num_samples=num_samples,
        )

        if len(dataset_indices) == 0:
            raise ValueError(f"No matching waveform samples found in dataset for cluster label {cluster_label}")

        group_signals = data[dataset_indices]
        group_count = len(dataset_indices)
        indices = dataset_indices

        # Compute exact mean, median, mode, std, min, max waveforms
        mean_wf = np.mean(group_signals, axis=0)
        median_wf = np.median(group_signals, axis=0)
        mode_wf = ClusteringService._compute_pointwise_mode(group_signals)
        std_wf = np.std(group_signals, axis=0)
        min_wf = np.min(group_signals, axis=0)
        max_wf = np.max(group_signals, axis=0)

        # Downsample if length exceeds max_points
        if seq_len > max_points and max_points > 0:
            step = int(np.ceil(seq_len / max_points))
            x_axis = list(range(0, seq_len, step))
            mean_y = [float(v) if np.isfinite(v) else 0.0 for v in mean_wf[::step]]
            median_y = [float(v) if np.isfinite(v) else 0.0 for v in median_wf[::step]]
            mode_y = [float(v) if np.isfinite(v) else 0.0 for v in mode_wf[::step]]
            std_y = [float(v) if np.isfinite(v) else 0.0 for v in std_wf[::step]]
            min_y = [float(v) if np.isfinite(v) else 0.0 for v in min_wf[::step]]
            max_y = [float(v) if np.isfinite(v) else 0.0 for v in max_wf[::step]]
        else:
            step = 1
            x_axis = list(range(seq_len))
            mean_y = [float(v) if np.isfinite(v) else 0.0 for v in mean_wf]
            median_y = [float(v) if np.isfinite(v) else 0.0 for v in median_wf]
            mode_y = [float(v) if np.isfinite(v) else 0.0 for v in mode_wf]
            std_y = [float(v) if np.isfinite(v) else 0.0 for v in std_wf]
            min_y = [float(v) if np.isfinite(v) else 0.0 for v in min_wf]
            max_y = [float(v) if np.isfinite(v) else 0.0 for v in max_wf]

        # Upper and lower bounds for std
        upper_std = [float(m + s) if np.isfinite(m + s) else 0.0 for m, s in zip(mean_y, std_y)]
        lower_std = [float(m - s) if np.isfinite(m - s) else 0.0 for m, s in zip(mean_y, std_y)]

        # Sample up to max_waveforms for individual faded lines
        if group_count > max_waveforms:
            sub_sample_indices = np.linspace(0, group_count - 1, max_waveforms, dtype=int)
            sampled_signals = group_signals[sub_sample_indices]
            original_sample_ids = indices[sub_sample_indices].tolist()
        else:
            sampled_signals = group_signals
            original_sample_ids = indices.tolist()

        rendered_waveforms = []
        for orig_idx, sig in zip(original_sample_ids, sampled_signals):
            rendered_waveforms.append({
                "sample_index": int(orig_idx),
                "y": [float(v) if np.isfinite(v) else 0.0 for v in sig[::step].tolist()]
            })

        cluster_display_label = ClusteringService._resolve_cluster_display_token(
            int(cluster_label), lineage_meta.get("cluster_label_map")
        )
        return sanitize_for_json({
            "clustering_id": clustering_id,
            "cluster_label": int(cluster_label),
            "cluster_display_label": cluster_display_label,
            "sample_count": group_count,
            "rendered_count": len(rendered_waveforms),
            "sequence_length": seq_len,
            "x": x_axis,
            "mean": [float(v) for v in mean_y],
            "median": [float(v) for v in median_y],
            "mode": [float(v) for v in mode_y],
            "std": [float(v) for v in std_y],
            "upper_std": upper_std,
            "lower_std": lower_std,
            "min": [float(v) for v in min_y],
            "max": [float(v) for v in max_y],
            "waveforms": rendered_waveforms,
            "stats": {
                "peak_mean": float(np.max(mean_wf)) if len(mean_wf) > 0 and np.isfinite(np.max(mean_wf)) else 0.0,
                "trough_mean": float(np.min(mean_wf)) if len(mean_wf) > 0 and np.isfinite(np.min(mean_wf)) else 0.0,
                "peak_median": float(np.max(median_wf)) if len(median_wf) > 0 and np.isfinite(np.max(median_wf)) else 0.0,
                "trough_median": float(np.min(median_wf)) if len(median_wf) > 0 and np.isfinite(np.min(median_wf)) else 0.0,
                "peak_mode": float(np.max(mode_wf)) if len(mode_wf) > 0 and np.isfinite(np.max(mode_wf)) else 0.0,
                "trough_mode": float(np.min(mode_wf)) if len(mode_wf) > 0 and np.isfinite(np.min(mode_wf)) else 0.0,
                "overall_std": float(np.mean(std_wf)) if len(std_wf) > 0 and np.isfinite(np.mean(std_wf)) else 0.0
            }
        })

    @staticmethod
    def _mirror_convolve_1d(arr: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        """Applies 1D convolution with mirror boundary indexing matching frontend smoothArray1D."""
        n = len(arr)
        half = len(kernel) // 2
        idx = np.arange(n, dtype=np.int64)[:, None] + np.arange(-half, half + 1, dtype=np.int64)[None, :]
        idx = np.where(idx < 0, -idx, idx)
        idx = np.where(idx >= n, 2 * n - 2 - idx, idx)
        idx = np.clip(idx, 0, n - 1)
        return np.einsum("ij,j->i", arr[idx], kernel)

    @staticmethod
    def _smooth_1d_waveform(
        arr: np.ndarray,
        method: str,
        window_length: int = 11,
        polyorder: int = 3,
    ) -> np.ndarray:
        """
        Smooths a 1D waveform numerically identically to frontend `smoothArray1D`.
        Valid methods: 'none', 'savgol', 'moving_avg', 'gaussian'.
        """
        method_norm = str(method or "none").strip().lower()
        if method_norm not in ("none", "savgol", "moving_avg", "gaussian"):
            raise ValueError(
                f"Unsupported smoothing method '{method}'. Expected one of: none, savgol, moving_avg, gaussian."
            )

        arr_f = np.asarray(arr, dtype=np.float64)
        if arr_f.ndim != 1:
            arr_f = arr_f.reshape(-1)
        if method_norm == "none" or len(arr_f) < 3:
            return arr_f.copy()

        win = max(3, int(11 if window_length is None else window_length))
        if win % 2 == 0:
            win += 1
        max_odd = len(arr_f) if len(arr_f) % 2 == 1 else len(arr_f) - 1
        if max_odd < 3:
            return arr_f.copy()
        win = min(win, max_odd)

        if method_norm == "savgol":
            ord_val = max(1, min(int(3 if polyorder is None else polyorder), win - 1, 7))
            try:
                from scipy.signal import savgol_filter

                out = savgol_filter(arr_f, window_length=win, polyorder=ord_val, mode="mirror")
            except Exception:
                half = win // 2
                k = np.arange(-half, half + 1, dtype=np.float64)
                design = np.vander(k, N=ord_val + 1, increasing=True)
                kernel = np.linalg.pinv(design)[0]
                out = ClusteringService._mirror_convolve_1d(arr_f, kernel)
        elif method_norm == "gaussian":
            half = win // 2
            sigma = max(0.5, win / 4.0)
            d = np.arange(-half, half + 1, dtype=np.float64)
            kernel = np.exp(-0.5 * (d / sigma) ** 2)
            kernel /= np.sum(kernel)
            out = ClusteringService._mirror_convolve_1d(arr_f, kernel)
        else:
            kernel = np.ones(win, dtype=np.float64) / float(win)
            out = ClusteringService._mirror_convolve_1d(arr_f, kernel)

        out = np.where(np.isfinite(out), out, arr_f)
        return np.asarray(out, dtype=np.float64)

    @staticmethod
    def _resolve_dataset_indices_for_local(
        local_indices: np.ndarray,
        source_row_indices: Optional[np.ndarray],
        cluster_labels_len: int,
        raw_sample_ids: Optional[List[str]],
        dataset_id: str,
        num_samples: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Maps 0-based local clustering row indices to dataset row indices in [0, num_samples),
        preserving exact subset alignment via `source_row_indices` or `sample_ids`.
        Returns `(kept_local_indices, dataset_indices)` as equal-length int64 arrays.
        """
        local_arr = np.asarray(local_indices, dtype=np.int64).reshape(-1)
        if len(local_arr) == 0 or num_samples <= 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

        if source_row_indices is not None:
            local_ok = local_arr[(local_arr >= 0) & (local_arr < len(source_row_indices))]
            ds_cand = source_row_indices[local_ok]
            mask = (ds_cand >= 0) & (ds_cand < num_samples)
            return np.asarray(local_ok[mask], dtype=np.int64), np.asarray(ds_cand[mask], dtype=np.int64)

        if cluster_labels_len != num_samples and raw_sample_ids is not None:
            local_ok = local_arr[(local_arr >= 0) & (local_arr < len(raw_sample_ids))]
            ds_sids = DataManager.load_sample_ids(dataset_id, expected_count=num_samples)
            aligned = ClusteringService._align_rows_by_sample_ids(
                [raw_sample_ids[int(i)] for i in local_ok], ds_sids, num_samples
            )
            kept_local: List[int] = []
            ds_idx_list: List[int] = []
            for loc_i, ds_i in zip(local_ok.tolist(), aligned):
                if ds_i is not None and 0 <= int(ds_i) < num_samples:
                    kept_local.append(int(loc_i))
                    ds_idx_list.append(int(ds_i))
            return np.asarray(kept_local, dtype=np.int64), np.asarray(ds_idx_list, dtype=np.int64)

        mask = (local_arr >= 0) & (local_arr < num_samples)
        kept = np.asarray(local_arr[mask], dtype=np.int64)
        return kept, kept.copy()

    @staticmethod
    def _compute_pointwise_mode(signals: np.ndarray, bins: int = 50) -> np.ndarray:
        """
        Computes point-wise mode across waveforms (axis=0) using histogram peak mode
        consistent with SignalML's signal_processing._estimate_mode_1d:
          - Exact value mode when the column is constant, discrete/quantized, or small.
          - Dominant histogram bin sample mean for continuous floating-point distributions.
        """
        arr = np.asarray(signals, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        n_rows, seq_len = arr.shape
        if seq_len == 0:
            return np.zeros(0, dtype=np.float64)
        if n_rows == 0:
            return np.zeros(seq_len, dtype=np.float64)
        if n_rows == 1:
            return np.nan_to_num(arr[0], copy=True, nan=0.0, posinf=0.0, neginf=0.0)

        out = np.zeros(seq_len, dtype=np.float64)
        max_bins = max(10, int(bins))
        for t in range(seq_len):
            col = arr[:, t]
            col = col[np.isfinite(col)]
            n_col = col.size
            if n_col == 0:
                out[t] = 0.0
                continue
            s_min = float(np.min(col))
            s_max = float(np.max(col))
            if s_max <= s_min:
                out[t] = s_min
                continue

            vals, counts = np.unique(col, return_counts=True)
            max_count = int(np.max(counts))

            n_bins = min(max_bins, max(10, int(np.ceil(np.sqrt(n_col) * 2))))
            hist, edges = np.histogram(col, bins=n_bins, range=(s_min, s_max))
            k_max = int(np.argmax(hist))
            max_bin_count = int(hist[k_max])

            # Use exact discrete mode only when a single repeated value is at least as dense
            # as the dominant histogram bin (e.g. quantized ADC / constant baseline / small discrete set)
            if max_count >= 2 and max_count >= max_bin_count:
                out[t] = float(vals[int(np.argmax(counts))])
                continue

            lo, hi = edges[k_max], edges[k_max + 1]
            if k_max == n_bins - 1:
                in_bin = col[(col >= lo) & (col <= hi)]
            else:
                in_bin = col[(col >= lo) & (col < hi)]
            out[t] = float(np.mean(in_bin)) if in_bin.size > 0 else float(0.5 * (lo + hi))
        return out

    @staticmethod
    def _compute_waveform_group_summary(
        data: np.ndarray,
        dataset_indices: np.ndarray,
        sample_ids_for_group: List[str],
        max_waveforms: int,
        max_points: int,
        smooth_method: str = "none",
        smooth_window: int = 11,
        smooth_polyorder: int = 3,
    ) -> Dict[str, Any]:
        """
        Computes full-resolution statistics, downsampled mean/median/mode/std/min/max envelopes,
        optional smoothed curves & std envelopes, and sampled individual overlay waveforms.
        """
        smooth_method_norm = str(smooth_method or "none").strip().lower()
        if smooth_method_norm not in ("none", "savgol", "moving_avg", "gaussian"):
            raise ValueError(
                f"Unsupported smoothing method '{smooth_method}'. Expected one of: none, savgol, moving_avg, gaussian."
            )

        ds_idx_arr = np.asarray(dataset_indices, dtype=np.int64).reshape(-1)
        group_signals = data[ds_idx_arr]
        group_count = int(len(ds_idx_arr))
        seq_len = int(data.shape[1]) if data.ndim >= 2 else 0

        mean_wf = np.mean(group_signals, axis=0)
        median_wf = np.median(group_signals, axis=0)
        mode_wf = ClusteringService._compute_pointwise_mode(group_signals)
        std_wf = np.std(group_signals, axis=0)
        min_wf = np.min(group_signals, axis=0)
        max_wf = np.max(group_signals, axis=0)

        peak_mean = float(np.max(mean_wf)) if len(mean_wf) > 0 and np.isfinite(np.max(mean_wf)) else 0.0
        trough_mean = float(np.min(mean_wf)) if len(mean_wf) > 0 and np.isfinite(np.min(mean_wf)) else 0.0
        peak_median = float(np.max(median_wf)) if len(median_wf) > 0 and np.isfinite(np.max(median_wf)) else 0.0
        trough_median = float(np.min(median_wf)) if len(median_wf) > 0 and np.isfinite(np.min(median_wf)) else 0.0
        peak_mode = float(np.max(mode_wf)) if len(mode_wf) > 0 and np.isfinite(np.max(mode_wf)) else 0.0
        trough_mode = float(np.min(mode_wf)) if len(mode_wf) > 0 and np.isfinite(np.min(mode_wf)) else 0.0
        overall_std = float(np.mean(std_wf)) if len(std_wf) > 0 and np.isfinite(np.mean(std_wf)) else 0.0

        step = int(np.ceil(seq_len / max_points)) if max_points > 0 and seq_len > max_points else 1
        x_axis = list(range(0, seq_len, step)) if step > 1 else list(range(seq_len))

        mean_slice = mean_wf[::step] if step > 1 else mean_wf
        median_slice = median_wf[::step] if step > 1 else median_wf
        mode_slice = mode_wf[::step] if step > 1 else mode_wf
        std_slice = std_wf[::step] if step > 1 else std_wf
        min_slice = min_wf[::step] if step > 1 else min_wf
        max_slice = max_wf[::step] if step > 1 else max_wf

        mean_y = [float(v) if np.isfinite(v) else 0.0 for v in mean_slice]
        median_y = [float(v) if np.isfinite(v) else 0.0 for v in median_slice]
        mode_y = [float(v) if np.isfinite(v) else 0.0 for v in mode_slice]
        std_y = [float(v) if np.isfinite(v) else 0.0 for v in std_slice]
        min_y = [float(v) if np.isfinite(v) else 0.0 for v in min_slice]
        max_y = [float(v) if np.isfinite(v) else 0.0 for v in max_slice]

        upper_std = [float(m + s) if np.isfinite(m + s) else 0.0 for m, s in zip(mean_y, std_y)]
        lower_std = [float(m - s) if np.isfinite(m - s) else 0.0 for m, s in zip(mean_y, std_y)]

        if smooth_method_norm != "none":
            sm_mean_arr = ClusteringService._smooth_1d_waveform(
                np.asarray(mean_y, dtype=np.float64),
                method=smooth_method_norm,
                window_length=smooth_window,
                polyorder=smooth_polyorder,
            )
            sm_median_arr = ClusteringService._smooth_1d_waveform(
                np.asarray(median_y, dtype=np.float64),
                method=smooth_method_norm,
                window_length=smooth_window,
                polyorder=smooth_polyorder,
            )
            sm_mode_arr = ClusteringService._smooth_1d_waveform(
                np.asarray(mode_y, dtype=np.float64),
                method=smooth_method_norm,
                window_length=smooth_window,
                polyorder=smooth_polyorder,
            )
            sm_std_arr = np.maximum(
                0.0,
                ClusteringService._smooth_1d_waveform(
                    np.asarray(std_y, dtype=np.float64),
                    method=smooth_method_norm,
                    window_length=smooth_window,
                    polyorder=smooth_polyorder,
                ),
            )
            smoothed_mean: Optional[List[float]] = [
                float(v) if np.isfinite(v) else float(m) for v, m in zip(sm_mean_arr, mean_y)
            ]
            smoothed_median: Optional[List[float]] = [
                float(v) if np.isfinite(v) else float(m) for v, m in zip(sm_median_arr, median_y)
            ]
            smoothed_mode: Optional[List[float]] = [
                float(v) if np.isfinite(v) else float(m) for v, m in zip(sm_mode_arr, mode_y)
            ]
            smoothed_upper_std: Optional[List[float]] = [
                float(m + s) if np.isfinite(m + s) else float(m)
                for m, s in zip(smoothed_mean, sm_std_arr)
            ]
            smoothed_lower_std: Optional[List[float]] = [
                float(m - s) if np.isfinite(m - s) else float(m)
                for m, s in zip(smoothed_mean, sm_std_arr)
            ]
        else:
            smoothed_mean = None
            smoothed_median = None
            smoothed_mode = None
            smoothed_upper_std = None
            smoothed_lower_std = None

        rendered_waveforms: List[Dict[str, Any]] = []
        if max_waveforms > 0 and group_count > 0:
            if group_count > max_waveforms:
                sub_sample_indices = np.linspace(0, group_count - 1, max_waveforms, dtype=int)
                sampled_signals = group_signals[sub_sample_indices]
                sampled_ds_indices = ds_idx_arr[sub_sample_indices].tolist()
                sampled_sids = [
                    str(sample_ids_for_group[int(i)]) if int(i) < len(sample_ids_for_group) else str(ds_idx_arr[int(i)])
                    for i in sub_sample_indices
                ]
            else:
                sampled_signals = group_signals
                sampled_ds_indices = ds_idx_arr.tolist()
                sampled_sids = [
                    str(sample_ids_for_group[i]) if i < len(sample_ids_for_group) else str(orig_idx)
                    for i, orig_idx in enumerate(sampled_ds_indices)
                ]

            for orig_idx, sid, sig in zip(sampled_ds_indices, sampled_sids, sampled_signals):
                sig_ds = sig[::step] if step > 1 else sig
                rendered_waveforms.append({
                    "sample_index": int(orig_idx),
                    "sample_id": str(sid),
                    "y": [float(v) if np.isfinite(v) else 0.0 for v in sig_ds.tolist()],
                })

        return {
            "sample_count": group_count,
            "rendered_count": len(rendered_waveforms),
            "sequence_length": seq_len,
            "x": x_axis,
            "mean": mean_y,
            "median": median_y,
            "mode": mode_y,
            "std": std_y,
            "upper_std": upper_std,
            "lower_std": lower_std,
            "min": min_y,
            "max": max_y,
            "smoothed_mean": smoothed_mean,
            "smoothed_median": smoothed_median,
            "smoothed_mode": smoothed_mode,
            "smoothed_upper_std": smoothed_upper_std,
            "smoothed_lower_std": smoothed_lower_std,
            "waveforms": rendered_waveforms,
            "stats": {
                "peak_mean": peak_mean,
                "trough_mean": trough_mean,
                "peak_median": peak_median,
                "trough_median": trough_median,
                "peak_mode": peak_mode,
                "trough_mode": trough_mode,
                "overall_std": overall_std,
            },
        }

    @staticmethod
    def get_filtered_cluster_waveforms(
        clustering_id: str,
        cluster_labels: Optional[List[int]] = None,
        mode: str = "overlay",
        filters: Optional[Dict[str, List[Any]]] = None,
        exclude_filters: Optional[Dict[str, List[Any]]] = None,
        max_waveforms: int = 100,
        max_points: int = 1000,
        smooth_method: str = "none",
        smooth_window: int = 11,
        smooth_polyorder: int = 3,
        signal_source: str = "active",
        target_dataset_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Retrieves filtered, multi-cluster waveforms in 'overlay' (per-cluster) or 'pooled'
        (combined) mode, with optional server-side smoothing, metadata filter counts,
        and signal source switching ('active', 'raw', or explicit target_dataset_id).
        """
        from app.services.analysis_service import AnalysisService
        from app.services.lineage_service import LineageService, _STAGE_LABELS

        signal_source_norm = str(signal_source or "active").strip().lower()
        use_lineage_alignment = bool(
            (target_dataset_id and str(target_dataset_id).strip())
            or signal_source_norm != "active"
        )

        mode_norm = str(mode or "overlay").strip().lower()
        if mode_norm not in ("overlay", "pooled"):
            raise ValueError(f"Unsupported waveform mode '{mode}'. Expected 'overlay' or 'pooled'.")

        smooth_method_norm = str(smooth_method or "none").strip().lower()
        if smooth_method_norm not in ("none", "savgol", "moving_avg", "gaussian"):
            raise ValueError(
                f"Unsupported smoothing method '{smooth_method}'. Expected one of: none, savgol, moving_avg, gaussian."
            )

        eff_window = max(3, int(11 if smooth_window is None else smooth_window))
        if eff_window % 2 == 0:
            eff_window += 1
        eff_polyorder = max(1, min(int(3 if smooth_polyorder is None else smooth_polyorder), eff_window - 1, 7))

        with get_db_connection() as conn:
            row = conn.execute("SELECT * FROM clusterings WHERE id = ?", (clustering_id,)).fetchone()
            if not row:
                raise ValueError(f"Clustering run {clustering_id} not found")

            c_data = dict(row)
            source_type = c_data["source_type"]
            source_id = c_data["source_id"]

            if source_type in ("dataset", "processed"):
                dataset_id = source_id
            else:
                feat_row = conn.execute("SELECT dataset_id FROM features WHERE id = ?", (source_id,)).fetchone()
                if not feat_row:
                    raise ValueError(f"Features {source_id} not found")
                dataset_id = feat_row["dataset_id"]

        result_path = ClusteringService._extract_npz_path(c_data, clustering_id)

        with np.load(str(result_path), allow_pickle=False) as npz:
            cluster_labels_arr = np.asarray(npz["cluster_labels"], dtype=np.int64).reshape(-1)
            source_row_indices = (
                np.asarray(npz["source_row_indices"], dtype=np.int64).reshape(-1)
                if "source_row_indices" in npz and len(npz["source_row_indices"]) == len(cluster_labels_arr)
                else None
            )
            raw_sample_ids = (
                ClusteringService._decode_str_array(npz["sample_ids"])
                if "sample_ids" in npz and len(npz["sample_ids"]) == len(cluster_labels_arr)
                else None
            )
            lineage_meta = ClusteringService._parse_lineage_metadata(c_data, npz, None)

        total_samples = int(len(cluster_labels_arr))
        label_map = lineage_meta.get("cluster_label_map") or {}
        available_clusters: List[int] = sorted(int(c) for c in np.unique(cluster_labels_arr)) if total_samples > 0 else []
        available_set = set(available_clusters)
        cluster_counts_total: Dict[str, int] = {
            str(c): int(np.sum(cluster_labels_arr == c))
            for c in available_clusters
        }

        # Apply metadata filters if provided (BEFORE cluster_labels selection)
        all_table_sample_ids: Optional[List[str]] = None
        if filters or exclude_filters:
            filter_res = AnalysisService.filter_clustering_rows(
                clustering_id=clustering_id,
                filters=filters,
                exclude_filters=exclude_filters,
            )
            normalized_filters = filter_res["filters"]
            normalized_exclude_filters = filter_res["exclude_filters"]
            filtered_local_indices = np.asarray(filter_res["matched_indices"], dtype=np.int64)
            all_table_sample_ids = filter_res["all_sample_ids"]
        else:
            normalized_filters = {}
            normalized_exclude_filters = {}
            filtered_local_indices = np.arange(total_samples, dtype=np.int64)

        valid_filt = (
            filtered_local_indices[(filtered_local_indices >= 0) & (filtered_local_indices < total_samples)]
            if len(filtered_local_indices) > 0
            else np.empty(0, dtype=np.int64)
        )
        if len(valid_filt) > 0:
            filt_labels = cluster_labels_arr[valid_filt]
            cluster_counts_filtered: Dict[str, int] = {
                str(c): int(np.sum(filt_labels == c))
                for c in available_clusters
            }
        else:
            cluster_counts_filtered = {str(c): 0 for c in available_clusters}

        # Validate & normalize selected_clusters
        if cluster_labels is not None and len(cluster_labels) > 0:
            selected_set = set()
            for raw_c in cluster_labels:
                if isinstance(raw_c, bool):
                    raise ValueError(f"Invalid cluster label: '{raw_c}'")
                try:
                    ci = int(raw_c)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid cluster label: '{raw_c}'") from exc
                if ci not in available_set:
                    raise ValueError(f"No samples found for cluster label {ci}")
                selected_set.add(ci)
            selected_clusters = sorted(selected_set)
        else:
            selected_clusters = list(available_clusters)

        # Intersect filtered_local_indices with selected_clusters
        if len(valid_filt) > 0 and selected_clusters:
            sel_mask = np.isin(cluster_labels_arr[valid_filt], selected_clusters)
            matched_local_indices = valid_filt[sel_mask]
        else:
            matched_local_indices = np.empty(0, dtype=np.int64)

        aligned_canonical_sids: Optional[List[str]] = None
        if use_lineage_alignment:
            aligned_res = LineageService.align_clustering_to_dataset(
                clustering_id=clustering_id,
                target_dataset_id=target_dataset_id,
                signal_source=signal_source_norm,
            )
            data = np.nan_to_num(
                np.asarray(aligned_res["signal_matrix"], dtype=np.float64),
                copy=True,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            num_samples, seq_len = int(data.shape[0]), int(data.shape[1])
            step = int(np.ceil(seq_len / max_points)) if max_points > 0 and seq_len > max_points else 1
            x_axis = list(range(0, seq_len, step)) if step > 1 else list(range(seq_len))

            if len(matched_local_indices) > 0:
                m_mask = aligned_res["matched_mask"][matched_local_indices]
                kept_local_indices = np.asarray(matched_local_indices[m_mask], dtype=np.int64)
                dataset_indices = np.asarray(aligned_res["target_row_indices"][kept_local_indices], dtype=np.int64)
            else:
                kept_local_indices = np.empty(0, dtype=np.int64)
                dataset_indices = np.empty(0, dtype=np.int64)

            aligned_canonical_sids = aligned_res["sample_ids"]
            t_ds = aligned_res["target_dataset"]
            signal_source_info = {
                "mode": "dataset" if (target_dataset_id and str(target_dataset_id).strip()) else signal_source_norm,
                "dataset_id": t_ds["dataset_id"],
                "dataset_name": t_ds["name"],
                "is_root_raw": bool(t_ds.get("is_root_raw", False)),
                "seq_len": seq_len,
                "matched_count": int(len(dataset_indices)),
                "unmatched_count": int(len(matched_local_indices) - len(dataset_indices)),
                "available_stages": aligned_res["available_stages"],
            }
        else:
            # Load waveform matrix from active dataset
            data, _, active_ds_rec = DataManager.load_dataset_arrays(dataset_id)
            if data.ndim == 1:
                data = data.reshape(1, -1)
            elif data.ndim > 2:
                data = data.reshape(data.shape[0], -1)
            data = np.nan_to_num(data, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            num_samples, seq_len = int(data.shape[0]), int(data.shape[1])

            step = int(np.ceil(seq_len / max_points)) if max_points > 0 and seq_len > max_points else 1
            x_axis = list(range(0, seq_len, step)) if step > 1 else list(range(seq_len))

            kept_local_indices, dataset_indices = ClusteringService._resolve_dataset_indices_for_local(
                local_indices=matched_local_indices,
                source_row_indices=source_row_indices,
                cluster_labels_len=total_samples,
                raw_sample_ids=raw_sample_ids,
                dataset_id=dataset_id,
                num_samples=num_samples,
            )

            full_chain = DataManager.resolve_full_dataset_lineage(dataset_id)
            sig_chain = [item for item in full_chain if not item.get("is_feature_dataset")]
            available_stages = [
                {
                    "dataset_id": item["dataset_id"],
                    "name": item["name"],
                    "kind": item.get("kind", "raw_dataset"),
                    "stage_label": _STAGE_LABELS.get(item.get("kind", "raw_dataset"), "Dataset"),
                    "is_root_raw": (i == 0),
                    "is_active_source": (i == len(sig_chain) - 1),
                    "row_count": item.get("row_count", 0),
                    "col_count": item.get("col_count", 0),
                }
                for i, item in enumerate(sig_chain)
            ]
            signal_source_info = {
                "mode": "active",
                "dataset_id": dataset_id,
                "dataset_name": str((active_ds_rec or {}).get("name") or dataset_id),
                "is_root_raw": bool(available_stages and available_stages[0]["dataset_id"] == dataset_id),
                "seq_len": seq_len,
                "matched_count": int(len(dataset_indices)),
                "unmatched_count": int(len(matched_local_indices) - len(dataset_indices)),
                "available_stages": available_stages,
            }

        matched_sample_count = int(len(dataset_indices))
        groups: List[Dict[str, Any]] = []
        pooled: Optional[Dict[str, Any]] = None

        if matched_sample_count > 0:
            # Resolve canonical sample_ids for matched samples
            if all_table_sample_ids is not None and len(all_table_sample_ids) == total_samples:
                matched_sample_ids = [str(all_table_sample_ids[int(loc_i)]) for loc_i in kept_local_indices]
            elif aligned_canonical_sids is not None and len(aligned_canonical_sids) == total_samples:
                matched_sample_ids = [str(aligned_canonical_sids[int(loc_i)]) for loc_i in kept_local_indices]
            else:
                ds_sids: Optional[List[str]] = None
                if raw_sample_ids is None or DataManager._is_default_zero_indexed(raw_sample_ids):
                    try:
                        cand_sids = DataManager.load_sample_ids(dataset_id, expected_count=None)
                        if cand_sids and not DataManager._is_default_zero_indexed(cand_sids):
                            ds_sids = [str(s) for s in cand_sids]
                    except Exception:
                        ds_sids = None

                matched_sample_ids = []
                for loc_i, ds_i in zip(kept_local_indices.tolist(), dataset_indices.tolist()):
                    if ds_sids is not None and 0 <= ds_i < len(ds_sids):
                        matched_sample_ids.append(ds_sids[ds_i])
                    elif raw_sample_ids is not None and 0 <= loc_i < len(raw_sample_ids):
                        matched_sample_ids.append(str(raw_sample_ids[loc_i]))
                    else:
                        matched_sample_ids.append(str(ds_i))

            matched_labels = cluster_labels_arr[kept_local_indices]

            if mode_norm == "pooled":
                matched_cluster_ids = sorted(int(c) for c in np.unique(matched_labels))
                disp_names = [
                    ClusteringService._resolve_cluster_display_token(c, label_map)
                    for c in matched_cluster_ids
                ]
                pooled_label = (
                    f"Pooled ({', '.join(disp_names)})"
                    if len(disp_names) <= 4
                    else f"Pooled ({len(disp_names)} clusters)"
                )
                summary = ClusteringService._compute_waveform_group_summary(
                    data=data,
                    dataset_indices=dataset_indices,
                    sample_ids_for_group=matched_sample_ids,
                    max_waveforms=max_waveforms,
                    max_points=max_points,
                    smooth_method=smooth_method_norm,
                    smooth_window=eff_window,
                    smooth_polyorder=eff_polyorder,
                )
                summary.pop("x", None)
                summary.pop("sequence_length", None)
                pooled_group: Dict[str, Any] = {
                    "group_key": "pooled",
                    "cluster_label": None,
                    "cluster_labels": matched_cluster_ids,
                    "cluster_display_label": "Pooled",
                    "label": pooled_label,
                    **summary,
                }
                groups = [pooled_group]
                pooled = pooled_group
            else:
                for c in selected_clusters:
                    mask_c = matched_labels == c
                    if not np.any(mask_c):
                        continue
                    pos_c = np.flatnonzero(mask_c).tolist()
                    ds_idx_c = dataset_indices[mask_c]
                    sids_c = [matched_sample_ids[p] for p in pos_c]
                    summary_c = ClusteringService._compute_waveform_group_summary(
                        data=data,
                        dataset_indices=ds_idx_c,
                        sample_ids_for_group=sids_c,
                        max_waveforms=max_waveforms,
                        max_points=max_points,
                        smooth_method=smooth_method_norm,
                        smooth_window=eff_window,
                        smooth_polyorder=eff_polyorder,
                    )
                    summary_c.pop("x", None)
                    summary_c.pop("sequence_length", None)
                    disp = ClusteringService._resolve_cluster_display_token(c, label_map)
                    groups.append({
                        "group_key": f"cluster_{c}",
                        "cluster_label": int(c),
                        "cluster_labels": [int(c)],
                        "cluster_display_label": disp,
                        "label": "Noise" if (c == -1 and disp == "Noise") else f"Cluster {disp}",
                        **summary_c,
                    })

        return sanitize_for_json({
            "clustering_id": clustering_id,
            "mode": mode_norm,
            "selected_clusters": selected_clusters,
            "available_clusters": available_clusters,
            "total_samples": total_samples,
            "matched_sample_count": matched_sample_count,
            "sequence_length": seq_len,
            "x": x_axis,
            "filters": normalized_filters,
            "exclude_filters": normalized_exclude_filters,
            "smoothing": {
                "method": smooth_method_norm,
                "window": eff_window,
                "polyorder": eff_polyorder,
            },
            "cluster_counts_total": cluster_counts_total,
            "cluster_counts_filtered": cluster_counts_filtered,
            "signal_source_info": signal_source_info,
            "groups": groups,
            "pooled": pooled,
        })

    @staticmethod
    def export_cluster_waveforms_csv(
        clustering_id: str,
        cluster_labels: Optional[List[int]] = None,
        mode: str = "overlay",
        filters: Optional[Dict[str, List[Any]]] = None,
        exclude_filters: Optional[Dict[str, List[Any]]] = None,
        max_points: int = 1000,
        smooth_method: str = "none",
        smooth_window: int = 11,
        smooth_polyorder: int = 3,
        signal_source: str = "active",
        target_dataset_id: Optional[str] = None,
        stat_types: Optional[List[str]] = None,
    ) -> str:
        """
        Exports pulse-shape mean/median/mode/std/min/max (plus smoothed curves when smoothing is active)
        for filtered & multi-cluster waveform selections as a CSV string.
        When `stat_types` is None, keeps legacy column schema (mean, std, upper_std, lower_std, min, max).
        """
        valid_stats = ("mean", "median", "mode")
        if stat_types is not None:
            norm_stats: List[str] = []
            for st in stat_types:
                st_norm = str(st or "").strip().lower()
                if st_norm not in valid_stats:
                    raise ValueError(
                        f"Unsupported pulse shape stat '{st}'. Expected subset of: {', '.join(valid_stats)}."
                    )
                if st_norm not in norm_stats:
                    norm_stats.append(st_norm)
            selected_stats = tuple(s for s in valid_stats if s in norm_stats) or ("mean",)
        else:
            selected_stats = ("mean",)

        res = ClusteringService.get_filtered_cluster_waveforms(
            clustering_id=clustering_id,
            cluster_labels=cluster_labels,
            mode=mode,
            filters=filters,
            exclude_filters=exclude_filters,
            max_waveforms=0,
            max_points=max_points,
            smooth_method=smooth_method,
            smooth_window=smooth_window,
            smooth_polyorder=smooth_polyorder,
            signal_source=signal_source,
            target_dataset_id=target_dataset_id,
        )
        groups = res.get("groups") or []
        if res.get("matched_sample_count", 0) == 0 or not groups:
            raise ValueError("No matching waveform samples to export for the current cluster and filter selection.")

        x_vals = res.get("x") or []
        is_smoothed = res.get("smoothing", {}).get("method", "none") != "none"

        output = io.StringIO()
        writer = csv.writer(output, lineterminator="\n")

        base_cols = selected_stats + ("std", "upper_std", "lower_std", "min", "max")
        smooth_cols = tuple(f"smoothed_{s}" for s in selected_stats) + ("smoothed_upper_std", "smoothed_lower_std")

        if len(groups) == 1:
            headers = ["x"] + list(base_cols)
            if is_smoothed:
                headers.extend(smooth_cols)
            writer.writerow(headers)

            g = groups[0]
            for i, xv in enumerate(x_vals):
                row = [xv] + [f"{float(g[col][i]):.6f}" for col in base_cols]
                if is_smoothed:
                    row.extend(
                        f"{float(g[sc][i]):.6f}" if g.get(sc) is not None else ""
                        for sc in smooth_cols
                    )
                writer.writerow(row)
        else:
            seen_slugs = set()
            headers = ["x"]
            for g in groups:
                disp = str(g.get("cluster_display_label") or "").strip()
                clean_disp = re.sub(r"[^A-Za-z0-9_]+", "_", disp).strip("_")
                slug = f"cluster_{clean_disp}" if clean_disp else str(g.get("group_key") or "group")
                if slug in seen_slugs:
                    slug = str(g.get("group_key") or f"group_{len(seen_slugs)}")
                seen_slugs.add(slug)

                headers.extend(f"{slug}_{col}" for col in base_cols)
                if is_smoothed:
                    headers.extend(f"{slug}_{sc}" for sc in smooth_cols)
            writer.writerow(headers)

            for i, xv in enumerate(x_vals):
                row: List[Any] = [xv]
                for g in groups:
                    row.extend(f"{float(g[col][i]):.6f}" for col in base_cols)
                    if is_smoothed:
                        row.extend(
                            f"{float(g[sc][i]):.6f}" if g.get(sc) is not None else ""
                            for sc in smooth_cols
                        )
                writer.writerow(row)

        return output.getvalue()


_smooth_1d_waveform = ClusteringService._smooth_1d_waveform
_resolve_dataset_indices_for_local = ClusteringService._resolve_dataset_indices_for_local
_compute_waveform_group_summary = ClusteringService._compute_waveform_group_summary
