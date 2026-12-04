import os
import json
import uuid
import inspect
import warnings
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
from sklearn.metrics import (
    silhouette_score, adjusted_rand_score, normalized_mutual_info_score,
    davies_bouldin_score, calinski_harabasz_score
)
import keras
from app.services.keras_model_builder import KerasModelBuilder, ClusteringLayer

from app.core.responses import sanitize_for_json
from app.core.config import CLUSTERS_DIR, DATASETS_DIR, resolve_storage_path
from app.core.database import get_db_connection
from app.services.data_manager import DataManager
from app.services.feature_extraction import FeatureExtractor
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
            if ground_truth is not None and i < len(ground_truth):
                gt_scalar = ClusteringService._format_gt_scalar(ground_truth[i])
                if gt_scalar is not None:
                    pt["ground_truth"] = gt_scalar
            points.append(pt)
        return points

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
        - Converts gt to numpy array.
        - If 2D with shape (N, 1): squeezes to 1D.
        - If not 1D or len != num_samples: return None.
        """
        if not include_ground_truth or gt is None:
            return None
        try:
            gt_arr = np.asarray(gt)
            if gt_arr.ndim == 2 and gt_arr.shape[1] == 1:
                gt_arr = gt_arr.squeeze(1)
            if gt_arr.ndim != 1 or len(gt_arr) != num_samples:
                return None
            return gt_arr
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

        # Handle NaNs or Infs if any in raw inputs
        if np.isnan(X).any() or np.isinf(X).any():
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        # Standardize if requested
        if standardize:
            scaler = StandardScaler()
            X_proc = scaler.fit_transform(X)
            if np.isnan(X_proc).any() or np.isinf(X_proc).any():
                X_proc = np.nan_to_num(X_proc, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            X_proc = np.asarray(X, dtype=np.float64)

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
            clusterer = HDBSCAN(
                min_cluster_size=actual_min_cluster_size,
                min_samples=actual_min_samples,
                cluster_selection_epsilon=cluster_selection_epsilon,
                cluster_selection_method=cluster_selection_method,
                metric=metric,
                copy=True
            )
            cluster_labels = clusterer.fit_predict(X_proc)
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
            model = None
            if weights_path and weights_path.exists():
                try:
                    model = keras.models.load_model(str(weights_path), custom_objects={"ClusteringLayer": ClusteringLayer})
                except Exception:
                    model = None

            if model is None:
                graph_json_str = model_record.get("graph_json")
                if graph_json_str:
                    graph_json = json.loads(graph_json_str)
                    model, _ = KerasModelBuilder.build_model(graph_json)
                else:
                    raise ValueError(f"Could not load model '{model_id}': weights not found and graph_json missing.")

            # 3. Prepare input array matching model.input_shape (including multi-channel & multi-input support)
            X_input = None
            ds_id_for_idec = source_id if source_type in ("dataset", "processed") else source_meta.get("dataset_id")
            if ds_id_for_idec:
                try:
                    from app.services.training_service import TrainingService
                    prep_idec = TrainingService.prepare_model_inputs(model, ds_id_for_idec, model_record=model_record)
                    X_input = prep_idec.X
                    # Align X_input length to num_samples if feature extraction used sample_limit
                    if isinstance(X_input, list):
                        if len(X_input) > 0 and len(X_input[0]) > num_samples:
                            X_input = [arr[:num_samples] for arr in X_input]
                    elif X_input is not None and len(X_input) > num_samples:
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
                    # Shape is (batch_size, seq_len, channels)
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

                    # Ensure channel dimension (axis -1) matches target_ch (e.g., 4-channel 1D-CNN)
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
                # 1-output Autoencoder without ClusteringLayer (or n_clusters mismatch):
                # Find bottleneck layer: intermediate Dense layer with fewest units or middle layer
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

            actual_k = min(n_clusters, len(Z))
            kmeans_init = KMeans(n_clusters=actual_k, n_init=20, random_state=random_state)
            kmeans_init.fit(Z)
            if actual_k == n_clusters:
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
            prob_safe = np.clip(probabilities, 1e-12, 1.0)
            entropy = -np.sum(probabilities * np.log(prob_safe), axis=1)
            uncertainty = np.clip(entropy / np.log(max(2, n_clusters)), 0.0, 1.0)

            # Updated bottleneck latent features Z
            Z = encoder.predict(X_input, verbose=0)
            if Z.ndim > 2:
                Z = Z.reshape(Z.shape[0], -1)
            Z = np.asarray(Z, dtype=np.float64)

            params = {
                "model_id": model_id,
                "n_clusters": n_clusters,
                "epochs": epochs,
                "pretrain_epochs": pretrain_epochs,
                "gamma": gamma,
                "update_interval": update_interval
            }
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

        # Compute cluster distribution
        unique_labels, counts = np.unique(cluster_labels, return_counts=True)
        distribution = {int(k): int(v) for k, v in zip(unique_labels, counts)}

        # Soft Cluster Probabilities for non-IDEC algorithms (Student's t-distribution kernel)
        if algo_lower != "idec":
            unique_valid = sorted([int(c) for c in unique_labels if c >= 0])
            num_valid_clusters = len(unique_valid)

            if num_valid_clusters > 0:
                centroids = []
                for c in unique_valid:
                    mask = (cluster_labels == c)
                    if np.any(mask):
                        centroids.append(np.mean(X_proc[mask], axis=0))
                    else:
                        centroids.append(np.zeros(feature_dim, dtype=np.float64))
                centroids_arr = np.vstack(centroids)  # (num_valid_clusters, feature_dim)

                diff = X_proc[:, np.newaxis, :] - centroids_arr[np.newaxis, :, :]  # (N, K, D)
                dist_sq = np.sum(diff ** 2, axis=2)  # (N, K)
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
            else:
                probabilities = np.zeros((num_samples, 0), dtype=np.float64)
                confidence = np.zeros(num_samples, dtype=np.float64)
                uncertainty = np.zeros(num_samples, dtype=np.float64)
        else:
            unique_valid = list(range(n_clusters))
            num_valid_clusters = len(unique_valid)

        # Metrics calculation
        metrics: Dict[str, Optional[float]] = {
            "silhouette_score": None,
            "adjusted_rand_index": None,
            "normalized_mutual_info": None
        }
        if algo_lower == "idec":
            metrics["davies_bouldin_index"] = None
            metrics["calinski_harabasz_score"] = None
            metrics["mean_cluster_confidence"] = float(round(float(np.mean(confidence)), 4)) if (confidence is not None and len(confidence) > 0) else None

        # Silhouette score and cluster quality metrics
        eval_features = Z if algo_lower == "idec" and Z is not None else X_proc
        non_noise_mask = cluster_labels != -1
        has_noise = bool(np.any(~non_noise_mask))
        valid_labels = cluster_labels[non_noise_mask]
        num_unique_valid = len(np.unique(valid_labels))

        sil_excl: Optional[float] = None
        if num_unique_valid >= 2 and np.sum(non_noise_mask) > num_unique_valid:
            try:
                sil = silhouette_score(eval_features[non_noise_mask], valid_labels)
                if sil is not None and np.isfinite(sil):
                    sil_excl = float(round(float(sil), 4))
            except Exception:
                sil_excl = None

            if algo_lower == "idec":
                try:
                    db = davies_bouldin_score(eval_features[non_noise_mask], valid_labels)
                    if db is not None and np.isfinite(db):
                        metrics["davies_bouldin_index"] = float(round(float(db), 4))
                except Exception:
                    pass

                try:
                    ch = calinski_harabasz_score(eval_features[non_noise_mask], valid_labels)
                    if ch is not None and np.isfinite(ch):
                        metrics["calinski_harabasz_score"] = float(round(float(ch), 4))
                except Exception:
                    pass

        if has_noise:
            sil_incl: Optional[float] = None
            num_unique_all = len(np.unique(cluster_labels))
            if num_unique_all >= 2 and num_samples > num_unique_all:
                try:
                    sil_all = silhouette_score(eval_features, cluster_labels)
                    if sil_all is not None and np.isfinite(sil_all):
                        sil_incl = float(round(float(sil_all), 4))
                except Exception:
                    sil_incl = None
        else:
            sil_incl = sil_excl

        metrics["silhouette_score_excl_noise"] = sil_excl
        metrics["silhouette_score_incl_noise"] = sil_incl
        metrics["silhouette_score"] = sil_excl if exclude_noise_silhouette else sil_incl

        if ground_truth is not None and len(ground_truth) == num_samples:
            gt_unique = len(np.unique(ground_truth))
            cl_unique = len(np.unique(cluster_labels))
            if gt_unique >= 2 and cl_unique >= 2:
                try:
                    ari = adjusted_rand_score(ground_truth, cluster_labels)
                    if ari is not None and np.isfinite(ari):
                        metrics["adjusted_rand_index"] = float(round(float(ari), 4))
                    else:
                        metrics["adjusted_rand_index"] = None
                except Exception:
                    metrics["adjusted_rand_index"] = None

                try:
                    nmi = normalized_mutual_info_score(ground_truth, cluster_labels)
                    if nmi is not None and np.isfinite(nmi):
                        metrics["normalized_mutual_info"] = float(round(float(nmi), 4))
                    else:
                        metrics["normalized_mutual_info"] = None
                except Exception:
                    metrics["normalized_mutual_info"] = None

        # Compute Dimensionality Reduction Projection (PCA / t-SNE / UMAP, 2D and 3D)
        # For IDEC: use learned bottleneck latent features Z!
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
        )

        # Save clustering results to persistent storage
        clustering_id = str(uuid.uuid4())
        dest_dir = CLUSTERS_DIR / project_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        result_file = dest_dir / f"{clustering_id}.npz"

        save_dict = {
            "cluster_labels": cluster_labels,
            "distribution": np.array(list(distribution.items())),
            "probabilities": probabilities,
            "confidence": confidence,
            "uncertainty": uncertainty,
            "cluster_ids": np.array(unique_valid, dtype=int),
            "sample_ids": np.array(sample_ids, dtype=str),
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

        np.savez_compressed(str(result_file), **save_dict)

        now = datetime.now(timezone.utc).isoformat()
        with get_db_connection() as conn:
            conn.execute(
                """
                INSERT INTO clusterings (
                    id, project_id, source_type, source_id, algorithm,
                    params_json, result_path, pca_path, metrics_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clustering_id, project_id, source_type, source_id, algo_lower,
                    json.dumps(sanitize_for_json(params)),
                    str(result_file),
                    str(result_file),
                    json.dumps(sanitize_for_json(metrics)),
                    now
                )
            )
            conn.commit()

        return sanitize_for_json({
            "clustering_id": clustering_id,
            "algorithm": algo_lower,
            "reduction_method": method_norm,
            "reduction_info": reduction_info,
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
            sample_ids = [str(s) for s in npz["sample_ids"]] if "sample_ids" in npz else [str(i) for i in range(len(cluster_labels))]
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

        num_samples = len(cluster_labels)
        dataset_id = ClusteringService._resolve_dataset_id(c_data.get("source_type", ""), c_data.get("source_id", ""))
        if sample_ids is None or len(sample_ids) != num_samples or DataManager._is_default_zero_indexed(sample_ids):
            if dataset_id:
                try:
                    loaded_sids = DataManager.load_sample_ids(dataset_id, expected_count=num_samples)
                    if loaded_sids and len(loaded_sids) == num_samples:
                        sample_ids = loaded_sids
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
        )

        return sanitize_for_json({
            "clustering_id": clustering_id,
            "project_id": c_data.get("project_id"),
            "source_type": c_data.get("source_type"),
            "source_id": c_data.get("source_id"),
            "algorithm": c_data.get("algorithm"),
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
            sample_ids = [str(s) for s in npz["sample_ids"]] if "sample_ids" in npz else [str(i) for i in range(len(cluster_labels))]
            pca_2d = npz["pca_2d"] if "pca_2d" in npz else None
            pca_3d = npz["pca_3d"] if "pca_3d" in npz else None
            raw_gt = npz["ground_truth"] if "ground_truth" in npz else None
            reduction_method = str(npz["reduction_method"].item()).strip().lower() if "reduction_method" in npz else str(params.get("reduction_method", "pca")).strip().lower()

        num_samples = len(cluster_labels)
        dataset_id = ClusteringService._resolve_dataset_id(c_data.get("source_type", ""), c_data.get("source_id", ""))
        if sample_ids is None or len(sample_ids) != num_samples or DataManager._is_default_zero_indexed(sample_ids):
            if dataset_id:
                try:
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
        headers = ["input_id"] + extra_cols_to_use + ["cluster_label", "confidence", "uncertainty"]
        if include_probabilities:
            for c in cluster_ids:
                headers.append(f"prob_cluster_{c}")
        if include_pca:
            headers.extend([f"{coord_prefix}_x", f"{coord_prefix}_y", f"{coord_prefix}_z"])
        if inc_gt:
            headers.append("ground_truth")
        writer.writerow(headers)

        for i in range(num_samples):
            s_id = str(sample_ids[i])
            c_lbl = int(cluster_labels[i])
            conf_val = f"{float(confidence[i]):.4f}" if (confidence is not None and i < len(confidence)) else "1.0000"
            unc_val = f"{float(uncertainty[i]):.4f}" if (uncertainty is not None and i < len(uncertainty)) else "0.0000"

            row = [s_id]
            for col in extra_cols_to_use:
                col_vals = extra_dict.get(col, [])
                row.append(str(col_vals[i]) if i < len(col_vals) else "")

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
        Deletes the clustering record from DB and its .npz file from disk.
        """
        with get_db_connection() as conn:
            row = conn.execute("SELECT * FROM clusterings WHERE id = ?", (clustering_id,)).fetchone()
            if not row:
                raise ValueError(f"Clustering run {clustering_id} not found")
            result_path_str = row["result_path"]
            conn.execute("DELETE FROM clusterings WHERE id = ?", (clustering_id,))
            conn.commit()

        if result_path_str:
            file_path = resolve_storage_path(result_path_str)
            if file_path and file_path.exists():
                try:
                    file_path.unlink()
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

        # Load cluster assignments
        with np.load(str(result_path), allow_pickle=False) as npz:
            cluster_labels = npz["cluster_labels"]

        # Load raw waveforms
        data, labels, record = DataManager.load_dataset_arrays(dataset_id)
        if data.ndim == 1:
            data = data.reshape(1, -1)
        data = np.nan_to_num(data, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        num_samples, seq_len = data.shape

        # Find sample indices belonging to cluster_label
        try:
            target_label = int(cluster_label)
        except (ValueError, TypeError):
            target_label = cluster_label
        indices = np.where(cluster_labels == target_label)[0]
        if len(indices) == 0:
            raise ValueError(f"No samples found for cluster label {cluster_label}")

        group_signals = data[indices]
        group_count = len(indices)

        # Compute exact mean, std, min, max waveforms
        mean_wf = np.mean(group_signals, axis=0)
        std_wf = np.std(group_signals, axis=0)
        min_wf = np.min(group_signals, axis=0)
        max_wf = np.max(group_signals, axis=0)

        # Downsample if length exceeds max_points
        if seq_len > max_points and max_points > 0:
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

        return sanitize_for_json({
            "clustering_id": clustering_id,
            "cluster_label": int(cluster_label),
            "sample_count": group_count,
            "rendered_count": len(rendered_waveforms),
            "sequence_length": seq_len,
            "x": x_axis,
            "mean": [float(v) for v in mean_y],
            "std": [float(v) for v in std_y],
            "upper_std": upper_std,
            "lower_std": lower_std,
            "min": [float(v) for v in min_y],
            "max": [float(v) for v in max_y],
            "waveforms": rendered_waveforms,
            "stats": {
                "peak_mean": float(np.max(mean_wf)) if len(mean_wf) > 0 and np.isfinite(np.max(mean_wf)) else 0.0,
                "trough_mean": float(np.min(mean_wf)) if len(mean_wf) > 0 and np.isfinite(np.min(mean_wf)) else 0.0,
                "overall_std": float(np.mean(std_wf)) if len(std_wf) > 0 and np.isfinite(np.mean(std_wf)) else 0.0
            }
        })
