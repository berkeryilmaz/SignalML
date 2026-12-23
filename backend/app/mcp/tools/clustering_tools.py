"""
MCP tools for SignalML clustering, dimensionality reduction, and cluster analysis.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from mcp.server.fastmcp import FastMCP

from app.api import analysis as api_analysis
from app.api import clustering as api_clustering
from app.mcp.helpers import (
    CREATE_ANNOTATIONS,
    DESTRUCTIVE_ANNOTATIONS,
    READ_ONLY_ANNOTATIONS,
    UPDATE_ANNOTATIONS,
    register_tool,
    run_sync,
    save_export_artifact,
    unwrap_response_data,
)
from app.schemas.clustering import (
    ClusteringReprojectRequest,
    ClusteringRequest,
    MergeClustersRequest,
    MergeSubClustersRequest,
    SubClusteringRequest,
)
from app.services.analysis_service import AnalysisService
from app.services.clustering_service import ClusteringService


def _trim_clustering_payload(
    result: Dict[str, Any],
    include_points: bool,
    max_points_preview: int,
) -> Dict[str, Any]:
    """Bounds scatter-plot point payloads while preserving metrics, variance, and metadata."""
    if not isinstance(result, dict):
        return result

    payload = dict(result)
    raw_points = payload.get("points")
    if isinstance(raw_points, list):
        orig_points = raw_points
    elif raw_points is None:
        orig_points = []
    else:
        orig_points = list(raw_points)

    total_points = len(orig_points)
    payload["total_points"] = total_points

    if not include_points:
        payload["points"] = []
        payload["points_omitted"] = True
        return payload

    trimmed = orig_points[:max_points_preview] if max_points_preview > 0 else orig_points
    payload["points"] = trimmed
    payload["points_truncated"] = total_points > len(trimmed)
    return payload


def register_clustering_and_analysis_tools(mcp: FastMCP) -> None:
    """Registers clustering, dimensionality reduction, and cluster analysis tools."""

    async def run_clustering(
        source_type: str,
        source_id: str,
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
        model_id: Optional[str] = None,
        epochs: int = 15,
        pretrain_epochs: int = 5,
        gamma: float = 0.1,
        update_interval: int = 1,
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
        include_points: bool = False,
        max_points_preview: int = 100,
    ) -> Dict[str, Any]:
        """Runs clustering and 2D/3D dimensionality reduction on a dataset or extracted features."""

        def _run() -> Dict[str, Any]:
            req = ClusteringRequest(
                source_type=source_type,
                source_id=source_id,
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
                model_id=model_id,
                epochs=epochs,
                pretrain_epochs=pretrain_epochs,
                gamma=gamma,
                update_interval=update_interval,
                standardize=standardize,
                random_state=random_state,
                compute_pca=compute_pca,
                reduction_method=reduction_method,
                tsne_perplexity=tsne_perplexity,
                tsne_max_iter=tsne_max_iter,
                umap_n_neighbors=umap_n_neighbors,
                umap_min_dist=umap_min_dist,
                reduction_metric=reduction_metric,
                include_ground_truth=include_ground_truth,
                exclude_noise_silhouette=exclude_noise_silhouette,
            )
            data = unwrap_response_data(api_clustering.run_clustering(req))
            return _trim_clustering_payload(data, include_points=include_points, max_points_preview=max_points_preview)

        return await run_sync(_run)

    async def reproject_clustering(
        clustering_id: str,
        reduction_method: str = "pca",
        tsne_perplexity: float = 30.0,
        tsne_max_iter: int = 500,
        umap_n_neighbors: int = 15,
        umap_min_dist: float = 0.1,
        reduction_metric: str = "euclidean",
        random_state: Optional[int] = None,
        include_points: bool = False,
        max_points_preview: int = 100,
    ) -> Dict[str, Any]:
        """Re-computes 2D/3D dimensionality reduction for an existing clustering run."""

        def _run() -> Dict[str, Any]:
            req = ClusteringReprojectRequest(
                reduction_method=reduction_method,
                tsne_perplexity=tsne_perplexity,
                tsne_max_iter=tsne_max_iter,
                umap_n_neighbors=umap_n_neighbors,
                umap_min_dist=umap_min_dist,
                reduction_metric=reduction_metric,
                random_state=random_state,
            )
            data = unwrap_response_data(api_clustering.reproject_clustering(clustering_id, req))
            return _trim_clustering_payload(data, include_points=include_points, max_points_preview=max_points_preview)

        return await run_sync(_run)

    async def run_subclustering(
        clustering_id: str,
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
        model_id: Optional[str] = None,
        epochs: int = 15,
        pretrain_epochs: int = 5,
        gamma: float = 0.1,
        update_interval: int = 1,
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
        include_points: bool = False,
        max_points_preview: int = 100,
    ) -> Dict[str, Any]:
        """Splits one or more clusters from an existing clustering run into sub-clusters (supports pooled/separate modes, recursive depth, feature-space switching, and optional auto_merge)."""

        def _run() -> Dict[str, Any]:
            req = SubClusteringRequest(
                parent_clusters=parent_clusters,
                split_mode=split_mode,
                feature_space=feature_space,
                override_source_type=override_source_type,
                override_source_id=override_source_id,
                auto_merge=auto_merge,
                name=name,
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
                model_id=model_id,
                epochs=epochs,
                pretrain_epochs=pretrain_epochs,
                gamma=gamma,
                update_interval=update_interval,
                standardize=standardize,
                random_state=random_state,
                compute_pca=compute_pca,
                reduction_method=reduction_method,
                tsne_perplexity=tsne_perplexity,
                tsne_max_iter=tsne_max_iter,
                umap_n_neighbors=umap_n_neighbors,
                umap_min_dist=umap_min_dist,
                reduction_metric=reduction_metric,
                include_ground_truth=include_ground_truth,
                exclude_noise_silhouette=exclude_noise_silhouette,
            )
            data = unwrap_response_data(api_clustering.run_subclustering(clustering_id, req))
            trimmed = _trim_clustering_payload(data, include_points=include_points, max_points_preview=max_points_preview)
            if isinstance(trimmed.get("merged_run"), dict):
                trimmed["merged_run"] = _trim_clustering_payload(
                    trimmed["merged_run"],
                    include_points=include_points,
                    max_points_preview=max_points_preview,
                )
            return trimmed

        return await run_sync(_run)

    async def get_clustering_tree(clustering_id: str) -> Dict[str, Any]:
        """Returns the parent/child sub-clustering hierarchy tree, ancestor breadcrumbs, and merged runs."""
        return await run_sync(lambda: unwrap_response_data(api_clustering.get_clustering_tree(clustering_id)))

    async def merge_subclusters(
        clustering_id: str,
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
        include_points: bool = False,
        max_points_preview: int = 100,
    ) -> Dict[str, Any]:
        """Merges child/descendant sub-clustering runs back into a full-dataset hierarchical clustering run."""

        def _run() -> Dict[str, Any]:
            req = MergeSubClustersRequest(
                child_clustering_ids=child_clustering_ids,
                recompute_projection=recompute_projection,
                reduction_method=reduction_method,
                tsne_perplexity=tsne_perplexity,
                tsne_max_iter=tsne_max_iter,
                umap_n_neighbors=umap_n_neighbors,
                umap_min_dist=umap_min_dist,
                reduction_metric=reduction_metric,
                random_state=random_state,
                name=name,
            )
            data = unwrap_response_data(api_clustering.merge_subclusters(clustering_id, req))
            return _trim_clustering_payload(data, include_points=include_points, max_points_preview=max_points_preview)

        return await run_sync(_run)

    async def merge_clusters(
        clustering_id: str,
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
        include_points: bool = False,
        max_points_preview: int = 100,
    ) -> Dict[str, Any]:
        """Merges selected cluster groups (or micro-clusters with count < min_cluster_size) using strategy='combine', 'nearest', or 'noise'."""

        def _run() -> Dict[str, Any]:
            req = MergeClustersRequest(
                merge_groups=merge_groups,
                group_labels=group_labels,
                min_cluster_size=min_cluster_size,
                include_noise=include_noise,
                strategy=strategy,
                recompute_projection=recompute_projection,
                reduction_method=reduction_method,
                tsne_perplexity=tsne_perplexity,
                tsne_max_iter=tsne_max_iter,
                umap_n_neighbors=umap_n_neighbors,
                umap_min_dist=umap_min_dist,
                reduction_metric=reduction_metric,
                random_state=random_state,
                name=name,
            )
            data = unwrap_response_data(api_clustering.merge_clusters(clustering_id, req))
            return _trim_clustering_payload(data, include_points=include_points, max_points_preview=max_points_preview)

        return await run_sync(_run)

    async def recompute_clustering_metrics(
        clustering_id: str,
        exclude_noise_silhouette: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Recomputes density-based, partition, silhouette, and external quality metrics for an existing saved clustering run without modifying labels or projections."""
        return await run_sync(
            lambda: unwrap_response_data(
                api_clustering.recompute_clustering_metrics(
                    clustering_id,
                    exclude_noise_silhouette=exclude_noise_silhouette,
                )
            )
        )

    async def list_clusterings(project_id: str) -> List[Dict[str, Any]]:
        """Lists saved clustering runs for a project."""
        return await run_sync(lambda: unwrap_response_data(api_clustering.list_clusterings(project_id)))

    async def get_clustering_detail(
        clustering_id: str,
        include_points: bool = False,
        max_points_preview: int = 100,
    ) -> Dict[str, Any]:
        """Retrieves saved clustering details, metrics, and optional scatter-plot points."""

        def _run() -> Dict[str, Any]:
            data = unwrap_response_data(api_clustering.get_clustering_detail(clustering_id))
            return _trim_clustering_payload(data, include_points=include_points, max_points_preview=max_points_preview)

        return await run_sync(_run)

    async def get_cluster_group_waveforms(
        clustering_id: str,
        cluster_label: Optional[int] = None,
        cluster_labels: Optional[List[int]] = None,
        mode: str = "overlay",
        filters: Optional[Dict[str, List[Any]]] = None,
        exclude_filters: Optional[Dict[str, List[Any]]] = None,
        max_waveforms: int = 50,
        max_points: int = 500,
        smooth_method: str = "none",
        smooth_window: int = 11,
        smooth_polyorder: int = 3,
        signal_source: str = "active",
        target_dataset_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Retrieves bounded individual waveforms and mean/median/mode/std summaries for one or more
        cluster groups, supporting overlay/pooled modes, metadata include/exclude
        filters, optional waveform smoothing (producing smoothed_mean/smoothed_median/smoothed_mode),
        and signal source switching ('active', 'raw', or explicit target_dataset_id).
        """
        max_waveforms = max(0, min(int(max_waveforms), 500))
        max_points = max(50, min(int(max_points), 5000))
        if (
            cluster_label is not None
            and cluster_labels is None
            and not filters
            and not exclude_filters
            and str(mode or "overlay").strip().lower() == "overlay"
            and str(smooth_method or "none").strip().lower() == "none"
            and str(signal_source or "active").strip().lower() == "active"
            and not target_dataset_id
        ):
            return await run_sync(
                lambda: unwrap_response_data(
                    api_clustering.get_cluster_group_waveforms(
                        clustering_id,
                        cluster_label,
                        max_waveforms=max_waveforms,
                        max_points=max_points,
                    )
                )
            )

        merged_labels: Optional[List[int]] = list(cluster_labels) if cluster_labels is not None else None
        if cluster_label is not None:
            if merged_labels is None:
                merged_labels = [int(cluster_label)]
            elif int(cluster_label) not in merged_labels:
                merged_labels.append(int(cluster_label))

        return await run_sync(
            ClusteringService.get_filtered_cluster_waveforms,
            clustering_id=clustering_id,
            cluster_labels=merged_labels,
            mode=mode,
            filters=filters,
            exclude_filters=exclude_filters,
            max_waveforms=max_waveforms,
            max_points=max_points,
            smooth_method=smooth_method,
            smooth_window=smooth_window,
            smooth_polyorder=smooth_polyorder,
            signal_source=signal_source,
            target_dataset_id=target_dataset_id,
        )

    async def export_cluster_waveforms_csv(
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
        filename: Optional[str] = None,
        preview_rows: int = 10,
    ) -> Dict[str, Any]:
        """Exports filtered/multi-cluster pulse shape mean/median/mode (via optional stat_types), std, min, max (and optional smoothed) waveforms to an artifact CSV."""

        def _run() -> Dict[str, Any]:
            csv_content = ClusteringService.export_cluster_waveforms_csv(
                clustering_id=clustering_id,
                cluster_labels=cluster_labels,
                mode=mode,
                filters=filters,
                exclude_filters=exclude_filters,
                max_points=max_points,
                smooth_method=smooth_method,
                smooth_window=smooth_window,
                smooth_polyorder=smooth_polyorder,
                signal_source=signal_source,
                target_dataset_id=target_dataset_id,
                stat_types=stat_types,
            )
            mode_slug = "pooled" if str(mode or "overlay").strip().lower() == "pooled" else "overlay"
            return save_export_artifact(
                content=csv_content,
                default_filename=f"pulse_shape_{clustering_id[:8]}_{mode_slug}.csv",
                custom_filename=filename,
                preview_rows=preview_rows,
            )

        return await run_sync(_run)

    async def export_clustering_csv(
        clustering_id: str,
        include_ground_truth: Optional[bool] = None,
        include_probabilities: bool = True,
        include_pca: bool = True,
        extra_cols: Optional[List[str]] = None,
        filename: Optional[str] = None,
        preview_rows: int = 10,
    ) -> Dict[str, Any]:
        """Exports clustering assignments, probabilities, and projections to an artifact CSV."""

        def _run() -> Dict[str, Any]:
            csv_content = ClusteringService.export_clustering_csv(
                clustering_id=clustering_id,
                include_ground_truth=include_ground_truth,
                include_probabilities=include_probabilities,
                include_pca=include_pca,
                extra_columns=extra_cols,
            )
            return save_export_artifact(
                content=csv_content,
                default_filename=f"clustering_{clustering_id[:8]}.csv",
                custom_filename=filename,
                preview_rows=preview_rows,
            )

        return await run_sync(_run)

    async def delete_clustering(clustering_id: str) -> Dict[str, Any]:
        """Deletes a saved clustering run and its stored archive."""
        return await run_sync(lambda: unwrap_response_data(api_clustering.delete_clustering(clustering_id)))

    async def list_analysis_clusterings(project_id: str) -> List[Dict[str, Any]]:
        """Lists clustering runs enriched for tabular/pivot analysis."""
        return await run_sync(AnalysisService.list_project_clusterings, project_id)

    async def get_clustering_analysis_schema(clustering_id: str) -> Dict[str, Any]:
        """Returns column schema, types, and metadata for clustering analysis."""
        return await run_sync(lambda: unwrap_response_data(api_analysis.get_clustering_analysis_schema(clustering_id)))

    async def get_clustering_analysis_rows(
        clustering_id: str,
        limit: int = 50,
        offset: int = 0,
        columns: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Returns paginated sample_id-aligned clustering analysis rows."""
        limit = max(1, min(int(limit), 5000))
        cols_param = ",".join(columns) if columns else None
        return await run_sync(
            lambda: unwrap_response_data(
                api_analysis.get_clustering_analysis_rows(
                    clustering_id,
                    limit=limit,
                    offset=offset,
                    columns=cols_param,
                )
            )
        )

    async def compute_clustering_pivot(
        clustering_id: str,
        row_cols: Optional[List[str]] = None,
        col_col: Optional[str] = None,
        value_col: Optional[str] = None,
        agg: str = "count",
        filters: Optional[Dict[str, List[Any]]] = None,
        exclude_filters: Optional[Dict[str, List[Any]]] = None,
    ) -> Dict[str, Any]:
        """Computes a multi-column pivot/cross-tab table over a clustering run with optional include (`filters`) and exclude (`exclude_filters`) filters."""
        return await run_sync(
            AnalysisService.compute_pivot_table,
            clustering_id=clustering_id,
            row_cols=row_cols,
            col_col=col_col,
            value_col=value_col,
            agg=agg,
            filters=filters,
            exclude_filters=exclude_filters,
        )

    register_tool(mcp, run_clustering, annotations=CREATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, run_subclustering, annotations=CREATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, get_clustering_tree, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, merge_subclusters, annotations=CREATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, merge_clusters, annotations=CREATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, reproject_clustering, annotations=UPDATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, recompute_clustering_metrics, annotations=UPDATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, list_clusterings, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, get_clustering_detail, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, get_cluster_group_waveforms, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, export_cluster_waveforms_csv, annotations=CREATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, export_clustering_csv, annotations=CREATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, delete_clustering, annotations=DESTRUCTIVE_ANNOTATIONS, mutating=True)
    register_tool(mcp, list_analysis_clusterings, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, get_clustering_analysis_schema, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, get_clustering_analysis_rows, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, compute_clustering_pivot, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
