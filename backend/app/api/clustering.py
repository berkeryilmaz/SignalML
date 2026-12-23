from typing import Dict, Any, List, Optional
import json
import numpy as np
from fastapi import APIRouter, HTTPException, Query, Response
from pydantic import BaseModel, Field
from app.core.config import CLUSTERS_DIR, resolve_storage_path
from app.core.responses import SafeJSONResponse, sanitize_for_json
from app.services.clustering_service import ClusteringService
from app.schemas.clustering import (
    ClusteringRequest,
    ClusteringReprojectRequest,
    SubClusteringRequest,
    MergeSubClustersRequest,
    MergeClustersRequest,
)
from app.core.database import get_db_connection
from app.core.security import SecurityError
from app.services.data_manager import DataManager

router = APIRouter(prefix="/api/clustering", tags=["Clustering & PCA"], default_response_class=SafeJSONResponse)


def _to_clustering_http_exception(exc: Exception, prefix: str = "") -> HTTPException:
    if isinstance(exc, HTTPException):
        return exc
    if isinstance(exc, FileNotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, ValueError):
        status = 404 if "not found" in str(exc).lower() else 400
        return HTTPException(status_code=status, detail=str(exc))
    if isinstance(exc, SecurityError):
        return HTTPException(status_code=400, detail=str(exc))
    msg = f"{prefix}: {exc}" if prefix else str(exc)
    return HTTPException(status_code=500, detail=msg)


DELETED_DATASET_LABEL = "(Deleted Dataset)"


def _extract_num_samples_from_npz(
    result_path: Optional[str],
    project_id: Optional[str] = None,
    clustering_id: Optional[str] = None,
) -> Optional[int]:
    """Reads the actual clustered sample count from a saved clustering .npz archive."""
    candidates = []
    if result_path:
        resolved = resolve_storage_path(result_path)
        if resolved is not None:
            candidates.append(resolved)
    if project_id and clustering_id:
        fallback = CLUSTERS_DIR / str(project_id) / f"{clustering_id}.npz"
        if fallback not in candidates:
            candidates.append(fallback)

    for path in candidates:
        if path and path.exists():
            try:
                with np.load(str(path), allow_pickle=False) as npz:
                    if "cluster_labels" in npz:
                        return int(len(npz["cluster_labels"]))
                    if "sample_ids" in npz:
                        return int(len(npz["sample_ids"]))
            except Exception:
                continue
    return None


def _coerce_non_negative_int(value: Any) -> Optional[int]:
    """Converts a value to a non-negative integer if possible, rejecting booleans and NaNs."""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = int(value)
        return num if num >= 0 else None
    except (TypeError, ValueError):
        return None


def _resolve_clustering_source_metadata(
    conn,
    source_type: Optional[str],
    source_id: Optional[str],
    result_path: Optional[str] = None,
    metrics: Optional[Dict[str, Any]] = None,
    project_id: Optional[str] = None,
    clustering_id: Optional[str] = None,
    existing_num_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Resolves dataset_id, dataset_name, source_name, and actual num_samples for a saved clustering run.
    Handles missing/deleted datasets or feature records gracefully.
    """
    st = (source_type or "").strip().lower()
    sid = str(source_id) if source_id else ""

    dataset_id = ClusteringService._resolve_dataset_id(st, sid)

    feat_row = None
    if st in ("features", "feature") and sid:
        try:
            feat_row = conn.execute(
                """
                SELECT f.layer_id, f.model_id, f.dataset_id, f.sample_count, f.feature_dim, m.name AS model_name
                FROM features f
                LEFT JOIN models m ON m.id = f.model_id
                WHERE f.id = ?
                """,
                (sid,),
            ).fetchone()
        except Exception:
            feat_row = None
        if not dataset_id and feat_row and feat_row["dataset_id"]:
            dataset_id = str(feat_row["dataset_id"])

    ds_row = None
    if dataset_id:
        try:
            ds_row = conn.execute(
                "SELECT name, row_count FROM datasets WHERE id = ?",
                (str(dataset_id),),
            ).fetchone()
        except Exception:
            ds_row = None

    if ds_row and ds_row["name"] and str(ds_row["name"]).strip():
        dataset_name = str(ds_row["name"]).strip()
    else:
        dataset_name = DELETED_DATASET_LABEL

    if st in ("features", "feature"):
        if feat_row:
            layer_id = str(feat_row["layer_id"]).strip() if feat_row["layer_id"] else ""
            model_name = str(feat_row["model_name"]).strip() if feat_row["model_name"] else ""
            if model_name and layer_id:
                feat_detail = f"{model_name} / {layer_id}"
            elif layer_id:
                feat_detail = f"Layer: {layer_id}"
            elif model_name:
                feat_detail = model_name
            else:
                feat_detail = sid[:8] if sid else "Unknown"
        else:
            feat_detail = "(Deleted Features)"
        source_name = f"{dataset_name} · Features: {feat_detail}"
    else:
        source_name = dataset_name

    # Resolve num_samples preferring actual clustered sample count from .npz or metrics
    num_samples = _coerce_non_negative_int(existing_num_samples)
    if num_samples is None:
        num_samples = _extract_num_samples_from_npz(
            result_path=result_path,
            project_id=project_id,
            clustering_id=clustering_id,
        )
    if num_samples is None and isinstance(metrics, dict):
        num_samples = _coerce_non_negative_int(
            metrics.get("num_samples") if metrics.get("num_samples") is not None else metrics.get("sample_count")
        )
    if num_samples is None and feat_row is not None:
        feat_count = _coerce_non_negative_int(feat_row["sample_count"])
        if feat_count is not None and feat_count > 0:
            num_samples = feat_count
    if num_samples is None and ds_row is not None:
        num_samples = _coerce_non_negative_int(ds_row["row_count"])

    return {
        "dataset_id": dataset_id,
        "dataset_name": dataset_name,
        "source_name": source_name,
        "num_samples": num_samples,
    }


@router.post("/run", response_class=SafeJSONResponse)
def run_clustering(payload: ClusteringRequest):
    """
    Executes K-Means, DBSCAN, HDBSCAN, OPTICS, or IDEC clustering along with 2D/3D dimensionality reduction (PCA, t-SNE, UMAP).
    Returns 2D/3D scatter plot coordinates, cluster distribution, soft probabilities, and evaluation metrics.
    """
    # Look up project_id from source
    with get_db_connection() as conn:
        if payload.source_type in ("dataset", "processed"):
            row = conn.execute("SELECT project_id FROM datasets WHERE id = ?", (payload.source_id,)).fetchone()
        else:
            row = conn.execute("SELECT project_id FROM features WHERE id = ?", (payload.source_id,)).fetchone()

        if not row:
            raise HTTPException(status_code=404, detail="Source dataset or features not found")
        project_id = row["project_id"]

    try:
        results = ClusteringService.run_clustering(
            project_id=project_id,
            source_type=payload.source_type,
            source_id=payload.source_id,
            algorithm=payload.algorithm,
            n_clusters=payload.n_clusters,
            init=payload.init,
            n_init=payload.n_init,
            eps=payload.eps,
            min_samples=payload.min_samples,
            metric=payload.metric,
            min_cluster_size=payload.min_cluster_size,
            cluster_selection_epsilon=payload.cluster_selection_epsilon,
            cluster_selection_method=payload.cluster_selection_method,
            max_eps=payload.max_eps,
            xi=payload.xi,
            standardize=payload.standardize,
            random_state=payload.random_state,
            compute_pca=payload.compute_pca,
            reduction_method=payload.reduction_method,
            tsne_perplexity=payload.tsne_perplexity,
            tsne_max_iter=payload.tsne_max_iter,
            umap_n_neighbors=payload.umap_n_neighbors,
            umap_min_dist=payload.umap_min_dist,
            reduction_metric=payload.reduction_metric,
            include_ground_truth=payload.include_ground_truth,
            exclude_noise_silhouette=payload.exclude_noise_silhouette,
            model_id=payload.model_id,
            epochs=payload.epochs,
            pretrain_epochs=payload.pretrain_epochs,
            gamma=payload.gamma,
            update_interval=payload.update_interval,
            params=payload.model_dump() if hasattr(payload, "model_dump") else payload.dict()
        )
        return results
    except HTTPException:
        raise
    except Exception as e:
        raise _to_clustering_http_exception(e, "Clustering execution failed")


@router.post("/{clustering_id}/subcluster", response_class=SafeJSONResponse)
def run_subclustering(clustering_id: str, payload: SubClusteringRequest):
    """
    Splits one or more clusters from an existing clustering run into sub-clusters.
    Supports single-cluster, pooled multi-cluster, separate batch-split, recursive depth,
    feature-space switching, and optional automatic full-dataset merging.
    """
    try:
        result = ClusteringService.run_subclustering(
            parent_clustering_id=clustering_id,
            parent_clusters=payload.parent_clusters,
            split_mode=payload.split_mode,
            feature_space=payload.feature_space,
            override_source_type=payload.override_source_type,
            override_source_id=payload.override_source_id,
            auto_merge=payload.auto_merge,
            name=payload.name,
            algorithm=payload.algorithm,
            n_clusters=payload.n_clusters,
            init=payload.init,
            n_init=payload.n_init,
            eps=payload.eps,
            min_samples=payload.min_samples,
            metric=payload.metric,
            min_cluster_size=payload.min_cluster_size,
            cluster_selection_epsilon=payload.cluster_selection_epsilon,
            cluster_selection_method=payload.cluster_selection_method,
            max_eps=payload.max_eps,
            xi=payload.xi,
            standardize=payload.standardize,
            random_state=payload.random_state,
            compute_pca=payload.compute_pca,
            reduction_method=payload.reduction_method,
            tsne_perplexity=payload.tsne_perplexity,
            tsne_max_iter=payload.tsne_max_iter,
            umap_n_neighbors=payload.umap_n_neighbors,
            umap_min_dist=payload.umap_min_dist,
            reduction_metric=payload.reduction_metric,
            include_ground_truth=payload.include_ground_truth,
            exclude_noise_silhouette=payload.exclude_noise_silhouette,
            model_id=payload.model_id,
            epochs=payload.epochs,
            pretrain_epochs=payload.pretrain_epochs,
            gamma=payload.gamma,
            update_interval=payload.update_interval,
        )
        with get_db_connection() as conn:
            meta = _resolve_clustering_source_metadata(
                conn=conn,
                source_type=result.get("source_type"),
                source_id=result.get("source_id"),
                metrics=result.get("metrics"),
                project_id=result.get("project_id"),
                clustering_id=result.get("clustering_id"),
                existing_num_samples=result.get("num_samples"),
            )
        result["dataset_id"] = meta["dataset_id"]
        result["dataset_name"] = meta["dataset_name"]
        result["source_name"] = meta["source_name"]
        result["num_samples"] = meta["num_samples"]
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise _to_clustering_http_exception(e, "Sub-clustering execution failed")


@router.get("/{clustering_id}/tree", response_class=SafeJSONResponse)
def get_clustering_tree(clustering_id: str):
    """Returns the parent/child sub-clustering hierarchy tree, ancestor breadcrumbs, and merged runs."""
    try:
        return ClusteringService.get_clustering_tree(clustering_id)
    except HTTPException:
        raise
    except Exception as e:
        raise _to_clustering_http_exception(e)


@router.post("/{clustering_id}/merge_subclusters", response_class=SafeJSONResponse)
def merge_subclusters(clustering_id: str, payload: MergeSubClustersRequest):
    """
    Merges selected (or latest non-overlapping) child/descendant sub-clustering runs back into
    this clustering run's full sample set, creating a persistent hierarchical merged clustering run.
    """
    try:
        result = ClusteringService.merge_subclusters(
            base_clustering_id=clustering_id,
            child_clustering_ids=payload.child_clustering_ids,
            recompute_projection=payload.recompute_projection,
            reduction_method=payload.reduction_method,
            tsne_perplexity=payload.tsne_perplexity,
            tsne_max_iter=payload.tsne_max_iter,
            umap_n_neighbors=payload.umap_n_neighbors,
            umap_min_dist=payload.umap_min_dist,
            reduction_metric=payload.reduction_metric,
            random_state=payload.random_state,
            name=payload.name,
        )
        with get_db_connection() as conn:
            meta = _resolve_clustering_source_metadata(
                conn=conn,
                source_type=result.get("source_type"),
                source_id=result.get("source_id"),
                metrics=result.get("metrics"),
                project_id=result.get("project_id"),
                clustering_id=result.get("clustering_id"),
                existing_num_samples=result.get("num_samples"),
            )
        result["dataset_id"] = meta["dataset_id"]
        result["dataset_name"] = meta["dataset_name"]
        result["source_name"] = meta["source_name"]
        result["num_samples"] = meta["num_samples"]
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise _to_clustering_http_exception(e, "Merging sub-clusters failed")


@router.post("/{clustering_id}/merge_clusters", response_class=SafeJSONResponse)
def merge_clusters(clustering_id: str, payload: MergeClustersRequest):
    """
    Merges selected cluster groups (or automatically merges micro-clusters with count < min_cluster_size)
    into a new persistent clustering run with recomputed evaluation metrics and preserved lineage.
    Supports strategy='combine', 'nearest', or 'noise'.
    """
    try:
        result = ClusteringService.merge_clusters(
            base_clustering_id=clustering_id,
            merge_groups=payload.merge_groups,
            group_labels=payload.group_labels,
            min_cluster_size=payload.min_cluster_size,
            include_noise=payload.include_noise,
            strategy=payload.strategy,
            recompute_projection=payload.recompute_projection,
            reduction_method=payload.reduction_method,
            tsne_perplexity=payload.tsne_perplexity,
            tsne_max_iter=payload.tsne_max_iter,
            umap_n_neighbors=payload.umap_n_neighbors,
            umap_min_dist=payload.umap_min_dist,
            reduction_metric=payload.reduction_metric,
            random_state=payload.random_state,
            name=payload.name,
        )
        with get_db_connection() as conn:
            meta = _resolve_clustering_source_metadata(
                conn=conn,
                source_type=result.get("source_type"),
                source_id=result.get("source_id"),
                metrics=result.get("metrics"),
                project_id=result.get("project_id"),
                clustering_id=result.get("clustering_id"),
                existing_num_samples=result.get("num_samples"),
            )
        result["dataset_id"] = meta["dataset_id"]
        result["dataset_name"] = meta["dataset_name"]
        result["source_name"] = meta["source_name"]
        result["num_samples"] = meta["num_samples"]
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise _to_clustering_http_exception(e, "Merging clusters failed")


@router.post("/{clustering_id}/reproject", response_class=SafeJSONResponse)
def reproject_clustering(clustering_id: str, payload: ClusteringReprojectRequest):
    """
    Re-computes 2D/3D dimensionality reduction (PCA, t-SNE, UMAP) for an existing clustering run
    without re-running clustering. Cluster labels, probabilities, confidence, uncertainty, and metrics
    remain 100% identical.
    """
    try:
        return ClusteringService.reproject_clustering(
            clustering_id=clustering_id,
            reduction_method=payload.reduction_method,
            tsne_perplexity=payload.tsne_perplexity,
            tsne_max_iter=payload.tsne_max_iter,
            umap_n_neighbors=payload.umap_n_neighbors,
            umap_min_dist=payload.umap_min_dist,
            reduction_metric=payload.reduction_metric,
            random_state=payload.random_state,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise _to_clustering_http_exception(e, "Re-projection failed")


@router.post("/{clustering_id}/recompute_metrics", response_class=SafeJSONResponse)
def recompute_clustering_metrics(
    clustering_id: str,
    exclude_noise_silhouette: Optional[bool] = None,
):
    """
    Recomputes density-based, partition, silhouette, and external quality metrics for an
    existing saved clustering run and updates metrics_json without altering labels or projections.
    """
    try:
        return ClusteringService.recompute_clustering_metrics(
            clustering_id=clustering_id,
            exclude_noise_silhouette=exclude_noise_silhouette,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise _to_clustering_http_exception(e, "Recomputing clustering metrics failed")


@router.post("/recompute_all/{project_id}", response_class=SafeJSONResponse)
def recompute_project_clustering_metrics(
    project_id: str,
    only_missing: bool = True,
):
    """
    Batch-recomputes quality metrics for saved clustering runs in a project.
    When only_missing=true (default), skips runs that already include the new metric keys.
    """
    try:
        return ClusteringService.recompute_project_clustering_metrics(
            project_id=project_id,
            only_missing=only_missing,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise _to_clustering_http_exception(e, "Batch recomputing clustering metrics failed")


@router.get("/detail/{clustering_id}", response_class=SafeJSONResponse)
def get_clustering_detail(clustering_id: str):
    """Reloads a saved clustering run from DB and .npz."""
    try:
        detail = ClusteringService.get_clustering_detail(clustering_id)
        with get_db_connection() as conn:
            meta = _resolve_clustering_source_metadata(
                conn=conn,
                source_type=detail.get("source_type"),
                source_id=detail.get("source_id"),
                metrics=detail.get("metrics"),
                project_id=detail.get("project_id"),
                clustering_id=clustering_id,
                existing_num_samples=detail.get("num_samples"),
            )
        detail["dataset_id"] = meta["dataset_id"]
        detail["dataset_name"] = meta["dataset_name"]
        detail["source_name"] = meta["source_name"]
        detail["num_samples"] = meta["num_samples"]
        return detail
    except HTTPException:
        raise
    except Exception as e:
        raise _to_clustering_http_exception(e)


@router.get("/{clustering_id}/export_csv")
def export_clustering_csv(
    clustering_id: str,
    include_ground_truth: bool = Query(default=True),
    include_probabilities: bool = Query(default=True),
    include_pca: bool = Query(default=True),
    extra_cols: Optional[str] = Query(default=None, description="Comma-separated list of extra columns from the main table to include in CSV")
):
    """
    Exports a CSV file with input_id,[extra_cols...],cluster_label,confidence,uncertainty,prob_cluster_0,...,pca_x,pca_y,pca_z,ground_truth
    """
    try:
        extra_columns = [c.strip() for c in extra_cols.split(",") if c.strip()] if extra_cols else None
        csv_content = ClusteringService.export_clustering_csv(
            clustering_id=clustering_id,
            include_ground_truth=include_ground_truth,
            include_probabilities=include_probabilities,
            include_pca=include_pca,
            extra_columns=extra_columns
        )
        return Response(
            content=csv_content,
            media_type="text/csv",
            headers={
                "Content-Disposition": f"attachment; filename=clustering_{clustering_id}.csv"
            }
        )
    except HTTPException:
        raise
    except Exception as e:
        raise _to_clustering_http_exception(e)


@router.delete("/{clustering_id}", response_class=SafeJSONResponse)
def delete_clustering(clustering_id: str):
    """Deletes the clustering record from DB and its .npz file from disk."""
    try:
        ClusteringService.delete_clustering(clustering_id)
        return {"status": "success", "deleted_id": clustering_id}
    except HTTPException:
        raise
    except Exception as e:
        raise _to_clustering_http_exception(e)


@router.get("/list/{project_id}", response_class=SafeJSONResponse)
def list_clusterings(project_id: str):
    """Lists saved clustering runs for a project."""
    with get_db_connection() as conn:
        rows = conn.execute("SELECT * FROM clusterings WHERE project_id = ? ORDER BY created_at DESC", (project_id,)).fetchall()
        row_dicts = [dict(r) for r in rows]

        children_count_map: Dict[str, int] = {}
        subcluster_children_count_map: Dict[str, int] = {}
        for rd in row_dicts:
            pid = rd.get("parent_clustering_id")
            if pid:
                pid_s = str(pid)
                children_count_map[pid_s] = children_count_map.get(pid_s, 0) + 1
                if str(rd.get("run_kind") or "standard").lower() == "subcluster":
                    subcluster_children_count_map[pid_s] = subcluster_children_count_map.get(pid_s, 0) + 1

        out = []
        for d in row_dicts:
            try:
                d["params"] = sanitize_for_json(json.loads(d.get("params_json", "{}")))
            except Exception:
                d["params"] = {}
            try:
                d["metrics"] = sanitize_for_json(json.loads(d.get("metrics_json", "{}")))
            except Exception:
                d["metrics"] = {}
            meta = _resolve_clustering_source_metadata(
                conn=conn,
                source_type=d.get("source_type"),
                source_id=d.get("source_id"),
                result_path=d.get("result_path"),
                metrics=d.get("metrics"),
                project_id=d.get("project_id"),
                clustering_id=d.get("id"),
            )
            ds_id = meta["dataset_id"]
            d["dataset_id"] = ds_id
            d["dataset_name"] = meta["dataset_name"]
            d["source_name"] = meta["source_name"]
            d["num_samples"] = meta["num_samples"]
            d["available_extra_columns"] = DataManager.get_available_extra_columns(ds_id) if ds_id else []

            lin_meta = ClusteringService._parse_lineage_metadata(d, None, d["params"])
            if lin_meta["run_kind"] != "standard":
                try:
                    npz_path = ClusteringService._extract_npz_path(d, str(d["id"]))
                    with np.load(str(npz_path), allow_pickle=False) as npz:
                        lin_meta = ClusteringService._parse_lineage_metadata(d, npz, d["params"])
                except Exception:
                    pass
            cid_str = str(d["id"])
            d["run_kind"] = lin_meta["run_kind"]
            d["parent_clustering_id"] = lin_meta["parent_clustering_id"]
            d["root_clustering_id"] = lin_meta["root_clustering_id"]
            d["parent_clusters"] = lin_meta["parent_clusters"]
            d["hierarchy_depth"] = lin_meta["hierarchy_depth"]
            d["label_prefix"] = lin_meta["label_prefix"]
            d["cluster_label_map"] = lin_meta["cluster_label_map"]
            d["children_count"] = children_count_map.get(cid_str, 0)
            d["subcluster_children_count"] = subcluster_children_count_map.get(cid_str, 0)
            out.append(d)
        return out


class ClusterWaveformQueryRequest(BaseModel):
    cluster_labels: Optional[List[int]] = Field(default=None)
    mode: str = Field(default="overlay")
    filters: Optional[Dict[str, List[Any]]] = Field(default=None)
    exclude_filters: Optional[Dict[str, List[Any]]] = Field(default=None)
    max_waveforms: int = Field(default=100, ge=0, le=500)
    max_points: int = Field(default=1000, ge=0, le=50000)
    smooth_method: str = Field(default="none")
    smooth_window: int = Field(default=11, ge=3, le=501)
    smooth_polyorder: int = Field(default=3, ge=1, le=7)
    signal_source: str = Field(default="active")
    target_dataset_id: Optional[str] = Field(default=None)
    stat_types: Optional[List[str]] = Field(default=None)


class ClusterWaveformExportRequest(BaseModel):
    cluster_labels: Optional[List[int]] = Field(default=None)
    mode: str = Field(default="overlay")
    filters: Optional[Dict[str, List[Any]]] = Field(default=None)
    exclude_filters: Optional[Dict[str, List[Any]]] = Field(default=None)
    max_points: int = Field(default=1000, ge=0, le=50000)
    smooth_method: str = Field(default="none")
    smooth_window: int = Field(default=11, ge=3, le=501)
    smooth_polyorder: int = Field(default=3, ge=1, le=7)
    signal_source: str = Field(default="active")
    target_dataset_id: Optional[str] = Field(default=None)
    stat_types: Optional[List[str]] = Field(default=None)


@router.get("/group_waveforms/{clustering_id}/{cluster_label}", response_model=Dict[str, Any], response_class=SafeJSONResponse)
def get_cluster_group_waveforms(
    clustering_id: str,
    cluster_label: int,
    max_waveforms: int = Query(default=100, ge=1, le=500),
    max_points: int = Query(default=1000, ge=50, le=5000)
):
    """
    Returns individual waveforms (for faded rendering) and mean/std summary (for prominent rendering)
    for a specific cluster group.
    """
    try:
        return ClusteringService.get_cluster_group_waveforms(
            clustering_id=clustering_id,
            cluster_label=cluster_label,
            max_waveforms=max_waveforms,
            max_points=max_points
        )
    except HTTPException:
        raise
    except Exception as e:
        raise _to_clustering_http_exception(e)


@router.post("/group_waveforms/{clustering_id}/query", response_model=Dict[str, Any], response_class=SafeJSONResponse)
def query_cluster_group_waveforms(clustering_id: str, payload: ClusterWaveformQueryRequest):
    """
    Queries filtered & multi-cluster waveforms in 'overlay' or 'pooled' mode
    with optional server-side smoothing and metadata filter counts.
    """
    try:
        return ClusteringService.get_filtered_cluster_waveforms(
            clustering_id=clustering_id,
            cluster_labels=payload.cluster_labels,
            mode=payload.mode,
            filters=payload.filters,
            exclude_filters=payload.exclude_filters,
            max_waveforms=payload.max_waveforms,
            max_points=payload.max_points,
            smooth_method=payload.smooth_method,
            smooth_window=payload.smooth_window,
            smooth_polyorder=payload.smooth_polyorder,
            signal_source=payload.signal_source,
            target_dataset_id=payload.target_dataset_id,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise _to_clustering_http_exception(e)


@router.post("/group_waveforms/{clustering_id}/export_csv")
def export_cluster_group_waveforms_csv(clustering_id: str, payload: ClusterWaveformExportRequest):
    """
    Exports pulse shape waveform summary statistics (raw and optional smoothed mean/std/min/max)
    for filtered & multi-cluster selections as CSV.
    """
    try:
        csv_content = ClusteringService.export_cluster_waveforms_csv(
            clustering_id=clustering_id,
            cluster_labels=payload.cluster_labels,
            mode=payload.mode,
            filters=payload.filters,
            exclude_filters=payload.exclude_filters,
            max_points=payload.max_points,
            smooth_method=payload.smooth_method,
            smooth_window=payload.smooth_window,
            smooth_polyorder=payload.smooth_polyorder,
            signal_source=payload.signal_source,
            target_dataset_id=payload.target_dataset_id,
            stat_types=payload.stat_types,
        )
        mode_slug = "pooled" if str(payload.mode or "overlay").strip().lower() == "pooled" else "overlay"
        return Response(
            content=csv_content,
            media_type="text/csv",
            headers={
                "Content-Disposition": f'attachment; filename="pulse_shape_{clustering_id[:8]}_{mode_slug}.csv"'
            },
        )
    except HTTPException:
        raise
    except Exception as e:
        raise _to_clustering_http_exception(e)
