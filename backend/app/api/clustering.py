from typing import Dict, Any, List, Optional
import json
from fastapi import APIRouter, HTTPException, Query, Response
from app.core.responses import SafeJSONResponse, sanitize_for_json
from app.services.clustering_service import ClusteringService
from app.schemas.clustering import ClusteringRequest, ClusteringReprojectRequest
from app.core.database import get_db_connection
from app.services.data_manager import DataManager

router = APIRouter(prefix="/api/clustering", tags=["Clustering & PCA"], default_response_class=SafeJSONResponse)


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
        raise HTTPException(status_code=400, detail=f"Clustering execution failed: {str(e)}")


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
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        status = 404 if "not found" in str(e).lower() else 400
        raise HTTPException(status_code=status, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Re-projection failed: {str(e)}")


@router.get("/detail/{clustering_id}", response_class=SafeJSONResponse)
def get_clustering_detail(clustering_id: str):
    """Reloads a saved clustering run from DB and .npz."""
    try:
        return ClusteringService.get_clustering_detail(clustering_id)
    except HTTPException:
        raise
    except (ValueError, FileNotFoundError) as e:
        status = 404 if "not found" in str(e).lower() else 400
        raise HTTPException(status_code=status, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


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
    except (ValueError, FileNotFoundError) as e:
        status = 404 if "not found" in str(e).lower() else 400
        raise HTTPException(status_code=status, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.delete("/{clustering_id}", response_class=SafeJSONResponse)
def delete_clustering(clustering_id: str):
    """Deletes the clustering record from DB and its .npz file from disk."""
    try:
        ClusteringService.delete_clustering(clustering_id)
        return {"status": "success", "deleted_id": clustering_id}
    except HTTPException:
        raise
    except (ValueError, FileNotFoundError) as e:
        status = 404 if "not found" in str(e).lower() else 400
        raise HTTPException(status_code=status, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/list/{project_id}", response_class=SafeJSONResponse)
def list_clusterings(project_id: str):
    """Lists saved clustering runs for a project."""
    with get_db_connection() as conn:
        rows = conn.execute("SELECT * FROM clusterings WHERE project_id = ? ORDER BY created_at DESC", (project_id,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["params"] = sanitize_for_json(json.loads(d.get("params_json", "{}")))
            except Exception:
                d["params"] = {}
            try:
                d["metrics"] = sanitize_for_json(json.loads(d.get("metrics_json", "{}")))
            except Exception:
                d["metrics"] = {}
            ds_id = ClusteringService._resolve_dataset_id(d.get("source_type"), d.get("source_id"))
            d["available_extra_columns"] = DataManager.get_available_extra_columns(ds_id) if ds_id else []
            out.append(d)
        return out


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
    except (ValueError, FileNotFoundError) as e:
        status = 404 if "not found" in str(e).lower() else 400
        raise HTTPException(status_code=status, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
