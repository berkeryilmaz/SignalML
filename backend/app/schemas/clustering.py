from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field


class FeatureExtractionRequest(BaseModel):
    model_id: str
    dataset_id: str
    layer_name: str
    sample_limit: Optional[int] = None  # None = full dataset
    batch_size: int = Field(default=32, ge=1)


class ClusteringRequest(BaseModel):
    model_config = {"extra": "allow"}

    source_type: str  # "dataset", "features", "processed"
    source_id: str
    algorithm: str = Field(default="kmeans")  # "kmeans", "dbscan", "hdbscan", "optics", "idec"
    
    # KMeans / General Clustering parameters
    n_clusters: int = Field(default=3, ge=2)
    init: str = Field(default="k-means++")
    n_init: int = Field(default=10, ge=1)
    
    # DBSCAN / Density parameters
    eps: float = Field(default=0.5, gt=0.0)
    min_samples: Optional[int] = Field(default=5, ge=1)
    metric: str = Field(default="euclidean")
    
    # HDBSCAN parameters
    min_cluster_size: int = Field(default=5, ge=2)
    cluster_selection_epsilon: float = Field(default=0.0, ge=0.0)
    cluster_selection_method: str = Field(default="eom")
    
    # OPTICS parameters
    max_eps: Optional[float] = None
    xi: float = Field(default=0.05, gt=0.0, lt=1.0)

    # IDEC parameters
    model_id: Optional[str] = None
    epochs: int = Field(default=15, ge=0)
    pretrain_epochs: int = Field(default=5, ge=0)
    gamma: float = Field(default=0.1, ge=0.0)
    update_interval: int = Field(default=1, ge=1)
    
    # Preprocessing
    standardize: bool = Field(default=True)
    random_state: int = Field(default=42)
    
    # Dimensionality Reduction (PCA / t-SNE / UMAP)
    compute_pca: bool = Field(default=True)
    reduction_method: str = Field(default="pca")  # "pca", "tsne", "umap"
    tsne_perplexity: float = Field(default=30.0, ge=2.0, le=100.0)
    tsne_max_iter: int = Field(default=500, ge=250, le=2000)
    umap_n_neighbors: int = Field(default=15, ge=2, le=200)
    umap_min_dist: float = Field(default=0.1, ge=0.0, le=0.99)
    reduction_metric: str = Field(default="euclidean")
    
    # Ground Truth Control
    include_ground_truth: bool = Field(default=True)

    # Metrics Control
    exclude_noise_silhouette: bool = Field(default=True)


class ClusteringReprojectRequest(BaseModel):
    reduction_method: str = Field(default="pca")  # "pca", "tsne", "umap"
    tsne_perplexity: float = Field(default=30.0, ge=2.0, le=100.0)
    tsne_max_iter: int = Field(default=500, ge=250, le=2000)
    umap_n_neighbors: int = Field(default=15, ge=2, le=200)
    umap_min_dist: float = Field(default=0.1, ge=0.0, le=0.99)
    reduction_metric: str = Field(default="euclidean")
    random_state: Optional[int] = Field(default=None)


class SubClusteringRequest(BaseModel):
    model_config = {"extra": "allow"}

    parent_clusters: List[int] = Field(..., min_length=1)
    split_mode: str = Field(default="pooled")  # "pooled" or "separate"
    feature_space: str = Field(default="auto")  # "auto", "source", "parent_representation", "override"
    override_source_type: Optional[str] = Field(default=None)
    override_source_id: Optional[str] = Field(default=None)
    auto_merge: bool = Field(default=False)
    name: Optional[str] = Field(default=None)

    algorithm: str = Field(default="kmeans")  # "kmeans", "dbscan", "hdbscan", "optics", "idec"

    # KMeans / General Clustering parameters
    n_clusters: int = Field(default=3, ge=2)
    init: str = Field(default="k-means++")
    n_init: int = Field(default=10, ge=1)

    # DBSCAN / Density parameters
    eps: float = Field(default=0.5, gt=0.0)
    min_samples: Optional[int] = Field(default=5, ge=1)
    metric: str = Field(default="euclidean")

    # HDBSCAN parameters
    min_cluster_size: int = Field(default=5, ge=2)
    cluster_selection_epsilon: float = Field(default=0.0, ge=0.0)
    cluster_selection_method: str = Field(default="eom")

    # OPTICS parameters
    max_eps: Optional[float] = None
    xi: float = Field(default=0.05, gt=0.0, lt=1.0)

    # IDEC parameters
    model_id: Optional[str] = None
    epochs: int = Field(default=15, ge=0)
    pretrain_epochs: int = Field(default=5, ge=0)
    gamma: float = Field(default=0.1, ge=0.0)
    update_interval: int = Field(default=1, ge=1)

    # Preprocessing
    standardize: bool = Field(default=True)
    random_state: int = Field(default=42)

    # Dimensionality Reduction (PCA / t-SNE / UMAP)
    compute_pca: bool = Field(default=True)
    reduction_method: str = Field(default="pca")  # "pca", "tsne", "umap"
    tsne_perplexity: float = Field(default=30.0, ge=2.0, le=100.0)
    tsne_max_iter: int = Field(default=500, ge=250, le=2000)
    umap_n_neighbors: int = Field(default=15, ge=2, le=200)
    umap_min_dist: float = Field(default=0.1, ge=0.0, le=0.99)
    reduction_metric: str = Field(default="euclidean")

    # Ground Truth Control
    include_ground_truth: bool = Field(default=True)

    # Metrics Control
    exclude_noise_silhouette: bool = Field(default=True)


class MergeSubClustersRequest(BaseModel):
    child_clustering_ids: Optional[List[str]] = Field(default=None)
    recompute_projection: bool = Field(default=False)
    reduction_method: Optional[str] = Field(default=None)
    tsne_perplexity: float = Field(default=30.0, ge=2.0, le=100.0)
    tsne_max_iter: int = Field(default=500, ge=250, le=2000)
    umap_n_neighbors: int = Field(default=15, ge=2, le=200)
    umap_min_dist: float = Field(default=0.1, ge=0.0, le=0.99)
    reduction_metric: str = Field(default="euclidean")
    random_state: Optional[int] = Field(default=None)
    name: Optional[str] = Field(default=None)


class MergeClustersRequest(BaseModel):
    merge_groups: Optional[List[List[int]]] = Field(default=None)
    group_labels: Optional[List[Optional[str]]] = Field(default=None)
    min_cluster_size: Optional[int] = Field(default=None, ge=2)
    include_noise: bool = Field(default=False)
    strategy: str = Field(default="combine")  # "combine", "nearest", "noise"
    recompute_projection: bool = Field(default=False)
    reduction_method: Optional[str] = Field(default=None)
    tsne_perplexity: float = Field(default=30.0, ge=2.0, le=100.0)
    tsne_max_iter: int = Field(default=500, ge=250, le=2000)
    umap_n_neighbors: int = Field(default=15, ge=2, le=200)
    umap_min_dist: float = Field(default=0.1, ge=0.0, le=0.99)
    reduction_metric: str = Field(default="euclidean")
    random_state: Optional[int] = Field(default=None)
    name: Optional[str] = Field(default=None)
