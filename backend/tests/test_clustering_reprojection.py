import io
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.core.config import DATASETS_DIR, MODELS_DIR
from app.core.database import ensure_default_project, get_db_connection, init_database
from app.main import app
from app.services.clustering_service import ClusteringService
from app.services.data_manager import DataManager
from app.services.keras_model_builder import ClusteringLayer


@pytest.fixture(autouse=True)
def setup_db():
    init_database()
    ensure_default_project()


def assert_no_nans_or_infs(data, path="root"):
    json_str = json.dumps(data, allow_nan=False)
    assert json_str is not None
    if isinstance(data, float):
        assert not np.isnan(data), f"Found NaN at {path}"
        assert not np.isinf(data), f"Found Inf at {path}"
    elif isinstance(data, dict):
        for k, v in data.items():
            assert_no_nans_or_infs(v, f"{path}.{k}")
    elif isinstance(data, (list, tuple)):
        for i, v in enumerate(data):
            assert_no_nans_or_infs(v, f"{path}[{i}]")


def _extract_invariant_point_fields(points):
    return [
        (
            p["sample_id"],
            p["input_id"],
            p["cluster"],
            p["confidence"],
            p["uncertainty"],
            p["probabilities"],
            p.get("ground_truth"),
        )
        for p in points
    ]


def _extract_coords(points):
    return [
        (p["x_2d"], p["y_2d"], p["x_3d"], p["y_3d"], p["z_3d"])
        for p in points
    ]


def _get_result_path(clustering_id: str) -> Path:
    with get_db_connection() as conn:
        row = conn.execute(
            "SELECT result_path FROM clusterings WHERE id = ?", (clustering_id,)
        ).fetchone()
    assert row is not None
    return Path(row["result_path"])


def _load_npz_dict(npz_path: Path):
    with np.load(str(npz_path), allow_pickle=False) as npz:
        return {k: npz[k].copy() for k in npz.files}


def _create_labeled_dataset(proj_id: str, n_per_cluster: int = 15, n_features: int = 10, seed: int = 42):
    rng = np.random.default_rng(seed)
    c0 = rng.normal(loc=-4.0, scale=0.45, size=(n_per_cluster, n_features))
    c1 = rng.normal(loc=0.0, scale=0.45, size=(n_per_cluster, n_features))
    c2 = rng.normal(loc=4.0, scale=0.45, size=(n_per_cluster, n_features))
    X = np.vstack([c0, c1, c2]).astype(np.float32)
    gt = np.array([0] * n_per_cluster + [1] * n_per_cluster + [2] * n_per_cluster, dtype=np.int32)
    sids = [f"sig_{i:03d}" for i in range(len(X))]

    ds_dir = DATASETS_DIR / proj_id
    ds_dir.mkdir(parents=True, exist_ok=True)
    ds_id = str(uuid.uuid4())
    ds_path = ds_dir / f"{ds_id}.npz"
    np.savez_compressed(str(ds_path), data=X, labels=gt, sample_ids=np.array(sids, dtype=str))

    now = datetime.now(timezone.utc).isoformat()
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO datasets (id, project_id, name, file_path, file_format, row_count, col_count, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (ds_id, proj_id, "Reproj Test Dataset", str(ds_path), "npz", len(X), n_features, now),
        )
        conn.commit()
    return ds_id, X


def _create_idec_model(proj_id: str, input_dim: int = 16, latent_dim: int = 6, n_clusters: int = 3):
    inp = keras.layers.Input(shape=(input_dim,), name="signal_input")
    h1 = keras.layers.Dense(12, activation="relu", name="enc_dense")(inp)
    latent = keras.layers.Dense(latent_dim, activation="relu", name="latent_space")(h1)
    clust_out = ClusteringLayer(n_clusters=n_clusters, name="clustering")(latent)
    recon_out = keras.layers.Dense(input_dim, activation="linear", name="decoder_out")(latent)
    model = keras.Model(inputs=inp, outputs=[clust_out, recon_out])
    model.compile(optimizer="adam", loss=["kld", "mse"])

    models_dir = MODELS_DIR / proj_id
    models_dir.mkdir(parents=True, exist_ok=True)
    model_id = str(uuid.uuid4())
    weights_path = models_dir / f"{model_id}.keras"
    model.save(str(weights_path))

    now = datetime.now(timezone.utc).isoformat()
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO models (id, project_id, name, task_type, graph_json, weights_path, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (model_id, proj_id, "Reproj IDEC Model", "idec_clustering", "{}", str(weights_path), now, now),
        )
        conn.commit()
    return model_id


def test_kmeans_reproject_pca_tsne_umap_preserves_clusters_and_persists():
    """
    PCA -> t-SNE -> UMAP -> PCA reprojection on K-Means must preserve exact
    cluster_labels, probabilities, confidence, uncertainty, metrics, and
    cluster_distribution while refreshing projection coordinates and persisting
    across get_clustering_detail reloads.
    """
    proj = ensure_default_project()
    proj_id = proj["id"]
    ds_id, _ = _create_labeled_dataset(proj_id, n_per_cluster=12, n_features=10, seed=42)

    orig = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="dataset",
        source_id=ds_id,
        algorithm="kmeans",
        n_clusters=3,
        standardize=True,
        random_state=42,
        compute_pca=True,
        reduction_method="pca",
        include_ground_truth=True,
    )
    assert_no_nans_or_infs(orig)
    cid = orig["clustering_id"]
    npz_path = _get_result_path(cid)
    orig_npz = _load_npz_dict(npz_path)

    # Requirement 1: proj_input_matrix saved in .npz with exact shape
    assert "proj_input_matrix" in orig_npz
    assert orig_npz["proj_input_matrix"].shape == (36, 10)

    orig_invariants = _extract_invariant_point_fields(orig["points"])
    orig_pca_coords = _extract_coords(orig["points"])
    orig_metrics = orig["metrics"]
    orig_dist = orig["cluster_distribution"]
    orig_var_2d = orig["explained_variance_2d"]
    orig_var_3d = orig["explained_variance_3d"]

    # 1. Reproject PCA -> t-SNE
    tsne_res = ClusteringService.reproject_clustering(
        clustering_id=cid,
        reduction_method="tsne",
        tsne_perplexity=8.0,
        tsne_max_iter=300,
        reduction_metric="euclidean",
    )
    assert_no_nans_or_infs(tsne_res)
    assert tsne_res["reduction_method"] == "tsne"
    assert tsne_res["reduction_info"]["method"] == "tsne"
    assert tsne_res["reduction_info"]["perplexity"] == 8.0
    assert tsne_res["reduction_info"]["max_iter"] == 300
    assert tsne_res["reduction_info"]["kl_divergence_2d"] is not None
    assert tsne_res["explained_variance_2d"] == [0.0, 0.0]
    assert tsne_res["explained_variance_3d"] == [0.0, 0.0, 0.0]

    # Exact preservation of clustering outputs
    assert tsne_res["metrics"] == orig_metrics
    assert tsne_res["cluster_distribution"] == orig_dist
    assert _extract_invariant_point_fields(tsne_res["points"]) == orig_invariants

    # Projection coordinates updated & non-collapsed
    tsne_coords = _extract_coords(tsne_res["points"])
    assert tsne_coords != orig_pca_coords
    assert len({(c[0], c[1]) for c in tsne_coords}) > 1

    # Persisted in .npz (all clustering arrays bit-for-bit identical)
    tsne_npz = _load_npz_dict(npz_path)
    for arr_key in (
        "cluster_labels",
        "distribution",
        "probabilities",
        "confidence",
        "uncertainty",
        "cluster_ids",
        "sample_ids",
        "ground_truth",
        "proj_input_matrix",
    ):
        assert np.array_equal(tsne_npz[arr_key], orig_npz[arr_key]), f".npz array {arr_key} changed!"

    # Persisted across get_clustering_detail reload
    tsne_detail = ClusteringService.get_clustering_detail(cid)
    assert_no_nans_or_infs(tsne_detail)
    assert tsne_detail["reduction_method"] == "tsne"
    assert tsne_detail["params"]["reduction_method"] == "tsne"
    assert tsne_detail["params"]["tsne_perplexity"] == 8.0
    assert tsne_detail["params"]["tsne_max_iter"] == 300
    assert tsne_detail["metrics"] == orig_metrics
    assert tsne_detail["cluster_distribution"] == orig_dist
    assert _extract_invariant_point_fields(tsne_detail["points"]) == orig_invariants
    assert _extract_coords(tsne_detail["points"]) == tsne_coords

    # CSV export reflects updated projection columns & unchanged labels
    csv_tsne = ClusteringService.export_clustering_csv(cid, include_ground_truth=False)
    df_tsne = pd.read_csv(io.StringIO(csv_tsne))
    assert {"tsne_x", "tsne_y", "tsne_z"}.issubset(set(df_tsne.columns))
    assert df_tsne["cluster_label"].tolist() == orig_npz["cluster_labels"].tolist()

    # 2. Reproject t-SNE -> UMAP
    umap_res = ClusteringService.reproject_clustering(
        clustering_id=cid,
        reduction_method="umap",
        umap_n_neighbors=10,
        umap_min_dist=0.15,
        reduction_metric="cosine",
    )
    assert_no_nans_or_infs(umap_res)
    assert umap_res["reduction_method"] == "umap"
    assert umap_res["reduction_info"]["method"] == "umap"
    assert umap_res["reduction_info"]["n_neighbors"] == 10
    assert umap_res["reduction_info"]["min_dist"] == 0.15
    assert umap_res["reduction_info"]["metric"] == "cosine"
    assert umap_res["metrics"] == orig_metrics
    assert umap_res["cluster_distribution"] == orig_dist
    assert _extract_invariant_point_fields(umap_res["points"]) == orig_invariants

    umap_coords = _extract_coords(umap_res["points"])
    assert umap_coords != tsne_coords
    assert umap_coords != orig_pca_coords
    assert len({(c[0], c[1]) for c in umap_coords}) > 1

    umap_detail = ClusteringService.get_clustering_detail(cid)
    assert umap_detail["reduction_method"] == "umap"
    assert umap_detail["params"]["reduction_method"] == "umap"
    assert umap_detail["params"]["umap_n_neighbors"] == 10
    assert umap_detail["params"]["umap_min_dist"] == 0.15
    assert umap_detail["params"]["reduction_metric"] == "cosine"
    assert "tsne_perplexity" not in umap_detail["params"]
    assert _extract_coords(umap_detail["points"]) == umap_coords

    # 3. Reproject UMAP -> PCA (must deterministically match original PCA run)
    pca_back = ClusteringService.reproject_clustering(
        clustering_id=cid,
        reduction_method="pca",
    )
    assert_no_nans_or_infs(pca_back)
    assert pca_back["reduction_method"] == "pca"
    assert pca_back["explained_variance_2d"] == orig_var_2d
    assert pca_back["explained_variance_3d"] == orig_var_3d
    assert pca_back["metrics"] == orig_metrics
    assert pca_back["cluster_distribution"] == orig_dist
    assert _extract_invariant_point_fields(pca_back["points"]) == orig_invariants
    assert _extract_coords(pca_back["points"]) == orig_pca_coords


def test_idec_reproject_preserves_latent_space_and_clusters():
    """
    IDEC clustering persists bottleneck latent matrix Z as proj_input_matrix.
    Re-projecting PCA -> t-SNE -> UMAP -> PCA operates on latent Z (not raw X)
    and preserves exact cluster assignments, soft probabilities, confidence,
    uncertainty, and IDEC metrics without re-running the neural network.
    """
    proj = ensure_default_project()
    proj_id = proj["id"]
    input_dim = 16
    latent_dim = 6
    n_clusters = 3

    ds_id, _ = _create_labeled_dataset(proj_id, n_per_cluster=10, n_features=input_dim, seed=11)
    model_id = _create_idec_model(proj_id, input_dim=input_dim, latent_dim=latent_dim, n_clusters=n_clusters)

    orig = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="dataset",
        source_id=ds_id,
        algorithm="idec",
        model_id=model_id,
        n_clusters=n_clusters,
        epochs=2,
        pretrain_epochs=1,
        random_state=7,
        reduction_method="pca",
    )
    assert_no_nans_or_infs(orig)
    cid = orig["clustering_id"]
    npz_path = _get_result_path(cid)
    orig_npz = _load_npz_dict(npz_path)

    # Latent space Z has shape (30, 6), NOT raw input shape (30, 16)
    assert "proj_input_matrix" in orig_npz
    assert orig_npz["proj_input_matrix"].shape == (30, latent_dim)

    orig_invariants = _extract_invariant_point_fields(orig["points"])
    orig_pca_coords = _extract_coords(orig["points"])
    orig_metrics = orig["metrics"]
    orig_dist = orig["cluster_distribution"]
    orig_var_2d = orig["explained_variance_2d"]
    orig_var_3d = orig["explained_variance_3d"]

    # Reproject IDEC to t-SNE
    res_tsne = ClusteringService.reproject_clustering(
        clustering_id=cid,
        reduction_method="tsne",
        tsne_perplexity=6.0,
        tsne_max_iter=260,
    )
    assert_no_nans_or_infs(res_tsne)
    assert res_tsne["reduction_method"] == "tsne"
    assert res_tsne["metrics"] == orig_metrics
    assert res_tsne["cluster_distribution"] == orig_dist
    assert _extract_invariant_point_fields(res_tsne["points"]) == orig_invariants
    assert _extract_coords(res_tsne["points"]) != orig_pca_coords

    # Reproject IDEC to UMAP
    res_umap = ClusteringService.reproject_clustering(
        clustering_id=cid,
        reduction_method="umap",
        umap_n_neighbors=8,
        umap_min_dist=0.1,
    )
    assert_no_nans_or_infs(res_umap)
    assert res_umap["reduction_method"] == "umap"
    assert res_umap["metrics"] == orig_metrics
    assert res_umap["cluster_distribution"] == orig_dist
    assert _extract_invariant_point_fields(res_umap["points"]) == orig_invariants

    # Reproject IDEC back to PCA -> matches exact latent-space PCA from original run
    res_pca = ClusteringService.reproject_clustering(
        clustering_id=cid,
        reduction_method="pca",
    )
    assert_no_nans_or_infs(res_pca)
    assert res_pca["explained_variance_2d"] == orig_var_2d
    assert res_pca["explained_variance_3d"] == orig_var_3d
    assert _extract_coords(res_pca["points"]) == orig_pca_coords
    assert _extract_invariant_point_fields(res_pca["points"]) == orig_invariants

    after_npz = _load_npz_dict(npz_path)
    for arr_key in (
        "cluster_labels",
        "probabilities",
        "confidence",
        "uncertainty",
        "proj_input_matrix",
    ):
        assert np.array_equal(after_npz[arr_key], orig_npz[arr_key])


@pytest.mark.parametrize("standardize", [True, False])
def test_legacy_non_idec_run_fallback_reconstructs_x_cluster(standardize):
    """
    Legacy non-IDEC runs lacking proj_input_matrix in .npz must reconstruct X_cluster
    from load_source_matrix + saved standardize parameter, verify sample count,
    reproject accurately, and preserve all cluster labels and metrics.
    """
    proj = ensure_default_project()
    proj_id = proj["id"]
    ds_id, _ = _create_labeled_dataset(proj_id, n_per_cluster=10, n_features=8, seed=99)

    orig = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="dataset",
        source_id=ds_id,
        algorithm="kmeans",
        n_clusters=3,
        standardize=standardize,
        random_state=13,
        reduction_method="pca",
    )
    cid = orig["clustering_id"]
    npz_path = _get_result_path(cid)
    orig_pca_coords = _extract_coords(orig["points"])
    orig_invariants = _extract_invariant_point_fields(orig["points"])
    orig_metrics = orig["metrics"]
    orig_dist = orig["cluster_distribution"]

    # Simulate legacy .npz without proj_input_matrix
    legacy_arrays = _load_npz_dict(npz_path)
    del legacy_arrays["proj_input_matrix"]
    np.savez_compressed(str(npz_path), **legacy_arrays)
    assert "proj_input_matrix" not in _load_npz_dict(npz_path)

    # Reproject to t-SNE using legacy fallback
    res_tsne = ClusteringService.reproject_clustering(
        clustering_id=cid,
        reduction_method="tsne",
        tsne_perplexity=6.0,
        tsne_max_iter=260,
    )
    assert_no_nans_or_infs(res_tsne)
    assert res_tsne["reduction_method"] == "tsne"
    assert res_tsne["metrics"] == orig_metrics
    assert res_tsne["cluster_distribution"] == orig_dist
    assert _extract_invariant_point_fields(res_tsne["points"]) == orig_invariants
    assert "proj_input_matrix" in _load_npz_dict(npz_path)

    # Reproject back to PCA -> proves reconstructed X_cluster matched original standardize setting
    res_pca = ClusteringService.reproject_clustering(
        clustering_id=cid,
        reduction_method="pca",
    )
    assert _extract_coords(res_pca["points"]) == orig_pca_coords


def test_legacy_non_idec_sample_count_mismatch_raises_value_error():
    """
    If a legacy non-IDEC run's source dataset sample count does not match
    len(cluster_labels), reproject_clustering must raise a clear ValueError.
    """
    proj = ensure_default_project()
    proj_id = proj["id"]
    ds_id, _ = _create_labeled_dataset(proj_id, n_per_cluster=8, n_features=6, seed=5)

    orig = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="dataset",
        source_id=ds_id,
        algorithm="kmeans",
        n_clusters=2,
        reduction_method="pca",
    )
    cid = orig["clustering_id"]
    npz_path = _get_result_path(cid)

    # Simulate legacy .npz with mismatched cluster_labels length
    corrupted = _load_npz_dict(npz_path)
    del corrupted["proj_input_matrix"]
    corrupted["cluster_labels"] = corrupted["cluster_labels"][:-3]
    np.savez_compressed(str(npz_path), **corrupted)

    with pytest.raises(ValueError, match="does not match saved cluster labels"):
        ClusteringService.reproject_clustering(cid, reduction_method="tsne")


def test_legacy_idec_run_without_proj_input_matrix_raises_clear_error():
    """
    Legacy IDEC runs lacking proj_input_matrix MUST raise a clear ValueError
    rather than silently projecting raw input space.
    """
    proj = ensure_default_project()
    proj_id = proj["id"]
    ds_id, _ = _create_labeled_dataset(proj_id, n_per_cluster=8, n_features=12, seed=21)
    model_id = _create_idec_model(proj_id, input_dim=12, latent_dim=4, n_clusters=3)

    orig = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="dataset",
        source_id=ds_id,
        algorithm="idec",
        model_id=model_id,
        n_clusters=3,
        epochs=1,
        pretrain_epochs=1,
        reduction_method="pca",
    )
    cid = orig["clustering_id"]
    npz_path = _get_result_path(cid)

    # Strip proj_input_matrix to simulate a legacy IDEC run
    legacy_arrays = _load_npz_dict(npz_path)
    del legacy_arrays["proj_input_matrix"]
    np.savez_compressed(str(npz_path), **legacy_arrays)

    with pytest.raises(ValueError, match="legacy IDEC.*latent"):
        ClusteringService.reproject_clustering(cid, reduction_method="tsne")

    # Also verify HTTP API returns 400 with clear detail message and preserves original run
    client = TestClient(app)
    resp = client.post(
        f"/api/clustering/{cid}/reproject",
        json={"reduction_method": "umap", "umap_n_neighbors": 8, "umap_min_dist": 0.1},
    )
    assert resp.status_code == 400
    detail_msg = resp.json()["detail"].lower()
    assert "legacy idec" in detail_msg and "latent" in detail_msg

    # Original detail remains intact on PCA
    detail = ClusteringService.get_clustering_detail(cid)
    assert detail["reduction_method"] == "pca"


def test_reproject_api_endpoint_determinism_and_frontend_controls():
    """
    Verifies POST /api/clustering/{clustering_id}/reproject end-to-end:
    - Reprojection via API preserves cluster labels, probabilities, and metrics.
    - Deterministic random_state yields repeatable coordinates.
    - Error handling for unknown method (400) and nonexistent run (404).
    - Frontend HTML exposes reprojection controls while leaving Saved Runs table intact.
    """
    client = TestClient(app)
    proj = ensure_default_project()
    proj_id = proj["id"]

    # Frontend HTML checks
    html_resp = client.get("/clustering")
    assert html_resp.status_code == 200
    html = html_resp.text
    for expected in (
        "reproject-btn",
        "reproject-status-hint",
        "reprojectCurrentRun",
        "/reproject",
        "saved-clusterings-table",
    ):
        assert expected in html, f"Expected '{expected}' in clustering.html"

    ds_id, _ = _create_labeled_dataset(proj_id, n_per_cluster=10, n_features=8, seed=77)

    run_resp = client.post(
        "/api/clustering/run",
        json={
            "source_type": "dataset",
            "source_id": ds_id,
            "algorithm": "kmeans",
            "n_clusters": 3,
            "random_state": 101,
            "reduction_method": "pca",
        },
    )
    assert run_resp.status_code == 200
    run_data = run_resp.json()
    cid = run_data["clustering_id"]
    orig_invariants = _extract_invariant_point_fields(run_data["points"])
    orig_metrics = run_data["metrics"]
    orig_dist = run_data["cluster_distribution"]

    # Reproject to t-SNE via API
    tsne_payload = {
        "reduction_method": "tsne",
        "tsne_perplexity": 7.0,
        "tsne_max_iter": 280,
        "reduction_metric": "euclidean",
    }
    r1 = client.post(f"/api/clustering/{cid}/reproject", json=tsne_payload)
    assert r1.status_code == 200
    d1 = r1.json()
    assert_no_nans_or_infs(d1)
    assert d1["reduction_method"] == "tsne"
    assert d1["metrics"] == orig_metrics
    assert d1["cluster_distribution"] == orig_dist
    assert _extract_invariant_point_fields(d1["points"]) == orig_invariants

    # Determinism check: repeating same reproject call produces exact same coords
    r2 = client.post(f"/api/clustering/{cid}/reproject", json=tsne_payload)
    assert r2.status_code == 200
    assert _extract_coords(r2.json()["points"]) == _extract_coords(d1["points"])

    # Reproject to UMAP via API with explicit random_state
    umap_resp = client.post(
        f"/api/clustering/{cid}/reproject",
        json={
            "reduction_method": "umap",
            "umap_n_neighbors": 9,
            "umap_min_dist": 0.2,
            "reduction_metric": "manhattan",
            "random_state": 123,
        },
    )
    assert umap_resp.status_code == 200
    umap_data = umap_resp.json()
    assert_no_nans_or_infs(umap_data)
    assert umap_data["reduction_method"] == "umap"
    assert umap_data["reduction_info"]["n_neighbors"] == 9
    assert umap_data["reduction_info"]["min_dist"] == 0.2
    assert umap_data["reduction_info"]["metric"] == "manhattan"
    assert umap_data["metrics"] == orig_metrics
    assert umap_data["cluster_distribution"] == orig_dist
    assert _extract_invariant_point_fields(umap_data["points"]) == orig_invariants

    # Reload detail via API
    det_resp = client.get(f"/api/clustering/detail/{cid}")
    assert det_resp.status_code == 200
    det_data = det_resp.json()
    assert det_data["reduction_method"] == "umap"
    assert _extract_coords(det_data["points"]) == _extract_coords(umap_data["points"])
    assert det_data["metrics"] == orig_metrics

    # Invalid method -> 400
    bad_method = client.post(
        f"/api/clustering/{cid}/reproject",
        json={"reduction_method": "isomap"},
    )
    assert bad_method.status_code == 400

    # Nonexistent clustering_id -> 404
    not_found = client.post(
        f"/api/clustering/missing-{uuid.uuid4().hex}/reproject",
        json={"reduction_method": "pca"},
    )
    assert not_found.status_code == 404
