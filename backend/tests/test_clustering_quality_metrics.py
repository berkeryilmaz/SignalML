import asyncio
import json
import math
import uuid
from datetime import datetime, timezone
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

from app.core.config import CLUSTERS_DIR, DATASETS_DIR, MODELS_DIR
from app.core.database import ensure_default_project, get_db_connection, init_database
from app.main import app
from app.mcp.server import create_mcp_server
from app.services.clustering_metrics import (
    _stratified_subsample,
    compute_cdbw,
    compute_clustering_quality_metrics,
    compute_dbcv,
    compute_dunn_index,
    compute_inertia_wcss,
    compute_pbm_index,
    compute_s_dbw,
    compute_xie_beni_index,
)
from app.services.clustering_service import ClusteringService
from app.services.data_manager import DataManager
from app.services.workflow_model_ops import internal_cluster_metrics, run_clustering as wf_run_clustering


EXPECTED_BASE_METRIC_KEYS = {
    "silhouette_score",
    "silhouette_score_excl_noise",
    "silhouette_score_incl_noise",
    "adjusted_rand_index",
    "normalized_mutual_info",
    "davies_bouldin_index",
    "calinski_harabasz_score",
    "dbcv_score",
    "cdbw_score",
    "s_dbw_score",
    "noise_ratio",
    "dunn_index",
    "xie_beni_index",
    "pbm_index",
    "inertia_wcss",
    "mean_intra_distance",
}


@pytest.fixture(autouse=True)
def setup_db():
    init_database()
    ensure_default_project()


def assert_no_nans_or_infs(data: Any, path: str = "root") -> None:
    """Recursively ensure strict RFC 8259 JSON compliance and Python float/None types."""
    json.dumps(data, allow_nan=False)
    if isinstance(data, np.floating):
        raise AssertionError(f"NumPy floating scalar found at {path}: {type(data)}")
    if isinstance(data, np.integer):
        raise AssertionError(f"NumPy integer scalar found at {path}: {type(data)}")
    if isinstance(data, float):
        assert math.isfinite(data), f"Non-finite float at {path}: {data}"
    elif isinstance(data, dict):
        for k, v in data.items():
            assert_no_nans_or_infs(v, f"{path}.{k}")
    elif isinstance(data, (list, tuple)):
        for i, v in enumerate(data):
            assert_no_nans_or_infs(v, f"{path}[{i}]")


def _assert_metrics_contract(metrics: Dict[str, Any], expect_idec: bool = False) -> None:
    assert_no_nans_or_infs(metrics)
    assert EXPECTED_BASE_METRIC_KEYS.issubset(metrics.keys())
    keys_to_check = set(EXPECTED_BASE_METRIC_KEYS)
    if expect_idec:
        assert "mean_cluster_confidence" in metrics
        keys_to_check.add("mean_cluster_confidence")
    else:
        assert "mean_cluster_confidence" not in metrics
    for k in keys_to_check:
        v = metrics[k]
        if v is not None:
            assert type(v) is float, f"Expected pure Python float for {k}, got {type(v)}"
            assert math.isfinite(v)


def _register_array_dataset(proj_id: str, name: str, X: np.ndarray, labels=None, tmp_path=None):
    df = pd.DataFrame(X, columns=[f"f_{i}" for i in range(X.shape[1])])
    if labels is not None:
        df["label"] = labels
        csv_path = tmp_path / f"{uuid.uuid4().hex}.csv"
        df.to_csv(csv_path, index=False)
        return DataManager.register_dataset(proj_id, name, csv_path, has_header=True, label_col="label")
    csv_path = tmp_path / f"{uuid.uuid4().hex}.csv"
    df.to_csv(csv_path, header=False, index=False)
    return DataManager.register_dataset(proj_id, name, csv_path)


async def _call_mcp_tool(mcp_server, name: str, arguments: Dict[str, Any]) -> Any:
    res = await mcp_server.call_tool(name, arguments)
    if isinstance(res, tuple) and len(res) == 2:
        content_blocks, structured = res
        if isinstance(structured, dict) and "result" in structured and len(structured) == 1:
            return structured["result"]
        if structured is not None:
            return structured
        res = content_blocks
    if isinstance(res, list) and res and hasattr(res[0], "text"):
        return json.loads(res[0].text)
    return res


def test_well_separated_vs_overlapping_and_random_labels():
    X_sep, y_sep = make_blobs(
        n_samples=180,
        centers=[(-8, -8), (0, 8), (8, -8)],
        cluster_std=0.6,
        random_state=42,
    )
    rng = np.random.default_rng(42)
    y_rand = rng.integers(0, 3, size=len(X_sep))

    X_ovl, y_ovl = make_blobs(
        n_samples=180,
        centers=[(-1.0, 0.0), (0.0, 0.5), (1.0, 0.0)],
        cluster_std=1.5,
        random_state=42,
    )

    m_sep = compute_clustering_quality_metrics(X_sep, y_sep, ground_truth=y_sep, algo_lower="kmeans")
    m_rand = compute_clustering_quality_metrics(X_sep, y_rand, ground_truth=y_sep, algo_lower="kmeans")
    m_ovl = compute_clustering_quality_metrics(X_ovl, y_ovl, ground_truth=y_ovl, algo_lower="kmeans")

    _assert_metrics_contract(m_sep)
    _assert_metrics_contract(m_rand)
    _assert_metrics_contract(m_ovl)

    # All metrics present on clean separated blobs.
    for key in (
        "silhouette_score",
        "davies_bouldin_index",
        "calinski_harabasz_score",
        "dbcv_score",
        "cdbw_score",
        "s_dbw_score",
        "dunn_index",
        "xie_beni_index",
        "pbm_index",
        "inertia_wcss",
        "mean_intra_distance",
        "adjusted_rand_index",
        "normalized_mutual_info",
    ):
        assert m_sep[key] is not None, f"Expected non-null {key}"

    assert m_sep["noise_ratio"] == 0.0
    assert m_sep["adjusted_rand_index"] == 1.0
    assert m_sep["normalized_mutual_info"] == 1.0

    # Higher-is-better metrics beat random labels and overlapping blobs.
    assert m_sep["silhouette_score"] > m_rand["silhouette_score"]
    assert m_sep["dbcv_score"] > 0.5 > m_rand["dbcv_score"]
    assert m_sep["dbcv_score"] > m_ovl["dbcv_score"]
    assert m_sep["cdbw_score"] > m_rand["cdbw_score"]
    assert m_sep["cdbw_score"] > m_ovl["cdbw_score"]
    assert m_sep["calinski_harabasz_score"] > m_rand["calinski_harabasz_score"]
    assert m_sep["dunn_index"] > m_rand["dunn_index"]
    assert m_sep["dunn_index"] > m_ovl["dunn_index"]
    assert m_sep["pbm_index"] > m_rand["pbm_index"]
    assert m_sep["pbm_index"] > m_ovl["pbm_index"]

    # Lower-is-better metrics are strictly smaller for separated blobs than random labels.
    assert m_sep["s_dbw_score"] < m_rand["s_dbw_score"]
    assert m_sep["s_dbw_score"] < m_ovl["s_dbw_score"]
    assert m_sep["davies_bouldin_index"] < m_rand["davies_bouldin_index"]
    assert m_sep["davies_bouldin_index"] < m_ovl["davies_bouldin_index"]
    assert m_sep["xie_beni_index"] < m_rand["xie_beni_index"]
    assert m_sep["inertia_wcss"] < m_rand["inertia_wcss"]
    assert m_sep["mean_intra_distance"] < m_rand["mean_intra_distance"]


def test_inertia_wcss_matches_sklearn_kmeans():
    X, _ = make_blobs(n_samples=150, n_features=12, centers=4, cluster_std=1.1, random_state=7)
    km = KMeans(n_clusters=4, random_state=7, n_init=10).fit(X)
    wcss, mean_intra = compute_inertia_wcss(X, km.labels_)

    assert wcss is not None
    assert mean_intra is not None
    assert abs(wcss - round(float(km.inertia_), 4)) <= 1e-3

    # Also matches K=1.
    km1 = KMeans(n_clusters=1, random_state=7, n_init=10).fit(X)
    wcss1, _ = compute_inertia_wcss(X, km1.labels_)
    assert wcss1 is not None
    assert abs(wcss1 - round(float(km1.inertia_), 4)) <= 1e-3


def test_high_dimensional_waveforms_no_overflow_underflow():
    rng = np.random.default_rng(123)
    for dim in (256, 512):
        t = np.linspace(0, 4 * np.pi, dim)
        c0 = np.sin(t)[None, :] * 3.0 + rng.normal(0, 0.25, size=(35, dim))
        c1 = np.cos(2 * t)[None, :] * 3.0 + rng.normal(0, 0.25, size=(35, dim))
        c2 = np.sin(0.5 * t + 1.0)[None, :] * 3.0 + 4.0 + rng.normal(0, 0.25, size=(35, dim))
        X = np.vstack([c0, c1, c2])
        y = np.array([0] * 35 + [1] * 35 + [2] * 35, dtype=np.int64)

        m = compute_clustering_quality_metrics(X, y, ground_truth=y, algo_lower="dbscan")
        _assert_metrics_contract(m)
        for key in (
            "dbcv_score",
            "cdbw_score",
            "s_dbw_score",
            "dunn_index",
            "xie_beni_index",
            "pbm_index",
            "inertia_wcss",
            "mean_intra_distance",
            "davies_bouldin_index",
            "calinski_harabasz_score",
        ):
            assert m[key] is not None, f"Metric {key} was None for d={dim}"
            assert math.isfinite(m[key])
        assert -1.0 <= m["dbcv_score"] <= 1.0
        assert m["dbcv_score"] > 0.3

        # Also verify isotropic Gaussian blobs in high-D (stress test for logsumexp).
        Xb, yb = make_blobs(n_samples=90, n_features=dim, centers=3, cluster_std=0.8, random_state=42)
        mb = compute_clustering_quality_metrics(Xb, yb, algo_lower="kmeans")
        _assert_metrics_contract(mb)
        for key in ("dbcv_score", "cdbw_score", "s_dbw_score", "dunn_index", "xie_beni_index", "pbm_index"):
            assert mb[key] is not None, f"Isotropic high-D metric {key} was None for d={dim}"
            assert math.isfinite(mb[key])


def test_stratified_subsample_preserves_small_clusters_deterministically():
    X = np.arange(1000, dtype=np.float64).reshape(500, 2)
    labels = np.array([0] * 470 + [1] * 25 + [-1] * 5, dtype=np.int64)

    Xs1, ys1 = _stratified_subsample(X, labels, max_samples=50, seed=42)
    Xs2, ys2 = _stratified_subsample(X, labels, max_samples=50, seed=42)
    assert len(ys1) == 50
    assert np.array_equal(Xs1, Xs2)
    assert np.array_equal(ys1, ys2)
    assert set(np.unique(ys1).tolist()) == {-1, 0, 1}


def test_silhouette_subsampling_above_5000():
    # Ensure N > 5000 executes deterministically without hanging and stays finite.
    X, y = make_blobs(n_samples=5200, n_features=4, centers=3, cluster_std=0.8, random_state=42)
    m1 = compute_clustering_quality_metrics(X, y, algo_lower="kmeans")
    m2 = compute_clustering_quality_metrics(X, y, algo_lower="kmeans")
    _assert_metrics_contract(m1)
    assert m1["silhouette_score"] is not None
    assert m1["silhouette_score"] == m2["silhouette_score"]


def test_noise_ratio_and_exclude_noise_silhouette():
    X, y = make_blobs(n_samples=60, n_features=3, centers=[(0, 0, 0), (8, 8, 8)], cluster_std=0.5, random_state=42)
    outliers = np.array([[4.0, 4.0, 4.0], [-10.0, 10.0, -10.0], [20.0, -5.0, 5.0]])
    X_all = np.vstack([X, outliers])
    y_all = np.concatenate([y, np.array([-1, -1, -1])])

    m_excl = compute_clustering_quality_metrics(X_all, y_all, exclude_noise_silhouette=True)
    m_incl = compute_clustering_quality_metrics(X_all, y_all, exclude_noise_silhouette=False)
    _assert_metrics_contract(m_excl)
    _assert_metrics_contract(m_incl)

    assert m_excl["noise_ratio"] == round(3 / 63, 4)
    assert m_excl["silhouette_score"] == m_excl["silhouette_score_excl_noise"]
    assert m_incl["silhouette_score"] == m_incl["silhouette_score_incl_noise"]
    assert m_excl["silhouette_score_excl_noise"] != m_excl["silhouette_score_incl_noise"]
    # Universal partition metrics still computed on non-noise points.
    assert m_excl["davies_bouldin_index"] is not None
    assert m_excl["calinski_harabasz_score"] is not None
    assert m_excl["dbcv_score"] is not None


def test_degenerate_edge_cases():
    # 1. All noise
    X = np.random.default_rng(0).normal(size=(20, 4))
    y_noise = np.full(20, -1, dtype=np.int64)
    m_noise = compute_clustering_quality_metrics(X, y_noise)
    _assert_metrics_contract(m_noise)
    assert m_noise["noise_ratio"] == 1.0
    assert m_noise["dbcv_score"] is None
    assert m_noise["cdbw_score"] is None
    assert m_noise["s_dbw_score"] is None
    assert m_noise["dunn_index"] is None
    assert m_noise["xie_beni_index"] is None
    assert m_noise["pbm_index"] is None
    assert m_noise["inertia_wcss"] is None
    assert m_noise["silhouette_score"] is None

    # 2. Single cluster
    y_one = np.zeros(20, dtype=np.int64)
    m_one = compute_clustering_quality_metrics(X, y_one)
    _assert_metrics_contract(m_one)
    assert m_one["dbcv_score"] is None
    assert m_one["cdbw_score"] is None
    assert m_one["s_dbw_score"] is None
    assert m_one["dunn_index"] is None
    assert m_one["xie_beni_index"] is None
    assert m_one["pbm_index"] is None
    assert m_one["davies_bouldin_index"] is None
    assert m_one["calinski_harabasz_score"] is None
    assert m_one["inertia_wcss"] is not None

    # 3. Singleton clusters only (N = 2)
    X2 = np.array([[0.0, 0.0], [5.0, 5.0]])
    y2 = np.array([0, 1])
    m2 = compute_clustering_quality_metrics(X2, y2)
    _assert_metrics_contract(m2)
    assert m2["dbcv_score"] is None
    assert m2["s_dbw_score"] is None
    assert m2["cdbw_score"] is None
    assert m2["dunn_index"] is None
    assert m2["xie_beni_index"] is not None
    assert m2["inertia_wcss"] == 0.0

    # 4. Two valid clusters + one singleton cluster
    X_mix = np.vstack([
        np.array([[0.0, 0.0], [0.2, 0.1], [0.1, 0.2], [0.3, 0.3]]),
        np.array([[10.0, 10.0], [10.2, 10.1], [10.1, 10.2], [10.3, 10.3]]),
        np.array([[50.0, 50.0]]),
    ])
    y_mix = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2])
    m_mix = compute_clustering_quality_metrics(X_mix, y_mix)
    _assert_metrics_contract(m_mix)
    assert m_mix["dbcv_score"] is not None
    assert m_mix["dunn_index"] is not None

    # 5. Duplicate rows inside well-separated clusters
    X_dup = np.vstack([
        np.array([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.1, 1.0]]),
        np.array([[9.0, 9.0], [9.0, 9.0], [9.0, 9.0], [9.1, 9.0]]),
    ])
    y_dup = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    m_dup = compute_clustering_quality_metrics(X_dup, y_dup)
    _assert_metrics_contract(m_dup)
    assert m_dup["dbcv_score"] is not None and m_dup["dbcv_score"] > 0.5

    # 6. Zero-variance (all identical rows)
    X_zero = np.ones((12, 5))
    y_zero = np.array([0] * 6 + [1] * 6)
    m_zero = compute_clustering_quality_metrics(X_zero, y_zero)
    _assert_metrics_contract(m_zero)
    assert m_zero["dbcv_score"] is None
    assert m_zero["cdbw_score"] is None
    assert m_zero["s_dbw_score"] is None
    assert m_zero["dunn_index"] is None
    assert m_zero["xie_beni_index"] is None
    assert m_zero["pbm_index"] is None

    # 7. NaN / Inf values in feature matrix
    X_nan = X.copy()
    X_nan[0, 0] = np.nan
    X_nan[1, 1] = np.inf
    X_nan[2, 2] = -np.inf
    y_nan = np.array([0] * 10 + [1] * 10)
    m_nan = compute_clustering_quality_metrics(X_nan, y_nan)
    _assert_metrics_contract(m_nan)

    # 8. Empty input and 0-column matrix
    m_empty = compute_clustering_quality_metrics(np.empty((0, 4)), np.empty(0, dtype=np.int64))
    _assert_metrics_contract(m_empty)
    m_0col = compute_clustering_quality_metrics(np.empty((6, 0)), np.array([0, 0, 0, 1, 1, 1]))
    _assert_metrics_contract(m_0col)
    assert m_0col["noise_ratio"] == 0.0

    # Direct helper checks on edge cases
    assert compute_dbcv(X_zero, y_zero) is None
    assert compute_s_dbw(X_zero, y_zero) is None
    assert compute_cdbw(X_zero, y_zero) is None
    assert compute_dunn_index(X_zero, y_zero) is None
    assert compute_xie_beni_index(X_zero, y_zero) is None
    assert compute_pbm_index(X_zero, y_zero) is None


def test_all_algorithms_and_api_endpoints(tmp_path):
    proj = ensure_default_project()
    proj_id = proj["id"]

    X, y = make_blobs(
        n_samples=60,
        n_features=6,
        centers=[(-5, -5, 0, 0, 0, 0), (0, 5, 5, 0, 0, 0), (5, -5, -5, 0, 0, 0)],
        cluster_std=0.6,
        random_state=42,
    )
    ds = _register_array_dataset(proj_id, "Metrics Algo Test DS", X.astype(np.float32), labels=y, tmp_path=tmp_path)
    ds_id = ds["id"]

    # Non-IDEC algorithms via ClusteringService must now all include DB, CH, and new metrics!
    for algo, extra in (
        ("kmeans", {"n_clusters": 3}),
        ("dbscan", {"eps": 2.0, "min_samples": 4}),
        ("hdbscan", {"min_cluster_size": 5, "min_samples": 3}),
        ("optics", {"min_samples": 5, "xi": 0.05}),
    ):
        res = ClusteringService.run_clustering(
            project_id=proj_id,
            source_type="dataset",
            source_id=ds_id,
            algorithm=algo,
            standardize=False,
            compute_pca=True,
            **extra,
        )
        metrics = res["metrics"]
        _assert_metrics_contract(metrics, expect_idec=False)
        assert metrics["davies_bouldin_index"] is not None, f"{algo} missing DB index"
        assert metrics["calinski_harabasz_score"] is not None, f"{algo} missing CH score"
        assert metrics["inertia_wcss"] is not None, f"{algo} missing inertia_wcss"
        assert metrics["noise_ratio"] is not None, f"{algo} missing noise_ratio"

    # IDEC algorithm with tiny Keras model
    import keras
    from app.services.keras_model_builder import ClusteringLayer

    inp = keras.layers.Input(shape=(6,), name="Input_Vec")
    enc = keras.layers.Dense(4, activation="relu", name="Latent_Embed")(inp)
    dec = keras.layers.Dense(6, activation="linear", name="Recon_Out")(enc)
    clust = ClusteringLayer(n_clusters=3, name="clustering_layer")(enc)
    model = keras.Model(inputs=inp, outputs=[dec, clust], name="TinyIDEC")
    model.compile(optimizer="adam", loss=["mse", "kld"])

    model_id = str(uuid.uuid4())
    model_path = MODELS_DIR / f"{model_id}.keras"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(str(model_path))
    now = datetime.now(timezone.utc).isoformat()
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO models (id, project_id, name, task_type, graph_json, summary_json, weights_path, trainable_params, non_trainable_params, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (model_id, proj_id, "TinyIDEC", "idec_clustering", "{}", "{}", str(model_path), int(model.count_params()), 0, now, now),
        )
        conn.commit()

    res_idec = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="dataset",
        source_id=ds_id,
        algorithm="idec",
        model_id=model_id,
        n_clusters=3,
        epochs=1,
        pretrain_epochs=1,
        standardize=False,
    )
    _assert_metrics_contract(res_idec["metrics"], expect_idec=True)
    assert res_idec["metrics"]["mean_cluster_confidence"] is not None

    # API integration: /run, /detail, /subcluster, /merge_clusters, /reproject
    client = TestClient(app)

    r_run = client.post(
        "/api/clustering/run",
        json={
            "source_type": "dataset",
            "source_id": ds_id,
            "algorithm": "kmeans",
            "n_clusters": 3,
            "standardize": False,
            "compute_pca": True,
        },
    )
    assert r_run.status_code == 200, r_run.text
    run_data = r_run.json()
    cid = run_data["clustering_id"]
    _assert_metrics_contract(run_data["metrics"])

    r_detail = client.get(f"/api/clustering/detail/{cid}")
    assert r_detail.status_code == 200, r_detail.text
    detail_data = r_detail.json()
    _assert_metrics_contract(detail_data["metrics"])
    assert detail_data["metrics"] == run_data["metrics"]

    r_sub = client.post(
        f"/api/clustering/{cid}/subcluster",
        json={
            "parent_clusters": [0],
            "algorithm": "kmeans",
            "n_clusters": 2,
            "standardize": False,
        },
    )
    assert r_sub.status_code == 200, r_sub.text
    sub_data = r_sub.json()
    sub_metrics = sub_data["subcluster"]["metrics"] if "subcluster" in sub_data else sub_data["metrics"]
    _assert_metrics_contract(sub_metrics)

    r_merge = client.post(
        f"/api/clustering/{cid}/merge_clusters",
        json={
            "merge_groups": [[0, 1]],
            "strategy": "combine",
        },
    )
    assert r_merge.status_code == 200, r_merge.text
    merge_data = r_merge.json()
    _assert_metrics_contract(merge_data["metrics"])

    r_reproj = client.post(
        f"/api/clustering/{cid}/reproject",
        json={
            "reduction_method": "pca",
        },
    )
    assert r_reproj.status_code == 200, r_reproj.text
    reproj_data = r_reproj.json()
    _assert_metrics_contract(reproj_data["metrics"])
    assert reproj_data["metrics"] == run_data["metrics"]

    # Workflow internal_cluster_metrics and run_clustering (save_run=False and save_run=True)
    wf_m = internal_cluster_metrics(X, y)
    assert wf_m["n_clusters"] == 3
    assert wf_m["n_noise"] == 0
    _assert_metrics_contract({k: v for k, v in wf_m.items() if k not in ("n_clusters", "n_noise")})

    wf_mem = wf_run_clustering(
        project_id=proj_id,
        ntype="clustering_kmeans",
        feat_input=X,
        props={"n_clusters": 3, "standardize": False, "save_run": False},
    )
    assert wf_mem["metrics"]["n_clusters"] == 3
    _assert_metrics_contract({k: v for k, v in wf_mem["metrics"].items() if k not in ("n_clusters", "n_noise")})

    wf_saved = wf_run_clustering(
        project_id=proj_id,
        ntype="clustering_kmeans",
        feat_input=X,
        props={"n_clusters": 3, "standardize": False, "save_run": True},
        input_meta={"dataset_id": ds_id},
        node_id="n_km",
    )
    _assert_metrics_contract(wf_saved["metrics"])
    assert wf_saved["metrics"]["dbcv_score"] is not None
    assert wf_saved["metrics"]["dunn_index"] is not None

    # MCP run_clustering tool
    async def _run_mcp():
        mcp = create_mcp_server()
        return await _call_mcp_tool(
            mcp,
            "run_clustering",
            {
                "source_type": "dataset",
                "source_id": ds_id,
                "algorithm": "kmeans",
                "n_clusters": 3,
                "standardize": False,
                "compute_pca": True,
            },
        )

    mcp_res = asyncio.run(_run_mcp())
    _assert_metrics_contract(mcp_res["metrics"])
    assert mcp_res["metrics"]["dbcv_score"] is not None
    assert mcp_res["metrics"]["davies_bouldin_index"] is not None
    assert mcp_res["metrics"]["inertia_wcss"] is not None


def test_recompute_and_backfill_legacy_clustering_metrics(tmp_path):
    """Tests single-run recompute (with/without proj_input_matrix), batch backfill, API, and MCP."""
    # Create an isolated project so other tests' runs don't affect batch counts.
    proj_id = f"proj-recompute-{uuid.uuid4().hex[:8]}"
    now = datetime.now(timezone.utc).isoformat()
    with get_db_connection() as conn:
        conn.execute(
            "INSERT INTO projects (id, name, description, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (proj_id, "Recompute Metrics Project", "", now, now),
        )
        conn.commit()

    X, y = make_blobs(
        n_samples=60,
        n_features=5,
        centers=[(-6, -6, 0, 0, 0), (0, 6, 6, 0, 0), (6, -6, -6, 0, 0)],
        cluster_std=0.6,
        random_state=42,
    )
    ds = _register_array_dataset(proj_id, "Legacy Backfill DS", X.astype(np.float32), labels=y, tmp_path=tmp_path)
    ds_id = ds["id"]

    # Run 1: modern run with proj_input_matrix, then simulate legacy metrics_json.
    run1 = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="dataset",
        source_id=ds_id,
        algorithm="kmeans",
        n_clusters=3,
        standardize=False,
        compute_pca=True,
    )
    cid1 = run1["clustering_id"]
    orig_metrics_1 = dict(run1["metrics"])
    detail1_before = ClusteringService.get_clustering_detail(cid1)

    with get_db_connection() as conn:
        conn.execute(
            "UPDATE clusterings SET metrics_json = ? WHERE id = ?",
            (json.dumps({"silhouette_score": orig_metrics_1["silhouette_score"], "num_samples": 60}), cid1),
        )
        conn.commit()

    # Run 2: legacy non-IDEC run with proj_input_matrix stripped from .npz AND legacy metrics_json.
    run2 = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="dataset",
        source_id=ds_id,
        algorithm="kmeans",
        n_clusters=3,
        standardize=True,
        compute_pca=True,
    )
    cid2 = run2["clustering_id"]
    orig_metrics_2 = dict(run2["metrics"])

    with get_db_connection() as conn:
        row2 = conn.execute("SELECT result_path FROM clusterings WHERE id = ?", (cid2,)).fetchone()
        rpath2 = row2["result_path"]
        conn.execute(
            "UPDATE clusterings SET metrics_json = ? WHERE id = ?",
            (json.dumps({"silhouette_score": orig_metrics_2["silhouette_score"], "num_samples": 60}), cid2),
        )
        conn.commit()

    with np.load(rpath2, allow_pickle=False) as npz:
        stripped = {k: npz[k] for k in npz.files if k != "proj_input_matrix"}
    assert "proj_input_matrix" not in stripped
    np.savez_compressed(rpath2, **stripped)

    # Run 3: already-modern all-noise run (keys present with None values -> must be skipped by only_missing=True).
    run3 = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="dataset",
        source_id=ds_id,
        algorithm="dbscan",
        eps=0.01,
        min_samples=10,
        standardize=False,
        compute_pca=True,
    )
    cid3 = run3["clustering_id"]
    assert run3["metrics"]["dbcv_score"] is None
    assert "dbcv_score" in run3["metrics"]
    assert "dunn_index" in run3["metrics"]
    assert "inertia_wcss" in run3["metrics"]

    # Run 4: unrecoverable legacy IDEC run (no proj_input_matrix) -> batch must record error and keep going.
    cid4 = str(uuid.uuid4())
    proj_clust_dir = CLUSTERS_DIR / proj_id
    proj_clust_dir.mkdir(parents=True, exist_ok=True)
    rpath4 = str(proj_clust_dir / f"{cid4}.npz")
    np.savez_compressed(
        rpath4,
        cluster_labels=np.zeros(60, dtype=np.int64),
    )
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO clusterings (id, project_id, source_type, source_id, algorithm, params_json, result_path, pca_path, metrics_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (cid4, proj_id, "dataset", ds_id, "idec", "{}", rpath4, "", "{}", now),
        )
        conn.commit()

    client = TestClient(app)

    # Single-run API recompute on Run 1 (with proj_input_matrix present).
    r_single = client.post(f"/api/clustering/{cid1}/recompute_metrics")
    assert r_single.status_code == 200, r_single.text
    single_data = r_single.json()
    assert single_data["clustering_id"] == cid1
    assert single_data["num_samples"] == 60
    _assert_metrics_contract(single_data["metrics"])
    assert single_data["metrics"]["dbcv_score"] == orig_metrics_1["dbcv_score"]
    assert single_data["metrics"]["inertia_wcss"] == orig_metrics_1["inertia_wcss"]
    assert single_data["metrics"]["dunn_index"] == orig_metrics_1["dunn_index"]

    # Confirm persisted in SQLite and labels/projections are unchanged.
    detail1_after = ClusteringService.get_clustering_detail(cid1)
    assert detail1_after["metrics"] == single_data["metrics"]
    assert detail1_after["points"] == detail1_before["points"]

    # Batch API backfill with only_missing=true:
    # - cid1 already recomputed -> skipped
    # - cid3 already has keys (even though None) -> skipped
    # - cid2 missing keys & non-IDEC without proj_input_matrix -> reconstructed & updated
    # - cid4 legacy IDEC without proj_input_matrix -> failed cleanly without aborting batch
    r_batch = client.post(f"/api/clustering/recompute_all/{proj_id}?only_missing=true")
    assert r_batch.status_code == 200, r_batch.text
    batch = r_batch.json()
    assert batch["project_id"] == proj_id
    assert batch["updated_count"] == 1
    assert batch["updated_ids"] == [cid2]
    assert batch["skipped_count"] == 2
    assert batch["failed_count"] == 1
    assert batch["errors"][0]["clustering_id"] == cid4

    detail2_after = ClusteringService.get_clustering_detail(cid2)
    _assert_metrics_contract(detail2_after["metrics"])
    assert detail2_after["metrics"]["dbcv_score"] == orig_metrics_2["dbcv_score"]
    assert detail2_after["metrics"]["inertia_wcss"] == orig_metrics_2["inertia_wcss"]
    assert detail2_after["metrics"]["dunn_index"] == orig_metrics_2["dunn_index"]

    # Second batch run with only_missing=true skips cid1, cid2, cid3 (only cid4 fails).
    r_batch2 = client.post(f"/api/clustering/recompute_all/{proj_id}?only_missing=true")
    assert r_batch2.status_code == 200, r_batch2.text
    batch2 = r_batch2.json()
    assert batch2["updated_count"] == 0
    assert batch2["skipped_count"] == 3
    assert batch2["failed_count"] == 1

    # Verify legacy IDEC raises clear ValueError directly.
    with pytest.raises(ValueError, match="proj_input_matrix"):
        ClusteringService.recompute_clustering_metrics(cid4)

    # MCP recompute_clustering_metrics tool (with explicit exclude_noise_silhouette override).
    async def _run_mcp_recompute():
        mcp = create_mcp_server()
        return await _call_mcp_tool(
            mcp,
            "recompute_clustering_metrics",
            {"clustering_id": cid1, "exclude_noise_silhouette": False},
        )

    mcp_res = asyncio.run(_run_mcp_recompute())
    assert mcp_res["clustering_id"] == cid1
    _assert_metrics_contract(mcp_res["metrics"])
    assert mcp_res["metrics"]["silhouette_score"] == mcp_res["metrics"]["silhouette_score_incl_noise"]

