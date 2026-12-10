import pytest
import numpy as np
import pandas as pd
from pathlib import Path

from app.core.database import init_database, ensure_default_project, get_db_connection
from app.services.data_manager import DataManager
from app.services.workflow_engine import WorkflowEngine


@pytest.fixture(autouse=True)
def setup_db():
    init_database()
    ensure_default_project()


def test_full_workflow_dag_execution(tmp_path):
    proj = ensure_default_project()
    proj_id = proj["id"]

    # Create test data (10 signals x 100 points)
    X = np.random.randn(10, 100).astype(np.float32)
    csv_path = tmp_path / "wf_data.csv"
    pd.DataFrame(X).to_csv(csv_path, header=False, index=False)
    ds = DataManager.register_dataset(proj_id, "Workflow Raw Signals", csv_path)

    # Build DAG:
    # Data Source (1) -> CSV Parser (2) -> Normalize (3) -> Fixed Length 128 (4) -> Signal Export (5)
    workflow_graph = {
        "nodes": [
            {"id": "1", "type": "data_source", "properties": {"dataset_id": ds["id"]}},
            {"id": "2", "type": "csv_parser", "properties": {"delimiter": ","}},
            {"id": "3", "type": "normalize", "properties": {"method": "zscore", "per_signal": True}},
            {"id": "4", "type": "fixed_length", "properties": {"target_length": 128, "pad_mode": "constant"}},
            {"id": "5", "type": "signal_export", "properties": {"target_length": 128, "output_format": "csv", "filename": "wf_export"}}
        ],
        "links": [
            ["l1", "1", 0, "2", 0],
            ["l2", "2", 0, "3", 0],
            ["l3", "3", 0, "4", 0],
            ["l4", "4", 0, "5", 0]
        ]
    }

    results = WorkflowEngine.execute_workflow(proj_id, workflow_graph)
    assert results["success"] is True
    assert len(results["execution_order"]) == 5
    assert results["execution_order"] == ["1", "2", "3", "4", "5"]

    # Verify each node succeeded
    for nid, node_res in results["node_results"].items():
        assert node_res["status"] == "success"
        assert node_res["duration_ms"] >= 0


def test_save_and_reload_workflow_graph():
    proj = ensure_default_project()
    proj_id = proj["id"]

    wf_id = "test-wf-persistent"
    sample_graph = {
        "nodes": [{"id": "n1", "type": "data_source", "properties": {"dataset_id": "ds-123"}}],
        "links": []
    }

    import json
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO workflows (id, project_id, name, graph_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, datetime('now'), datetime('now'))
            """,
            (wf_id, proj_id, "Persistent Workflow", json.dumps(sample_graph))
        )
        conn.commit()

    # Reload
    with get_db_connection() as conn:
        row = conn.execute("SELECT * FROM workflows WHERE id = ?", (wf_id,)).fetchone()
        assert row is not None
        loaded_graph = json.loads(row["graph_json"])
        assert loaded_graph["nodes"][0]["id"] == "n1"
        assert loaded_graph["nodes"][0]["type"] == "data_source"


def _make_two_class_signal_dataset(proj_id: str, tmp_path: Path, n_per_class: int = 12, length: int = 64):
    rng = np.random.default_rng(42)
    t = np.linspace(0, 2 * np.pi, length, dtype=np.float32)
    c0 = np.sin(t)[None, :] + 0.05 * rng.standard_normal((n_per_class, length)).astype(np.float32)
    c1 = np.cos(3 * t)[None, :] + 3.0 + 0.05 * rng.standard_normal((n_per_class, length)).astype(np.float32)
    X = np.vstack([c0, c1])
    y = np.array([0] * n_per_class + [1] * n_per_class, dtype=np.int64)
    df = pd.DataFrame(X, columns=[f"s_{i}" for i in range(length)])
    df["label"] = y
    csv_path = tmp_path / f"signals_{length}.csv"
    df.to_csv(csv_path, index=False)
    return DataManager.register_dataset(
        proj_id, "Two-Class Signals", csv_path, has_header=True, label_col="label"
    )


def test_end_to_end_train_autoencoder_extract_cluster_pca(tmp_path):
    """
    End-to-end pipeline:
    data_source -> csv_parser -> normalize -> fixed_length -> model_train (autoencoder_1d)
    -> feature_extractor (auto layer) -> clustering_kmeans (save_run=True) & pca_analysis
    """
    from app.services.clustering_service import ClusteringService
    from app.services.feature_extraction import FeatureExtractor

    proj = ensure_default_project()
    proj_id = proj["id"]
    ds = _make_two_class_signal_dataset(proj_id, tmp_path, n_per_class=10, length=64)

    graph = {
        "nodes": [
            {"id": "1", "type": "data_source", "properties": {"dataset_id": ds["id"]}},
            {"id": "2", "type": "csv_parser", "properties": {}},
            {"id": "3", "type": "normalize", "properties": {"method": "zscore", "per_signal": True}},
            {"id": "4", "type": "fixed_length", "properties": {"target_length": 64}},
            {
                "id": "5",
                "type": "model_train",
                "properties": {
                    "architecture": "autoencoder_1d",
                    "model_name": "WF AE Test",
                    "epochs": 2,
                    "batch_size": 8,
                    "learning_rate": 0.005,
                    "validation_split": 0.2,
                    "latent_dim": 8,
                },
            },
            {
                "id": "6",
                "type": "feature_extractor",
                "properties": {"layer_name": "", "batch_size": 8, "save_features": True},
            },
            {
                "id": "7",
                "type": "clustering_kmeans",
                "properties": {"n_clusters": 2, "standardize": True, "save_run": True},
            },
            {"id": "8", "type": "pca_analysis", "properties": {"n_components": 3, "standardize": True}},
        ],
        "links": [
            ["l1", "1", 0, "2", 0],
            ["l2", "2", 0, "3", 0],
            ["l3", "3", 0, "4", 0],
            ["l4", "4", 0, "5", 0],
            ["l5", "5", 0, "6", 0],
            ["l6", "4", 0, "6", 1],
            ["l7", "6", 0, "7", 0],
            ["l8", "6", 0, "8", 0],
        ],
    }

    res = WorkflowEngine.execute_workflow(proj_id, graph)
    assert res["success"] is True, res
    for nid in ("1", "2", "3", "4", "5", "6", "7", "8"):
        assert res["node_results"][nid]["status"] == "success"

    # Model & training run persisted and inspectable by the rest of SignalML
    train_metrics = res["node_results"]["5"]["metrics"]
    model_id = train_metrics["model_id"]
    run_id = train_metrics["training_run_id"]
    assert model_id and run_id
    with get_db_connection() as conn:
        m_row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
        r_row = conn.execute("SELECT * FROM training_runs WHERE id = ?", (run_id,)).fetchone()
        assert m_row is not None
        assert r_row is not None
        assert r_row["status"] == "completed"
    layers = FeatureExtractor.get_model_layers(model_id)
    assert len(layers) >= 5

    # Feature extractor auto-picked latent bottleneck and persisted features
    feat_metrics = res["node_results"]["6"]["metrics"]
    assert feat_metrics["auto_layer"] is True
    assert feat_metrics["layer_name"] == "latent_bottleneck"
    assert feat_metrics["shape"] == [20, 8]
    feat_id = feat_metrics["feature_id"]
    assert feat_id is not None
    with get_db_connection() as conn:
        f_row = conn.execute("SELECT * FROM features WHERE id = ?", (feat_id,)).fetchone()
        assert f_row is not None
        assert f_row["sample_count"] == 20
        assert f_row["feature_dim"] == 8

    # K-Means persisted clustering run linked to extracted features
    km_metrics = res["node_results"]["7"]["metrics"]
    clustering_id = km_metrics["clustering_id"]
    assert clustering_id is not None
    assert km_metrics["num_clusters"] == 2
    assert km_metrics["silhouette_score"] is not None
    detail = ClusteringService.get_clustering_detail(clustering_id)
    assert detail["num_samples"] == 20

    # PCA produced 3D coords
    pca_metrics = res["node_results"]["8"]["metrics"]
    assert pca_metrics["shape"] == [20, 3]


def test_end_to_end_nn_model_predict_evaluate_export_and_save_dataset(tmp_path):
    """
    Tests:
    1) Training a classifier with labels (`cnn1d_classifier`)
    2) Loading that saved model via `nn_model`, running `model_evaluate` (Accuracy/Macro-P/R/F1),
       `model_predict` -> `signal_export` (CSV) and `save_dataset` (persisted in `datasets` table).
    3) Also verifies reconstruction `model_evaluate` computes MSE, MAE, RMSE, R^2.
    """
    from app.core.config import EXPORTS_DIR

    proj = ensure_default_project()
    proj_id = proj["id"]
    ds = _make_two_class_signal_dataset(proj_id, tmp_path, n_per_class=10, length=64)

    # Step 1: Train classifier and autoencoder
    train_graph = {
        "nodes": [
            {"id": "1", "type": "data_source", "properties": {"dataset_id": ds["id"]}},
            {"id": "2", "type": "csv_parser", "properties": {}},
            {"id": "3", "type": "normalize", "properties": {"method": "zscore", "per_signal": True}},
            {
                "id": "4",
                "type": "model_train",
                "properties": {
                    "architecture": "cnn1d_classifier",
                    "model_name": "WF CNN Cls",
                    "epochs": 4,
                    "batch_size": 8,
                    "learning_rate": 0.01,
                    "latent_dim": 8,
                },
            },
            {
                "id": "5",
                "type": "model_train",
                "properties": {
                    "architecture": "autoencoder_1d",
                    "model_name": "WF AE Recon",
                    "epochs": 2,
                    "batch_size": 8,
                    "learning_rate": 0.01,
                    "latent_dim": 8,
                },
            },
        ],
        "links": [
            ["l1", "1", 0, "2", 0],
            ["l2", "2", 0, "3", 0],
            ["l3", "3", 0, "4", 0],
            ["l4", "2", 1, "4", 1],
            ["l5", "3", 0, "5", 0],
        ],
    }
    res_train = WorkflowEngine.execute_workflow(proj_id, train_graph)
    assert res_train["success"] is True, res_train
    cls_model_id = res_train["node_results"]["4"]["metrics"]["model_id"]
    ae_model_id = res_train["node_results"]["5"]["metrics"]["model_id"]

    # Step 2: Load Saved Model -> Evaluate (classification + reconstruction) -> Predict -> Export + Save Dataset
    eval_graph = {
        "nodes": [
            {"id": "1", "type": "data_source", "properties": {"dataset_id": ds["id"]}},
            {"id": "2", "type": "csv_parser", "properties": {}},
            {"id": "3", "type": "normalize", "properties": {"method": "zscore", "per_signal": True}},
            {"id": "4", "type": "nn_model", "properties": {"model_id": cls_model_id}},
            {"id": "5", "type": "model_evaluate", "properties": {"task": "classification"}},
            {"id": "6", "type": "model_predict", "properties": {"batch_size": 8}},
            {
                "id": "7",
                "type": "signal_export",
                "properties": {"target_length": 2, "output_format": "csv", "filename": "wf_preds"},
            },
            {"id": "8", "type": "save_dataset", "properties": {"dataset_name": "WF Saved Norm Signals"}},
            {"id": "9", "type": "nn_model", "properties": {"model_id": ae_model_id}},
            {"id": "10", "type": "model_evaluate", "properties": {"task": "reconstruction"}},
        ],
        "links": [
            ["l1", "1", 0, "2", 0],
            ["l2", "2", 0, "3", 0],
            ["l3", "4", 0, "5", 0],
            ["l4", "3", 0, "5", 1],
            ["l5", "2", 1, "5", 2],
            ["l6", "4", 0, "6", 0],
            ["l7", "3", 0, "6", 1],
            ["l8", "6", 0, "7", 0],
            ["l9", "2", 1, "7", 1],
            ["l10", "3", 0, "8", 0],
            ["l11", "2", 1, "8", 1],
            ["l12", "9", 0, "10", 0],
            ["l13", "3", 0, "10", 1],
        ],
    }

    res_eval = WorkflowEngine.execute_workflow(proj_id, eval_graph)
    assert res_eval["success"] is True, res_eval

    cls_ev = res_eval["node_results"]["5"]["metrics"]
    for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
        assert key in cls_ev
        assert 0.0 <= cls_ev[key] <= 1.0

    recon_ev = res_eval["node_results"]["10"]["metrics"]
    for key in ("mse", "mae", "rmse", "r2"):
        assert key in recon_ev
        assert np.isfinite(recon_ev[key])

    exp_metrics = res_eval["node_results"]["7"]["metrics"]
    assert exp_metrics["num_rows"] == 20
    assert exp_metrics["num_cols"] == 2
    assert (EXPORTS_DIR / exp_metrics["filename"]).exists()

    saved_ds_metrics = res_eval["node_results"]["8"]["metrics"]
    assert saved_ds_metrics["row_count"] == 20
    assert saved_ds_metrics["col_count"] == 64
    with get_db_connection() as conn:
        ds_row = conn.execute("SELECT * FROM datasets WHERE id = ?", (saved_ds_metrics["dataset_id"],)).fetchone()
        assert ds_row is not None
        assert ds_row["name"] == "WF Saved Norm Signals"


def test_saved_model_retrain_and_hdbscan_optics_idec_clustering(tmp_path):
    """
    Tests training a connected saved model (`nn_model -> model_train`),
    plus `clustering_hdbscan`, `clustering_optics`, and `clustering_idec` with DB persistence
    and feature_id / ndarray inputs (including NaN/Inf sanitization).
    """
    from app.services import workflow_model_ops as model_ops

    proj = ensure_default_project()
    proj_id = proj["id"]
    ds = _make_two_class_signal_dataset(proj_id, tmp_path, n_per_class=10, length=64)

    # First train an initial mlp_classifier via preset
    init_graph = {
        "nodes": [
            {"id": "1", "type": "data_source", "properties": {"dataset_id": ds["id"]}},
            {"id": "2", "type": "csv_parser", "properties": {}},
            {
                "id": "3",
                "type": "model_train",
                "properties": {"architecture": "mlp_classifier", "epochs": 2, "latent_dim": 8},
            },
        ],
        "links": [["l1", "1", 0, "2", 0], ["l2", "2", 0, "3", 0], ["l3", "2", 1, "3", 1]],
    }
    init_res = WorkflowEngine.execute_workflow(proj_id, init_graph)
    assert init_res["success"] is True, init_res
    base_model_id = init_res["node_results"]["3"]["metrics"]["model_id"]

    # Now retrain the saved model via nn_model -> model_train, extract features, run HDBSCAN, OPTICS, IDEC
    ae_graph = {
        "nodes": [
            {"id": "1", "type": "data_source", "properties": {"dataset_id": ds["id"]}},
            {"id": "2", "type": "csv_parser", "properties": {}},
            {"id": "3", "type": "nn_model", "properties": {"model_id": base_model_id}},
            {
                "id": "4",
                "type": "model_train",
                "properties": {"architecture": "saved_model", "epochs": 2, "model_name": "WF Retrained MLP"},
            },
            {"id": "5", "type": "feature_extractor", "properties": {"layer_name": "", "save_features": True}},
            {"id": "6", "type": "clustering_hdbscan", "properties": {"min_cluster_size": 3, "min_samples": 2, "save_run": True}},
            {"id": "7", "type": "clustering_optics", "properties": {"min_samples": 3, "xi": 0.05, "save_run": True}},
        ],
        "links": [
            ["l1", "1", 0, "2", 0],
            ["l2", "2", 0, "4", 0],
            ["l3", "2", 1, "4", 1],
            ["l4", "3", 0, "4", 2],
            ["l5", "4", 0, "5", 0],
            ["l6", "2", 0, "5", 1],
            ["l7", "5", 0, "6", 0],
            ["l8", "5", 0, "7", 0],
        ],
    }
    res = WorkflowEngine.execute_workflow(proj_id, ae_graph)
    assert res["success"] is True, res
    retrained_id = res["node_results"]["4"]["metrics"]["model_id"]
    assert retrained_id != base_model_id  # cloned cleanly into new model record
    assert res["node_results"]["6"]["metrics"]["clustering_id"] is not None
    assert res["node_results"]["7"]["metrics"]["clustering_id"] is not None

    # Test clustering_idec on saved autoencoder + feature_id string + dirty ndarray
    ae_init = WorkflowEngine.execute_workflow(
        proj_id,
        {
            "nodes": [
                {"id": "1", "type": "data_source", "properties": {"dataset_id": ds["id"]}},
                {"id": "2", "type": "csv_parser", "properties": {}},
                {"id": "3", "type": "model_train", "properties": {"architecture": "autoencoder_1d", "epochs": 1, "latent_dim": 6}},
                {"id": "4", "type": "feature_extractor", "properties": {"layer_name": "", "save_features": True}},
                {
                    "id": "5",
                    "type": "clustering_idec",
                    "properties": {"n_clusters": 2, "epochs": 1, "pretrain_epochs": 1, "save_run": True},
                },
            ],
            "links": [
                ["l1", "1", 0, "2", 0],
                ["l2", "2", 0, "3", 0],
                ["l3", "3", 0, "4", 0],
                ["l4", "2", 0, "4", 1],
                ["l5", "4", 0, "5", 0],
                ["l6", "3", 0, "5", 1],
            ],
        },
    )
    assert ae_init["success"] is True, ae_init
    assert ae_init["node_results"]["5"]["metrics"]["clustering_id"] is not None

    # Verify dirty NaN/Inf array + feature_id string directly in run_clustering
    dirty = np.array([[np.nan, 1.0, 2.0], [np.inf, 1.1, 2.1], [5.0, 5.0, -np.inf], [5.2, 5.1, 0.0]], dtype=np.float32)
    res_dirty = model_ops.run_clustering(
        proj_id, "clustering_hdbscan", dirty, {"min_cluster_size": 2, "min_samples": 2, "save_run": False}
    )
    assert res_dirty["num_samples"] == 4
    assert res_dirty["clustering_id"] is None

    feat_id = ae_init["node_results"]["4"]["metrics"]["feature_id"]
    res_fid = model_ops.run_clustering(
        proj_id, "clustering_optics", feat_id, {"min_samples": 3, "save_run": True}
    )
    assert res_fid["clustering_id"] is not None
    assert res_fid["source_type"] == "features"
    assert res_fid["source_id"] == feat_id


def test_workflow_api_save_load_delete_and_ui_controls():
    from fastapi.testclient import TestClient
    from app.main import app

    proj = ensure_default_project()
    proj_id = proj["id"]

    with TestClient(app) as client:
        # 1. Catalog exposes all new nodes
        cat_res = client.get("/api/workflow/catalog")
        assert cat_res.status_code == 200
        cat = cat_res.json()
        for k in ("nn_model", "model_train", "model_predict", "model_evaluate", "feature_extractor", "clustering_hdbscan", "clustering_optics", "save_dataset"):
            assert k in cat

        # 2. Save -> List -> Get -> Delete workflow
        sample_graph = {"nodes": [{"id": "1", "type": "nn_model", "properties": {"model_id": ""}}], "links": []}
        save_res = client.post("/api/workflow/save", json={"project_id": proj_id, "name": "My Saved Pipeline", "graph": sample_graph})
        assert save_res.status_code == 200
        wf_id = save_res.json()["workflow_id"]

        list_res = client.get(f"/api/workflow/list/{proj_id}")
        assert list_res.status_code == 200
        assert any(w["id"] == wf_id and w["name"] == "My Saved Pipeline" for w in list_res.json())

        get_res = client.get(f"/api/workflow/{wf_id}")
        assert get_res.status_code == 200
        assert get_res.json()["graph"]["nodes"][0]["type"] == "nn_model"

        del_res = client.delete(f"/api/workflow/{wf_id}")
        assert del_res.status_code == 200
        assert client.get(f"/api/workflow/{wf_id}").status_code == 404

        # 3. Frontend workflow_builder HTML checks
        html = client.get("/workflow-builder").text
        for expected_call in (
            "addWfNode('nn_model')",
            "addWfNode('model_train')",
            "addWfNode('model_predict')",
            "addWfNode('model_evaluate')",
            "addWfNode('feature_extractor')",
            "addWfNode('clustering_hdbscan')",
            "addWfNode('clustering_optics')",
            "addWfNode('save_dataset')",
            "wfEditor.resetView()",
            "wfEditor.saveWorkflow()",
            "wfEditor.loadSelectedWorkflow()",
            "wfEditor.applySelectedTemplate()",
        ):
            assert expected_call in html
        assert "adjustMouseMoveSpeed" not in html


def test_workflow_new_signal_nodes_and_saved_pipeline_execution(tmp_path):
    from fastapi.testclient import TestClient
    from app.main import app

    proj = ensure_default_project()
    proj_id = proj["id"]

    # Register a tiny synthetic signal dataset
    csv_file = tmp_path / "wf_sig_ops.csv"
    rng = np.random.default_rng(7)
    arr = rng.normal(1.5, 0.3, size=(6, 32))
    np.savetxt(csv_file, arr, delimiter=",")
    ds = DataManager.register_dataset(proj_id, "WF New Ops DS", csv_file, has_header=False)

    with TestClient(app) as client:
        # 1. Verify all new signal processing nodes exist in catalog and UI palette
        cat = client.get("/api/workflow/catalog").json()
        html = client.get("/workflow-builder").text
        new_node_types = (
            "savgol_filter",
            "moving_average",
            "moving_median",
            "gaussian_filter",
            "round_precision",
            "handle_missing",
            "normalize_l1",
            "normalize_l2",
            "transpose",
            "first_n",
            "last_n",
            "slice",
            "align_starts",
            "align_ends",
            "saved_pipeline",
        )
        for nt in new_node_types:
            assert nt in cat, f"Missing {nt} in workflow catalog"
            assert f"addWfNode('{nt}')" in html, f"Missing {nt} in workflow_builder.html palette"

        # 2. Save a signal preprocessing pipeline preset and run it inside a workflow DAG
        sp = client.post("/api/signals/pipelines", json={
            "project_id": proj_id,
            "name": "WF Preset Smooth+Round",
            "steps": [
                {"name": "subtract_median", "params": {"per_signal": True}},
                {"name": "round_precision", "params": {"decimals": 2, "mode": "round"}},
            ],
        }).json()
        sp_id = sp["id"]

        graph = {
            "nodes": [
                {"id": "1", "type": "data_source", "properties": {"dataset_id": ds["id"]}},
                {"id": "2", "type": "csv_parser", "properties": {}},
                {"id": "3", "type": "handle_missing", "properties": {"strategy": "interpolate"}},
                {"id": "4", "type": "savgol_filter", "properties": {"window_length": 7, "polyorder": 2}},
                {"id": "5", "type": "moving_median", "properties": {"window_size": 5}},
                {"id": "6", "type": "gaussian_filter", "properties": {"sigma": 1.0}},
                {"id": "7", "type": "round_precision", "properties": {"decimals": 3, "mode": "round"}},
                {"id": "8", "type": "saved_pipeline", "properties": {"pipeline_id": sp_id}},
                {"id": "9", "type": "normalize_l2", "properties": {"scope": "row"}},
            ],
            "links": [
                ["l1", "1", 0, "2", 0],
                ["l2", "2", 0, "3", 0],
                ["l3", "3", 0, "4", 0],
                ["l4", "4", 0, "5", 0],
                ["l5", "5", 0, "6", 0],
                ["l6", "6", 0, "7", 0],
                ["l7", "7", 0, "8", 0],
                ["l8", "8", 0, "9", 0],
            ],
        }
        res = WorkflowEngine.execute_workflow(proj_id, graph)
        assert res["success"] is True, res
        for nid in ("3", "4", "5", "6", "7", "8", "9"):
            assert res["node_results"][nid]["status"] == "success"

        client.delete(f"/api/signals/pipelines/{sp_id}")
