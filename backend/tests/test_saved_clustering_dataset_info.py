import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.core.config import CLUSTERS_DIR, FEATURES_DIR
from app.core.database import ensure_default_project, get_db_connection, init_database
from app.main import app
from app.services.clustering_service import ClusteringService
from app.services.data_manager import DataManager


@pytest.fixture(autouse=True)
def setup_db():
    init_database()
    ensure_default_project()


@pytest.fixture
def client():
    return TestClient(app)


def _create_project(name: str) -> str:
    proj_id = f"proj-{uuid.uuid4().hex[:10]}"
    now = datetime.now(timezone.utc).isoformat()
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO projects (id, name, description, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (proj_id, name, "Test project for saved clustering dataset info", now, now),
        )
        conn.commit()
    return proj_id


def _register_csv_dataset(tmp_path: Path, project_id: str, name: str, n_samples: int, n_features: int = 6):
    rng = np.random.default_rng(42)
    X = rng.normal(loc=0.0, scale=1.0, size=(n_samples, n_features)).astype(np.float32)
    csv_path = tmp_path / f"{uuid.uuid4().hex[:8]}.csv"
    pd.DataFrame(X).to_csv(csv_path, header=False, index=False)
    return DataManager.register_dataset(project_id, name, csv_path)


def test_list_and_detail_enrich_dataset_clustering(tmp_path, client):
    proj_id = _create_project("Dataset Enrich Project")
    ds = _register_csv_dataset(tmp_path, proj_id, "ECG Baseline Signals", n_samples=24, n_features=5)

    res = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="dataset",
        source_id=ds["id"],
        algorithm="kmeans",
        n_clusters=3,
        compute_pca=True,
    )
    clustering_id = res["clustering_id"]

    # Check list endpoint
    list_resp = client.get(f"/api/clustering/list/{proj_id}")
    assert list_resp.status_code == 200
    runs = list_resp.json()
    assert len(runs) == 1
    run = runs[0]
    assert run["id"] == clustering_id
    assert run["dataset_id"] == ds["id"]
    assert run["dataset_name"] == "ECG Baseline Signals"
    assert run["source_name"] == "ECG Baseline Signals"
    assert run["num_samples"] == 24

    # Check detail endpoint
    detail_resp = client.get(f"/api/clustering/detail/{clustering_id}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["clustering_id"] == clustering_id
    assert detail["dataset_id"] == ds["id"]
    assert detail["dataset_name"] == "ECG Baseline Signals"
    assert detail["source_name"] == "ECG Baseline Signals"
    assert detail["num_samples"] == 24


def test_list_and_detail_enrich_feature_clustering_with_and_without_model(tmp_path, client):
    proj_id = _create_project("Feature Enrich Project")
    ds = _register_csv_dataset(tmp_path, proj_id, "Bearing Vibration Set", n_samples=30, n_features=8)

    # Create a model record in DB
    model_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO models (id, project_id, name, task_type, graph_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (model_id, proj_id, "Conv1D Autoencoder", "autoencoder", "{}", now, now),
        )
        conn.commit()

    # Create feature set 1 (linked to model)
    feat_id_with_model = str(uuid.uuid4())
    feat_dir = FEATURES_DIR / proj_id
    feat_dir.mkdir(parents=True, exist_ok=True)
    feat_path_1 = feat_dir / f"{feat_id_with_model}.npz"
    rng = np.random.default_rng(7)
    feat_mat_1 = rng.normal(size=(30, 12)).astype(np.float32)
    np.savez_compressed(str(feat_path_1), features=feat_mat_1)

    # Create feature set 2 (no matching model row)
    feat_id_no_model = str(uuid.uuid4())
    feat_path_2 = feat_dir / f"{feat_id_no_model}.npz"
    feat_mat_2 = rng.normal(size=(18, 10)).astype(np.float32)
    np.savez_compressed(str(feat_path_2), features=feat_mat_2)

    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO features (
                id, project_id, model_id, dataset_id, layer_id,
                file_path, shape_json, sample_count, feature_dim, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                feat_id_with_model, proj_id, model_id, ds["id"], "bottleneck_dense",
                str(feat_path_1), json.dumps([30, 12]), 30, 12, now,
            ),
        )
        conn.execute(
            """
            INSERT INTO features (
                id, project_id, model_id, dataset_id, layer_id,
                file_path, shape_json, sample_count, feature_dim, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                feat_id_no_model, proj_id, "missing-model-id", ds["id"], "encoder_out",
                str(feat_path_2), json.dumps([18, 10]), 18, 10, now,
            ),
        )
        conn.commit()

    res_1 = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="features",
        source_id=feat_id_with_model,
        algorithm="kmeans",
        n_clusters=3,
        compute_pca=True,
    )
    res_2 = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="features",
        source_id=feat_id_no_model,
        algorithm="kmeans",
        n_clusters=2,
        compute_pca=True,
    )

    list_resp = client.get(f"/api/clustering/list/{proj_id}")
    assert list_resp.status_code == 200
    runs_by_id = {r["id"]: r for r in list_resp.json()}

    r1 = runs_by_id[res_1["clustering_id"]]
    assert r1["dataset_id"] == ds["id"]
    assert r1["dataset_name"] == "Bearing Vibration Set"
    assert r1["source_name"] == "Bearing Vibration Set · Features: Conv1D Autoencoder / bottleneck_dense"
    assert r1["num_samples"] == 30

    r2 = runs_by_id[res_2["clustering_id"]]
    assert r2["dataset_id"] == ds["id"]
    assert r2["dataset_name"] == "Bearing Vibration Set"
    assert r2["source_name"] == "Bearing Vibration Set · Features: Layer: encoder_out"
    assert r2["num_samples"] == 18

    detail_1 = client.get(f"/api/clustering/detail/{res_1['clustering_id']}").json()
    assert detail_1["dataset_id"] == ds["id"]
    assert detail_1["dataset_name"] == "Bearing Vibration Set"
    assert detail_1["source_name"] == "Bearing Vibration Set · Features: Conv1D Autoencoder / bottleneck_dense"
    assert detail_1["num_samples"] == 30


def test_deleted_dataset_and_deleted_feature_handled_gracefully(tmp_path, client):
    proj_id = _create_project("Deleted Source Project")
    ds = _register_csv_dataset(tmp_path, proj_id, "Temporary Dataset", n_samples=20, n_features=4)

    ds_run = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="dataset",
        source_id=ds["id"],
        algorithm="kmeans",
        n_clusters=2,
        compute_pca=True,
    )

    # Also create a feature-based run
    feat_id = str(uuid.uuid4())
    feat_dir = FEATURES_DIR / proj_id
    feat_dir.mkdir(parents=True, exist_ok=True)
    feat_path = feat_dir / f"{feat_id}.npz"
    np.savez_compressed(str(feat_path), features=np.random.randn(15, 4).astype(np.float32))
    now = datetime.now(timezone.utc).isoformat()
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO features (
                id, project_id, model_id, dataset_id, layer_id,
                file_path, shape_json, sample_count, feature_dim, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (feat_id, proj_id, "m1", ds["id"], "latent_z", str(feat_path), "[15, 4]", 15, 4, now),
        )
        conn.commit()

    feat_run = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="features",
        source_id=feat_id,
        algorithm="kmeans",
        n_clusters=2,
        compute_pca=True,
    )

    # Delete the underlying dataset row
    with get_db_connection() as conn:
        conn.execute("DELETE FROM datasets WHERE id = ?", (ds["id"],))
        conn.commit()

    list_resp = client.get(f"/api/clustering/list/{proj_id}")
    assert list_resp.status_code == 200
    runs_by_id = {r["id"]: r for r in list_resp.json()}

    ds_item = runs_by_id[ds_run["clustering_id"]]
    assert ds_item["dataset_id"] == ds["id"]
    assert ds_item["dataset_name"] == "(Deleted Dataset)"
    assert ds_item["source_name"] == "(Deleted Dataset)"
    assert ds_item["num_samples"] == 20

    feat_item = runs_by_id[feat_run["clustering_id"]]
    assert feat_item["dataset_id"] == ds["id"]
    assert feat_item["dataset_name"] == "(Deleted Dataset)"
    assert feat_item["source_name"] == "(Deleted Dataset) · Features: Layer: latent_z"
    assert feat_item["num_samples"] == 15

    # Detail still succeeds for deleted dataset
    detail_ds = client.get(f"/api/clustering/detail/{ds_run['clustering_id']}")
    assert detail_ds.status_code == 200
    assert detail_ds.json()["dataset_name"] == "(Deleted Dataset)"
    assert detail_ds.json()["num_samples"] == 20

    # Now also delete the feature row itself
    with get_db_connection() as conn:
        conn.execute("DELETE FROM features WHERE id = ?", (feat_id,))
        conn.commit()

    list_resp_2 = client.get(f"/api/clustering/list/{proj_id}")
    assert list_resp_2.status_code == 200
    feat_item_2 = {r["id"]: r for r in list_resp_2.json()}[feat_run["clustering_id"]]
    assert feat_item_2["dataset_id"] is None
    assert feat_item_2["dataset_name"] == "(Deleted Dataset)"
    assert feat_item_2["source_name"] == "(Deleted Dataset) · Features: (Deleted Features)"
    assert feat_item_2["num_samples"] == 15


def test_num_samples_precedence_npz_over_row_count_and_fallbacks(tmp_path, client):
    proj_id = _create_project("Sample Count Precedence Project")
    ds = _register_csv_dataset(tmp_path, proj_id, "Precedence Dataset", n_samples=16, n_features=4)

    # 1. Run clustering (16 samples in .npz), then alter datasets.row_count to 999
    #    Verify list_clusterings prefers actual .npz sample count (16) over datasets.row_count (999)
    run_res = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="dataset",
        source_id=ds["id"],
        algorithm="kmeans",
        n_clusters=2,
        compute_pca=True,
    )
    with get_db_connection() as conn:
        conn.execute("UPDATE datasets SET row_count = 999 WHERE id = ?", (ds["id"],))
        conn.commit()

    runs = client.get(f"/api/clustering/list/{proj_id}").json()
    assert runs[0]["num_samples"] == 16

    # 2. Insert a clustering record with missing .npz but metrics["num_samples"] = 77
    c_metrics_id = str(uuid.uuid4())
    # 3. Insert a clustering record with missing .npz and empty metrics -> falls back to datasets.row_count (999)
    c_rowcount_id = str(uuid.uuid4())
    # 4. Insert a clustering record with missing .npz, empty metrics, and deleted dataset -> None
    c_none_id = str(uuid.uuid4())
    # 5. Insert a clustering record whose .npz has sample_ids only (no cluster_labels) -> len(sample_ids)
    c_sids_id = str(uuid.uuid4())
    sids_dir = CLUSTERS_DIR / proj_id
    sids_dir.mkdir(parents=True, exist_ok=True)
    sids_npz = sids_dir / f"{c_sids_id}.npz"
    np.savez_compressed(str(sids_npz), sample_ids=np.array(["a", "b", "c", "d", "e"]))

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
                c_metrics_id, proj_id, "dataset", ds["id"], "kmeans",
                "{}", "/nonexistent/missing_1.npz", None, json.dumps({"num_samples": 77}), now,
            ),
        )
        conn.execute(
            """
            INSERT INTO clusterings (
                id, project_id, source_type, source_id, algorithm,
                params_json, result_path, pca_path, metrics_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                c_rowcount_id, proj_id, "dataset", ds["id"], "kmeans",
                "{}", "/nonexistent/missing_2.npz", None, "{}", now,
            ),
        )
        conn.execute(
            """
            INSERT INTO clusterings (
                id, project_id, source_type, source_id, algorithm,
                params_json, result_path, pca_path, metrics_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                c_none_id, proj_id, "dataset", "deleted-ds-id", "kmeans",
                "{}", "/nonexistent/missing_3.npz", None, "{}", now,
            ),
        )
        conn.execute(
            """
            INSERT INTO clusterings (
                id, project_id, source_type, source_id, algorithm,
                params_json, result_path, pca_path, metrics_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                c_sids_id, proj_id, "dataset", ds["id"], "kmeans",
                "{}", str(sids_npz), None, "{}", now,
            ),
        )
        conn.commit()

    runs_by_id = {r["id"]: r for r in client.get(f"/api/clustering/list/{proj_id}").json()}
    assert runs_by_id[run_res["clustering_id"]]["num_samples"] == 16
    assert runs_by_id[c_metrics_id]["num_samples"] == 77
    assert runs_by_id[c_rowcount_id]["num_samples"] == 999
    assert runs_by_id[c_none_id]["num_samples"] is None
    assert runs_by_id[c_none_id]["dataset_name"] == "(Deleted Dataset)"
    assert runs_by_id[c_sids_id]["num_samples"] == 5


def test_clustering_page_template_renders_dataset_info_formatter(client):
    resp = client.get("/clustering")
    assert resp.status_code == 200
    html = resp.text
    assert "Dataset / Source" in html
    assert "formatSavedRunSource" in html
    assert "r.dataset_name" in html
    assert "r.num_samples" in html
    assert "(Deleted Dataset)" in html
