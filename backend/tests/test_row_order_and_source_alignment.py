import csv
import io
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.core.database import get_db_connection, init_database
from app.main import app
from app.schemas.signal import PipelineStep, SignalExportRequest, SignalProcessRequest
from app.services.clustering_service import ClusteringService
from app.services.data_manager import DataManager
from app.services.feature_extraction import FeatureExtractor
from app.services.keras_model_builder import KerasModelBuilder


@pytest.fixture(autouse=True)
def setup_db():
    init_database()


def _create_project(name="RowOrderTestProject") -> str:
    proj_id = f"proj-order-{uuid.uuid4().hex[:8]}"
    now = datetime.now(timezone.utc).isoformat()
    with get_db_connection() as conn:
        conn.execute(
            "INSERT INTO projects (id, name, description, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (proj_id, name, "Row order & ID/source alignment test", now, now),
        )
        conn.commit()
    return proj_id


def _create_simple_model(proj_id: str, tmp_path: Path, seq_len: int = 4):
    graph = {
        "nodes": [
            {"id": "in1", "type": "input", "properties": {"shape": str(seq_len)}},
            {"id": "enc", "type": "dense", "properties": {"units": 3, "custom_name": "Latent"}},
            {"id": "out1", "type": "dense", "properties": {"units": 2}},
        ],
        "links": [
            ["l1", "in1", 0, "enc", 0],
            ["l2", "enc", 0, "out1", 0],
        ],
    }
    model, summary = KerasModelBuilder.build_model(graph)
    model_path = tmp_path / f"model_{uuid.uuid4().hex[:6]}.keras"
    model.save(str(model_path))
    model_id = f"model-{uuid.uuid4().hex[:8]}"
    now = datetime.now(timezone.utc).isoformat()
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO models (id, project_id, name, task_type, graph_json, summary_json, weights_path, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                model_id,
                proj_id,
                "OrderTestModel",
                "classification",
                json.dumps(graph),
                json.dumps(summary),
                str(model_path),
                now,
                now,
            ),
        )
        conn.commit()
    return model_id, model.layers[1].name


def test_missing_drop_preserves_exact_row_id_and_source_alignment_path_a(tmp_path):
    """
    Path A (no schema_config) with missing_strategy='drop' and a non-numeric 'source' column:
    - 'source' must NOT cause all rows to be dropped or leak as a 0.0 feature.
    - Dropping rows 1 and 4 (NaN in signal) must drop the EXACT same rows from sample_ids, labels, and source.
    """
    proj_id = _create_project()
    csv_path = tmp_path / "drop_path_a.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "source", "sig_0", "sig_1", "sig_2", "sig_3", "label"])
        w.writerow(["ROW_100", "lab_A", 10.0, 11.0, 12.0, 13.0, 0])
        w.writerow(["ROW_101", "lab_B", "", 21.0, 22.0, 23.0, 1])  # NaN -> must be dropped
        w.writerow(["ROW_102", "lab_C", 30.0, 31.0, 32.0, 33.0, 0])
        w.writerow(["ROW_103", "lab_D", 40.0, 41.0, 42.0, 43.0, 1])
        w.writerow(["ROW_104", "lab_E", 50.0, "", 52.0, 53.0, 0])  # NaN -> must be dropped
        w.writerow(["ROW_105", "lab_F", 60.0, 61.0, 62.0, 63.0, 1])

    ds = DataManager.register_dataset(
        project_id=proj_id,
        name="DropPathA",
        source_path=csv_path,
        has_header=True,
        label_col="label",
        missing_strategy="drop",
    )

    assert ds["row_count"] == 4
    assert ds["col_count"] == 4  # sig_0..sig_3 only, NOT source

    data, labels, _ = DataManager.load_dataset_arrays(ds["id"])
    assert data.shape == (4, 4)
    np.testing.assert_allclose(data[:, 0], [10.0, 30.0, 40.0, 60.0])
    assert labels.tolist() == [0, 0, 1, 1]

    sids = DataManager.load_sample_ids(ds["id"], expected_count=4)
    assert sids == ["ROW_100", "ROW_102", "ROW_103", "ROW_105"]

    extra = DataManager.load_extra_columns(ds["id"], selected_columns=["source"], expected_count=4)
    assert extra["source"] == ["lab_A", "lab_C", "lab_D", "lab_F"]


def test_missing_drop_and_multiple_id_roles_path_b(tmp_path):
    """
    Path B (schema_config) with:
    1) missing_strategy='drop' -> drops NaN rows uniformly across data, labels, sample_ids, and extra_columns.
    2) both 'id' and 'source' marked role='id' -> 'source' does NOT leak into X_tabular and stays in extra_columns.
    """
    proj_id = _create_project()
    csv_path = tmp_path / "drop_path_b.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "source", "sig_0", "sig_1", "sig_2", "sig_3", "target"])
        w.writerow(["P01", "sensor_X", 1.0, 2.0, 3.0, 4.0, 0])
        w.writerow(["P02", "sensor_Y", np.nan, 2.0, 3.0, 4.0, 1])  # dropped
        w.writerow(["P03", "sensor_Z", 5.0, 6.0, 7.0, 8.0, 1])
        w.writerow(["P04", "sensor_W", 9.0, 10.0, 11.0, 12.0, 0])

    schema_config = {
        "columns": {
            "id": {"role": "id", "type": "categorical"},
            "source": {"role": "id", "type": "categorical"},
            "sig_0": {"role": "input", "type": "sequence"},
            "sig_1": {"role": "input", "type": "sequence"},
            "sig_2": {"role": "input", "type": "sequence"},
            "sig_3": {"role": "input", "type": "sequence"},
            "target": {"role": "output", "type": "numeric"},
        },
        "sequence_groups": [{"prefix": "sig_", "columns": ["sig_0", "sig_1", "sig_2", "sig_3"]}],
        "sequence_normalization": "none",
    }

    ds = DataManager.register_dataset(
        project_id=proj_id,
        name="DropPathB",
        source_path=csv_path,
        has_header=True,
        schema_config=schema_config,
        missing_strategy="drop",
    )

    assert ds["row_count"] == 3
    data, labels, rec = DataManager.load_dataset_arrays(ds["id"])
    assert data.shape == (3, 4)
    np.testing.assert_allclose(data[:, 0], [1.0, 5.0, 9.0])

    # Ensure 'source' did NOT leak into X_tabular
    with np.load(rec["file_path"], allow_pickle=False) as npz:
        assert "X_tabular" not in npz

    sids = DataManager.load_sample_ids(ds["id"], expected_count=3)
    assert sids == ["P01", "P03", "P04"]

    extra = DataManager.load_extra_columns(ds["id"], selected_columns=["source"], expected_count=3)
    assert extra["source"] == ["sensor_X", "sensor_Z", "sensor_W"]


def test_signal_processing_handle_missing_drop_preserves_alignment(tmp_path, monkeypatch):
    """
    When Signal Processing pipeline includes handle_missing(strategy='drop'),
    both apply_and_save_pipeline and export_signal_dataset must keep sample_ids,
    source extra column, labels, and signal rows 1-to-1 aligned.
    """
    from app.api.signals import apply_and_save_pipeline, export_signal_dataset

    proj_id = _create_project()
    csv_path = tmp_path / "sig_drop.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "source", "sig_0", "sig_1", "sig_2", "sig_3", "label"])
        for i in range(5):
            w.writerow([f"S_{i}", f"device_{i}", i * 10.0 + 1, i * 10.0 + 2, i * 10.0 + 3, i * 10.0 + 4, i])

    ds = DataManager.register_dataset(
        project_id=proj_id,
        name="SigDropSource",
        source_path=csv_path,
        has_header=True,
        label_col="label",
    )
    orig_loader = DataManager.load_dataset_arrays

    def _dirty_loader(dataset_id: str):
        arr, lbls, rec = orig_loader(dataset_id)
        if dataset_id == ds["id"]:
            arr = arr.copy()
            arr[1, 2] = np.nan
            arr[3, 0] = np.inf
        return arr, lbls, rec

    monkeypatch.setattr(DataManager, "load_dataset_arrays", staticmethod(_dirty_loader))

    steps = [PipelineStep(name="handle_missing", params={"strategy": "drop"})]

    # 1. apply_and_save_pipeline
    saved = apply_and_save_pipeline(
        SignalProcessRequest(
            dataset_id=ds["id"],
            pipeline=steps,
            save_as_new_dataset=True,
            new_dataset_name="SigDropCleaned",
        )
    )
    new_ds_id = saved["new_dataset_id"]
    assert saved["row_count"] == 3

    p_data, p_labels, _ = DataManager.load_dataset_arrays(new_ds_id)
    np.testing.assert_allclose(p_data[:, 0], [1.0, 21.0, 41.0])
    assert p_labels.tolist() == [0, 2, 4]
    assert DataManager.load_sample_ids(new_ds_id, expected_count=3) == ["S_0", "S_2", "S_4"]
    assert DataManager.load_extra_columns(new_ds_id, selected_columns=["source"], expected_count=3)["source"] == [
        "device_0",
        "device_2",
        "device_4",
    ]

    # 2. export_signal_dataset
    resp = export_signal_dataset(
        SignalExportRequest(
            dataset_id=ds["id"],
            pipeline=steps,
            output_format="csv",
            include_id=True,
            extra_columns=["source"],
        )
    )
    df_exp = pd.read_csv(io.StringIO(resp.body.decode("utf-8")))
    assert len(df_exp) == 3
    assert df_exp["id"].tolist() == ["S_0", "S_2", "S_4"]
    assert df_exp["source"].tolist() == ["device_0", "device_2", "device_4"]
    assert df_exp["label"].tolist() == [0, 2, 4]
    np.testing.assert_allclose(df_exp["s0"].to_numpy(), [1.0, 21.0, 41.0])


def test_end_to_end_row_order_and_source_across_all_exports(tmp_path):
    """
    Full end-to-end verification:
    Upload CSV with id + source + signal + label -> verify exact row order 0..N-1
    across Feature Extraction CSV, Saved Features Dataset, Clustering CSV (dataset & features),
    Batch Prediction CSV, and IDEC Probabilities CSV.
    """
    client = TestClient(app)
    proj_id = _create_project()

    expected_ids = ["ID_01", "ID_02", "ID_03", "ID_04", "ID_05", "ID_06"]
    expected_sources = ["cam_A", "cam_B", "cam_C", "cam_A", "cam_D", "cam_B"]

    csv_path = tmp_path / "e2e_source.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "source", "sig_0", "sig_1", "sig_2", "sig_3", "label"])
        for i, (sid, src) in enumerate(zip(expected_ids, expected_sources)):
            w.writerow([sid, src, i + 0.1, i + 0.2, i + 0.3, i + 0.4, i % 2])

    schema_config = {
        "columns": {
            "id": {"role": "id", "type": "categorical"},
            "source": {"role": "ignore", "type": "categorical"},
            "sig_0": {"role": "input", "type": "sequence"},
            "sig_1": {"role": "input", "type": "sequence"},
            "sig_2": {"role": "input", "type": "sequence"},
            "sig_3": {"role": "input", "type": "sequence"},
            "label": {"role": "output", "type": "numeric"},
        },
        "sequence_groups": [{"prefix": "sig_", "columns": ["sig_0", "sig_1", "sig_2", "sig_3"]}],
        "sequence_normalization": "none",
    }

    ds = DataManager.register_dataset(
        project_id=proj_id,
        name="E2ESourceDataset",
        source_path=csv_path,
        has_header=True,
        schema_config=schema_config,
    )
    ds_id = ds["id"]
    model_id, layer_name = _create_simple_model(proj_id, tmp_path, seq_len=4)

    # 1. Batch Prediction CSV
    r_pred = client.get(f"/api/training/predict_csv/{model_id}/{ds_id}?extra_cols=source")
    assert r_pred.status_code == 200
    df_pred = pd.read_csv(io.StringIO(r_pred.text))
    assert df_pred["input_id"].tolist() == expected_ids
    assert df_pred["source"].tolist() == expected_sources

    # 2. Feature Extraction (with sample_limit=4) & CSV Export
    feat_res = FeatureExtractor.extract_features(
        project_id=proj_id,
        model_id=model_id,
        dataset_id=ds_id,
        layer_name=layer_name,
        sample_limit=4,
    )
    feat_id = feat_res["feature_id"]
    r_feat = client.get(f"/api/features/{feat_id}/export_csv?extra_cols=source")
    assert r_feat.status_code == 200
    df_feat = pd.read_csv(io.StringIO(r_feat.text))
    assert df_feat["input_id"].tolist() == expected_ids[:4]
    assert df_feat["source"].tolist() == expected_sources[:4]

    # 3. Save extracted features as a new dataset
    saved_feat_ds = FeatureExtractor.save_as_dataset(feat_id, custom_name="SavedFeatDS")
    saved_ds_id = saved_feat_ds["dataset_id"]
    assert DataManager.load_sample_ids(saved_ds_id, expected_count=4) == expected_ids[:4]
    assert DataManager.load_extra_columns(saved_ds_id, selected_columns=["source"], expected_count=4)["source"] == expected_sources[:4]

    # 4. Clustering on features (KMeans) & CSV Export
    cl_feat = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="features",
        source_id=feat_id,
        algorithm="kmeans",
        n_clusters=2,
    )
    r_cl_feat = client.get(f"/api/clustering/{cl_feat['clustering_id']}/export_csv?extra_cols=source")
    assert r_cl_feat.status_code == 200
    df_cl_feat = pd.read_csv(io.StringIO(r_cl_feat.text))
    assert df_cl_feat["input_id"].tolist() == expected_ids[:4]
    assert df_cl_feat["source"].tolist() == expected_sources[:4]

    # 5. Clustering on full dataset (KMeans) & CSV Export
    cl_ds = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="dataset",
        source_id=ds_id,
        algorithm="kmeans",
        n_clusters=2,
    )
    r_cl_ds = client.get(f"/api/clustering/{cl_ds['clustering_id']}/export_csv?extra_cols=source")
    assert r_cl_ds.status_code == 200
    df_cl_ds = pd.read_csv(io.StringIO(r_cl_ds.text))
    assert df_cl_ds["input_id"].tolist() == expected_ids
    assert df_cl_ds["source"].tolist() == expected_sources

    # 6. IDEC Probabilities CSV
    r_idec = client.get(f"/api/models/{model_id}/idec_probabilities/{ds_id}/export_csv?extra_cols=source")
    assert r_idec.status_code == 200
    df_idec = pd.read_csv(io.StringIO(r_idec.text))
    assert df_idec["Input_ID"].tolist() == expected_ids
    assert df_idec["source"].tolist() == expected_sources


def test_stacked_pooling_layers_shapes_and_extraction(tmp_path):
    """
    Verifies Keras 3 get_model_layers returns real output_shape for stacked MaxPooling1D layers
    (not []) and extract_features on pool1 vs pool2 halves the sequence length twice (16 -> 8 -> 4).
    """
    proj_id = _create_project()
    csv_path = tmp_path / "pool_signals.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "source"] + [f"sig_{i}" for i in range(16)])
        for r in range(5):
            w.writerow([f"ID_{r}", f"src_{r}"] + [float(r * 100 + i) for i in range(16)])

    ds = DataManager.register_dataset(
        project_id=proj_id,
        name="PoolSignals16",
        source_path=csv_path,
        has_header=True,
    )

    graph = {
        "nodes": [
            {"id": "in1", "type": "input", "properties": {"shape": "16, 1"}},
            {"id": "p1", "type": "maxpooling1d", "properties": {"pool_size": 2, "padding": "same", "custom_name": "Pool_1"}},
            {"id": "p2", "type": "maxpooling1d", "properties": {"pool_size": 2, "padding": "same", "custom_name": "Pool_2"}},
        ],
        "links": [
            ["l1", "in1", 0, "p1", 0],
            ["l2", "p1", 0, "p2", 0],
        ],
    }
    model, summary = KerasModelBuilder.build_model(graph)
    model_path = tmp_path / "stacked_pool.keras"
    model.save(str(model_path))
    model_id = f"model-pool-{uuid.uuid4().hex[:8]}"
    now = datetime.now(timezone.utc).isoformat()
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO models (id, project_id, name, task_type, graph_json, summary_json, weights_path, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (model_id, proj_id, "StackedPoolModel", "autoencoder", json.dumps(graph), json.dumps(summary), str(model_path), now, now),
        )
        conn.commit()

    layers = FeatureExtractor.get_model_layers(model_id)
    assert len(layers) == 3
    assert layers[0]["output_shape"] == [-1, 16, 1]
    assert layers[1]["output_shape"] == [-1, 8, 1]
    assert layers[2]["output_shape"] == [-1, 4, 1]

    res_p1 = FeatureExtractor.extract_features(proj_id, model_id, ds["id"], layers[1]["name"])
    assert res_p1["shape"] == [5, 8, 1]
    assert res_p1["feature_dim"] == 8

    res_p2 = FeatureExtractor.extract_features(proj_id, model_id, ds["id"], layers[2]["name"])
    assert res_p2["shape"] == [5, 4, 1]
    assert res_p2["feature_dim"] == 4

