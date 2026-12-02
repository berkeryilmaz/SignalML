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

from app.core.database import ensure_default_project, get_db_connection, init_database
from app.main import app
from app.schemas.signal import PipelineStep, SignalExportRequest, SignalProcessRequest
from app.services.clustering_service import ClusteringService
from app.services.data_manager import DataManager
from app.services.feature_extraction import FeatureExtractor
from app.services.keras_model_builder import KerasModelBuilder


@pytest.fixture(autouse=True)
def setup_db():
    init_database()
    ensure_default_project()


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


def test_column_split_export_only_passthrough_across_all_exports(tmp_path, monkeypatch):
    """
    End-to-end verification that column_splits + role='export_only' columns:
    - Never leak into data, X_seq, or X_tabular
    - Stay 1-to-1 aligned across registration missing_strategy='drop' AND Signal Processing handle_missing='drop'
    - Automatically pass through ALL 6 export paths WITHOUT manually passing extra_cols:
      1. GET /api/data/{ds_id}/export_csv
      2. Signal Processing apply_and_save_pipeline(handle_missing='drop') + POST /api/signals/export (CSV & NPZ)
      3. FeatureExtractor.extract_features -> GET /api/features/{feat_id}/export_csv (+ save_as_dataset)
      4. ClusteringService.run_clustering (on processed dataset AND on extracted features) -> GET /api/clustering/{clus_id}/export_csv
      5. GET /api/training/predict_csv/{model_id}/{ds_id}
      6. GET /api/models/{idec_model_id}/idec_probabilities/{ds_id}/export_csv
    """
    import keras
    from app.services.keras_model_builder import ClusteringLayer

    client = TestClient(app)
    proj_id = _create_project("ExportOnlyPassthroughE2E")

    csv_path = tmp_path / "split_passthrough_e2e.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "source", "operator", "sig_0", "sig_1", "sig_2", "sig_3", "label"])
        w.writerow(["ID_10", "BKG_Cs137_6000V", "Alice", 10.0, 10.1, 10.2, 10.3, 0])
        w.writerow(["ID_11", "SIG_Drop1_1000V", "Bob", "", 20.1, 20.2, 20.3, 1])      # dropped at register
        w.writerow(["ID_12", "SIG_Co60_8000V", "Carol", 30.0, 30.1, 30.2, 30.3, 1])
        w.writerow(["ID_13", "BKG_Na22_10000V", "Dave", 40.0, 40.1, 40.2, 40.3, 0])    # dropped in signal proc
        w.writerow(["ID_14", "SIG_Drop2_2000V", "Eve", 50.0, "", 50.2, 50.3, 1])       # dropped at register
        w.writerow(["ID_15", "SIG_Eu152_7500V", "Frank", 60.0, 60.1, 60.2, 60.3, 1])
        w.writerow(["ID_16", "BKG_Am241_5000V", "Grace", 70.0, 70.1, 70.2, 70.3, 0])

    column_splits = [
        {
            "source_col": "source",
            "delimiter": "_",
            "targets": [
                {"name": "mode"},
                {"name": "isotope"},
                {"name": "voltage", "strip_suffix": "V"},
            ],
            "keep_source": True,
            "export_only": True,
        }
    ]
    schema_config = {
        "columns": {
            "id": {"role": "id", "type": "categorical"},
            "source": {"role": "ignore", "type": "categorical"},
            "mode": {"role": "export_only", "type": "categorical"},
            "isotope": {"role": "export_only", "type": "categorical"},
            "voltage": {"role": "export_only", "type": "numeric"},
            "operator": {"role": "export_only", "type": "categorical"},
            "sig_0": {"role": "input", "type": "sequence"},
            "sig_1": {"role": "input", "type": "sequence"},
            "sig_2": {"role": "input", "type": "sequence"},
            "sig_3": {"role": "input", "type": "sequence"},
            "label": {"role": "output", "type": "categorical"},
        },
        "sequence_groups": [{"name": "channel_sig", "columns": ["sig_0", "sig_1", "sig_2", "sig_3"], "normalization": "none"}],
        "sequence_normalization": "none",
        "column_splits": column_splits,
    }

    ds = DataManager.register_dataset(
        project_id=proj_id,
        name="PassthroughSplitDataset",
        source_path=csv_path,
        has_header=True,
        schema_config=schema_config,
        missing_strategy="drop",
    )
    ds_id = ds["id"]

    expected_eo_cols = ["mode", "isotope", "voltage", "operator"]
    assert ds["row_count"] == 5
    assert ds["col_count"] == 4
    assert DataManager.get_export_only_columns(ds_id) == expected_eo_cols

    # Verify export_only columns NEVER leak into data, X_seq, or X_tabular
    tensors = DataManager.load_dataset_tensors(ds_id)
    assert tensors["data"].shape == (5, 4)
    assert tensors["X_seq"].shape == (5, 4, 1)
    assert tensors["X_tabular"] is None
    np.testing.assert_allclose(tensors["data"][:, 0], [10.0, 30.0, 40.0, 60.0, 70.0])
    np.testing.assert_allclose(tensors["X_seq"][:, 0, 0], [10.0, 30.0, 40.0, 60.0, 70.0])

    # Expected 5 surviving rows after registration missing_strategy='drop'
    reg_ids = ["ID_10", "ID_12", "ID_13", "ID_15", "ID_16"]
    reg_mode = ["BKG", "SIG", "BKG", "SIG", "BKG"]
    reg_isotope = ["Cs137", "Co60", "Na22", "Eu152", "Am241"]
    reg_voltage = ["6000", "8000", "10000", "7500", "5000"]
    reg_operator = ["Alice", "Carol", "Dave", "Frank", "Grace"]
    reg_sig0 = [10.0, 30.0, 40.0, 60.0, 70.0]
    reg_labels = [0, 1, 0, 1, 0]

    def _assert_eo_alignment(df: pd.DataFrame, id_col: str, exp_ids, exp_mode, exp_iso, exp_volt, exp_op):
        assert [str(v) for v in df[id_col].tolist()] == exp_ids
        assert df["mode"].astype(str).tolist() == exp_mode
        assert df["isotope"].astype(str).tolist() == exp_iso
        assert df["voltage"].astype(str).tolist() == exp_volt
        assert df["operator"].astype(str).tolist() == exp_op

    # 1. GET /api/data/{ds_id}/export_csv (WITHOUT extra_cols)
    r_data_csv = client.get(f"/api/data/{ds_id}/export_csv")
    assert r_data_csv.status_code == 200
    df_data = pd.read_csv(io.StringIO(r_data_csv.text), dtype=str)
    assert list(df_data.columns[:5]) == ["input_id"] + expected_eo_cols
    _assert_eo_alignment(df_data, "input_id", reg_ids, reg_mode, reg_isotope, reg_voltage, reg_operator)
    np.testing.assert_allclose(df_data["sig_0"].astype(float).to_numpy(), reg_sig0)
    assert df_data["label"].astype(int).tolist() == reg_labels

    # 2. Signal Processing apply_and_save_pipeline(handle_missing='drop') + POST /api/signals/export (CSV & NPZ, WITHOUT extra_columns)
    orig_loader = DataManager.load_dataset_arrays
    proc_ids = ["ID_10", "ID_12", "ID_15", "ID_16"]
    proc_mode = ["BKG", "SIG", "SIG", "BKG"]
    proc_isotope = ["Cs137", "Co60", "Eu152", "Am241"]
    proc_voltage = ["6000", "8000", "7500", "5000"]
    proc_operator = ["Alice", "Carol", "Frank", "Grace"]
    proc_sig0 = [10.0, 30.0, 60.0, 70.0]
    proc_labels = [0, 1, 1, 0]

    with monkeypatch.context() as mp:
        def _loader_with_nan(target_ds_id: str):
            arr, lbls, rec = orig_loader(target_ds_id)
            if target_ds_id == ds_id:
                arr = arr.copy()
                arr[2, 1] = np.nan  # ID_13 -> dropped by handle_missing='drop'
            return arr, lbls, rec

        mp.setattr(DataManager, "load_dataset_arrays", staticmethod(_loader_with_nan))

        r_save_sig = client.post(
            "/api/signals/apply_and_save",
            json={
                "dataset_id": ds_id,
                "pipeline": [{"name": "handle_missing", "params": {"strategy": "drop"}}],
                "save_as_new_dataset": True,
                "new_dataset_name": "PassthroughProcessed",
            },
        )
        assert r_save_sig.status_code == 200
        proc_ds_id = r_save_sig.json()["new_dataset_id"]
        assert r_save_sig.json()["row_count"] == 4

        # Direct POST /api/signals/export (CSV) on ds_id with handle_missing='drop' & WITHOUT extra_columns
        r_sig_csv = client.post(
            "/api/signals/export",
            json={
                "dataset_id": ds_id,
                "pipeline": [{"name": "handle_missing", "params": {"strategy": "drop"}}],
                "output_format": "csv",
                "include_id": True,
            },
        )
        assert r_sig_csv.status_code == 200
        df_sig_csv = pd.read_csv(io.StringIO(r_sig_csv.text), dtype=str)
        assert list(df_sig_csv.columns[:5]) == ["id"] + expected_eo_cols
        _assert_eo_alignment(df_sig_csv, "id", proc_ids, proc_mode, proc_isotope, proc_voltage, proc_operator)
        np.testing.assert_allclose(df_sig_csv["s0"].astype(float).to_numpy(), proc_sig0)
        assert df_sig_csv["label"].astype(int).tolist() == proc_labels

        # Direct POST /api/signals/export (NPZ) on ds_id with handle_missing='drop' & WITHOUT extra_columns
        r_sig_npz = client.post(
            "/api/signals/export",
            json={
                "dataset_id": ds_id,
                "pipeline": [{"name": "handle_missing", "params": {"strategy": "drop"}}],
                "output_format": "npz",
                "include_id": True,
            },
        )
        assert r_sig_npz.status_code == 200
        with np.load(io.BytesIO(r_sig_npz.content), allow_pickle=False) as sig_npz:
            assert sig_npz["signals"].shape == (4, 4)
            np.testing.assert_allclose(sig_npz["signals"][:, 0], proc_sig0)
            assert [str(s) for s in sig_npz["sample_ids"]] == proc_ids
            extra_sig_npz = json.loads(str(sig_npz["extra_columns_json"].item()))
            assert list(extra_sig_npz.keys()) == expected_eo_cols
            assert extra_sig_npz["mode"] == proc_mode
            assert extra_sig_npz["isotope"] == proc_isotope
            assert extra_sig_npz["voltage"] == proc_voltage
            assert extra_sig_npz["operator"] == proc_operator

    # Verify processed dataset metadata, npz propagation, and CSV export WITHOUT extra_cols
    proc_rec = DataManager.get_dataset(proc_ds_id)
    assert proc_rec["metadata"]["export_only_columns"] == expected_eo_cols
    assert DataManager.get_export_only_columns(proc_ds_id) == expected_eo_cols
    with np.load(proc_rec["file_path"], allow_pickle=False) as pnpz:
        assert json.loads(str(pnpz["export_only_columns_json"].item())) == expected_eo_cols
        assert "X_tabular" not in pnpz

    r_proc_data_csv = client.get(f"/api/data/{proc_ds_id}/export_csv")
    assert r_proc_data_csv.status_code == 200
    df_proc_data = pd.read_csv(io.StringIO(r_proc_data_csv.text), dtype=str)
    assert list(df_proc_data.columns[:5]) == ["input_id"] + expected_eo_cols
    _assert_eo_alignment(df_proc_data, "input_id", proc_ids, proc_mode, proc_isotope, proc_voltage, proc_operator)
    np.testing.assert_allclose(df_proc_data["col_0"].astype(float).to_numpy(), proc_sig0)

    # POST /api/signals/export on proc_ds_id WITHOUT extra_columns or include_id still includes export_only cols
    r_proc_sig_csv = client.post(
        "/api/signals/export",
        json={"dataset_id": proc_ds_id, "output_format": "csv", "include_id": False},
    )
    assert r_proc_sig_csv.status_code == 200
    df_proc_sig_csv = pd.read_csv(io.StringIO(r_proc_sig_csv.text), dtype=str)
    assert list(df_proc_sig_csv.columns[:4]) == expected_eo_cols
    assert df_proc_sig_csv["mode"].tolist() == proc_mode
    assert df_proc_sig_csv["isotope"].tolist() == proc_isotope
    assert df_proc_sig_csv["voltage"].tolist() == proc_voltage
    assert df_proc_sig_csv["operator"].tolist() == proc_operator
    np.testing.assert_allclose(df_proc_sig_csv["s0"].astype(float).to_numpy(), proc_sig0)

    # Create classifier model and IDEC model
    model_id, layer_name = _create_simple_model(proj_id, tmp_path, seq_len=4)

    inp_idec = keras.layers.Input(shape=(4,), name="Input_Signal")
    latent_idec = keras.layers.Dense(3, activation="relu", name="latent_space")(inp_idec)
    clust_out = ClusteringLayer(n_clusters=2, name="clustering")(latent_idec)
    recon_out = keras.layers.Dense(4, activation="linear", name="recon")(latent_idec)
    idec_model = keras.Model(inputs=inp_idec, outputs=[clust_out, recon_out])
    idec_path = tmp_path / f"idec_{uuid.uuid4().hex[:6]}.keras"
    idec_model.save(str(idec_path))
    idec_model_id = f"idec-{uuid.uuid4().hex[:8]}"
    now = datetime.now(timezone.utc).isoformat()
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO models (id, project_id, name, task_type, graph_json, summary_json, weights_path, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (idec_model_id, proj_id, "PassthroughIDEC", "idec_clustering", "{}", "{}", str(idec_path), now, now),
        )
        conn.commit()

    # 3. FeatureExtractor.extract_features -> GET /api/features/{feat_id}/export_csv (WITHOUT extra_cols)
    feat_res = FeatureExtractor.extract_features(
        project_id=proj_id,
        model_id=model_id,
        dataset_id=proc_ds_id,
        layer_name=layer_name,
    )
    feat_id = feat_res["feature_id"]
    with get_db_connection() as conn:
        feat_row = conn.execute("SELECT file_path FROM features WHERE id = ?", (feat_id,)).fetchone()
    with np.load(feat_row["file_path"], allow_pickle=False) as fnpz:
        assert json.loads(str(fnpz["export_only_columns_json"].item())) == expected_eo_cols
        f_extra = json.loads(str(fnpz["extra_columns_json"].item()))
        for eo_col in expected_eo_cols:
            assert eo_col in f_extra and len(f_extra[eo_col]) == 4

    r_feat_csv = client.get(f"/api/features/{feat_id}/export_csv")
    assert r_feat_csv.status_code == 200
    df_feat = pd.read_csv(io.StringIO(r_feat_csv.text), dtype=str)
    assert list(df_feat.columns[:5]) == ["input_id"] + expected_eo_cols
    _assert_eo_alignment(df_feat, "input_id", proc_ids, proc_mode, proc_isotope, proc_voltage, proc_operator)

    # Also verify feature values match model submodel outputs on proc_ds_id signals row-for-row
    proc_data, _, _ = DataManager.load_dataset_arrays(proc_ds_id)
    with get_db_connection() as conn:
        cls_weights_path = conn.execute("SELECT weights_path FROM models WHERE id = ?", (model_id,)).fetchone()["weights_path"]
    cls_model = keras.models.load_model(cls_weights_path)
    sub_model = keras.Model(inputs=cls_model.inputs, outputs=cls_model.get_layer(layer_name).output)
    expected_feats = sub_model.predict(proc_data, verbose=0)
    feat_cols = [c for c in df_feat.columns if c.startswith(f"{layer_name}_")]
    np.testing.assert_allclose(df_feat[feat_cols].astype(float).to_numpy(), expected_feats, atol=1e-5)

    # Save features as dataset -> metadata & csv export retain export_only columns
    saved_feat_ds = FeatureExtractor.save_as_dataset(feat_id, custom_name="PassthroughFeatDS")
    saved_feat_ds_id = saved_feat_ds["dataset_id"]
    assert saved_feat_ds["metadata"]["export_only_columns"] == expected_eo_cols
    assert DataManager.get_export_only_columns(saved_feat_ds_id) == expected_eo_cols
    r_saved_feat_csv = client.get(f"/api/data/{saved_feat_ds_id}/export_csv")
    assert r_saved_feat_csv.status_code == 200
    df_saved_feat = pd.read_csv(io.StringIO(r_saved_feat_csv.text), dtype=str)
    _assert_eo_alignment(df_saved_feat, "input_id", proc_ids, proc_mode, proc_isotope, proc_voltage, proc_operator)

    # 4a. Clustering on processed dataset -> GET /api/clustering/{clus_id}/export_csv (WITHOUT extra_cols)
    cl_ds = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="dataset",
        source_id=proc_ds_id,
        algorithm="kmeans",
        n_clusters=2,
    )
    r_cl_ds = client.get(f"/api/clustering/{cl_ds['clustering_id']}/export_csv")
    assert r_cl_ds.status_code == 200
    df_cl_ds = pd.read_csv(io.StringIO(r_cl_ds.text), dtype=str)
    assert list(df_cl_ds.columns[:5]) == ["input_id"] + expected_eo_cols
    _assert_eo_alignment(df_cl_ds, "input_id", proc_ids, proc_mode, proc_isotope, proc_voltage, proc_operator)
    assert df_cl_ds["ground_truth"].astype(int).tolist() == proc_labels

    # 4b. Clustering on extracted features -> GET /api/clustering/{clus_id}/export_csv (WITHOUT extra_cols)
    cl_feat = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="features",
        source_id=feat_id,
        algorithm="kmeans",
        n_clusters=2,
    )
    r_cl_feat = client.get(f"/api/clustering/{cl_feat['clustering_id']}/export_csv")
    assert r_cl_feat.status_code == 200
    df_cl_feat = pd.read_csv(io.StringIO(r_cl_feat.text), dtype=str)
    assert list(df_cl_feat.columns[:5]) == ["input_id"] + expected_eo_cols
    _assert_eo_alignment(df_cl_feat, "input_id", proc_ids, proc_mode, proc_isotope, proc_voltage, proc_operator)
    assert df_cl_feat["ground_truth"].astype(int).tolist() == proc_labels

    # 5. GET /api/training/predict_csv/{model_id}/{ds_id} (WITHOUT extra_cols) on both proc_ds_id and ds_id
    r_pred_proc = client.get(f"/api/training/predict_csv/{model_id}/{proc_ds_id}")
    assert r_pred_proc.status_code == 200
    df_pred_proc = pd.read_csv(io.StringIO(r_pred_proc.text), dtype=str)
    assert list(df_pred_proc.columns[:5]) == ["input_id"] + expected_eo_cols
    _assert_eo_alignment(df_pred_proc, "input_id", proc_ids, proc_mode, proc_isotope, proc_voltage, proc_operator)
    assert df_pred_proc["ground_truth"].astype(int).tolist() == proc_labels
    expected_probs = cls_model.predict(proc_data, verbose=0)
    np.testing.assert_allclose(df_pred_proc[["prob_class_0", "prob_class_1"]].astype(float).to_numpy(), expected_probs, atol=1e-5)

    r_pred_reg = client.get(f"/api/training/predict_csv/{model_id}/{ds_id}")
    assert r_pred_reg.status_code == 200
    df_pred_reg = pd.read_csv(io.StringIO(r_pred_reg.text), dtype=str)
    assert list(df_pred_reg.columns[:5]) == ["input_id"] + expected_eo_cols
    _assert_eo_alignment(df_pred_reg, "input_id", reg_ids, reg_mode, reg_isotope, reg_voltage, reg_operator)

    # 6. GET /api/models/{idec_model_id}/idec_probabilities/{ds_id}/export_csv (WITHOUT extra_cols) on both proc_ds_id and ds_id
    r_idec_proc = client.get(f"/api/models/{idec_model_id}/idec_probabilities/{proc_ds_id}/export_csv")
    assert r_idec_proc.status_code == 200
    df_idec_proc = pd.read_csv(io.StringIO(r_idec_proc.text), dtype=str)
    assert list(df_idec_proc.columns[:5]) == ["Input_ID"] + expected_eo_cols
    _assert_eo_alignment(df_idec_proc, "Input_ID", proc_ids, proc_mode, proc_isotope, proc_voltage, proc_operator)
    assert "Cluster_0_Prob" in df_idec_proc.columns and "Cluster_1_Prob" in df_idec_proc.columns

    r_idec_reg = client.get(f"/api/models/{idec_model_id}/idec_probabilities/{ds_id}/export_csv")
    assert r_idec_reg.status_code == 200
    df_idec_reg = pd.read_csv(io.StringIO(r_idec_reg.text), dtype=str)
    assert list(df_idec_reg.columns[:5]) == ["Input_ID"] + expected_eo_cols
    _assert_eo_alignment(df_idec_reg, "Input_ID", reg_ids, reg_mode, reg_isotope, reg_voltage, reg_operator)

    # 7. Verify sample_limit truncation + extra_cols deduplication across feature/clustering/predict/IDEC exports
    feat_lim = FeatureExtractor.extract_features(
        project_id=proj_id,
        model_id=model_id,
        dataset_id=proc_ds_id,
        layer_name=layer_name,
        sample_limit=3,
    )
    feat_lim_id = feat_lim["feature_id"]
    r_feat_lim = client.get(f"/api/features/{feat_lim_id}/export_csv")
    assert r_feat_lim.status_code == 200
    df_feat_lim = pd.read_csv(io.StringIO(r_feat_lim.text), dtype=str)
    assert list(df_feat_lim.columns[:5]) == ["input_id"] + expected_eo_cols
    _assert_eo_alignment(df_feat_lim, "input_id", proc_ids[:3], proc_mode[:3], proc_isotope[:3], proc_voltage[:3], proc_operator[:3])

    cl_lim = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="features",
        source_id=feat_lim_id,
        algorithm="kmeans",
        n_clusters=2,
    )
    r_cl_lim = client.get(f"/api/clustering/{cl_lim['clustering_id']}/export_csv?extra_cols=source,mode")
    assert r_cl_lim.status_code == 200
    df_cl_lim = pd.read_csv(io.StringIO(r_cl_lim.text), dtype=str)
    assert list(df_cl_lim.columns[:6]) == ["input_id"] + expected_eo_cols + ["source"]
    _assert_eo_alignment(df_cl_lim, "input_id", proc_ids[:3], proc_mode[:3], proc_isotope[:3], proc_voltage[:3], proc_operator[:3])
    assert df_cl_lim["source"].tolist() == ["BKG_Cs137_6000V", "SIG_Co60_8000V", "SIG_Eu152_7500V"]


