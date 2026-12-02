import time
import json
import csv
import io
import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from fastapi.testclient import TestClient

from app.main import app
from app.core.database import init_database, ensure_default_project, get_db_connection
from app.core.config import DATASETS_DIR, MODELS_DIR
from app.services.data_manager import DataManager
from app.services.keras_model_builder import KerasModelBuilder
from app.services.training_service import TrainingService
from app.services.feature_extraction import FeatureExtractor


@pytest.fixture(autouse=True)
def setup_db():
    init_database()
    ensure_default_project()


def test_real_keras_training_on_dataset(tmp_path):
    # 1. Create a reproducible mini dataset (20 samples x 64 points, binary classification)
    np.random.seed(42)
    X = np.random.randn(24, 64).astype(np.float32)
    # class 1 has positive mean, class 0 has negative mean
    X[12:] += 2.0
    y = np.array([0] * 12 + [1] * 12, dtype=np.int32)

    csv_path = tmp_path / "train_data.csv"
    df = pd.DataFrame(X)
    df["label"] = y
    df.to_csv(csv_path, index=False)

    proj = ensure_default_project()
    proj_id = proj["id"]

    ds_record = DataManager.register_dataset(
        project_id=proj_id,
        name="Mini Train Set",
        source_path=csv_path,
        has_header=True,
        label_col="label"
    )

    # 2. Build a real Keras model (Input -> Dense -> Dense)
    graph = {
        "nodes": [
            {"id": "1", "type": "input", "properties": {"shape": "64"}},
            {"id": "2", "type": "dense", "properties": {"units": 16, "activation": "relu"}},
            {"id": "3", "type": "dense", "properties": {"units": 2, "activation": "softmax"}}
        ],
        "links": [
            ["l1", "1", 0, "2", 0],
            ["l2", "2", 0, "3", 0]
        ]
    }

    model, summary = KerasModelBuilder.build_model(graph)
    compiled_model = KerasModelBuilder.compile_model(
        model, optimizer="adam", learning_rate=0.01, loss="sparse_categorical_crossentropy"
    )

    model_dir = tmp_path / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "test_model.keras"
    compiled_model.save(str(model_path))

    # Register in DB
    model_id = "test-model-id"
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO models (
                id, project_id, name, task_type, graph_json, summary_json,
                weights_path, trainable_params, non_trainable_params, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'), datetime('now'))
            """,
            (model_id, proj_id, "Test Model", "classification", "{}", "{}", str(model_path), 100, 0)
        )
        conn.commit()

    # 3. Launch training
    config = {
        "epochs": 5,
        "batch_size": 8,
        "learning_rate": 0.01,
        "val_split": 0.25,
        "shuffle": True,
        "early_stopping": False
    }

    job = TrainingService.start_training(
        project_id=proj_id,
        model_id=model_id,
        dataset_id=ds_record["id"],
        config=config
    )

    assert job.status in ("pending", "running")

    # Wait for completion (worker thread join)
    if job.thread is not None:
        job.thread.join(timeout=30.0)

    assert job.status == "completed"
    assert "loss" in job.history
    assert len(job.history["loss"]) == 5
    # Check that training loss decreased
    assert job.history["loss"][-1] <= job.history["loss"][0] + 0.1

    # Check evaluation metrics
    assert job.evaluation is not None
    assert "accuracy" in job.evaluation
    assert "confusion_matrix" in job.evaluation


def test_training_with_nan_data_and_json_safety(tmp_path):
    # Create dataset with NaNs in row 0
    np.random.seed(42)
    X = np.random.randn(20, 32).astype(np.float32)
    X[0, :] = np.nan  # Corrupted row 0

    csv_path = tmp_path / "nan_data.csv"
    pd.DataFrame(X).to_csv(csv_path, index=False)

    proj = ensure_default_project()
    proj_id = proj["id"]

    ds_record = DataManager.register_dataset(
        project_id=proj_id,
        name="NaN Test Dataset",
        source_path=csv_path,
        has_header=True
    )

    graph = {
        "nodes": [
            {"id": "1", "type": "input", "properties": {"shape": "32"}},
            {"id": "2", "type": "dense", "properties": {"units": 16, "activation": "relu"}},
            {"id": "3", "type": "dense", "properties": {"units": 32, "activation": "linear"}}
        ],
        "links": [
            ["l1", "1", 0, "2", 0],
            ["l2", "2", 0, "3", 0]
        ]
    }
    model, _ = KerasModelBuilder.build_model(graph)
    compiled = KerasModelBuilder.compile_model(model, optimizer="adam", learning_rate=0.01, loss="mse")
    model_path = tmp_path / "nan_model.keras"
    compiled.save(str(model_path))

    import json
    model_id = "nan-test-model"
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO models (
                id, project_id, name, task_type, graph_json, summary_json,
                weights_path, trainable_params, non_trainable_params, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'), datetime('now'))
            """,
            (model_id, proj_id, "NaN Model", "regression", json.dumps(graph), "{}", str(model_path), 500, 0)
        )
        conn.commit()

    job = TrainingService.start_training(
        project_id=proj_id,
        model_id=model_id,
        dataset_id=ds_record["id"],
        config={"epochs": 3, "batch_size": 8, "learning_rate": 0.01}
    )
    if job.thread is not None:
        job.thread.join(timeout=30.0)

    # Job must complete without crashing, and job.to_dict() must be 100% JSON compliant
    dict_repr = job.to_dict()
    assert dict_repr is not None
    # Verify strict JSON compliance without allow_nan
    json_str = json.dumps(dict_repr, allow_nan=False)
    assert json_str is not None
    assert dict_repr["status"] in ("completed", "failed")


def test_hybrid_model_multi_input_training_resume_freeze_and_predict_csv(tmp_path):
    # 1. Setup multi-input dataset (Sequence + Tabular)
    np.random.seed(42)
    n_samples = 24
    X_seq = np.random.randn(n_samples, 64, 1).astype(np.float32)
    X_tab = np.random.randn(n_samples, 8).astype(np.float32)
    # class 1 has higher values
    X_seq[12:] += 1.5
    X_tab[12:] += 1.0
    y = np.array([0] * 12 + [1] * 12, dtype=np.int32)
    sample_ids = [f"sample_pt_{i:03d}" for i in range(n_samples)]

    proj = ensure_default_project()
    proj_id = proj["id"]

    ds_dir = tmp_path / "datasets"
    ds_dir.mkdir(parents=True, exist_ok=True)
    npz_path = ds_dir / "hybrid_test.npz"
    np.savez_compressed(
        str(npz_path),
        X_seq=X_seq,
        X_tabular=X_tab,
        labels=y,
        sample_ids=np.array(sample_ids)
    )

    dataset_id = "hybrid-dataset-01"
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO datasets (
                id, project_id, name, file_path, file_format, row_count, col_count,
                has_header, label_col, created_at, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'), ?)
            """,
            (dataset_id, proj_id, "Hybrid Multi-Input Dataset", str(npz_path), "npz", n_samples, 72, 0, "labels", "{}")
        )
        conn.commit()

    # 2. Build Multi-Branch Hybrid Model with custom layer names
    graph = {
        "nodes": [
            {"id": "seq_in", "type": "input", "properties": {"shape": "64, 1", "input_source": "sequence", "custom_name": "Seq_Input"}},
            {"id": "cnn", "type": "conv1d", "properties": {"filters": 8, "kernel_size": 3, "custom_name": "Conv1D_Ozellik_Cikarici"}},
            {"id": "pool", "type": "maxpooling1d", "properties": {"pool_size": 2, "custom_name": "Havuzlama"}},
            {"id": "tab_in", "type": "input", "properties": {"shape": "8", "input_source": "tabular", "custom_name": "Tab_Input"}},
            {"id": "dense_tab", "type": "dense", "properties": {"units": 8, "custom_name": "Tabular_Dense"}},
            {"id": "concat", "type": "concatenate", "properties": {"axis": -1, "custom_name": "Birlesim_Katmani"}},
            {"id": "out", "type": "dense", "properties": {"units": 2, "activation": "softmax", "custom_name": "Siniflandirici"}}
        ],
        "links": [
            ["l1", "seq_in", 0, "cnn", 0],
            ["l2", "cnn", 0, "pool", 0],
            ["l3", "tab_in", 0, "dense_tab", 0],
            ["l4", "pool", 0, "concat", 0],
            ["l5", "dense_tab", 0, "concat", 1],
            ["l6", "concat", 0, "out", 0]
        ]
    }

    model, summary = KerasModelBuilder.build_model(graph)
    compiled = KerasModelBuilder.compile_model(model, optimizer="adam", learning_rate=0.01, loss="sparse_categorical_crossentropy")

    model_dir = tmp_path / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "hybrid_model.keras"
    compiled.save(str(model_path))

    model_id = "hybrid-model-01"
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO models (
                id, project_id, name, task_type, graph_json, summary_json,
                weights_path, trainable_params, non_trainable_params, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'), datetime('now'))
            """,
            (model_id, proj_id, "Hybrid CNN-Tabular Model", "classification", json.dumps(graph), json.dumps(summary), str(model_path), summary["trainable_params"], summary["non_trainable_params"])
        )
        conn.commit()

    # 3. Test TrainingService.prepare_model_inputs helper
    prep_X, prep_y, prep_rec = TrainingService.prepare_model_inputs(model, dataset_id)
    assert isinstance(prep_X, list)
    assert len(prep_X) == 2
    assert prep_X[0].shape == (n_samples, 64, 1)
    assert prep_X[1].shape == (n_samples, 8)
    assert prep_y.shape == (n_samples,)
    assert prep_rec["sample_ids"] == sample_ids

    # 4. Phase 1 Training (Initial 3 Epochs)
    initial_config = {
        "epochs": 3,
        "batch_size": 8,
        "learning_rate": 0.01,
        "val_split": 0.25,
        "shuffle": True,
        "early_stopping": False
    }

    job1 = TrainingService.start_training(
        project_id=proj_id,
        model_id=model_id,
        dataset_id=dataset_id,
        config=initial_config
    )
    if job1.thread is not None:
        job1.thread.join(timeout=30.0)

    assert job1.status == "completed"
    assert "loss" in job1.history
    assert len(job1.history["loss"]) == 3

    # 5. Layer Freezing Endpoint test
    client = TestClient(app)
    freeze_resp = client.post(
        f"/api/models/{model_id}/freeze",
        json={"frozen_layers": ["Conv1D_Ozellik_Cikarici"], "learning_rate": 0.001, "optimizer": "adam"}
    )
    assert freeze_resp.status_code == 200
    freeze_data = freeze_resp.json()
    assert freeze_data["success"] is True
    assert freeze_data["non_trainable_params"] > 0

    # Load frozen model to verify layer trainable state
    import keras
    frozen_model = keras.models.load_model(str(model_path))
    cnn_l = frozen_model.get_layer("Conv1D_Ozellik_Cikarici")
    assert cnn_l.trainable is False
    cnn_weights_before_resume = [w.copy() for w in cnn_l.get_weights()]

    dense_l = frozen_model.get_layer("Siniflandirici")
    assert dense_l.trainable is True
    dense_weights_before_resume = [w.copy() for w in dense_l.get_weights()]

    # 6. Resume Training Test (resume=True for 2 additional epochs)
    resume_config = {
        "epochs": 2,
        "batch_size": 8,
        "learning_rate": 0.005,
        "val_split": 0.25,
        "resume": True,
        "frozen_layers": ["Conv1D_Ozellik_Cikarici"]
    }

    job2 = TrainingService.start_training(
        project_id=proj_id,
        model_id=model_id,
        dataset_id=dataset_id,
        config=resume_config
    )
    if job2.thread is not None:
        job2.thread.join(timeout=30.0)

    assert job2.status == "completed"
    assert "loss" in job2.history
    # Continuous history curve: 3 original + 2 resumed = 5 epochs!
    assert len(job2.history["loss"]) == 5

    # Verify weights on frozen layer remained untouched while trainable layer changed
    reloaded_model = keras.models.load_model(str(model_path))
    cnn_weights_after = reloaded_model.get_layer("Conv1D_Ozellik_Cikarici").get_weights()
    for w_b, w_a in zip(cnn_weights_before_resume, cnn_weights_after):
        assert np.allclose(w_b, w_a), "Frozen layer weights must not change during training!"

    dense_weights_after = reloaded_model.get_layer("Siniflandirici").get_weights()
    # At least some trainable weights should differ after training
    assert not all(np.allclose(wb, wa) for wb, wa in zip(dense_weights_before_resume, dense_weights_after)), "Trainable layer weights should update!"

    # 7. Batch Prediction CSV Endpoint Test
    csv_resp = client.get(f"/api/training/predict_csv/{model_id}/{dataset_id}")
    assert csv_resp.status_code == 200
    assert "text/csv" in csv_resp.headers["content-type"]

    csv_reader = csv.reader(io.StringIO(csv_resp.text))
    rows = list(csv_reader)
    assert len(rows) == n_samples + 1  # 1 header + 24 sample rows

    header = rows[0]
    assert header[0] == "input_id"
    assert "predicted_class" in header
    assert "ground_truth" in header
    assert "prob_class_0" in header
    assert "prob_class_1" in header

    for i, row in enumerate(rows[1:]):
        assert row[0] == sample_ids[i]
        assert row[1] in ("0", "1")
        assert row[2] in ("0", "1")
        prob0 = float(row[3])
        prob1 = float(row[4])
        assert np.isclose(prob0 + prob1, 1.0, atol=1e-3)

    # 8. FeatureExtractor on Multi-Input Hybrid Model
    feat_cnn = FeatureExtractor.extract_features(
        project_id=proj_id,
        model_id=model_id,
        dataset_id=dataset_id,
        layer_name="Conv1D_Ozellik_Cikarici"
    )
    assert feat_cnn["sample_count"] == n_samples
    features_mat, _, _ = FeatureExtractor.load_feature_matrix(feat_cnn["feature_id"])
    assert features_mat.shape[0] == n_samples

    feat_concat = FeatureExtractor.extract_features(
        project_id=proj_id,
        model_id=model_id,
        dataset_id=dataset_id,
        layer_name="Birlesim_Katmani"
    )
    assert feat_concat["sample_count"] == n_samples
    features_concat_mat, _, _ = FeatureExtractor.load_feature_matrix(feat_concat["feature_id"])
    assert features_concat_mat.shape[0] == n_samples


def test_dataset_io_schema_endpoint(tmp_path):
    # Setup dataset
    np.random.seed(42)
    n_samples, seq_len = 20, 128
    X = np.sin(np.linspace(0, 4 * np.pi, seq_len))[np.newaxis, :] + np.random.randn(n_samples, seq_len) * 0.1
    y = np.array([0] * 10 + [1] * 10, dtype=np.int32)

    proj = ensure_default_project()
    proj_id = proj["id"]

    ds_dir = tmp_path / "datasets"
    ds_dir.mkdir(parents=True, exist_ok=True)
    npz_path = ds_dir / "schema_test.npz"
    np.savez_compressed(str(npz_path), data=X.astype(np.float32), labels=y, sample_ids=np.array([f"s_{i}" for i in range(n_samples)]))

    dataset_id = "schema-test-dataset-01"
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO datasets (
                id, project_id, name, file_path, file_format, row_count, col_count,
                has_header, label_col, created_at, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'), ?)
            """,
            (dataset_id, proj_id, "IO Schema Test Dataset", str(npz_path), "npz", n_samples, seq_len, 0, "labels", "{}")
        )
        conn.commit()

    client = TestClient(app)
    resp = client.get(f"/api/data/{dataset_id}/io_schema")
    assert resp.status_code == 200
    data = resp.json()

    assert data["dataset_id"] == dataset_id
    assert data["row_count"] == n_samples
    assert data["seq_len"] == seq_len
    assert data["has_labels"] is True
    assert data["n_classes"] == 2
    assert len(data["available_signal_channels"]) == 7
    channel_ids = [c["id"] for c in data["available_signal_channels"]]
    assert "raw" in channel_ids
    assert "derivative_1" in channel_ids
    assert "derivative_2" in channel_ids
    assert "region_mask" in channel_ids
    assert "envelope_rms" in channel_ids
    assert "rolling_mean" in channel_ids
    assert "fft_magnitude" in channel_ids

    assert len(data["available_target_sources"]) == 5
    target_ids = [t["id"] for t in data["available_target_sources"]]
    assert "reconstruction" in target_ids
    assert "region_labels" in target_ids
    assert "label_class" in target_ids


def test_multichannel_1d_cnn_derived_training_and_region_mask(tmp_path):
    # Setup test signal with clear events/peaks
    np.random.seed(42)
    n_samples, seq_len = 24, 64
    t = np.linspace(0, 2 * np.pi, seq_len)
    X = np.zeros((n_samples, seq_len), dtype=np.float32)
    for i in range(n_samples):
        X[i] = np.sin(t * (i % 3 + 1))
        # Add peak event in center
        X[i, 28:36] += 3.0

    y = np.array([i % 2 for i in range(n_samples)], dtype=np.int32)

    proj = ensure_default_project()
    proj_id = proj["id"]

    ds_dir = tmp_path / "datasets"
    ds_dir.mkdir(parents=True, exist_ok=True)
    npz_path = ds_dir / "derived_channels_test.npz"
    np.savez_compressed(str(npz_path), data=X, labels=y, sample_ids=np.array([f"s_{i}" for i in range(n_samples)]))

    dataset_id = "derived-channels-ds-01"
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO datasets (
                id, project_id, name, file_path, file_format, row_count, col_count,
                has_header, label_col, created_at, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'), ?)
            """,
            (dataset_id, proj_id, "Derived Channels Dataset", str(npz_path), "npz", n_samples, seq_len, 0, "labels", "{}")
        )
        conn.commit()

    # Model with 3 channels: raw, derivative_1, region_mask
    graph = {
        "nodes": [
            {
                "id": "1",
                "type": "input",
                "properties": {
                    "shape": f"{seq_len}, 1",
                    "channels": ["raw", "derivative_1", "region_mask"],
                    "normalize_channels": True
                }
            },
            {"id": "2", "type": "conv1d", "properties": {"filters": 8, "kernel_size": 3, "activation": "relu"}},
            {"id": "3", "type": "global_maxpooling1d", "properties": {}},
            {"id": "4", "type": "dense", "properties": {"units": 2, "activation": "softmax"}},
            {"id": "5", "type": "output", "properties": {"activation": "softmax", "target_source": "label_class"}}
        ],
        "links": [
            ["l1", "1", 0, "2", 0],
            ["l2", "2", 0, "3", 0],
            ["l3", "3", 0, "4", 0],
            ["l4", "4", 0, "5", 0]
        ]
    }

    model, summary = KerasModelBuilder.build_model(graph)
    compiled = KerasModelBuilder.compile_model(model, optimizer="adam", learning_rate=0.01)

    model_dir = tmp_path / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "derived_model.keras"
    compiled.save(str(model_path))

    model_id = "derived-channels-model-01"
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO models (
                id, project_id, name, task_type, graph_json, summary_json,
                weights_path, trainable_params, non_trainable_params, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'), datetime('now'))
            """,
            (model_id, proj_id, "Derived 1D-CNN Model", "classification", json.dumps(graph), json.dumps(summary), str(model_path), 500, 0)
        )
        conn.commit()

    # Test prepare_model_inputs generates (24, 64, 3)
    prep = TrainingService.prepare_model_inputs(model, dataset_id)
    assert prep.X.shape == (n_samples, seq_len, 3)

    # Launch training
    job = TrainingService.start_training(
        project_id=proj_id,
        model_id=model_id,
        dataset_id=dataset_id,
        config={"epochs": 3, "batch_size": 8, "learning_rate": 0.01}
    )
    if job.thread is not None:
        job.thread.join(timeout=30.0)

    assert job.status == "completed"
    assert "loss" in job.history
    assert len(job.history["loss"]) == 3


def test_separate_datasets_per_input_and_output_training(tmp_path):
    # Setup 3 distinct datasets:
    # Dataset A (Raw signal): shape (20, 64)
    # Dataset B (1st derivative): shape (20, 64)
    # Dataset C (Regional labels target): shape (20, 64)
    np.random.seed(42)
    n_samples, seq_len = 20, 64
    raw_sig = np.random.randn(n_samples, seq_len).astype(np.float32)
    d1_sig = np.gradient(raw_sig, axis=1).astype(np.float32)
    mask_sig = (np.abs(raw_sig) > 1.2).astype(np.float32)

    proj = ensure_default_project()
    proj_id = proj["id"]
    ds_dir = tmp_path / "datasets"
    ds_dir.mkdir(parents=True, exist_ok=True)

    path_a = ds_dir / "ds_a.npz"
    path_b = ds_dir / "ds_b.npz"
    path_c = ds_dir / "ds_c.npz"

    np.savez_compressed(str(path_a), data=raw_sig, sample_ids=np.array([f"s_{i}" for i in range(n_samples)]))
    np.savez_compressed(str(path_b), data=d1_sig, sample_ids=np.array([f"s_{i}" for i in range(n_samples)]))
    np.savez_compressed(str(path_c), data=mask_sig, sample_ids=np.array([f"s_{i}" for i in range(n_samples)]))

    ds_id_a, ds_id_b, ds_id_c = "ds-raw-a", "ds-d1-b", "ds-mask-c"
    with get_db_connection() as conn:
        for ds_id, path_f, name_f in [
            (ds_id_a, path_a, "Raw Dataset"),
            (ds_id_b, path_b, "D1 Dataset"),
            (ds_id_c, path_c, "Mask Dataset")
        ]:
            conn.execute(
                """
                INSERT OR REPLACE INTO datasets (
                    id, project_id, name, file_path, file_format, row_count, col_count,
                    has_header, label_col, created_at, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'), ?)
                """,
                (ds_id, proj_id, name_f, str(path_f), "npz", n_samples, seq_len, 0, None, "{}")
            )
        conn.commit()

    # Build 2-Input model: Input A (ds_id_a) + Input B (ds_id_b) -> Concatenate(axis=-1) -> Conv1D -> Output (ds_id_c)
    graph = {
        "nodes": [
            {"id": "in_a", "type": "input", "properties": {"shape": f"{seq_len}, 1", "dataset_id": ds_id_a, "custom_name": "In_Raw"}},
            {"id": "in_b", "type": "input", "properties": {"shape": f"{seq_len}, 1", "dataset_id": ds_id_b, "custom_name": "In_D1"}},
            {"id": "concat", "type": "concatenate", "properties": {"axis": -1, "custom_name": "Channel_Merge"}},
            {"id": "conv", "type": "conv1d", "properties": {"filters": 8, "kernel_size": 3, "activation": "relu"}},
            {"id": "out_conv", "type": "conv1d", "properties": {"filters": 1, "kernel_size": 1, "activation": "sigmoid"}},
            {"id": "out", "type": "output", "properties": {"activation": "sigmoid", "target_source": "region_labels", "dataset_id": ds_id_c}}
        ],
        "links": [
            ["l1", "in_a", 0, "concat", 0],
            ["l2", "in_b", 0, "concat", 1],
            ["l3", "concat", 0, "conv", 0],
            ["l4", "conv", 0, "out_conv", 0],
            ["l5", "out_conv", 0, "out", 0]
        ]
    }

    model, summary = KerasModelBuilder.build_model(graph)
    compiled = KerasModelBuilder.compile_model(model, optimizer="adam", learning_rate=0.01)

    model_dir = tmp_path / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "separate_datasets_model.keras"
    compiled.save(str(model_path))

    model_id = "sep-datasets-model-01"
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO models (
                id, project_id, name, task_type, graph_json, summary_json,
                weights_path, trainable_params, non_trainable_params, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'), datetime('now'))
            """,
            (model_id, proj_id, "Separate Datasets 1D-CNN Model", "regression", json.dumps(graph), json.dumps(summary), str(model_path), 500, 0)
        )
        conn.commit()

    # Test prepare_model_inputs loads from each respective dataset
    prep = TrainingService.prepare_model_inputs(model, ds_id_a)
    assert isinstance(prep.X, list)
    assert len(prep.X) == 2
    assert prep.X[0].shape == (n_samples, seq_len, 1)
    assert prep.X[1].shape == (n_samples, seq_len, 1)
    # Output target loaded from dataset C (mask)
    assert prep.y.shape == (n_samples, seq_len, 1)

    # Launch training
    job = TrainingService.start_training(
        project_id=proj_id,
        model_id=model_id,
        dataset_id=ds_id_a,
        config={"epochs": 3, "batch_size": 8, "learning_rate": 0.01}
    )
    if job.thread is not None:
        job.thread.join(timeout=30.0)

    assert job.status == "completed"
    assert "loss" in job.history
    assert len(job.history["loss"]) == 3


def test_lstm_autoencoder_training_loss_and_accuracy(tmp_path):
    """
    Builds a genuine 3D LSTM Autoencoder directly with Keras layers, saves it,
    trains via TrainingService.start_training with val_split=0.25, and verifies
    decreasing MSE loss, bounded R^2 accuracy > 0.0, and intra-epoch progress fields.
    """
    import keras
    from keras import layers

    keras.utils.set_random_seed(42)
    np.random.seed(42)

    n_samples, seq_len = 32, 32
    t = np.linspace(0, 2 * np.pi, seq_len, dtype=np.float32)
    X = np.zeros((n_samples, seq_len), dtype=np.float32)
    y_labels = np.zeros(n_samples, dtype=np.int32)
    for i in range(n_samples):
        if i % 2 == 0:
            X[i] = 1.0 + 0.8 * np.sin(t)
            y_labels[i] = 0
        else:
            X[i] = -1.0 + 0.8 * np.cos(t)
            y_labels[i] = 1

    csv_path = tmp_path / "lstm_ae_signals.csv"
    df = pd.DataFrame(X)
    df["label"] = y_labels
    df.to_csv(csv_path, index=False)

    proj = ensure_default_project()
    proj_id = proj["id"]
    ds_record = DataManager.register_dataset(
        project_id=proj_id,
        name="LSTM AE Synthetic Signals",
        source_path=csv_path,
        has_header=True,
        label_col="label",
    )

    inp = keras.Input(shape=(32, 1), name="signal_input")
    x = layers.LSTM(16, return_sequences=True, name="enc_lstm_1")(inp)
    x = layers.LSTM(8, name="enc_lstm_2")(x)
    x = layers.RepeatVector(32, name="repeat_vec")(x)
    x = layers.LSTM(8, return_sequences=True, name="dec_lstm_1")(x)
    x = layers.LSTM(16, return_sequences=True, name="dec_lstm_2")(x)
    out = layers.TimeDistributed(layers.Dense(1, activation="linear"), name="recon_out")(x)
    lstm_ae = keras.Model(inputs=inp, outputs=out, name="LSTM_Autoencoder")
    # Deliberately compile with wrong metrics=['accuracy'] and low lr to confirm TrainingService recompiles properly
    lstm_ae.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-5), loss="mse", metrics=["accuracy"])

    model_dir = tmp_path / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "lstm_ae.keras"
    lstm_ae.save(str(model_path))

    model_id = "lstm-ae-test-model-01"
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO models (
                id, project_id, name, task_type, graph_json, summary_json,
                weights_path, trainable_params, non_trainable_params, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'), datetime('now'))
            """,
            (model_id, proj_id, "LSTM Autoencoder", "reconstruction", "{}", "{}", str(model_path), int(lstm_ae.count_params()), 0),
        )
        conn.commit()

    job = TrainingService.start_training(
        project_id=proj_id,
        model_id=model_id,
        dataset_id=ds_record["id"],
        config={
            "epochs": 4,
            "batch_size": 8,
            "learning_rate": 0.02,
            "optimizer": "adam",
            "val_split": 0.25,
            "shuffle": True,
            "early_stopping": False,
        },
    )
    if job.thread is not None:
        job.thread.join(timeout=60.0)

    assert job.status == "completed", f"LSTM-AE training failed: {job.error_message}"
    assert len(job.history["loss"]) == 4
    assert len(job.history["val_loss"]) == 4
    assert len(job.history["accuracy"]) == 4
    assert len(job.history["val_accuracy"]) == 4
    assert job.history["loss"][-1] < job.history["loss"][0]
    assert max(job.history["accuracy"]) > 0.0
    assert all(0.0 <= a <= 1.0 for a in job.history["accuracy"])
    assert all(0.0 <= a <= 1.0 for a in job.history["val_accuracy"])

    # Verify intra-epoch progress fields are populated and serialized
    status_dict = job.to_dict()
    assert status_dict["current_batch"] > 0
    assert status_dict["total_batches"] == 3
    assert status_dict["live_loss"] is not None
    assert job.evaluation is not None
    assert "mse" in job.evaluation and "r2" in job.evaluation


def test_training_with_zero_val_split(tmp_path):
    """Verifies val_split=0.0 completes without UnboundLocalError and populates loss & accuracy."""
    np.random.seed(42)
    X = (np.linspace(0.0, 2.0, 16, dtype=np.float32)[None, :] + np.random.randn(20, 16).astype(np.float32) * 0.2)
    y_labels = np.array([i % 2 for i in range(20)], dtype=np.int32)

    csv_path = tmp_path / "zero_val_split.csv"
    df = pd.DataFrame(X)
    df["label"] = y_labels
    df.to_csv(csv_path, index=False)

    proj = ensure_default_project()
    proj_id = proj["id"]
    ds_record = DataManager.register_dataset(
        project_id=proj_id,
        name="Zero Val Split Dataset",
        source_path=csv_path,
        has_header=True,
        label_col="label",
    )

    graph = {
        "nodes": [
            {"id": "1", "type": "input", "properties": {"shape": "16"}},
            {"id": "2", "type": "dense", "properties": {"units": 8, "activation": "relu"}},
            {"id": "3", "type": "dense", "properties": {"units": 16, "activation": "linear"}},
        ],
        "links": [
            ["l1", "1", 0, "2", 0],
            ["l2", "2", 0, "3", 0],
        ],
    }
    model, summary = KerasModelBuilder.build_model(graph)
    compiled = KerasModelBuilder.compile_model(model, optimizer="adam", learning_rate=0.02, loss="mse")

    model_path = tmp_path / "zero_val_ae.keras"
    compiled.save(str(model_path))

    model_id = "zero-val-split-model-01"
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO models (
                id, project_id, name, task_type, graph_json, summary_json,
                weights_path, trainable_params, non_trainable_params, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'), datetime('now'))
            """,
            (model_id, proj_id, "Zero Val AE", "reconstruction", json.dumps(graph), json.dumps(summary), str(model_path), summary["trainable_params"], 0),
        )
        conn.commit()

    # Also verify prepare_model_inputs targets X (shape (20, 16)) rather than ds_labels for 2D reconstruction
    prep = TrainingService.prepare_model_inputs(model, ds_record["id"], model_record={"task_type": "reconstruction"})
    assert prep.y.shape == (20, 16)

    job = TrainingService.start_training(
        project_id=proj_id,
        model_id=model_id,
        dataset_id=ds_record["id"],
        config={
            "epochs": 4,
            "batch_size": 8,
            "learning_rate": 0.02,
            "val_split": 0.0,
            "early_stopping": False,
        },
    )
    if job.thread is not None:
        job.thread.join(timeout=30.0)

    assert job.status == "completed", f"Zero val_split training failed: {job.error_message}"
    assert "loss" in job.history and len(job.history["loss"]) == 4
    assert "accuracy" in job.history and len(job.history["accuracy"]) == 4
    assert all(0.0 <= a <= 1.0 for a in job.history["accuracy"])


def test_reconstruction_training_with_frozen_layers_keeps_r2_accuracy(tmp_path):
    """Verifies frozen layers / recompilation never overwrites R^2 reconstruction accuracy with 0.0."""
    import keras
    from keras import layers

    keras.utils.set_random_seed(42)
    np.random.seed(42)

    n_samples, seq_len = 24, 16
    t = np.linspace(0, 2 * np.pi, seq_len, dtype=np.float32)
    X = np.array([1.5 * np.sin(t) + (0.5 if i % 2 == 0 else -0.5) for i in range(n_samples)], dtype=np.float32)

    csv_path = tmp_path / "frozen_recon.csv"
    pd.DataFrame(X).to_csv(csv_path, index=False)

    proj = ensure_default_project()
    proj_id = proj["id"]
    ds_record = DataManager.register_dataset(
        project_id=proj_id,
        name="Frozen Recon Dataset",
        source_path=csv_path,
        has_header=True,
    )

    inp = keras.Input(shape=(seq_len, 1), name="sig_in")
    x = layers.Conv1D(4, 3, padding="same", activation="relu", name="frozen_conv")(inp)
    out = layers.TimeDistributed(layers.Dense(1, activation="linear"), name="trainable_head")(x)
    model = keras.Model(inputs=inp, outputs=out, name="FrozenReconModel")
    # Save with classification accuracy metric to ensure recompilation strips it
    model.compile(optimizer="adam", loss="mse", metrics=["accuracy"])

    frozen_weights_before = [w.copy() for w in model.get_layer("frozen_conv").get_weights()]
    head_weights_before = [w.copy() for w in model.get_layer("trainable_head").get_weights()]

    model_path = tmp_path / "frozen_recon.keras"
    model.save(str(model_path))

    model_id = "frozen-recon-model-01"
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO models (
                id, project_id, name, task_type, graph_json, summary_json,
                weights_path, trainable_params, non_trainable_params, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'), datetime('now'))
            """,
            (model_id, proj_id, "Frozen Recon AE", "reconstruction", "{}", "{}", str(model_path), int(model.count_params()), 0),
        )
        conn.commit()

    job = TrainingService.start_training(
        project_id=proj_id,
        model_id=model_id,
        dataset_id=ds_record["id"],
        config={
            "epochs": 5,
            "batch_size": 8,
            "learning_rate": 0.05,
            "optimizer": "adam",
            "metrics": ["accuracy"],
            "val_split": 0.25,
            "frozen_layers": ["frozen_conv"],
            "early_stopping": False,
        },
    )
    if job.thread is not None:
        job.thread.join(timeout=30.0)

    assert job.status == "completed", f"Frozen recon training failed: {job.error_message}"
    assert len(job.history["loss"]) == 5
    assert len(job.history["accuracy"]) == 5
    assert len(job.history["val_accuracy"]) == 5
    assert max(job.history["accuracy"]) > 0.0
    assert job.history["accuracy"][-1] > 0.0

    reloaded = keras.models.load_model(str(model_path))
    frozen_weights_after = reloaded.get_layer("frozen_conv").get_weights()
    head_weights_after = reloaded.get_layer("trainable_head").get_weights()
    for wb, wa in zip(frozen_weights_before, frozen_weights_after):
        assert np.allclose(wb, wa), "Frozen layer weights must remain unchanged"
    assert not all(np.allclose(wb, wa) for wb, wa in zip(head_weights_before, head_weights_after)), "Trainable layer weights must update"


def test_training_config_defaults_and_custom_layer_loading(tmp_path):
    """Verifies TrainingConfig.metrics defaults to None and custom_layer models load in training & predict_csv."""
    from app.schemas.training import TrainingConfig

    cfg = TrainingConfig(model_id="m1", dataset_id="d1")
    assert cfg.metrics is None

    custom_code = '''
import keras
from keras import layers

class ScaleShiftSignalLayer(layers.Layer):
    def __init__(self, factor=1.5, **kwargs):
        super().__init__(**kwargs)
        self.factor = float(factor)

    def build(self, input_shape):
        self.bias = self.add_weight(shape=(int(input_shape[-1]),), initializer="zeros", trainable=True, name="bias")
        super().build(input_shape)

    def call(self, inputs):
        return inputs * self.factor + self.bias

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"factor": self.factor})
        return cfg
'''
    graph = {
        "nodes": [
            {"id": "1", "type": "input", "properties": {"shape": "8"}},
            {"id": "2", "type": "custom_layer", "properties": {"class_name": "ScaleShiftSignalLayer", "factor": 2.0, "code": custom_code}},
            {"id": "3", "type": "dense", "properties": {"units": 8, "activation": "linear"}},
        ],
        "links": [
            ["l1", "1", 0, "2", 0],
            ["l2", "2", 0, "3", 0],
        ],
    }

    np.random.seed(42)
    X = np.random.randn(16, 8).astype(np.float32)
    csv_path = tmp_path / "custom_layer_ds.csv"
    pd.DataFrame(X).to_csv(csv_path, index=False)

    proj = ensure_default_project()
    proj_id = proj["id"]
    ds_record = DataManager.register_dataset(
        project_id=proj_id,
        name="Custom Layer DS",
        source_path=csv_path,
        has_header=True,
    )

    model, summary = KerasModelBuilder.build_model(graph)
    compiled = KerasModelBuilder.compile_model(model, optimizer="adam", learning_rate=0.01, loss="mse")
    model_path = tmp_path / "custom_layer_model.keras"
    compiled.save(str(model_path))

    model_id = "custom-layer-model-01"
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO models (
                id, project_id, name, task_type, graph_json, summary_json,
                weights_path, trainable_params, non_trainable_params, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'), datetime('now'))
            """,
            (model_id, proj_id, "Custom Layer AE", "reconstruction", json.dumps(graph), json.dumps(summary), str(model_path), summary["trainable_params"], 0),
        )
        conn.commit()

    job = TrainingService.start_training(
        project_id=proj_id,
        model_id=model_id,
        dataset_id=ds_record["id"],
        config={"epochs": 2, "batch_size": 8, "learning_rate": 0.01, "val_split": 0.25},
    )
    if job.thread is not None:
        job.thread.join(timeout=30.0)

    assert job.status == "completed", f"Custom layer training failed: {job.error_message}"
    assert len(job.history["loss"]) == 2
    assert len(job.history["accuracy"]) == 2

    client = TestClient(app)
    csv_resp = client.get(f"/api/training/predict_csv/{model_id}/{ds_record['id']}")
    assert csv_resp.status_code == 200
    assert "text/csv" in csv_resp.headers["content-type"]


def test_lstm_ae_built_from_keras_builder_trains_with_loss_and_accuracy(tmp_path):
    """
    Integrated cross-branch test: builds a 3D LSTM-AE via KerasModelBuilder (using
    keras/repeat_vector + keras/timedistributed + keras/output reconstruction), compiles
    with task_type='reconstruction', and trains via TrainingService.start_training.
    """
    np.random.seed(123)
    n_samples, seq_len = 24, 24
    t = np.linspace(0, 2 * np.pi, seq_len, dtype=np.float32)
    X = np.array(
        [(1.0 + 0.5 * np.sin(t)) if i % 2 == 0 else (-1.0 + 0.5 * np.cos(t)) for i in range(n_samples)],
        dtype=np.float32,
    )
    csv_path = tmp_path / "integrated_lstm_ae.csv"
    df = pd.DataFrame(X)
    df["label"] = [i % 2 for i in range(n_samples)]
    df.to_csv(csv_path, index=False)

    proj = ensure_default_project()
    proj_id = proj["id"]
    ds_record = DataManager.register_dataset(
        project_id=proj_id,
        name="Integrated LSTM AE Signals",
        source_path=csv_path,
        has_header=True,
        label_col="label",
    )

    graph = {
        "nodes": [
            {"id": "1", "type": "keras/input", "properties": {"shape": f"{seq_len}, 1"}},
            {"id": "2", "type": "keras/lstm", "properties": {"units": 16, "return_sequences": True}},
            {"id": "3", "type": "keras/lstm", "properties": {"units": 8, "return_sequences": False}},
            {"id": "4", "type": "keras/repeat_vector", "properties": {"n": seq_len}},
            {"id": "5", "type": "keras/lstm", "properties": {"units": 8, "return_sequences": True}},
            {"id": "6", "type": "keras/lstm", "properties": {"units": 16, "return_sequences": True}},
            {"id": "7", "type": "keras/timedistributed", "properties": {"units": 1, "activation": "linear"}},
            {"id": "8", "type": "keras/output", "properties": {"activation": "linear", "target_source": "reconstruction", "loss": "mse"}},
        ],
        "links": [
            ["l1", "1", 0, "2", 0],
            ["l2", "2", 0, "3", 0],
            ["l3", "3", 0, "4", 0],
            ["l4", "4", 0, "5", 0],
            ["l5", "5", 0, "6", 0],
            ["l6", "6", 0, "7", 0],
            ["l7", "7", 0, "8", 0],
        ],
    }

    model, summary = KerasModelBuilder.build_model(graph)
    compiled = KerasModelBuilder.compile_model(
        model,
        optimizer="adam",
        learning_rate=0.02,
        task_type="reconstruction",
    )
    model_path = tmp_path / "integrated_lstm_ae.keras"
    compiled.save(str(model_path))

    model_id = "integrated-lstm-ae-01"
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO models (
                id, project_id, name, task_type, graph_json, summary_json,
                weights_path, trainable_params, non_trainable_params, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'), datetime('now'))
            """,
            (model_id, proj_id, "Integrated LSTM AE", "reconstruction", json.dumps(graph), json.dumps(summary), str(model_path), summary["trainable_params"], 0),
        )
        conn.commit()

    job = TrainingService.start_training(
        project_id=proj_id,
        model_id=model_id,
        dataset_id=ds_record["id"],
        config={
            "epochs": 4,
            "batch_size": 8,
            "learning_rate": 0.02,
            "optimizer": "adam",
            "val_split": 0.25,
            "early_stopping": False,
        },
    )
    if job.thread is not None:
        job.thread.join(timeout=60.0)

    assert job.status == "completed", f"Integrated LSTM-AE failed: {job.error_message}"
    for key in ("loss", "val_loss", "accuracy", "val_accuracy"):
        assert key in job.history and len(job.history[key]) == 4
        assert all(v is not None and np.isfinite(v) for v in job.history[key])
    assert job.history["loss"][-1] < job.history["loss"][0]
    assert max(job.history["accuracy"]) > 0.0




