import inspect
import json
from pathlib import Path
from typing import Dict, List

import anyio
import keras
import numpy as np
import pandas as pd
import pytest

from app.core.database import ensure_default_project, get_db_connection, init_database
from app.mcp.server import create_mcp_server
from app.schemas.training import TrainingConfig
from app.services.data_manager import DataManager
from app.services.keras_model_builder import KerasModelBuilder
from app.services.reporting.experiment_record import _derive_training_history_summary
from app.services.training_service import CancelCallback, TrainingService


@pytest.fixture(autouse=True)
def setup_db():
    init_database()
    ensure_default_project()


def _create_classification_dataset(tmp_path: Path, proj_id: str, name: str = "wr_cls_ds") -> str:
    rng = np.random.default_rng(42)
    X = rng.normal(0.0, 1.0, size=(32, 8)).astype(np.float32)
    X[16:] += 1.5
    y = np.array([0] * 16 + [1] * 16, dtype=np.int32)
    csv_path = tmp_path / f"{name}.csv"
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(8)])
    df["label"] = y
    df.to_csv(csv_path, index=False)
    rec = DataManager.register_dataset(
        project_id=proj_id,
        name=name,
        source_path=csv_path,
        has_header=True,
        label_col="label",
    )
    return rec["id"]


def _build_and_register_mlp(tmp_path: Path, proj_id: str, model_id: str) -> Path:
    keras.utils.set_random_seed(42)
    graph = {
        "nodes": [
            {"id": "1", "type": "input", "properties": {"shape": "8"}},
            {"id": "2", "type": "dense", "properties": {"units": 8, "activation": "relu"}},
            {"id": "3", "type": "dense", "properties": {"units": 2, "activation": "softmax"}},
        ],
        "links": [
            ["l1", "1", 0, "2", 0],
            ["l2", "2", 0, "3", 0],
        ],
    }
    model, summary = KerasModelBuilder.build_model(graph)
    compiled = KerasModelBuilder.compile_model(
        model, optimizer="sgd", learning_rate=0.05, loss="sparse_categorical_crossentropy"
    )
    model_path = tmp_path / f"{model_id}.keras"
    compiled.save(str(model_path))

    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO models (
                id, project_id, name, task_type, graph_json, summary_json,
                weights_path, trainable_params, non_trainable_params, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'), datetime('now'))
            """,
            (
                model_id,
                proj_id,
                f"Model_{model_id}",
                "classification",
                json.dumps(graph),
                json.dumps(summary),
                str(model_path),
                int(summary.get("trainable_params", 100)),
                int(summary.get("non_trainable_params", 0)),
            ),
        )
        conn.commit()
    return model_path


def _build_and_register_ae(tmp_path: Path, proj_id: str, model_id: str) -> Path:
    keras.utils.set_random_seed(42)
    graph = {
        "nodes": [
            {"id": "1", "type": "input", "properties": {"shape": "8"}},
            {"id": "2", "type": "dense", "properties": {"units": 4, "activation": "relu"}},
            {"id": "3", "type": "dense", "properties": {"units": 8, "activation": "linear"}},
        ],
        "links": [
            ["l1", "1", 0, "2", 0],
            ["l2", "2", 0, "3", 0],
        ],
    }
    model, summary = KerasModelBuilder.build_model(graph)
    compiled = KerasModelBuilder.compile_model(
        model, optimizer="sgd", learning_rate=0.05, loss="mse"
    )
    model_path = tmp_path / f"{model_id}.keras"
    compiled.save(str(model_path))

    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO models (
                id, project_id, name, task_type, graph_json, summary_json,
                weights_path, trainable_params, non_trainable_params, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'), datetime('now'))
            """,
            (
                model_id,
                proj_id,
                f"AE_{model_id}",
                "reconstruction",
                json.dumps(graph),
                json.dumps(summary),
                str(model_path),
                int(summary.get("trainable_params", 100)),
                int(summary.get("non_trainable_params", 0)),
            ),
        )
        conn.commit()
    return model_path


def _weights_equal(w_a: List[np.ndarray], w_b: List[np.ndarray]) -> bool:
    if len(w_a) != len(w_b):
        return False
    return all(np.allclose(a, b, atol=1e-6, rtol=1e-6) for a, b in zip(w_a, w_b))


def _patch_deterministic_val_loss_and_capture(
    monkeypatch: pytest.MonkeyPatch, val_loss_seq: List[float]
) -> Dict[int, List[np.ndarray]]:
    """
    Intercepts CancelCallback.on_epoch_end to inject a deterministic val_loss
    trajectory (making best_epoch strictly predictable) and snapshot the exact
    model weights at every completed epoch (1-indexed).
    """
    captured_weights: Dict[int, List[np.ndarray]] = {}
    orig_on_epoch_end = CancelCallback.on_epoch_end

    def _wrapped_on_epoch_end(self, epoch, logs=None):
        logs = logs if logs is not None else {}
        ep_num = (epoch + 1) if self.initial_epoch_applied else (epoch + self.epoch_offset + 1)
        idx = min(ep_num - 1, len(val_loss_seq) - 1)
        logs["val_loss"] = float(val_loss_seq[idx])
        captured_weights[ep_num] = [np.array(w, copy=True) for w in self.model.get_weights()]
        return orig_on_epoch_end(self, epoch, logs)

    monkeypatch.setattr(CancelCallback, "on_epoch_end", _wrapped_on_epoch_end)
    return captured_weights


def test_standard_training_restore_best_vs_final_weights_without_early_stopping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    proj_id = ensure_default_project()["id"]
    ds_id = _create_classification_dataset(tmp_path, proj_id, name="wr_std_ds")
    # Epoch 2 has the strictly lowest val_loss (0.15); epochs 3..5 degrade
    val_loss_seq = [0.60, 0.15, 0.45, 0.70, 0.90]

    # --- Case 1: restore_best_weights=True, early_stopping=False ---
    model_best_path = _build_and_register_mlp(tmp_path, proj_id, "wr-std-best")
    captured_best = _patch_deterministic_val_loss_and_capture(monkeypatch, val_loss_seq)

    job_best = TrainingService.start_training(
        project_id=proj_id,
        model_id="wr-std-best",
        dataset_id=ds_id,
        config={
            "epochs": 5,
            "batch_size": 8,
            "learning_rate": 0.05,
            "optimizer": "sgd",
            "val_split": 0.25,
            "shuffle": False,
            "seed": 42,
            "early_stopping": False,
            "restore_best_weights": True,
        },
    )
    job_best.thread.join(timeout=30.0)
    assert job_best.status == "completed", job_best.error_message
    assert len(captured_best) == 5
    assert not _weights_equal(captured_best[2], captured_best[5]), "Weights should evolve between epoch 2 and 5"

    saved_best_model = keras.models.load_model(str(model_best_path))
    saved_best_weights = saved_best_model.get_weights()
    assert _weights_equal(saved_best_weights, captured_best[2])
    assert not _weights_equal(saved_best_weights, captured_best[5])

    ts_best = job_best.evaluation["training_summary"]
    assert ts_best["best_epoch"] == 2
    assert ts_best["restore_best_weights"] is True
    assert ts_best["weight_selection"] == "best_epoch"
    assert ts_best["weights_restored"] is True
    assert ts_best["weights_epoch"] == 2

    # --- Case 2: restore_best_weights=False, early_stopping=False ---
    model_last_path = _build_and_register_mlp(tmp_path, proj_id, "wr-std-last")
    captured_last = _patch_deterministic_val_loss_and_capture(monkeypatch, val_loss_seq)

    job_last = TrainingService.start_training(
        project_id=proj_id,
        model_id="wr-std-last",
        dataset_id=ds_id,
        config={
            "epochs": 5,
            "batch_size": 8,
            "learning_rate": 0.05,
            "optimizer": "sgd",
            "val_split": 0.25,
            "shuffle": False,
            "seed": 42,
            "early_stopping": False,
            "restore_best_weights": False,
        },
    )
    job_last.thread.join(timeout=30.0)
    assert job_last.status == "completed", job_last.error_message
    assert len(captured_last) == 5
    assert not _weights_equal(captured_last[2], captured_last[5])

    saved_last_model = keras.models.load_model(str(model_last_path))
    saved_last_weights = saved_last_model.get_weights()
    assert _weights_equal(saved_last_weights, captured_last[5])
    assert not _weights_equal(saved_last_weights, captured_last[2])

    ts_last = job_last.evaluation["training_summary"]
    assert ts_last["best_epoch"] == 2
    assert ts_last["completed_epochs"] == 5
    assert ts_last["restore_best_weights"] is False
    assert ts_last["weight_selection"] == "final_epoch"
    assert ts_last["weights_restored"] is False
    assert ts_last["weights_epoch"] == 5


def test_standard_training_early_stopping_with_restore_best_weights_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    proj_id = ensure_default_project()["id"]
    ds_id = _create_classification_dataset(tmp_path, proj_id, name="wr_es_ds")
    model_path = _build_and_register_mlp(tmp_path, proj_id, "wr-es-last")

    # Best at epoch 2; with patience=2, EarlyStopping halts at epoch 4 (out of 10)
    val_loss_seq = [0.60, 0.15, 0.45, 0.70, 0.90, 1.0, 1.1, 1.2, 1.3, 1.4]
    captured = _patch_deterministic_val_loss_and_capture(monkeypatch, val_loss_seq)

    job = TrainingService.start_training(
        project_id=proj_id,
        model_id="wr-es-last",
        dataset_id=ds_id,
        config={
            "epochs": 10,
            "batch_size": 8,
            "learning_rate": 0.05,
            "optimizer": "sgd",
            "val_split": 0.25,
            "shuffle": False,
            "seed": 42,
            "early_stopping": True,
            "patience": 2,
            "restore_best_weights": False,
        },
    )
    job.thread.join(timeout=30.0)
    assert job.status == "completed", job.error_message
    assert len(captured) == 4
    assert not _weights_equal(captured[2], captured[4])

    saved_model = keras.models.load_model(str(model_path))
    saved_weights = saved_model.get_weights()
    # Must keep final executed epoch (4), NOT roll back to best epoch (2)
    assert _weights_equal(saved_weights, captured[4])
    assert not _weights_equal(saved_weights, captured[2])

    ts = job.evaluation["training_summary"]
    assert ts["stop_reason"] == "early_stopping"
    assert ts["completed_epochs"] == 4
    assert ts["best_epoch"] == 2
    assert ts["restore_best_weights"] is False
    assert ts["weight_selection"] == "final_epoch"
    assert ts["weights_restored"] is False
    assert ts["weights_epoch"] == 4


def test_idec_training_restore_best_vs_final_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    proj_id = ensure_default_project()["id"]
    ds_id = _create_classification_dataset(tmp_path, proj_id, name="wr_idec_ds")
    val_loss_seq = [0.60, 0.15, 0.45, 0.70, 0.90]

    # --- IDEC with restore_best_weights=True ---
    model_best_path = _build_and_register_ae(tmp_path, proj_id, "wr-idec-best")
    captured_best = _patch_deterministic_val_loss_and_capture(monkeypatch, val_loss_seq)

    job_best = TrainingService.start_training(
        project_id=proj_id,
        model_id="wr-idec-best",
        dataset_id=ds_id,
        config={
            "epochs": 5,
            "batch_size": 8,
            "learning_rate": 0.05,
            "optimizer": "sgd",
            "val_split": 0.25,
            "shuffle": False,
            "seed": 42,
            "early_stopping": False,
            "restore_best_weights": True,
            "idec_mode": True,
            "n_clusters": 3,
            "pretrain_epochs": 0,
            "update_interval": 1,
        },
    )
    job_best.thread.join(timeout=45.0)
    assert job_best.status == "completed", job_best.error_message
    assert len(captured_best) == 5
    assert not _weights_equal(captured_best[2], captured_best[5])

    saved_best_model = keras.models.load_model(
        str(model_best_path), custom_objects=TrainingService._build_custom_objects()
    )
    saved_best_weights = saved_best_model.get_weights()
    assert _weights_equal(saved_best_weights, captured_best[2])
    assert not _weights_equal(saved_best_weights, captured_best[5])

    ts_best = job_best.evaluation["training_summary"]
    assert ts_best["best_epoch"] == 2
    assert ts_best["restore_best_weights"] is True
    assert ts_best["weight_selection"] == "best_epoch"
    assert ts_best["weights_restored"] is True
    assert ts_best["weights_epoch"] == 2

    # --- IDEC with restore_best_weights=False ---
    model_last_path = _build_and_register_ae(tmp_path, proj_id, "wr-idec-last")
    captured_last = _patch_deterministic_val_loss_and_capture(monkeypatch, val_loss_seq)

    job_last = TrainingService.start_training(
        project_id=proj_id,
        model_id="wr-idec-last",
        dataset_id=ds_id,
        config={
            "epochs": 5,
            "batch_size": 8,
            "learning_rate": 0.05,
            "optimizer": "sgd",
            "val_split": 0.25,
            "shuffle": False,
            "seed": 42,
            "early_stopping": False,
            "restore_best_weights": False,
            "idec_mode": True,
            "n_clusters": 3,
            "pretrain_epochs": 0,
            "update_interval": 1,
        },
    )
    job_last.thread.join(timeout=45.0)
    assert job_last.status == "completed", job_last.error_message
    assert len(captured_last) == 5
    assert not _weights_equal(captured_last[2], captured_last[5])

    saved_last_model = keras.models.load_model(
        str(model_last_path), custom_objects=TrainingService._build_custom_objects()
    )
    saved_last_weights = saved_last_model.get_weights()
    assert _weights_equal(saved_last_weights, captured_last[5])
    assert not _weights_equal(saved_last_weights, captured_last[2])

    ts_last = job_last.evaluation["training_summary"]
    assert ts_last["best_epoch"] == 2
    assert ts_last["restore_best_weights"] is False
    assert ts_last["weight_selection"] == "final_epoch"
    assert ts_last["weights_restored"] is False
    assert ts_last["weights_epoch"] == 5


def test_training_config_defaults_and_mcp_start_training_parameter():
    cfg_default = TrainingConfig(model_id="m1", dataset_id="d1")
    assert cfg_default.restore_best_weights is True

    cfg_last = TrainingConfig(model_id="m1", dataset_id="d1", restore_best_weights=False)
    assert cfg_last.restore_best_weights is False

    mcp = create_mcp_server()

    async def _list_tools():
        return await mcp.list_tools()

    tools = anyio.run(_list_tools)
    start_tool = next((t for t in tools if t.name == "start_training"), None)
    assert start_tool is not None
    props = (start_tool.inputSchema or {}).get("properties", {})
    assert "restore_best_weights" in props
    assert props["restore_best_weights"].get("default") is True


def test_experiment_record_history_summary_persists_weight_selection():
    tr_row = {"id": "run-1", "model_id": "m1", "status": "completed"}
    cfg = {"epochs": 5, "early_stopping": False, "restore_best_weights": False}
    hist = {"loss": [0.5, 0.2, 0.4, 0.6, 0.7]}
    eval_res = {
        "training_summary": {
            "completed_epochs": 5,
            "configured_epochs": 5,
            "best_epoch": 2,
            "best_metric_name": "loss",
            "best_metric_value": 0.2,
            "restore_best_weights": False,
            "weight_selection": "final_epoch",
            "weights_epoch": 5,
        }
    }
    summary = _derive_training_history_summary(tr_row, cfg, hist, eval_res)
    assert summary["weight_selection"] == "final_epoch"
    assert summary["weights_epoch"] == 5
