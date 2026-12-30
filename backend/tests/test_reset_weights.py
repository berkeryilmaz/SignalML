"""
Comprehensive tests for the Reset Model Weights feature:
- POST /api/models/{model_id}/reset_weights (fresh weights, persistence, deterministic seed,
  preserve_freeze_state, IDEC dual-output, custom layer, error codes, active job 409,
  training_runs preservation, workflow_model_ops cache invalidation)
- Training-time reset_weights (validation against resume=True, 422 on /api/training/start,
  pre-fit weight verification, training_summary flag, experiment record surfacing)
- MCP tool registration/annotations/invocation and start_training schema
- GET /training template controls
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import anyio
import keras
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.database import ensure_default_project, get_db_connection, init_database
from app.main import app
from app.mcp.server import create_mcp_server
from app.schemas.training import TrainingConfig
from app.services import workflow_model_ops
from app.services.data_manager import DataManager
from app.services.keras_model_builder import (
    DEFAULT_CUSTOM_LAYER_TEMPLATE,
    ClusteringLayer,
    KerasModelBuilder,
)
from app.services.reporting.experiment_record import _derive_training_history_summary
from app.services.training_service import CancelCallback, TrainingJob, TrainingService


@pytest.fixture(autouse=True)
def setup_db():
    init_database()
    ensure_default_project()


def _weights_equal(w_a: List[np.ndarray], w_b: List[np.ndarray], atol: float = 1e-6) -> bool:
    if len(w_a) != len(w_b):
        return False
    return all(np.allclose(a, b, atol=atol, rtol=1e-6) for a, b in zip(w_a, w_b))


def _register_model_row(
    model_id: str,
    project_id: str,
    name: str,
    task_type: str,
    graph: Dict[str, Any],
    summary: Dict[str, Any],
    model_path: Path,
) -> None:
    total_params = int(summary.get("total_params", 0))
    trainable_params = int(summary.get("trainable_params", total_params))
    non_trainable_params = int(summary.get("non_trainable_params", total_params - trainable_params))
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
                project_id,
                name,
                task_type,
                json.dumps(graph),
                json.dumps(summary),
                str(model_path),
                trainable_params,
                non_trainable_params,
            ),
        )
        conn.commit()


def _build_and_register_mlp(
    tmp_path: Path,
    proj_id: str,
    model_id: str,
    mutate_offset: Optional[float] = None,
) -> tuple[Path, List[np.ndarray]]:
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
    if mutate_offset is not None:
        mutated = [np.array(w, dtype=np.float32) + mutate_offset for w in compiled.get_weights()]
        compiled.set_weights(mutated)
    model_path = tmp_path / f"{model_id}.keras"
    compiled.save(str(model_path))
    saved_weights = [np.array(w, copy=True) for w in compiled.get_weights()]
    _register_model_row(model_id, proj_id, f"Model_{model_id}", "classification", graph, summary, model_path)
    return model_path, saved_weights


def _create_classification_dataset(tmp_path: Path, proj_id: str, name: str = "rw_cls_ds") -> str:
    rng = np.random.default_rng(7)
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


def test_reset_weights_replaces_mutated_weights_and_is_deterministic(tmp_path: Path):
    proj_id = ensure_default_project()["id"]
    model_id = f"rw-det-{uuid.uuid4().hex[:8]}"
    model_path, mutated_weights = _build_and_register_mlp(tmp_path, proj_id, model_id, mutate_offset=5.0)

    with TestClient(app) as client:
        # First reset with seed=123
        res_a = client.post(f"/api/models/{model_id}/reset_weights", json={"seed": 123})
        assert res_a.status_code == 200, res_a.text
        data_a = res_a.json()
        assert data_a["success"] is True
        assert data_a["model_id"] == model_id
        assert data_a["seed"] == 123
        assert data_a["reset_method"] in ("clone_model", "rebuild_from_graph")

        w_123_a = keras.models.load_model(str(model_path)).get_weights()
        assert len(w_123_a) == len(mutated_weights)
        assert not _weights_equal(w_123_a, mutated_weights)

        # Reset with a different seed=999 -> must produce different weights
        res_999 = client.post(f"/api/models/{model_id}/reset_weights", json={"seed": 999})
        assert res_999.status_code == 200, res_999.text
        w_999 = keras.models.load_model(str(model_path)).get_weights()
        assert not _weights_equal(w_123_a, w_999)

        # Reset again with seed=123 -> must match the first seed=123 weights exactly
        res_b = client.post(f"/api/models/{model_id}/reset_weights", json={"seed": 123})
        assert res_b.status_code == 200, res_b.text
        w_123_b = keras.models.load_model(str(model_path)).get_weights()
        assert _weights_equal(w_123_a, w_123_b)


def test_reset_weights_preserve_and_clear_freeze_state(tmp_path: Path):
    proj_id = ensure_default_project()["id"]
    model_id = f"rw-frz-{uuid.uuid4().hex[:8]}"
    model_path, mutated_weights = _build_and_register_mlp(tmp_path, proj_id, model_id, mutate_offset=3.5)

    initial_model = keras.models.load_model(str(model_path))
    hidden_layer_name = next(
        l.name for l in initial_model.layers if not isinstance(l, keras.layers.InputLayer)
    )

    with TestClient(app) as client:
        frz_res = client.post(
            f"/api/models/{model_id}/freeze",
            json={"frozen_layers": [hidden_layer_name]},
        )
        assert frz_res.status_code == 200, frz_res.text
        frz_data = frz_res.json()
        assert frz_data["non_trainable_params"] > 0
        expected_non_trainable = frz_data["non_trainable_params"]
        expected_trainable = frz_data["trainable_params"]

        # preserve_freeze_state=True keeps frozen layers frozen
        res_keep = client.post(
            f"/api/models/{model_id}/reset_weights",
            json={"seed": 11, "preserve_freeze_state": True},
        )
        assert res_keep.status_code == 200, res_keep.text
        keep_data = res_keep.json()
        assert keep_data["preserve_freeze_state"] is True
        assert keep_data["non_trainable_params"] == expected_non_trainable
        assert keep_data["trainable_params"] == expected_trainable

        reloaded_keep = keras.models.load_model(str(model_path))
        assert not _weights_equal(reloaded_keep.get_weights(), mutated_weights)
        assert reloaded_keep.get_layer(hidden_layer_name).trainable is False

        with get_db_connection() as conn:
            row_keep = dict(conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone())
        assert row_keep["non_trainable_params"] == expected_non_trainable
        assert row_keep["trainable_params"] == expected_trainable

        # preserve_freeze_state=False unfreezes all non-Input layers and updates DB counts
        res_unfreeze = client.post(
            f"/api/models/{model_id}/reset_weights",
            json={"seed": 22, "preserve_freeze_state": False},
        )
        assert res_unfreeze.status_code == 200, res_unfreeze.text
        unfreeze_data = res_unfreeze.json()
        assert unfreeze_data["preserve_freeze_state"] is False
        assert unfreeze_data["non_trainable_params"] == 0
        assert unfreeze_data["trainable_params"] == unfreeze_data["total_params"]

        reloaded_unfrozen = keras.models.load_model(str(model_path))
        for layer in reloaded_unfrozen.layers:
            if not isinstance(layer, keras.layers.InputLayer):
                assert layer.trainable is True

        with get_db_connection() as conn:
            row_unfrozen = dict(conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone())
        assert row_unfrozen["non_trainable_params"] == 0
        assert row_unfrozen["trainable_params"] == unfreeze_data["total_params"]
        summary_unfrozen = json.loads(row_unfrozen["summary_json"])
        for l_info in summary_unfrozen.get("layers", []):
            assert l_info.get("trainable") is True


def test_reset_weights_idec_dual_output_and_custom_layer(tmp_path: Path):
    proj_id = ensure_default_project()["id"]

    # 1. IDEC dual-output model with ClusteringLayer
    idec_id = f"rw-idec-{uuid.uuid4().hex[:8]}"
    idec_graph = {
        "nodes": [
            {"id": "1", "type": "input", "properties": {"shape": "8"}},
            {"id": "2", "type": "dense", "properties": {"units": 4, "activation": "relu"}},
            {"id": "3", "type": "clustering", "properties": {"n_clusters": 3}},
            {"id": "4", "type": "output", "properties": {"activation": "linear"}},
            {"id": "5", "type": "dense", "properties": {"units": 8, "activation": "linear"}},
            {"id": "6", "type": "output", "properties": {"activation": "linear"}},
        ],
        "links": [
            ["l1", "1", 0, "2", 0],
            ["l2", "2", 0, "3", 0],
            ["l3", "3", 0, "4", 0],
            ["l4", "2", 0, "5", 0],
            ["l5", "5", 0, "6", 0],
        ],
    }
    keras.utils.set_random_seed(42)
    idec_model, idec_summary = KerasModelBuilder.build_model(idec_graph)
    assert any(isinstance(l, ClusteringLayer) for l in idec_model.layers)
    idec_compiled = KerasModelBuilder.compile_model(
        idec_model, optimizer="adam", learning_rate=0.001, loss=["kld", "mse"], loss_weights=[0.1, 1.0]
    )
    idec_compiled.set_weights([np.array(w, dtype=np.float32) + 4.0 for w in idec_compiled.get_weights()])
    idec_pre_weights = [np.array(w, copy=True) for w in idec_compiled.get_weights()]
    idec_path = tmp_path / f"{idec_id}.keras"
    idec_compiled.save(str(idec_path))
    _register_model_row(idec_id, proj_id, "IDEC Reset Test", "idec_clustering", idec_graph, idec_summary, idec_path)

    # 2. Custom-layer model using DEFAULT_CUSTOM_LAYER_TEMPLATE
    cl_id = f"rw-cl-{uuid.uuid4().hex[:8]}"
    cl_graph = {
        "nodes": [
            {"id": "1", "type": "input", "properties": {"shape": "8"}},
            {
                "id": "2",
                "type": "custom_layer",
                "properties": {
                    "class_name": "CustomSignalLayer",
                    "units": 6,
                    "activation": "relu",
                    "code": DEFAULT_CUSTOM_LAYER_TEMPLATE,
                },
            },
            {"id": "3", "type": "dense", "properties": {"units": 2, "activation": "softmax"}},
        ],
        "links": [
            ["l1", "1", 0, "2", 0],
            ["l2", "2", 0, "3", 0],
        ],
    }
    keras.utils.set_random_seed(42)
    cl_model, cl_summary = KerasModelBuilder.build_model(cl_graph)
    cl_compiled = KerasModelBuilder.compile_model(
        cl_model, optimizer="adam", learning_rate=0.001, loss="sparse_categorical_crossentropy"
    )
    cl_compiled.set_weights([np.array(w, dtype=np.float32) + 4.0 for w in cl_compiled.get_weights()])
    cl_pre_weights = [np.array(w, copy=True) for w in cl_compiled.get_weights()]
    cl_path = tmp_path / f"{cl_id}.keras"
    cl_compiled.save(str(cl_path))
    _register_model_row(cl_id, proj_id, "CustomLayer Reset Test", "classification", cl_graph, cl_summary, cl_path)

    with TestClient(app) as client:
        # Reset IDEC dual-output model
        idec_res = client.post(f"/api/models/{idec_id}/reset_weights", json={"seed": 77})
        assert idec_res.status_code == 200, idec_res.text
        assert idec_res.json()["success"] is True
        idec_reloaded = keras.models.load_model(
            str(idec_path), custom_objects=TrainingService._build_custom_objects()
        )
        assert isinstance(idec_reloaded.outputs, list) and len(idec_reloaded.outputs) == 2
        assert any(isinstance(l, ClusteringLayer) for l in idec_reloaded.layers)
        assert not _weights_equal(idec_reloaded.get_weights(), idec_pre_weights)

        # Reset custom-layer model
        cl_res = client.post(f"/api/models/{cl_id}/reset_weights", json={"seed": 88})
        assert cl_res.status_code == 200, cl_res.text
        assert cl_res.json()["success"] is True
        cl_reloaded = keras.models.load_model(
            str(cl_path), custom_objects=TrainingService._build_custom_objects()
        )
        assert not _weights_equal(cl_reloaded.get_weights(), cl_pre_weights)


def test_reset_weights_error_codes_and_active_job_conflict(tmp_path: Path):
    proj_id = ensure_default_project()["id"]
    model_id = f"rw-err-{uuid.uuid4().hex[:8]}"
    _build_and_register_mlp(tmp_path, proj_id, model_id, mutate_offset=2.0)

    with TestClient(app) as client:
        # 404 unknown model
        r_404 = client.post("/api/models/nonexistent-model-id/reset_weights", json={"seed": 42})
        assert r_404.status_code == 404

        # 400 negative / invalid seed
        r_neg_seed = client.post(f"/api/models/{model_id}/reset_weights", json={"seed": -1})
        assert r_neg_seed.status_code == 400

        # 400 non-positive learning rate
        for bad_lr in (0, -0.001, False):
            r_bad_lr = client.post(f"/api/models/{model_id}/reset_weights", json={"learning_rate": bad_lr})
            assert r_bad_lr.status_code == 400, f"Expected 400 for learning_rate={bad_lr}, got {r_bad_lr.status_code}"

        # 409 when active job is running or pending
        for active_status in ("running", "pending"):
            fake_job_id = f"fake-job-{uuid.uuid4().hex[:8]}"
            fake_job = TrainingJob(fake_job_id, proj_id, model_id, "fake-ds", {"epochs": 5})
            fake_job.status = active_status
            with TrainingService._lock:
                TrainingService._active_jobs[fake_job_id] = fake_job
            try:
                r_409 = client.post(f"/api/models/{model_id}/reset_weights", json={"seed": 1})
                assert r_409.status_code == 409, f"Expected 409 for status={active_status}, got {r_409.status_code}"
            finally:
                with TrainingService._lock:
                    TrainingService._active_jobs.pop(fake_job_id, None)


def test_reset_weights_preserves_training_runs_and_invalidates_workflow_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    proj_id = ensure_default_project()["id"]
    ds_id = _create_classification_dataset(tmp_path, proj_id, name="rw_hist_ds")
    model_id = f"rw-hist-{uuid.uuid4().hex[:8]}"
    model_path, mutated_weights = _build_and_register_mlp(tmp_path, proj_id, model_id, mutate_offset=6.0)

    run_id = f"run-preserve-{uuid.uuid4().hex[:8]}"
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO training_runs (
                id, project_id, model_id, dataset_id, status, config_json,
                history_json, evaluation_json, error_message, created_at, finished_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, datetime('now'), datetime('now'))
            """,
            (
                run_id,
                proj_id,
                model_id,
                ds_id,
                "completed",
                json.dumps({"epochs": 3}),
                json.dumps({"loss": [0.9, 0.5, 0.2]}),
                json.dumps({"test_loss": 0.2}),
            ),
        )
        conn.commit()

    # Warm workflow_model_ops cache and spy on invalidate_model_cache
    workflow_model_ops.invalidate_model_cache()
    cached_before, _ = workflow_model_ops.load_keras_model(model_id)
    assert _weights_equal(cached_before.get_weights(), mutated_weights)

    invalidated_paths: List[Any] = []
    orig_invalidate = workflow_model_ops.invalidate_model_cache

    def _spy_invalidate(path=None):
        invalidated_paths.append(path)
        return orig_invalidate(path)

    monkeypatch.setattr(workflow_model_ops, "invalidate_model_cache", _spy_invalidate)

    with TestClient(app) as client:
        res = client.post(f"/api/models/{model_id}/reset_weights", json={"seed": 321})
        assert res.status_code == 200, res.text

    # Cache invalidation was triggered for this model path
    assert len(invalidated_paths) >= 1
    assert any(p is not None and Path(p).resolve() == model_path.resolve() for p in invalidated_paths)

    cached_after, _ = workflow_model_ops.load_keras_model(model_id)
    disk_after = keras.models.load_model(str(model_path)).get_weights()
    assert not _weights_equal(cached_after.get_weights(), mutated_weights)
    assert _weights_equal(cached_after.get_weights(), disk_after)

    # training_runs history row must remain intact
    with get_db_connection() as conn:
        rows = conn.execute("SELECT id, status FROM training_runs WHERE model_id = ?", (model_id,)).fetchall()
    assert len(rows) == 1
    assert rows[0]["id"] == run_id
    assert rows[0]["status"] == "completed"


def test_training_config_and_api_reject_resume_with_reset_weights(tmp_path: Path):
    proj_id = ensure_default_project()["id"]
    ds_id = _create_classification_dataset(tmp_path, proj_id, name="rw_422_ds")
    model_id = f"rw-422-{uuid.uuid4().hex[:8]}"
    _build_and_register_mlp(tmp_path, proj_id, model_id, mutate_offset=1.0)

    with pytest.raises(ValidationError, match="resume.*reset_weights|reset_weights.*resume"):
        TrainingConfig(model_id="m1", dataset_id="d1", resume=True, reset_weights=True)

    with TestClient(app) as client:
        res = client.post(
            "/api/training/start",
            json={
                "model_id": model_id,
                "dataset_id": ds_id,
                "epochs": 2,
                "resume": True,
                "reset_weights": True,
            },
        )
        assert res.status_code == 422, res.text


def test_training_reset_weights_false_vs_true_before_epoch_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    proj_id = ensure_default_project()["id"]
    ds_id = _create_classification_dataset(tmp_path, proj_id, name="rw_train_ds")

    orig_on_train_begin = CancelCallback.on_train_begin
    captured_initial: Dict[str, List[np.ndarray]] = {}

    def _capture_on_train_begin(self, logs=None):
        captured_initial[self.job.model_id] = [np.array(w, copy=True) for w in self.model.get_weights()]
        return orig_on_train_begin(self, logs)

    monkeypatch.setattr(CancelCallback, "on_train_begin", _capture_on_train_begin)

    # Case 1: reset_weights=False must start from saved mutated weights
    mid_keep = f"rw-tr-keep-{uuid.uuid4().hex[:8]}"
    _, mutated_keep = _build_and_register_mlp(tmp_path, proj_id, mid_keep, mutate_offset=7.0)
    job_keep = TrainingService.start_training(
        project_id=proj_id,
        model_id=mid_keep,
        dataset_id=ds_id,
        config={
            "epochs": 2,
            "batch_size": 8,
            "learning_rate": 0.01,
            "optimizer": "sgd",
            "val_split": 0.25,
            "shuffle": False,
            "seed": 42,
            "early_stopping": False,
            "reset_weights": False,
        },
    )
    job_keep.thread.join(timeout=30.0)
    assert job_keep.status == "completed", job_keep.error_message
    assert mid_keep in captured_initial
    assert _weights_equal(captured_initial[mid_keep], mutated_keep)
    assert job_keep.evaluation["training_summary"]["weights_reset_before_training"] is False

    # Case 2: reset_weights=True must reset weights before epoch 1 and flag training_summary
    mid_reset = f"rw-tr-rst-{uuid.uuid4().hex[:8]}"
    _, mutated_reset = _build_and_register_mlp(tmp_path, proj_id, mid_reset, mutate_offset=7.0)
    job_reset = TrainingService.start_training(
        project_id=proj_id,
        model_id=mid_reset,
        dataset_id=ds_id,
        config={
            "epochs": 2,
            "batch_size": 8,
            "learning_rate": 0.01,
            "optimizer": "sgd",
            "val_split": 0.25,
            "shuffle": False,
            "seed": 42,
            "early_stopping": False,
            "reset_weights": True,
        },
    )
    job_reset.thread.join(timeout=30.0)
    assert job_reset.status == "completed", job_reset.error_message
    assert mid_reset in captured_initial
    assert not _weights_equal(captured_initial[mid_reset], mutated_reset)
    assert job_reset.evaluation["training_summary"]["weights_reset_before_training"] is True


def test_experiment_record_surfaces_weights_reset_before_training():
    tr_row = {"id": "run-rw-1", "model_id": "m1", "status": "completed"}
    hist = {"loss": [0.5, 0.3]}

    summary_from_eval = _derive_training_history_summary(
        tr_row,
        {"epochs": 2, "reset_weights": False},
        hist,
        {"training_summary": {"completed_epochs": 2, "weights_reset_before_training": True}},
    )
    assert summary_from_eval["weights_reset_before_training"] is True

    summary_from_cfg = _derive_training_history_summary(
        tr_row,
        {"epochs": 2, "reset_weights": True},
        hist,
        {"training_summary": {"completed_epochs": 2}},
    )
    assert summary_from_cfg["weights_reset_before_training"] is True

    summary_false = _derive_training_history_summary(
        tr_row,
        {"epochs": 2, "reset_weights": False},
        hist,
        {"training_summary": {"completed_epochs": 2, "weights_reset_before_training": False}},
    )
    assert summary_false["weights_reset_before_training"] is False


def test_mcp_reset_weights_tool_schema_and_invocation(tmp_path: Path):
    proj_id = ensure_default_project()["id"]
    model_id = f"rw-mcp-{uuid.uuid4().hex[:8]}"
    model_path, mutated_weights = _build_and_register_mlp(tmp_path, proj_id, model_id, mutate_offset=5.5)

    async def _run():
        mcp = create_mcp_server()
        tools = await mcp.list_tools()
        by_name = {t.name: t for t in tools}

        assert "reset_model_weights" in by_name
        reset_tool = by_name["reset_model_weights"]
        assert reset_tool.annotations is not None
        assert reset_tool.annotations.readOnlyHint is False
        assert reset_tool.annotations.destructiveHint is False
        assert reset_tool.annotations.idempotentHint is True

        assert "start_training" in by_name
        start_props = (by_name["start_training"].inputSchema or {}).get("properties", {})
        assert "reset_weights" in start_props
        assert start_props["reset_weights"].get("default") is False

        res = await mcp.call_tool(
            "reset_model_weights",
            {"model_id": model_id, "seed": 42, "preserve_freeze_state": True},
        )
        if isinstance(res, tuple) and len(res) == 2:
            _, structured = res
            payload = structured["result"] if isinstance(structured, dict) and "result" in structured else structured
        else:
            payload = json.loads(res[0].text)

        assert payload["success"] is True
        assert payload["model_id"] == model_id
        assert payload["seed"] == 42

    anyio.run(_run)

    reloaded = keras.models.load_model(str(model_path)).get_weights()
    assert not _weights_equal(reloaded, mutated_weights)


def test_training_template_renders_reset_weight_controls():
    with TestClient(app) as client:
        res = client.get("/training")
        assert res.status_code == 200
        html = res.text
        assert 'id="reset-weights-btn"' in html
        assert 'id="train-reset-weights"' in html
