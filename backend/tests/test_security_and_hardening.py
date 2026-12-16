"""
Comprehensive security and hardening regression tests for SignalML.
Covers custom layer AST sandbox, path traversal & safe IDs, SQLite connection closing,
training/ML/workflow hardening, export project isolation, and frontend/JS hardening.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import time
import types
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core import config as app_config
from app.core.database import get_db_connection
from app.core.security import (
    SecurityError,
    safe_exec_custom_layer,
    validate_custom_layer_code,
    validate_safe_id,
)
from app.main import app
from app.services.data_manager import DataManager
from app.services.keras_model_builder import KerasModelBuilder
from app.services.signal_processing import align_starts, peak_asymmetric_window
from app.services.split_utils import compute_train_val_test_split
from app.services.training_service import CancelCallback, TrainingJob
from app.services.workflow_engine import WorkflowEngine
from app.services.clustering_service import ClusteringService


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
APP_DIR = REPO_ROOT / "backend" / "app"


# =====================================================================
# 1. Custom Layer AST Security & Restricted Sandbox
# =====================================================================


@pytest.mark.parametrize(
    "unsafe_code",
    [
        "import os\nclass Evil: pass",
        "import subprocess\nclass Evil: pass",
        "from os import system\nclass Evil: pass",
        "def f():\n    return open('/etc/passwd').read()",
        "def f():\n    return eval('1+1')",
        "x = ().__class__.__bases__[0].__subclasses__()",
    ],
)
def test_custom_layer_ast_blocks_unsafe_code(unsafe_code):
    with pytest.raises(SecurityError):
        validate_custom_layer_code(unsafe_code)

    with pytest.raises(SecurityError):
        safe_exec_custom_layer(unsafe_code, {})


def test_custom_layer_endpoint_blocks_unsafe_code():
    with TestClient(app) as client:
        res = client.post(
            "/api/models/custom_layers",
            json={
                "project_id": "default-project",
                "name": "MaliciousLayer",
                "class_name": "EvilLayer",
                "code": "import os\nclass EvilLayer: pass",
            },
        )
        assert res.status_code == 400


def test_custom_layer_allows_legitimate_keras_layer():
    valid_code = """
import keras
import tensorflow as tf
import numpy as np

class ScaleShiftLayer(keras.layers.Layer):
    def __init__(self, scale=1.0, **kwargs):
        super().__init__(**kwargs)
        self.scale = float(scale)

    def build(self, input_shape):
        self.bias = self.add_weight(
            name="bias",
            shape=(input_shape[-1],),
            initializer="zeros",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs):
        return inputs * self.scale + self.bias

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"scale": self.scale})
        return cfg
"""
    validate_custom_layer_code(valid_code)
    scope = {}
    safe_exec_custom_layer(valid_code, scope)
    assert "ScaleShiftLayer" in scope
    layer = scope["ScaleShiftLayer"](scale=2.0)
    out = layer(np.ones((2, 4), dtype=np.float32))
    assert out.shape == (2, 4)


def test_custom_layer_respects_disable_env_flag(monkeypatch):
    monkeypatch.setenv("SIGNALML_ALLOW_CUSTOM_LAYER_EXEC", "false")
    valid_code = "import keras\nclass OkLayer(keras.layers.Layer):\n    pass\n"
    with pytest.raises(SecurityError):
        safe_exec_custom_layer(valid_code, {})


# =====================================================================
# 2. Path Traversal & Safe IDs
# =====================================================================


def test_data_endpoints_reject_paths_outside_allowed_roots(monkeypatch):
    monkeypatch.delenv("SIGNALML_ALLOWED_EXTRA_ROOTS", raising=False)
    db_target = str(app_config.STORAGE_DIR / "signalml.db")

    with TestClient(app) as client:
        for forbidden_path in ("/etc/passwd", db_target):
            prev_res = client.post(
                "/api/data/preview_raw",
                json={"file_path": forbidden_path},
            )
            assert prev_res.status_code == 403, f"Expected 403 for preview_raw on {forbidden_path}, got {prev_res.status_code}"

            reg_res = client.post(
                "/api/data/register",
                data={
                    "project_id": "default-project",
                    "name": "forbidden_test",
                    "file_path": forbidden_path,
                },
            )
            assert reg_res.status_code == 403, f"Expected 403 for register on {forbidden_path}, got {reg_res.status_code}"


def test_exports_download_rejects_traversal():
    with TestClient(app) as client:
        r1 = client.get("/api/exports/download/../../etc/passwd")
        assert r1.status_code in (400, 403, 404)

        r2 = client.get("/api/exports/download/..%2F..%2Fetc%2Fpasswd")
        assert r2.status_code in (400, 403, 404)


def test_validate_safe_id_rejects_traversal():
    with pytest.raises(SecurityError):
        validate_safe_id("../evil")
    with pytest.raises(SecurityError):
        validate_safe_id("a/b")
    with pytest.raises(SecurityError):
        validate_safe_id("")
    assert validate_safe_id("valid_id-123") == "valid_id-123"


# =====================================================================
# 3. SQLite Connection Closing
# =====================================================================


def test_get_db_connection_closes_on_exit():
    with get_db_connection() as conn:
        row = conn.execute("SELECT 1").fetchone()
        assert row[0] == 1

    with pytest.raises(sqlite3.ProgrammingError, match="Cannot operate on a closed database"):
        conn.execute("SELECT 1")


# =====================================================================
# 4. ML, Training & Workflow Hardening
# =====================================================================


def test_cancel_callback_idec_epoch_and_accuracy():
    job = TrainingJob(
        job_id="job-idec-test",
        project_id="default-project",
        model_id="m-1",
        dataset_id="d-1",
        config={"epochs": 10},
    )
    job.start_time = time.time()
    cb = CancelCallback(
        job=job,
        epoch_offset=5,
        y_train_var=1.0,
        y_val_var=1.0,
        is_regression_task=False,
        is_idec=True,
        initial_epoch_applied=True,
    )
    cb._model = types.SimpleNamespace(stop_training=False)

    logs_with_acc = {"loss": 0.42, "accuracy": 0.87}
    cb.on_epoch_end(5, logs_with_acc)
    assert job.current_epoch == 6
    assert logs_with_acc["accuracy"] == 0.87

    logs_no_acc = {"loss": 0.50}
    cb.on_epoch_end(6, logs_no_acc)
    assert job.current_epoch == 7
    assert "accuracy" not in logs_no_acc


def test_split_utils_stratify_applied_false_on_val_fallback():
    # 10 samples, 2 classes (5 each). test_split=0.2 takes 2 samples;
    # val_split=0.1 asks for n_val=1, which is < n_classes (2), forcing unstratified val split.
    labels = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    train_idx, val_idx, test_idx, split_info = compute_train_val_test_split(
        n_samples=10,
        val_split=0.1,
        test_split=0.2,
        shuffle=True,
        seed=42,
        stratify=True,
        labels=labels,
    )
    assert len(test_idx) == 2
    assert len(val_idx) == 1
    assert len(train_idx) == 7
    assert split_info["stratify_requested"] is True
    assert split_info["stratify_applied"] is False


def test_generate_functional_python_code_splits_before_scaling():
    graph = {
        "nodes": [
            {"id": "1", "type": "input", "properties": {"shape": "16, 1"}},
            {"id": "2", "type": "flatten", "properties": {}},
            {"id": "3", "type": "dense", "properties": {"units": 2, "activation": "softmax"}},
        ],
        "links": [
            ["l1", "1", 0, "2", 0],
            ["l2", "2", 0, "3", 0],
        ],
    }
    code = KerasModelBuilder.generate_functional_python_code(
        graph_data=graph,
        model_name="LeakageCheck",
        task_type="classification",
        val_split=0.2,
        test_split=0.1,
        seed=42,
    )
    split_pos = code.find("train_test_split(")
    assert split_pos != -1
    fit_pos = code.find("scaler.fit(")
    assert fit_pos != -1
    assert split_pos < fit_pos
    fit_transform_pos = code.find(".fit_transform(")
    if fit_transform_pos != -1:
        assert split_pos < fit_transform_pos


def test_workflow_handle_missing_drop_preserves_aligned_labels_and_sample_ids(monkeypatch):
    ds_id = f"ds-nan-{uuid.uuid4().hex[:8]}"
    signals_with_nans = np.array(
        [
            [1.0, 2.0, 3.0, 4.0],
            [1.0, np.nan, 3.0, 4.0],  # dropped
            [5.0, 6.0, 7.0, 8.0],
            [np.nan, 0.0, 1.0, 2.0],  # dropped
            [9.0, 10.0, 11.0, 12.0],
        ],
        dtype=np.float32,
    )
    labels = np.array([10, 20, 30, 40, 50], dtype=np.int64)
    sample_ids = ["id_0", "id_1", "id_2", "id_3", "id_4"]

    orig_load_arrays = DataManager.load_dataset_arrays
    orig_load_sids = DataManager.load_sample_ids

    monkeypatch.setattr(
        DataManager,
        "load_dataset_arrays",
        staticmethod(
            lambda _id: (signals_with_nans.copy(), labels.copy(), {"id": _id, "name": "NaN_Test"})
            if _id == ds_id
            else orig_load_arrays(_id)
        ),
    )
    monkeypatch.setattr(
        DataManager,
        "load_sample_ids",
        staticmethod(
            lambda _id, expected_count=None: list(sample_ids)
            if _id == ds_id
            else orig_load_sids(_id, expected_count=expected_count)
        ),
    )

    wf_graph = {
        "nodes": [
            {"id": "n1", "type": "data_source", "properties": {"dataset_id": ds_id}},
            {"id": "n1b", "type": "csv_parser", "properties": {"delimiter": ","}},
            {"id": "n2", "type": "handle_missing", "properties": {"strategy": "drop"}},
            {"id": "n3", "type": "clustering_kmeans", "properties": {"n_clusters": 2, "save_run": True}},
        ],
        "links": [
            ["l1", "n1", 0, "n1b", 0],
            ["l2", "n1b", 0, "n2", 0],
            ["l3", "n2", 0, "n3", 0],
        ],
    }

    res = WorkflowEngine.execute_workflow("default-project", wf_graph)
    assert res["success"] is True, res
    clustering_id = res["node_results"]["n3"]["metrics"]["clustering_id"]
    detail = ClusteringService.get_clustering_detail(clustering_id)
    points = detail["points"]
    assert len(points) == 3
    assert [p["input_id"] for p in points] == ["id_0", "id_2", "id_4"]
    assert [int(p["ground_truth"]) for p in points] == [10, 30, 50]

    ClusteringService.delete_clustering(clustering_id)


def test_signal_processing_nan_and_negative_window_bounds():
    sigs = np.array(
        [
            [0.0, np.nan, 2.0, 5.0, 1.0],
            [np.nan, np.nan, np.nan, np.nan, np.nan],
        ],
        dtype=np.float32,
    )
    aligned = align_starts(sigs, threshold_ratio=0.2)
    assert aligned.shape == sigs.shape

    win = peak_asymmetric_window(sigs, left_m=-5, right_k=-3, mode="max_abs")
    assert win.shape == (2, 1)
    assert np.isfinite(win[0]).all()


# =====================================================================
# 5. Exports Project Isolation
# =====================================================================


def test_exports_list_isolates_projects():
    with TestClient(app) as client:
        p_a = client.post("/api/projects", json={"name": "ExportProjA"}).json()["id"]
        p_b = client.post("/api/projects", json={"name": "ExportProjB"}).json()["id"]

        try:
            app_config.EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
            fname_a = f"proj_a_only_{uuid.uuid4().hex[:8]}.csv"
            fpath_a = app_config.EXPORTS_DIR / fname_a
            fpath_a.write_text("col1,col2\n1,2\n", encoding="utf-8")

            export_id = str(uuid.uuid4())
            now = datetime.now(timezone.utc).isoformat()
            with get_db_connection() as conn:
                conn.execute(
                    """
                    INSERT INTO exports (id, project_id, export_type, name, file_path, size_bytes, metadata_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (export_id, p_a, "csv", fname_a, str(fpath_a), fpath_a.stat().st_size, "{}", now),
                )

            list_a = client.get(f"/api/exports/list/{p_a}").json()
            list_b = client.get(f"/api/exports/list/{p_b}").json()

            assert any(item["name"] == fname_a for item in list_a)
            assert all(item["name"] != fname_a for item in list_b)

            client.delete(f"/api/exports/file/{fname_a}")
        finally:
            client.delete(f"/api/projects/{p_a}")
            client.delete(f"/api/projects/{p_b}")


# =====================================================================
# 6. Frontend & JS Hardening
# =====================================================================


def test_frontend_security_and_hardening_templates():
    app_js = (APP_DIR / "static" / "js" / "app.js").read_text(encoding="utf-8")
    assert "ready: _signalMLReadyPromise" in app_js
    assert "this.escapeHtml(String(message" in app_js

    nn_builder_html = (APP_DIR / "templates" / "nn_builder.html").read_text(encoding="utf-8")
    assert '"0.684"' not in nn_builder_html
    assert '"0.712"' not in nn_builder_html

    dashboard_html = (APP_DIR / "templates" / "dashboard.html").read_text(encoding="utf-8")
    assert "await SignalML.ready" in dashboard_html


def test_column_filter_js_via_node():
    col_filter_path = (APP_DIR / "static" / "js" / "column_filter.js").resolve()
    node_script = f"""
const assert = require("assert");
const cf = require({json.dumps(str(col_filter_path))});

// 1. formatGroupKey
assert.strictEqual(cf.formatGroupKey(null), "(Missing)");
assert.strictEqual(cf.formatGroupKey(""), "(Missing)");
assert.strictEqual(cf.formatGroupKey(NaN), "(Missing)");
assert.strictEqual(cf.formatGroupKey(true), "True");
assert.strictEqual(cf.formatGroupKey(42), "42");
assert.strictEqual(cf.formatGroupKey("  alpha "), "alpha");

// 2. naturalCompare
const arr = ["10", "2", "1", "(Missing)", "alpha"];
arr.sort(cf.naturalCompare);
assert.deepStrictEqual(arr, ["1", "2", "10", "alpha", "(Missing)"]);

// 3. computeFilterUpdate with >200 values and 2 selected -> mode === "include"
const distinct = [];
for (let i = 0; i < 250; i++) distinct.push("val_" + i);
const upd = cf.computeFilterUpdate(distinct, new Set(["val_5", "val_199"]));
assert.strictEqual(upd.mode, "include");
assert.deepStrictEqual(upd.values, ["val_5", "val_199"]);
"""
    proc = subprocess.run(
        ["node", "-e", node_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node column_filter.js check failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
