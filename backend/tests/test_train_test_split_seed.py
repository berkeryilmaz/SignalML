import json
import time
from pathlib import Path

import anyio
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.database import get_db_connection, init_database
from app.main import app
from app.mcp.server import create_mcp_server
from app.schemas.training import TrainingConfig
from app.services.data_manager import DataManager
from app.services.keras_model_builder import KerasModelBuilder
from app.services.node_engine import NodeEngine
from app.services.split_utils import apply_random_seed, compute_train_val_test_split
from app.services.training_service import TrainingService
from app.services.workflow_engine import WorkflowEngine


client = TestClient(app)


def _create_project(name: str = "SplitSeed Project") -> str:
    res = client.post("/api/projects/", json={"name": name, "description": "test"})
    assert res.status_code == 200
    return res.json()["id"]


def _register_classification_csv(tmp_path: Path, project_id: str, n_rows: int = 40, name: str = "cls_ds") -> str:
    csv_path = tmp_path / f"{name}.csv"
    rng = np.random.default_rng(12345)
    lines = ["sample_id,group_tag,s0,s1,s2,s3,s4,s5,s6,s7,label"]
    for i in range(n_rows):
        cls = i % 2
        base = 2.0 if cls == 1 else -2.0
        vals = base + rng.normal(0.0, 0.2, size=8)
        vals_str = ",".join(f"{v:.4f}" for v in vals)
        lines.append(f"SID_{i:03d},G{cls},{vals_str},{cls}")
    csv_path.write_text("\n".join(lines), encoding="utf-8")

    rec = DataManager.register_dataset(
        project_id=project_id,
        name=name,
        source_path=csv_path,
        delimiter=",",
        has_header=True,
        label_col="label",
    )
    return rec["id"]


def _build_mlp_classifier(project_id: str, input_dim: int = 8, num_classes: int = 2, name: str = "MLP_Cls") -> str:
    graph = {
        "nodes": [
            {"id": "1", "type": "keras/input", "properties": {"shape": str(input_dim)}},
            {"id": "2", "type": "keras/dense", "properties": {"units": 12, "activation": "relu"}},
            {"id": "3", "type": "keras/dense", "properties": {"units": num_classes, "activation": "softmax"}},
        ],
        "links": [
            [1, "1", 0, "2", 0],
            [2, "2", 0, "3", 0],
        ],
    }
    res = client.post(
        "/api/models/build",
        json={
            "project_id": project_id,
            "name": name,
            "task_type": "classification",
            "graph": graph,
        },
    )
    assert res.status_code == 200, res.text
    return res.json()["model_id"]


def _build_ae_for_idec(project_id: str, input_dim: int = 8, name: str = "AE_IDEC") -> str:
    graph = {
        "nodes": [
            {"id": "1", "type": "keras/input", "properties": {"shape": str(input_dim)}},
            {"id": "2", "type": "keras/dense", "properties": {"units": 4, "activation": "relu"}},
            {"id": "3", "type": "keras/dense", "properties": {"units": input_dim, "activation": "linear"}},
        ],
        "links": [
            [1, "1", 0, "2", 0],
            [2, "2", 0, "3", 0],
        ],
    }
    res = client.post(
        "/api/models/build",
        json={
            "project_id": project_id,
            "name": name,
            "task_type": "reconstruction",
            "graph": graph,
        },
    )
    assert res.status_code == 200, res.text
    return res.json()["model_id"]


def _wait_for_job(job_id: str, timeout: float = 30.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        res = client.get(f"/api/training/status/{job_id}")
        assert res.status_code == 200
        data = res.json()
        if data["status"] in ("completed", "failed", "stopped"):
            return data
        time.sleep(0.1)
    raise TimeoutError(f"Training job {job_id} did not finish within {timeout}s")


# =====================================================================
# 1. Unit tests for split_utils & TrainingConfig validation
# =====================================================================

def test_compute_train_val_test_split_3way_and_seed_determinism():
    labels = np.array([0, 1] * 50)
    tr1, va1, te1, info1 = compute_train_val_test_split(
        n_samples=100, val_split=0.15, test_split=0.15, shuffle=True, seed=42, stratify=True, labels=labels
    )
    tr2, va2, te2, info2 = compute_train_val_test_split(
        n_samples=100, val_split=0.15, test_split=0.15, shuffle=True, seed=42, stratify=True, labels=labels
    )
    tr3, va3, te3, _ = compute_train_val_test_split(
        n_samples=100, val_split=0.15, test_split=0.15, shuffle=True, seed=999, stratify=True, labels=labels
    )

    assert len(tr1) == 70 and len(va1) == 15 and len(te1) == 15
    assert set(tr1).isdisjoint(set(va1))
    assert set(tr1).isdisjoint(set(te1))
    assert set(va1).isdisjoint(set(te1))
    assert len(set(tr1) | set(va1) | set(te1)) == 100

    # Determinism with identical seed vs difference with different seed
    assert np.array_equal(tr1, tr2)
    assert np.array_equal(va1, va2)
    assert np.array_equal(te1, te2)
    assert not np.array_equal(te1, te3)

    assert info1["evaluated_on"] == "test"
    assert info1["stratify_applied"] is True
    assert info1["seed"] == 42
    # Stratified class balance (within 1 sample for odd split size 15)
    assert abs(int(np.sum(labels[te1] == 0)) - int(np.sum(labels[te1] == 1))) <= 1
    assert abs(int(np.sum(labels[va1] == 0)) - int(np.sum(labels[va1] == 1))) <= 1


def test_compute_split_unshuffled_and_stratify_fallback():
    # Unshuffled sequential split
    tr, va, te, info = compute_train_val_test_split(
        n_samples=20, val_split=0.2, test_split=0.2, shuffle=False, seed=42, stratify=True, labels=np.arange(20) % 2
    )
    assert list(te) == [16, 17, 18, 19]
    assert list(va) == [12, 13, 14, 15]
    assert list(tr) == list(range(12))
    assert info["stratify_applied"] is False

    # Continuous regression labels gracefully skip stratify
    cont_y = np.linspace(0.1, 9.9, 30)
    _, _, te_c, info_c = compute_train_val_test_split(
        n_samples=30, val_split=0.0, test_split=0.2, shuffle=True, seed=7, stratify=True, labels=cont_y
    )
    assert len(te_c) == 6
    assert info_c["stratify_applied"] is False

    # Invalid ratios raise ValueError
    with pytest.raises(ValueError):
        compute_train_val_test_split(n_samples=20, val_split=0.5, test_split=0.5)


def test_training_config_validation():
    # Default backward-compatible values
    cfg = TrainingConfig(model_id="m1", dataset_id="d1")
    assert cfg.val_split == 0.2
    assert cfg.test_split == 0.0
    assert cfg.seed == 42
    assert cfg.shuffle is True
    assert cfg.stratify is False

    # Unseeded (None) allowed
    cfg_none = TrainingConfig(model_id="m1", dataset_id="d1", seed=None, val_split=0.15, test_split=0.15)
    assert cfg_none.seed is None
    assert cfg_none.test_split == 0.15

    # Sum >= 1.0 rejected
    with pytest.raises(ValidationError):
        TrainingConfig(model_id="m1", dataset_id="d1", val_split=0.5, test_split=0.5)

    # Negative seed rejected
    with pytest.raises(ValidationError):
        TrainingConfig(model_id="m1", dataset_id="d1", seed=-1)


# =====================================================================
# 2. Training API & Reproducibility tests (Standard + IDEC)
# =====================================================================

def test_training_3way_split_and_seed_reproducibility(tmp_path):
    init_database()
    project_id = _create_project("TrainSplitProj")
    ds_id = _register_classification_csv(tmp_path, project_id, n_rows=40, name="train_cls_3way")

    # Build two identical models with the same seed so initial weights match
    apply_random_seed(777)
    m1 = _build_mlp_classifier(project_id, name="MLP_Seed_1")
    apply_random_seed(777)
    m2 = _build_mlp_classifier(project_id, name="MLP_Seed_2")

    payload_base = {
        "dataset_id": ds_id,
        "epochs": 3,
        "batch_size": 8,
        "learning_rate": 0.01,
        "val_split": 0.15,
        "test_split": 0.15,
        "seed": 123,
        "shuffle": True,
        "stratify": True,
        "early_stopping": False,
    }

    r1 = client.post("/api/training/start", json={**payload_base, "model_id": m1})
    assert r1.status_code == 200, r1.text
    s1 = _wait_for_job(r1.json()["job_id"])
    assert s1["status"] == "completed", s1.get("error")

    r2 = client.post("/api/training/start", json={**payload_base, "model_id": m2})
    assert r2.status_code == 200, r2.text
    s2 = _wait_for_job(r2.json()["job_id"])
    assert s2["status"] == "completed", s2.get("error")

    ev1 = s1["evaluation"]
    ev2 = s2["evaluation"]
    assert ev1["evaluated_on"] == "test"
    si = ev1["split_info"]
    assert si["total_samples"] == 40
    assert si["test_count"] == 6
    assert si["val_count"] == 6
    assert si["train_count"] == 28
    assert si["seed"] == 123
    assert si["stratify_applied"] is True
    # Confusion matrix total matches held-out test set size (6), NOT full dataset or val set
    cm_sum = sum(sum(row) for row in ev1["confusion_matrix"])
    assert cm_sum == 6

    # Reproducibility: identical seed + identical initial weights -> identical metrics & loss curves
    assert ev1["accuracy"] == ev2["accuracy"]
    assert np.allclose(s1["history"]["loss"], s2["history"]["loss"], atol=1e-4)

    # Validation check via HTTP API: val_split + test_split >= 1.0 returns 422
    bad = client.post("/api/training/start", json={**payload_base, "model_id": m1, "val_split": 0.5, "test_split": 0.5})
    assert bad.status_code == 422


def test_training_with_seed_none_and_idec_3way_split(tmp_path):
    init_database()
    project_id = _create_project("SeedNoneAndIdec")
    ds_id = _register_classification_csv(tmp_path, project_id, n_rows=30, name="idec_3way_ds")

    # 1. Standard model with seed=None
    m_cls = _build_mlp_classifier(project_id, name="MLP_NoSeed")
    r_none = client.post(
        "/api/training/start",
        json={
            "model_id": m_cls,
            "dataset_id": ds_id,
            "epochs": 2,
            "batch_size": 8,
            "val_split": 0.2,
            "test_split": 0.0,
            "seed": None,
            "early_stopping": False,
        },
    )
    assert r_none.status_code == 200
    s_none = _wait_for_job(r_none.json()["job_id"])
    assert s_none["status"] == "completed", s_none.get("error")
    assert s_none["evaluation"]["evaluated_on"] == "val"
    assert s_none["evaluation"]["split_info"]["seed"] is None

    # 2. IDEC model with 3-way split
    m_idec = _build_ae_for_idec(project_id, name="AE_IDEC_3Way")
    r_idec = client.post(
        "/api/training/start",
        json={
            "model_id": m_idec,
            "dataset_id": ds_id,
            "epochs": 2,
            "batch_size": 8,
            "val_split": 0.2,
            "test_split": 0.2,
            "seed": 99,
            "idec_mode": True,
            "n_clusters": 3,
            "pretrain_epochs": 1,
            "early_stopping": False,
        },
    )
    assert r_idec.status_code == 200
    s_idec = _wait_for_job(r_idec.json()["job_id"])
    assert s_idec["status"] == "completed", s_idec.get("error")
    ev_idec = s_idec["evaluation"]
    assert ev_idec["evaluated_on"] == "test"
    assert ev_idec["split_info"]["test_count"] == 6
    assert ev_idec["split_info"]["val_count"] == 6
    assert ev_idec["split_info"]["train_count"] == 18
    assert ev_idec["split_info"]["seed"] == 99
    assert sum(ev_idec["cluster_distribution"].values()) == 6


# =====================================================================
# 3. Persistent Dataset Split (DataManager + API)
# =====================================================================

def test_persistent_dataset_split_api_and_alignment(tmp_path):
    init_database()
    project_id = _create_project("DatasetSplitProj")
    ds_id = _register_classification_csv(tmp_path, project_id, n_rows=40, name="signals_main")

    # Apply a column split on parent to create an export_only column, then split dataset
    sc_res = client.post(
        f"/api/data/{ds_id}/split_columns",
        json={
            "source_col": "group_tag",
            "delimiter": "G",
            "targets": [{"index": 1, "name": "group_num", "extract_number": True}],
            "keep_source": True,
            "export_only": True,
        },
    )
    assert sc_res.status_code == 200, sc_res.text

    # 3-way stratified split via API
    res = client.post(
        f"/api/data/{ds_id}/split",
        json={
            "test_size": 0.2,
            "val_size": 0.15,
            "seed": 42,
            "shuffle": True,
            "stratify": True,
            "name_prefix": "expA",
        },
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["parent_dataset_id"] == ds_id
    assert body["total_rows"] == 40
    assert body["seed"] == 42
    assert body["stratify_applied"] is True
    assert set(body["splits"].keys()) == {"train", "val", "test"}
    assert body["splits"]["train"]["name"] == "expA_train"
    assert body["splits"]["val"]["name"] == "expA_val"
    assert body["splits"]["test"]["name"] == "expA_test"
    assert body["splits"]["train"]["row_count"] == 26
    assert body["splits"]["val"]["row_count"] == 6
    assert body["splits"]["test"]["row_count"] == 8

    # Verify disjoint sample_ids and aligned labels/extra columns
    train_id = body["splits"]["train"]["dataset_id"]
    val_id = body["splits"]["val"]["dataset_id"]
    test_id = body["splits"]["test"]["dataset_id"]

    tr_sids = DataManager.load_sample_ids(train_id)
    va_sids = DataManager.load_sample_ids(val_id)
    te_sids = DataManager.load_sample_ids(test_id)
    assert len(tr_sids) == 26 and len(va_sids) == 6 and len(te_sids) == 8
    assert set(tr_sids).isdisjoint(set(va_sids))
    assert set(tr_sids).isdisjoint(set(te_sids))
    assert set(va_sids).isdisjoint(set(te_sids))
    assert len(set(tr_sids) | set(va_sids) | set(te_sids)) == 40

    # Verify CSV export on test child dataset preserves exact sample_ids and extra columns
    csv_res = client.get(f"/api/data/{test_id}/export_csv")
    assert csv_res.status_code == 200
    csv_lines = [ln for ln in csv_res.text.strip().splitlines() if ln.strip()]
    assert len(csv_lines) == 1 + 8  # header + 8 rows
    header = csv_lines[0].split(",")
    assert header[0] == "input_id"
    assert "group_num" in header
    exported_ids = [ln.split(",")[0] for ln in csv_lines[1:]]
    assert exported_ids == te_sids

    # Reproducibility: same seed produces identical test sample_ids; different seed differs
    res_same = client.post(
        f"/api/data/{ds_id}/split",
        json={"test_size": 0.2, "val_size": 0.15, "seed": 42, "shuffle": True, "stratify": True, "name_prefix": "expB"},
    )
    assert res_same.status_code == 200
    assert DataManager.load_sample_ids(res_same.json()["splits"]["test"]["dataset_id"]) == te_sids

    res_diff = client.post(
        f"/api/data/{ds_id}/split",
        json={"test_size": 0.2, "val_size": 0.15, "seed": 999, "shuffle": True, "stratify": True, "name_prefix": "expC"},
    )
    assert res_diff.status_code == 200
    assert DataManager.load_sample_ids(res_diff.json()["splits"]["test"]["dataset_id"]) != te_sids

    # Validation error checks
    assert client.post(f"/api/data/{ds_id}/split", json={"test_size": 0.0, "val_size": 0.0}).status_code == 422
    assert client.post(f"/api/data/{ds_id}/split", json={"test_size": 0.6, "val_size": 0.4}).status_code == 422
    assert client.post("/api/data/nonexistent-id/split", json={"test_size": 0.2}).status_code == 404


# =====================================================================
# 4. Workflow Engine: train_test_split node & model_train seed/test_split
# =====================================================================

def test_workflow_train_test_split_node_and_model_train_seed(tmp_path):
    init_database()
    project_id = _create_project("WorkflowSplitProj")
    ds_id = _register_classification_csv(tmp_path, project_id, n_rows=30, name="wf_split_ds")

    catalog = NodeEngine.get_node_catalog()
    assert "train_test_split" in catalog
    assert "test_split" in catalog["model_train"]["parameters"]
    assert "random_state" in catalog["model_train"]["parameters"]

    # End-to-end DAG: Data Source -> CSV Parser -> Train/Test Split -> Train Model (train branch) -> Model Evaluate (test branch)
    graph = {
        "nodes": [
            {"id": "1", "type": "data_source", "properties": {"dataset_id": ds_id}},
            {"id": "2", "type": "csv_parser", "properties": {}},
            {
                "id": "3",
                "type": "train_test_split",
                "properties": {"test_size": 0.2, "random_state": 42, "shuffle": True, "stratify": True},
            },
            {
                "id": "4",
                "type": "model_train",
                "properties": {
                    "architecture": "mlp_classifier",
                    "epochs": 2,
                    "batch_size": 8,
                    "validation_split": 0.2,
                    "test_split": 0.0,
                    "random_state": 42,
                    "persist_training_data": False,
                },
            },
            {"id": "5", "type": "model_evaluate", "properties": {"task": "classification"}},
        ],
        "links": [
            [1, "1", 0, "2", 0],
            [2, "2", 0, "3", 0],
            [3, "2", 1, "3", 1],
            [4, "3", 0, "4", 0],  # train_signals -> model_train.signals
            [5, "3", 1, "4", 1],  # train_labels -> model_train.labels
            [6, "4", 0, "5", 0],  # trained_model -> model_evaluate.model
            [7, "3", 2, "5", 1],  # test_signals -> model_evaluate.signals
            [8, "3", 3, "5", 2],  # test_labels -> model_evaluate.labels
        ],
    }

    result = WorkflowEngine.execute_workflow(project_id, graph)
    assert result["success"] is True, result
    split_res = result["node_results"]["3"]
    assert split_res["metrics"]["train_count"] == 24
    assert split_res["metrics"]["test_count"] == 6
    assert split_res["metrics"]["seed"] == 42
    assert split_res["metrics"]["stratify_applied"] is True

    eval_res = result["node_results"]["5"]
    assert eval_res["metrics"]["n_samples"] == 6  # Evaluated strictly on held-out test branch!

    # Direct model_train with built-in test_split + random_state
    graph_direct = {
        "nodes": [
            {"id": "1", "type": "data_source", "properties": {"dataset_id": ds_id}},
            {"id": "2", "type": "csv_parser", "properties": {}},
            {
                "id": "3",
                "type": "model_train",
                "properties": {
                    "architecture": "mlp_classifier",
                    "epochs": 2,
                    "batch_size": 8,
                    "validation_split": 0.2,
                    "test_split": 0.2,
                    "random_state": 55,
                    "stratify": True,
                    "persist_training_data": False,
                },
            },
        ],
        "links": [
            [1, "1", 0, "2", 0],
            [2, "2", 0, "3", 0],
            [3, "2", 1, "3", 1],
        ],
    }
    res_direct = WorkflowEngine.execute_workflow(project_id, graph_direct)
    assert res_direct["success"] is True, res_direct
    m_train = res_direct["node_results"]["3"]["metrics"]
    assert m_train["seed"] == 55
    assert m_train["evaluation"]["evaluated_on"] == "test"
    assert m_train["split_info"]["test_count"] == 6
    assert m_train["split_info"]["val_count"] == 6
    assert m_train["split_info"]["train_count"] == 18


# =====================================================================
# 5. Exported Python Script parameterization
# =====================================================================

def test_exported_python_script_uses_configured_split_and_seed():
    graph = {
        "nodes": [
            {"id": "1", "type": "keras/input", "properties": {"shape": "8"}},
            {"id": "2", "type": "keras/dense", "properties": {"units": 4, "activation": "softmax"}},
        ],
        "links": [[1, "1", 0, "2", 0]],
    }
    code = KerasModelBuilder.generate_functional_python_code(
        graph_data=graph,
        model_name="TestExport",
        task_type="classification",
        val_split=0.15,
        test_split=0.15,
        seed=123,
    )
    assert "RANDOM_SEED = 123" in code
    assert "VAL_SPLIT = 0.15" in code
    assert "TEST_SPLIT = 0.15" in code
    assert "keras.utils.set_random_seed(RANDOM_SEED)" in code
    compile(code, "<exported_script>", "exec")


# =====================================================================
# 6. MCP Tools: split_dataset & start_training with test_split/seed
# =====================================================================

def test_mcp_split_dataset_and_start_training_with_test_split(tmp_path):
    init_database()
    project_id = _create_project("MCPSplitProj")
    ds_id = _register_classification_csv(tmp_path, project_id, n_rows=30, name="mcp_split_ds")
    model_id = _build_mlp_classifier(project_id, name="MCP_Split_MLP")

    async def _run():
        mcp = create_mcp_server()
        split_out = await mcp.call_tool(
            "split_dataset",
            {
                "dataset_id": ds_id,
                "test_size": 0.2,
                "val_size": 0.1,
                "seed": 77,
                "stratify": True,
                "name_prefix": "mcp_ds",
            },
        )
        split_data = json.loads(split_out[0][0].text if isinstance(split_out, tuple) else split_out[0].text)
        assert split_data["seed"] == 77
        assert split_data["splits"]["test"]["row_count"] == 6
        assert split_data["splits"]["val"]["row_count"] == 3
        assert split_data["splits"]["train"]["row_count"] == 21

        train_out = await mcp.call_tool(
            "start_training",
            {
                "model_id": model_id,
                "dataset_id": ds_id,
                "epochs": 2,
                "batch_size": 8,
                "val_split": 0.2,
                "test_split": 0.2,
                "seed": 77,
                "stratify": True,
                "early_stopping": False,
            },
        )
        train_data = json.loads(train_out[0][0].text if isinstance(train_out, tuple) else train_out[0].text)
        return train_data["job_id"]

    job_id = anyio.run(_run)
    status = _wait_for_job(job_id)
    assert status["status"] == "completed", status.get("error")
    assert status["evaluation"]["evaluated_on"] == "test"
    assert status["evaluation"]["split_info"]["seed"] == 77


# =====================================================================
# 7. UI Template Smoke Checks
# =====================================================================

def test_ui_templates_expose_split_and_seed_controls():
    r_train = client.get("/training")
    assert r_train.status_code == 200
    for marker in ("train-val-split", "train-test-split", "train-seed", "train-shuffle", "train-stratify", "train-split-summary-text"):
        assert marker in r_train.text

    r_dm = client.get("/data-manager")
    assert r_dm.status_code == 200
    for marker in ("split-dataset-modal", "split-ds-test-size", "split-ds-val-size", "split-ds-seed"):
        assert marker in r_dm.text

    r_wf = client.get("/workflow-builder")
    assert r_wf.status_code == 200
    assert "train_test_split" in r_wf.text
