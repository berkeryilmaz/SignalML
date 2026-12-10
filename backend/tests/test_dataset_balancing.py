"""
Comprehensive tests for Dataset Class/Group Balancing across:
  1. Pure balance_utils (undersample, oversample, hybrid, signal_jitter, smote, multi-column keys, unique IDs)
  2. DataManager + REST API (/balance_preview, /balance) including Column Split extra_columns & Train split workflow
  3. Visual Workflow Builder `balance_classes` node (both label-based and extra_column-based balancing)
  4. UI markers & JS syntax checks (data_manager.html, workflow_builder.html, workflow_editor.js)
"""

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.core import config as core_config
from app.core import database as core_db
from app.services import data_manager as dm_mod
from app.services.balance_utils import (
    balance_samples,
    compute_group_keys,
    make_unique_sample_ids,
)


@pytest.fixture()
def isolated_env(tmp_path, monkeypatch):
    db_path = tmp_path / "test_balance.db"
    datasets_dir = tmp_path / "datasets"
    datasets_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(core_config, "DATABASE_PATH", db_path, raising=False)
    monkeypatch.setattr(core_db, "DATABASE_PATH", db_path, raising=False)
    monkeypatch.setattr(core_config, "DATASETS_DIR", datasets_dir, raising=False)
    monkeypatch.setattr(dm_mod, "DATASETS_DIR", datasets_dir, raising=False)
    core_db.init_database()
    return tmp_path


def test_balance_utils_all_strategies_and_determinism():
    rng = np.random.default_rng(123)
    # 3 imbalanced groups: A=30, B=10, C=5
    X_a = rng.normal(0.0, 0.2, size=(30, 12)).astype(np.float32)
    X_b = rng.normal(5.0, 0.2, size=(10, 12)).astype(np.float32)
    X_c = rng.normal(10.0, 0.2, size=(5, 12)).astype(np.float32)
    X = np.vstack([X_a, X_b, X_c])
    cond = ["A"] * 30 + ["B"] * 10 + ["C"] * 5
    load = (["L1", "L2"] * 15) + (["L1", "L2"] * 5) + ["L1", "L1", "L2", "L2", "L1"]
    sids = [f"sig_{i}" for i in range(45)]

    keys_1, dist_1 = compute_group_keys({"Condition": cond}, ["Condition"])
    assert dist_1 == {"A": 30, "B": 10, "C": 5}

    # Composite multi-column keys
    keys_2, dist_2 = compute_group_keys({"Condition": cond, "Load": load}, ["Condition", "Load"])
    assert dist_2["A | L1"] == 15
    assert dist_2["C | L2"] == 2
    assert len(keys_2) == 45

    # 1. Undersample (default min = 5)
    r_under = balance_samples(X, keys_1, strategy="undersample", seed=42)
    assert r_under["after_distribution"] == {"A": 5, "B": 5, "C": 5}
    assert r_under["n_after"] == 15
    assert r_under["n_synthetic"] == 0
    # Deterministic with same seed
    r_under_2 = balance_samples(X, keys_1, strategy="undersample", seed=42)
    assert np.array_equal(r_under["source_indices"], r_under_2["source_indices"])

    # 2. Oversample (default max = 30)
    r_over = balance_samples(X, keys_1, strategy="oversample", seed=42)
    assert r_over["after_distribution"] == {"A": 30, "B": 30, "C": 30}
    assert r_over["n_duplicated"] == 45
    unique_ids = make_unique_sample_ids(sids, r_over["source_indices"], r_over["is_synthetic"])
    assert len(unique_ids) == 90
    assert len(set(unique_ids)) == 90

    # 3. Hybrid (target_count = 12)
    r_hyb = balance_samples(X, keys_1, strategy="hybrid", target_count=12, seed=42)
    assert r_hyb["after_distribution"] == {"A": 12, "B": 12, "C": 12}
    assert r_hyb["n_after"] == 36

    # 4. Signal Jitter (target_count = 15)
    r_jit = balance_samples(X, keys_1, strategy="signal_jitter", target_count=15, noise_std=0.02, seed=42)
    assert r_jit["after_distribution"] == {"A": 15, "B": 15, "C": 15}
    assert r_jit["n_synthetic"] == (15 - 10) + (15 - 5)
    jit_ids = make_unique_sample_ids(sids, r_jit["source_indices"], r_jit["is_synthetic"])
    assert len(set(jit_ids)) == 45
    assert any("__syn" in sid for sid in jit_ids)

    # 5. SMOTE (default max = 30)
    r_smote = balance_samples(X, keys_1, strategy="smote", k_neighbors=3, seed=42)
    assert r_smote["after_distribution"] == {"A": 30, "B": 30, "C": 30}
    assert r_smote["n_synthetic"] == (30 - 10) + (30 - 5)


def test_data_manager_column_split_then_train_split_then_balance(isolated_env, tmp_path):
    """End-to-end test: import -> Column Split -> Train/Test Split -> Balance Preview & Balance by extra_columns."""
    from app.main import app
    from app.services.data_manager import DataManager

    client = TestClient(app)
    r_proj = client.post("/api/projects/", json={"name": "BalanceE2E", "description": "Test"})
    assert r_proj.status_code == 200
    proj_id = r_proj.json()["id"]

    # Create imbalanced dataset with structured IDs: "<Condition>_<Load>_<idx>"
    rng = np.random.default_rng(9)
    rows = []
    spec = [("Normal", "L1", 24, 0), ("Normal", "L2", 16, 0), ("Fault", "L1", 8, 1), ("Fault", "L2", 8, 1)]
    idx = 0
    for cond, load, cnt, lbl in spec:
        for _ in range(cnt):
            sig = rng.normal(loc=float(lbl) * 3.0, scale=0.3, size=8)
            row = {"sample_id": f"{cond}_{load}_{idx}", "label": lbl}
            for j, v in enumerate(sig):
                row[f"t{j}"] = float(v)
            rows.append(row)
            idx += 1

    csv_path = tmp_path / "structured_signals.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    ds = DataManager.register_dataset(
        proj_id,
        "StructuredSignals",
        csv_path,
        has_header=True,
        label_col="label",
    )
    ds_id = ds["id"]

    # Step 1: Extract Condition and Load from sample_id via Column Split
    r_col = client.post(
        f"/api/data/{ds_id}/split_columns",
        json={
            "source_col": "sample_id",
            "delimiter": "_",
            "targets": [{"index": 0, "name": "Condition"}, {"index": 1, "name": "Load"}],
            "keep_source": True,
            "export_only": True,
        },
    )
    assert r_col.status_code == 200, r_col.text

    # Preview on full (unsplit) dataset warns split_role is None
    r_prev_full = client.get(f"/api/data/{ds_id}/balance_preview", params={"columns": "Condition"})
    assert r_prev_full.status_code == 200, r_prev_full.text
    prev_full = r_prev_full.json()
    avail_names = {c["name"] for c in prev_full["available_columns"]}
    assert {"label", "Condition", "Load"}.issubset(avail_names)
    assert prev_full["distribution"] == {"Fault": 16, "Normal": 40}
    assert prev_full["is_split_child"] is False

    # Step 2: Split into Train / Test (stratified)
    r_split = client.post(
        f"/api/data/{ds_id}/split",
        json={"test_size": 0.25, "val_size": 0.0, "seed": 42, "shuffle": True, "stratify": True},
    )
    assert r_split.status_code == 200, r_split.text
    train_id = r_split.json()["splits"]["train"]["id"]

    # Preview on Train split confirms split_role == "train" and composite Condition+Load distribution
    r_prev_tr = client.get(f"/api/data/{train_id}/balance_preview", params={"columns": "Condition,Load"})
    assert r_prev_tr.status_code == 200, r_prev_tr.text
    prev_tr = r_prev_tr.json()
    assert prev_tr["is_split_child"] is True
    assert prev_tr["split_role"] == "train"
    assert prev_tr["num_groups"] == 4

    # Step 3: Balance Train split by composite (Condition, Load) using signal_jitter to target=12
    r_bal = client.post(
        f"/api/data/{train_id}/balance",
        json={
            "balance_columns": ["Condition", "Load"],
            "strategy": "signal_jitter",
            "target_count": 12,
            "noise_std": 0.02,
            "seed": 42,
            "name": "TrainBalanced_CondLoad",
        },
    )
    assert r_bal.status_code == 200, r_bal.text
    bal = r_bal.json()
    assert bal["name"] == "TrainBalanced_CondLoad"
    assert all(v == 12 for v in bal["after_distribution"].values())
    assert len(bal["after_distribution"]) == 4
    assert bal["balance_info"]["n_after"] == 48

    # Verify balanced dataset extra_columns and sample_ids are persisted & unique
    bal_extra = DataManager.load_extra_columns(bal["id"])
    assert len(bal_extra["Condition"]) == 48
    assert len(bal_extra["Load"]) == 48
    r_sids = client.get(f"/api/data/{bal['id']}/sample_ids")
    assert r_sids.status_code == 200
    sids_payload = r_sids.json()
    bal_sids = sids_payload["sample_ids"] if isinstance(sids_payload, dict) else sids_payload
    assert len(bal_sids) == 48
    assert len(set(bal_sids)) == 48

    # Also test SMOTE by single extra_column ("Condition")
    r_smote = client.post(
        f"/api/data/{train_id}/balance",
        json={"balance_columns": ["Condition"], "strategy": "smote", "k_neighbors": 3, "seed": 7},
    )
    assert r_smote.status_code == 200, r_smote.text
    sm = r_smote.json()
    vals = list(sm["after_distribution"].values())
    assert len(vals) == 2 and vals[0] == vals[1]


def test_workflow_balance_classes_node_and_ui_assets(isolated_env, tmp_path):
    """Tests `balance_classes` node in WorkflowEngine (both labels and extra_columns) + UI/JS syntax."""
    from app.main import app
    from app.services.data_manager import DataManager
    from app.services.node_engine import NODE_CATALOG
    from app.services.workflow_engine import WorkflowEngine

    assert "balance_classes" in NODE_CATALOG
    client = TestClient(app)
    proj_id = client.post("/api/projects/", json={"name": "WfBalanceProj", "description": "Test"}).json()["id"]

    rng = np.random.default_rng(5)
    rows = []
    for i in range(30):
        lbl = 0 if i < 24 else 1
        cond = "Maj" if i < 24 else "Min"
        sig = rng.normal(float(lbl) * 2.0, 0.2, size=6)
        row = {"sample_id": f"{cond}_{i}", "label": lbl}
        for j, v in enumerate(sig):
            row[f"f{j}"] = float(v)
        rows.append(row)
    csv_path = tmp_path / "wf_imbal.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    ds = DataManager.register_dataset(proj_id, "WfImbal", csv_path, has_header=True, label_col="label")
    ds_id = ds["id"]
    DataManager.apply_split_to_registered_dataset(
        ds_id,
        rule={"source_col": "sample_id", "delimiter": "_", "targets": [{"index": 0, "name": "Cond"}], "export_only": True},
    )

    # Workflow: data_source -> csv_parser -> balance_classes (by extra column 'Cond', strategy='oversample')
    graph = {
        "nodes": [
            {"id": 1, "type": "data_source", "properties": {"dataset_id": ds_id}},
            {"id": 2, "type": "csv_parser", "properties": {"has_header": True}},
            {
                "id": 3,
                "type": "balance_classes",
                "properties": {
                    "balance_columns": "Cond",
                    "strategy": "oversample",
                    "target_count": 0,
                    "random_state": 42,
                    "shuffle": True,
                },
            },
        ],
        "links": [
            [1, 1, 0, 2, 0, "DATASET"],
            [2, 2, 0, 3, 0, "SIGNAL"],
            [3, 2, 1, 3, 1, "LABEL_ARRAY"],
        ],
    }
    res = WorkflowEngine.execute_workflow(proj_id, graph)
    assert res["success"] is True, res
    bal_status = res["node_results"]["3"]
    assert bal_status["metrics"]["before_distribution"] == {"Maj": 24, "Min": 6}
    assert bal_status["metrics"]["after_distribution"] == {"Maj": 24, "Min": 24}
    assert bal_status["metrics"]["n_after"] == 48

    # UI markers & JS syntax validation
    dm_html = client.get("/data-manager")
    assert dm_html.status_code == 200
    for marker in (
        "balance-dataset-modal",
        "openBalanceDatasetModal",
        "submitBalanceDataset",
        "balance-columns-chips",
        "balance-dist-preview",
        "balance-strategy",
        "/balance_preview",
        "/balance",
    ):
        assert marker in dm_html.text, f"Missing marker '{marker}' in data_manager.html"

    wf_html = client.get("/workflow-builder")
    assert wf_html.status_code == 200
    assert "addWfNode('balance_classes')" in wf_html.text

    node_bin = shutil.which("node")
    assert node_bin
    app_dir = Path(__file__).resolve().parents[1] / "app"
    chk_wf = subprocess.run([node_bin, "--check", str(app_dir / "static" / "js" / "workflow_editor.js")], capture_output=True, text=True)
    assert chk_wf.returncode == 0, chk_wf.stderr

    inline_scripts = re.findall(r"<script>([\s\S]*?)</script>", (app_dir / "templates" / "data_manager.html").read_text(encoding="utf-8"))
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=True) as tf:
        tf.write("\n".join(inline_scripts))
        tf.flush()
        chk_dm = subprocess.run([node_bin, "--check", tf.name], capture_output=True, text=True)
        assert chk_dm.returncode == 0, chk_dm.stderr


def test_training_with_external_val_and_test_datasets_and_eval_ui(isolated_env, tmp_path):
    """Tests training with separate val_dataset_id & test_dataset_id, training history, and evaluation UI markers."""
    import time
    from app.main import app
    from app.services.data_manager import DataManager
    from app.services.keras_model_builder import KerasModelBuilder

    client = TestClient(app)
    proj_id = client.post("/api/projects/", json={"name": "ExtSplitTrainProj", "description": "Test"}).json()["id"]

    rng = np.random.default_rng(11)
    rows = []
    for i in range(60):
        lbl = 0 if i < 42 else 1
        sig = rng.normal(float(lbl) * 3.0, 0.3, size=8)
        row = {"sample_id": f"S_{i}", "label": lbl}
        for j, v in enumerate(sig):
            row[f"x{j}"] = float(v)
        rows.append(row)
    csv_path = tmp_path / "ext_train_ds.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    ds = DataManager.register_dataset(proj_id, "ExtSplitDS", csv_path, has_header=True, label_col="label")
    ds_id = ds["id"]

    # 3-way split into train / val / test
    r_split = client.post(
        f"/api/data/{ds_id}/split",
        json={"test_size": 0.2, "val_size": 0.2, "seed": 42, "shuffle": True, "stratify": True},
    )
    assert r_split.status_code == 200, r_split.text
    splits = r_split.json()["splits"]
    train_id = splits["train"]["id"]
    val_id = splits["val"]["id"]
    test_id = splits["test"]["id"]

    # Balance ONLY the train split
    r_bal = client.post(
        f"/api/data/{train_id}/balance",
        json={"balance_columns": ["label"], "strategy": "oversample", "seed": 42},
    )
    assert r_bal.status_code == 200, r_bal.text
    bal_train_id = r_bal.json()["id"]

    # Build a small classification model via /api/models/build
    model_graph = {
        "nodes": [
            {"id": "1", "type": "keras/input", "properties": {"shape": "8"}},
            {"id": "2", "type": "keras/dense", "properties": {"units": 8, "activation": "relu"}},
            {"id": "3", "type": "keras/dense", "properties": {"units": 2, "activation": "softmax"}},
        ],
        "links": [
            [1, "1", 0, "2", 0],
            [2, "2", 0, "3", 0],
        ],
    }
    r_model = client.post(
        "/api/models/build",
        json={
            "project_id": proj_id,
            "name": "ExtSplitClassifier",
            "task_type": "classification",
            "graph": model_graph,
        },
    )
    assert r_model.status_code == 200, r_model.text
    model_id = r_model.json()["model_id"]

    # Start training with balanced train + separate external val & test datasets
    r_start = client.post(
        "/api/training/start",
        json={
            "model_id": model_id,
            "dataset_id": bal_train_id,
            "val_dataset_id": val_id,
            "test_dataset_id": test_id,
            "epochs": 3,
            "batch_size": 8,
            "val_split": 0.0,
            "test_split": 0.0,
            "early_stopping": False,
            "seed": 42,
        },
    )
    assert r_start.status_code == 200, r_start.text
    job_id = r_start.json()["job_id"]

    # Wait for training job completion
    status_data = None
    for _ in range(120):
        st = client.get(f"/api/training/status/{job_id}").json()
        if st["status"] in ("completed", "failed", "stopped"):
            status_data = st
            break
        time.sleep(0.1)

    assert status_data is not None and status_data["status"] == "completed", status_data
    split_info = status_data["evaluation"]["split_info"]
    assert split_info["external_val"] is True
    assert split_info["external_test"] is True
    assert split_info["val_dataset_id"] == val_id
    assert split_info["test_dataset_id"] == test_id
    assert split_info["evaluated_on"] == "test"
    assert split_info["val_count"] == splits["val"]["row_count"]
    assert split_info["test_count"] == splits["test"]["row_count"]
    assert len(status_data["history"]["loss"]) == 3
    assert len(status_data["history"]["val_loss"]) == 3

    # Verify history endpoint exposes the epoch history for evaluation page
    hist_res = client.get(f"/api/training/history/{model_id}")
    assert hist_res.status_code == 200
    runs = hist_res.json()
    assert len(runs) >= 1
    assert len(runs[0]["history"]["loss"]) == 3
    assert len(runs[0]["history"]["val_loss"]) == 3

    # Verify Training & Evaluation UI markers + JS syntax
    tr_html = client.get("/training")
    assert tr_html.status_code == 200
    for marker in (
        "train-val-dataset-select",
        "train-test-dataset-select",
        "autoMatchSiblingDatasets",
        "val_dataset_id",
        "test_dataset_id",
    ):
        assert marker in tr_html.text, f"Missing marker '{marker}' in training.html"

    ev_html = client.get("/evaluation")
    assert ev_html.status_code == 200
    for marker in (
        "eval-run-select",
        "eval-history-card",
        "eval-loss-chart",
        "eval-metric-chart",
    ):
        assert marker in ev_html.text, f"Missing marker '{marker}' in model_evaluation.html"

    node_bin = shutil.which("node")
    assert node_bin
    app_dir = Path(__file__).resolve().parents[1] / "app"
    for tpl in ("training.html", "model_evaluation.html"):
        scripts = re.findall(r"<script>([\s\S]*?)</script>", (app_dir / "templates" / tpl).read_text(encoding="utf-8"))
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=True) as tf:
            tf.write("\n".join(scripts))
            tf.flush()
            chk = subprocess.run([node_bin, "--check", tf.name], capture_output=True, text=True)
            assert chk.returncode == 0, f"Syntax error in {tpl}: {chk.stderr}"
