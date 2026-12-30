"""
Comprehensive tests for training-run provenance isolation and weight-reset boundaries
across Research Flow lineage, ML Experiment Records, Provenance Reports, PDF rendering,
and project duplication.

Scenarios covered:
  1. No future-run time travel (exact `AuPd RPC (Copy)` scenario), tested both for
     newly extracted features and legacy rows with `training_run_id = NULL`.
  2. Standalone `POST /api/models/{model_id}/reset_weights` boundary isolation +
     weight-drift limitation notice (`model_weights_modified_after_extraction`).
  3. Training-time `reset_weights=True` boundary isolation + PDF rendering via both
     `pdf_report_service.render_experiment_record_pdf` and the HTTP PDF endpoint.
  4. Contiguous `resume=True` chain preservation (chronological Run 1 -> Run 2).
  5. Reset without retraining (Feature `training_run_id == ""`, 0 attached runs).
  6. `POST /api/projects/{id}/duplicate` clones `training_runs` with remapped IDs,
     original timestamps, and isolated post-duplication provenance.
"""

from __future__ import annotations

import io
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import keras
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pypdf import PdfReader

from app.core.config import MODELS_DIR
from app.core.database import ensure_default_project, get_db_connection, init_database
from app.main import app
from app.services.clustering_service import ClusteringService
from app.services.data_manager import DataManager
from app.services.feature_extraction import FeatureExtractor
from app.services.keras_model_builder import KerasModelBuilder
from app.services.lineage_service import LineageService
from app.services.pdf_report_service import render_experiment_record_pdf
from app.services.reporting.experiment_record import ExperimentRecordService
from app.services.training_service import TrainingService


@pytest.fixture(autouse=True)
def setup_db():
    init_database()
    ensure_default_project()


def _create_project(name: str) -> str:
    proj_id = f"proj-tp-{uuid.uuid4().hex[:8]}"
    now = datetime.now(timezone.utc).isoformat()
    with get_db_connection() as conn:
        conn.execute(
            "INSERT INTO projects (id, name, description, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (proj_id, name, "training provenance test project", now, now),
        )
        conn.commit()
    return proj_id


def _create_classification_dataset(tmp_path: Path, proj_id: str, name: str) -> str:
    rng = np.random.default_rng(17)
    X = rng.normal(0.0, 1.0, size=(32, 8)).astype(np.float32)
    X[16:] += 2.0
    y = np.array([0] * 16 + [1] * 16, dtype=np.int32)
    csv_path = tmp_path / f"{name}_{uuid.uuid4().hex[:6]}.csv"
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


def _build_and_register_mlp(
    proj_id: str,
    name: str = "ProvenanceMLP",
    seed: int = 42,
) -> tuple[str, str, Path]:
    """Builds and saves an MLP inside MODELS_DIR/{proj_id}/ so duplication copies the file."""
    model_id = f"mdl-tp-{uuid.uuid4().hex[:8]}"
    keras.utils.set_random_seed(seed)
    graph = {
        "nodes": [
            {"id": "1", "type": "input", "properties": {"shape": "8"}},
            {"id": "2", "type": "dense", "properties": {"units": 6, "activation": "relu", "custom_name": "Latent"}},
            {"id": "3", "type": "dense", "properties": {"units": 2, "activation": "softmax"}},
        ],
        "links": [
            ["l1", "1", 0, "2", 0],
            ["l2", "2", 0, "3", 0],
        ],
    }
    model, summary = KerasModelBuilder.build_model(graph)
    compiled = KerasModelBuilder.compile_model(
        model, optimizer="sgd", learning_rate=0.01, loss="sparse_categorical_crossentropy"
    )
    model_dir = MODELS_DIR / proj_id
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"{model_id}.keras"
    compiled.save(str(model_path))

    layer_name = compiled.layers[1].name
    total_params = int(summary.get("total_params", 0))
    trainable_params = int(summary.get("trainable_params", total_params))
    non_trainable_params = int(summary.get("non_trainable_params", total_params - trainable_params))
    now = datetime.now(timezone.utc).isoformat()
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO models (
                id, project_id, name, task_type, graph_json, summary_json,
                weights_path, trainable_params, non_trainable_params, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                model_id,
                proj_id,
                name,
                "classification",
                json.dumps(graph),
                json.dumps(summary),
                str(model_path),
                trainable_params,
                non_trainable_params,
                now,
                now,
            ),
        )
        conn.commit()
    return model_id, layer_name, model_path


def _run_training(
    proj_id: str,
    model_id: str,
    dataset_id: str,
    *,
    epochs: int = 2,
    learning_rate: float = 0.01,
    optimizer: str = "sgd",
    resume: bool = False,
    reset_weights: bool = False,
    seed: int = 42,
    extra_config: Optional[Dict[str, Any]] = None,
) -> str:
    cfg: Dict[str, Any] = {
        "model_id": model_id,
        "dataset_id": dataset_id,
        "epochs": epochs,
        "batch_size": 8,
        "learning_rate": learning_rate,
        "optimizer": optimizer,
        "val_split": 0.25,
        "shuffle": False,
        "seed": seed,
        "early_stopping": False,
        "resume": resume,
        "reset_weights": reset_weights,
    }
    if extra_config:
        cfg.update(extra_config)
    job = TrainingService.start_training(
        project_id=proj_id,
        model_id=model_id,
        dataset_id=dataset_id,
        config=cfg,
    )
    job.thread.join(timeout=30.0)
    assert job.status == "completed", f"Training failed: {job.error_message}"
    return job.job_id


def _extract_and_cluster(
    proj_id: str,
    model_id: str,
    dataset_id: str,
    layer_name: str,
) -> tuple[str, str]:
    feat_res = FeatureExtractor.extract_features(
        project_id=proj_id,
        model_id=model_id,
        dataset_id=dataset_id,
        layer_name=layer_name,
    )
    feat_id = feat_res["feature_id"]
    clust_res = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="features",
        source_id=feat_id,
        algorithm="kmeans",
        n_clusters=2,
        reduction_method="pca",
    )
    return feat_id, clust_res["clustering_id"]


def _lineage_training_run_ids(lineage: Dict[str, Any]) -> List[str]:
    step_ids = [
        str(s["entity_id"])
        for s in lineage.get("steps", [])
        if s.get("node_kind") == "training_run"
    ]
    node_ids = [
        str(n["entity_id"])
        for n in (lineage.get("subgraph") or {}).get("nodes", [])
        if n.get("entity_type") == "training_run"
    ]
    assert step_ids == node_ids, f"Mismatch between steps ({step_ids}) and subgraph nodes ({node_ids})"
    return step_ids


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    assert len(reader.pages) >= 1
    return "\n".join((p.extract_text() or "") for p in reader.pages)


def test_no_future_run_time_travel_new_and_legacy_features(tmp_path: Path):
    """
    Test 1: Exact `AuPd RPC (Copy)` scenario.
    Model -> Feature 1 (T1) -> Clustering 1 (T2) -> Training Run 1 (T3) -> Feature 2 (T4) -> Clustering 2 (T5).
    Verified both with newly extracted features (explicit pins) and with legacy NULL pins.
    """
    proj_id = _create_project("NoFutureTimeTravel")
    ds_id = _create_classification_dataset(tmp_path, proj_id, "time_travel_ds")
    model_id, layer_name, _ = _build_and_register_mlp(proj_id, name="TimeTravelNet")

    # T1 -> T2: Extract and cluster BEFORE any training run exists
    feat1_id, c1_id = _extract_and_cluster(proj_id, model_id, ds_id, layer_name)

    # T3: Train Run 1 later
    run1_id = _run_training(proj_id, model_id, ds_id, epochs=2, learning_rate=0.01, optimizer="sgd")

    # T4 -> T5: Extract and cluster AFTER Run 1
    feat2_id, c2_id = _extract_and_cluster(proj_id, model_id, ds_id, layer_name)

    # --- Newly extracted features (explicit training_run_id pins) ---
    with get_db_connection() as conn:
        f1_row = dict(conn.execute("SELECT training_run_id FROM features WHERE id = ?", (feat1_id,)).fetchone())
        f2_row = dict(conn.execute("SELECT training_run_id FROM features WHERE id = ?", (feat2_id,)).fetchone())
    assert f1_row["training_run_id"] == ""
    assert f2_row["training_run_id"] == run1_id

    lin_c1_new = LineageService.get_entity_lineage("clustering", c1_id)
    rec_c1_new = ExperimentRecordService.build_experiment_record("clustering", c1_id)
    assert _lineage_training_run_ids(lin_c1_new) == []
    assert rec_c1_new["sections"]["training_configuration"]["runs"] == []
    assert rec_c1_new["sections"]["training_history"]["runs"] == []
    assert rec_c1_new["sections"]["training_configuration"]["applicable"] is False

    lin_c2_new = LineageService.get_entity_lineage("clustering", c2_id)
    rec_c2_new = ExperimentRecordService.build_experiment_record("clustering", c2_id)
    assert _lineage_training_run_ids(lin_c2_new) == [run1_id]
    assert [r["training_run_id"] for r in rec_c2_new["sections"]["training_configuration"]["runs"]] == [run1_id]
    assert [r["training_run_id"] for r in rec_c2_new["sections"]["training_history"]["runs"]] == [run1_id]

    # --- Legacy DB rows (training_run_id = NULL, deterministic T1 < T2 < T3 < T4 < T5) ---
    with get_db_connection() as conn:
        conn.execute(
            "UPDATE features SET training_run_id = NULL, model_weights_sha256 = NULL, created_at = ? WHERE id = ?",
            ("2026-01-01T10:01:00+00:00", feat1_id),
        )
        conn.execute(
            "UPDATE clusterings SET created_at = ? WHERE id = ?",
            ("2026-01-01T10:02:00+00:00", c1_id),
        )
        conn.execute(
            "UPDATE training_runs SET created_at = ?, finished_at = ? WHERE id = ?",
            ("2026-01-01T10:03:00+00:00", "2026-01-01T10:03:30+00:00", run1_id),
        )
        conn.execute(
            "UPDATE features SET training_run_id = NULL, model_weights_sha256 = NULL, created_at = ? WHERE id = ?",
            ("2026-01-01T10:04:00+00:00", feat2_id),
        )
        conn.execute(
            "UPDATE clusterings SET created_at = ? WHERE id = ?",
            ("2026-01-01T10:05:00+00:00", c2_id),
        )
        conn.commit()

    lin_c1_legacy = LineageService.get_entity_lineage("clustering", c1_id)
    rec_c1_legacy = ExperimentRecordService.build_experiment_record("clustering", c1_id)
    assert _lineage_training_run_ids(lin_c1_legacy) == []
    assert rec_c1_legacy["sections"]["training_configuration"]["runs"] == []
    assert rec_c1_legacy["sections"]["training_history"]["runs"] == []
    assert rec_c1_legacy["sections"]["training_configuration"]["applicable"] is False

    lin_c2_legacy = LineageService.get_entity_lineage("clustering", c2_id)
    rec_c2_legacy = ExperimentRecordService.build_experiment_record("clustering", c2_id)
    assert _lineage_training_run_ids(lin_c2_legacy) == [run1_id]
    assert [r["training_run_id"] for r in rec_c2_legacy["sections"]["training_configuration"]["runs"]] == [run1_id]
    assert [r["training_run_id"] for r in rec_c2_legacy["sections"]["training_history"]["runs"]] == [run1_id]


def test_standalone_reset_weights_boundary_isolation_and_drift_notice(tmp_path: Path):
    """
    Test 2: Standalone Reset weights creates a hard provenance boundary between Run 1 and Run 2,
    and flags weight drift in Clustering 1's Section 14 Limitations.
    """
    proj_id = _create_project("StandaloneResetIsolation")
    ds_id = _create_classification_dataset(tmp_path, proj_id, "reset_iso_ds")
    model_id, layer_name, _ = _build_and_register_mlp(proj_id, name="ResetIsoNet")

    run1_id = _run_training(proj_id, model_id, ds_id, epochs=2, learning_rate=0.01, optimizer="sgd", seed=10)
    feat1_id, c1_id = _extract_and_cluster(proj_id, model_id, ds_id, layer_name)

    with TestClient(app) as client:
        reset_res = client.post(f"/api/models/{model_id}/reset_weights", json={"seed": 99})
        assert reset_res.status_code == 200, reset_res.text

    run2_id = _run_training(proj_id, model_id, ds_id, epochs=3, learning_rate=0.002, optimizer="adam", seed=20)
    feat2_id, c2_id = _extract_and_cluster(proj_id, model_id, ds_id, layer_name)

    with get_db_connection() as conn:
        f1 = dict(conn.execute("SELECT training_run_id, model_weights_sha256 FROM features WHERE id = ?", (feat1_id,)).fetchone())
        f2 = dict(conn.execute("SELECT training_run_id, model_weights_sha256 FROM features WHERE id = ?", (feat2_id,)).fetchone())
    assert f1["training_run_id"] == run1_id
    assert f2["training_run_id"] == run2_id
    assert f1["model_weights_sha256"] and f2["model_weights_sha256"]
    assert f1["model_weights_sha256"] != f2["model_weights_sha256"]

    # Clustering 1: ONLY Run 1 (sgd, lr=0.01, epochs=2) + weight drift notice
    lin_c1 = LineageService.get_entity_lineage("clustering", c1_id)
    rec_c1 = ExperimentRecordService.build_experiment_record("clustering", c1_id)
    assert _lineage_training_run_ids(lin_c1) == [run1_id]
    assert run1_id[:8] in lin_c1["methods_markdown"]
    assert run2_id[:8] not in lin_c1["methods_markdown"]

    c1_runs = rec_c1["sections"]["training_configuration"]["runs"]
    assert len(c1_runs) == 1
    assert c1_runs[0]["training_run_id"] == run1_id
    assert c1_runs[0]["optimizer"] == "sgd"
    assert c1_runs[0]["learning_rate"] == pytest.approx(0.01)
    assert c1_runs[0]["epochs"] == 2
    assert [r["training_run_id"] for r in rec_c1["sections"]["training_history"]["runs"]] == [run1_id]

    c1_limitations = rec_c1["sections"]["limitations_and_notes"]["items"]
    assert any(item["code"] == "model_weights_modified_after_extraction" for item in c1_limitations)

    # Clustering 2: ONLY Run 2 (adam, lr=0.002, epochs=3), no Run 1, no drift
    lin_c2 = LineageService.get_entity_lineage("clustering", c2_id)
    rec_c2 = ExperimentRecordService.build_experiment_record("clustering", c2_id)
    assert _lineage_training_run_ids(lin_c2) == [run2_id]
    assert run2_id[:8] in lin_c2["methods_markdown"]
    assert run1_id[:8] not in lin_c2["methods_markdown"]

    c2_runs = rec_c2["sections"]["training_configuration"]["runs"]
    assert len(c2_runs) == 1
    assert c2_runs[0]["training_run_id"] == run2_id
    assert c2_runs[0]["optimizer"] == "adam"
    assert c2_runs[0]["learning_rate"] == pytest.approx(0.002)
    assert c2_runs[0]["epochs"] == 3
    assert [r["training_run_id"] for r in rec_c2["sections"]["training_history"]["runs"]] == [run2_id]

    c2_limitations = rec_c2["sections"]["limitations_and_notes"]["items"]
    assert not any(item["code"] == "model_weights_modified_after_extraction" for item in c2_limitations)


def test_training_time_reset_weights_boundary_isolation_and_pdf(tmp_path: Path):
    """
    Test 3: Training-time `reset_weights=True` isolates Run 2 from Run 1, exposes
    `reset_weights=True` in the Experiment Record, and renders cleanly to PDF.
    """
    proj_id = _create_project("TrainingResetIsolation")
    ds_id = _create_classification_dataset(tmp_path, proj_id, "tr_reset_ds")
    model_id, layer_name, _ = _build_and_register_mlp(proj_id, name="TrainResetNet")

    run1_id = _run_training(proj_id, model_id, ds_id, epochs=2, learning_rate=0.01, optimizer="sgd", seed=1)
    run2_id = _run_training(
        proj_id,
        model_id,
        ds_id,
        epochs=3,
        learning_rate=0.005,
        optimizer="adam",
        reset_weights=True,
        seed=2,
    )
    _, c2_id = _extract_and_cluster(proj_id, model_id, ds_id, layer_name)

    lin_c2 = LineageService.get_entity_lineage("clustering", c2_id)
    rec_c2 = ExperimentRecordService.build_experiment_record("clustering", c2_id)

    assert _lineage_training_run_ids(lin_c2) == [run2_id]
    assert run1_id not in _lineage_training_run_ids(lin_c2)

    c2_runs = rec_c2["sections"]["training_configuration"]["runs"]
    assert len(c2_runs) == 1
    assert c2_runs[0]["training_run_id"] == run2_id
    assert c2_runs[0]["reset_weights"] is True
    assert rec_c2["sections"]["training_history"]["runs"][0]["weights_reset_before_training"] is True

    # Direct PDFReportService rendering
    pdf_bytes_direct = render_experiment_record_pdf(rec_c2, lin_c2, lang="en")
    assert pdf_bytes_direct.startswith(b"%PDF")
    direct_text = _extract_pdf_text(pdf_bytes_direct)
    assert "Weights Reset Before Training" in direct_text
    assert run2_id[:8] in direct_text
    assert run1_id[:8] not in direct_text

    # HTTP PDF endpoint rendering
    with TestClient(app) as client:
        r_pdf = client.get(f"/api/lineage/entity/clustering/{c2_id}/experiment-record/report?format=pdf&lang=en")
        assert r_pdf.status_code == 200, r_pdf.text
        assert "application/pdf" in r_pdf.headers.get("content-type", "")
        assert r_pdf.content.startswith(b"%PDF")
        http_text = _extract_pdf_text(r_pdf.content)
        assert "Weights Reset Before Training" in http_text
        assert run2_id[:8] in http_text
        assert run1_id[:8] not in http_text


def test_contiguous_resume_chain_preserved(tmp_path: Path):
    """
    Test 4: Contiguous `resume=True` chain preserves BOTH Run 1 and Run 2 in chronological order.
    """
    proj_id = _create_project("ResumeChainPreserved")
    ds_id = _create_classification_dataset(tmp_path, proj_id, "resume_ds")
    model_id, layer_name, _ = _build_and_register_mlp(proj_id, name="ResumeChainNet")

    run1_id = _run_training(proj_id, model_id, ds_id, epochs=2, learning_rate=0.01, optimizer="sgd", seed=5)
    run2_id = _run_training(
        proj_id,
        model_id,
        ds_id,
        epochs=2,
        learning_rate=0.01,
        optimizer="sgd",
        resume=True,
        seed=6,
    )
    _, c_id = _extract_and_cluster(proj_id, model_id, ds_id, layer_name)

    lin = LineageService.get_entity_lineage("clustering", c_id)
    rec = ExperimentRecordService.build_experiment_record("clustering", c_id)

    assert _lineage_training_run_ids(lin) == [run1_id, run2_id]
    cfg_run_ids = [r["training_run_id"] for r in rec["sections"]["training_configuration"]["runs"]]
    hist_run_ids = [r["training_run_id"] for r in rec["sections"]["training_history"]["runs"]]
    assert cfg_run_ids == [run1_id, run2_id]
    assert hist_run_ids == [run1_id, run2_id]
    assert rec["sections"]["training_configuration"]["runs"][1]["resume"] is True


def test_reset_without_retraining_records_no_training_run(tmp_path: Path):
    """
    Test 5: Extracting features after `reset_weights` with no subsequent training records
    `training_run_id == ""` and attaches 0 training runs to the Experiment Record.
    """
    proj_id = _create_project("ResetWithoutRetrain")
    ds_id = _create_classification_dataset(tmp_path, proj_id, "reset_only_ds")
    model_id, layer_name, _ = _build_and_register_mlp(proj_id, name="ResetOnlyNet")

    _run_training(proj_id, model_id, ds_id, epochs=2, learning_rate=0.01, optimizer="sgd", seed=7)

    with TestClient(app) as client:
        reset_res = client.post(f"/api/models/{model_id}/reset_weights", json={"seed": 123})
        assert reset_res.status_code == 200, reset_res.text

    feat_id, c_id = _extract_and_cluster(proj_id, model_id, ds_id, layer_name)

    with get_db_connection() as conn:
        f_row = dict(conn.execute("SELECT training_run_id FROM features WHERE id = ?", (feat_id,)).fetchone())
    assert f_row["training_run_id"] == ""

    lin = LineageService.get_entity_lineage("clustering", c_id)
    rec = ExperimentRecordService.build_experiment_record("clustering", c_id)
    assert _lineage_training_run_ids(lin) == []
    assert rec["sections"]["training_configuration"]["runs"] == []
    assert rec["sections"]["training_history"]["runs"] == []
    assert rec["sections"]["training_configuration"]["applicable"] is False


def test_duplicate_project_clones_training_runs_and_isolates_provenance(tmp_path: Path):
    """
    Test 6: `POST /api/projects/{id}/duplicate` clones `training_runs` with remapped
    model/dataset IDs and original `created_at`, and keeps original vs cloned provenance isolated.
    """
    orig_proj_id = _create_project("DuplicateSource")
    orig_ds_id = _create_classification_dataset(tmp_path, orig_proj_id, "dup_ds")
    orig_model_id, layer_name, _ = _build_and_register_mlp(orig_proj_id, name="DupNet")
    orig_run1_id = _run_training(
        orig_proj_id,
        orig_model_id,
        orig_ds_id,
        epochs=2,
        learning_rate=0.01,
        optimizer="sgd",
        seed=3,
        extra_config={"val_dataset_id": orig_ds_id},
    )

    with get_db_connection() as conn:
        orig_run1 = dict(conn.execute("SELECT * FROM training_runs WHERE id = ?", (orig_run1_id,)).fetchone())

    with TestClient(app) as client:
        dup_res = client.post(f"/api/projects/{orig_proj_id}/duplicate")
        assert dup_res.status_code == 200, dup_res.text
        dup_data = dup_res.json()
        cloned_proj_id = dup_data["project_id"] if "project_id" in dup_data else dup_data["id"]

    with get_db_connection() as conn:
        cloned_datasets = [dict(r) for r in conn.execute("SELECT * FROM datasets WHERE project_id = ?", (cloned_proj_id,)).fetchall()]
        cloned_models = [dict(r) for r in conn.execute("SELECT * FROM models WHERE project_id = ?", (cloned_proj_id,)).fetchall()]
        cloned_runs = [dict(r) for r in conn.execute("SELECT * FROM training_runs WHERE project_id = ?", (cloned_proj_id,)).fetchall()]

    assert len(cloned_datasets) == 1
    assert len(cloned_models) == 1
    assert len(cloned_runs) == 1

    cloned_ds_id = cloned_datasets[0]["id"]
    cloned_model_id = cloned_models[0]["id"]
    cloned_run1 = cloned_runs[0]
    cloned_run1_id = cloned_run1["id"]

    assert cloned_ds_id != orig_ds_id
    assert cloned_model_id != orig_model_id
    assert cloned_run1_id != orig_run1_id
    assert cloned_run1["model_id"] == cloned_model_id
    assert cloned_run1["dataset_id"] == cloned_ds_id
    assert cloned_run1["created_at"] == orig_run1["created_at"]

    cloned_cfg = json.loads(cloned_run1["config_json"])
    assert cloned_cfg["model_id"] == cloned_model_id
    assert cloned_cfg["dataset_id"] == cloned_ds_id
    assert cloned_cfg["val_dataset_id"] == cloned_ds_id

    # Cloned project: Feature 1 -> Clustering 1 -> reset_weights -> Train Run 2 -> Feature 2 -> Clustering 2
    _, c1_id = _extract_and_cluster(cloned_proj_id, cloned_model_id, cloned_ds_id, layer_name)

    with TestClient(app) as client:
        reset_res = client.post(f"/api/models/{cloned_model_id}/reset_weights", json={"seed": 404})
        assert reset_res.status_code == 200, reset_res.text

    cloned_run2_id = _run_training(
        cloned_proj_id,
        cloned_model_id,
        cloned_ds_id,
        epochs=3,
        learning_rate=0.002,
        optimizer="adam",
        seed=4,
    )
    _, c2_id = _extract_and_cluster(cloned_proj_id, cloned_model_id, cloned_ds_id, layer_name)

    lin_c1 = LineageService.get_entity_lineage("clustering", c1_id)
    rec_c1 = ExperimentRecordService.build_experiment_record("clustering", c1_id)
    assert _lineage_training_run_ids(lin_c1) == [cloned_run1_id]
    assert [r["training_run_id"] for r in rec_c1["sections"]["training_configuration"]["runs"]] == [cloned_run1_id]

    lin_c2 = LineageService.get_entity_lineage("clustering", c2_id)
    rec_c2 = ExperimentRecordService.build_experiment_record("clustering", c2_id)
    assert _lineage_training_run_ids(lin_c2) == [cloned_run2_id]
    assert [r["training_run_id"] for r in rec_c2["sections"]["training_configuration"]["runs"]] == [cloned_run2_id]

    # Original project remains completely untouched
    with get_db_connection() as conn:
        orig_runs_after = [dict(r) for r in conn.execute("SELECT * FROM training_runs WHERE project_id = ?", (orig_proj_id,)).fetchall()]
        orig_models_after = [dict(r) for r in conn.execute("SELECT * FROM models WHERE project_id = ?", (orig_proj_id,)).fetchall()]
    assert [r["id"] for r in orig_runs_after] == [orig_run1_id]
    assert [m["id"] for m in orig_models_after] == [orig_model_id]
    orig_summary = json.loads(orig_models_after[0]["summary_json"] or "{}")
    assert not orig_summary.get("last_weights_reset_at")


def test_continued_training_on_new_dataset_without_reset_includes_both_runs(tmp_path: Path):
    """
    Test 7: Continuing training on a new dataset via Start training (resume=False,
    reset_weights=False) without resetting weights builds on Run 1's weights, so
    post-Run-2 reports include BOTH [run1_id, run2_id] while pre-Run-2 reports keep
    ONLY [run1_id].
    """
    proj_id = _create_project("ContinueNewDataset")
    ds_a_id = _create_classification_dataset(tmp_path, proj_id, "ds_a")
    ds_b_id = _create_classification_dataset(tmp_path, proj_id, "ds_b")
    model_id, layer_name, _ = _build_and_register_mlp(proj_id, name="ContinueNet")

    run1_id = _run_training(
        proj_id,
        model_id,
        ds_a_id,
        epochs=2,
        learning_rate=0.01,
        optimizer="sgd",
        reset_weights=False,
        resume=False,
        seed=1,
    )
    _, c1_id = _extract_and_cluster(proj_id, model_id, ds_a_id, layer_name)

    run2_id = _run_training(
        proj_id,
        model_id,
        ds_b_id,
        epochs=3,
        learning_rate=0.002,
        optimizer="adam",
        reset_weights=False,
        resume=False,
        seed=2,
    )
    _, c2_id = _extract_and_cluster(proj_id, model_id, ds_b_id, layer_name)

    # Clustering 1 (taken after Run 1, before Run 2) includes ONLY Run 1
    lin_c1 = LineageService.get_entity_lineage("clustering", c1_id)
    rec_c1 = ExperimentRecordService.build_experiment_record("clustering", c1_id)
    assert _lineage_training_run_ids(lin_c1) == [run1_id]
    assert [r["training_run_id"] for r in rec_c1["sections"]["training_configuration"]["runs"]] == [run1_id]

    # Clustering 2 (taken after non-reset Run 2 on Dataset B) includes BOTH Run 1 and Run 2
    lin_c2 = LineageService.get_entity_lineage("clustering", c2_id)
    rec_c2 = ExperimentRecordService.build_experiment_record("clustering", c2_id)
    assert _lineage_training_run_ids(lin_c2) == [run1_id, run2_id]
    assert [r["training_run_id"] for r in rec_c2["sections"]["training_configuration"]["runs"]] == [run1_id, run2_id]
    assert [r["dataset_id"] for r in rec_c2["sections"]["training_configuration"]["runs"]] == [ds_a_id, ds_b_id]
    assert [r["training_run_id"] for r in rec_c2["sections"]["training_history"]["runs"]] == [run1_id, run2_id]

