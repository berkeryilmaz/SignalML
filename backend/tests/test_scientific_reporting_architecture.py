"""
Comprehensive tests for the refactored SignalML Scientific Reporting Architecture:
  1. Strict separation & cross-referencing between:
     - Computational Methods & Provenance Report (10 sections)
     - ML Experiment Record (14 task-aware sections)
  2. Canonical Artifact Registry (all required metadata fields, parent-child links,
     REST endpoint `/api/lineage/entity/{type}/{id}/artifacts`)
  3. Honest Discrepancy Detection (missing artifact file explicitly flagged in BOTH
     Provenance Section 9 and Experiment Record Section 14 — never silently hidden)
  4. Multi-task ML extensibility:
     - Supervised Classification training run (no clustering)
     - Supervised Regression training run (MSE/MAE/RMSE/R^2, no clustering)
     - Multi-stage Clustering pipeline (with distribution bar chart & mean waveforms)
"""

from __future__ import annotations

import csv
import io
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pypdf import PdfReader

from app.core.database import ensure_default_project, get_db_connection, init_database
from app.main import app
from app.services.data_manager import DataManager
from app.services.experiment_record_service import SECTION_KEYS as EXP_SECTION_KEYS
from app.services.keras_model_builder import KerasModelBuilder
from app.services.reporting.provenance_report import PROVENANCE_SECTION_KEYS
from tests.test_research_flow_lineage import _build_full_multistage_pipeline


@pytest.fixture(autouse=True)
def setup_db():
    init_database()
    ensure_default_project()


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    assert len(reader.pages) >= 1
    return "\n".join((p.extract_text() or "") for p in reader.pages)


def _create_supervised_run(tmp_path: Path, task_type: str, eval_metrics: dict) -> dict:
    proj_id = f"proj-{task_type}-{uuid.uuid4().hex[:8]}"
    now = datetime.now(timezone.utc).isoformat()
    with get_db_connection() as conn:
        conn.execute(
            "INSERT INTO projects (id, name, description, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (proj_id, f"{task_type.title()}Project", "scientific reporting test", now, now),
        )
        conn.commit()

    seq_len = 8
    sig_cols = [f"s{j}" for j in range(seq_len)]
    csv_path = tmp_path / f"{task_type}_{uuid.uuid4().hex[:6]}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id"] + sig_cols + ["target"])
        for i in range(24):
            vals = [f"{float(i + j * 0.5):.4f}" for j in range(seq_len)]
            tgt = (i % 2) if task_type == "classification" else f"{float(i) * 1.25 + 3.0:.4f}"
            w.writerow([f"S_{i:03d}"] + vals + [tgt])

    ds = DataManager.register_dataset(
        project_id=proj_id,
        name=f"{task_type.title()}Signals",
        source_path=csv_path,
        has_header=True,
        schema_config={
            "columns": {
                "id": {"role": "id", "type": "categorical"},
                **{c: {"role": "input", "type": "sequence"} for c in sig_cols},
                "target": {"role": "output", "type": "categorical" if task_type == "classification" else "numeric"},
            },
            "sequence_groups": [{"name": "ch0", "columns": sig_cols, "normalization": "none"}],
            "sequence_normalization": "none",
        },
    )

    out_units = 2 if task_type == "classification" else 1
    out_act = "softmax" if task_type == "classification" else "linear"
    graph = {
        "nodes": [
            {"id": "in1", "type": "input", "properties": {"shape": str(seq_len)}},
            {"id": "h1", "type": "dense", "properties": {"units": 6, "activation": "relu"}},
            {"id": "out1", "type": "dense", "properties": {"units": out_units, "activation": out_act}},
        ],
        "links": [
            ["l1", "in1", 0, "h1", 0],
            ["l2", "h1", 0, "out1", 0],
        ],
    }
    model, summary = KerasModelBuilder.build_model(graph)
    model_path = tmp_path / f"{task_type}_model_{uuid.uuid4().hex[:6]}.keras"
    model.save(str(model_path))
    model_id = f"mdl-{uuid.uuid4().hex[:8]}"
    run_id = f"run-{uuid.uuid4().hex[:8]}"
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO models (id, project_id, name, task_type, graph_json, summary_json, weights_path, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (model_id, proj_id, f"{task_type.title()}Net", task_type, json.dumps(graph), json.dumps(summary), str(model_path), now, now),
        )
        conn.execute(
            """
            INSERT INTO training_runs (
                id, project_id, model_id, dataset_id, status,
                config_json, history_json, evaluation_json, created_at, finished_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                proj_id,
                model_id,
                ds["id"],
                "completed",
                json.dumps({"epochs": 3, "batch_size": 8, "optimizer": "adam", "learning_rate": 0.001, "seed": 7}),
                json.dumps({"loss": [0.9, 0.5, 0.3], "val_loss": [0.95, 0.55, 0.35]}),
                json.dumps({"evaluated_on": "test", **eval_metrics}),
                now,
                now,
            ),
        )
        conn.commit()

    return {"project_id": proj_id, "dataset_id": ds["id"], "model_id": model_id, "run_id": run_id, "model_path": model_path}


def test_cross_report_consistency_separation_and_artifact_registry(tmp_path):
    ctx = _build_full_multistage_pipeline(tmp_path)
    sub_id = ctx["sub_id"]
    client = TestClient(app)

    r_prov = client.get(f"/api/lineage/entity/clustering/{sub_id}?lang=en")
    assert r_prov.status_code == 200
    lin = r_prov.json()
    prov = lin["provenance_report"]

    r_exp = client.get(f"/api/lineage/entity/clustering/{sub_id}/experiment-record?lang=en")
    assert r_exp.status_code == 200
    exp = r_exp.json()

    r_art = client.get(f"/api/lineage/entity/clustering/{sub_id}/artifacts")
    assert r_art.status_code == 200
    art_reg = r_art.json()

    # Exact 10 provenance sections & 14 experiment sections
    assert list(prov["sections"].keys()) == list(PROVENANCE_SECTION_KEYS)
    assert list(exp["sections"].keys()) == list(EXP_SECTION_KEYS)

    # Cross-report ID consistency
    assert prov["report_id"] == exp["linked_provenance_report_id"]
    assert prov["linked_experiment_id"] == exp["experiment_id"]
    assert prov["project_id"] == exp["project_id"]
    assert prov["sections"]["report_identification"]["root_dataset_id"] == ctx["raw_ds_id"]
    assert ctx["model_id"] in prov["sections"]["report_identification"]["model_ids"]
    assert ctx["model_id"] in exp["sections"]["experiment_identification"]["model_ids"]

    # Strict separation: no layer table dump in Provenance Markdown, present in Experiment Record Markdown
    assert "| # | Layer | Type | Input Shape |" not in lin["methods_markdown"]
    assert "| # | Layer | Type | Input Shape |" in exp["markdown"]

    # Artifact Registry completeness (all required metadata fields + parent-child links)
    assert art_reg["provenance_report_id"] == prov["report_id"]
    assert art_reg["experiment_id"] == exp["experiment_id"]
    assert art_reg["summary"]["total_artifacts"] >= 6
    assert art_reg["summary"]["verified_files"] >= 5
    required_fields = {
        "artifact_id", "artifact_name", "artifact_type", "source_id",
        "parent_artifact_id", "dataset_id", "model_id", "experiment_id",
        "shape", "data_type", "file_size_bytes", "sha256", "created_at",
    }
    for a in art_reg["artifacts"]:
        assert required_fields.issubset(set(a.keys()))
    assert any(a["parent_artifact_id"] is not None for a in art_reg["artifacts"])


def test_missing_artifact_discrepancy_is_explicitly_flagged(tmp_path):
    """When a backing artifact file is missing on disk, BOTH reports must explicitly surface the discrepancy."""
    info = _create_supervised_run(tmp_path, "classification", {"accuracy": 0.91, "f1_score": 0.89})
    # Remove the saved model weights file on disk to simulate a broken artifact
    info["model_path"].unlink()

    client = TestClient(app)
    r_art = client.get(f"/api/lineage/entity/training_run/{info['run_id']}/artifacts")
    assert r_art.status_code == 200
    reg = r_art.json()
    assert reg["summary"]["missing_files"] >= 1
    assert any(d["code"] == "artifact_missing_on_disk" for d in reg["discrepancies"])

    r_prov = client.get(f"/api/lineage/entity/training_run/{info['run_id']}?lang=en")
    assert r_prov.status_code == 200
    prov_sec9 = r_prov.json()["provenance_report"]["sections"]["data_integrity_and_checksums"]
    assert any(d["code"] == "artifact_missing_on_disk" for d in prov_sec9["discrepancies"])

    r_exp = client.get(f"/api/lineage/entity/training_run/{info['run_id']}/experiment-record?lang=en")
    assert r_exp.status_code == 200
    lim_items = r_exp.json()["sections"]["limitations_and_notes"]["items"]
    assert any(it["code"] == "artifact_missing_on_disk" for it in lim_items)

    # Discrepancy also surfaces in PDF
    r_pdf = client.get(f"/api/lineage/entity/training_run/{info['run_id']}/experiment-record/report?format=pdf&lang=en")
    assert r_pdf.status_code == 200
    assert "Limitations & Notes" in _extract_pdf_text(r_pdf.content)


@pytest.mark.parametrize(
    "task_type,metrics,expected_tok",
    [
        ("classification", {"accuracy": 0.92, "precision": 0.91, "recall": 0.90, "f1_score": 0.905}, "accuracy"),
        ("regression", {"mse": 0.042, "mae": 0.16, "rmse": 0.205, "r2": 0.94}, "rmse"),
    ],
)
def test_non_clustering_ml_tasks_classification_and_regression(tmp_path, task_type, metrics, expected_tok):
    """Verify the 14-section Experiment Record & 10-section Provenance PDFs work cleanly for Classification & Regression."""
    info = _create_supervised_run(tmp_path, task_type, metrics)
    run_id = info["run_id"]
    client = TestClient(app)

    r_exp = client.get(f"/api/lineage/entity/training_run/{run_id}/experiment-record?lang=en")
    assert r_exp.status_code == 200
    rec = r_exp.json()
    assert rec["task_category"] == task_type
    assert list(rec["sections"].keys()) == list(EXP_SECTION_KEYS)

    # Section 10: Task-aware analysis (NOT clustering!)
    sec10 = rec["sections"]["analysis_results"]
    assert sec10["applicable"] is True
    assert sec10["task_category"] == task_type
    assert len(sec10["task_analysis"]) == 1
    assert sec10["clusterings"] == []

    # Section 8 & 9 gracefully N/A (not fabricated!)
    assert rec["sections"]["feature_extraction"]["applicable"] is False
    assert rec["sections"]["dimensionality_reduction"]["applicable"] is False

    # Section 11: Data-scoped evaluation metric_rows
    ev_runs = rec["sections"]["evaluation"]["training_evaluations"]
    assert len(ev_runs) == 1
    metric_names = [m["metric"] for m in ev_runs[0]["metric_rows"]]
    assert expected_tok in metric_names
    assert all(m.get("scope") for m in ev_runs[0]["metric_rows"])

    # Both PDFs render cleanly for non-clustering ML tasks
    r_prov_pdf = client.get(f"/api/lineage/entity/training_run/{run_id}/report?format=pdf&lang=en")
    assert r_prov_pdf.status_code == 200
    prov_txt = _extract_pdf_text(r_prov_pdf.content)
    assert "Report Identification" in prov_txt
    assert "Artifact Registry" in prov_txt

    r_exp_pdf = client.get(f"/api/lineage/entity/training_run/{run_id}/experiment-record/report?format=pdf&lang=en")
    assert r_exp_pdf.status_code == 200
    exp_txt = _extract_pdf_text(r_exp_pdf.content)
    assert "Experiment Identification" in exp_txt
    assert "Clustering / Prediction / Analysis" in exp_txt
    assert expected_tok in exp_txt
    assert "Limitations & Notes" in exp_txt


def test_merged_and_subcluster_canonical_labels_in_reports_and_pdf(tmp_path):
    """
    Verify Research Flow & Experiment Record reports use canonical `cluster_label_map_json`
    labels (e.g., `Cluster 339`, `Cluster Micro<32`, `Cluster Noise.0`) instead of compacted
    sequential internal indices (`Cluster 0..3`), while treating `Noise` / `*.Noise` as noise.
    """
    from app.core.config import CLUSTERS_DIR
    from app.services.reporting.experiment_record import ExperimentRecordService
    from app.services.reporting import pdf_charts as charts_mod

    proj_id = f"proj-lbl-{uuid.uuid4().hex[:8]}"
    now = datetime.now(timezone.utc).isoformat()
    ds_id = str(uuid.uuid4())
    cl_id = str(uuid.uuid4())

    raw_csv = tmp_path / "canonical_labels_raw.csv"
    rng = np.random.RandomState(7)
    n_samples = 25
    X = rng.randn(n_samples, 16).astype(np.float32)
    np.savetxt(str(raw_csv), X, delimiter=",", fmt="%.6f")

    ds_npz = tmp_path / f"{ds_id}.npz"
    sample_ids = np.array([f"sig_{i}" for i in range(n_samples)], dtype=str)
    np.savez_compressed(str(ds_npz), data=X, sample_ids=sample_ids)

    # Compacted internal labels: -1 (5), 0 (6), 1 (5), 2 (5), 3 (4)
    labels = np.array([-1] * 5 + [0] * 6 + [1] * 5 + [2] * 5 + [3] * 4, dtype=np.int64)
    label_map = {
        "-1": "Noise",
        "0": "339",
        "1": "Micro<32",
        "2": "Noise.0",
        "3": "Noise.Noise",
    }
    cl_dir = CLUSTERS_DIR / proj_id
    cl_dir.mkdir(parents=True, exist_ok=True)
    cl_npz = cl_dir / f"{cl_id}.npz"
    np.savez_compressed(
        str(cl_npz),
        cluster_labels=labels,
        sample_ids=sample_ids,
        source_row_indices=np.arange(n_samples, dtype=np.int64),
        cluster_ids=np.array([0, 1, 2, 3], dtype=np.int64),
        cluster_label_map_json=np.array(json.dumps(label_map)),
        lineage_json=np.array(json.dumps({"run_kind": "merged", "hierarchy_depth": 1})),
        reduction_method=np.array("pca"),
        reduction_info_json=np.array(json.dumps({"method": "pca"})),
        pca_2d=rng.randn(n_samples, 2).astype(np.float64),
        explained_variance_2d=np.array([0.6, 0.25], dtype=np.float64),
    )

    with get_db_connection() as conn:
        conn.execute(
            "INSERT INTO projects (id, name, description, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (proj_id, "Canonical Labels Test", "test", now, now),
        )
        conn.execute(
            """
            INSERT INTO datasets (id, project_id, name, file_path, file_format, row_count, col_count, has_header, label_col, created_at, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (ds_id, proj_id, "Raw Signals", str(ds_npz), "csv", n_samples, 16, 0, None, now, json.dumps({"source_file_path": str(raw_csv)})),
        )
        conn.execute(
            """
            INSERT INTO clusterings (id, project_id, source_type, source_id, algorithm, params_json, result_path, pca_path, metrics_json, created_at, hierarchy_depth, run_kind)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cl_id,
                proj_id,
                "dataset",
                ds_id,
                "hdbscan",
                json.dumps({"name": "Merged HDBSCAN", "standardize": True}),
                str(cl_npz),
                str(cl_npz),
                json.dumps({"num_samples": n_samples}),
                now,
                1,
                "merged",
            ),
        )
        conn.commit()

    rec = ExperimentRecordService.build_experiment_record("clustering", cl_id, lang="en")
    cl_entries = rec["sections"]["analysis_results"]["clusterings"]
    assert len(cl_entries) == 1
    cl_entry = cl_entries[0]

    # 1. Canonical labels used instead of sequential Cluster 0..3
    dist_labels = [d["label"] for d in cl_entry["cluster_labels"]]
    assert dist_labels == [
        "Noise (-1)",
        "Cluster 339",
        "Cluster Micro<32",
        "Cluster Noise.0",
        "Cluster Noise.Noise",
    ]
    assert "Cluster 0" not in dist_labels
    assert "Cluster 1" not in dist_labels
    assert cl_entry["cluster_label_map"] == label_map

    # 2. Valid cluster count & noise accounting (Noise.0 is valid, Noise & Noise.Noise are noise)
    assert cl_entry["n_clusters"] == 3
    assert cl_entry["noise_records"]["noise_count"] == 9  # 5 (-1) + 4 (Noise.Noise)

    # 3. Signal profiles include valid canonical clusters first, followed by noise clusters (Noise / *.Noise)
    profs = cl_entry["cluster_signal_profiles"]["profiles"]
    prof_labels = [p["label"] for p in profs]
    assert prof_labels == [
        "Cluster 339",
        "Cluster Micro<32",
        "Cluster Noise.0",
        "Noise (-1)",
        "Cluster Noise.Noise",
    ]
    assert [p["is_noise"] for p in profs] == [False, False, False, True, True]

    # 4. PDF chart bar normalization preserves Noise.0 as non-noise & localizes in TR
    bars_tr, _ = charts_mod._normalize_cluster_bars(cl_entry["cluster_labels"], lang="tr")
    non_noise_tr = [b["label"] for b in bars_tr if not b["is_noise"]]
    noise_tr = [b for b in bars_tr if b["is_noise"]]
    assert non_noise_tr == ["Küme 339", "Küme Micro<32", "Küme Noise.0"]
    assert len(noise_tr) == 1 and noise_tr[0]["count"] == 9

    # 5. Markdown and PDF reports contain canonical labels
    md = rec["markdown"]
    assert "Cluster 339" in md
    assert "Cluster Micro<32" in md
    assert "Cluster Noise.0" in md

    client = TestClient(app)
    r_pdf_en = client.get(f"/api/lineage/entity/clustering/{cl_id}/experiment-record/report?format=pdf&lang=en")
    assert r_pdf_en.status_code == 200
    pdf_en_txt = _extract_pdf_text(r_pdf_en.content)
    assert "Cluster 339" in pdf_en_txt
    assert "Cluster Micro<32" in pdf_en_txt
    assert "Cluster Noise.0" in pdf_en_txt

    r_pdf_tr = client.get(f"/api/lineage/entity/clustering/{cl_id}/experiment-record/report?format=pdf&lang=tr")
    assert r_pdf_tr.status_code == 200
    pdf_tr_txt = _extract_pdf_text(r_pdf_tr.content)
    assert "Küme 339" in pdf_tr_txt
    assert "Küme Micro<32" in pdf_tr_txt

