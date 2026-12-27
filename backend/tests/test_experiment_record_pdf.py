"""
Comprehensive tests for:
  1. Research Flow DAG stage ordering (Stage 3 Model Architecture -> Stage 4 Model Training -> Stage 5 Features -> Stage 6 Clustering)
  2. Full layer-by-layer Model Architecture extraction in DAG nodes, Methods Markdown, and PDF
  3. Academic Methods PDF export (EN & TR, Unicode Turkish characters, pypdf text verification)
  4. 11-Section ML Experiment Record (JSON, Markdown, PDF in EN & TR, including DBSCAN noise records & earlier-stage N/A fallback)
  5. Persistence of training split_indices, training_summary (stop_reason, best_epoch), scaler_info, and execution_environment
  6. Read-only MCP tool `get_experiment_record`
"""

from __future__ import annotations

import csv
import io
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import anyio
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pypdf import PdfReader

from app.core.database import ensure_default_project, get_db_connection, init_database
from app.main import app
from app.mcp.server import create_mcp_server
from app.services.clustering_service import ClusteringService
from app.services.data_manager import DataManager
from app.services.environment_info import collect_execution_environment
from app.services.experiment_record_service import SECTION_KEYS
from app.services.training_service import _summarize_split_indices
from tests.test_research_flow_lineage import _build_full_multistage_pipeline, _call_mcp_tool


@pytest.fixture(autouse=True)
def setup_db():
    init_database()
    ensure_default_project()


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    assert len(reader.pages) >= 1
    return "\n".join((p.extract_text() or "") for p in reader.pages)


def test_model_precedes_training_and_architecture_exposed(tmp_path):
    ctx = _build_full_multistage_pipeline(tmp_path)
    proj_id = ctx["project_id"]
    sub_id = ctx["sub_id"]
    client = TestClient(app)

    r_flow = client.get(f"/api/lineage/project/{proj_id}")
    assert r_flow.status_code == 200
    flow = r_flow.json()

    nodes_by_id = {n["id"]: n for n in flow["nodes"]}
    model_node = nodes_by_id[f"model:{ctx['model_id']}"]
    run_node = nodes_by_id[f"training_run:{ctx['run_id']}"]
    feat_node = nodes_by_id[f"feature:{ctx['feat_id']}"]
    clust_node = nodes_by_id[f"clustering:{ctx['clust_id']}"]
    sub_node = nodes_by_id[f"clustering:{ctx['sub_id']}"]

    # Stage hierarchy: Model (3) < Training (4) < Feature (5) < Clustering (6) < Sub-clustering (7)
    assert model_node["stage"] == 3
    assert run_node["stage"] == 4
    assert feat_node["stage"] == 5
    assert clust_node["stage"] == 6
    assert sub_node["stage"] >= 7

    # Edge direction: model -> training_run -> feature
    assert any(
        e["source"] == f"model:{ctx['model_id']}" and e["target"] == f"training_run:{ctx['run_id']}"
        for e in flow["edges"]
    )
    assert any(
        e["source"] == f"training_run:{ctx['run_id']}" and e["target"] == f"feature:{ctx['feat_id']}"
        for e in flow["edges"]
    )

    # Full layer-by-layer architecture in model node params
    arch_layers = model_node["params"].get("architecture_layers")
    assert isinstance(arch_layers, list) and len(arch_layers) >= 3
    layer_names = [l["name"] for l in arch_layers]
    assert ctx["layer_name"] in layer_names
    for ly in arch_layers:
        assert "layer_type" in ly
        assert "output_shape" in ly
        assert "params" in ly
        assert "trainable" in ly

    # Entity lineage chronological steps: model BEFORE training_run BEFORE feature_extraction
    r_ent = client.get(f"/api/lineage/entity/clustering/{sub_id}")
    assert r_ent.status_code == 200
    ent = r_ent.json()
    step_kinds = [s["node_kind"] for s in ent["steps"]]
    assert "model" in step_kinds and "training_run" in step_kinds
    assert step_kinds.index("model") < step_kinds.index("training_run") < step_kinds.index("feature_extraction")
    assert step_kinds.index("feature_extraction") < step_kinds.index("clustering") < step_kinds.index("subclustering")

    # Provenance Report enforces strict separation: no full model layer table dump in Provenance Markdown,
    # while model architecture table lives in the companion ML Experiment Record.
    md = ent["methods_markdown"]
    assert "| # | Layer | Type | Input Shape | Output Shape | Activation | Params | Trainable | Config |" not in md
    assert "EXP-" in md and "PROV-" in md
    assert ctx["layer_name"] in md  # appears in Feature Extraction / Artifact Registry

    r_rec = client.get(f"/api/lineage/entity/clustering/{sub_id}/experiment-record?lang=en")
    assert r_rec.status_code == 200
    rec_md = r_rec.json()["markdown"]
    assert "| # | Layer | Type | Input Shape | Output Shape | Activation | Params | Trainable | Config |" in rec_md
    assert ctx["layer_name"] in rec_md
    assert "relu" in rec_md.lower()


def test_academic_methods_pdf_en_and_tr(tmp_path):
    ctx = _build_full_multistage_pipeline(tmp_path)
    sub_id = ctx["sub_id"]
    client = TestClient(app)

    r_en = client.get(f"/api/lineage/entity/clustering/{sub_id}/report?format=pdf&lang=en")
    assert r_en.status_code == 200
    assert "application/pdf" in r_en.headers["content-type"]
    assert r_en.content.startswith(b"%PDF-")
    text_en = _extract_pdf_text(r_en.content)
    assert "LineageEncoderNet" in text_en
    assert ctx["layer_name"] in text_en
    assert "normalize_zscore" in text_en

    r_tr = client.get(f"/api/lineage/entity/clustering/{sub_id}/report?format=pdf&lang=tr")
    assert r_tr.status_code == 200
    assert "application/pdf" in r_tr.headers["content-type"]
    assert r_tr.content.startswith(b"%PDF-")
    text_tr = _extract_pdf_text(r_tr.content)
    assert "LineageEncoderNet" in text_tr
    assert any(tok in text_tr for tok in ("Köken", "Yöntem", "Süreç", "Mimari"))


def test_experiment_record_11_sections_json_md_pdf_en_tr(tmp_path):
    ctx = _build_full_multistage_pipeline(tmp_path)
    sub_id = ctx["sub_id"]
    client = TestClient(app)

    # 1. JSON API (EN)
    r_rec = client.get(f"/api/lineage/entity/clustering/{sub_id}/experiment-record?lang=en")
    assert r_rec.status_code == 200
    rec = r_rec.json()
    assert rec["lang"] == "en"
    assert set(rec["sections"].keys()) == set(SECTION_KEYS)

    secs = rec["sections"]
    # 1-2. Identification & Executive Summary
    assert secs["experiment_identification"]["applicable"] is True
    assert secs["executive_summary"]["applicable"] is True

    # 3. Dataset Reference
    assert secs["dataset_reference"]["applicable"] is True
    ds0 = secs["dataset_reference"]["datasets"][0]
    assert ds0["sha256_checksum"] and len(ds0["sha256_checksum"]) == 64
    assert ds0["dtype"] is not None
    assert ds0["missing_values"]["nan_count"] == 0

    # 4. Preprocessing Configuration
    assert secs["preprocessing_configuration"]["applicable"] is True
    assert len(secs["preprocessing_configuration"]["stages"]) >= 2

    # 5. Model Architecture
    assert secs["model_architecture"]["applicable"] is True
    mdl = secs["model_architecture"]["models"][0]
    assert mdl["layer_count"] >= 3
    assert any(l["name"] == ctx["layer_name"] for l in mdl["layers"])

    # 6. Training Configuration
    assert secs["training_configuration"]["applicable"] is True
    tr_cfg = secs["training_configuration"]["runs"][0]
    assert tr_cfg["optimizer"] == "adam"
    assert tr_cfg["batch_size"] == 8

    # 7. Training History
    assert secs["training_history"]["applicable"] is True
    tr_hist = secs["training_history"]["runs"][0]
    assert tr_hist["completed_epochs"] == 2
    assert tr_hist["best_epoch"] == 2
    assert tr_hist["stop_reason"] == "completed_all_epochs"
    assert len(tr_hist["epochs_table"]) == 2

    # 8. Feature Extraction
    assert secs["feature_extraction"]["applicable"] is True
    fe = secs["feature_extraction"]["extractions"][0]
    assert fe["layer_id"] == ctx["layer_name"]
    assert fe["sha256_checksum"] and len(fe["sha256_checksum"]) == 64

    # 9. Dimensionality Reduction
    assert secs["dimensionality_reduction"]["applicable"] is True
    dr = secs["dimensionality_reduction"]["reductions"][0]
    assert dr["method"] == "pca"
    assert isinstance(dr["explained_variance_2d"], list) and len(dr["explained_variance_2d"]) == 2
    assert "scaler" in dr

    # 10. Clustering / Prediction / Analysis
    assert secs["analysis_results"]["applicable"] is True
    assert secs["analysis_results"]["task_category"] == "clustering"
    cl = secs["analysis_results"]["clusterings"][-1]
    assert cl["algorithm"] == "kmeans"
    assert len(cl["cluster_labels"]) >= 1
    assert "noise_count" in cl["noise_records"]

    # 11. Evaluation (with data-scoped metric_rows)
    assert secs["evaluation"]["applicable"] is True
    assert len(secs["evaluation"]["training_evaluations"]) >= 1
    assert len(secs["evaluation"]["clustering_evaluations"]) >= 1
    assert len(secs["evaluation"]["clustering_evaluations"][-1]["metric_rows"]) >= 1

    # 12. Execution Environment
    assert secs["execution_environment"]["applicable"] is True
    env = secs["execution_environment"]["effective_environment"]
    assert env["python"]["version"]
    assert "libraries" in env

    # 13. Artifacts & Reproducibility
    assert secs["artifacts_and_reproducibility"]["applicable"] is True
    art = secs["artifacts_and_reproducibility"]["model_artifacts"][0]
    assert art["weights_exists"] is True
    assert art["weights_sha256"] and len(art["weights_sha256"]) == 64
    assert art["architecture_sha256"] and len(art["architecture_sha256"]) == 64

    # 14. Limitations & Notes
    assert secs["limitations_and_notes"]["applicable"] is True
    assert isinstance(secs["limitations_and_notes"]["items"], list)

    # 2. Download formats: Markdown, JSON, PDF (EN & TR)
    r_md = client.get(f"/api/lineage/entity/clustering/{sub_id}/experiment-record/report?format=markdown&lang=en")
    assert r_md.status_code == 200
    assert "1. Experiment Identification" in r_md.text
    assert "14. Limitations & Notes" in r_md.text

    r_json = client.get(f"/api/lineage/entity/clustering/{sub_id}/experiment-record/report?format=json&lang=en")
    assert r_json.status_code == 200
    assert "sections" in r_json.json()

    r_pdf_en = client.get(f"/api/lineage/entity/clustering/{sub_id}/experiment-record/report?format=pdf&lang=en")
    assert r_pdf_en.status_code == 200
    assert "application/pdf" in r_pdf_en.headers["content-type"]
    pdf_text_en = _extract_pdf_text(r_pdf_en.content)
    for heading in (
        "Experiment Identification",
        "Executive Summary",
        "Dataset Reference",
        "Preprocessing Configuration",
        "Model Architecture",
        "Training Configuration",
        "Training History",
        "Feature Extraction",
        "Dimensionality Reduction",
        "Clustering / Prediction / Analysis",
        "Evaluation",
        "Execution Environment",
        "Artifacts & Reproducibility",
        "Limitations & Notes",
    ):
        assert heading in pdf_text_en, f"Missing '{heading}' in EN Experiment Record PDF"

    r_pdf_tr = client.get(f"/api/lineage/entity/clustering/{sub_id}/experiment-record/report?format=pdf&lang=tr")
    assert r_pdf_tr.status_code == 200
    assert "application/pdf" in r_pdf_tr.headers["content-type"]
    pdf_text_tr = _extract_pdf_text(r_pdf_tr.content)
    for tr_tok in ("Deney Kimliği", "Veri Seti Referansı", "Model Mimarisi", "Eğitim Geçmişi", "Kümeleme / Tahmin / Analiz", "Çalışma Ortamı", "Sınırlılıklar ve Notlar"):
        assert tr_tok in pdf_text_tr, f"Missing Turkish heading '{tr_tok}' in TR Experiment Record PDF"

    # 3. Earlier-stage entity (raw dataset): downstream sections 3-9 gracefully N/A
    r_ds = client.get(f"/api/lineage/entity/dataset/{ctx['raw_ds_id']}/experiment-record?lang=en")
    assert r_ds.status_code == 200
    ds_secs = r_ds.json()["sections"]
    assert ds_secs["dataset_reference"]["applicable"] is True
    assert ds_secs["analysis_results"]["applicable"] is False
    assert ds_secs["execution_environment"]["applicable"] is True


def test_dbscan_noise_scaler_and_environment_persistence(tmp_path):
    """Verify DBSCAN noise records, StandardScaler info, and execution_environment snapshot are captured."""
    proj_id = f"proj-dbscan-{uuid.uuid4().hex[:8]}"
    now = datetime.now(timezone.utc).isoformat()
    with get_db_connection() as conn:
        conn.execute(
            "INSERT INTO projects (id, name, description, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (proj_id, "DBSCANNoiseTest", "test", now, now),
        )
        conn.commit()

    csv_path = tmp_path / "dbscan_noise.csv"
    sig_cols = [f"s{i}" for i in range(6)]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id"] + sig_cols)
        # Tight cluster 0
        for i in range(12):
            w.writerow([f"C0_{i}"] + [f"{1.0 + 0.01 * i:.4f}" for _ in sig_cols])
        # Tight cluster 1
        for i in range(12):
            w.writerow([f"C1_{i}"] + [f"{10.0 + 0.01 * i:.4f}" for _ in sig_cols])
        # Far outliers -> DBSCAN noise (-1)
        for i in range(4):
            w.writerow([f"OUTLIER_{i}"] + [f"{100.0 + 50.0 * i:.4f}" for _ in sig_cols])

    schema_config = {
        "columns": {
            "id": {"role": "id", "type": "categorical"},
            **{c: {"role": "input", "type": "sequence"} for c in sig_cols},
        },
        "sequence_groups": [{"name": "ch0", "columns": sig_cols, "normalization": "none"}],
        "sequence_normalization": "none",
    }
    ds = DataManager.register_dataset(proj_id, "NoiseSignals", csv_path, has_header=True, schema_config=schema_config)
    res = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="dataset",
        source_id=ds["id"],
        algorithm="dbscan",
        eps=0.5,
        min_samples=4,
        standardize=True,
        reduction_method="pca",
    )
    cid = res["clustering_id"]

    client = TestClient(app)
    r = client.get(f"/api/lineage/entity/clustering/{cid}/experiment-record?lang=en")
    assert r.status_code == 200
    secs = r.json()["sections"]

    dr = secs["dimensionality_reduction"]["reductions"][0]
    assert dr["scaler"]["applied"] is True
    assert dr["scaler"]["type"] == "StandardScaler"

    cl = secs["analysis_results"]["clusterings"][0]
    assert cl["algorithm"] == "dbscan"
    assert cl["noise_records"]["has_noise"] is True
    assert cl["noise_records"]["noise_count"] >= 1
    assert any(sid.startswith("OUTLIER_") for sid in cl["noise_records"]["noise_sample_ids_preview"])

    assert secs["execution_environment"]["source"] == "recorded_at_run"
    assert len(secs["execution_environment"]["recorded_snapshots"]) >= 1


def test_split_indices_summary_and_env_collector():
    small = _summarize_split_indices(np.array([0, 1, 2]), np.array([3]), None)
    assert small["train"]["count"] == 3
    assert small["train"]["indices"] == [0, 1, 2]
    assert len(small["train"]["sha256"]) == 64
    assert small["test"]["count"] == 0
    assert small["test"]["sha256"] is None

    large = _summarize_split_indices(np.arange(2500), None, None)
    assert large["train"]["count"] == 2500
    assert large["train"]["indices"] is None
    assert len(large["train"]["preview_head"]) == 15
    assert len(large["train"]["preview_tail"]) == 5

    env = collect_execution_environment()
    assert env["python"]["version"]
    assert env["libraries"].get("reportlab") is not None


def test_mcp_get_experiment_record_tool(tmp_path):
    ctx = _build_full_multistage_pipeline(tmp_path)

    async def _run():
        mcp = create_mcp_server()
        rec = await _call_mcp_tool(
            mcp,
            "get_experiment_record",
            {"entity_type": "clustering", "entity_id": ctx["sub_id"], "lang": "tr", "include_markdown": True},
        )
        assert rec["lang"] == "tr"
        assert set(rec["sections"].keys()) == set(SECTION_KEYS)
        assert "1. Deney Kimliği" in rec["markdown"]

        rec_nomd = await _call_mcp_tool(
            mcp,
            "get_experiment_record",
            {"entity_type": "clustering", "entity_id": ctx["sub_id"], "lang": "en", "include_markdown": False},
        )
        assert "markdown" not in rec_nomd

        exp_pdf = await _call_mcp_tool(
            mcp,
            "export_lineage_report",
            {
                "entity_type": "clustering",
                "entity_id": ctx["sub_id"],
                "report_kind": "experiment_record",
                "output_format": "pdf",
                "lang": "tr",
                "filename": "mcp_exp_record_tr.pdf",
            },
        )
        assert exp_pdf["status"] == "success"
        assert exp_pdf["size_bytes"] > 1000
        pdf_path = Path(exp_pdf["export_path"])
        assert pdf_path.exists()
        txt = _extract_pdf_text(pdf_path.read_bytes())
        assert "Model Mimarisi" in txt
        pdf_path.unlink(missing_ok=True)

        exp_methods = await _call_mcp_tool(
            mcp,
            "export_lineage_report",
            {
                "entity_type": "clustering",
                "entity_id": ctx["sub_id"],
                "report_kind": "methods",
                "output_format": "pdf",
                "lang": "en",
                "filename": "mcp_methods_en.pdf",
            },
        )
        assert exp_methods["status"] == "success"
        m_path = Path(exp_methods["export_path"])
        assert m_path.exists()
        assert "LineageEncoderNet" in _extract_pdf_text(m_path.read_bytes())
        m_path.unlink(missing_ok=True)

    anyio.run(_run)


def test_pdf_fallback_when_reportlab_unavailable(tmp_path, monkeypatch):
    """Verify PDF endpoints still produce valid PDFs even when reportlab is not installed in an older container."""
    from app.services import pdf_report_service

    ctx = _build_full_multistage_pipeline(tmp_path)
    sub_id = ctx["sub_id"]
    monkeypatch.setattr(pdf_report_service, "REPORTLAB_AVAILABLE", False)

    client = TestClient(app)
    r_m = client.get(f"/api/lineage/entity/clustering/{sub_id}/report?format=pdf&lang=en")
    assert r_m.status_code == 200
    assert r_m.content.startswith(b"%PDF-1.4")
    assert "LineageEncoderNet" in _extract_pdf_text(r_m.content)

    r_e = client.get(f"/api/lineage/entity/clustering/{sub_id}/experiment-record/report?format=pdf&lang=tr")
    assert r_e.status_code == 200
    assert r_e.content.startswith(b"%PDF-1.4")
    txt = _extract_pdf_text(r_e.content)
    assert "Experiment Identification" in txt
    assert "Execution Environment" in txt


def test_academic_style_methods_and_experiment_record_en_tr(tmp_path):
    """
    Verify academic manuscript formatting across Methods & 11-Section Experiment Record:
      - Synthesized academic narratives/abstracts (EN & TR)
      - Numbered Table/Figure captions (Table/Figure in EN, Tablo/Şekil in TR)
      - No raw ```json code blocks in Markdown reports
      - Complete structured content for all 11 sections in Experiment Record PDF (including Sec 1 SHA-256 & Sec 2 ops)
    """
    ctx = _build_full_multistage_pipeline(tmp_path)
    sub_id = ctx["sub_id"]
    client = TestClient(app)

    # 1. Academic Methods / Provenance Report (EN & TR)
    r_lin_en = client.get(f"/api/lineage/entity/clustering/{sub_id}?lang=en")
    assert r_lin_en.status_code == 200
    lin_en = r_lin_en.json()
    assert lin_en.get("methods_narrative") and len(lin_en["methods_narrative"]) > 40
    assert lin_en["methods_json"].get("methods_narrative") == lin_en["methods_narrative"]
    md_en = lin_en["methods_markdown"]
    assert "```json" not in md_en
    assert "**Table 1.**" in md_en
    assert "## 1. Report Identification" in md_en
    assert "## 8. Artifact Registry" in md_en
    assert "## 10. Reproducibility Statement" in md_en

    r_lin_tr = client.get(f"/api/lineage/entity/clustering/{sub_id}?lang=tr")
    assert r_lin_tr.status_code == 200
    lin_tr = r_lin_tr.json()
    assert lin_tr.get("methods_narrative") and len(lin_tr["methods_narrative"]) > 40
    md_tr = lin_tr["methods_markdown"]
    assert "```json" not in md_tr
    assert "**Tablo 1.**" in md_tr
    assert "## 1. Rapor Kimliği" in md_tr
    assert "## 8. Artefakt Kayıt Defteri" in md_tr

    # Provenance PDF captions (EN & TR)
    r_mpdf_en = client.get(f"/api/lineage/entity/clustering/{sub_id}/report?format=pdf&lang=en")
    assert r_mpdf_en.status_code == 200
    mpdf_en_txt = _extract_pdf_text(r_mpdf_en.content)
    assert "Abstract." in mpdf_en_txt
    assert "Figure 1." in mpdf_en_txt
    assert "Table 1." in mpdf_en_txt
    assert "Artifact Registry" in mpdf_en_txt
    assert "Reproducibility Statement" in mpdf_en_txt

    r_mpdf_tr = client.get(f"/api/lineage/entity/clustering/{sub_id}/report?format=pdf&lang=tr")
    assert r_mpdf_tr.status_code == 200
    mpdf_tr_txt = _extract_pdf_text(r_mpdf_tr.content)
    assert "Özet." in mpdf_tr_txt
    assert "Şekil 1." in mpdf_tr_txt
    assert "Tablo 1." in mpdf_tr_txt
    assert "Artefakt Kayıt Defteri" in mpdf_tr_txt
    assert "Tekrarlanabilirlik Beyanı" in mpdf_tr_txt

    # 2. 14-Section Experiment Record (EN & TR)
    r_rec_en = client.get(f"/api/lineage/entity/clustering/{sub_id}/experiment-record?lang=en")
    assert r_rec_en.status_code == 200
    rec_en = r_rec_en.json()
    assert set(rec_en["sections"].keys()) == set(SECTION_KEYS)
    assert rec_en.get("abstract") and len(rec_en["abstract"]) > 40
    assert "```json" not in rec_en["markdown"]
    assert "**Table 1.**" in rec_en["markdown"]
    assert "| # | Layer | Type | Input Shape | Output Shape | Activation | Params | Trainable | Config |" in rec_en["markdown"]

    r_rec_tr = client.get(f"/api/lineage/entity/clustering/{sub_id}/experiment-record?lang=tr")
    assert r_rec_tr.status_code == 200
    rec_tr = r_rec_tr.json()
    assert rec_tr.get("abstract") and len(rec_tr["abstract"]) > 40
    assert "```json" not in rec_tr["markdown"]
    assert "**Tablo 1.**" in rec_tr["markdown"]

    # Experiment Record PDF: verify actual structured data across all 14 sections
    ds0_sha_prefix = rec_en["sections"]["dataset_reference"]["datasets"][0]["sha256_checksum"][:16]
    art0_sha_prefix = rec_en["sections"]["artifacts_and_reproducibility"]["model_artifacts"][0]["weights_sha256"][:16]

    r_epdf_en = client.get(f"/api/lineage/entity/clustering/{sub_id}/experiment-record/report?format=pdf&lang=en")
    assert r_epdf_en.status_code == 200
    epdf_en_txt = _extract_pdf_text(r_epdf_en.content)
    for token in (
        "Abstract.",
        "Figure 1.",
        "Table 1.",
        ds0_sha_prefix,        # Sec 1 SHA-256
        "normalize_zscore",    # Sec 2 preprocessing op (proves `stages` renderer works)
        "savgol_filter",       # Sec 2 preprocessing op
        ctx["layer_name"],     # Sec 3 & Sec 7 layer
        "adam",                # Sec 4 optimizer
        "completed_all_epochs",  # Sec 5 stop reason
        art0_sha_prefix,       # Sec 6 artifact SHA-256
        "PCA",                 # Sec 8 dimensionality reduction
        "KMEANS",              # Sec 9 clustering algorithm
        "Silhouette",          # Sec 10 evaluation method description
        "reportlab",           # Sec 11 execution environment library
    ):
        assert token in epdf_en_txt, f"Expected '{token}' in EN Experiment Record PDF"

    r_epdf_tr = client.get(f"/api/lineage/entity/clustering/{sub_id}/experiment-record/report?format=pdf&lang=tr")
    assert r_epdf_tr.status_code == 200
    epdf_tr_txt = _extract_pdf_text(r_epdf_tr.content)
    assert "Özet." in epdf_tr_txt
    assert "Şekil 1." in epdf_tr_txt
    assert "Tablo 1." in epdf_tr_txt
    assert "normalize_zscore" in epdf_tr_txt
    assert ds0_sha_prefix in epdf_tr_txt


def test_cluster_count_clean_shapes_optional_sections_and_signal_profiles(tmp_path):
    """
    Verify:
      1. DBSCAN clustering resolves exact integer n_clusters (never '?') in Methods narrative, MD, and PDF.
      2. Neither Methods narrative nor Experiment Record abstract claims PCA/projection was used for clustering.
      3. Model architecture shapes strip leading Keras batch placeholder 'None'.
      4. include_model_artifact=false & include_dim_reduction=false omit Sections 6 & 8 and renumber 1..9 cleanly.
      5. Section 9 includes cluster_signal_profiles (Mean ± SD stats + mean waveforms) in JSON, MD, and PDF.
    """
    ctx = _build_full_multistage_pipeline(tmp_path)
    sub_id = ctx["sub_id"]
    client = TestClient(app)

    # 1. Methods narrative & step summaries: no PCA projection claim, no '?' cluster count, no '(None,' in layer table
    r_lin_tr = client.get(f"/api/lineage/entity/clustering/{sub_id}?lang=tr")
    assert r_lin_tr.status_code == 200
    lin_tr = r_lin_tr.json()
    assert "? küme" not in lin_tr["methods_narrative"]
    assert "izdüşüm" not in lin_tr["methods_narrative"].lower()
    assert "boyut indirgeme" not in lin_tr["methods_narrative"].lower()
    assert "(None," not in lin_tr["methods_markdown"]

    r_lin_en = client.get(f"/api/lineage/entity/clustering/{sub_id}?lang=en")
    assert r_lin_en.status_code == 200
    lin_en = r_lin_en.json()
    assert "k = ?" not in lin_en["methods_narrative"]
    assert "projection" not in lin_en["methods_narrative"].lower()
    assert "(None," not in lin_en["methods_markdown"]

    # 2. Experiment Record with optional sections (Artifacts & Dim Reduction) disabled -> clean 12-section renumbering
    r_rec12 = client.get(
        f"/api/lineage/entity/clustering/{sub_id}/experiment-record?lang=tr&include_model_artifact=false&include_dim_reduction=false"
    )
    assert r_rec12.status_code == 200
    rec12 = r_rec12.json()
    # Full 14 keys remain in JSON for backward compatibility
    assert set(rec12["sections"].keys()) == set(SECTION_KEYS)
    assert len(rec12["visible_section_keys"]) == 12
    assert "artifacts_and_reproducibility" not in rec12["visible_section_keys"]
    assert "dimensionality_reduction" not in rec12["visible_section_keys"]
    # Clean per-sample shapes (no None) & no projection claim in abstract
    assert "(None," not in rec12["markdown"]
    assert "izdüşümü" not in rec12["abstract"].lower()
    # Renumbered headings 1..12 in Markdown
    assert "## 8. Özellik Çıkarımı" in rec12["markdown"]
    assert "## 9. Kümeleme / Tahmin / Analiz" in rec12["markdown"]
    assert "## 11. Çalışma Ortamı" in rec12["markdown"]
    assert "## 12. Sınırlılıklar ve Notlar" in rec12["markdown"]
    assert "Boyut İndirgeme" not in rec12["markdown"]

    # 3. Cluster Signal Profiles populated in Section 10 (JSON, MD, PDF)
    cl_last = rec12["sections"]["analysis_results"]["clusterings"][-1]
    csp = cl_last.get("cluster_signal_profiles")
    assert isinstance(csp, dict) and csp.get("available") is True
    assert len(csp["profiles"]) >= 1
    p0 = csp["profiles"][0]
    assert p0["sample_count"] > 0
    assert isinstance(p0["mean_waveform"], list) and len(p0["mean_waveform"]) == len(csp["x_axis_indices"])
    assert "RMS" in rec12["markdown"]

    # 4. 12-Section PDF verification (omits Artifacts & Dim Red, renumbers 1..12, includes cluster profiles & waveform figure)
    r_pdf12 = client.get(
        f"/api/lineage/entity/clustering/{sub_id}/experiment-record/report?format=pdf&lang=tr&include_model_artifact=false&include_dim_reduction=false"
    )
    assert r_pdf12.status_code == 200
    pdf12_txt = _extract_pdf_text(r_pdf12.content)
    assert "12 BÖLÜM" in pdf12_txt
    assert "Boyut İndirgeme" not in pdf12_txt
    assert "(None," not in pdf12_txt
    assert "8. Özellik Çıkarımı" in pdf12_txt
    assert "9. Kümeleme / Tahmin / Analiz" in pdf12_txt
    assert "11. Çalışma Ortamı" in pdf12_txt
    assert "12. Sınırlılıklar ve Notlar" in pdf12_txt
    assert "RMS" in pdf12_txt
    assert "Şekil 2." in pdf12_txt or "Şekil 3." in pdf12_txt

    # 5. Density-based DBSCAN clustering resolves exact integer n_clusters (no '?') in Academic Methods
    proj_id = f"proj-dbscan-ncl-{uuid.uuid4().hex[:8]}"
    now = datetime.now(timezone.utc).isoformat()
    with get_db_connection() as conn:
        conn.execute(
            "INSERT INTO projects (id, name, description, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (proj_id, "DBSCANCountTest", "test", now, now),
        )
        conn.commit()
    csv_path = tmp_path / "dbscan_count.csv"
    sig_cols = [f"s{i}" for i in range(6)]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id"] + sig_cols)
        for i in range(10):
            w.writerow([f"A_{i}"] + [f"{1.0 + 0.01 * i:.4f}" for _ in sig_cols])
        for i in range(10):
            w.writerow([f"B_{i}"] + [f"{12.0 + 0.01 * i:.4f}" for _ in sig_cols])
    ds = DataManager.register_dataset(
        proj_id,
        "DBSCANSignals",
        csv_path,
        has_header=True,
        schema_config={
            "columns": {"id": {"role": "id", "type": "categorical"}, **{c: {"role": "input", "type": "sequence"} for c in sig_cols}},
            "sequence_groups": [{"name": "ch0", "columns": sig_cols, "normalization": "none"}],
            "sequence_normalization": "none",
        },
    )
    res = ClusteringService.run_clustering(
        project_id=proj_id, source_type="dataset", source_id=ds["id"],
        algorithm="dbscan", eps=0.5, min_samples=3, standardize=True, reduction_method="pca",
    )
    r_db_lin = client.get(f"/api/lineage/entity/clustering/{res['clustering_id']}?lang=tr")
    assert r_db_lin.status_code == 200
    db_lin = r_db_lin.json()
    assert "? küme" not in db_lin["methods_narrative"]
    assert "2 cl" in db_lin["methods_narrative"]
    assert "DBSCAN (2 cl)" in db_lin["methods_markdown"]
    assert db_lin["steps"][-1]["parameters"]["n_clusters"] == 2
    r_db_exp = client.get(f"/api/lineage/entity/clustering/{res['clustering_id']}/experiment-record?lang=tr")
    assert r_db_exp.status_code == 200
    assert "2 küme" in r_db_exp.json()["abstract"]



