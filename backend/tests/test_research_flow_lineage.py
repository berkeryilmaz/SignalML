"""
Comprehensive tests for Research Flow DAG, Entity Provenance/Lineage Reports,
Retroactive & Synthetic Raw Signal Alignment, Raw Signal CSV/NPZ Export,
Waveform Inspector Raw-vs-Active switching, Lineage MCP Tools, and UI/Offline checks.
"""

from __future__ import annotations

import csv
import io
import json
import re
import shutil
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import anyio
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api import signals as api_signals
from app.core.config import resolve_storage_path
from app.core.database import ensure_default_project, get_db_connection, init_database
from app.main import app
from app.mcp.server import create_mcp_server
from app.schemas.signal import PipelineStep, SignalProcessRequest
from app.services.clustering_service import ClusteringService
from app.services.data_manager import DataManager
from app.services.feature_extraction import FeatureExtractor
from app.services.keras_model_builder import KerasModelBuilder
from app.services.lineage_service import LineageService


ROOT_DIR = Path(__file__).resolve().parents[2]
JS_DIR = ROOT_DIR / "backend" / "app" / "static" / "js"


@pytest.fixture(autouse=True)
def setup_db():
    init_database()
    ensure_default_project()


def _create_project(name: str = "LineageTestProject") -> str:
    proj_id = f"proj-lin-{uuid.uuid4().hex[:8]}"
    now = datetime.now(timezone.utc).isoformat()
    with get_db_connection() as conn:
        conn.execute(
            "INSERT INTO projects (id, name, description, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (proj_id, name, "Research flow & lineage test project", now, now),
        )
        conn.commit()
    return proj_id


async def _call_mcp_tool(mcp_server, name: str, arguments: Dict[str, Any] | None = None) -> Any:
    res = await mcp_server.call_tool(name, arguments or {})
    if isinstance(res, tuple) and len(res) == 2:
        content_blocks, structured = res
        if isinstance(structured, dict) and "result" in structured and len(structured) == 1:
            return structured["result"]
        if structured is not None:
            return structured
        res = content_blocks
    if isinstance(res, list) and res and hasattr(res[0], "text"):
        return json.loads(res[0].text)
    return res


def _build_full_multistage_pipeline(tmp_path: Path) -> Dict[str, Any]:
    """
    Constructs a complete deterministic multi-stage SignalML pipeline:
      1. Raw CSV registration (40 rows, 8 signal points, amplitudes 100..500, id + source + label)
      2. Signal Processing (handle_missing + normalize_zscore + savgol_filter)
      3. Stratified Train/Val/Test Split (seed=42)
      4. Keras Model + Training Run record
      5. Feature Extraction (from penultimate Dense layer 'Latent')
      6. Clustering (KMeans, k=2, PCA) on extracted features
      7. Sub-clustering (KMeans, k=2, PCA) on cluster 0
    """
    proj_id = _create_project("FullPipelineLineage")
    seq_len = 8
    n_rows = 40
    sig_cols = [f"sig_{j}" for j in range(seq_len)]
    t = np.arange(seq_len, dtype=np.float64)

    csv_path = tmp_path / f"raw_signals_{uuid.uuid4().hex[:6]}.csv"
    raw_by_id: Dict[str, np.ndarray] = {}
    source_by_id: Dict[str, str] = {}

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "source"] + sig_cols + ["label"])
        for i in range(n_rows):
            cls = 0 if i < (n_rows // 2) else 1
            sid = f"SAMPLE_{i:03d}"
            src = "lab_A" if (i % 2 == 0) else "lab_B"
            # Distinctive raw amplitudes (100..500) so raw vs z-scored signals are unmistakable
            if cls == 0:
                base = 120.0 + 3.0 * i
                sig = base + 12.0 * t + 6.0 * np.sin(0.9 * t + i * 0.1)
            else:
                base = 380.0 + 3.0 * (i - n_rows // 2)
                sig = base - 10.0 * t + 8.0 * np.cos(0.7 * t + i * 0.1)
            raw_by_id[sid] = sig.copy()
            source_by_id[sid] = src
            w.writerow([sid, src] + [f"{v:.6f}" for v in sig] + [cls])

    schema_config = {
        "columns": {
            "id": {"role": "id", "type": "categorical"},
            "source": {"role": "export_only", "type": "categorical"},
            **{c: {"role": "input", "type": "sequence"} for c in sig_cols},
            "label": {"role": "output", "type": "categorical"},
        },
        "sequence_groups": [
            {"name": "ch0", "columns": sig_cols, "normalization": "none"},
        ],
        "sequence_normalization": "none",
    }

    raw_ds = DataManager.register_dataset(
        project_id=proj_id,
        name="RawDetectorSignals",
        source_path=csv_path,
        has_header=True,
        schema_config=schema_config,
    )
    raw_ds_id = raw_ds["id"]
    raw_matrix, _, _ = DataManager.load_dataset_arrays(raw_ds_id)
    raw_sids = DataManager.load_sample_ids(raw_ds_id, expected_count=n_rows)
    # Use stored float values for exact comparisons
    raw_stored_by_id = {
        raw_sids[idx]: np.asarray(raw_matrix[idx], dtype=np.float64)
        for idx in range(len(raw_sids))
    }

    # Stage 2: Signal Processing (handle_missing + z-score + savgol)
    proc_req = SignalProcessRequest(
        dataset_id=raw_ds_id,
        pipeline=[
            PipelineStep(name="handle_missing", params={"strategy": "interpolate"}),
            PipelineStep(name="normalize_zscore", params={"per_signal": True}),
            PipelineStep(name="savgol_filter", params={"window_length": 5, "polyorder": 2}),
        ],
        new_dataset_name="ProcessedDetectorSignals",
    )
    proc_res = api_signals.apply_and_save_pipeline(proc_req)
    proc_ds_id = proc_res["new_dataset_id"]

    # Stage 3: Stratified Split (train/val/test, seed=42)
    split_res = DataManager.split_dataset(
        dataset_id=proc_ds_id,
        test_size=0.2,
        val_size=0.2,
        seed=42,
        shuffle=True,
        stratify=True,
        name_prefix="ProcSplit",
    )
    train_ds_id = split_res["splits"]["train"]["id"]
    train_matrix, _, _ = DataManager.load_dataset_arrays(train_ds_id)
    train_sids = DataManager.load_sample_ids(train_ds_id)
    train_stored_by_id = {
        train_sids[idx]: np.asarray(train_matrix[idx], dtype=np.float64)
        for idx in range(len(train_sids))
    }

    # Stage 4: Model + Training Run
    graph = {
        "nodes": [
            {"id": "in1", "type": "input", "properties": {"shape": str(seq_len)}},
            {"id": "enc", "type": "dense", "properties": {"units": 4, "activation": "relu", "custom_name": "Latent"}},
            {"id": "out1", "type": "dense", "properties": {"units": 2, "activation": "softmax"}},
        ],
        "links": [
            ["l1", "in1", 0, "enc", 0],
            ["l2", "enc", 0, "out1", 0],
        ],
    }
    model, summary = KerasModelBuilder.build_model(graph)
    model_path = tmp_path / f"lineage_model_{uuid.uuid4().hex[:6]}.keras"
    model.save(str(model_path))
    model_id = f"model-{uuid.uuid4().hex[:8]}"
    run_id = f"run-{uuid.uuid4().hex[:8]}"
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
                "LineageEncoderNet",
                "classification",
                json.dumps(graph),
                json.dumps(summary),
                str(model_path),
                now,
                now,
            ),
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
                train_ds_id,
                "completed",
                json.dumps({"epochs": 2, "batch_size": 8, "optimizer": "adam", "learning_rate": 0.001}),
                json.dumps({"loss": [0.65, 0.42], "accuracy": [0.62, 0.83]}),
                json.dumps({"accuracy": 0.83}),
                now,
                now,
            ),
        )
        conn.commit()

    layer_name = model.layers[1].name

    # Stage 5: Feature Extraction
    feat_res = FeatureExtractor.extract_features(
        project_id=proj_id,
        model_id=model_id,
        dataset_id=train_ds_id,
        layer_name=layer_name,
    )
    feat_id = feat_res["feature_id"]

    # Stage 6: Clustering on extracted features
    clust_res = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="features",
        source_id=feat_id,
        algorithm="kmeans",
        n_clusters=2,
        reduction_method="pca",
    )
    clust_id = clust_res["clustering_id"]

    # Pick cluster 0 if it has >= 4 samples, else largest cluster
    dist = {int(k): int(v) for k, v in clust_res["cluster_distribution"].items()}
    parent_target_cluster = 0 if dist.get(0, 0) >= 4 else max(dist.items(), key=lambda kv: kv[1])[0]

    # Stage 7: Sub-clustering
    sub_res = ClusteringService.run_subclustering(
        parent_clustering_id=clust_id,
        parent_clusters=[parent_target_cluster],
        algorithm="kmeans",
        n_clusters=2,
        reduction_method="pca",
    )
    sub_id = sub_res["clustering_id"]

    return {
        "project_id": proj_id,
        "raw_ds_id": raw_ds_id,
        "proc_ds_id": proc_ds_id,
        "train_ds_id": train_ds_id,
        "model_id": model_id,
        "run_id": run_id,
        "layer_name": layer_name,
        "feat_id": feat_id,
        "clust_id": clust_id,
        "sub_id": sub_id,
        "parent_target_cluster": parent_target_cluster,
        "sig_cols": sig_cols,
        "raw_stored_by_id": raw_stored_by_id,
        "train_stored_by_id": train_stored_by_id,
        "source_by_id": source_by_id,
    }


def test_project_research_flow_and_entity_lineage_full_pipeline(tmp_path):
    ctx = _build_full_multistage_pipeline(tmp_path)
    proj_id = ctx["project_id"]
    sub_id = ctx["sub_id"]

    client = TestClient(app)

    # 1. Project-wide Research Flow DAG
    r_flow = client.get(f"/api/lineage/project/{proj_id}")
    assert r_flow.status_code == 200
    flow = r_flow.json()

    assert flow["project_id"] == proj_id
    node_kinds = {n["node_kind"] for n in flow["nodes"]}
    for expected_kind in (
        "raw_file",
        "raw_dataset",
        "signal_processing",
        "split",
        "model",
        "training_run",
        "feature_extraction",
        "clustering",
        "subclustering",
    ):
        assert expected_kind in node_kinds, f"Missing node_kind '{expected_kind}' in {node_kinds}"

    assert len(flow["edges"]) >= 8
    assert "summary" in flow
    assert flow["summary"]["dataset_count"] >= 5  # raw + processed + train/val/test
    assert flow["summary"]["model_count"] >= 1
    assert flow["summary"]["training_run_count"] >= 1
    assert flow["summary"]["feature_count"] >= 1
    assert flow["summary"]["clustering_count"] >= 2  # parent + subclustering

    # Verify signal processing node carries exact pipeline_steps params
    sig_nodes = [n for n in flow["nodes"] if n["entity_id"] == ctx["proc_ds_id"]]
    assert len(sig_nodes) == 1
    step_names = [s["name"] for s in sig_nodes[0]["params"]["pipeline_steps"]]
    assert step_names == ["handle_missing", "normalize_zscore", "savgol_filter"]

    # 2. Entity Lineage for Sub-clustering traces all the way back to Root Raw Dataset
    r_ent = client.get(f"/api/lineage/entity/clustering/{sub_id}")
    assert r_ent.status_code == 200
    ent = r_ent.json()

    assert ent["entity_type"] == "clustering"
    assert ent["entity_id"] == sub_id
    assert ent["root_raw_dataset"] is not None
    assert ent["root_raw_dataset"]["dataset_id"] == ctx["raw_ds_id"]
    assert ent["root_raw_dataset"]["is_root_raw"] is True

    ancestor_ids = [a["dataset_id"] for a in ent["ancestor_datasets"]]
    assert ancestor_ids == [ctx["raw_ds_id"], ctx["proc_ds_id"], ctx["train_ds_id"]]

    step_kinds = [s["node_kind"] for s in ent["steps"]]
    for expected_step in (
        "raw_dataset",
        "signal_processing",
        "split",
        "feature_extraction",
        "clustering",
        "subclustering",
    ):
        assert expected_step in step_kinds, f"Missing '{expected_step}' in steps: {step_kinds}"
    assert step_kinds.index("raw_dataset") < step_kinds.index("signal_processing") < step_kinds.index("split")
    assert step_kinds.index("feature_extraction") < step_kinds.index("clustering") < step_kinds.index("subclustering")

    # 3. Methods Markdown & Report endpoints (markdown + json)
    md_inline = ent["methods_markdown"]
    for token in ("normalize_zscore", "savgol_filter", "handle_missing", "42", ctx["layer_name"], "kmeans"):
        assert token in md_inline, f"Expected '{token}' in methods_markdown"

    r_md = client.get(f"/api/lineage/entity/clustering/{sub_id}/report?format=markdown")
    assert r_md.status_code == 200
    assert "text/markdown" in r_md.headers["content-type"]
    strip_ts = lambda s: re.sub(r"- \*\*Generated \(UTC\)\*\*: `[^`]+`", "- **Generated (UTC)**: `<TS>`", s)
    assert strip_ts(r_md.text) == strip_ts(md_inline)

    r_json = client.get(f"/api/lineage/entity/clustering/{sub_id}/report?format=json")
    assert r_json.status_code == 200
    assert "application/json" in r_json.headers["content-type"]
    report_json = r_json.json()
    assert report_json["root_raw_dataset"]["dataset_id"] == ctx["raw_ds_id"]
    assert len(report_json["steps"]) == len(ent["steps"])
    # Verify exact parameters serialized in JSON report
    json_dump = json.dumps(report_json)
    assert "normalize_zscore" in json_dump
    assert ctx["layer_name"] in json_dump
    assert "kmeans" in json_dump


def test_retroactive_alignment_without_source_row_indices(tmp_path):
    """
    Strip `source_row_indices` from derived dataset NPZs (processed & split) and verify
    LineageService.align_clustering_to_dataset still recovers 100% exact raw signals via sample_ids.
    """
    ctx = _build_full_multistage_pipeline(tmp_path)

    for ds_id in (ctx["proc_ds_id"], ctx["train_ds_id"]):
        rec = DataManager.get_dataset(ds_id)
        npz_path = resolve_storage_path(rec["file_path"])
        assert npz_path is not None and npz_path.exists()
        with np.load(str(npz_path), allow_pickle=False) as npz:
            stripped = {k: npz[k] for k in npz.files if k != "source_row_indices"}
        np.savez_compressed(str(npz_path), **stripped)
        with np.load(str(npz_path), allow_pickle=False) as verify_npz:
            assert "source_row_indices" not in verify_npz.files

    aligned = LineageService.align_clustering_to_dataset(
        clustering_id=ctx["sub_id"],
        signal_source="raw",
    )
    stats = aligned["alignment_stats"]
    assert aligned["alignment_method"] == "sample_id_match"
    assert stats["total_samples"] > 0
    assert stats["matched_count"] == stats["total_samples"]
    assert stats["unmatched_count"] == 0
    assert stats["synthetic_count"] == 0

    for idx, sid in enumerate(aligned["sample_ids"]):
        assert aligned["matched_mask"][idx]
        expected_raw = ctx["raw_stored_by_id"][sid]
        np.testing.assert_allclose(aligned["aligned_signals"][idx], expected_raw, rtol=1e-6, atol=1e-5)


def test_balanced_dataset_synthetic_rows_and_real_row_alignment(tmp_path):
    """
    Run DataManager.balance_dataset (signal_jitter) on an imbalanced dataset, cluster the balanced
    dataset, and verify synthetic_count > 0 is flagged while real rows map 1-to-1 to exact raw waveforms.
    """
    proj_id = _create_project("BalancedLineageTest")
    seq_len = 8
    sig_cols = [f"sig_{j}" for j in range(seq_len)]
    t = np.arange(seq_len, dtype=np.float64)

    # 16 rows of class 0, 4 rows of class 1 -> signal_jitter creates 12 synthetic rows (total 32)
    csv_path = tmp_path / f"imbalanced_{uuid.uuid4().hex[:6]}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "source"] + sig_cols + ["label"])
        for i in range(20):
            cls = 0 if i < 16 else 1
            sid = f"IMB_{i:03d}"
            base = 200.0 + 5.0 * i if cls == 0 else 500.0 + 7.0 * i
            sig = base + 4.0 * t
            w.writerow([sid, f"src_{cls}"] + [f"{v:.6f}" for v in sig] + [cls])

    schema_config = {
        "columns": {
            "id": {"role": "id", "type": "categorical"},
            "source": {"role": "export_only", "type": "categorical"},
            **{c: {"role": "input", "type": "sequence"} for c in sig_cols},
            "label": {"role": "output", "type": "categorical"},
        },
        "sequence_groups": [{"name": "ch0", "columns": sig_cols, "normalization": "none"}],
        "sequence_normalization": "none",
    }
    raw_ds = DataManager.register_dataset(
        project_id=proj_id,
        name="ImbalancedRaw",
        source_path=csv_path,
        has_header=True,
        schema_config=schema_config,
    )
    raw_id = raw_ds["id"]
    raw_mat, _, _ = DataManager.load_dataset_arrays(raw_id)
    raw_sids = DataManager.load_sample_ids(raw_id, expected_count=20)
    raw_by_id = {raw_sids[i]: np.asarray(raw_mat[i], dtype=np.float64) for i in range(20)}

    bal_res = DataManager.balance_dataset(
        dataset_id=raw_id,
        balance_columns=["label"],
        strategy="signal_jitter",
        seed=42,
        noise_std=0.05,
        name="BalancedJitter",
    )
    bal_id = bal_res["id"]
    assert bal_res["balance_info"]["n_synthetic"] == 12
    assert bal_res["row_count"] == 32

    clust_res = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="dataset",
        source_id=bal_id,
        algorithm="kmeans",
        n_clusters=2,
        reduction_method="pca",
    )
    clust_id = clust_res["clustering_id"]

    aligned = LineageService.align_clustering_to_dataset(clustering_id=clust_id, signal_source="raw")
    stats = aligned["alignment_stats"]
    assert stats["total_samples"] == 32
    assert stats["synthetic_count"] == 12
    assert stats["matched_count"] == 20
    assert stats["unmatched_count"] == 12

    matched_raw_sids = []
    for idx, sid in enumerate(aligned["sample_ids"]):
        if aligned["synthetic_mask"][idx]:
            assert not aligned["matched_mask"][idx]
            assert np.all(np.isnan(aligned["aligned_signals"][idx]))
        else:
            assert aligned["matched_mask"][idx]
            base_sid = re.sub(r"__dup\d+$", "", sid)
            assert base_sid in raw_by_id
            target_idx = int(aligned["target_row_indices"][idx])
            assert raw_sids[target_idx] == base_sid
            matched_raw_sids.append(base_sid)
            np.testing.assert_allclose(aligned["aligned_signals"][idx], raw_by_id[base_sid], rtol=1e-6, atol=1e-5)

    assert len(matched_raw_sids) == 20
    assert set(matched_raw_sids) == set(raw_sids)


def test_raw_signal_export_csv_and_npz_with_filters(tmp_path):
    ctx = _build_full_multistage_pipeline(tmp_path)
    sub_id = ctx["sub_id"]
    sig_cols = ctx["sig_cols"]
    client = TestClient(app)

    # 1. Full CSV export for sub-clustering (raw signal source)
    r_csv = client.post(
        f"/api/lineage/clustering/{sub_id}/export_raw_signals",
        json={
            "output_format": "csv",
            "signal_source": "raw",
            "extra_columns": ["source"],
            "include_ground_truth": True,
        },
    )
    assert r_csv.status_code == 200
    assert "text/csv" in r_csv.headers["content-type"]
    matched_hdr = int(r_csv.headers["x-signalml-matched-count"])
    total_hdr = int(r_csv.headers["x-signalml-total-count"])
    assert matched_hdr == total_hdr and matched_hdr > 0
    assert r_csv.headers["x-signalml-target-dataset"] == ctx["raw_ds_id"]

    rows = list(csv.DictReader(io.StringIO(r_csv.text)))
    assert len(rows) == matched_hdr
    fieldnames = list(rows[0].keys())
    for required_col in ("input_id", "source", "cluster_label", "cluster_path", "raw_signal_matched"):
        assert required_col in fieldnames
    for sc in sig_cols:
        assert sc in fieldnames

    # Verify exported raw signal columns match ORIGINAL UNNORMALIZED raw signal (NOT z-scored!)
    for row in rows:
        sid = row["input_id"]
        assert row["source"] == ctx["source_by_id"][sid]
        assert row["raw_signal_matched"] == "True"
        assert row["cluster_path"].strip() != ""
        exported_sig = np.array([float(row[c]) for c in sig_cols], dtype=np.float64)
        expected_raw = ctx["raw_stored_by_id"][sid]
        processed_sig = ctx["train_stored_by_id"][sid]
        # Must match raw within CSV %.6g precision, and be far from z-scored processed signal
        np.testing.assert_allclose(exported_sig, expected_raw, rtol=1e-4, atol=1e-3)
        assert float(np.mean(np.abs(exported_sig - processed_sig))) > 50.0

    # 2. Cluster label filtering (cluster_labels=[0])
    r_c0 = client.post(
        f"/api/lineage/clustering/{sub_id}/export_raw_signals",
        json={"output_format": "csv", "signal_source": "raw", "cluster_labels": [0]},
    )
    assert r_c0.status_code == 200
    rows_c0 = list(csv.DictReader(io.StringIO(r_c0.text)))
    expected_c0_count = sum(1 for r in rows if int(r["cluster_label"]) == 0)
    assert len(rows_c0) == expected_c0_count and len(rows_c0) > 0
    assert all(int(r["cluster_label"]) == 0 for r in rows_c0)

    # 3. Metadata column filtering (filters={"source": ["lab_A"]})
    r_flt = client.post(
        f"/api/lineage/clustering/{sub_id}/export_raw_signals",
        json={
            "output_format": "csv",
            "signal_source": "raw",
            "filters": {"source": ["lab_A"]},
            "extra_columns": ["source"],
        },
    )
    assert r_flt.status_code == 200
    rows_flt = list(csv.DictReader(io.StringIO(r_flt.text)))
    expected_lab_a = sum(1 for r in rows if r["source"] == "lab_A")
    assert len(rows_flt) == expected_lab_a and len(rows_flt) > 0
    assert all(r["source"] == "lab_A" for r in rows_flt)

    # 4. NPZ export matches CSV values exactly
    r_npz = client.post(
        f"/api/lineage/clustering/{sub_id}/export_raw_signals",
        json={
            "output_format": "npz",
            "signal_source": "raw",
            "extra_columns": ["source"],
            "include_ground_truth": True,
        },
    )
    assert r_npz.status_code == 200
    with np.load(io.BytesIO(r_npz.content), allow_pickle=False) as npz:
        assert "signals" in npz.files
        assert "cluster_labels" in npz.files
        assert "sample_ids" in npz.files
        assert "raw_signal_matched" in npz.files
        assert "signal_columns" in npz.files

        npz_sigs = np.asarray(npz["signals"], dtype=np.float64)
        npz_labels = np.asarray(npz["cluster_labels"], dtype=np.int64)
        npz_sids = [str(s) for s in npz["sample_ids"].tolist()]
        assert npz_sigs.shape == (len(rows), len(sig_cols))
        assert npz_sids == [r["input_id"] for r in rows]
        assert npz_labels.tolist() == [int(r["cluster_label"]) for r in rows]
        assert bool(np.all(npz["raw_signal_matched"])) is True

        for i, r in enumerate(rows):
            csv_sig = np.array([float(r[c]) for c in sig_cols], dtype=np.float64)
            np.testing.assert_allclose(npz_sigs[i], csv_sig, rtol=1e-4, atol=1e-3)


def test_waveform_inspector_raw_vs_active_switch(tmp_path):
    """
    Call POST /api/clustering/group_waveforms/{id}/query with signal_source='active' vs 'raw'
    and verify returned mean waveforms equal processed vs raw signals respectively, and
    signal_source_info.available_stages includes root raw.
    """
    ctx = _build_full_multistage_pipeline(tmp_path)
    clust_id = ctx["clust_id"]
    client = TestClient(app)

    r_active = client.post(
        f"/api/clustering/group_waveforms/{clust_id}/query",
        json={"cluster_labels": [0], "mode": "overlay", "signal_source": "active"},
    )
    assert r_active.status_code == 200
    d_active = r_active.json()

    r_raw = client.post(
        f"/api/clustering/group_waveforms/{clust_id}/query",
        json={"cluster_labels": [0], "mode": "overlay", "signal_source": "raw"},
    )
    assert r_raw.status_code == 200
    d_raw = r_raw.json()

    # Check signal_source_info metadata
    assert d_active["signal_source_info"]["is_root_raw"] is False
    assert d_active["signal_source_info"]["dataset_id"] == ctx["train_ds_id"]
    assert d_raw["signal_source_info"]["is_root_raw"] is True
    assert d_raw["signal_source_info"]["dataset_id"] == ctx["raw_ds_id"]

    stages = d_raw["signal_source_info"]["available_stages"]
    assert any(s["is_root_raw"] and s["dataset_id"] == ctx["raw_ds_id"] for s in stages)
    assert any(s["dataset_id"] == ctx["proc_ds_id"] for s in stages)
    assert any(s["dataset_id"] == ctx["train_ds_id"] for s in stages)

    # Compare actual mean waveforms against exact ground-truth processed & raw arrays
    aligned_raw = LineageService.align_clustering_to_dataset(clust_id, signal_source="raw")
    c0_mask = aligned_raw["cluster_labels"] == 0
    c0_sids = [aligned_raw["sample_ids"][i] for i in range(len(c0_mask)) if c0_mask[i]]

    expected_active_mean = np.mean([ctx["train_stored_by_id"][sid] for sid in c0_sids], axis=0)
    expected_raw_mean = np.mean([ctx["raw_stored_by_id"][sid] for sid in c0_sids], axis=0)

    got_active_mean = np.array(d_active["groups"][0]["mean"], dtype=np.float64)
    got_raw_mean = np.array(d_raw["groups"][0]["mean"], dtype=np.float64)

    np.testing.assert_allclose(got_active_mean, expected_active_mean, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(got_raw_mean, expected_raw_mean, rtol=1e-5, atol=1e-5)
    # Confirm active (z-scored) and raw (100..500) are unmistakably different
    assert float(np.mean(np.abs(got_raw_mean))) > 100.0
    assert float(np.mean(np.abs(got_active_mean))) < 5.0


def test_mcp_lineage_tools(tmp_path):
    ctx = _build_full_multistage_pipeline(tmp_path)

    async def _run():
        mcp = create_mcp_server()

        flow = await _call_mcp_tool(mcp, "get_project_research_flow", {"project_id": ctx["project_id"]})
        assert flow["project_id"] == ctx["project_id"]
        assert len(flow["nodes"]) >= 8

        ent = await _call_mcp_tool(
            mcp,
            "get_entity_lineage",
            {"entity_type": "clustering", "entity_id": ctx["sub_id"], "include_methods_markdown": True},
        )
        assert ent["root_raw_dataset"]["dataset_id"] == ctx["raw_ds_id"]
        assert "methods_markdown" in ent and "normalize_zscore" in ent["methods_markdown"]

        ent_nomd = await _call_mcp_tool(
            mcp,
            "get_entity_lineage",
            {"entity_type": "clustering", "entity_id": ctx["sub_id"], "include_methods_markdown": False},
        )
        assert "methods_markdown" not in ent_nomd

        exp_csv = await _call_mcp_tool(
            mcp,
            "export_clustering_raw_signals",
            {
                "clustering_id": ctx["sub_id"],
                "output_format": "csv",
                "signal_source": "raw",
                "filename": "mcp_lineage_raw_test.csv",
            },
        )
        assert exp_csv["status"] == "success"
        assert exp_csv["row_count"] > 0
        csv_file = Path(exp_csv["export_path"])
        assert csv_file.exists() and csv_file.stat().st_size > 0
        csv_file.unlink(missing_ok=True)

        exp_npz = await _call_mcp_tool(
            mcp,
            "export_clustering_raw_signals",
            {
                "clustering_id": ctx["sub_id"],
                "output_format": "npz",
                "signal_source": "raw",
                "filename": "mcp_lineage_raw_test.npz",
            },
        )
        assert exp_npz["status"] == "success"
        npz_file = Path(exp_npz["export_path"])
        assert npz_file.exists()
        with np.load(str(npz_file), allow_pickle=False) as npz:
            assert npz["signals"].shape[0] == exp_npz["row_count"]
        npz_file.unlink(missing_ok=True)

    anyio.run(_run)


def test_research_flow_page_static_and_offline_guarantees():
    client = TestClient(app)

    r_page = client.get("/research-flow")
    assert r_page.status_code == 200
    assert "research_flow.js" in r_page.text

    r_js = client.get("/static/js/research_flow.js")
    assert r_js.status_code == 200

    # Offline guarantee: no external http(s):// URLs except W3C SVG/xlink namespaces
    js_text = (JS_DIR / "research_flow.js").read_text(encoding="utf-8")
    urls = re.findall(r"https?://[^\s'\"`<>]+", js_text)
    allowed_namespaces = {
        "http://www.w3.org/2000/svg",
        "http://www.w3.org/1999/xlink",
    }
    disallowed = [u for u in urls if u not in allowed_namespaces]
    assert disallowed == [], f"Found external URLs in research_flow.js: {disallowed}"

    # Syntax validation with node --check
    node_bin = shutil.which("node")
    assert node_bin is not None, "node binary must be installed for JS syntax verification"
    for fname in ("chart_export.js", "cluster_analysis.js", "research_flow.js"):
        fpath = JS_DIR / fname
        assert fpath.exists(), f"Missing JS file: {fpath}"
        proc = subprocess.run([node_bin, "--check", str(fpath)], capture_output=True, text=True)
        assert proc.returncode == 0, f"node --check failed for {fname}: {proc.stderr}"
