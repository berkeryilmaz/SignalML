"""
Comprehensive integration & transport tests for the SignalML MCP Server.
Covers tool/resource/prompt registration, read-only mode enforcement, end-to-end
ML/Signal/Workflow execution, FastAPI Streamable HTTP mounting (/mcp and /mcp/),
and real subprocess stdio JSON-RPC communication.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import anyio
import numpy as np
import pytest
from fastapi.testclient import TestClient
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from app.core import config as app_config
from app.main import app
from app.mcp.server import create_mcp_server


async def _call_tool(mcp_server, name: str, arguments: Dict[str, Any] | None = None) -> Any:
    """Invokes a FastMCP tool and returns decoded Python data."""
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


async def _read_json_resource(mcp_server, uri: str) -> Any:
    contents = list(await mcp_server.read_resource(uri))
    assert len(contents) >= 1
    return json.loads(contents[0].content)


def _create_synthetic_signal_csv(filename: str = "mcp_test_signals.csv", n_rows: int = 24, seq_len: int = 16) -> Path:
    rng = np.random.default_rng(42)
    app_config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = app_config.DATA_DIR / filename

    header = ["sample_id", "meta_tag"] + [f"s_{i}" for i in range(seq_len)] + ["label"]
    lines = [",".join(header)]
    for idx in range(n_rows):
        cls = idx % 2
        base = 2.0 if cls == 1 else -2.0
        wave = base + 0.1 * rng.standard_normal(seq_len)
        meta_val = f"grp{cls}_run{idx % 3}"
        row = [f"sig_{idx:03d}", meta_val] + [f"{v:.4f}" for v in wave] + [str(cls)]
        lines.append(",".join(row))

    csv_path.write_text("\n".join(lines), encoding="utf-8")
    return csv_path


def _sample_classifier_graph(seq_len: int = 16, num_classes: int = 2) -> Dict[str, Any]:
    return {
        "nodes": [
            {"id": "1", "type": "input", "properties": {"shape": f"{seq_len}, 1"}},
            {"id": "2", "type": "conv1d", "properties": {"filters": 8, "kernel_size": 3, "activation": "relu"}},
            {"id": "3", "type": "flatten", "properties": {}},
            {"id": "4", "type": "dense", "properties": {"units": 8, "activation": "relu"}},
            {"id": "5", "type": "dense", "properties": {"units": num_classes, "activation": "softmax"}},
        ],
        "links": [
            ["l1", "1", 0, "2", 0],
            ["l2", "2", 0, "3", 0],
            ["l3", "3", 0, "4", 0],
            ["l4", "4", 0, "5", 0],
        ],
    }


def test_mcp_registry_and_read_only_mode(monkeypatch):
    async def _run():
        monkeypatch.delenv("SIGNALML_MCP_READ_ONLY", raising=False)
        full_server = create_mcp_server()
        full_tools = await full_server.list_tools()
        full_names = {t.name for t in full_tools}

        assert len(full_tools) == 99
        assert len(full_names) == 99
        assert "read_export_file" in full_names
        assert "reset_model_weights" in full_names
        assert "split_dataset" in full_names
        assert "get_dataset_balance_preview" in full_names
        assert "balance_dataset" in full_names
        assert "shuffle_dataset" in full_names
        assert "run_subclustering" in full_names
        assert "get_clustering_tree" in full_names
        assert "merge_subclusters" in full_names
        assert "merge_clusters" in full_names
        assert "recompute_clustering_metrics" in full_names
        assert "export_cluster_waveforms_csv" in full_names
        assert "get_project_research_flow" in full_names
        assert "get_entity_lineage" in full_names
        assert "get_experiment_record" in full_names
        assert "export_lineage_report" in full_names
        assert "export_clustering_raw_signals" in full_names
        for t in full_tools:
            assert t.description and t.description.strip()
            assert t.annotations is not None

        resources = await full_server.list_resources()
        templates = await full_server.list_resource_templates()
        prompts = await full_server.list_prompts()
        assert len(resources) == 4
        assert len(templates) == 6
        assert len(prompts) == 5

        monkeypatch.setenv("SIGNALML_MCP_READ_ONLY", "true")
        ro_server = create_mcp_server()
        ro_tools = await ro_server.list_tools()
        ro_names = {t.name for t in ro_tools}

        assert "get_system_health" in ro_names
        assert "list_projects" in ro_names
        assert "get_workflow_node_catalog" in ro_names

        for forbidden in (
            "create_project",
            "delete_project",
            "register_dataset",
            "split_dataset",
            "balance_dataset",
            "shuffle_dataset",
            "delete_dataset",
            "build_model",
            "reset_model_weights",
            "delete_model",
            "start_training",
            "run_clustering",
            "run_subclustering",
            "merge_subclusters",
            "merge_clusters",
            "recompute_clustering_metrics",
            "execute_workflow",
            "delete_export_file",
            "export_cluster_waveforms_csv",
            "export_lineage_report",
            "export_clustering_raw_signals",
            "save_signal_pipeline",
            "delete_saved_signal_pipeline",
        ):
            assert forbidden not in ro_names
        assert "get_clustering_tree" in ro_names
        assert "read_export_file" in ro_names
        assert "get_project_research_flow" in ro_names
        assert "get_entity_lineage" in ro_names
        assert "get_experiment_record" in ro_names
        ro_by_name = {t.name: t for t in ro_tools}
        assert "get_idec_probabilities" in ro_by_name
        assert ro_by_name["get_idec_probabilities"].annotations.readOnlyHint is True
        assert ro_by_name["get_project_research_flow"].annotations.readOnlyHint is True
        assert ro_by_name["get_entity_lineage"].annotations.readOnlyHint is True
        assert ro_by_name["get_experiment_record"].annotations.readOnlyHint is True

    anyio.run(_run)


def test_mcp_end_to_end_pipeline():
    async def _run():
        mcp = create_mcp_server()
        csv_path = _create_synthetic_signal_csv()

        # 1. System & Projects
        health = await _call_tool(mcp, "get_system_health")
        assert health["status"] == "healthy"
        assert health["storage_writable"] is True

        projects_list = await _call_tool(mcp, "list_projects")
        assert any(p["id"] == "default-project" for p in projects_list)

        created_proj = await _call_tool(
            mcp, "create_project", {"name": "MCP E2E Project", "description": "Testing full pipeline"}
        )
        proj_id = created_proj["id"]

        fetched_proj = await _call_tool(mcp, "get_project", {"project_id": proj_id})
        assert fetched_proj["name"] == "MCP E2E Project"

        updated_proj = await _call_tool(
            mcp, "update_project", {"project_id": proj_id, "description": "Updated description"}
        )
        assert updated_proj["description"] == "Updated description"

        dup_proj = await _call_tool(mcp, "duplicate_project", {"project_id": proj_id})
        assert dup_proj["name"].startswith("MCP E2E Project")
        del_dup = await _call_tool(mcp, "delete_project", {"project_id": dup_proj["id"]})
        assert del_dup["id"] == dup_proj["id"]

        # 2. Data Manager
        mount_items = await _call_tool(mcp, "scan_data_mount", {"subpath": ""})
        assert any(item["name"] == csv_path.name for item in mount_items)

        analysis = await _call_tool(mcp, "analyze_raw_file", {"file_path": csv_path.name})
        assert analysis["detected_has_header"] is True

        raw_preview = await _call_tool(
            mcp,
            "preview_raw_file",
            {"file_path": csv_path.name, "has_header": True, "label_col": "label", "max_rows": 5},
        )
        assert raw_preview["row_count"] == 24

        reg_ds = await _call_tool(
            mcp,
            "register_dataset",
            {
                "project_id": proj_id,
                "name": "Synthetic ECG",
                "file_path": csv_path.name,
                "has_header": True,
                "label_col": "label",
                "exclude_cols": ["sample_id", "meta_tag"],
            },
        )
        ds_id = reg_ds["id"]
        assert reg_ds["row_count"] == 24

        ds_list = await _call_tool(mcp, "list_datasets", {"project_id": proj_id})
        assert any(d["id"] == ds_id for d in ds_list)

        ds_preview = await _call_tool(mcp, "get_dataset_preview", {"dataset_id": ds_id, "max_rows": 4})
        assert ds_preview["row_count"] == 24
        assert len(ds_preview["preview_rows"]) == 4

        io_schema = await _call_tool(mcp, "get_dataset_io_schema", {"dataset_id": ds_id})
        assert io_schema["seq_len"] == 16
        assert io_schema["has_labels"] is True

        sample_ids_res = await _call_tool(
            mcp, "get_dataset_sample_ids", {"dataset_id": ds_id, "offset": 0, "limit": 5}
        )
        assert sample_ids_res["total_count"] == 24
        assert len(sample_ids_res["sample_ids"]) == 5

        extra_cols = await _call_tool(mcp, "get_dataset_extra_columns", {"dataset_id": ds_id})
        assert "extra_columns" in extra_cols

        upd_ds = await _call_tool(mcp, "update_dataset", {"dataset_id": ds_id, "name": "Synthetic ECG v2"})
        assert upd_ds["name"] == "Synthetic ECG v2"

        if "meta_tag" in extra_cols["extra_columns"]:
            split_res = await _call_tool(
                mcp,
                "split_dataset_columns",
                {
                    "dataset_id": ds_id,
                    "source_col": "meta_tag",
                    "delimiter": "_",
                    "new_columns": ["group_code", "run_code"],
                    "export_only": True,
                },
            )
            assert "group_code" in split_res.get("export_only_columns", [])

            role_res = await _call_tool(
                mcp,
                "update_dataset_extra_column_role",
                {"dataset_id": ds_id, "column_name": "run_code", "role": "ignore"},
            )
            assert "run_code" not in role_res.get("export_only_columns", [])

            await _call_tool(mcp, "delete_dataset_column_split", {"dataset_id": ds_id, "split_idx": 0})

        ds_export = await _call_tool(
            mcp, "export_dataset_csv", {"dataset_id": ds_id, "filename": "mcp_ds_export.csv"}
        )
        assert Path(ds_export["file_path"]).exists()
        assert ds_export["row_count"] == 24

        read_exp = await _call_tool(
            mcp,
            "read_export_file",
            {"filename": "mcp_ds_export.csv", "offset_line": 0, "max_lines": 5},
        )
        assert read_exp["filename"] == "mcp_ds_export.csv"
        assert read_exp["total_lines"] == 25
        assert read_exp["returned_lines"] == 5
        assert read_exp["has_more"] is True
        assert len(read_exp["lines"]) == 5

        # 3. Signal Processing
        ops = await _call_tool(mcp, "list_signal_pipeline_operations")
        assert len(ops["operations"]) >= 20
        op_names = {op["name"] for op in ops["operations"]}
        for expected_op in ("savgol_filter", "moving_average", "moving_median", "gaussian_filter", "round_precision"):
            assert expected_op in op_names, f"Missing {expected_op} in MCP signal pipeline catalog"

        wf_data = await _call_tool(
            mcp, "get_signal_waveforms", {"dataset_id": ds_id, "sample_indices": [0, 1], "max_points": 16}
        )
        assert len(wf_data["waveforms"]) == 2

        pipeline = [{"name": "subtract_mean", "params": {"per_signal": True}}]
        prev_sig = await _call_tool(mcp, "preview_signal_pipeline", {"dataset_id": ds_id, "pipeline": pipeline})
        assert prev_sig["preview_count"] == 3

        applied_sig = await _call_tool(
            mcp,
            "apply_signal_pipeline",
            {"dataset_id": ds_id, "pipeline": pipeline, "new_dataset_name": "Centered ECG"},
        )
        proc_ds_id = applied_sig["new_dataset_id"]
        assert applied_sig["row_count"] == 24

        grp_wf = await _call_tool(
            mcp, "analyze_group_waveforms", {"dataset_id": ds_id, "sample_indices": [0, 2, 4]}
        )
        assert grp_wf["sample_count"] == 3

        saved_pipe = await _call_tool(
            mcp,
            "save_signal_pipeline",
            {"project_id": proj_id, "name": "MCP Preset", "steps": pipeline, "description": "Centered"},
        )
        saved_pipe_id = saved_pipe["id"]
        assert saved_pipe["step_count"] == 1
        listed_pipes = await _call_tool(mcp, "list_saved_signal_pipelines", {"project_id": proj_id})
        assert any(p["id"] == saved_pipe_id for p in listed_pipes)
        fetched_pipe = await _call_tool(mcp, "get_saved_signal_pipeline", {"pipeline_id": saved_pipe_id})
        assert fetched_pipe["name"] == "MCP Preset"
        del_pipe = await _call_tool(mcp, "delete_saved_signal_pipeline", {"pipeline_id": saved_pipe_id})
        assert del_pipe["status"] == "deleted"

        sig_export = await _call_tool(
            mcp,
            "export_signal_dataset",
            {"dataset_id": ds_id, "output_format": "csv", "include_id": True, "filename": "mcp_sig_export.csv"},
        )
        assert Path(sig_export["file_path"]).exists()

        # 4. NN Builder & Custom Layers
        graph = _sample_classifier_graph(seq_len=16, num_classes=2)
        val_res = await _call_tool(mcp, "validate_model_graph", {"graph": graph})
        assert val_res["valid"] is True

        built = await _call_tool(
            mcp,
            "build_model",
            {"project_id": proj_id, "name": "MCP CNN", "graph": graph, "task_type": "classification"},
        )
        model_id = built["model_id"]

        models_list = await _call_tool(mcp, "list_models", {"project_id": proj_id})
        assert any(m["id"] == model_id for m in models_list)

        model_detail = await _call_tool(mcp, "get_model", {"model_id": model_id})
        assert model_detail["name"] == "MCP CNN"

        updated_model = await _call_tool(
            mcp, "update_model", {"model_id": model_id, "name": "MCP CNN v2"}
        )
        assert updated_model["name"] == "MCP CNN v2"

        layer_names = [l["layer_name"] for l in model_detail["summary"]["layers"]]
        conv_layer = next(n for n in layer_names if "conv1d" in n)
        freeze_res = await _call_tool(
            mcp, "freeze_model_layers", {"model_id": model_id, "frozen_layers": [conv_layer]}
        )
        assert freeze_res["success"] is True
        assert freeze_res["non_trainable_params"] > 0

        # Unfreeze before training
        await _call_tool(mcp, "freeze_model_layers", {"model_id": model_id, "frozen_layers": []})

        reset_res = await _call_tool(mcp, "reset_model_weights", {"model_id": model_id, "seed": 42})
        assert reset_res["success"] is True
        assert reset_res["model_id"] == model_id
        assert reset_res["seed"] == 42

        py_code = await _call_tool(mcp, "export_model_python", {"model_id": model_id})
        assert "keras.Model" in py_code["code"]

        py_code_splits = await _call_tool(
            mcp,
            "export_model_python",
            {"model_id": model_id, "val_split": 0.15, "test_split": 0.1, "seed": 123},
        )
        assert "VAL_SPLIT = 0.15" in py_code_splits["code"]
        assert "TEST_SPLIT = 0.1" in py_code_splits["code"]
        assert "RANDOM_SEED = 123" in py_code_splits["code"]

        idec_graph = {
            "nodes": [
                {"id": "1", "type": "input", "properties": {"shape": "16, 1"}},
                {"id": "2", "type": "flatten", "properties": {}},
                {"id": "3", "type": "dense", "properties": {"units": 4, "activation": "relu"}},
                {"id": "4", "type": "clustering", "properties": {"n_clusters": 2}},
                {"id": "5", "type": "output", "properties": {"activation": "linear"}},
                {"id": "6", "type": "dense", "properties": {"units": 16, "activation": "linear"}},
                {"id": "7", "type": "reshape", "properties": {"target_shape": "16, 1"}},
                {"id": "8", "type": "output", "properties": {"activation": "linear"}},
            ],
            "links": [
                ["l1", "1", 0, "2", 0],
                ["l2", "2", 0, "3", 0],
                ["l3", "3", 0, "4", 0],
                ["l4", "4", 0, "5", 0],
                ["l5", "3", 0, "6", 0],
                ["l6", "6", 0, "7", 0],
                ["l7", "7", 0, "8", 0],
            ],
        }
        idec_built = await _call_tool(
            mcp,
            "build_model",
            {"project_id": proj_id, "name": "MCP IDEC", "graph": idec_graph, "task_type": "idec_clustering"},
        )
        idec_model_id = idec_built["model_id"]
        idec_probs = await _call_tool(
            mcp,
            "get_idec_probabilities",
            {"model_id": idec_model_id, "dataset_id": ds_id},
        )
        assert idec_probs["cluster_waveforms_omitted"] is True
        assert len(idec_probs["cluster_stats"]) == 2
        for cstat in idec_probs["cluster_stats"]:
            assert cstat["waveforms"] == []
            assert "mean_waveform" in cstat
            assert "stats" in cstat
            if cstat["count"] > 0:
                assert len(cstat["mean_waveform"]) == 16
        await _call_tool(mcp, "delete_model", {"model_id": idec_model_id})

        model_info = await _call_tool(mcp, "get_model_export_info", {"model_id": model_id})
        assert model_info["exists_on_disk"] is True

        imported_model = await _call_tool(
            mcp,
            "import_model_from_file",
            {"project_id": proj_id, "file_path": model_info["weights_path"], "name": "Imported CNN"},
        )
        assert imported_model["total_params"] > 0
        await _call_tool(mcp, "delete_model", {"model_id": imported_model["model_id"]})

        tmpl = await _call_tool(mcp, "get_custom_layer_template")
        assert "class " in tmpl["template"]

        cl = await _call_tool(
            mcp,
            "create_custom_layer",
            {
                "project_id": proj_id,
                "name": "MyCustom",
                "code": tmpl["template"],
                "class_name": "CustomSignalLayer",
            },
        )
        cl_id = cl["id"]
        cls_list = await _call_tool(mcp, "list_custom_layers", {"project_id": proj_id})
        assert any(item["id"] == cl_id for item in cls_list)
        await _call_tool(mcp, "update_custom_layer", {"layer_id": cl_id, "description": "edited"})
        await _call_tool(mcp, "delete_custom_layer", {"layer_id": cl_id})

        # 5. Training & Batch Predictions
        train_start = await _call_tool(
            mcp,
            "start_training",
            {
                "model_id": model_id,
                "dataset_id": ds_id,
                "epochs": 2,
                "batch_size": 8,
                "early_stopping": False,
            },
        )
        job_id = train_start["job_id"]

        final_status = None
        for _ in range(120):
            st = await _call_tool(mcp, "get_training_status", {"job_id": job_id})
            if st["status"] in ("completed", "failed", "stopped"):
                final_status = st
                break
            await anyio.sleep(0.15)
        assert final_status is not None and final_status["status"] == "completed", f"Training status: {final_status}"

        hist = await _call_tool(mcp, "get_training_history", {"model_id": model_id})
        assert any(r["id"] == job_id for r in hist)

        preds = await _call_tool(
            mcp,
            "run_batch_predictions",
            {"model_id": model_id, "dataset_id": ds_id, "filename": "mcp_preds.csv"},
        )
        assert Path(preds["file_path"]).exists()

        # 6. Feature Extraction
        layers_info = await _call_tool(mcp, "get_model_layers", {"model_id": model_id})
        target_layer = layers_info["layers"][-2]["name"]

        feat = await _call_tool(
            mcp,
            "extract_features",
            {"model_id": model_id, "dataset_id": ds_id, "layer_name": target_layer},
        )
        feat_id = feat["feature_id"]
        assert feat["sample_count"] == 24

        feats_list = await _call_tool(mcp, "list_features", {"project_id": proj_id})
        assert any(f["id"] == feat_id for f in feats_list)

        await _call_tool(mcp, "rename_feature_set", {"feature_id": feat_id, "name": "DensePenultimate"})
        feat_ds = await _call_tool(
            mcp, "save_features_as_dataset", {"feature_id": feat_id, "custom_name": "FeatureDS"}
        )
        feat_ds_id = feat_ds["dataset_id"]

        feat_csv = await _call_tool(
            mcp, "export_features_csv", {"feature_id": feat_id, "filename": "mcp_features.csv"}
        )
        assert Path(feat_csv["file_path"]).exists()

        # 7. Clustering & Analysis/Pivot
        clust = await _call_tool(
            mcp,
            "run_clustering",
            {
                "source_type": "features",
                "source_id": feat_id,
                "algorithm": "kmeans",
                "n_clusters": 2,
                "reduction_method": "pca",
                "include_points": False,
            },
        )
        clust_id = clust["clustering_id"]
        assert clust["points_omitted"] is True
        assert clust["points"] == []
        assert clust["total_points"] == 24

        clust_detail = await _call_tool(
            mcp,
            "get_clustering_detail",
            {"clustering_id": clust_id, "include_points": True, "max_points_preview": 5},
        )
        assert len(clust_detail["points"]) == 5
        assert clust_detail["points_truncated"] is True

        reproj = await _call_tool(
            mcp,
            "reproject_clustering",
            {"clustering_id": clust_id, "reduction_method": "pca", "include_points": False},
        )
        assert reproj["clustering_id"] == clust_id

        clust_list = await _call_tool(mcp, "list_clusterings", {"project_id": proj_id})
        assert any(c["id"] == clust_id for c in clust_list)

        first_cluster_label = int(next(iter(clust["cluster_distribution"].keys())))
        all_cluster_labels = sorted(int(k) for k in clust["cluster_distribution"].keys())
        cw = await _call_tool(
            mcp,
            "get_cluster_group_waveforms",
            {"clustering_id": clust_id, "cluster_label": first_cluster_label, "max_waveforms": 10},
        )
        assert cw["sample_count"] > 0
        assert "mean" in cw and "std" in cw and "stats" in cw

        cw_overlay = await _call_tool(
            mcp,
            "get_cluster_group_waveforms",
            {
                "clustering_id": clust_id,
                "cluster_labels": all_cluster_labels,
                "mode": "overlay",
                "filters": {"ground_truth": ["0"]},
                "exclude_filters": {"sample_id": [sample_ids_res["sample_ids"][0]]},
                "max_waveforms": 10,
                "smooth_method": "savgol",
                "smooth_window": 5,
                "smooth_polyorder": 2,
            },
        )
        assert cw_overlay["mode"] == "overlay"
        assert cw_overlay["smoothing"]["method"] == "savgol"
        assert cw_overlay["matched_sample_count"] > 0
        assert len(cw_overlay["groups"]) >= 1
        assert cw_overlay["groups"][0]["smoothed_mean"] is not None

        cw_pooled = await _call_tool(
            mcp,
            "get_cluster_group_waveforms",
            {
                "clustering_id": clust_id,
                "cluster_labels": all_cluster_labels,
                "mode": "pooled",
                "filters": {"ground_truth": ["0", "1"]},
                "exclude_filters": {"sample_id": [sample_ids_res["sample_ids"][0]]},
                "max_waveforms": 10,
                "smooth_method": "savgol",
                "smooth_window": 5,
                "smooth_polyorder": 2,
            },
        )
        assert cw_pooled["mode"] == "pooled"
        assert cw_pooled["matched_sample_count"] == 23
        assert cw_pooled["pooled"] is not None
        assert cw_pooled["pooled"]["sample_count"] == 23
        assert cw_pooled["pooled"]["smoothed_mean"] is not None

        wf_csv = await _call_tool(
            mcp,
            "export_cluster_waveforms_csv",
            {
                "clustering_id": clust_id,
                "cluster_labels": all_cluster_labels,
                "mode": "overlay",
                "smooth_method": "savgol",
                "smooth_window": 5,
                "smooth_polyorder": 2,
                "filename": "mcp_pulse_shape.csv",
            },
        )
        assert Path(wf_csv["file_path"]).exists()
        assert wf_csv["size_bytes"] > 0
        assert wf_csv["preview_lines"][0].startswith("x,cluster_")
        assert "_smoothed_mean" in wf_csv["preview_lines"][0]
        assert len(wf_csv["preview_lines"]) >= 2

        clust_csv = await _call_tool(
            mcp, "export_clustering_csv", {"clustering_id": clust_id, "filename": "mcp_cluster.csv"}
        )
        assert Path(clust_csv["file_path"]).exists()

        ana_list = await _call_tool(mcp, "list_analysis_clusterings", {"project_id": proj_id})
        assert any(a["id"] == clust_id for a in ana_list)

        ana_schema = await _call_tool(mcp, "get_clustering_analysis_schema", {"clustering_id": clust_id})
        assert ana_schema["num_samples"] == 24

        ana_rows = await _call_tool(
            mcp,
            "get_clustering_analysis_rows",
            {"clustering_id": clust_id, "limit": 5, "offset": 0, "columns": ["sample_id", "cluster_label"]},
        )
        assert len(ana_rows["rows"]) == 5
        assert ana_rows["columns"] == ["sample_id", "cluster_label"]

        pivot = await _call_tool(
            mcp,
            "compute_clustering_pivot",
            {"clustering_id": clust_id, "row_cols": ["cluster_label"], "agg": "count"},
        )
        assert pivot["grand_total"]["count"] == 24

        first_cluster = pivot["rows"][0]["row_keys"]["cluster_label"]
        first_cluster_count = pivot["rows"][0]["count"]
        pivot_excl = await _call_tool(
            mcp,
            "compute_clustering_pivot",
            {
                "clustering_id": clust_id,
                "row_cols": ["cluster_label"],
                "agg": "count",
                "exclude_filters": {"cluster_label": [first_cluster]},
            },
        )
        assert pivot_excl["grand_total"]["count"] == 24 - first_cluster_count
        assert all(r["row_keys"]["cluster_label"] != first_cluster for r in pivot_excl["rows"])

        # 7b. Sub-Clustering, Tree Inspection, & Full-Dataset Merge via MCP
        sub_target = max(
            ((int(k), int(v)) for k, v in clust["cluster_distribution"].items()),
            key=lambda kv: kv[1],
        )[0]
        sub_res = await _call_tool(
            mcp,
            "run_subclustering",
            {
                "clustering_id": clust_id,
                "parent_clusters": [sub_target],
                "algorithm": "kmeans",
                "n_clusters": 2,
                "include_points": False,
            },
        )
        sub_id = sub_res["clustering_id"]
        assert sub_res["run_kind"] == "subcluster"
        assert sub_res["parent_clustering_id"] == clust_id
        assert sub_res["hierarchy_depth"] == 1
        assert sub_res["points_omitted"] is True

        tree = await _call_tool(mcp, "get_clustering_tree", {"clustering_id": sub_id})
        assert tree["root_id"] == clust_id
        assert len(tree["ancestors"]) == 2
        assert any(ch["id"] == sub_id for ch in tree["tree"]["children"])

        merged_res = await _call_tool(
            mcp,
            "merge_subclusters",
            {"clustering_id": clust_id, "child_clustering_ids": [sub_id], "include_points": False},
        )
        merged_id = merged_res["clustering_id"]
        assert merged_res["run_kind"] == "merged"
        assert merged_res["num_samples"] == 24

        merged_pivot = await _call_tool(
            mcp,
            "compute_clustering_pivot",
            {"clustering_id": merged_id, "row_cols": ["cluster_path"], "agg": "count"},
        )
        assert merged_pivot["grand_total"]["count"] == 24

        # 8. Visual Workflows
        catalog = await _call_tool(mcp, "get_workflow_node_catalog")
        assert len(catalog) > 0

        wf_graph = {
            "nodes": [
                {"id": "w1", "type": "data_source", "properties": {"dataset_id": ds_id}},
                {"id": "w2", "type": "csv_parser", "properties": {"delimiter": ","}},
                {"id": "w3", "type": "normalize", "properties": {"method": "zscore", "per_signal": True}},
            ],
            "links": [
                ["wl1", "w1", 0, "w2", 0],
                ["wl2", "w2", 0, "w3", 0],
            ],
        }
        wf_val = await _call_tool(mcp, "validate_workflow_graph", {"graph": wf_graph})
        assert wf_val["valid"] is True

        wf_saved = await _call_tool(
            mcp, "save_workflow", {"project_id": proj_id, "name": "MCP WF", "graph": wf_graph}
        )
        wf_id = wf_saved["workflow_id"]

        wf_exec = await _call_tool(
            mcp,
            "execute_workflow",
            {"project_id": proj_id, "name": "MCP WF", "graph": wf_graph, "workflow_id": wf_id},
        )
        assert wf_exec["success"] is True

        wf_list = await _call_tool(mcp, "list_workflows", {"project_id": proj_id})
        assert any(w["id"] == wf_id for w in wf_list)

        wf_got = await _call_tool(mcp, "get_workflow", {"workflow_id": wf_id})
        assert wf_got["id"] == wf_id

        # 9. Resources & Prompts
        r_health = await _read_json_resource(mcp, "signalml://health")
        assert r_health["status"] == "healthy"
        r_projects = await _read_json_resource(mcp, "signalml://projects")
        assert any(p["id"] == proj_id for p in r_projects)
        r_proj = await _read_json_resource(mcp, f"signalml://projects/{proj_id}")
        assert r_proj["id"] == proj_id
        r_ds_schema = await _read_json_resource(mcp, f"signalml://datasets/{ds_id}/schema")
        assert r_ds_schema["seq_len"] == 16
        r_ds_prev = await _read_json_resource(mcp, f"signalml://datasets/{ds_id}/preview")
        assert r_ds_prev["dataset_id"] == ds_id
        r_model = await _read_json_resource(mcp, f"signalml://models/{model_id}")
        assert r_model["model_id"] == model_id
        r_layers = await _read_json_resource(mcp, f"signalml://models/{model_id}/layers")
        assert len(r_layers) > 0
        r_clust = await _read_json_resource(mcp, f"signalml://clusterings/{clust_id}/schema")
        assert r_clust["clustering_id"] == clust_id
        r_cat = await _read_json_resource(mcp, "signalml://workflows/catalog")
        assert len(r_cat) > 0
        r_ops = await _read_json_resource(mcp, "signalml://signals/operations")
        assert len(r_ops["operations"]) >= 20

        for prompt_name, prompt_args in [
            ("explore_and_register_dataset", {"file_path": csv_path.name, "project_id": proj_id}),
            ("signal_preprocessing_workflow", {"dataset_id": ds_id}),
            ("design_and_train_model", {"dataset_id": ds_id, "project_id": proj_id}),
            ("deep_clustering_analysis", {"project_id": proj_id, "dataset_id": ds_id, "model_id": model_id}),
            ("build_and_run_workflow", {"project_id": proj_id}),
        ]:
            prompt_res = await mcp.get_prompt(prompt_name, prompt_args)
            assert len(prompt_res.messages) >= 1

        # 10. Exports list & Cleanup deletions
        exports_list = await _call_tool(mcp, "list_exports", {"project_id": proj_id})
        export_names = {e["name"] for e in exports_list}
        for fname in ("mcp_ds_export.csv", "mcp_sig_export.csv", "mcp_preds.csv", "mcp_features.csv", "mcp_cluster.csv"):
            assert fname in export_names
            await _call_tool(mcp, "delete_export_file", {"filename": fname})

        await _call_tool(mcp, "delete_workflow", {"workflow_id": wf_id})
        await _call_tool(mcp, "delete_clustering", {"clustering_id": merged_id})
        await _call_tool(mcp, "delete_clustering", {"clustering_id": sub_id})
        await _call_tool(mcp, "delete_clustering", {"clustering_id": clust_id})
        await _call_tool(mcp, "delete_feature_set", {"feature_id": feat_id})
        await _call_tool(mcp, "delete_training_run", {"run_id": job_id})
        await _call_tool(mcp, "delete_model", {"model_id": model_id})
        await _call_tool(mcp, "delete_dataset", {"dataset_id": feat_ds_id})
        await _call_tool(mcp, "delete_dataset", {"dataset_id": proc_ds_id})
        await _call_tool(mcp, "delete_dataset", {"dataset_id": ds_id})
        await _call_tool(mcp, "delete_project", {"project_id": proj_id})

        # 11. Security & Error cases
        with pytest.raises(Exception):
            await _call_tool(mcp, "analyze_raw_file", {"file_path": "../../etc/passwd"})
        with pytest.raises(Exception):
            await _call_tool(mcp, "read_export_file", {"filename": "../../etc/passwd"})
        with pytest.raises(Exception):
            await _call_tool(mcp, "get_project", {"project_id": "nonexistent-proj-id"})

    anyio.run(_run)


def test_fastapi_streamable_http_mcp_mount():
    headers = {"Accept": "application/json, text/event-stream"}
    with TestClient(app, follow_redirects=False) as client:
        health_res = client.get("/health")
        assert health_res.status_code == 200
        health_data = health_res.json()
        assert health_data["mcp_enabled"] is True
        assert health_data["mcp_endpoint"] == "/mcp"

        init_payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "pytest-http", "version": "1.0.0"},
            },
        }
        # Both /mcp and /mcp/ must return 200 OK without 307 redirect
        r_no_slash = client.post("/mcp", json=init_payload, headers=headers)
        assert r_no_slash.status_code == 200
        assert r_no_slash.json()["result"]["serverInfo"]["name"] == "SignalML"

        r_slash = client.post("/mcp/", json=init_payload, headers=headers)
        assert r_slash.status_code == 200
        assert r_slash.json()["result"]["serverInfo"]["name"] == "SignalML"

        # tools/list
        r_tools = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            headers=headers,
        )
        assert r_tools.status_code == 200
        tool_names = {t["name"] for t in r_tools.json()["result"]["tools"]}
        assert "get_system_health" in tool_names
        assert "list_projects" in tool_names

        # tools/call
        r_call = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "list_projects", "arguments": {}},
            },
            headers=headers,
        )
        assert r_call.status_code == 200
        call_res = r_call.json()["result"]
        assert call_res.get("isError") is not True

        # resources/list & prompts/list
        r_res = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 4, "method": "resources/list", "params": {}},
            headers=headers,
        )
        assert r_res.status_code == 200
        assert len(r_res.json()["result"]["resources"]) == 4

        r_prompts = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 5, "method": "prompts/list", "params": {}},
            headers=headers,
        )
        assert r_prompts.status_code == 200
        assert len(r_prompts.json()["result"]["prompts"]) == 5


def test_stdio_subprocess_mcp_transport():
    backend_dir = str(Path(__file__).resolve().parent.parent)
    env = os.environ.copy()
    env["PYTHONPATH"] = backend_dir
    env["SIGNALML_STORAGE_DIR"] = str(app_config.STORAGE_DIR)
    env["SIGNALML_DATA_DIR"] = str(app_config.DATA_DIR)
    env["TF_CPP_MIN_LOG_LEVEL"] = "2"
    env["TF_ENABLE_ONEDNN_OPTS"] = "0"

    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "app.mcp", "--transport", "stdio"],
        env=env,
        cwd=backend_dir,
    )

    async def _run_stdio():
        async with stdio_client(server_params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                init_res = await session.initialize()
                assert init_res.serverInfo.name == "SignalML"

                tools_res = await session.list_tools()
                assert len(tools_res.tools) == 99

                health_res = await session.call_tool("get_system_health", {})
                assert health_res.isError is not True
                health_payload = json.loads(health_res.content[0].text)
                assert health_payload["status"] == "healthy"

                res_list = await session.list_resources()
                assert len(res_list.resources) == 4

                prompts_list = await session.list_prompts()
                assert len(prompts_list.prompts) == 5

    anyio.run(_run_stdio)
