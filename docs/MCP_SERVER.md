# SignalML MCP Server

SignalML includes an in-process **Model Context Protocol (MCP)** server built on the official Python MCP SDK (`mcp.server.fastmcp.FastMCP`). It exposes SignalML's full backend—projects, dataset ingestion & schema inspection, 1D signal processing pipelines, Keras Functional API model building & custom layers, training & batch prediction, intermediate feature extraction, clustering & 2D/3D dimensionality reduction, cluster pivot analysis, visual workflow DAGs, and exports—directly to MCP-compatible AI assistants and developer tools.

---

## Transports

SignalML supports both standard MCP transports out of the box:

1. **Streamable HTTP (`/mcp`) — mounted on FastAPI**
   - Enabled automatically when running SignalML (`./run.sh`, `uvicorn app.main:app`, or Docker Compose).
   - Available at `http://localhost:8080/mcp` (and `http://localhost:8080/mcp/` without redirects).
   - Verified in `/health` and `/api/health` via `"mcp_enabled": true, "mcp_endpoint": "/mcp"`.
2. **Standalone `stdio` — local CLI / IDE clients**
   - Uses `./run_mcp.sh` or `PYTHONPATH=backend python3 -m app.mcp --transport stdio`.
   - Isolates OS file descriptor `1` (`stdout`) exclusively for MCP JSON-RPC frames and routes TensorFlow/Python logs to `stderr`, preventing stdout corruption.
3. **Standalone Streamable HTTP (optional)**
   - Run `PYTHONPATH=backend python3 -m app.mcp --transport streamable-http --host 0.0.0.0 --port 8081`.

---

## Environment Variables & CLI Flags

| Variable | Default | Description |
| --- | --- | --- |
| `SIGNALML_MCP_ENABLED` | `true` | Enables/disables mounting `/mcp` inside FastAPI (`app.main`). |
| `SIGNALML_MCP_READ_ONLY` | `false` | When `true`/`1`, skips registration of mutating & destructive tools (and blocks IDEC `epochs > 0` fine-tuning). |
| `SIGNALML_MCP_TRANSPORT` | `stdio` | Default transport for `python -m app.mcp` (`stdio` or `streamable-http`). |
| `SIGNALML_MCP_HOST` | `0.0.0.0` | Host binding for standalone `streamable-http` mode. |
| `SIGNALML_MCP_PORT` | `8081` | Port for standalone `streamable-http` mode. |
| `SIGNALML_MCP_ALLOWED_HOSTS` | *(unset)* | Optional comma-separated Host header allowlist enabling DNS rebinding protection. |
| `SIGNALML_MCP_ALLOWED_ORIGINS` | *(unset)* | Optional comma-separated Origin header allowlist when `SIGNALML_MCP_ALLOWED_HOSTS` is set. |
| `SIGNALML_STORAGE_DIR` | `./storage` | Storage root for SQLite DB, `.npz` datasets, `.keras` models, features, clusters, and exports. |
| `SIGNALML_DATA_DIR` | `./data` | Mounted raw dataset directory accessible to `scan_data_mount` and `register_dataset`. |

CLI flags for `python -m app.mcp` (and `./run_mcp.sh`):
- `--transport {stdio,streamable-http}`
- `--host <host>`
- `--port <port>`
- `--read-only`

---

## Client Configuration Examples

### Claude Desktop / Cursor / Antigravity CLI (`stdio`)

```json
{
  "mcpServers": {
    "signalml": {
      "command": "/path/to/SignalML/run_mcp.sh",
      "args": ["--transport", "stdio"],
      "env": {
        "SIGNALML_STORAGE_DIR": "/path/to/SignalML/storage",
        "SIGNALML_DATA_DIR": "/path/to/SignalML/data"
      }
    }
  }
}
```

For read-only exploration mode, add `"--read-only"` to `"args"` or set `"SIGNALML_MCP_READ_ONLY": "true"`.

### Streamable HTTP (Docker or Running FastAPI Server)

Connect any Streamable HTTP MCP client to:
- `http://localhost:8080/mcp`

```json
{
  "mcpServers": {
    "signalml-http": {
      "url": "http://localhost:8080/mcp"
    }
  }
}
```

---

## Capabilities Reference

### Tools

- **System, Projects & Exports**
  - `get_system_health`, `list_projects`, `create_project`, `get_project`, `update_project`, `duplicate_project`, `delete_project`
  - `list_exports`, `get_model_export_info`, `read_export_file`, `delete_export_file`
  - *Verified GPU Execution Probe & VRAM Telemetry*: `get_system_health` (and `signalml://health`) executes a real TensorFlow `tf.matmul` op-placement probe to distinguish active GPU execution from physical GPU detection with CPU fallback, returning `verified_gpu_execution`, `execution_device`, `gpu_available`, `gpu_devices`, `logical_gpu_devices`, `gpu_device_names`, `cuda_version`, `cudnn_version` (with NVIDIA pip package metadata fallback), and `gpu_memory_mb` (`{"current_mb", "peak_mb"}`).
- **Data Manager**
  - `scan_data_mount`, `analyze_raw_file`, `preview_raw_file`, `register_dataset`, `list_datasets`, `get_dataset_preview`, `get_dataset_io_schema`, `get_dataset_sample_ids`, `get_dataset_extra_columns`, `get_dataset_balance_preview`, `update_dataset`, `split_dataset`, `balance_dataset`, `shuffle_dataset`, `split_dataset_columns`, `delete_dataset_column_split`, `update_dataset_extra_column_role`, `export_dataset_csv`, `delete_dataset`
- **Signal Processing**
  - `list_signal_pipeline_operations`, `get_signal_waveforms`, `preview_signal_pipeline`, `apply_signal_pipeline`, `analyze_group_waveforms`, `export_signal_dataset`
  - `list_saved_signal_pipelines`, `get_saved_signal_pipeline`, `save_signal_pipeline`, `delete_saved_signal_pipeline`
  - *Preview Navigation & Multi-Channel Support*: `preview_signal_pipeline` accepts optional `sample_indices` (up to 25 0-based indices, defaults to `[0, 1, 2]`), `sample_index` (single 0-based index), and `channel_index` (for 3D multi-channel `.npz` / `X_seq` datasets), returning per-sample `sample_id`, `label`, `dropped`, and dataset metadata (`total_samples`, `processed_total_samples`, `row_mapping_changed`, `num_channels`, `channel_index`).
- **Neural Network Builder & IDEC**
  - `validate_model_graph`, `build_model`, `list_models`, `get_model`, `update_model`, `freeze_model_layers`, `reset_model_weights`, `import_model_from_file`, `export_model_python`, `delete_model`
  - `get_custom_layer_template`, `list_custom_layers`, `create_custom_layer`, `update_custom_layer`, `delete_custom_layer`
  - `get_idec_probabilities`, `export_idec_probabilities_csv`
  - *Weight Reset (`reset_model_weights`)*: Re-initializes a saved model's weights and optimizer state from scratch while preserving its architecture, with optional deterministic `seed`, `preserve_freeze_state` (`bool`, default `true`), `optimizer`, and `learning_rate`; returns a `409` conflict error if a training job is currently active for the model.
  - *NNBuilder Graph Compatibility*: `build_model`, `update_model`, `get_model`, and `import_model_from_file` automatically normalize model graphs (including minimal graphs with unprefixed layer types, string IDs, `edges`/`connections` dict links, colliding merge target slots, or omitted `pos`/`inputs`/`outputs`) into canonical LiteGraph JSON with wired `inputs[].link` and `outputs[].links` references, positive integer IDs, `last_node_id`/`last_link_id`, and topological DAG coordinates so models open fully connected in NNBuilder.
- **Training & Prediction**
  - `start_training`, `get_training_status`, `cancel_training`, `get_training_history`, `delete_training_run`, `run_batch_predictions`
  - *Final Weight Selection (`restore_best_weights`) & Pre-Training Reset (`reset_weights`)*: `start_training` accepts `restore_best_weights` (`bool`, default `true`) to either restore weights from the best epoch (`lowest val_loss`, or `lowest loss` when no validation split is used) or keep final-epoch weights (`restore_best_weights=false`), operating independently of `early_stopping` across both standard Keras and IDEC deep clustering training. Pass `reset_weights` (`bool`, default `false`, mutually exclusive with `resume=true`) to re-initialize the model's weights from scratch immediately before training begins.
  - *Compute Device & VRAM Telemetry*: `get_training_status` returns `execution_device`, `gpu_used`, and `gpu_device_name` (persisted across both live jobs and SQLite history), plus `evaluation.training_summary` fields `gpu_memory_mb` (`{"current_mb", "peak_mb"}`), `restore_best_weights`, `weight_selection` (`"best_epoch"` or `"final_epoch"`), `weights_epoch`, and `weights_reset_before_training`.
- **Feature Extraction**
  - `get_model_layers`, `extract_features`, `list_features`, `rename_feature_set`, `save_features_as_dataset`, `export_features_csv`, `delete_feature_set`
- **Clustering & Cluster Analysis / Pivot**
  - `run_clustering`, `run_subclustering`, `get_clustering_tree`, `merge_subclusters`, `merge_clusters`, `reproject_clustering`, `recompute_clustering_metrics`, `list_clusterings`, `get_clustering_detail`, `get_cluster_group_waveforms`, `export_cluster_waveforms_csv`, `export_clustering_csv`, `delete_clustering`
  - `list_analysis_clusterings`, `get_clustering_analysis_schema`, `get_clustering_analysis_rows`, `compute_clustering_pivot`
  - *Quality Metrics*: `run_clustering`, `run_subclustering`, `merge_subclusters`, `merge_clusters`, `recompute_clustering_metrics`, and `get_clustering_detail` return universal internal metrics (`silhouette_score`, `silhouette_score_excl_noise`, `silhouette_score_incl_noise`, `davies_bouldin_index`, `calinski_harabasz_score`, `dunn_index`, `xie_beni_index`, `pbm_index`, `inertia_wcss`, `mean_intra_distance`), density-based metrics (`dbcv_score`, `cdbw_score`, `s_dbw_score`, `noise_ratio`), and optional ground-truth metrics (`adjusted_rand_index`, `normalized_mutual_info`). Every metric is guaranteed to be a finite float (4 decimals) or `null`.
  - *Cluster Pulse Shapes (Mean / Median / Mode)*: `get_cluster_group_waveforms` returns per-cluster `mean`, `median`, and point-wise histogram peak `mode` waveforms (plus `smoothed_mean`, `smoothed_median`, `smoothed_mode` when smoothing is active). `export_cluster_waveforms_csv` accepts an optional `stat_types` list (subset of `["mean", "median", "mode"]`) to export selected pulse shape curves alongside `std`, `upper_std`, `lower_std`, `min`, and `max`.
- **Research Flow, Signal Lineage & Academic Experiment Records**
  - `get_project_research_flow`, `get_entity_lineage`, `get_experiment_record`, `export_lineage_report`, `export_clustering_raw_signals`
  - *Provenance Ordering & 14-Section Experiment Records*: `get_project_research_flow` and `get_entity_lineage` model the DAG chronologically with **Stage 3 Model Architecture** preceding **Stage 4 Model Training** (followed by Stage 5 Feature Extraction, Stage 6 Clustering, and Stage 7+ Sub-Cluster/Merge), exposing full layer-by-layer model architecture tables. Both `get_entity_lineage` and `get_experiment_record` (read-only) support selectable `lang` (`"en"` or `"tr"`), where `get_experiment_record` returns the task-aware **14-section ML Experiment Record** (*1. Experiment Identification, 2. Executive Summary, 3. Dataset Reference, 4. Preprocessing Configuration, 5. Model Architecture, 6. Training Configuration, 7. Training History, 8. Feature Extraction, 9. Dimensionality Reduction, 10. Clustering / Prediction / Analysis, 11. Evaluation, 12. Execution Environment, 13. Artifacts & Reproducibility, and 14. Limitations & Notes*), including **noise-inclusive (`-1` Noise cluster included)** per-cluster signal profiles (`mean_waveform`, `median_waveform`, `mode_waveform`, `std_waveform`).
  - *PDF Cluster Waveform Layout & Statistic Options*: `export_lineage_report` writes publication-ready vector PDF (with embedded Lineage DAG, Training History curves, and per-cluster signal waveform figures), Markdown, or JSON reports to `EXPORTS_DIR`. For `report_kind="experiment_record"` PDFs, it accepts `waveform_layout` (`"overlay"` or `"grid"`), `waveform_grid_cols` (`1..12`, default `2`), `waveform_shared_y` (`bool`, default `true`), `waveform_stats` (multi-selectable subset of `["mean", "median", "mode"]`, default `["mean"]`), and `waveform_show_std` (`bool`, default `false`, `±1σ` band), rendering all-solid cluster lines with Noise (`-1`) cluster waveforms included.
- **Visual Workflow Engine**
  - `get_workflow_node_catalog`, `validate_workflow_graph`, `save_workflow`, `execute_workflow`, `list_workflows`, `get_workflow`, `delete_workflow`

### Resources (`application/json`)

- `signalml://health` *(includes real TensorFlow op-placement GPU verification: `verified_gpu_execution`, `execution_device`, `gpu_device_names`, `logical_gpu_devices`, `cuda_version`, `cudnn_version`, `gpu_memory_mb`)*
- `signalml://projects`
- `signalml://projects/{project_id}`
- `signalml://datasets/{dataset_id}/schema`
- `signalml://datasets/{dataset_id}/preview`
- `signalml://models/{model_id}`
- `signalml://models/{model_id}/layers`
- `signalml://clusterings/{clustering_id}/schema`
- `signalml://workflows/catalog`
- `signalml://signals/operations`

### Prompts

- `explore_and_register_dataset`
- `signal_preprocessing_workflow`
- `design_and_train_model`
- `deep_clustering_analysis`
- `build_and_run_workflow`
