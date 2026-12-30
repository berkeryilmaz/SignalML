"""
MCP Prompt definitions for the SignalML MCP Server.

Provides guided workflow prompts for dataset ingestion, signal preprocessing,
neural network design and training, deep clustering analysis, and visual workflow execution.
"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP


def register_prompts(mcp: FastMCP) -> None:
    """Registers all SignalML workflow prompts onto the given FastMCP server."""

    @mcp.prompt(
        name="explore_and_register_dataset",
        title="Explore and Register Dataset",
        description="Step-by-step workflow to inspect a raw data file, infer columns, register it as a SignalML dataset, and verify its schema and preview.",
    )
    def explore_and_register_dataset(
        file_path: str,
        project_id: str = "default-project",
    ) -> str:
        return (
            f"Guide the user through inspecting and registering `{file_path}` into SignalML project `{project_id}`.\n\n"
            "Follow these steps using SignalML MCP resources and tools:\n"
            "1. Verify project and runtime readiness:\n"
            f"   - Read `signalml://projects/{project_id}` (or `signalml://projects` to confirm `{project_id}` exists; create it first if needed).\n"
            "   - Check `signalml://health` if you need to confirm `data_dir` and `storage_writable`.\n"
            "2. Inspect the source file before registering:\n"
            f"   - Use the dataset file-inspection tool on `{file_path}` to detect format, row/column counts, column names, candidate signal/waveform columns, label/target columns, sample ID columns, and any non-numeric metadata columns.\n"
            "   - Present a concise summary of detected columns and ask/confirm role assignments (signal columns, label column, sample ID column, extra/export-only metadata columns) if ambiguous.\n"
            "3. Register the dataset:\n"
            f"   - Call the dataset registration tool targeting `{project_id}` with `{file_path}` and the confirmed column mapping.\n"
            "4. Verify the registered dataset:\n"
            "   - Read `signalml://datasets/{dataset_id}/schema` to verify sequence length, channels, tabular dimensions, and target classes.\n"
            "   - Read `signalml://datasets/{dataset_id}/preview` to inspect sample rows, waveforms, and summary statistics.\n"
            "   - If the dataset needs train/validation/test partitioning or feature/signal splitting, recommend or execute the dataset split tool (`split_dataset` / `split_dataset_columns`).\n"
            "   - If class or metadata groups are imbalanced, call `get_dataset_balance_preview` to inspect group counts and `balance_dataset` to generate a balanced dataset.\n"
            "5. Summarize the resulting `dataset_id`, shape, target info, and suggested next steps."
        )

    @mcp.prompt(
        name="signal_preprocessing_workflow",
        title="Signal Preprocessing Workflow",
        description="Guided 1D signal preprocessing workflow to inspect waveforms, select pipeline operations, and save a processed dataset.",
    )
    def signal_preprocessing_workflow(
        dataset_id: str,
        goal: str = "denoise, baseline-correct, and normalize signals",
    ) -> str:
        return (
            f"Design and execute a 1D signal preprocessing pipeline for dataset `{dataset_id}` with goal: {goal}.\n\n"
            "Follow these steps using SignalML MCP resources and tools:\n"
            "1. Inspect the input dataset:\n"
            f"   - Read `signalml://datasets/{dataset_id}/schema` to check sample count, sequence length, channels, and missing/target metadata.\n"
            f"   - Read `signalml://datasets/{dataset_id}/preview` to inspect baseline offsets, noise, amplitude range, and waveform alignment.\n"
            "2. Review supported preprocessing operations and saved presets:\n"
            "   - Read `signalml://signals/operations` to obtain the exact operation names, step format "
            "`{\"name\": \"<operation_name>\", \"params\": {...}}`, and parameter schemas.\n"
            "   - Optionally call `list_saved_signal_pipelines` (and `get_saved_signal_pipeline`) to reuse an existing project pipeline preset.\n"
            "3. Construct a clean sequential pipeline tailored to the goal:\n"
            "   - Cleaning: `handle_missing` (if NaN/Inf values may exist).\n"
            "   - Length/Windowing: `to_fixed_length`, `peak_window`, `peak_asymmetric_window`, `align_starts`, or `slice`.\n"
            "   - Baseline & Polarity: `subtract_linear_baseline`, `subtract_polynomial_baseline`, `subtract_rolling_baseline`, `subtract_median`, `subtract_mean`, or `reverse`.\n"
            "   - Normalization/Scaling & Shape: `normalize_zscore`, `normalize_minmax`, `normalize_l1`, `normalize_l2`, `scale_min`, `scale_max` (supports `scope`: `row`, `column` for tabular/feature-wise scaling, or `global`), and `transpose`.\n"
            "4. Preview, execute, and optionally save the pipeline:\n"
            f"   - Run `preview_signal_pipeline` on `{dataset_id}` first, then call `apply_signal_pipeline` to persist a new processed dataset version when satisfied.\n"
            "   - Optionally call `save_signal_pipeline` to store the reusable pipeline preset in the project.\n"
            "5. Validate the output:\n"
            "   - Read `signalml://datasets/{new_dataset_id}/schema` and `signalml://datasets/{new_dataset_id}/preview` to confirm finite values, expected sequence length, and normalized scale."
        )

    @mcp.prompt(
        name="design_and_train_model",
        title="Design and Train Model",
        description="End-to-end workflow to inspect dataset IO shapes, build a Keras Functional API model, train it, and evaluate results.",
    )
    def design_and_train_model(
        dataset_id: str,
        task_type: str = "classification",
        project_id: str = "default-project",
    ) -> str:
        return (
            f"Design, build, train, and evaluate a `{task_type}` neural network for dataset `{dataset_id}` in project `{project_id}`.\n\n"
            "Follow these steps using SignalML MCP resources and tools:\n"
            "1. Inspect hardware and dataset IO requirements:\n"
            "   - Read `signalml://health` (or call `get_system_health`) to check TensorFlow version and verified GPU execution status (`verified_gpu_execution`, `execution_device`, `gpu_device_names`, `gpu_memory_mb`).\n"
            f"   - Read `signalml://datasets/{dataset_id}/schema` to determine exact input shapes (sequence length, channels, tabular dimensions) and target structure (number of classes, label keys).\n"
            "2. Design and create the Keras Functional API model:\n"
            f"   - Choose an architecture suited to `{task_type}` and the dataset's input shapes (e.g., 1D Conv/ResNet/BiGRU encoder for waveforms, optional tabular branch, Dense bottleneck, and task-appropriate head: softmax/sigmoid for classification, linear for regression, reconstruction decoder for autoencoder).\n"
            "   - Build a LiteGraph JSON with integer node IDs (`1, 2, ...`), canonical `keras/<layer>` types (e.g., `keras/input`, `keras/conv1d`, `keras/maxpooling1d`, `keras/global_averagepooling1d`, `keras/dense`, `keras/concatenate`, `keras/output`), and directed `links` tuples `[link_id, origin_id, origin_slot, target_id, target_slot, \"Tensor\"]` (assigning distinct target slots `0, 1, ...` for multi-input merge/attention layers).\n"
            "   - Call `validate_model_graph` to verify intermediate tensor shapes, then call `build_model` to compile and persist the model in project `{project_id}` (`build_model` automatically normalizes and wires NNBuilder slot links and layout so the model opens connected in NNBuilder).\n"
            "   - Read `signalml://models/{model_id}` and `signalml://models/{model_id}/layers` to verify layer shapes, parameter counts, and bottleneck/embedding layer names.\n"
            "3. Train and evaluate the model:\n"
            f"   - Launch `start_training` with dataset `{dataset_id}`, specifying optimizer, loss, metrics, batch size, epochs, validation/test splits (`val_split`/`test_split` or `val_dataset_id`/`test_dataset_id`), `early_stopping`/`patience`, and `restore_best_weights` (`True` to restore best-epoch weights vs `False` to keep final-epoch weights, independent of `early_stopping` for standard and IDEC training). When re-training an existing model from scratch instead of continuing from its saved weights, pass `reset_weights=True` on `start_training` (mutually exclusive with `resume=True`) or call `reset_model_weights` beforehand.\n"
            "   - Poll `get_training_status` (or inspect `get_training_history`) until completion to verify compute device/VRAM telemetry (`execution_device`, `gpu_used`, `gpu_device_name`, `gpu_memory_mb`), weight restoration (`weight_selection`, `weights_epoch`), and final train, validation, and test evaluation metrics.\n"
            "4. Run batch inference and summarize results:\n"
            "   - Call `run_batch_predictions` on target or test datasets to generate prediction CSVs in `EXPORTS_DIR` (inspecting via `read_export_file` if needed) and summarize key performance metrics."
        )

    @mcp.prompt(
        name="deep_clustering_analysis",
        title="Deep Clustering Analysis",
        description="Workflow for extracting deep embeddings from a trained model, running clustering (K-Means, DBSCAN, HDBSCAN, OPTICS, or IDEC), and analyzing cluster pivots.",
    )
    def deep_clustering_analysis(
        project_id: str = "default-project",
        dataset_id: str = "",
        model_id: str = "",
    ) -> str:
        ds_hint = f"`{dataset_id}`" if dataset_id else "a target dataset in the project"
        model_hint = f"`{model_id}`" if model_id else "a trained model in the project (optional for raw-signal clustering or required for embedding/IDEC clustering)"
        return (
            f"Perform deep clustering and cluster analysis in project `{project_id}` using dataset {ds_hint} and model {model_hint}.\n\n"
            "Follow these steps using SignalML MCP resources and tools:\n"
            "1. Discover workspace assets:\n"
            f"   - Read `signalml://projects/{project_id}` to locate available `dataset_id` and `model_id` entries if not already provided.\n"
            "   - Read `signalml://datasets/{dataset_id}/schema` to inspect available signal/label/metadata columns.\n"
            "2. Extract intermediate representations (when using a neural model):\n"
            "   - Read `signalml://models/{model_id}/layers` to identify a suitable latent/embedding layer (e.g., bottleneck Dense or GlobalAveragePooling1D layer).\n"
            "   - Run the feature extraction tool on `model_id` and `dataset_id` for the chosen layer(s) to generate a feature artifact.\n"
            "3. Run clustering, refinement, and dimensionality reduction:\n"
            "   - Execute `run_clustering` (e.g., `kmeans`, `dbscan`, `hdbscan`, `optics`, or deep `idec`) with 2D/3D reduction (`pca`, `tsne`, or `umap`) and review cluster quality metrics (such as silhouette score, cluster counts, and noise ratio).\n"
            "   - For IDEC models, optionally call `get_idec_probabilities` to inspect soft cluster assignment probabilities, latent quality metrics, and cluster waveform summaries.\n"
            "   - Use `reproject_clustering` to recompute 2D/3D projections with different reduction parameters without re-running clustering.\n"
            "   - Use `run_subclustering` to recursively split selected clusters, `get_clustering_tree` to inspect hierarchy lineage, `merge_subclusters` to fold child sub-clusters back into a full-dataset run, or `merge_clusters` to combine/reassign selected or micro-clusters.\n"
            "4. Inspect waveforms and sample-aligned cluster analysis:\n"
            "   - Use `get_cluster_group_waveforms` (and `export_cluster_waveforms_csv`) to compare per-cluster waveform envelopes, metadata-filtered overlays/pooled groups, and smoothed averages.\n"
            "   - Read `signalml://clusterings/{clustering_id}/schema` to inspect available categorical, numeric, and metadata columns.\n"
            "   - Use `get_clustering_analysis_rows`, `compute_clustering_pivot`, and `export_clustering_csv` to compare cluster distributions against ground-truth labels or metadata attributes.\n"
            "5. Generate reproducible academic experiment records and PDF reports:\n"
            "   - Call `get_experiment_record` on the clustering run to inspect the 14-section ML Experiment Record, including noise-inclusive (`-1`) per-cluster signal profiles (`mean_waveform`, `median_waveform`, `mode_waveform`, `std_waveform`).\n"
            "   - Call `export_lineage_report` (`report_kind=\"experiment_record\"`, `output_format=\"pdf\"`) with `waveform_layout` (`\"overlay\"` or `\"grid\"`), `waveform_grid_cols` (`1..12`), `waveform_shared_y`, `waveform_stats` (subset of `[\"mean\", \"median\", \"mode\"]`), and `waveform_show_std` (`±1σ` band) to export publication-ready PDFs to `EXPORTS_DIR`."
        )

    @mcp.prompt(
        name="build_and_run_workflow",
        title="Build and Run Workflow",
        description="Workflow for discovering SignalML node types, assembling a visual DAG workflow, validating connections, executing it, and exporting artifacts.",
    )
    def build_and_run_workflow(
        project_id: str = "default-project",
        goal: str = "preprocess, cluster, and export",
    ) -> str:
        return (
            f"Construct, validate, execute, and export a SignalML node-based workflow in project `{project_id}` for goal: {goal}.\n\n"
            "Follow these steps using SignalML MCP resources and tools:\n"
            "1. Inspect project context and available workflow nodes:\n"
            f"   - Read `signalml://projects/{project_id}` to check existing datasets, models, and workflows.\n"
            "   - Read `signalml://workflows/catalog` to get the exact node types, input/output port definitions, and parameter schemas.\n"
            "   - If the workflow includes signal preprocessing steps, also read `signalml://signals/operations`.\n"
            "2. Assemble the workflow DAG:\n"
            "   - Define nodes and directed links matching compatible output-to-input port types from `signalml://workflows/catalog`.\n"
            f"   - Save or update the workflow inside project `{project_id}` using the workflow creation/save tool.\n"
            "3. Validate and execute:\n"
            "   - Run workflow validation (checking DAG acyclicity, node configs, and port compatibility) before execution.\n"
            "   - Execute the workflow and monitor node-by-node execution status and produced artifact IDs.\n"
            "4. Export and summarize outputs:\n"
            "   - Use the export tool(s) to save final datasets, cluster assignments, or reports to `EXPORTS_DIR`, and report all generated IDs, metrics, and download/file paths."
        )
