# SignalML — End-to-End User Guide

Welcome to the **SignalML End-to-End User Guide**. This guide walks through a complete, reproducible 1D signal research workflow—from raw CSV ingestion to publication-ready figures, academic Methods reports, and 1:1 root raw signal traceability—using a single continuous scenario:

> **Demo Scenario — Acoustic Transient Study**
> We analyze **180 raw 1D sensor waveforms** (`sensor_transients_raw.csv`, 64 time points per sample: `sig_0`…`sig_63`) with sample identifiers (`id`), acquisition metadata (`source` ∈ `LabA`, `LabB`, `FieldC`), and three waveform morphologies (`label` ∈ `GaussianPulse` [80], `DampedOscillation` [60], `DoublePeak` [40], where `DoublePeak` contains two distinct sub-morphologies).

---

## Table of Contents

1. [Installation & Startup](#1-installation--startup)
2. [Project Creation & Workspace Overview (`/projects` & `/dashboard`)](#2-project-creation--workspace-overview-projects--dashboard)
3. [Data Ingestion, Schema Management, Splits & Balancing (`/data-manager`)](#3-data-ingestion-schema-management-splits--balancing-data-manager)
4. [Waveform Inspection (`/signal-tagger`)](#4-waveform-inspection-signal-tagger)
5. [Signal Preprocessing Pipeline (`/signal-processing`)](#5-signal-preprocessing-pipeline-signal-processing)
6. [Model Design (`/nn-builder`) & Visual Workflow (`/workflow-builder`)](#6-model-design-nn-builder--visual-workflow-workflow-builder)
7. [Model Training (`/training`) & Evaluation (`/model-evaluation`)](#7-model-training-training--evaluation-model-evaluation)
8. [Intermediate Feature Extraction (`/feature-extraction`)](#8-intermediate-feature-extraction-feature-extraction)
9. [Clustering, Projection & Hierarchical Sub-Clustering (`/clustering`)](#9-clustering-projection--hierarchical-sub-clustering-clustering)
10. [Pivot Table & Dynamic Custom Chart Studio (`/cluster-analysis`)](#10-pivot-table--dynamic-custom-chart-studio-cluster-analysis)
11. [Research Flow & Signal Lineage (`/research-flow`)](#11-research-flow--signal-lineage-research-flow)
12. [Exports (`/exports`) & MCP Server Overview](#12-exports-exports--mcp-server-overview)
13. [Troubleshooting & Best Practices](#13-troubleshooting--best-practices)

---

## 1. Installation & Startup

### What It Does
Launches the self-contained Python/FastAPI backend and 100% offline-ready web UI (LiteGraph, Highcharts, PapaParse, and Lucide SVG icons are bundled locally with zero Node.js runtime or CDN dependencies).

### Step-by-Step Instructions
1. **Docker (Recommended — CPU Mode):**
   ```bash
   cd SignalML
   docker compose up --build
   ```
   For **NVIDIA GPU Mode** (requires NVIDIA drivers + NVIDIA Container Toolkit; `Dockerfile.gpu` automatically registers NVIDIA pip `lib` and `lib64` shared libraries via `ldconfig` and wires `ptxas` to `/usr/local/bin/ptxas` for XLA/CUDA JIT compilation):
   ```bash
   docker compose -f compose.yaml -f compose.gpu.yaml up --build
   ```
2. **Local Startup (Without Docker):**
   ```bash
   ./run.sh
   # Or specify a custom port / isolated storage directory:
   SIGNALML_STORAGE_DIR=/path/to/storage PORT=8080 ./run.sh
   ```
3. **Verify Health & GPU Op-Placement:**
   Open [http://localhost:8080/health](http://localhost:8080/health) (or `/api/health`) to confirm `"status": "healthy"`, TensorFlow version, writable storage, MCP availability, and **verified GPU execution**: SignalML runs a real TensorFlow `tf.matmul` op-placement probe and reports `verified_gpu_execution`, `execution_device` (e.g., `/job:localhost/replica:0/task:0/device:GPU:0`), `gpu_device_names`, `logical_gpu_devices`, `cuda_version`, `cudnn_version`, and `gpu_memory_mb` (`current_mb` and `peak_mb` VRAM).
4. **Navigate the Top Bar:**
   - **Theme Toggle (Sun/Moon icon, top-right):** Switch between **Dark** and **Light** technical themes at any time (or append `?theme=light` / `?theme=dark` to any URL).
   - **Global Project Selector (top-right pill):** Click the active project badge to switch workspaces or create a new project from any screen.
   - **Engine Pill:** Displays `CPU Mode` or verified `GPU` acceleration status (with detected GPU model name and VRAM telemetry).

### Key Parameters & Tips
- **`SIGNALML_STORAGE_DIR`** (default `./storage`): Root directory for `signalml.db`, datasets, `.keras` models, features, clusterings, and exports. Point this to an isolated directory whenever you want a clean sandbox.
- **`SIGNALML_DATA_DIR`** (default `./data`): Host folder mounted read-only into Data Manager's **Mounted Host Directory (`/data`)** browser for large datasets without browser upload overhead.
- **GPU vs. CPU Workload Breakdown:**
  - **GPU-Accelerated (`TensorFlow / Keras`):** Neural network forward/backward training passes (both standard Keras and IDEC deep clustering), validation/test evaluation, batch predictions, and intermediate layer feature extraction.
  - **CPU-Executed (`NumPy / SciPy / scikit-learn / UMAP`):** Raw dataset ingestion, splitting, balancing & shuffling, 1D signal preprocessing filters, classical clustering (`K-Means`, `DBSCAN`, `HDBSCAN`, `OPTICS`), 2D/3D projections (`PCA`, `t-SNE`, `UMAP`), clustering validity metrics, and pivot/PDF report rendering.
- **OpenAPI / Swagger Docs:** Interactive REST documentation is always available at `http://localhost:8080/docs`.

---

## 2. Project Creation & Workspace Overview (`/projects` & `/dashboard`)

### What It Does
Projects isolate datasets, preprocessing pipelines, neural architectures, training runs, extracted features, clusterings, and lineage graphs into dedicated workspaces. The **Dashboard** summarizes system health, workspace counters, and recent training activity.

### Step-by-Step Instructions
1. Open **Workspace → Projects** (`/projects`) or click the **Project Switcher** pill in the top header.
2. Click **Create Project**, enter a name (e.g., `Acoustic Transient Study`) and an optional description, then select **Create & Switch**.
3. Use the action buttons on any project card/row to **Switch**, **Rename**, **Duplicate** (clones workspace metadata), or **Delete** a workspace.
4. Open **Workspace → Dashboard** (`/dashboard`) to verify the active project telemetry: total datasets, trained models, feature sets, clustering runs, and recent training history.

### Key Parameters & Tips
- Every downstream screen automatically scopes its dropdowns and tables to the **active project** stored in `localStorage` (`signalml_active_project`).
- Keep raw experimental studies in separate projects so the **Research Flow DAG** stays focused and legible.

### Screenshots

![SignalML Dashboard showing active project telemetry and counters](images/01_dashboard.png)

![Project Management workspace list](images/02_projects.png)

---

## 3. Data Ingestion, Schema Management, Splits & Balancing (`/data-manager`)

### What It Does
**Data Manager** ingests raw signal files (CSV, TXT, TSV, JSON, NPY, NPZ, or ZIP archives with Zip Slip/Zip Bomb protection), lets you assign explicit column roles while preserving raw signal amplitudes, and provides deterministic **Train/Val/Test Splitting** and **Class/Group Balancing**.

### Step-by-Step Instructions
1. Navigate to **Data → Data Manager** (`/data-manager`).
2. Upload `sensor_transients_raw.csv` (or pick it from the mounted `/data` folder) and inspect the raw preview table.
3. Open the **Schema Inspector** pane and assign column roles:
   - `id` → **`id`** (unique sample identifier preserved across every downstream stage).
   - `source` → **`export_only`** (metadata excluded from model input tensors, but carried forward for filtering, Pivot Tables, Heatmaps, and CSV/NPZ exports).
   - `sig_0`…`sig_63` → **`sequence`** (auto-grouped into a 1D signal channel tensor `(N, 64, 1)`).
   - `label` → **`output`** (target class column).
4. Choose a **Missing Value Strategy** (`zero`, `mean`, `ffill`, or `drop`) and click **Register Dataset** as `raw_sensor_waveforms`.
5. **Train / Val / Test Split:** Click **Split** on `raw_sensor_waveforms`, set `test_size = 0.20`, `val_size = 0.15`, `seed = 42`, enable **Stratify** (preserves class proportions across splits), and apply to generate `raw_sensor_train`, `raw_sensor_val`, and `raw_sensor_test`.
6. **Dataset Balancing:** Click **Balance** on `raw_sensor_train`, select `label` as the balance column, choose a strategy (e.g., **`signal_jitter`** with `noise_std = 0.02`, `seed = 42`), inspect the live before/after class count preview, and save as `raw_sensor_train_balanced`.
7. **Deterministic N-Times Dataset Shuffling:** Click **Shuffle** on any registered dataset to run `n_shuffles` sequential permutation passes (`full`, `within_groups`, or `block` mode) with a configurable `seed`, optional `preserve_head`/`preserve_tail` rows, and `avoid_identity` retry protection. All row-aligned arrays (2D/3D signals, labels, sample IDs, and extra columns) are permuted together and `source_row_indices` is persisted for full lineage tracking.

### Key Parameters & Tips
- **Raw Amplitude Preservation:** Data Manager intentionally never scales or one-hot encodes your raw waveforms—keep raw data untouched here and perform normalization/filtering in **Signal Processing** so you can always trace back to true physical amplitudes (`Root Raw`).
- **Column Roles:**
  - `id`: 1:1 row identity key across processing, training, feature extraction, and clustering.
  - `export_only`: Metadata (e.g., `source`, `subject_id`, `batch`) never fed to neural layers, yet available everywhere in **Cluster Waveform Filters**, **Pivot & Charts**, and **Raw Signal Exports**.
  - `ignore`: Dropped completely.
- **Balancing Strategies:**
  - `undersample`: Reduces majority classes to target count (default: min class size).
  - `oversample`: Duplicates minority rows up to target count (default: max class size).
  - `hybrid`: Combines undersampling and oversampling around a target count (default: median).
  - `signal_jitter`: Synthesizes minority waveforms by adding controlled Gaussian noise (`noise_std`) + mild amplitude scaling.
  - `smote`: Pure NumPy/scikit-learn k-NN linear interpolation within each minority group (`k_neighbors`).
- **Tip:** Always split into Train/Val/Test **before** balancing so synthetic rows never leak into validation or test sets.
- **Multi-Channel 3D Datasets (`.npy` / `.npz`):** You can register 3D tensors shaped `(N, L, C)` directly (with or without `schema_config`). SignalML stores both `X_seq` `(N, L, C)` and a backward-compatible channel-0 slice `data` `(N, L)`, sets `seq_length = L`, `seq_channels = C`, and assigns default channel names `["ch_0", ..., "ch_{C-1}"]` if none are specified. For `.npz` files, `X_seq` is detected first ahead of `data`, `x`, and `signals`.

### Screenshots

![Data Manager showing registered raw_sensor_waveforms with schema roles and preview](images/03_data_manager_schema.png)

![Dataset Balancing modal showing class distribution preview and signal_jitter configuration](images/04_data_manager_split_balance.png)

---

## 4. Waveform Inspection (`/signal-tagger`)

### What It Does
**Waveform Inspector** provides a fast, interactive Highcharts viewer to inspect raw 1D waveforms, zoom into transient features, compare multiple samples, and verify ground-truth labels before preprocessing.

### Step-by-Step Instructions
1. Open **Data → Waveform Inspector** (`/signal-tagger`).
2. Select `raw_sensor_waveforms` from the dataset dropdown.
3. Step through individual samples or overlay multiple waveforms to inspect baseline offsets, noise floors, and peak positions across `GaussianPulse`, `DampedOscillation`, and `DoublePeak`.
4. Drag across the chart to zoom into specific time indices; double-click or click **Reset zoom** to return to the full 64-point window.

### Key Parameters & Tips
- Use Waveform Inspector as a sanity check right after ingestion: in our demo data, you can immediately see that `GaussianPulse` sits near a `+1.8` baseline offset while `DampedOscillation` sits near `-1.4`, confirming the need for baseline removal before modeling.

### Screenshot

![Waveform Inspector displaying raw 1D sensor waveforms](images/05_signal_tagger.png)

---

## 5. Signal Preprocessing Pipeline (`/signal-processing`)

### What It Does
**Signal Processing** builds sequential, reproducible 1D preprocessing pipelines with live **Before vs. After** waveform comparison, reusable pipeline presets, dataset registration with automatic lineage tracking, and exact-length matrix export.

### Step-by-Step Instructions
1. Open **Data → Signal Processing** (`/signal-processing`) and select `raw_sensor_waveforms`.
2. Add preprocessing steps in order:
   1. **Baseline Removal:** `subtract_median` (removes per-waveform DC offset).
   2. **Smoothing / Filtering:** `savgol_filter` (`window_length = 7`, `polyorder = 2`) to suppress high-frequency sensor noise while preserving peak height and width.
   3. **Normalization:** `normalize_zscore` (`scope = "row"`) to standardize each waveform to zero mean and unit variance.
3. Click **Preview pipeline** to compare the raw (Before) and processed (After) waveforms interactively. Use the **Sample Navigation** toolbar in the comparison card header (`Prev` / `Next`, the `1..N` sample index input, the random sample button, and the channel selector for multi-channel datasets) to inspect any waveform in the dataset along with its sample ID, label, and original vs. processed length and amplitude range.
4. Enter `Transient Denoise & Z-Score` in the saved pipeline name box and click **Save Pipeline** (you can also export/import pipeline recipes as JSON).
5. Click **Apply & Save as Dataset**, name it `processed_waveforms`, and confirm. SignalML automatically records the parent→child lineage link from `raw_sensor_waveforms` to `processed_waveforms` and carries over `id`, `label`, and `export_only` columns (`source`).

### Key Parameters & Tips
- **Available Operations:**
  - *Baseline Removal:* `subtract_median`, `subtract_mean`, `subtract_mode`, `subtract_gaussian_peak`, `subtract_first_n_median`, `subtract_linear_baseline`, `subtract_polynomial_baseline`, `subtract_rolling_baseline`.
  - *Smoothing & Filtering:* `savgol_filter` (`window_length` must be an odd integer > `polyorder`), `moving_average_filter`, `moving_median_filter`, `gaussian_smooth_filter`.
  - *Normalization & Scaling:* `normalize_zscore`, `normalize_minmax`, `normalize_l1`, `normalize_l2`, `scale_min`, `scale_max` (each supports `scope = "row"` per-waveform or `"column"` / `"global"`).
  - *Windowing & Length Standardization:* `to_fixed_length`, `pad`, `truncate`, `first_n`, `last_n`, `slice`, `align_starts`, `align_ends`, `peak_window`, `peak_asymmetric_window`.
- **Tip:** Always save your pipeline recipe before applying it—this makes it trivial to apply the exact same parameters to future batches or inspect them later in **Research Flow**.

### Screenshot

![Signal Processing workspace with active pipeline and live Before vs. After preview](images/06_signal_processing.png)

---

## 6. Model Design (`/nn-builder`) & Visual Workflow (`/workflow-builder`)

### What It Does
- **Neural Network Builder (`/nn-builder`):** Visual drag-and-drop Keras Functional API studio with real-time tensor shape inference, parameter counting, 4-way layout orientation (`LR`, `RL`, `TB`, `BT`), grid snapping, **Custom Layer Studio** (Python `keras.layers.Layer` subclasses), **Architecture Wizard**, and one-click Python code export.
- **Visual Workflow Builder (`/workflow-builder`):** General-purpose DAG pipeline editor connecting `data_source`, `shuffle_dataset`, preprocessing steps, model training/inference, feature extraction, clustering, PCA, and exports into a single executable graph.

### Step-by-Step Instructions

#### A. Building a 1D-CNN in NN Builder (`/nn-builder`)
1. Open **Modeling → NN Builder** (`/nn-builder`).
2. Add layers from the **Keras Layer Palette** (or start from **Architecture Wizard**) and wire them left-to-right:
   - `Input` (`shape = "64, 1"`, `name = "signal_input"`)
   - `Conv1D` (`filters = 16`, `kernel_size = 5`, `activation = "relu"`, `padding = "same"`)
   - `MaxPooling1D` (`pool_size = 2`)
   - `Conv1D` (`filters = 32`, `kernel_size = 3`, `activation = "relu"`, `padding = "same"`)
   - `GlobalAveragePooling1D`
   - `Dense` (`units = 16`, `activation = "relu"`, `name = "latent_embed"`) — *our dedicated bottleneck layer for downstream Feature Extraction!*
   - `Dropout` (`rate = 0.1`)
   - `Output` (`units = 3`, `activation = "softmax"`, `task = "classification"`)
3. *(Optional)* Open **Custom layers** to register a reusable Python `keras.layers.Layer` subclass (e.g., `SignalGainLayer`) with live syntax validation.
4. Click **Validate** to run tensor shape inference (`(?, 64, 1)` → `(?, 64, 16)` → `(?, 32, 16)` → … → `(?, 3)`) and confirm total parameter count (`2,192` params).
5. Click **Build & Save**, name the model `TransientCNN_1D`, and click **Python code** anytime to inspect or download standalone Keras Functional API code.

#### B. Building a Visual Workflow DAG (`/workflow-builder`)
1. Open **Modeling → Visual Workflow** (`/workflow-builder`).
2. Drag nodes from the palette (e.g., `Data Source` → `Subtract Median` → `Savitzky-Golay Filter` → `Normalize` → `K-Means Clustering`), connect typed ports, and configure node properties in the right-hand inspector.
3. Save the workflow (`Acoustic Discovery Pipeline`) or click **Execute** to run the DAG topologically with per-node timing and previews.

### Key Parameters & Tips
- **Autoencoders & IDEC:** NN Builder also supports 1D Convolutional/LSTM Autoencoders and the IDEC `ClusteringLayer` for unsupervised joint reconstruction + clustering training.
- **Multi-Channel Input Configuration:** Select a dataset context (or bind a dataset directly on the `Input` node) to expose **Dataset Channels** (`raw_all` for all `C` channels, plus individual `group:<name>` / `ch:<i>` entries) alongside **Derived Feature Channels** (`derivative_1`, `derivative_2`, `region_mask`, `envelope_rms`, `rolling_mean`, `rolling_std`, `fft_magnitude`). Per-channel derivations such as `group:a:derivative_1`, `ch:1:derivative_2`, and `raw_all:derivative_1` are supported across training, evaluation, feature extraction, workflows, and exported Python code. In the Architecture Wizard, choosing a multi-channel dataset automatically adds and selects `raw_all` and scales reconstruction output dimensions across all 1D templates (`conv_ae`, `dense_ae`, `cnn_classifier`, `bilstm`, `transformer_1d`, `idec_cnn`, `idec_dense`, `hybrid_cnn_tabular`, `lstm_ae`, `unet_1d`).
- **Bottleneck Naming:** Give your latent `Dense` layer an explicit, readable name (like `latent_embed` or `Latent_Embed_16`) so it is immediately recognizable during **Feature Extraction**.

### Screenshots

![Neural Network Builder displaying TransientCNN_1D with inferred tensor shapes and validation](images/07_nn_builder.png)

![Visual Workflow Builder showing a 5-node signal processing and clustering DAG](images/08_workflow_builder.png)

---

## 7. Model Training (`/training`) & Evaluation (`/model-evaluation`)

### What It Does
- **Training (`/training`):** Runs asynchronous background Keras training jobs with live loss/accuracy plots, live **Compute Device & Peak VRAM** telemetry, configurable **Final model weights** selection (`Restore best epoch weights` vs. `Keep final epoch weights`), standalone **Reset weights** (`POST /api/models/{model_id}/reset_weights`) and pre-training **Reset weights before training** (`reset_weights`) options, deterministic seeds, stratified splits, checkpoint resumption, layer freezing, and optional IDEC deep clustering mode.
- **Model Evaluation (`/model-evaluation`):** Inspects completed training runs, plots loss and metric curves, computes classification/regression validation metrics, and exports **Batch Predictions CSV** with original sample IDs and `export_only` metadata columns.

### Step-by-Step Instructions
1. Open **Modeling → Training** (`/training`).
2. Select model `TransientCNN_1D` and dataset `processed_waveforms` (optionally click **Reset weights** in the page header to re-initialize the model's saved weights and optimizer state from scratch via `POST /api/models/{model_id}/reset_weights` before configuring a fresh run).
3. Configure training hyperparameters:
   - `epochs = 18`, `batch_size = 16`, `optimizer = adam`, `learning_rate = 0.003`
   - `val_split = 0.20`, `shuffle = true`, `stratify = true`, `seed = 42`
   - *(Optional)* Enable **Early Stopping** (`patience = 5`), check **Reset weights before training** (`reset_weights`, mutually exclusive with **Resume Training**), or select external pre-split validation/test datasets (`raw_sensor_val` / `raw_sensor_test`).
   - Choose **Final model weights**: **`Restore best epoch weights (lowest val_loss / loss)`** (default, `restore_best_weights = true`) or **`Keep final epoch weights (end of training)`** (`restore_best_weights = false`).
4. Click **Start Training** and monitor real-time epoch progress, loss, validation accuracy, and the live **Compute Device / Peak VRAM** badge (showing verified GPU model name + `Peak VRAM … MB` or `CPU`) until status shows **Completed**.
5. Open **Analysis → Evaluation** (`/model-evaluation`), select `TransientCNN_1D`, and review the loss/accuracy curves, saved weights epoch (`weight_selection` / `#epoch`), compute device summary, and run metrics.
6. In the **Batch Prediction** panel, select `processed_waveforms`, check any `export_only` columns (`source`) you want included, and download the prediction CSV.

### Key Parameters & Tips
- **Reproducibility:** Set an explicit `seed` (e.g., `42`) and enable `stratify` for imbalanced datasets.
- **Saved Weight Continuity vs. Fresh Reset (`reset_weights`):** Clicking **Start Training** continues from the model's currently saved weights by default; check **Reset weights before training** (`reset_weights`) in Training Configuration or click **Reset weights** in the page header beforehand when you want to train from freshly initialized weights.
- **Final Model Weights (`restore_best_weights`):** Works independently of **Early Stopping** across both standard Keras training and **IDEC** deep clustering training—so you can run all `N` epochs with Early Stopping disabled while still automatically restoring the best epoch's weights, or disable weight restoration to inspect the exact final-epoch state.
- **Compute Device & Peak VRAM Telemetry:** Every training run records `execution_device`, `gpu_used`, `gpu_device_name`, and `gpu_memory_mb` (`current_mb` and `peak_mb`), persisting device provenance into SQLite history and downstream Experiment Records.
- **Transfer Learning / Fine-Tuning:** Use **Resume Training** from checkpoints or freeze specific layers before fine-tuning on a new domain.
- **IDEC Mode:** When training an autoencoder with a `ClusteringLayer`, toggle **IDEC Mode** to configure `n_clusters`, `pretrain_epochs`, KL-divergence weight `gamma`, and target distribution `update_interval`. Multi-channel `(N, L, C)` reconstruction targets are aligned automatically.
- **Input Compatibility Strip:** Below the **Training dataset** selector, SignalML compares the selected model's expected `(seq_len, channels, channel_list)` against the dataset's `(seq_len, raw_channels, channel_names)` and warns if a multi-channel dataset is paired with a 1-channel model or if expanded channel counts conflict.

### Screenshots

![Asynchronous Model Training screen with hyperparameters and live metrics](images/09_training.png)

![Model Evaluation screen showing training/validation loss and metric curves](images/10_model_evaluation.png)

---

## 8. Intermediate Feature Extraction (`/feature-extraction`)

### What It Does
Passes any dataset through a trained Keras model and extracts the activation matrix from any intermediate layer (`keras.Model(inputs=model.inputs, outputs=target_layer.output)`), preserving sample IDs, ground-truth labels, and dataset lineage.

### Step-by-Step Instructions
1. Open **Data → Feature Extraction** (`/feature-extraction`).
2. Select model `TransientCNN_1D` — SignalML automatically defaults to the dataset it was most recently trained on (`processed_waveforms`).
3. Choose the target intermediate layer (`Latent_Embed_16`, output dimension 16) from the **Target Layer** selector.
4. Click **Extract Features**. Once complete, the new feature set appears in the **Saved Feature Sets** table (`180 × 16`).
5. Optionally click **Save as Dataset** (e.g., `latent_embed_features`) to use the embeddings in downstream tabular models, or click **Export CSV** to download the feature matrix with sample IDs.

### Key Parameters & Tips
- **Why Extract Latent Features?** Raw 64-point waveforms can be sensitive to slight time shifts; the 16-D `Latent_Embed_16` representation learned by `TransientCNN_1D` compresses waveform morphology into a clean, noise-resistant space ideal for clustering and sub-population discovery.
- **Lineage Preservation:** Feature sets retain a direct lineage link back through `processed_waveforms` to `raw_sensor_waveforms`, enabling 1:1 raw waveform inspection in the next step.

### Screenshot

![Intermediate Layer Feature Extraction screen showing model layers and saved feature sets](images/11_feature_extraction.png)

---

## 9. Clustering, Projection & Hierarchical Sub-Clustering (`/clustering`)

### What It Does
Performs unsupervised clustering (`K-Means`, `DBSCAN`, `HDBSCAN`, `OPTICS`, or deep `IDEC`) on datasets or extracted features, projects results into interactive 2D/3D space (`PCA`, `t-SNE`, `UMAP`), supports **Hierarchical Sub-Clustering & Merge**, and includes the **Cluster Waveform Inspector** with **Active ↔ Root Raw Signal** switching and **Export Raw + Labels**.

### Step-by-Step Instructions
1. **Run Base Clustering:**
   - Open **Analysis → Clustering & Projection** (`/clustering`).
   - Set **Source Type** to `Feature Set`, select `Latent_Embed_16`, choose `K-Means` with `n_clusters = 3`, `standardize = true`, `reduction_method = PCA`, and click **Run Clustering**.
   - Review the **Clustering quality metrics** panel and explore the interactive 3D/2D projection canvas:
     - **Primary:** **Silhouette Score** (with optional noise `-1` exclusion toggle).
     - **Density-based** *(primary focus for `DBSCAN`, `HDBSCAN`, `OPTICS`)*: **DBCV** (`[-1, 1]`, higher is better; log-space core distance + MST density validity for high-D waveforms), **CDbw** (`[0, ∞)`, higher is better; multi-representative compactness × cohesion × separation), **S_Dbw** (`[0, ∞)`, lower is better; scattering + inter-cluster density), and **Noise ratio** (`[0, 1]`, lower is better).
     - **Partition / K-Means** *(primary focus for `K-Means`, `IDEC`; computed universally on non-noise points for all algorithms)*: **Davies-Bouldin** (lower is better), **Calinski-Harabasz** (higher is better), **Dunn** (higher is better), **Xie-Beni** (lower is better), **PBM** (higher is better), and **Inertia / WCSS** with **mean intra-cluster distance** (`mean d`, lower is better).
     - **External (ground truth, shown when labels are available):** **ARI** and **NMI**.
     - For older saved runs created before these metrics were added, click **Recompute metrics** inside the metrics panel to refresh the loaded run, or **Backfill legacy metrics** in **Saved Clustering Runs** to populate missing metrics across the project without altering cluster assignments or projections.
2. **Reproject (Optional):**
   - Use the **Reproject** controls to switch the same clustering between **PCA**, **t-SNE** (`perplexity`, `max_iter`), and **UMAP** (`n_neighbors`, `min_dist`) without altering cluster assignments.
3. **Hierarchical Sub-Clustering & Merge:**
   - Open **Sub-Clustering Studio**, select the heterogeneous cluster containing sub-populations (e.g., `Cluster 0`), choose `K-Means` with `n_clusters = 2`, name it `DoublePeak Sub-Types`, and click **Run Sub-Clustering**.
   - Click **Merge Sub-Clusters** to fold the child sub-clusters (`Cluster 0.0`, `Cluster 0.1`) back into the parent clustering (`Cluster 1`, `Cluster 2`), producing a unified 4-cluster solution with hierarchical path labels.
4. **Cluster Waveform Inspector:**
   - Scroll to **Cluster Waveform Inspector (Group Overlay)** and click **Select All** to compare all clusters simultaneously.
   - Toggle **Per-Cluster (Overlay)** vs. **Combined (Pooled Mean)**, switch live **View: `Overlay` / `Grid`** (with configurable columns, **Shared Y-Axis**, and 1-click **Academic Grid Export**), choose any combination of **Pulse Shape** statistics (**Mean** solid, **Median** dashed, **Mode** dotted — point-wise histogram peak mode), and enable **Show ±1σ Std Dev Envelope** and **Show Faded Individual Signals**.
   - Switch the **Signal** dropdown from `Active Source` (`processed_waveforms`, Z-scored) to **`Root Raw: raw_sensor_waveforms`** to inspect true physical amplitudes and baseline offsets of each discovered cluster!
   - Enable **Smooth: Savitzky-Golay** (`Win = 11`, `Order = 3`, optional **Raw Ghost**) for clean visual inspection, apply **Filters** on `source` or `label` if needed, click **Export Pulse CSV** (exports the active Mean/Median/Mode curves), or click **Export Raw + Labels** to download 1:1 aligned raw signals with cluster assignments.
   - Click **Academic Save** on the waveform chart to export publication-ready **300/600 DPI PNG, Vector SVG, or print-ready PDF** in either **Overlay (Single Plot)** or **Grid (Subplots)** layout (configurable columns `Auto / 1 / 2 / 3 / 4`, **Shared Y-Axis**, and **`(a), (b), ...` panel labels**).

### Key Parameters & Tips
- **Overlay vs. Pooled Mean:** Use **Overlay** to compare morphologies across clusters; use **Pooled Mean** when combining multiple sub-clusters into one aggregate envelope.
- **Active ↔ Root Raw Signal Toggle:** Even though clustering ran on 16-D neural latent features derived from Z-scored signals, SignalML resolves sample IDs through the full lineage chain so you can inspect the exact original raw waveforms for every cluster.

### Screenshots

![Clustering & Projection overview showing metrics and interactive PCA scatter plot](images/12_clustering_projection.png)

![Hierarchical Sub-Clustering Studio and Merge panel](images/13_clustering_subclustering.png)

![Cluster Waveform Inspector comparing all 4 merged clusters on Root Raw signals with Savitzky-Golay smoothing](images/14_clustering_waveforms.png)

---

## 10. Pivot Table & Dynamic Custom Chart Studio (`/cluster-analysis`)

### What It Does
**Pivot & Charts** joins cluster assignments, hierarchical cluster paths, PCA/t-SNE/UMAP coordinates, ground-truth labels, `export_only` metadata (`source`), **Active Signal Summary Stats (`sig_*`)**, and **Root Raw Signal Summary Stats (`raw_sig_*`)** into a single sample-ID-aligned analytical workspace with unlimited custom charts and publication-ready **Academic Save**.

### Step-by-Step Instructions
1. Open **Analysis → Pivot & Charts** (`/cluster-analysis`) and select your merged clustering run.
2. **Interactive Multi-Column Pivot Table:**
   - Add one or more **Row** grouping columns (e.g., `Cluster Label`, `Cluster Path`) and an optional **Column** grouping (`label` or `source`).
   - Select an aggregation (`Count`, `Mean`, `Median`, `Min`, `Max`, `Sum`), apply **Include/Exclude Filter Chips**, and click column headers for multi-column sorting.
   - Click **Copy LaTeX Table** for direct manuscript pasting or **Export CSV** for spreadsheets.
3. **Dynamic Custom Chart Studio:**
   - Click **`+ Mean±SD Chart`** to add a **Mean ± Std Error Bar** card. Change **Vertical Axis (Y)** to **`Raw Signal Peak |x|`** (`raw_sig_peak_abs`)—or any other `raw_sig_*` metric (`raw_sig_mean`, `raw_sig_std`, `raw_sig_min`, `raw_sig_max`, `raw_sig_rms`)—to compare true physical amplitudes across clusters even when clustering was performed on Z-scored latent features.
   - Click **`+ 2D Heatmap`** to add a **2D Cross-Tab Heatmap**, set **Horizontal Axis (X)** to `Cluster Label`, clear the default row tag, and add `source` (`LabA`, `LabB`, `FieldC`) to **Y-Axis Categories** to visualize cluster composition by acquisition site.
4. **Academic Figure Export (`Academic Save`):**
   - Click **Academic Save** on any chart card to open the **Academic Figure Export** modal.
   - Choose output format: **High-Res PNG** (`300 DPI` or `600 DPI` with embedded `pHYs` DPI metadata), **Vector SVG** (standalone XML for LaTeX/Illustrator/Inkscape), or **PDF (print-ready vector)**.
   - Pick a journal preset (e.g., `IEEE Single Column (3.5 × 2.6 in)`), font family (`Serif (Times)` / `Sans-Serif`), and colorblind-safe palette (`Okabe-Ito`), verify the live white-background preview, and click **Download**.

### Key Parameters & Tips
- **Active (`sig_*`) vs. Root Raw (`raw_sig_*`) Summary Stats:** Because `processed_waveforms` is Z-scored (`sig_mean ≈ 0`, `sig_rms ≈ 1`), comparing `sig_rms` across clusters produces flat bars. Switching to `raw_sig_peak_abs` or `raw_sig_rms` immediately reveals the true physical amplitude differences stored in `raw_sensor_waveforms`!
- **100% Offline Export:** All SVG serialization, PNG rasterization (with `pHYs` DPI header), and PDF print layout run locally inside the browser with zero external server calls.

### Screenshots

![Multi-column Pivot Table with summary chart and LaTeX/CSV export controls](images/15_cluster_analysis_pivot.png)

![Dynamic Custom Chart Studio showing Mean ± SD Error Bar on Raw Signal Peak |x| and Cluster × Source 2D Heatmap](images/16_cluster_analysis_custom_charts.png)

![Academic Figure Export modal with live IEEE Single Column Okabe-Ito SVG preview and 300/600 DPI controls](images/17_academic_export_modal.png)

---

## 11. Research Flow & Signal Lineage (`/research-flow`)

### What It Does
**Research Flow & Signal Lineage** visualizes the entire project provenance as an interactive multi-stage SVG DAG with **rectangular orthogonal edges** across both Overview and Isolated modes (Stage 0 Raw File → Stage 1 Raw Dataset → Stage 2 Processing/Split/Balance/Shuffle → Stage 3 Model Architecture → Stage 4 Model Training → Stage 5 Feature Extraction → Stage 6 Clustering → Stage 7+ Sub-Cluster/Merge), displays full layer-by-layer **Model Architecture** tables, generates reproducible **Academic Methods (Markdown / PDF / JSON)** reports, builds a comprehensive task-aware **14-Section ML Experiment Record (UI / Markdown / JSON / PDF)** with interactive cluster signal waveform controls and selectable **EN / TR** language support, and exports **1:1 Aligned Raw Signals + Cluster Labels (CSV/NPZ)**.

### Step-by-Step Instructions
1. Open **Analysis → Research Flow & Lineage** (`/research-flow`).
2. Inspect the **Project Overview (Full DAG)** showing every dataset, model architecture, training run, feature set, and clustering run in `Acoustic Transient Study`, routed with clean **rectangular orthogonal edges**.
3. **Single-Click vs. Double-Click Node Navigation:**
   - **Single-click any node** on the DAG canvas to highlight its upstream lineage path and inspect its step-by-step **Parameters & Metrics** (including the layer-by-layer **Model Architecture** table) in the right-hand side panel while keeping your current view mode.
   - **Double-click any node** on the DAG canvas (or select an entity and click **Isolated Experiment Lineage**) to isolate the DAG strictly to that node's upstream provenance with the double-clicked node as the final target step, rendered with the same rectangular orthogonal edges. Click **Export SVG** / **Export PNG (2x)** anytime to save the provenance diagram.
4. Switch to the **Computational Methods & Provenance** tab to choose **EN / TR**, preview, copy, or download a structured Methods & Provenance report (including vector Lineage DAG in `.pdf`) detailing every preprocessing step, neural architecture layer table, training seed, and clustering metric.
5. Switch to the **ML Experiment Record** tab to inspect all **14 academic reproducibility sections** (*1. Experiment Identification, 2. Executive Summary, 3. Dataset Reference, 4. Preprocessing Configuration, 5. Model Architecture, 6. Training Configuration, 7. Training History, 8. Feature Extraction, 9. Dimensionality Reduction, 10. Clustering / Prediction / Analysis, 11. Evaluation, 12. Execution Environment, 13. Artifacts & Reproducibility, 14. Limitations & Notes*) in structured Academic Report or Raw Markdown view, and toggle **EN / TR**.
6. **Cluster Signal Waveform Controls & Matching PDF Export (Section 10):**
   - For clustering experiments, configure the interactive **Cluster Signal Waveforms** figure directly inside Section 10: toggle **Overlay / Grid** layout, choose the grid column count (`1..12`), toggle **Shared Y**, multi-select **Mean / Median / Mode** pulse shape statistics, and toggle the **`±1σ`** standard deviation band.
   - Cluster waveform curves use **all-solid cluster lines** and include the **Noise (`-1`) cluster** alongside regular clusters so density-based outlier morphologies (`DBSCAN`, `HDBSCAN`, `OPTICS`) are preserved in both the UI and exported reports.
   - Click **Download .pdf** (or `.md` / `.json`)—PDF generation automatically honors your active waveform controls (`waveform_layout`, `waveform_grid_cols`, `waveform_shared_y`, `waveform_stats`, `waveform_show_std`) alongside the embedded vector Lineage DAG and Training History curves.
7. Switch to **Raw Signal Trace & Export** to verify 1:1 alignment statistics (matched count, synthetic count, unmatched count) and export **Raw Signal + Cluster Labels** as **CSV** or compressed **NPZ**.

### Key Parameters & Tips
- **Deep Links:** Both **Clustering** and **Pivot & Charts** include a **Research Flow** button that jumps directly to `/research-flow` with that specific clustering pre-selected.
- **Manuscript Readiness:** Both the **Academic Methods** and **14-Section ML Experiment Record** exports include exact checksums (SHA-256), layer-by-layer model architecture tables, split indices summaries, epoch-by-epoch training history and weight restoration epoch, PCA explained variance, noise-inclusive cluster signal profiles, metric computation methods, and verified execution environment specs (Python, TensorFlow/Keras, scikit-learn, verified GPU op-placement & peak VRAM, CUDA/cuDNN, hardware) ready for papers and lab notebooks.

### Screenshots

![Research Flow interactive 7-stage SVG Provenance DAG with highlighted experiment lineage and inspector](images/18_research_flow_dag.png)

![Academic Methods Markdown/JSON preview and export controls in Research Flow](images/19_research_flow_methods_raw.png)

---

## 12. Exports (`/exports`) & MCP Server Overview

### What It Does
**Exports** is the centralized hub for downloading trained `.keras` model weights, model architecture JSON, executable Python Functional API scripts, exported signal CSV/NPY/NPZ matrices, feature CSVs, and raw-signal + cluster-label bundles—as well as importing external `.keras` / `.json` models back into a project.

### Step-by-Step Instructions
1. Open **Workspace → Exports** (`/exports`).
2. Under **Models**, download `.keras` weights, architecture JSON, or standalone Python code for `TransientCNN_1D`—or use **Import Model** to load a model saved from another project.
3. Under **Generated Export Files**, download or clean up exported CSV/NPZ artifacts produced by Signal Processing, Feature Extraction, Batch Prediction, and Research Flow.

### Brief MCP Server Summary
SignalML ships with an in-process **Model Context Protocol (MCP)** server so AI assistants and automation clients can drive the entire platform (datasets, signal pipelines, NN Builder models, training, feature extraction, clustering, pivot tables, lineage, and workflows) programmatically:
- **Streamable HTTP:** Mounted automatically at `http://localhost:8080/mcp` whenever SignalML is running.
- **Standalone `stdio`:** Launch via `./run_mcp.sh --transport stdio` (add `--read-only` or set `SIGNALML_MCP_READ_ONLY=true` for safe read-only exploration).
- For full client configuration examples, environment variables, and the complete tool/resource catalog, see **[docs/MCP_SERVER.md](MCP_SERVER.md)**.

### Screenshot

![Exports hub listing model artifacts and downloadable CSV/NPZ files](images/20_exports.png)

---

## 13. Troubleshooting & Best Practices

### How Synthetic (Balanced) Rows Are Handled During Raw Signal Mapping
When you balance a dataset using `oversample`, `signal_jitter`, or `smote` in **Data Manager**, SignalML records `source_row_indices` and an explicit boolean `is_synthetic` mask (and tags synthetic sample IDs with `__syn` / `_syn_`).
- During **Root Raw Signal** lookup—whether in **Cluster Waveform Inspector**, **`raw_sig_*` Summary Stats**, or **Research Flow Raw Signal Export**—SignalML **never silently mismatches a synthetic waveform to an unrelated raw signal**.
- Synthetic rows are explicitly excluded from 1:1 root raw signal matching and reported transparently via `synthetic_count` in the alignment summary.
- **Best Practice:** Use balanced datasets (`signal_jitter` / `smote`) for **training** supervised classifiers, but run final **Feature Extraction**, **Clustering**, and **Root Raw Signal** analysis on the original (unbalanced) or processed full dataset so every single sample maintains strict 1:1 provenance to its physical raw waveform.

### 100% Offline Usage
- SignalML bundles **LiteGraph**, **Highcharts**, **PapaParse**, and **Lucide SVG icons** locally under `backend/app/static/vendor/`.
- **Academic Save** (300/600 DPI PNG, vector SVG, and print-ready PDF) runs completely client-side in your browser—no internet connection or external export server is ever contacted.

### Reproducibility & Data Hygiene Checklist
- **Always set a fixed `seed`** (e.g., `42`) for Data Splitting, Balancing, Training, and Clustering/UMAP/t-SNE.
- **Split before balancing** so jittered or SMOTE-interpolated samples never leak into validation/test splits.
- **Keep raw amplitudes untouched in Data Manager**; apply baseline removal, Savitzky-Golay filtering, and Z-score/MinMax scaling in **Signal Processing** and save the pipeline recipe.
- **Tag metadata as `export_only`** (e.g., `source`, `subject_id`, `device_id`) so it never leaks into model weights while remaining available for **Cluster Waveform Filters**, **Pivot Tables**, **2D Heatmaps**, and **Raw Exports**.
- **Archive the Academic Methods report** from `/research-flow` alongside your exported figures so every parameter and metric is permanently documented.
