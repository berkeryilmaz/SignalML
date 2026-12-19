// General Purpose Workflow Visual Node Editor (LiteGraph integration for full DAG workflows)

class WorkflowEditor {
    constructor(canvasId) {
        this.canvasId = canvasId;
        this.graph = new LGraph();
        this.canvas = null;
        this.selectedNode = null;
        this.currentWorkflowId = null;
        this.datasets = [];
        this.models = [];
        this.savedWorkflows = [];
        this.savedPipelines = [];
        this.layersCache = {};
        this.lastRunResults = {};
        this.init();
    }

    getProjectId() {
        return (
            (window.SignalML && typeof window.SignalML.getProjectId === "function"
                ? window.SignalML.getProjectId()
                : window.SignalML && window.SignalML.currentProjectId) ||
            (typeof SignalML !== "undefined" &&
                (typeof SignalML.getProjectId === "function" ? SignalML.getProjectId() : SignalML.currentProjectId)) ||
            localStorage.getItem("signalml_active_project") ||
            "default-project"
        );
    }

    _esc(val) {
        return String(val ?? "")
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#39;");
    }

    init() {
        const canvasElement = document.getElementById(this.canvasId);
        if (!canvasElement) return;

        canvasElement.width = canvasElement.parentElement.clientWidth;
        canvasElement.height = canvasElement.parentElement.clientHeight;

        this.canvas = new LGraphCanvas(canvasElement, this.graph);
        if (window.SignalML && typeof window.SignalML.applyGraphTheme === "function") {
            window.SignalML.applyGraphTheme(this.canvas);
        }

        this.patchLiteGraphCompatibility();
        this.registerWorkflowNodes();
        this.setupDefaultGraph();
        if (window.SignalML && typeof window.SignalML.applyGraphTheme === "function") {
            window.SignalML.applyGraphTheme(this.canvas);
        }
        window.addEventListener("signalml:themechange", () => {
            if (window.SignalML && typeof window.SignalML.applyGraphTheme === "function") {
                window.SignalML.applyGraphTheme(this.canvas);
            }
        });
        this.setupEventHandlers();
        this.graph.start();
        this.loadProjectMetadata();
    }

    patchLiteGraphCompatibility() {
        if (typeof LiteGraph === "undefined") return;
        const arrayTypes = new Set(["Signal", "Numeric Array", "Feature Matrix", "PCA Coordinates"]);
        LiteGraph.isValidConnection = function (sourceType, targetType) {
            if (!sourceType || !targetType) return true;
            if (sourceType === "Any" || targetType === "Any") return true;
            if (sourceType === targetType) return true;
            if (arrayTypes.has(sourceType) && arrayTypes.has(targetType)) {
                return targetType === "Feature Matrix" || targetType === "Numeric Array" || targetType === "Signal";
            }
            if (sourceType === "Cluster Results" && targetType === "Label Array") return true;
            return false;
        };
    }

    registerWorkflowNodes() {
        if (typeof LiteGraph !== "undefined" && typeof LiteGraph.clearRegisteredTypes === "function") {
            LiteGraph.clearRegisteredTypes();
        }

        const editor = this;
        const registerWfNode = (type, title, inputs, outputs, properties, category = "Signal Preprocessing") => {
            function WfNode() {
                for (let inp of inputs) {
                    this.addInput(inp.name, inp.type || "Any");
                }
                for (let out of outputs) {
                    this.addOutput(out.name, out.type || "Any");
                }
                this.properties = { ...properties };
                this.title = title;
                const rows = Math.max(inputs.length, outputs.length);
                this.size = [215, Math.max(76, 56 + rows * 20)];
            }
            WfNode.prototype.onDrawForeground = function (ctx) {
                const res = editor.lastRunResults[String(this.id)];
                if (!res || (this.flags && this.flags.collapsed)) return;
                const isOk = res.status === "success";
                const label = isOk ? `OK ${res.duration_ms ?? 0}ms` : "ERR";
                ctx.save();
                ctx.font = "bold 10px sans-serif";
                const padX = 6;
                const w = ctx.measureText(label).width + padX * 2;
                const x = this.size[0] - w - 6;
                const y = this.size[1] - 20;
                ctx.fillStyle = isOk ? "rgba(16, 185, 129, 0.9)" : "rgba(239, 68, 68, 0.92)";
                ctx.beginPath();
                if (typeof ctx.roundRect === "function") {
                    ctx.roundRect(x, y, w, 15, 4);
                } else {
                    ctx.rect(x, y, w, 15);
                }
                ctx.fill();
                ctx.fillStyle = "#ffffff";
                ctx.textAlign = "left";
                ctx.textBaseline = "middle";
                ctx.fillText(label, x + padX, y + 8);
                ctx.restore();
            };
            WfNode.title = title;
            LiteGraph.registerNodeType(type, WfNode);
            WfNode.type = type;
            WfNode.category = category;
            WfNode.skip_list = false;
        };

        // 1. Data & I/O
        registerWfNode("data_source", "Data Source", [], [{ name: "dataset", type: "Dataset" }], { dataset_id: "" }, "Data & I/O");
        registerWfNode(
            "csv_parser",
            "CSV / TXT Parser",
            [{ name: "raw_data", type: "Dataset" }],
            [{ name: "signals", type: "Signal" }, { name: "labels", type: "Label Array" }],
            { delimiter: ",", has_header: false },
            "Data & I/O"
        );
        registerWfNode(
            "train_test_split",
            "Train / Test Split",
            [{ name: "signals", type: "Signal" }, { name: "labels", type: "Label Array" }],
            [
                { name: "train_signals", type: "Signal" },
                { name: "train_labels", type: "Label Array" },
                { name: "test_signals", type: "Signal" },
                { name: "test_labels", type: "Label Array" }
            ],
            { test_size: 0.2, random_state: 42, shuffle: true, stratify: false },
            "Data & I/O"
        );
        registerWfNode(
            "balance_classes",
            "Balance Classes",
            [{ name: "signals", type: "Signal" }, { name: "labels", type: "Label Array" }],
            [{ name: "signals", type: "Signal" }, { name: "labels", type: "Label Array" }],
            {
                balance_columns: "",
                strategy: "undersample",
                target_count: 0,
                random_state: 42,
                noise_std: 0.01,
                k_neighbors: 5,
                shuffle: true
            },
            "Data & I/O"
        );
        registerWfNode(
            "shuffle_dataset",
            "Shuffle Dataset",
            [{ name: "signals", type: "Signal" }, { name: "labels", type: "Label Array" }],
            [{ name: "signals", type: "Signal" }, { name: "labels", type: "Label Array" }],
            {
                n_shuffles: 1,
                seed: 42,
                mode: "full",
                block_size: 10,
                shuffle_within_blocks: false,
                shuffle_group_order: false,
                preserve_head: 0,
                preserve_tail: 0,
                avoid_identity: false
            },
            "Data & I/O"
        );

        // 2. Preprocessing
        registerWfNode("fixed_length", "To Fixed Length", [{ name: "signals", type: "Signal" }], [{ name: "signals", type: "Signal" }], { target_length: 512, pad_mode: "constant", truncate_pos: "end" }, "Signal Preprocessing");
        registerWfNode("signal_truncate", "Signal Truncate", [{ name: "signals", type: "Signal" }], [{ name: "signals", type: "Signal" }], { target_length: 512, position: "end" }, "Signal Preprocessing");
        registerWfNode("signal_pad", "Signal Pad", [{ name: "signals", type: "Signal" }], [{ name: "signals", type: "Signal" }], { target_length: 1024, mode: "constant", constant_value: 0.0 }, "Signal Preprocessing");
        registerWfNode("first_n", "Select First N", [{ name: "signals", type: "Signal" }], [{ name: "signals", type: "Signal" }], { n: 256 }, "Signal Preprocessing");
        registerWfNode("last_n", "Select Last N", [{ name: "signals", type: "Signal" }], [{ name: "signals", type: "Signal" }], { n: 256 }, "Signal Preprocessing");
        registerWfNode("slice", "Slice Signals", [{ name: "signals", type: "Signal" }], [{ name: "signals", type: "Signal" }], { start: 0, stop: "", stride: 1 }, "Signal Preprocessing");
        registerWfNode("peak_window", "Peak Window", [{ name: "signals", type: "Signal" }], [{ name: "signals", type: "Signal" }], { left_m: 100, right_k: 200, mode: "max_abs" }, "Signal Preprocessing");
        registerWfNode("align_starts", "Align Signal Onsets", [{ name: "signals", type: "Signal" }], [{ name: "signals", type: "Signal" }], { threshold_ratio: 0.1 }, "Signal Preprocessing");
        registerWfNode("align_ends", "Align Signal Offsets", [{ name: "signals", type: "Signal" }], [{ name: "signals", type: "Signal" }], { threshold_ratio: 0.1 }, "Signal Preprocessing");
        registerWfNode("reverse_signals", "Reverse Filter", [{ name: "signals", type: "Signal" }], [{ name: "signals", type: "Signal" }], { mode: "polarity" }, "Signal Preprocessing");
        registerWfNode("transpose", "Transpose Matrix", [{ name: "signals", type: "Signal" }], [{ name: "signals", type: "Signal" }], {}, "Signal Preprocessing");
        registerWfNode("subtract_first_n_median", "First N Median Baseline", [{ name: "signals", type: "Signal" }], [{ name: "signals", type: "Signal" }], { n: 50, per_signal: true }, "Signal Preprocessing");
        registerWfNode("subtract_first_n_mean", "First N Mean Baseline", [{ name: "signals", type: "Signal" }], [{ name: "signals", type: "Signal" }], { n: 50, per_signal: true }, "Signal Preprocessing");
        registerWfNode("subtract_last_n_median", "Last N Tail Baseline", [{ name: "signals", type: "Signal" }], [{ name: "signals", type: "Signal" }], { n: 50, stat: "median", per_signal: true }, "Signal Preprocessing");
        registerWfNode("subtract_mean", "Mean (DC) Baseline", [{ name: "signals", type: "Signal" }], [{ name: "signals", type: "Signal" }], { per_signal: true }, "Signal Preprocessing");
        registerWfNode("subtract_median", "Median Baseline", [{ name: "signals", type: "Signal" }], [{ name: "signals", type: "Signal" }], { per_signal: true }, "Signal Preprocessing");
        registerWfNode("subtract_mode", "Mode Baseline", [{ name: "signals", type: "Signal" }], [{ name: "signals", type: "Signal" }], { bins: 100, per_signal: true }, "Signal Preprocessing");
        registerWfNode("subtract_gaussian_peak", "Gaussian Peak Baseline", [{ name: "signals", type: "Signal" }], [{ name: "signals", type: "Signal" }], { bins: 100, fit_window_bins: 5, per_signal: true }, "Signal Preprocessing");
        registerWfNode("subtract_linear_baseline", "Linear Baseline Detrend", [{ name: "signals", type: "Signal" }], [{ name: "signals", type: "Signal" }], { mode: "edge", n_edge: 50, stat: "median" }, "Signal Preprocessing");
        registerWfNode("subtract_polynomial_baseline", "Polynomial Baseline", [{ name: "signals", type: "Signal" }], [{ name: "signals", type: "Signal" }], { degree: 2, exclude_peak_sigma: 2.0 }, "Signal Preprocessing");
        registerWfNode("subtract_rolling_baseline", "Rolling Baseline", [{ name: "signals", type: "Signal" }], [{ name: "signals", type: "Signal" }], { window_size: 101, method: "median" }, "Signal Preprocessing");
        registerWfNode("savgol_filter", "Savitzky-Golay Filter", [{ name: "signals", type: "Signal" }], [{ name: "signals", type: "Signal" }], { window_length: 11, polyorder: 3, deriv: 0, mode: "interp" }, "Signal Preprocessing");
        registerWfNode("moving_average", "Moving Average Filter", [{ name: "signals", type: "Signal" }], [{ name: "signals", type: "Signal" }], { window_size: 11, mode: "nearest" }, "Signal Preprocessing");
        registerWfNode("moving_median", "Moving Median Filter", [{ name: "signals", type: "Signal" }], [{ name: "signals", type: "Signal" }], { window_size: 11, mode: "nearest" }, "Signal Preprocessing");
        registerWfNode("gaussian_filter", "Gaussian Filter", [{ name: "signals", type: "Signal" }], [{ name: "signals", type: "Signal" }], { sigma: 2.0, truncate: 4.0, mode: "nearest" }, "Signal Preprocessing");
        registerWfNode("round_precision", "Precision / Rounding", [{ name: "signals", type: "Signal" }], [{ name: "signals", type: "Signal" }], { decimals: 4, mode: "round" }, "Signal Preprocessing");
        registerWfNode("handle_missing", "Missing Value Handler", [{ name: "signals", type: "Signal" }], [{ name: "signals", type: "Signal" }], { strategy: "interpolate", fill_value: 0.0 }, "Signal Preprocessing");
        registerWfNode("saved_pipeline", "Load Processing Pipeline", [{ name: "signals", type: "Signal" }], [{ name: "signals", type: "Signal" }], { pipeline_id: "" }, "Signal Preprocessing");
        registerWfNode("scale_min", "Min Scaler", [{ name: "signals", type: "Signal" }], [{ name: "signals", type: "Signal" }], { mode: "divide_abs_min", scope: "row" }, "Signal Preprocessing");
        registerWfNode("scale_max", "Max Scaler", [{ name: "signals", type: "Signal" }], [{ name: "signals", type: "Signal" }], { mode: "divide_max", scope: "row" }, "Signal Preprocessing");
        registerWfNode("normalize_l1", "L1 Normalization", [{ name: "signals", type: "Signal" }], [{ name: "signals", type: "Signal" }], { scope: "row" }, "Signal Preprocessing");
        registerWfNode("normalize_l2", "L2 Normalization", [{ name: "signals", type: "Signal" }], [{ name: "signals", type: "Signal" }], { scope: "row" }, "Signal Preprocessing");
        registerWfNode("normalize", "Normalize", [{ name: "signals", type: "Signal" }], [{ name: "signals", type: "Signal" }], { method: "zscore", scope: "row", per_signal: true }, "Signal Preprocessing");

        // 3. Model & Inference
        registerWfNode("nn_model", "Load Saved Model", [], [{ name: "model", type: "Model" }], { model_id: "" }, "Model & Inference");
        registerWfNode(
            "model_train",
            "Train Model",
            [{ name: "signals", type: "Signal" }, { name: "labels", type: "Label Array" }, { name: "model", type: "Model" }],
            [{ name: "trained_model", type: "Model" }, { name: "metrics", type: "Any" }],
            {
                architecture: "autoencoder_1d",
                model_id: "",
                model_name: "",
                epochs: 10,
                batch_size: 32,
                learning_rate: 0.001,
                validation_split: 0.2,
                test_split: 0.0,
                random_state: 42,
                shuffle: true,
                stratify: false,
                latent_dim: 16,
                optimizer: "adam"
            },
            "Model & Inference"
        );
        registerWfNode(
            "model_predict",
            "Model Predict / Encode",
            [{ name: "model", type: "Model" }, { name: "signals", type: "Signal" }],
            [{ name: "predictions", type: "Feature Matrix" }],
            { model_id: "", batch_size: 64 },
            "Model & Inference"
        );
        registerWfNode(
            "model_evaluate",
            "Model Evaluate",
            [{ name: "model", type: "Model" }, { name: "signals", type: "Signal" }, { name: "labels", type: "Label Array" }],
            [{ name: "metrics", type: "Any" }, { name: "predictions", type: "Feature Matrix" }],
            { model_id: "", task: "auto", batch_size: 64 },
            "Model & Inference"
        );
        registerWfNode(
            "feature_extractor",
            "Feature Extractor",
            [{ name: "model", type: "Model" }, { name: "signals", type: "Signal" }],
            [{ name: "features", type: "Feature Matrix" }],
            { model_id: "", layer_name: "", batch_size: 32, save_features: true },
            "Model & Inference"
        );

        // 4. Clustering & PCA
        registerWfNode("clustering_kmeans", "K-Means Clustering", [{ name: "features", type: "Feature Matrix" }], [{ name: "cluster_results", type: "Cluster Results" }], { n_clusters: 3, standardize: true, random_state: 42, save_run: true }, "Clustering & PCA");
        registerWfNode("clustering_dbscan", "DBSCAN Clustering", [{ name: "features", type: "Feature Matrix" }], [{ name: "cluster_results", type: "Cluster Results" }], { eps: 0.5, min_samples: 5, standardize: true, save_run: true }, "Clustering & PCA");
        registerWfNode("clustering_hdbscan", "HDBSCAN Clustering", [{ name: "features", type: "Feature Matrix" }], [{ name: "cluster_results", type: "Cluster Results" }], { min_cluster_size: 5, min_samples: 5, cluster_selection_epsilon: 0.0, cluster_selection_method: "eom", standardize: true, save_run: true }, "Clustering & PCA");
        registerWfNode("clustering_optics", "OPTICS Clustering", [{ name: "features", type: "Feature Matrix" }], [{ name: "cluster_results", type: "Cluster Results" }], { min_samples: 5, xi: 0.05, max_eps: 0.0, standardize: true, save_run: true }, "Clustering & PCA");
        registerWfNode("clustering_idec", "IDEC Deep Clustering", [{ name: "features", type: "Feature Matrix" }, { name: "model", type: "Model" }], [{ name: "cluster_results", type: "Cluster Results" }], { model_id: "", n_clusters: 5, epochs: 15, pretrain_epochs: 5, gamma: 0.1, save_run: true }, "Clustering & PCA");
        registerWfNode("pca_analysis", "PCA Analysis", [{ name: "features", type: "Feature Matrix" }], [{ name: "pca_coords", type: "PCA Coordinates" }], { n_components: 3, standardize: true }, "Clustering & PCA");

        // 5. Exports
        registerWfNode(
            "save_dataset",
            "Save Processed Dataset",
            [{ name: "signals", type: "Signal" }, { name: "labels", type: "Label Array" }],
            [{ name: "dataset", type: "Dataset" }],
            { dataset_name: "Workflow Processed Dataset" },
            "Exports"
        );
        registerWfNode(
            "signal_export",
            "Signal Export",
            [{ name: "signals", type: "Signal" }, { name: "labels", type: "Label Array" }],
            [],
            { target_length: 512, output_format: "csv", filename: "exported_signals" },
            "Exports"
        );
    }

    setupDefaultGraph() {
        this.applyTemplate("ae_features_kmeans", true);
    }

    setupEventHandlers() {
        this.canvas.onNodeSelected = (node) => {
            this.selectedNode = node;
            this.updateInspector(node);
        };

        this.canvas.onNodeDeselected = () => {
            this.selectedNode = null;
            this.clearInspector();
        };

        window.addEventListener("resize", () => {
            const canvasEl = document.getElementById(this.canvasId);
            if (canvasEl && canvasEl.parentElement) {
                this.canvas.resize(canvasEl.parentElement.clientWidth, canvasEl.parentElement.clientHeight);
                this.canvas.draw(true, true);
            }
        });
    }

    resetView() {
        if (!this.canvas) return;
        if (this.canvas.ds) {
            if (typeof this.canvas.ds.reset === "function") {
                this.canvas.ds.reset();
            } else {
                this.canvas.ds.scale = 1;
                this.canvas.ds.offset = [0, 0];
            }
        }
        if (typeof this.canvas.setDirty === "function") {
            this.canvas.setDirty(true, true);
        }
        this.canvas.draw(true, true);
    }

    clearCanvas() {
        this.graph.clear();
        this.lastRunResults = {};
        this.currentWorkflowId = null;
        this.selectedNode = null;
        this.clearInspector();
        const container = document.getElementById("wf-results-container");
        if (container) container.innerHTML = "";
        if (this.canvas) this.canvas.draw(true, true);
    }

    async loadProjectMetadata() {
        const pid = this.getProjectId();
        try {
            const [dsRes, modRes, wfRes, pipeRes] = await Promise.allSettled([
                fetch(`/api/data/list/${encodeURIComponent(pid)}`),
                fetch(`/api/models/list/${encodeURIComponent(pid)}`),
                fetch(`/api/workflow/list/${encodeURIComponent(pid)}`),
                fetch(`/api/signals/pipelines/${encodeURIComponent(pid)}`)
            ]);
            if (dsRes.status === "fulfilled" && dsRes.value.ok) {
                this.datasets = await SignalML.safeJson(dsRes.value);
            }
            if (modRes.status === "fulfilled" && modRes.value.ok) {
                this.models = await SignalML.safeJson(modRes.value);
            }
            if (wfRes.status === "fulfilled" && wfRes.value.ok) {
                this.savedWorkflows = await SignalML.safeJson(wfRes.value);
                this.renderSavedWorkflowSelect();
            }
            if (pipeRes.status === "fulfilled" && pipeRes.value.ok) {
                this.savedPipelines = await SignalML.safeJson(pipeRes.value);
            }
            if (this.selectedNode) {
                this.updateInspector(this.selectedNode);
            }
        } catch (e) {
            console.warn("Metadata refresh failed:", e);
        }
    }

    renderSavedWorkflowSelect() {
        const sel = document.getElementById("wf-saved-select");
        if (!sel) return;
        const cur = this.currentWorkflowId || sel.value;
        let opts = `<option value="">Load Saved Workflow...</option>`;
        for (const wf of this.savedWorkflows || []) {
            const selected = wf.id === cur ? "selected" : "";
            opts += `<option value="${this._esc(wf.id)}" ${selected}>${this._esc(wf.name)}</option>`;
        }
        sel.innerHTML = opts;
    }

    resolveUpstreamModelId(node) {
        if (!node || !node.inputs || !node.inputs.length) return null;
        const modelSlot = node.inputs.findIndex(inp => inp.type === "Model" || inp.name === "model");
        if (modelSlot < 0) return null;
        const linkId = node.inputs[modelSlot].link;
        if (linkId == null) return null;
        const link = this.graph.links ? this.graph.links[linkId] : null;
        if (!link) return null;
        const originNode = this.graph.getNodeById(link.origin_id);
        if (!originNode) return null;

        const runRes = this.lastRunResults[String(originNode.id)];
        if (runRes && runRes.metrics && runRes.metrics.model_id) {
            return String(runRes.metrics.model_id);
        }
        if (originNode.properties && originNode.properties.model_id) {
            return String(originNode.properties.model_id);
        }
        return null;
    }

    async fetchModelLayers(modelId, force = false) {
        if (!modelId) return [];
        if (!force && this.layersCache[modelId]) {
            return this.layersCache[modelId];
        }
        try {
            const res = await fetch(`/api/features/layers/${encodeURIComponent(modelId)}`);
            if (!res.ok) return [];
            const data = await SignalML.safeJson(res);
            const layers = Array.isArray(data.layers) ? data.layers : [];
            this.layersCache[modelId] = layers;
            return layers;
        } catch (e) {
            return [];
        }
    }

    getSelectOptionsForProp(nodeType, propKey) {
        const table = {
            architecture: [
                { value: "autoencoder_1d", label: "1D Conv Autoencoder (Unsupervised)" },
                { value: "cnn1d_classifier", label: "1D CNN Classifier (Supervised)" },
                { value: "mlp_classifier", label: "MLP Classifier (Supervised)" },
                { value: "saved_model", label: "Selected / Connected Saved Model" }
            ],
            optimizer: [
                { value: "adam", label: "Adam" },
                { value: "adamw", label: "AdamW" },
                { value: "sgd", label: "SGD" },
                { value: "rmsprop", label: "RMSprop" }
            ],
            task: [
                { value: "auto", label: "Auto-detect (Model / Labels)" },
                { value: "reconstruction", label: "Reconstruction (MSE/MAE/RMSE/R²)" },
                { value: "classification", label: "Classification (Accuracy/Macro-P/R/F1)" },
                { value: "regression", label: "Regression (MSE/MAE/RMSE/R²)" }
            ],
            output_format: [
                { value: "csv", label: "CSV (.csv)" },
                { value: "txt", label: "TSV (.txt)" },
                { value: "npy", label: "NumPy (.npy)" },
                { value: "npz", label: "Compressed NumPy (.npz)" }
            ],
            cluster_selection_method: [
                { value: "eom", label: "EOM (Excess of Mass)" },
                { value: "leaf", label: "Leaf" }
            ],
            pad_mode: [
                { value: "constant", label: "Constant (Zero Pad)" },
                { value: "edge", label: "Edge" },
                { value: "reflect", label: "Reflect" }
            ],
            truncate_pos: [
                { value: "end", label: "End" },
                { value: "start", label: "Start" },
                { value: "center", label: "Center" }
            ],
            position: [
                { value: "end", label: "End" },
                { value: "start", label: "Start" },
                { value: "center", label: "Center" }
            ],
            stat: [
                { value: "median", label: "Median" },
                { value: "mean", label: "Mean" }
            ],
            scope: [
                { value: "row", label: "Per-waveform / Row (axis=1)" },
                { value: "column", label: "Per-column / Feature (axis=0)" },
                { value: "global", label: "Global dataset" }
            ],
            strategy: [
                { value: "interpolate", label: "Linear Interpolate" },
                { value: "fill_value", label: "Fill Constant Value" },
                { value: "fill_mean", label: "Fill Signal Mean" },
                { value: "drop", label: "Drop Rows with Missing" }
            ]
        };
        if (propKey === "mode") {
            if (nodeType === "signal_pad") return table.pad_mode;
            if (nodeType === "peak_window") return [{ value: "max_abs", label: "Max |x|" }, { value: "max", label: "Max x" }];
            if (nodeType === "reverse_signals") return [{ value: "polarity", label: "Invert Polarity (-x)" }, { value: "time", label: "Reverse Time" }, { value: "both", label: "Both" }];
            if (nodeType === "scale_min") return [{ value: "divide_abs_min", label: "Divide |min|" }, { value: "divide_min", label: "Divide min" }, { value: "subtract_min", label: "Subtract min" }];
            if (nodeType === "scale_max") return [{ value: "divide_max", label: "Divide max" }, { value: "divide_max_abs", label: "Divide max|x|" }];
            if (nodeType === "subtract_linear_baseline") return [{ value: "edge", label: "Edge Ramp" }, { value: "ols", label: "OLS Fit" }];
            if (nodeType === "savgol_filter") return [
                { value: "interp", label: "Interp" },
                { value: "mirror", label: "Mirror" },
                { value: "nearest", label: "Nearest" },
                { value: "constant", label: "Constant" },
                { value: "wrap", label: "Wrap" }
            ];
            if (nodeType === "moving_average" || nodeType === "moving_median" || nodeType === "gaussian_filter") return [
                { value: "nearest", label: "Nearest" },
                { value: "reflect", label: "Reflect" },
                { value: "mirror", label: "Mirror" },
                { value: "constant", label: "Constant" },
                { value: "wrap", label: "Wrap" }
            ];
            if (nodeType === "round_precision") return [
                { value: "round", label: "Nearest (Round)" },
                { value: "floor", label: "Floor" },
                { value: "ceil", label: "Ceil" },
                { value: "trunc", label: "Truncate" },
                { value: "significant", label: "Significant Figures" }
            ];
        }
        if (propKey === "method" && nodeType === "subtract_rolling_baseline") {
            return [{ value: "median", label: "Median" }, { value: "mean", label: "Mean" }, { value: "min_opening", label: "Min Opening" }];
        }
        if (propKey === "strategy" && nodeType === "balance_classes") {
            return [
                { value: "undersample", label: "Undersample (reduce majority)" },
                { value: "oversample", label: "Oversample (duplicate minority)" },
                { value: "hybrid", label: "Hybrid (median target)" },
                { value: "signal_jitter", label: "Signal Jitter (noise + scale)" },
                { value: "smote", label: "SMOTE (k-NN interpolation)" }
            ];
        }
        if (propKey === "mode" && nodeType === "shuffle_dataset") {
            return [
                { value: "full", label: "Full permutation" },
                { value: "within_groups", label: "Within groups" },
                { value: "block", label: "Block shuffle" }
            ];
        }
        return table[propKey] || null;
    }

    renderNodeExecutionCard(node) {
        const res = this.lastRunResults[String(node.id)];
        if (!res) return "";
        const badgeClass = res.status === "success" ? "success" : "error";
        let metricsHtml = "";
        if (res.metrics && typeof res.metrics === "object") {
            const entries = Object.entries(res.metrics).filter(([, v]) => v !== null && v !== undefined && typeof v !== "object");
            if (entries.length > 0) {
                metricsHtml = `<div class="mt-2 text-xs" style="display:grid;grid-template-columns:1fr 1fr;gap:4px;">` +
                    entries.slice(0, 10).map(([k, v]) =>
                        `<div class="mono" style="background:var(--surface-2);padding:3px 6px;border-radius:4px;overflow:hidden;text-overflow:ellipsis;" title="${this._esc(k)}: ${this._esc(v)}">` +
                        `<span class="text-muted">${this._esc(k)}:</span> ${this._esc(v)}</div>`
                    ).join("") + `</div>`;
            }
        }
        const dlHtml = res.metrics && res.metrics.download_url
            ? `<div class="mt-2"><a class="btn btn-secondary btn-sm" href="${this._esc(res.metrics.download_url)}" target="_blank">Download Export</a></div>`
            : "";
        return `
            <div class="tile mt-3">
                <div class="row-between mb-1">
                    <strong class="text-xs">Last Node Run</strong>
                    <span class="status-badge ${badgeClass}">${this._esc(res.status)} (${res.duration_ms ?? 0}ms)</span>
                </div>
                ${res.preview ? `<div class="text-xs text-muted">${this._esc(res.preview)}</div>` : ""}
                ${res.error ? `<div class="text-xs text-danger mt-1">${this._esc(res.error)}</div>` : ""}
                ${metricsHtml}
                ${dlHtml}
            </div>
        `;
    }

    updateInspector(node) {
        const body = document.getElementById("wf-inspector-body");
        if (!body) return;

        let html = `
            <div class="mb-3">
                <div class="text-subhead">${this._esc(node.title)}</div>
                <div class="text-xs text-muted mono">Type: ${this._esc(node.type)} | ID: ${this._esc(node.id)}</div>
            </div>
            <hr class="divider mb-3">
        `;

        const effModelId =
            (node.properties && node.properties.model_id ? String(node.properties.model_id) : "") ||
            this.resolveUpstreamModelId(node) ||
            "";

        if (node.properties && Object.keys(node.properties).length > 0) {
            html += `<div class="section-title">Node Configuration</div>`;

            if (node.type === "normalize") {
                const curMethod = String(node.properties.method || "zscore").toLowerCase();
                const curScope = String(node.properties.scope || (String(node.properties.per_signal) === "false" ? "global" : "row")).toLowerCase();
                html += `
                    <div class="form-group">
                        <label class="form-label">Normalization Method</label>
                        <select class="form-control wf-prop-input" data-prop="method">
                            <option value="zscore" ${curMethod === 'zscore' ? 'selected' : ''}>Z-Score Standardization ((x - mu) / sigma)</option>
                            <option value="minmax" ${curMethod === 'minmax' ? 'selected' : ''}>Min-Max Scaling ([0, 1])</option>
                            <option value="l1" ${curMethod === 'l1' ? 'selected' : ''}>L1 Normalization (Unit L1 Norm)</option>
                            <option value="l2" ${curMethod === 'l2' ? 'selected' : ''}>L2 Normalization (Unit L2 Norm)</option>
                            <option value="first_n_median" ${curMethod === 'first_n_median' ? 'selected' : ''}>First N Median Baseline (x - median(x[:N]))</option>
                            <option value="first_n_mean" ${curMethod === 'first_n_mean' ? 'selected' : ''}>First N Mean Baseline (x - mean(x[:N]))</option>
                            <option value="last_n_median" ${curMethod === 'last_n_median' ? 'selected' : ''}>Last N Tail Baseline (x - stat(x[-N:]))</option>
                            <option value="mean" ${curMethod === 'mean' ? 'selected' : ''}>Mean (DC Offset) Baseline Subtraction (x - mean)</option>
                            <option value="median" ${curMethod === 'median' ? 'selected' : ''}>Median Baseline Subtraction (x - median)</option>
                            <option value="mode" ${curMethod === 'mode' ? 'selected' : ''}>Mode Baseline Subtraction (Most Frequent Value)</option>
                            <option value="gaussian_peak" ${curMethod === 'gaussian_peak' ? 'selected' : ''}>Histogram Gaussian Peak Baseline (x - mu_peak)</option>
                            <option value="linear_baseline" ${curMethod === 'linear_baseline' ? 'selected' : ''}>Linear Baseline Detrend (Edge Ramp / OLS)</option>
                            <option value="polynomial_baseline" ${curMethod === 'polynomial_baseline' ? 'selected' : ''}>Polynomial Baseline Fit (Peak-Excluded)</option>
                            <option value="rolling_baseline" ${curMethod === 'rolling_baseline' ? 'selected' : ''}>Rolling Window Baseline Removal</option>
                            <option value="scale_min" ${curMethod === 'scale_min' ? 'selected' : ''}>Min Scaler (x / |min|)</option>
                            <option value="scale_max" ${curMethod === 'scale_max' ? 'selected' : ''}>Max Scaler (x / max)</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label class="form-label">Normalization Scope</label>
                        <select class="form-control wf-prop-input" data-prop="scope">
                            <option value="row" ${curScope === 'row' ? 'selected' : ''}>Per-waveform / Row (axis=1)</option>
                            <option value="column" ${curScope === 'column' ? 'selected' : ''}>Per-column / Feature (axis=0)</option>
                            <option value="global" ${curScope === 'global' ? 'selected' : ''}>Global dataset</option>
                        </select>
                    </div>
                `;
            } else {
                for (let [k, v] of Object.entries(node.properties)) {
                    if (k === "dataset_id") {
                        const curDs = String(v || "");
                        let opts = `<option value="">(Active Project Dataset)</option>`;
                        for (const ds of this.datasets) {
                            const sel = ds.id === curDs ? "selected" : "";
                            const dims = `${ds.row_count ?? ds.num_rows ?? 0}x${ds.col_count ?? ds.num_cols ?? 0}`;
                            opts += `<option value="${this._esc(ds.id)}" ${sel}>${this._esc(ds.name)} (${dims})</option>`;
                        }
                        if (curDs && !this.datasets.some(d => d.id === curDs)) {
                            opts += `<option value="${this._esc(curDs)}" selected>${this._esc(curDs)}</option>`;
                        }
                        html += `
                            <div class="form-group">
                                <label class="form-label">Dataset</label>
                                <select class="form-control wf-prop-input" data-prop="dataset_id">${opts}</select>
                            </div>
                        `;
                    } else if (k === "pipeline_id") {
                        const curPipe = String(v || "");
                        let opts = `<option value="">Select Saved Processing Pipeline...</option>`;
                        for (const p of this.savedPipelines || []) {
                            const sel = p.id === curPipe ? "selected" : "";
                            opts += `<option value="${this._esc(p.id)}" ${sel}>${this._esc(p.name)} (${p.step_count ?? (p.steps ? p.steps.length : 0)} steps)</option>`;
                        }
                        if (curPipe && !(this.savedPipelines || []).some(p => p.id === curPipe)) {
                            opts += `<option value="${this._esc(curPipe)}" selected>${this._esc(curPipe)}</option>`;
                        }
                        html += `
                            <div class="form-group">
                                <label class="form-label">Saved Processing Pipeline</label>
                                <select class="form-control wf-prop-input" data-prop="pipeline_id">${opts}</select>
                            </div>
                        `;
                    } else if (k === "model_id") {
                        const curMod = String(v || "");
                        const blankLabel = node.type === "nn_model"
                            ? "(Active Project Model)"
                            : (node.type === "model_train" ? "(Use Architecture Preset / Connected Wire)" : "(Use Connected Model Wire)");
                        let opts = `<option value="">${blankLabel}</option>`;
                        for (const m of this.models) {
                            const sel = m.id === curMod ? "selected" : "";
                            opts += `<option value="${this._esc(m.id)}" ${sel}>${this._esc(m.name)} (${this._esc(m.task_type || "model")})</option>`;
                        }
                        if (curMod && !this.models.some(m => m.id === curMod)) {
                            opts += `<option value="${this._esc(curMod)}" selected>${this._esc(curMod)}</option>`;
                        }
                        html += `
                            <div class="form-group">
                                <label class="form-label">Saved Model</label>
                                <select class="form-control wf-prop-input" data-prop="model_id">${opts}</select>
                            </div>
                        `;
                    } else if (k === "layer_name" && node.type === "feature_extractor") {
                        const curLayer = String(v || "");
                        const cachedLayers = effModelId ? this.layersCache[effModelId] : null;
                        let opts = `<option value="" ${curLayer === "" ? "selected" : ""}>Auto-select bottleneck / latent layer</option>`;
                        if (Array.isArray(cachedLayers)) {
                            for (const l of cachedLayers) {
                                const shapeStr = Array.isArray(l.output_shape) ? l.output_shape.join("x") : "";
                                const sel = l.name === curLayer ? "selected" : "";
                                opts += `<option value="${this._esc(l.name)}" ${sel}>${this._esc(l.name)} (${this._esc(l.class_name)}${shapeStr ? ", " + shapeStr : ""})</option>`;
                            }
                        }
                        if (curLayer && (!Array.isArray(cachedLayers) || !cachedLayers.some(l => l.name === curLayer))) {
                            opts += `<option value="${this._esc(curLayer)}" selected>${this._esc(curLayer)}</option>`;
                        }
                        html += `
                            <div class="form-group">
                                <div class="row-between mb-1">
                                    <label class="form-label mb-0">Target Layer</label>
                                    ${effModelId ? `<button type="button" class="btn btn-secondary btn-sm" id="wf-refresh-layers-btn" style="padding:1px 6px;font-size:11px;">Refresh Layers</button>` : ""}
                                </div>
                                <select class="form-control wf-prop-input" data-prop="layer_name">${opts}</select>
                                <div class="text-xs text-muted mt-1">
                                    ${effModelId
                                        ? (Array.isArray(cachedLayers) ? `${cachedLayers.length} layers loaded from model.` : "Loading layers from selected/connected model...")
                                        : "Leave blank to auto-pick bottleneck / penultimate embedding layer."}
                                </div>
                            </div>
                        `;
                    } else if (typeof v === "boolean" || v === "true" || v === "false") {
                        const isTrue = String(v) === "true";
                        html += `
                            <div class="form-group">
                                <label class="form-label">${this._esc(k)}</label>
                                <select class="form-control wf-prop-input" data-prop="${this._esc(k)}">
                                    <option value="true" ${isTrue ? 'selected' : ''}>True (Enabled)</option>
                                    <option value="false" ${!isTrue ? 'selected' : ''}>False (Disabled)</option>
                                </select>
                            </div>
                        `;
                    } else {
                        const selectOpts = this.getSelectOptionsForProp(node.type, k);
                        if (selectOpts) {
                            const curVal = String(v ?? "");
                            const optsHtml = selectOpts
                                .map(o => `<option value="${this._esc(o.value)}" ${o.value === curVal ? "selected" : ""}>${this._esc(o.label)}</option>`)
                                .join("");
                            html += `
                                <div class="form-group">
                                    <label class="form-label">${this._esc(k)}</label>
                                    <select class="form-control wf-prop-input" data-prop="${this._esc(k)}">${optsHtml}</select>
                                </div>
                            `;
                        } else {
                            html += `
                                <div class="form-group">
                                    <label class="form-label">${this._esc(k)}</label>
                                    <input class="form-control wf-prop-input" data-prop="${this._esc(k)}" type="${typeof v === 'number' ? 'number' : 'text'}" step="any" value="${this._esc(v)}">
                                </div>
                            `;
                        }
                    }
                }
            }
        } else {
            html += `<div class="text-muted text-sm">No configurable parameters for this node.</div>`;
        }

        html += this.renderNodeExecutionCard(node);
        body.innerHTML = html;

        body.querySelectorAll(".wf-prop-input").forEach(input => {
            const updateHandler = (e) => {
                const prop = e.target.dataset.prop;
                let val = e.target.value;
                if (e.target.type === "number") val = Number(val);
                if (val === "true") val = true;
                if (val === "false") val = false;
                node.properties[prop] = val;
                if (prop === "model_id" && node.type === "feature_extractor") {
                    this.updateInspector(node);
                }
            };
            input.addEventListener("input", updateHandler);
            input.addEventListener("change", updateHandler);
        });

        const refreshLayersBtn = document.getElementById("wf-refresh-layers-btn");
        if (refreshLayersBtn && effModelId) {
            refreshLayersBtn.addEventListener("click", async () => {
                await this.fetchModelLayers(effModelId, true);
                if (this.selectedNode === node) this.updateInspector(node);
            });
        }

        if (node.type === "feature_extractor" && effModelId && !this.layersCache[effModelId]) {
            this.fetchModelLayers(effModelId).then(() => {
                if (this.selectedNode === node) this.updateInspector(node);
            });
        }
    }

    clearInspector() {
        const body = document.getElementById("wf-inspector-body");
        if (body) {
            const iconHtml = (window.SignalML && typeof window.SignalML.icon === "function") ? window.SignalML.icon("sliders-horizontal") : "";
            body.innerHTML = `
                <div class="empty-inspector">
                    ${iconHtml}
                    <p>Select any node to view configuration parameters and live execution status.</p>
                </div>
            `;
        }
    }

    serializeGraph() {
        return this.graph.serialize();
    }

    applySelectedTemplate() {
        const sel = document.getElementById("wf-template-select");
        if (!sel || !sel.value) {
            SignalML.toast("Select a pipeline template first.", "info");
            return;
        }
        this.applyTemplate(sel.value, false);
    }

    applyTemplate(templateId, silent = false) {
        this.graph.clear();
        this.lastRunResults = {};
        this.currentWorkflowId = null;

        const defaultDsId = this.datasets.length > 0 ? this.datasets[0].id : "";
        const defaultModelId = this.models.length > 0 ? this.models[0].id : "";

        const addNode = (type, x, y, props = {}) => {
            const n = LiteGraph.createNode(type);
            if (!n) return null;
            n.pos = [x, y];
            Object.assign(n.properties, props);
            this.graph.add(n);
            return n;
        };

        if (templateId === "ae_features_kmeans") {
            const ds = addNode("data_source", 40, 180, { dataset_id: defaultDsId });
            const csv = addNode("csv_parser", 290, 180);
            const norm = addNode("normalize", 540, 160, { method: "zscore", per_signal: true });
            const fix = addNode("fixed_length", 790, 160, { target_length: 128 });
            const train = addNode("model_train", 1040, 60, { architecture: "autoencoder_1d", epochs: 10, latent_dim: 16 });
            const feat = addNode("feature_extractor", 1310, 170, { layer_name: "", save_features: true });
            const km = addNode("clustering_kmeans", 1580, 110, { n_clusters: 3, save_run: true });
            const pca = addNode("pca_analysis", 1580, 250, { n_components: 3 });

            ds.connect(0, csv, 0);
            csv.connect(0, norm, 0);
            norm.connect(0, fix, 0);
            fix.connect(0, train, 0);
            train.connect(0, feat, 0);
            fix.connect(0, feat, 1);
            feat.connect(0, km, 0);
            feat.connect(0, pca, 0);
        } else if (templateId === "load_model_eval_export") {
            const ds = addNode("data_source", 40, 210, { dataset_id: defaultDsId });
            const csv = addNode("csv_parser", 290, 210);
            const norm = addNode("normalize", 540, 190, { method: "zscore", per_signal: true });
            const fix = addNode("fixed_length", 790, 190, { target_length: 128 });
            const mod = addNode("nn_model", 790, 60, { model_id: defaultModelId });
            const ev = addNode("model_evaluate", 1070, 80, { task: "auto" });
            const pred = addNode("model_predict", 1070, 240);
            const exp = addNode("signal_export", 1350, 240, { target_length: 128, output_format: "csv", filename: "model_predictions" });

            ds.connect(0, csv, 0);
            csv.connect(0, norm, 0);
            norm.connect(0, fix, 0);
            mod.connect(0, ev, 0);
            fix.connect(0, ev, 1);
            csv.connect(1, ev, 2);
            mod.connect(0, pred, 0);
            fix.connect(0, pred, 1);
            pred.connect(0, exp, 0);
        } else if (templateId === "train_cnn_eval") {
            const ds = addNode("data_source", 40, 200, { dataset_id: defaultDsId });
            const csv = addNode("csv_parser", 290, 200);
            const norm = addNode("normalize", 540, 160, { method: "zscore", per_signal: true });
            const fix = addNode("fixed_length", 790, 160, { target_length: 128 });
            const train = addNode("model_train", 1040, 80, { architecture: "cnn1d_classifier", epochs: 10, latent_dim: 16 });
            const ev = addNode("model_evaluate", 1320, 60, { task: "classification" });
            const feat = addNode("feature_extractor", 1320, 220, { layer_name: "", save_features: true });
            const hdb = addNode("clustering_hdbscan", 1590, 220, { min_cluster_size: 5, save_run: true });

            ds.connect(0, csv, 0);
            csv.connect(0, norm, 0);
            norm.connect(0, fix, 0);
            fix.connect(0, train, 0);
            csv.connect(1, train, 1);
            train.connect(0, ev, 0);
            fix.connect(0, ev, 1);
            csv.connect(1, ev, 2);
            train.connect(0, feat, 0);
            fix.connect(0, feat, 1);
            feat.connect(0, hdb, 0);
        } else if (templateId === "preprocess_save_export") {
            const ds = addNode("data_source", 60, 180, { dataset_id: defaultDsId });
            const csv = addNode("csv_parser", 310, 180);
            const base = addNode("subtract_median", 560, 180, { per_signal: true });
            const fix = addNode("fixed_length", 810, 180, { target_length: 512 });
            const saveDs = addNode("save_dataset", 1070, 110, { dataset_name: "Preprocessed Signals" });
            const exp = addNode("signal_export", 1070, 250, { target_length: 512, output_format: "csv", filename: "processed_signals" });

            ds.connect(0, csv, 0);
            csv.connect(0, base, 0);
            base.connect(0, fix, 0);
            fix.connect(0, saveDs, 0);
            csv.connect(1, saveDs, 1);
            fix.connect(0, exp, 0);
            csv.connect(1, exp, 1);
        }

        const container = document.getElementById("wf-results-container");
        if (container) container.innerHTML = "";
        this.clearInspector();
        if (this.canvas) this.canvas.draw(true, true);
        if (!silent) SignalML.toast("Applied end-to-end pipeline template", "success");
    }

    async saveWorkflow() {
        const nameEl = document.getElementById("wf-name-input");
        const name = (nameEl ? nameEl.value.trim() : "") || "Saved Workflow";
        const payload = {
            project_id: this.getProjectId(),
            workflow_id: this.currentWorkflowId,
            name,
            graph: this.serializeGraph()
        };
        try {
            const res = await fetch("/api/workflow/save", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload)
            });
            const data = await SignalML.safeJson(res);
            if (!res.ok) {
                SignalML.toast(`Save failed: ${data.detail || "Error"}`, "error");
                return;
            }
            this.currentWorkflowId = data.workflow_id;
            SignalML.toast(`Saved workflow '${data.name}'`, "success");
            await this.loadProjectMetadata();
        } catch (e) {
            SignalML.toast(`Network Error: ${e.message}`, "error");
        }
    }

    loadGraphIntoCanvas(graphData) {
        const raw = graphData || { nodes: [], links: [] };
        const rawNodes = Array.isArray(raw.nodes) ? raw.nodes : [];
        const rawLinks = Array.isArray(raw.links) ? raw.links : [];

        // Detect whether graph is already native LiteGraph format (numeric IDs + pos)
        const isNativeLiteGraph = rawNodes.every(
            (n) => typeof n.id === "number" && Array.isArray(n.pos) && n.pos.length >= 2
        ) && rawLinks.every(
            (l) => Array.isArray(l) && typeof l[0] === "number" && typeof l[1] === "number" && typeof l[3] === "number"
        );

        if (isNativeLiteGraph) {
            this.graph.configure(raw);
            return;
        }

        // Rebuild cleanly for MCP / LLM-authored graphs (supports string IDs & missing pos)
        this.graph.clear();
        const nodeMap = {};
        const spacingX = 270;
        const startX = 60;
        const startY = 140;

        rawNodes.forEach((nDef, idx) => {
            const node = LiteGraph.createNode(nDef.type);
            if (!node) return;
            if (Array.isArray(nDef.pos) && nDef.pos.length >= 2) {
                node.pos = [Number(nDef.pos[0]) || 0, Number(nDef.pos[1]) || 0];
            } else {
                const col = idx % 4;
                const row = Math.floor(idx / 4);
                node.pos = [startX + col * spacingX, startY + row * 170];
            }
            if (nDef.title) node.title = String(nDef.title);
            if (nDef.properties && typeof nDef.properties === "object") {
                node.properties = { ...(node.properties || {}), ...nDef.properties };
            }
            this.graph.add(node);
            nodeMap[String(nDef.id)] = node;
        });

        rawLinks.forEach((lnk) => {
            let originId, originSlot, targetId, targetSlot;
            if (Array.isArray(lnk) && lnk.length >= 5) {
                originId = String(lnk[1]);
                originSlot = Number(lnk[2]) || 0;
                targetId = String(lnk[3]);
                targetSlot = Number(lnk[4]) || 0;
            } else if (lnk && typeof lnk === "object") {
                originId = String(lnk.origin_id ?? "");
                originSlot = Number(lnk.origin_slot ?? 0) || 0;
                targetId = String(lnk.target_id ?? "");
                targetSlot = Number(lnk.target_slot ?? 0) || 0;
            } else {
                return;
            }
            const srcNode = nodeMap[originId];
            const dstNode = nodeMap[targetId];
            if (srcNode && dstNode) {
                srcNode.connect(originSlot, dstNode, targetSlot);
            }
        });
    }

    async loadSelectedWorkflow() {
        const sel = document.getElementById("wf-saved-select");
        const wfId = sel ? sel.value : "";
        if (!wfId) {
            SignalML.toast("Select a saved workflow to load.", "info");
            return;
        }
        try {
            const res = await fetch(`/api/workflow/${encodeURIComponent(wfId)}`);
            const data = await SignalML.safeJson(res);
            if (!res.ok) {
                SignalML.toast(`Failed to load workflow: ${data.detail || "Not found"}`, "error");
                return;
            }
            this.currentWorkflowId = data.id;
            const nameEl = document.getElementById("wf-name-input");
            if (nameEl) nameEl.value = data.name || "Saved Workflow";

            this.loadGraphIntoCanvas(data.graph || { nodes: [], links: [] });
            const lastRun = data.last_run_results || {};
            this.lastRunResults = lastRun.node_results || {};
            if (lastRun.node_results) {
                this.renderExecutionResults(lastRun);
            } else {
                const container = document.getElementById("wf-results-container");
                if (container) container.innerHTML = "";
            }
            this.selectedNode = null;
            this.clearInspector();
            if (this.canvas) this.canvas.draw(true, true);
            SignalML.toast(`Loaded workflow '${data.name}'`, "success");
        } catch (e) {
            SignalML.toast(`Network Error: ${e.message}`, "error");
        }
    }

    async validateWorkflow() {
        const payload = { graph: this.serializeGraph() };
        try {
            const res = await fetch("/api/workflow/validate", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload)
            });
            const data = await SignalML.safeJson(res);
            if (data.valid) {
                SignalML.toast("Workflow DAG is valid and acyclic!", "success");
            } else {
                const errMsg = Array.isArray(data.errors) ? data.errors.join("; ") : (data.detail || "Validation Error");
                SignalML.toast(`Workflow Validation Error: ${errMsg}`, "error");
            }
        } catch (e) {
            SignalML.toast(`Network Error: ${e.message}`, "error");
        }
    }

    async executeWorkflow() {
        const nameEl = document.getElementById("wf-name-input");
        const wfName = (nameEl ? nameEl.value.trim() : "") || "Automated Signal Workflow";
        const payload = {
            project_id: this.getProjectId(),
            workflow_id: this.currentWorkflowId || undefined,
            name: wfName,
            graph: this.serializeGraph()
        };

        const execBtn = document.getElementById("wf-execute-btn");
        if (execBtn) execBtn.disabled = true;
        SignalML.toast("Executing workflow DAG on backend...", "info");

        try {
            const res = await fetch("/api/workflow/execute", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload)
            });

            if (res.ok) {
                const data = await SignalML.safeJson(res);
                this.currentWorkflowId = data.workflow_id || this.currentWorkflowId;
                this.lastRunResults = data.node_results || {};
                if (this.canvas) this.canvas.draw(true, true);
                this.renderExecutionResults(data);
                if (data.success) {
                    SignalML.toast(`Workflow executed in ${data.total_duration_seconds}s!`, "success");
                } else {
                    const failed = Object.values(this.lastRunResults).find(r => r.status === "error");
                    SignalML.toast(`Workflow failed: ${(failed && failed.error) || "Node execution error"}`, "error");
                }
                await this.loadProjectMetadata();
            } else {
                const err = await SignalML.safeJson(res);
                SignalML.toast(`Workflow Failed: ${err.detail || "Execution Error"}`, "error");
            }
        } catch (e) {
            SignalML.toast(`Network Error: ${e.message}`, "error");
        } finally {
            if (execBtn) execBtn.disabled = false;
        }
    }

    renderExecutionResults(data) {
        const container = document.getElementById("wf-results-container");
        if (!container) return;

        const isOk = Boolean(data.success);
        const overallClass = isOk ? "success" : "error";
        const overallLabel = isOk ? `Success (${data.total_duration_seconds ?? 0}s)` : `Failed (${data.total_duration_seconds ?? 0}s)`;

        let html = `
            <div class="tile mt-3">
                <div class="row-between mb-2">
                    <strong class="text-sm">DAG Execution Log</strong>
                    <span class="status-badge ${overallClass}">${overallLabel}</span>
                </div>
                <div class="max-h-sm scroll-y">
        `;

        for (let [, res] of Object.entries(data.node_results || {})) {
            const badgeClass = res.status === "success" ? "success" : "error";
            const dlLink = res.metrics && res.metrics.download_url
                ? ` <a href="${this._esc(res.metrics.download_url)}" target="_blank" class="text-xs">Download</a>`
                : "";
            html += `
                <div class="row-between text-sm py-1 border-b">
                    <div style="min-width:0;flex:1;padding-right:8px;">
                        <strong>${this._esc(res.node_type)}</strong> <span class="text-muted text-xs">(ID: <span class="mono">${this._esc(res.node_id)}</span>)</span>
                        ${res.preview ? `<div class="text-muted text-xs">${this._esc(res.preview)}${dlLink}</div>` : ""}
                        ${res.error ? `<div class="text-danger text-xs">${this._esc(res.error)}</div>` : ""}
                    </div>
                    <div class="row" style="flex-shrink:0;gap:6px;">
                        <span class="mono text-xs">${res.duration_ms ?? 0}ms</span>
                        <span class="status-badge ${badgeClass}">${this._esc(res.status)}</span>
                    </div>
                </div>
            `;
        }
        html += `</div></div>`;
        container.innerHTML = html;
    }
}

window.WorkflowEditor = WorkflowEditor;
