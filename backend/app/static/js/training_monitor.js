// Real-Time Training Monitor, Metrics Plotter, and Evaluation Viewer

class TrainingMonitor {
    constructor(chartContainerId) {
        this.chartContainerId = chartContainerId;
        this.chart = null;
        this.activeJobId = null;
        this.pollInterval = null;
        this.initChart();
    }

    initChart() {
        if (window.SignalML && typeof window.SignalML.chartTheme === "function") {
            window.SignalML.chartTheme();
        }
        this.chart = Highcharts.chart(this.chartContainerId, {
            chart: {
                type: "spline",
                backgroundColor: "transparent"
            },
            title: { text: null },
            credits: { enabled: false },
            xAxis: {
                title: { text: "Epoch" },
                allowDecimals: false
            },
            yAxis: [
                {
                    // yAxis 0 (Left): Loss
                    title: { text: "Loss" },
                    labels: {
                        formatter: function () {
                            return (typeof this.value === "number") ? this.value.toFixed(4) : this.value;
                        }
                    },
                    min: 0
                },
                {
                    // yAxis 1 (Right): Accuracy
                    title: { text: "Accuracy" },
                    labels: {
                        formatter: function () {
                            if (typeof this.value !== "number") return this.value;
                            return (this.value <= 1.0) ? (this.value * 100).toFixed(0) + "%" : this.value.toFixed(2);
                        }
                    },
                    opposite: true,
                    min: 0,
                    max: 1.0,
                    gridLineWidth: 0
                }
            ],
            tooltip: {
                shared: true,
                valueDecimals: 4,
                pointFormatter: function () {
                    const isAcc = this.series.name.toLowerCase().includes("accur");
                    let valStr = (typeof this.y === "number") ? this.y.toFixed(4) : this.y;
                    if (isAcc && typeof this.y === "number" && this.y <= 1.0) {
                        valStr += ` (${(this.y * 100).toFixed(2)}%)`;
                    }
                    return `<span style="color:${this.color}">\u25CF</span> ${this.series.name}: <b>${valStr}</b><br/>`;
                }
            },
            series: [
                { name: "Training Loss", data: [], color: "#0090ff", yAxis: 0 },
                { name: "Validation Loss", data: [], color: "#e5484d", dashStyle: "ShortDash", yAxis: 0 },
                { name: "Training Accuracy", data: [], color: "#30a46c", yAxis: 1 },
                { name: "Validation Accuracy", data: [], color: "#8e4ec6", dashStyle: "ShortDash", yAxis: 1 }
            ]
        });
    }

    extractAccuracySeries(hist, isVal = false) {
        if (!hist || typeof hist !== "object") return [];

        // 1. Direct standard keys
        const primaryKeys = isVal
            ? ["val_accuracy", "val_acc", "val_categorical_accuracy", "val_sparse_categorical_accuracy", "val_recon_accuracy"]
            : ["accuracy", "acc", "categorical_accuracy", "sparse_categorical_accuracy", "recon_accuracy"];

        for (const k of primaryKeys) {
            if (Array.isArray(hist[k]) && hist[k].length > 0) {
                return hist[k];
            }
        }

        // 2. Multi-output search: Look strictly for accuracy keys and strictly EXCLUDE any loss/mae/mse/error
        for (const [key, val] of Object.entries(hist)) {
            if (!Array.isArray(val) || val.length === 0) continue;
            const lk = key.toLowerCase();

            // Strict exclusion: NEVER allow loss, mae, mse, or error metrics to be matched as accuracy
            if (lk.includes("loss") || lk.includes("mae") || lk.includes("mse") || lk.includes("error")) {
                continue;
            }

            const prefixMatch = isVal ? lk.startsWith("val_") : !lk.startsWith("val_");
            if (prefixMatch && (lk.includes("accuracy") || lk.includes("acc"))) {
                return val;
            }
        }

        return [];
    }

    setStatVal(id, val) {
        const el = document.getElementById(id);
        if (el) el.textContent = val;
    }

    escapeHtml(val) {
        if (typeof window !== "undefined" && window.SignalML && typeof window.SignalML.escapeHtml === "function") {
            return window.SignalML.escapeHtml(val);
        }
        if (val === null || val === undefined) return "";
        return String(val)
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#39;");
    }

    resetUI(totalEpochs = 0) {
        this.setStatVal("train-stat-epoch", `0 / ${totalEpochs || 0}`);
        this.setStatVal("train-stat-status", "PENDING");
        this.setStatVal("train-stat-loss", "—");
        this.setStatVal("train-stat-val-loss", "—");
        this.setStatVal("train-stat-accuracy", "—");
        this.setStatVal("train-stat-acc-label", "Model Accuracy");
        this.setStatVal("train-stat-elapsed", "0.0s");

        const errBanner = document.getElementById("train-error-banner");
        if (errBanner) {
            errBanner.hidden = true;
            errBanner.style.display = "none";
            errBanner.innerHTML = "";
        }

        const evalContainer = document.getElementById("evaluation-results-container");
        if (evalContainer) {
            evalContainer.innerHTML = "";
        }

        if (this.chart && Array.isArray(this.chart.series)) {
            if (this.chart.series[2] && this.chart.series[2].name !== "Training Accuracy") {
                this.chart.series[2].update({ name: "Training Accuracy" }, false);
            }
            if (this.chart.series[3] && this.chart.series[3].name !== "Validation Accuracy") {
                this.chart.series[3].update({ name: "Validation Accuracy" }, false);
            }
            if (this.chart.yAxis && this.chart.yAxis[1]) {
                this.chart.yAxis[1].update({ title: { text: "Accuracy" }, max: 1.0 }, false);
            }
            this.chart.series.forEach(s => s.setData([], false));
            this.chart.redraw();
        }
    }

    async startJob(config) {
        try {
            const res = await fetch("/api/training/start", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(config)
            });

            if (!res.ok) {
                const err = await SignalML.safeJson(res);
                SignalML.toast(`Failed to start training: ${err.detail || "Server error"}`, "error");
                return;
            }

            const data = await SignalML.safeJson(res);
            this.activeJobId = data.job_id;
            this.resetUI(data.total_epochs || config.epochs || 0);
            if (config.resume) {
                SignalML.toast("Resuming training job...", "info");
            } else {
                SignalML.toast("Training dispatched in background thread!", "success");
            }
            this.startPolling();
        } catch (e) {
            SignalML.toast(`Network Error: ${e.message}`, "error");
        }
    }

    startPolling() {
        if (this.pollInterval) clearInterval(this.pollInterval);

        this.pollInterval = setInterval(async () => {
            if (!this.activeJobId) return;

            try {
                const res = await fetch(`/api/training/status/${this.activeJobId}`);
                const status = await SignalML.safeJson(res);
                if (!res.ok) {
                    console.error("Status polling response error:", status);
                    return;
                }

                this.updateUI(status);

                if (["completed", "stopped", "failed"].includes(status.status)) {
                    clearInterval(this.pollInterval);
                    if (status.status === "completed") {
                        SignalML.toast("Training completed successfully!", "success");
                    } else if (status.status === "stopped") {
                        SignalML.toast("Training stopped by user.", "info");
                    } else {
                        SignalML.toast(`Training failed: ${status.error || "Unexpected training error"}`, "error");
                    }
                }
            } catch (e) {
                console.error("Polling error", e);
            }
        }, 1000);
    }

    async cancelJob() {
        if (!this.activeJobId) return;
        try {
            const res = await fetch(`/api/training/cancel/${this.activeJobId}`, { method: "POST" });
            if (res.ok) {
                SignalML.toast("Stopping training job...", "info");
            }
        } catch (e) {
            SignalML.toast(`Cancel error: ${e.message}`, "error");
        }
    }

    updateComputeDeviceBadge(status) {
        const badge = document.getElementById("train-compute-device-badge");
        if (!badge || !status || typeof status !== "object") return;

        const summary = (status.evaluation && typeof status.evaluation === "object" && status.evaluation.training_summary)
            ? status.evaluation.training_summary
            : {};
        const hasDeviceSignal = Boolean(
            status.execution_device ||
            status.gpu_used === true ||
            summary.execution_device ||
            summary.gpu_used !== undefined
        );
        if (!hasDeviceSignal) return;

        const gpuUsed = Boolean(status.gpu_used || summary.gpu_used);
        const gpuName = status.gpu_device_name || summary.gpu_device_name || "GPU:0";
        const execDev = status.execution_device || summary.execution_device || "";
        const memInfo = (summary && typeof summary.gpu_memory_mb === "object") ? summary.gpu_memory_mb : null;
        const hasPeakVram = memInfo && typeof memInfo.peak_mb === "number" && isFinite(memInfo.peak_mb);

        if (gpuUsed) {
            const vramSuffix = hasPeakVram ? ` · Peak ${memInfo.peak_mb.toFixed(0)} MB` : "";
            badge.className = "badge badge-success badge-mono";
            badge.textContent = `GPU: ${gpuName}${vramSuffix}`;
            badge.title = [
                `GPU: ${gpuName}`,
                execDev ? `Device: ${execDev}` : "",
                hasPeakVram ? `VRAM current ${memInfo.current_mb} MB / peak ${memInfo.peak_mb} MB` : ""
            ].filter(Boolean).join(" • ");
        } else {
            badge.className = "badge badge-neutral badge-mono";
            badge.textContent = "CPU Execution";
            badge.title = execDev ? `Execution device: ${execDev}` : "TensorFlow CPU execution";
        }
    }

    updateCharts(statusData) {
        this.updateUI(statusData);
    }

    updateUI(status) {
        this.updateComputeDeviceBadge(status);
        const setVal = (id, val) => this.setStatVal(id, val);
        const hist = status.history || {};
        const lossData = hist.loss || [];
        const valLossData = hist.val_loss || [];

        const currEp = Number(status.current_epoch || 0);
        const totEp = Number(status.total_epochs || 0);
        const currBatch = Number(status.current_batch || 0);
        const totBatch = status.total_batches ? Number(status.total_batches) : null;
        const isRunningBatch = status.status === "running" && currBatch > 0 && (lossData.length === 0 || currEp < totEp);

        if (isRunningBatch) {
            const activeEp = lossData.length === 0 ? 1 : currEp + 1;
            const batchTxt = totBatch ? `${currBatch}/${totBatch}` : `${currBatch}`;
            setVal("train-stat-epoch", `Epoch ${activeEp} / ${totEp} (Batch ${batchTxt})`);
        } else {
            setVal("train-stat-epoch", `${currEp} / ${totEp}`);
        }
        setVal("train-stat-status", (status.status || "IDLE").toUpperCase());
        setVal("train-stat-elapsed", `${(status.elapsed_seconds || 0).toFixed(1)}s`);

        // Error banner
        const errBanner = document.getElementById("train-error-banner");
        if (errBanner) {
            if (status.error || status.status === "failed") {
                const warnIcon = (window.SignalML && typeof window.SignalML.icon === "function") ? window.SignalML.icon("triangle-exclamation-point") : "";
                errBanner.hidden = false;
                errBanner.style.display = "flex";
                errBanner.innerHTML = `${warnIcon}<div class="alert-body"><span class="alert-title">Training status:</span> ${this.escapeHtml(status.error || "Training failed due to an unexpected error.")}</div>`;
            } else {
                errBanner.hidden = true;
                errBanner.style.display = "none";
            }
        }

        let accData = this.extractAccuracySeries(hist, false);
        let valAccData = this.extractAccuracySeries(hist, true);
        const hasAccuracy = accData.length > 0;

        let metricLabel = "Model Accuracy";
        let metricDisplayVal = "—";

        if (hasAccuracy) {
            // Configure series for actual Accuracy (0 to 1.0 / 0% to 100%)
            if (this.chart.series[2] && this.chart.series[2].name !== "Training Accuracy") {
                this.chart.series[2].update({ name: "Training Accuracy" }, false);
            }
            if (this.chart.series[3] && this.chart.series[3].name !== "Validation Accuracy") {
                this.chart.series[3].update({ name: "Validation Accuracy" }, false);
            }
            if (this.chart.yAxis[1]) {
                this.chart.yAxis[1].update({ title: { text: "Accuracy" }, max: 1.0 }, false);
            }

            const lastAcc = accData[accData.length - 1];
            if (typeof lastAcc === "number" && isFinite(lastAcc)) {
                metricDisplayVal = (lastAcc <= 1.0) ? `${(lastAcc * 100).toFixed(2)}%` : lastAcc.toFixed(4);
            }
        } else if (Array.isArray(hist.mae) && hist.mae.length > 0) {
            // Regression fallback: Do NOT disguise error as accuracy!
            // Explicitly label as MAE (Error)
            accData = hist.mae;
            valAccData = hist.val_mae || [];
            if (this.chart.series[2] && this.chart.series[2].name !== "Training MAE (Error)") {
                this.chart.series[2].update({ name: "Training MAE (Error)" }, false);
            }
            if (this.chart.series[3] && this.chart.series[3].name !== "Validation MAE (Error)") {
                this.chart.series[3].update({ name: "Validation MAE (Error)" }, false);
            }
            if (this.chart.yAxis[1]) {
                this.chart.yAxis[1].update({ title: { text: "MAE (Error)" }, max: null }, false);
            }

            metricLabel = "Mean Absolute Error";
            const lastMae = accData[accData.length - 1];
            if (typeof lastMae === "number" && isFinite(lastMae)) {
                metricDisplayVal = lastMae.toFixed(4);
            }
        } else {
            accData = [];
            valAccData = [];
        }

        setVal("train-stat-accuracy", metricDisplayVal);
        setVal("train-stat-acc-label", metricLabel);

        const sanitizeNum = (v) => (typeof v === "number" && !isNaN(v) && isFinite(v)) ? v : null;
        const hasLiveLoss = typeof status.live_loss === "number" && isFinite(status.live_loss);

        if (isRunningBatch && hasLiveLoss) {
            setVal("train-stat-loss", status.live_loss.toFixed(4));
        } else if (lossData.length > 0) {
            const lastL = lossData[lossData.length - 1];
            setVal("train-stat-loss", (typeof lastL === "number" && isFinite(lastL)) ? lastL.toFixed(4) : "Diverged");
        } else {
            setVal("train-stat-loss", "—");
        }

        if (valLossData.length > 0) {
            const lastVL = valLossData[valLossData.length - 1];
            setVal("train-stat-val-loss", (typeof lastVL === "number" && isFinite(lastVL)) ? lastVL.toFixed(4) : "—");
        } else {
            setVal("train-stat-val-loss", "—");
        }

        // Update Highcharts Series safely (all 4 series)
        if (this.chart.series[0]) this.chart.series[0].setData(lossData.map((v, i) => [i + 1, sanitizeNum(v)]), false);
        if (this.chart.series[1]) this.chart.series[1].setData(valLossData.map((v, i) => [i + 1, sanitizeNum(v)]), false);
        if (this.chart.series[2]) this.chart.series[2].setData(accData.map((v, i) => [i + 1, sanitizeNum(v)]), false);
        if (this.chart.series[3]) this.chart.series[3].setData(valAccData.map((v, i) => [i + 1, sanitizeNum(v)]), false);
        this.chart.redraw();

        // Render evaluation results if finished
        if (status.evaluation && Object.keys(status.evaluation).length > 0) {
            this.renderEvaluation(status.evaluation);
        }
    }

    renderEvaluation(evalData) {
        const container = document.getElementById("evaluation-results-container");
        if (!container) return;

        if (evalData && evalData.training_summary) {
            this.updateComputeDeviceBadge({ evaluation: evalData });
        }

        const iconFn = (window.SignalML && typeof window.SignalML.icon === "function") ? window.SignalML.icon.bind(window.SignalML) : (() => "");

        let html = `
            <div class="card">
                <div class="card-title">Model Evaluation Metrics</div>
        `;

        const ts = (evalData.training_summary && typeof evalData.training_summary === "object")
            ? evalData.training_summary
            : {};
        let weightBadgeHtml = "";
        if (ts.weight_selection) {
            const isBest = ts.weight_selection === "best_epoch";
            const epSuffix = ts.weights_epoch != null ? ` (#${ts.weights_epoch})` : "";
            const label = isBest ? `Weights: Best Epoch${epSuffix}` : `Weights: Final Epoch${epSuffix}`;
            const badgeCls = isBest ? "badge-success" : "badge-neutral";
            weightBadgeHtml = `<span class="badge ${badgeCls}">${this.escapeHtml(label)}</span>`;
        }
        const freshWeightsBadgeHtml = ts.weights_reset_before_training ? '<span class="badge badge-info">Fresh Weights</span>' : "";
        const mem = (ts.gpu_memory_mb && typeof ts.gpu_memory_mb === "object") ? ts.gpu_memory_mb : null;
        const peakMbTxt = (mem && typeof mem.peak_mb === "number" && isFinite(mem.peak_mb))
            ? ` · Peak VRAM ${mem.peak_mb.toFixed(0)} MB`
            : "";
        const devicePillHtml = ts.gpu_used
            ? `<span class="badge badge-success badge-mono" title="${this.escapeHtml(ts.execution_device || "")}">GPU: ${this.escapeHtml(ts.gpu_device_name || "GPU:0")}${this.escapeHtml(peakMbTxt)}</span>`
            : (ts.execution_device
                ? `<span class="badge badge-neutral badge-mono" title="${this.escapeHtml(ts.execution_device)}">CPU</span>`
                : "");

        if (evalData.split_info && typeof evalData.split_info === "object") {
            const si = evalData.split_info;
            const evalOn = String(si.evaluated_on || evalData.evaluated_on || "val").toUpperCase();
            const seedTxt = (si.seed !== null && si.seed !== undefined) ? si.seed : "Random";
            html += `
                <div class="tile p-2 px-3 mb-4 row-between flex-wrap gap-2 text-xs">
                    <div class="row gap-2 flex-wrap">
                        <span class="badge badge-info">Evaluated on: ${this.escapeHtml(evalOn)}</span>
                        <span class="mono text-secondary">
                            Train: <strong>${si.train_count ?? 0}</strong> (${Math.round((si.train_ratio || 0) * 100)}%)
                            · Val: <strong>${si.val_count ?? 0}</strong> (${Math.round((si.val_ratio || 0) * 100)}%)
                            · Test: <strong>${si.test_count ?? 0}</strong> (${Math.round((si.test_ratio || 0) * 100)}%)
                        </span>
                    </div>
                    <div class="row gap-2 flex-wrap">
                        ${devicePillHtml}
                        ${weightBadgeHtml}
                        ${freshWeightsBadgeHtml}
                        <span class="badge badge-mono">Seed: ${this.escapeHtml(seedTxt)}</span>
                        ${si.stratify_applied ? `<span class="badge badge-success">Stratified</span>` : ""}
                    </div>
                </div>
            `;
        } else if (weightBadgeHtml || devicePillHtml || freshWeightsBadgeHtml) {
            html += `
                <div class="tile p-2 px-3 mb-4 row gap-2 flex-wrap text-xs">
                    ${devicePillHtml}
                    ${weightBadgeHtml}
                    ${freshWeightsBadgeHtml}
                </div>
            `;
        }

        if (evalData.error) {
            html += `
                <div class="alert alert-danger mb-4">
                    ${iconFn("triangle-exclamation-point")}
                    <div class="alert-body"><span class="alert-title">Evaluation warning:</span> ${this.escapeHtml(evalData.error)}</div>
                </div>
            `;
        }

        // Check if IDEC Clustering evaluation
        if (evalData.task_type === "idec_clustering" || evalData.n_clusters !== undefined) {
            const confStr = evalData.mean_cluster_confidence != null 
                ? (evalData.mean_cluster_confidence * 100).toFixed(1) + "%" 
                : "—";

            html += `
                <div class="grid-cards mb-4">
                    <div class="card">
                        <div class="card-title">Clusters (K)</div>
                        <div class="stat-val mono text-info">${this.escapeHtml(evalData.n_clusters)}</div>
                        <div class="stat-desc">Learned Clusters</div>
                    </div>
                    <div class="card">
                        <div class="card-title">Mean Cluster Confidence</div>
                        <div class="stat-val mono text-success">${this.escapeHtml(confStr)}</div>
                        <div class="stat-desc">Mean Confidence (max Q)</div>
                    </div>
                    ${evalData.silhouette_score != null ? `
                    <div class="card">
                        <div class="card-title">Silhouette Score</div>
                        <div class="stat-val mono">${typeof evalData.silhouette_score === "number" ? evalData.silhouette_score.toFixed(4) : this.escapeHtml(evalData.silhouette_score)}</div>
                        <div class="stat-desc">Separation (-1 to +1)</div>
                    </div>` : ""}
                    <div class="card">
                        <div class="card-title">Reconstruction MSE</div>
                        <div class="stat-val mono text-warning">${evalData.reconstruction_mse !== undefined && evalData.reconstruction_mse !== null ? this.escapeHtml(evalData.reconstruction_mse) : "—"}</div>
                        <div class="stat-desc">AE Reconstruction Loss</div>
                    </div>
                    <div class="card">
                        <div class="card-title">Reconstruction MAE</div>
                        <div class="stat-val mono text-warning">${evalData.reconstruction_mae !== undefined && evalData.reconstruction_mae !== null ? this.escapeHtml(evalData.reconstruction_mae) : "—"}</div>
                        <div class="stat-desc">AE Reconstruction MAE</div>
                    </div>
                </div>
            `;

            // Cluster Distribution
            const dist = evalData.cluster_distribution || {};
            const clusterEntries = Object.entries(dist);
            const totalSamples = clusterEntries.reduce((sum, [, count]) => sum + (Number(count) || 0), 0);

            if (clusterEntries.length > 0) {
                const palette = ["#0090ff", "#30a46c", "#ffc53d", "#e5484d", "#8e4ec6", "#00b8d9", "#f76b15", "#a0a7b4"];
                html += `
                    <div class="tile mb-4">
                        <div class="row-between mb-3">
                            <span class="row fw-600 text-sm">${iconFn("chart-column", "icon-sm")} <span>Cluster Distribution</span></span>
                            <span class="text-xs text-muted mono">Total: ${totalSamples.toLocaleString()} samples</span>
                        </div>
                        <div class="stack-sm">
                `;

                clusterEntries.forEach(([cLabel, count], idx) => {
                    const cnt = Number(count) || 0;
                    const pct = totalSamples > 0 ? ((cnt / totalSamples) * 100).toFixed(1) : "0.0";
                    const color = palette[idx % palette.length];
                    html += `
                        <div>
                            <div class="row-between text-xs mb-1">
                                <span class="row"><span class="status-dot" style="background: ${color};"></span><strong>Cluster ${this.escapeHtml(cLabel)}</strong></span>
                                <span class="mono"><span class="fw-600">${cnt.toLocaleString()}</span> samples (${pct}%)</span>
                            </div>
                            <div class="progress progress-sm">
                                <div class="progress-bar" style="background: ${color}; width: ${pct}%;"></div>
                            </div>
                        </div>
                    `;
                });

                html += `
                        </div>
                    </div>
                `;
            }

            // Action Button to Clustering
            html += `
                <div class="cluster mt-3">
                    <a href="/clustering" class="btn btn-primary">
                        ${iconFn("orbit")} <span>Inspect in Clustering &amp; 3D PCA</span>
                    </a>
                </div>
            `;
        } else if (evalData.accuracy !== undefined && evalData.accuracy !== null) {
            const accTitle = evalData.evaluated_on === "val"
                ? "Validation Accuracy"
                : (evalData.evaluated_on === "train" ? "Training Accuracy" : "Test Accuracy");
            html += `
                <div class="grid-cards mb-4">
                    <div class="card">
                        <div class="card-title">${accTitle}</div>
                        <div class="stat-val mono">${(evalData.accuracy * 100).toFixed(2)}%</div>
                    </div>
                </div>
            `;
        } else if ((evalData.r2 !== undefined && evalData.r2 !== null) || (evalData.rmse !== undefined && evalData.rmse !== null)) {
            const r2Num = evalData.r2 !== undefined && evalData.r2 !== null ? Number(evalData.r2) : NaN;
            const hasR2 = Number.isFinite(r2Num);
            const boundedR2 = hasR2 ? Math.max(0, Math.min(1, r2Num)) : null;
            html += `
                <div class="grid-cards mb-4">
                    <div class="card">
                        <div class="card-title">MSE</div>
                        <div class="stat-val mono">${evalData.mse !== undefined && evalData.mse !== null ? this.escapeHtml(evalData.mse) : "—"}</div>
                        <div class="stat-desc">Mean Squared Error</div>
                    </div>
                    <div class="card">
                        <div class="card-title">RMSE</div>
                        <div class="stat-val mono">${evalData.rmse !== undefined && evalData.rmse !== null ? this.escapeHtml(evalData.rmse) : "—"}</div>
                        <div class="stat-desc">Root Mean Squared Error</div>
                    </div>
                    <div class="card">
                        <div class="card-title">MAE</div>
                        <div class="stat-val mono">${evalData.mae !== undefined && evalData.mae !== null ? this.escapeHtml(evalData.mae) : "—"}</div>
                        <div class="stat-desc">Mean Absolute Error</div>
                    </div>
                    <div class="card">
                        <div class="card-title">R&sup2; (Reconstruction Accuracy)</div>
                        <div class="stat-val mono text-success">${boundedR2 !== null ? (boundedR2 * 100).toFixed(2) + "%" : "—"}</div>
                        <div class="stat-desc">${hasR2 ? `R&sup2; Score: ${r2Num.toFixed(4)}` : "Explained Variance"}</div>
                    </div>
                </div>
            `;
        }

        // Confusion matrix if available
        if (evalData.confusion_matrix) {
            html += `
                <div class="section-title">Confusion Matrix</div>
                <div class="table-responsive">
                    <table class="data-table">
                        <thead>
                            <tr>
                                <th>True \\ Pred</th>
                                ${evalData.class_labels.map(l => `<th class="num">Class ${this.escapeHtml(l)}</th>`).join("")}
                            </tr>
                        </thead>
                        <tbody>
                            ${evalData.confusion_matrix.map((row, i) => `
                                <tr>
                                    <td><strong>Class ${this.escapeHtml(evalData.class_labels[i])}</strong></td>
                                    ${row.map(val => `<td class="num fw-600">${this.escapeHtml(val)}</td>`).join("")}
                                </tr>
                            `).join("")}
                        </tbody>
                    </table>
                </div>
            `;
        }

        html += `</div>`;
        container.innerHTML = html;
    }
}

window.TrainingMonitor = TrainingMonitor;
