// Interactive 2D & 3D Projection Visualizer (PCA / t-SNE / UMAP) with Cluster Color-Coding & Tooltips

class PCAVisualizer {
    constructor(containerId) {
        this.containerId = containerId;
        this.container = document.getElementById(containerId);
        this.points = [];
        this.mode = "2d"; // "2d" or "3d"
        this.reductionMethod = "pca"; // "pca", "tsne", "umap"
        this.reductionInfo = {};
        this.chart2d = null;

        // 3D Canvas properties
        this.canvas3d = null;
        this.ctx3d = null;
        this.rotX = 0.4;
        this.rotY = 0.6;
        this.zoom = 1.0;
        this.isDragging = false;
        this.lastMouseX = 0;
        this.lastMouseY = 0;
        this.hoveredPoint = null;
        this.projectedPoints = [];

        this.hiddenSeriesKeys = new Set();
        this.legendHitboxes3d = [];
        this.clusterLabelMap = {};

        this.init();

        if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
            window.addEventListener("signalml:themechange", () => {
                if (this.mode === "3d") {
                    this.render3D();
                } else if (this.chart2d) {
                    this.render2D();
                }
            });

            window.addEventListener("resize", () => {
                if (this.mode === "3d") {
                    this.resize3DCanvas();
                    this.render3D();
                }
            });
        }
    }

    init() {
        if (!this.container) return;
        const icon2d = typeof SignalML !== "undefined" ? SignalML.icon("circle-dot", "icon-xs") : "";
        const icon3d = typeof SignalML !== "undefined" ? SignalML.icon("box", "icon-xs") : "";

        this.container.innerHTML = `
            <div class="cluster" style="position: absolute; top: 12px; right: 12px; z-index: 10;">
                <button type="button" class="btn btn-primary btn-sm" id="pca-toggle-2d">
                    ${icon2d} <span>2D Projection</span>
                </button>
                <button type="button" class="btn btn-secondary btn-sm" id="pca-toggle-3d">
                    ${icon3d} <span>3D Interactive</span>
                </button>
            </div>
            <div id="pca-2d-canvas" class="w-full h-full"></div>
            <canvas id="pca-3d-canvas" class="w-full h-full is-hidden" style="cursor: grab;"></canvas>
            <div id="pca-tooltip" class="tile is-hidden text-micro" style="position: absolute; pointer-events: none; z-index: 20; min-width: 140px;"></div>
            <div id="pca-loading-overlay" class="is-hidden" style="position: absolute; inset: 0; z-index: 30; display: none; align-items: center; justify-content: center; background: rgba(15, 17, 21, 0.55); backdrop-filter: blur(2px);">
                <div class="tile row gap-2 align-items-center" style="padding: 12px 18px; box-shadow: 0 8px 24px rgba(0, 0, 0, 0.28);">
                    <span id="pca-loading-text" class="text-sm fw-600">Computing projection...</span>
                </div>
            </div>
        `;

        document.getElementById("pca-toggle-2d").addEventListener("click", () => this.setMode("2d"));
        document.getElementById("pca-toggle-3d").addEventListener("click", () => this.setMode("3d"));

        this.setup3DCanvas();
        try {
            if (new URLSearchParams(window.location.search).get("mode") === "3d") {
                this.setMode("3d");
            }
        } catch (err) {}
    }

    setMode(mode) {
        this.mode = mode;
        const btn2d = document.getElementById("pca-toggle-2d");
        const btn3d = document.getElementById("pca-toggle-3d");
        const div2d = document.getElementById("pca-2d-canvas");
        const cvs3d = document.getElementById("pca-3d-canvas");

        if (mode === "2d") {
            if (btn2d) btn2d.className = "btn btn-primary btn-sm";
            if (btn3d) btn3d.className = "btn btn-secondary btn-sm";
            if (div2d) {
                div2d.classList.remove("is-hidden");
                div2d.style.display = "block";
            }
            if (cvs3d) {
                cvs3d.classList.add("is-hidden");
                cvs3d.style.display = "none";
            }
            this.render2D();
        } else {
            if (btn2d) btn2d.className = "btn btn-secondary btn-sm";
            if (btn3d) btn3d.className = "btn btn-primary btn-sm";
            if (div2d) {
                div2d.classList.add("is-hidden");
                div2d.style.display = "none";
            }
            if (cvs3d) {
                cvs3d.classList.remove("is-hidden");
                cvs3d.style.display = "block";
            }
            this.resize3DCanvas();
            this.render3D();
        }
    }

    setLoading(loading, message = "Computing projection...") {
        const overlay = document.getElementById("pca-loading-overlay");
        const textEl = document.getElementById("pca-loading-text");
        if (textEl && message) {
            textEl.textContent = message;
        }
        if (!overlay) return;
        if (loading) {
            overlay.classList.remove("is-hidden");
            overlay.style.display = "flex";
        } else {
            overlay.classList.add("is-hidden");
            overlay.style.display = "none";
        }
    }

    loadData(data, options = {}) {
        this.points = data.points || [];
        this.variance2d = data.explained_variance_2d || [];
        this.variance3d = data.explained_variance_3d || [];
        this.distribution = data.cluster_distribution || {};
        this.reductionMethod = String(
            data.reduction_method || (data.params && data.params.reduction_method) || "pca"
        ).trim().toLowerCase();
        this.reductionInfo = data.reduction_info || {};
        this.clusterLabelMap = (data && data.cluster_label_map && typeof data.cluster_label_map === "object")
            ? data.cluster_label_map
            : {};
        if (!options || !options.preserveVisibility) {
            this.hiddenSeriesKeys.clear();
        }

        if (this.mode === "2d") {
            this.render2D();
        } else {
            this.render3D();
        }
    }

    getAxisLabels() {
        if (this.reductionMethod === "tsne") {
            return {
                x2d: "t-SNE 1",
                y2d: "t-SNE 2",
                short2d: ["t-SNE1", "t-SNE2"],
                labels3d: ["t-SNE 1", "t-SNE 2", "t-SNE 3"],
                short3d: ["t-SNE1", "t-SNE2", "t-SNE3"]
            };
        }
        if (this.reductionMethod === "umap") {
            return {
                x2d: "UMAP 1",
                y2d: "UMAP 2",
                short2d: ["UMAP1", "UMAP2"],
                labels3d: ["UMAP 1", "UMAP 2", "UMAP 3"],
                short3d: ["UMAP1", "UMAP2", "UMAP3"]
            };
        }
        const v2 = this.variance2d || [];
        const v3 = this.variance3d || [];
        const fmtPct = (v) => (v !== undefined && v !== null) ? ` (${(Number(v) * 100).toFixed(1)}%)` : "";
        return {
            x2d: `PC 1 (${((Number(v2[0]) || 0) * 100).toFixed(1)}% var)`,
            y2d: `PC 2 (${((Number(v2[1]) || 0) * 100).toFixed(1)}% var)`,
            short2d: ["PC1", "PC2"],
            labels3d: [`PC1${fmtPct(v3[0])}`, `PC2${fmtPct(v3[1])}`, `PC3${fmtPct(v3[2])}`],
            short3d: ["PC1", "PC2", "PC3"]
        };
    }

    get3DPointCoords(pt) {
        return {
            x: Number(pt.x_3d !== undefined ? pt.x_3d : pt.x) || 0,
            y: Number(pt.y_3d !== undefined ? pt.y_3d : pt.y) || 0,
            z: Number(pt.z_3d !== undefined ? pt.z_3d : pt.z) || 0
        };
    }

    escapeHtml(val) {
        if (typeof SignalML !== "undefined" && typeof SignalML.escapeHtml === "function") {
            return SignalML.escapeHtml(val);
        }
        if (val === null || val === undefined) return "";
        return String(val)
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#39;");
    }

    getClusterColor(clusterId) {
        const p = typeof SignalML !== "undefined" ? SignalML.getThemePalette() : null;
        if (clusterId === -1) {
            return p ? p.textMuted : "#777b84"; // Outlier / Noise
        }
        const seriesColors = [
            "#0090ff", "#30a46c", "#ffc53d", "#e5484d",
            "#8e4ec6", "#00b8d9", "#f76b15", "#a0a7b4"
        ];
        return seriesColors[Math.abs(clusterId) % seriesColors.length];
    }

    getClusterDisplayName(clusterId, style = "full") {
        const cid = Number(clusterId);
        const mapped = this.clusterLabelMap && Object.prototype.hasOwnProperty.call(this.clusterLabelMap, String(cid))
            ? String(this.clusterLabelMap[String(cid)])
            : null;
        if (mapped) {
            const lower = mapped.toLowerCase();
            if (lower === "noise") {
                return style === "short" ? "Noise" : "Noise (Outliers)";
            }
            if (lower.endsWith(".noise")) {
                return style === "short" ? mapped : `Cluster ${mapped}`;
            }
            return `Cluster ${mapped}`;
        }
        if (cid === -1) {
            return style === "short" ? "Noise" : "Noise (Outliers)";
        }
        return `Cluster ${cid}`;
    }

    render2D() {
        if (!this.points || this.points.length === 0) return;

        if (this.chart2d && typeof this.chart2d.destroy === "function") {
            try {
                this.chart2d.destroy();
            } catch (e) {}
            this.chart2d = null;
        }

        const self = this;
        const axisLabels = this.getAxisLabels();

        // Group points by cluster (sorted numerically to match 3D legend order)
        const clustersMap = {};
        for (let pt of this.points) {
            const cid = pt.cluster;
            if (!clustersMap[cid]) clustersMap[cid] = [];
            clustersMap[cid].push({
                x: Number(pt.x_2d !== undefined ? pt.x_2d : pt.x) || 0,
                y: Number(pt.y_2d !== undefined ? pt.y_2d : pt.y) || 0,
                sample_id: pt.sample_id,
                input_id: pt.input_id,
                cluster: pt.cluster,
                cluster_path: pt.cluster_path,
                parent_cluster: pt.parent_cluster
            });
        }

        const seriesList = Object.keys(clustersMap).sort((a, b) => Number(a) - Number(b)).map(cid => {
            const clusterNum = Number(cid);
            const seriesKey = `cluster:${clusterNum}`;
            const name = this.getClusterDisplayName(clusterNum, "full");
            return {
                name: `${name} (${clustersMap[cid].length})`,
                color: this.getClusterColor(clusterNum),
                clusterId: clusterNum,
                seriesKey: seriesKey,
                visible: !this.hiddenSeriesKeys.has(seriesKey),
                data: clustersMap[cid]
            };
        });

        this.chart2d = Highcharts.chart("pca-2d-canvas", {
            chart: {
                type: "scatter",
                zoomType: "xy",
                animation: false
            },
            title: { text: null },
            xAxis: {
                title: {
                    text: axisLabels.x2d
                }
            },
            yAxis: {
                title: {
                    text: axisLabels.y2d
                }
            },
            legend: {
                itemStyle: { cursor: "pointer" }
            },
            tooltip: {
                formatter: function() {
                    const idLabel = this.point.input_id
                        ? `ID: ${self.escapeHtml(this.point.input_id)} (#${self.escapeHtml(this.point.sample_id)})`
                        : `Sample #${self.escapeHtml(this.point.sample_id)}`;
                    let s = `<b>${idLabel}</b><br/>`;
                    const clusterVal = this.point.cluster !== undefined ? this.point.cluster : this.series.userOptions.clusterId;
                    if (clusterVal !== undefined) {
                        const cLabel = this.point.cluster_path
                            ? `Cluster ${self.escapeHtml(this.point.cluster_path)}`
                            : self.escapeHtml(self.getClusterDisplayName(clusterVal, "short"));
                        s += `${cLabel}<br/>`;
                    }
                    if (this.point.parent_cluster !== undefined && this.point.parent_cluster !== null && this.point.parent_cluster !== "") {
                        s += `Parent: Cluster ${self.escapeHtml(this.point.parent_cluster)}<br/>`;
                    }
                    s += `${self.escapeHtml(axisLabels.short2d[0])}: ${this.x.toFixed(3)}, ${self.escapeHtml(axisLabels.short2d[1])}: ${this.y.toFixed(3)}<br/>`;
                    s += `<span style="color: var(--accent); font-size: 10px;">Click point to view group waveforms</span>`;
                    return s;
                }
            },
            plotOptions: {
                scatter: {
                    turboThreshold: 0,
                    animation: false,
                    marker: {
                        radius: 4,
                        states: { hover: { enabled: true } }
                    },
                    point: {
                        events: {
                            click: function() {
                                const cid = this.cluster !== undefined ? this.cluster : this.series.userOptions.clusterId;
                                if (self.onClusterClick && cid !== undefined) {
                                    self.onClusterClick(cid);
                                }
                            }
                        }
                    },
                    events: {
                        legendItemClick: function() {
                            const key = this.userOptions.seriesKey;
                            if (key) {
                                if (this.visible) {
                                    self.hiddenSeriesKeys.add(key);
                                } else {
                                    self.hiddenSeriesKeys.delete(key);
                                }
                            }
                            return true;
                        }
                    }
                }
            },
            series: seriesList
        });
    }

    get3DExportSpec() {
        const axisLabels = this.getAxisLabels();
        const methodNames = { pca: "PCA", tsne: "t-SNE", umap: "UMAP" };
        const methodTitle = methodNames[this.reductionMethod] || "PCA";
        const clusterCounts = {};
        const exportPoints = [];
        for (const pt of (this.points || [])) {
            const cid = Number(pt.cluster);
            clusterCounts[cid] = (clusterCounts[cid] || 0) + 1;
            const c = this.get3DPointCoords(pt);
            exportPoints.push({ x: c.x, y: c.y, z: c.z, group: cid });
        }
        const groups = Object.keys(clusterCounts).sort((a, b) => Number(a) - Number(b)).map((cidKey) => {
            const cid = Number(cidKey);
            const name = `${this.getClusterDisplayName(cid, "short")} (${clusterCounts[cidKey]})`;
            return {
                id: cid,
                name: name,
                color: this.getClusterColor(cid),
                hidden: this.hiddenSeriesKeys.has(`cluster:${cid}`)
            };
        });
        return {
            filename: `${this.reductionMethod || "pca"}_3d_projection`,
            title: `3D ${methodTitle} Projection`,
            subtitle: exportPoints.length ? `${exportPoints.length} samples` : "",
            axisLabels: axisLabels.labels3d,
            rotX: this.rotX,
            rotY: this.rotY,
            zoom: this.zoom,
            groups: groups,
            points: exportPoints
        };
    }

    setup3DCanvas() {
        this.canvas3d = document.getElementById("pca-3d-canvas");
        if (!this.canvas3d) return;
        this.ctx3d = this.canvas3d.getContext("2d");

        if (typeof SignalML !== "undefined" && SignalML.ChartExport && typeof SignalML.ChartExport.attachCanvas === "function") {
            SignalML.ChartExport.attachCanvas(this.canvas3d, () => this.get3DExportSpec());
        }

        if (typeof ResizeObserver !== "undefined" && this.container) {
            this._ro = new ResizeObserver(() => {
                if (this.mode === "3d") {
                    this.resize3DCanvas();
                    this.render3D();
                } else if (this.chart2d && typeof this.chart2d.reflow === "function") {
                    this.chart2d.reflow();
                }
            });
            this._ro.observe(this.container);
        }

        let dragMoved = false;
        this.canvas3d.addEventListener("mousedown", (e) => {
            const rect = this.canvas3d.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;
            if (this.get3DLegendHit(mx, my)) {
                this.isDragging = false;
                dragMoved = false;
                this.handle3DClick(e);
                return;
            }
            this.isDragging = true;
            dragMoved = false;
            this.lastMouseX = e.clientX;
            this.lastMouseY = e.clientY;
            this.canvas3d.style.cursor = "grabbing";
        });

        if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
            window.addEventListener("mouseup", (e) => {
                if (this.isDragging && !dragMoved && e.target === this.canvas3d) {
                    this.handle3DClick(e);
                }
                this.isDragging = false;
                if (this.canvas3d) this.canvas3d.style.cursor = "grab";
            });
        }

        this.canvas3d.addEventListener("mousemove", (e) => {
            if (this.isDragging) {
                const dx = e.clientX - this.lastMouseX;
                const dy = e.clientY - this.lastMouseY;
                if (Math.abs(dx) > 2 || Math.abs(dy) > 2) dragMoved = true;
                this.rotY += dx * 0.01;
                this.rotX = Math.max(-1.45, Math.min(1.45, this.rotX + dy * 0.01));
                this.lastMouseX = e.clientX;
                this.lastMouseY = e.clientY;
                this.render3D();
            } else {
                this.check3DHover(e);
            }
        });

        this.canvas3d.addEventListener("wheel", (e) => {
            e.preventDefault();
            this.zoom *= e.deltaY < 0 ? 1.1 : 0.9;
            this.zoom = Math.max(0.3, Math.min(this.zoom, 4.5));
            this.render3D();
        }, { passive: false });
    }

    resize3DCanvas() {
        if (!this.canvas3d) return;
        const parent = this.container || this.canvas3d.parentElement;
        const rect = parent ? parent.getBoundingClientRect() : this.canvas3d.getBoundingClientRect();
        const w = Math.max(320, Math.round(rect.width || this.canvas3d.clientWidth || 800));
        const h = Math.max(360, Math.round(rect.height || this.canvas3d.clientHeight || 500));
        const dpr = window.devicePixelRatio || 1;
        this._cssWidth = w;
        this._cssHeight = h;
        this.canvas3d.style.width = w + "px";
        this.canvas3d.style.height = h + "px";
        this.canvas3d.width = Math.round(w * dpr);
        this.canvas3d.height = Math.round(h * dpr);
        if (this.ctx3d) {
            this.ctx3d.setTransform(dpr, 0, 0, dpr, 0, 0);
        }
    }

    render3D() {
        if (!this.ctx3d || !this.canvas3d) return;
        if (!this._cssWidth || !this._cssHeight) {
            this.resize3DCanvas();
        }
        const ctx = this.ctx3d;
        const w = this._cssWidth || this.canvas3d.width;
        const h = this._cssHeight || this.canvas3d.height;
        ctx.clearRect(0, 0, w, h);

        const palette = typeof SignalML !== "undefined" ? SignalML.getThemePalette() : null;
        const theme = typeof SignalML !== "undefined" ? SignalML.getTheme() : "dark";

        const cx = w * 0.5;
        const cy = h * 0.53;
        const scale = Math.min(w, h) * 0.30 * this.zoom;

        const cosX = Math.cos(this.rotX);
        const sinX = Math.sin(this.rotX);
        const cosY = Math.cos(this.rotY);
        const sinY = Math.sin(this.rotY);

        const projectCoord = (x, y, z) => {
            const x1 = x * cosY + z * sinY;
            const y1 = y;
            const z1 = -x * sinY + z * cosY;
            const x2 = x1;
            const y2 = y1 * cosX - z1 * sinX;
            const z2 = y1 * sinX + z1 * cosX;
            // Subtle perspective factor so 3D depth feels natural without distortion
            const persp = 1.0 / (1.0 - Math.max(-0.6, Math.min(0.6, z2 * 0.18)));
            return {
                sx: cx + x2 * scale * persp,
                sy: cy - y2 * scale * persp,
                depth: z2
            };
        };

        // 1. Draw subtle 3D floor grid at y = -1.0
        ctx.save();
        ctx.lineWidth = 1;
        ctx.strokeStyle = palette ? palette.borderSubtle : "rgba(128,128,128,0.16)";
        const gridTicks = [-1.0, -0.5, 0.0, 0.5, 1.0];
        for (const g of gridTicks) {
            const a1 = projectCoord(g, -1.0, -1.0);
            const a2 = projectCoord(g, -1.0, 1.0);
            ctx.beginPath();
            ctx.moveTo(a1.sx, a1.sy);
            ctx.lineTo(a2.sx, a2.sy);
            ctx.stroke();

            const b1 = projectCoord(-1.0, -1.0, g);
            const b2 = projectCoord(1.0, -1.0, g);
            ctx.beginPath();
            ctx.moveTo(b1.sx, b1.sy);
            ctx.lineTo(b2.sx, b2.sy);
            ctx.stroke();
        }
        ctx.restore();

        // 2. Draw 3D coordinate axes through origin (0, 0, 0)
        const axisLabels = this.getAxisLabels();
        const axisLen = 1.18;
        const axes = [
            { label: axisLabels.labels3d[0], x: axisLen, y: 0, z: 0, color: "#0090ff" },
            { label: axisLabels.labels3d[1], x: 0, y: axisLen, z: 0, color: "#30a46c" },
            { label: axisLabels.labels3d[2], x: 0, y: 0, z: axisLen, color: "#ffc53d" }
        ];

        const origin = projectCoord(0, 0, 0);
        ctx.save();
        ctx.font = '500 11px "JetBrains Mono", monospace';
        axes.forEach(a => {
            const neg = projectCoord(-a.x * 0.85, -a.y * 0.85, -a.z * 0.85);
            const end = projectCoord(a.x, a.y, a.z);

            ctx.beginPath();
            ctx.setLineDash([3, 3]);
            ctx.moveTo(neg.sx, neg.sy);
            ctx.lineTo(origin.sx, origin.sy);
            ctx.strokeStyle = palette ? palette.borderDefault : "rgba(128,128,128,0.35)";
            ctx.lineWidth = 1;
            ctx.stroke();

            ctx.beginPath();
            ctx.setLineDash([]);
            ctx.moveTo(origin.sx, origin.sy);
            ctx.lineTo(end.sx, end.sy);
            ctx.strokeStyle = a.color;
            ctx.lineWidth = 1.5;
            ctx.stroke();

            ctx.fillStyle = palette ? palette.textSecondary : "#b0b4ba";
            ctx.fillText(a.label, end.sx + 6, end.sy + 4);
        });
        ctx.restore();

        if (!this.points || this.points.length === 0) {
            ctx.save();
            ctx.font = '500 13px "Inter", sans-serif';
            ctx.fillStyle = palette ? palette.textMuted : "#777b84";
            ctx.textAlign = "center";
            ctx.fillText("Run clustering & projection to project samples in 3D space", cx, 32);
            ctx.restore();
            this.projectedPoints = [];
            return;
        }

        // 3. Normalize 3D point cloud into [-1, 1]^3 so any projection scale fits the 3D cube cleanly
        let sumX = 0, sumY = 0, sumZ = 0;
        const n = this.points.length;
        for (let pt of this.points) {
            const c = this.get3DPointCoords(pt);
            sumX += c.x;
            sumY += c.y;
            sumZ += c.z;
        }
        const meanX = sumX / n;
        const meanY = sumY / n;
        const meanZ = sumZ / n;

        let maxSpan = 1e-6;
        for (let pt of this.points) {
            const c = this.get3DPointCoords(pt);
            const dx = Math.abs(c.x - meanX);
            const dy = Math.abs(c.y - meanY);
            const dz = Math.abs(c.z - meanZ);
            if (dx > maxSpan) maxSpan = dx;
            if (dy > maxSpan) maxSpan = dy;
            if (dz > maxSpan) maxSpan = dz;
        }

        const projected = [];
        const clusterCounts = {};
        for (let pt of this.points) {
            const cid = pt.cluster;
            clusterCounts[cid] = (clusterCounts[cid] || 0) + 1;

            const ptSeriesKey = `cluster:${Number(cid)}`;
            if (this.hiddenSeriesKeys.has(ptSeriesKey)) {
                continue;
            }

            const c = this.get3DPointCoords(pt);
            const nx = (c.x - meanX) / maxSpan;
            const ny = (c.y - meanY) / maxSpan;
            const nz = (c.z - meanZ) / maxSpan;

            const proj = projectCoord(nx, ny, nz);
            projected.push({
                pt: pt,
                sx: proj.sx,
                sy: proj.sy,
                depth: proj.depth
            });
        }

        // Sort back-to-front by depth for proper painter's algorithm occlusion
        projected.sort((a, b) => a.depth - b.depth);

        const strokeColor = theme === "light" ? "rgba(255,255,255,0.85)" : "rgba(17,17,19,0.85)";
        for (let p of projected) {
            const radius = Math.max(3.5, Math.min(6.0, 4.5 + p.depth * 1.0));
            ctx.beginPath();
            ctx.arc(p.sx, p.sy, radius, 0, Math.PI * 2);
            ctx.fillStyle = this.getClusterColor(p.pt.cluster);
            ctx.fill();
            ctx.lineWidth = 1;
            ctx.strokeStyle = strokeColor;
            ctx.stroke();
        }

        // 4. Draw interactive toggleable legend in top-left corner
        this.legendHitboxes3d = [];
        ctx.save();
        ctx.font = '500 11px "Inter", sans-serif';
        let legendY = 22;
        const drawLegendItem = (label, color, key) => {
            const isHidden = this.hiddenSeriesKeys.has(key);
            const textWidth = ctx.measureText(label).width;
            this.legendHitboxes3d.push({
                x: 12,
                y: legendY - 12,
                w: 24 + textWidth,
                h: 16,
                key: key
            });

            ctx.save();
            if (isHidden) ctx.globalAlpha = 0.35;
            ctx.beginPath();
            ctx.arc(20, legendY - 4, 4.5, 0, Math.PI * 2);
            ctx.fillStyle = color;
            ctx.fill();
            ctx.fillStyle = isHidden
                ? (palette ? palette.textMuted : "#777b84")
                : (palette ? palette.textSecondary : "#b0b4ba");
            ctx.fillText(label, 30, legendY);
            if (isHidden) {
                ctx.beginPath();
                ctx.moveTo(30, legendY - 3.5);
                ctx.lineTo(30 + textWidth, legendY - 3.5);
                ctx.strokeStyle = palette ? palette.textMuted : "#777b84";
                ctx.lineWidth = 1;
                ctx.stroke();
            }
            ctx.restore();
            legendY += 18;
        };

        const clusterKeys = Object.keys(clusterCounts).sort((a, b) => Number(a) - Number(b));
        for (const cidKey of clusterKeys) {
            const cid = Number(cidKey);
            const label = `${this.getClusterDisplayName(cid, "short")} (${clusterCounts[cidKey]})`;
            drawLegendItem(label, this.getClusterColor(cid), `cluster:${cid}`);
        }
        ctx.restore();

        this.projectedPoints = projected;
    }

    get3DLegendHit(mx, my) {
        if (!this.legendHitboxes3d) return null;
        for (const box of this.legendHitboxes3d) {
            if (mx >= box.x && mx <= box.x + box.w && my >= box.y && my <= box.y + box.h) {
                return box;
            }
        }
        return null;
    }

    handle3DClick(e) {
        if (!this.canvas3d) return;
        const rect = this.canvas3d.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const my = e.clientY - rect.top;

        const legendHit = this.get3DLegendHit(mx, my);
        if (legendHit) {
            if (this.hiddenSeriesKeys.has(legendHit.key)) {
                this.hiddenSeriesKeys.delete(legendHit.key);
            } else {
                this.hiddenSeriesKeys.add(legendHit.key);
            }
            this.render3D();
            return;
        }

        if (!this.projectedPoints || !this.onClusterClick) return;
        for (let i = this.projectedPoints.length - 1; i >= 0; i--) {
            const p = this.projectedPoints[i];
            if (Math.hypot(p.sx - mx, p.sy - my) < 8) {
                this.onClusterClick(p.pt.cluster);
                return;
            }
        }
    }

    check3DHover(e) {
        if (!this.canvas3d) return;
        const rect = this.canvas3d.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const my = e.clientY - rect.top;
        const tooltip = document.getElementById("pca-tooltip");

        if (this.get3DLegendHit(mx, my)) {
            this.canvas3d.style.cursor = "pointer";
            if (tooltip) {
                tooltip.classList.add("is-hidden");
                tooltip.style.display = "none";
            }
            return;
        }

        if (!this.projectedPoints) return;

        let hit = null;
        for (let i = this.projectedPoints.length - 1; i >= 0; i--) {
            const p = this.projectedPoints[i];
            if (Math.hypot(p.sx - mx, p.sy - my) < 7) {
                hit = p;
                break;
            }
        }

        if (hit && tooltip) {
            this.canvas3d.style.cursor = "pointer";
            tooltip.classList.remove("is-hidden");
            tooltip.style.display = "block";
            tooltip.style.left = `${Math.min(mx + 14, (this._cssWidth || 600) - 180)}px`;
            tooltip.style.top = `${Math.max(10, my + 10)}px`;
            const idLabel = hit.pt.input_id
                ? `ID: ${this.escapeHtml(hit.pt.input_id)} (#${this.escapeHtml(hit.pt.sample_id)})`
                : `Sample #${this.escapeHtml(hit.pt.sample_id)}`;
            const coords = this.get3DPointCoords(hit.pt);
            const axisLabels = this.getAxisLabels();
            const clusterLine = hit.pt.cluster_path
                ? `Cluster ${this.escapeHtml(hit.pt.cluster_path)}`
                : this.escapeHtml(this.getClusterDisplayName(hit.pt.cluster, "short"));
            const parentLine = (hit.pt.parent_cluster !== undefined && hit.pt.parent_cluster !== null && hit.pt.parent_cluster !== "")
                ? `<div class="text-muted text-micro">Parent: Cluster ${this.escapeHtml(hit.pt.parent_cluster)}</div>`
                : "";
            tooltip.innerHTML = `
                <div class="fw-600">${idLabel}</div>
                <div class="text-secondary">${clusterLine}</div>
                ${parentLine}
                <div class="mono text-micro text-muted">${this.escapeHtml(axisLabels.short3d[0])}: ${coords.x.toFixed(2)}, ${this.escapeHtml(axisLabels.short3d[1])}: ${coords.y.toFixed(2)}, ${this.escapeHtml(axisLabels.short3d[2])}: ${coords.z.toFixed(2)}</div>
                <div class="text-accent text-micro mt-1">Click to inspect cluster waveforms</div>
            `;
        } else if (tooltip) {
            if (!this.isDragging && this.canvas3d) this.canvas3d.style.cursor = "grab";
            tooltip.classList.add("is-hidden");
            tooltip.style.display = "none";
        }
    }
}

window.PCAVisualizer = PCAVisualizer;
