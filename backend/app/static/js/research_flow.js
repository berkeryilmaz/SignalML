/* ============================================================================
 * SignalML — Research Flow & Signal Lineage Studio
 * 100% offline SVG DAG visualization, parameter provenance recipes,
 * academic Methods export (Markdown / JSON), and 1:1 raw signal export.
 * ============================================================================ */

(function () {
    "use strict";

    const SVG_NS = "http://www.w3.org/2000/svg";
    const VALID_LINEAGE_TYPES = new Set(["clustering", "dataset", "feature", "training_run", "model"]);

    const STAGE_TITLES = {
        0: "Stage 0 · Raw File",
        1: "Stage 1 · Raw Dataset",
        2: "Stage 2 · Processing / Split / Balance / Shuffle",
        3: "Stage 3 · Model Architecture",
        4: "Stage 4 · Model Training",
        5: "Stage 5 · Feature Extraction",
        6: "Stage 6 · Clustering",
    };

    const NODE_KIND_COLORS = {
        raw_file: "#80838d",
        raw_dataset: "#0090ff",
        signal_processing: "#00b8d9",
        split: "#f76b15",
        balance: "#ffc53d",
        shuffle: "#12a594",
        workflow_dataset: "#3b9eff",
        model: "#8e4ec6",
        training_run: "#b066ff",
        feature_extraction: "#30a46c",
        feature_dataset: "#218358",
        clustering: "#e5484d",
        subclustering: "#ff6369",
        merged_clustering: "#d6409f",
    };

    const state = {
        projectId: null,
        mode: "overview", // "overview" | "isolated"
        projectFlow: null,
        activeLineage: null,
        activeExperimentRecord: null,
        activeEntityType: null,
        activeEntityId: null,
        selectedNodeId: null,
        activeTab: "recipe",
        reportLang: "en",
        methodsViewMode: "paper", // "paper" | "markdown"
        recordViewMode: "structured", // "structured" | "markdown"
        paperPrintMode: false,
        includeModelArtifact: false,
        includeDimReduction: false,
        waveformLayout: "overlay", // "overlay" | "grid"
        waveformGridCols: 2, // 1..12
        waveformGridSharedY: true,
        waveformStats: ["mean"], // non-empty subset of ["mean", "median", "mode"]
        waveformShowStd: false,
        waveformPrefsByCluster: {},
        waveformFigureRegistry: {},
        // SVG layout & viewport state
        layout: {
            width: 900,
            height: 460,
            nodes: [],
            edges: [],
            columns: [],
        },
        view: {
            scale: 1,
            tx: 24,
            ty: 24,
        },
        panning: {
            active: false,
            startX: 0,
            startY: 0,
            origTx: 0,
            origTy: 0,
            moved: false,
        },
        // Raw signal trace state
        stagesInfo: null,
        clusterCounts: null,
        clusterLabelMap: {},
        selectedExportClusters: new Set(),
        exportAllClusters: true,
        lastDagClick: { nodeId: null, time: 0 },
        lastDagDblClick: { nodeId: null, time: 0 },
    };

    /* ------------------------------------------------------------------------
     * Helpers
     * ------------------------------------------------------------------------ */

    function buildRecordQueryParams(extraParams = {}) {
        const params = [];
        Object.entries(extraParams || {}).forEach(([k, v]) => {
            if (v !== undefined && v !== null) {
                params.push(`${encodeURIComponent(k)}=${encodeURIComponent(String(v))}`);
            }
        });
        params.push(`lang=${encodeURIComponent(state.reportLang || "en")}`);
        params.push(`include_model_artifact=${state.includeModelArtifact ? "true" : "false"}`);
        params.push(`include_dim_reduction=${state.includeDimReduction ? "true" : "false"}`);
        params.push(`waveform_layout=${encodeURIComponent(state.waveformLayout || "overlay")}`);
        params.push(`waveform_grid_cols=${encodeURIComponent(String(state.waveformGridCols || 2))}`);
        params.push(`waveform_shared_y=${state.waveformGridSharedY ? "true" : "false"}`);
        params.push(`waveform_stats=${encodeURIComponent(normalizeWaveformStats(state.waveformStats).join(","))}`);
        params.push(`waveform_show_std=${state.waveformShowStd ? "true" : "false"}`);
        return params.join("&");
    }

    function esc(val) {
        if (typeof SignalML !== "undefined" && typeof SignalML.escapeHtml === "function") {
            return SignalML.escapeHtml(val);
        }
        return String(val ?? "")
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#39;");
    }

    function getActiveProjectId() {
        if (typeof SignalML !== "undefined" && SignalML) {
            if (typeof SignalML.getActiveProjectId === "function") return SignalML.getActiveProjectId();
            if (typeof SignalML.getProjectId === "function") return SignalML.getProjectId();
            if (SignalML.currentProjectId) return SignalML.currentProjectId;
        }
        try {
            return localStorage.getItem("signalml_active_project") || "default-project";
        } catch (_) {
            return "default-project";
        }
    }

    function getPalette(forceTheme) {
        if (typeof SignalML !== "undefined" && typeof SignalML.getThemePalette === "function") {
            return SignalML.getThemePalette(forceTheme);
        }
        const light = forceTheme === "light" || document.documentElement.getAttribute("data-theme") === "light";
        return light
            ? {
                theme: "light",
                surface1: "#fcfcfd",
                surface2: "#f9f9fb",
                surface3: "#f0f0f3",
                borderSubtle: "#e8e8ec",
                borderDefault: "#d9d9e0",
                borderStrong: "#cdced6",
                textPrimary: "#1c2024",
                textSecondary: "#60646c",
                textMuted: "#80838d",
                accent: "#0090ff",
                accentSubtle: "#e6f4fe",
                canvasDot: "#dcdde3",
            }
            : {
                theme: "dark",
                surface1: "#111113",
                surface2: "#18191b",
                surface3: "#212225",
                borderSubtle: "#272a2d",
                borderDefault: "#363a3f",
                borderStrong: "#43484e",
                textPrimary: "#edeef0",
                textSecondary: "#b0b4ba",
                textMuted: "#777b84",
                accent: "#0090ff",
                accentSubtle: "#0d2847",
                canvasDot: "#2a2d31",
            };
    }

    function iconHtml(name, cls) {
        if (typeof SignalML !== "undefined" && typeof SignalML.icon === "function") {
            return SignalML.icon(name, cls || "");
        }
        return "";
    }

    function toast(msg, type) {
        if (typeof SignalML !== "undefined" && typeof SignalML.toast === "function") {
            SignalML.toast(msg, type || "info");
        }
    }

    function formatTimestamp(ts) {
        if (!ts) return "—";
        try {
            const d = new Date(ts);
            if (Number.isNaN(d.getTime())) return String(ts);
            return d.toLocaleString(undefined, {
                year: "numeric",
                month: "short",
                day: "2-digit",
                hour: "2-digit",
                minute: "2-digit",
            });
        } catch (_) {
            return String(ts);
        }
    }

    function truncateText(text, maxLen) {
        const s = String(text ?? "");
        if (s.length <= maxLen) return s;
        return s.slice(0, Math.max(1, maxLen - 1)) + "…";
    }

    function getStageTitle(stageNum) {
        if (Object.prototype.hasOwnProperty.call(STAGE_TITLES, stageNum)) {
            return STAGE_TITLES[stageNum];
        }
        if (stageNum >= 7) {
            return `Stage ${stageNum} · Sub-Cluster / Merge`;
        }
        return `Stage ${stageNum}`;
    }

    function getNodeAccent(nodeKind) {
        return NODE_KIND_COLORS[nodeKind] || "#0090ff";
    }

    function formatValueCompact(val) {
        if (val === null || val === undefined) return "—";
        if (typeof val === "boolean") return val ? "true" : "false";
        if (typeof val === "number") {
            if (!Number.isFinite(val)) return String(val);
            if (Number.isInteger(val)) return val.toLocaleString("en-US");
            if (Math.abs(val) > 0 && Math.abs(val) < 0.001) return val.toExponential(3);
            return Number(val.toFixed(4)).toString();
        }
        if (Array.isArray(val)) {
            if (val.length === 0) return "[]";
            if (val.every((x) => typeof x !== "object" || x === null)) {
                return val.join(", ");
            }
            return JSON.stringify(val, null, 2);
        }
        if (typeof val === "object") {
            return JSON.stringify(val, null, 2);
        }
        return String(val);
    }

    function getDirectPageLinks(node) {
        if (!node) return [];
        const et = node.entity_type;
        const eid = node.entity_id;
        if (et === "clustering" && eid) {
            return [
                {
                    label: "Open in Clustering",
                    href: `/clustering?clustering_id=${encodeURIComponent(eid)}`,
                    icon: "orbit",
                },
                {
                    label: "Open in Pivot & Charts",
                    href: `/cluster-analysis?clustering_id=${encodeURIComponent(eid)}`,
                    icon: "table-2",
                },
            ];
        }
        if (et === "dataset") {
            return [
                { label: "Open Data Manager", href: "/data-manager", icon: "hard-drive" },
                ...(node.node_kind === "signal_processing"
                    ? [{ label: "Signal Processing", href: "/signal-processing", icon: "sliders-horizontal" }]
                    : []),
            ];
        }
        if (et === "model") {
            return [{ label: "Open NN Builder", href: "/nn-builder", icon: "network" }];
        }
        if (et === "training_run") {
            return [{ label: "Open Training", href: "/training", icon: "activity" }];
        }
        if (et === "feature") {
            return [{ label: "Open Feature Extraction", href: "/feature-extraction", icon: "layers" }];
        }
        return [];
    }

    /* ------------------------------------------------------------------------
     * Data Loading
     * ------------------------------------------------------------------------ */

    async function loadProjectFlow(options = {}) {
        const projectId = getActiveProjectId();
        state.projectId = projectId;

        const emptyEl = document.getElementById("rf-empty-state");
        const wsEl = document.getElementById("rf-workspace");

        try {
            const flow = await SignalML.api(`/api/lineage/project/${encodeURIComponent(projectId)}`);
            state.projectFlow = flow;
            renderKpiStrip(flow.summary || {});

            const nodes = Array.isArray(flow.nodes) ? flow.nodes : [];
            if (nodes.length === 0) {
                if (emptyEl) emptyEl.style.display = "block";
                if (wsEl) wsEl.style.display = "none";
                populateEntityDropdown(flow);
                return;
            }

            if (emptyEl) emptyEl.style.display = "none";
            if (wsEl) wsEl.style.display = "block";

            populateEntityDropdown(flow);

            // Determine initial target entity from options or URL query params
            const urlParams = new URLSearchParams(window.location.search);
            const qpType = options.entityType || urlParams.get("entity_type");
            const qpId = options.entityId || urlParams.get("entity_id");

            let chosenType = null;
            let chosenId = null;

            if (qpType && qpId && VALID_LINEAGE_TYPES.has(String(qpType).toLowerCase())) {
                const candidateNodeId = `${String(qpType).toLowerCase()}:${qpId}`;
                if (nodes.some((n) => n.id === candidateNodeId)) {
                    chosenType = String(qpType).toLowerCase();
                    chosenId = qpId;
                    if (!options.keepMode) {
                        state.mode = "isolated";
                    }
                }
            }

            if (!chosenType && state.activeEntityType && state.activeEntityId) {
                const prevId = `${state.activeEntityType}:${state.activeEntityId}`;
                if (nodes.some((n) => n.id === prevId)) {
                    chosenType = state.activeEntityType;
                    chosenId = state.activeEntityId;
                }
            }

            if (!chosenType) {
                // Default to most recent focus target or most recent clustering/dataset
                const targets = Array.isArray(flow.focus_targets) ? flow.focus_targets : [];
                if (targets.length > 0) {
                    chosenType = targets[0].entity_type;
                    chosenId = targets[0].entity_id;
                } else {
                    const fallback = nodes.find((n) => VALID_LINEAGE_TYPES.has(n.entity_type));
                    if (fallback) {
                        chosenType = fallback.entity_type;
                        chosenId = fallback.entity_id;
                    }
                }
            }

            syncModeButtonsUI();

            if (chosenType && chosenId) {
                setDropdownValue(chosenType, chosenId);
                await selectTargetEntity(chosenType, chosenId, { autoFit: true });
            } else {
                state.activeEntityType = null;
                state.activeEntityId = null;
                state.activeLineage = null;
                state.activeExperimentRecord = null;
                state.selectedNodeId = null;
                renderActiveGraph(true);
                renderInspector(null);
                renderAllTabs();
            }
        } catch (err) {
            toast(`Failed to load research flow: ${err.message}`, "error");
            if (emptyEl) emptyEl.style.display = "block";
            if (wsEl) wsEl.style.display = "none";
        }
    }

    function populateEntityDropdown(flow) {
        const sel = document.getElementById("rf-entity-select");
        if (!sel) return;
        const nodes = Array.isArray(flow && flow.nodes) ? flow.nodes : [];

        const sortNewest = (a, b) => String(b.created_at || "").localeCompare(String(a.created_at || ""));
        const clusterings = nodes.filter((n) => n.entity_type === "clustering").sort(sortNewest);
        const datasets = nodes.filter((n) => n.entity_type === "dataset").sort(sortNewest);
        const featuresAndModels = nodes
            .filter((n) => n.entity_type === "feature" || n.entity_type === "model" || n.entity_type === "training_run")
            .sort(sortNewest);

        if (clusterings.length === 0 && datasets.length === 0 && featuresAndModels.length === 0) {
            sel.innerHTML = `<option value="">No entities in project</option>`;
            return;
        }

        const buildOptions = (arr) =>
            arr
                .map((n) => {
                    const val = `${n.entity_type}:${n.entity_id}`;
                    const text = `${n.label}${n.subtitle ? " — " + n.subtitle : ""}`;
                    return `<option value="${esc(val)}">${esc(truncateText(text, 72))}</option>`;
                })
                .join("");

        let html = "";
        if (clusterings.length > 0) {
            html += `<optgroup label="Clusterings (${clusterings.length})">${buildOptions(clusterings)}</optgroup>`;
        }
        if (datasets.length > 0) {
            html += `<optgroup label="Datasets (${datasets.length})">${buildOptions(datasets)}</optgroup>`;
        }
        if (featuresAndModels.length > 0) {
            html += `<optgroup label="Features &amp; Models (${featuresAndModels.length})">${buildOptions(featuresAndModels)}</optgroup>`;
        }
        sel.innerHTML = html;
    }

    function setDropdownValue(entityType, entityId) {
        const sel = document.getElementById("rf-entity-select");
        if (!sel || !entityType || !entityId) return;
        const val = `${entityType}:${entityId}`;
        if (Array.from(sel.options).some((o) => o.value === val)) {
            sel.value = val;
        }
    }

    async function selectTargetEntity(entityType, entityId, options = {}) {
        if (!entityType || !entityId || !VALID_LINEAGE_TYPES.has(entityType)) return;
        state.activeEntityType = entityType;
        state.activeEntityId = entityId;
        state.selectedNodeId = `${entityType}:${entityId}`;
        setDropdownValue(entityType, entityId);

        const langQ = encodeURIComponent(state.reportLang || "en");
        const recQ = buildRecordQueryParams();
        const etEnc = encodeURIComponent(entityType);
        const eidEnc = encodeURIComponent(entityId);

        const [lineageRes, recordRes] = await Promise.allSettled([
            SignalML.api(`/api/lineage/entity/${etEnc}/${eidEnc}?lang=${langQ}`),
            SignalML.api(`/api/lineage/entity/${etEnc}/${eidEnc}/experiment-record?${recQ}`),
        ]);

        if (state.activeEntityType !== entityType || state.activeEntityId !== entityId) return;

        if (lineageRes.status === "fulfilled") {
            state.activeLineage = lineageRes.value;
        } else {
            toast(`Failed to load entity lineage: ${lineageRes.reason?.message || "Unknown error"}`, "error");
            state.activeLineage = null;
        }

        if (recordRes.status === "fulfilled") {
            state.activeExperimentRecord = recordRes.value;
        } else {
            state.activeExperimentRecord = null;
        }

        state.stagesInfo = null;
        state.clusterCounts = null;
        state.clusterLabelMap = {};
        state.selectedExportClusters = new Set();
        state.exportAllClusters = true;

        renderActiveGraph(Boolean(options.autoFit));
        const node = findNodeInCurrentGraph(state.selectedNodeId) || (state.activeLineage && state.activeLineage.target_node) || null;
        renderInspector(node);
        renderAllTabs();

        if (entityType === "clustering") {
            await loadClusteringStages(entityId);
        }
    }

    async function setReportLanguage(lang) {
        const norm = lang === "tr" ? "tr" : "en";
        state.reportLang = norm;

        document.querySelectorAll("[data-rf-lang]").forEach((btn) => {
            const active = btn.getAttribute("data-rf-lang") === norm;
            btn.classList.toggle("btn-primary", active);
            btn.classList.toggle("btn-ghost", !active);
            btn.setAttribute("aria-pressed", active ? "true" : "false");
        });

        if (!state.activeEntityType || !state.activeEntityId) {
            renderMethodsTab();
            renderExperimentRecordTab();
            return;
        }

        const et = state.activeEntityType;
        const eid = state.activeEntityId;
        const langQ = encodeURIComponent(norm);
        const recQ = buildRecordQueryParams();
        const etEnc = encodeURIComponent(et);
        const eidEnc = encodeURIComponent(eid);

        const [lineageRes, recordRes] = await Promise.allSettled([
            SignalML.api(`/api/lineage/entity/${etEnc}/${eidEnc}?lang=${langQ}`),
            SignalML.api(`/api/lineage/entity/${etEnc}/${eidEnc}/experiment-record?${recQ}`),
        ]);

        if (state.activeEntityType !== et || state.activeEntityId !== eid || state.reportLang !== norm) return;

        if (lineageRes.status === "fulfilled") {
            state.activeLineage = lineageRes.value;
        }
        if (recordRes.status === "fulfilled") {
            state.activeExperimentRecord = recordRes.value;
        }

        renderRecipeTab();
        renderMethodsTab();
        renderExperimentRecordTab();
    }

    async function reloadExperimentRecord() {
        if (!state.activeEntityType || !state.activeEntityId) {
            renderExperimentRecordTab();
            return;
        }
        const et = state.activeEntityType;
        const eid = state.activeEntityId;
        const etEnc = encodeURIComponent(et);
        const eidEnc = encodeURIComponent(eid);
        try {
            const rec = await SignalML.api(
                `/api/lineage/entity/${etEnc}/${eidEnc}/experiment-record?${buildRecordQueryParams()}`
            );
            if (state.activeEntityType !== et || state.activeEntityId !== eid) return;
            state.activeExperimentRecord = rec;
        } catch (err) {
            if (state.activeEntityType !== et || state.activeEntityId !== eid) return;
            toast(`Failed to reload experiment record: ${err.message || "Unknown error"}`, "error");
        }
        renderExperimentRecordTab();
    }

    async function loadClusteringStages(clusteringId) {
        const container = document.getElementById("rf-raw-trace-content");
        if (container) {
            container.innerHTML = `<div class="text-sm text-muted">Tracing root raw signal alignment...</div>`;
        }
        try {
            const [stagesRes, detailRes] = await Promise.all([
                SignalML.api(`/api/lineage/clustering/${encodeURIComponent(clusteringId)}/stages`),
                SignalML.api(`/api/clustering/${encodeURIComponent(clusteringId)}`).catch(() => null),
            ]);
            if (state.activeEntityType !== "clustering" || state.activeEntityId !== clusteringId) return;
            state.stagesInfo = stagesRes;
            state.clusterCounts = (detailRes && detailRes.cluster_distribution) || null;
            state.clusterLabelMap = (detailRes && detailRes.cluster_label_map && typeof detailRes.cluster_label_map === "object")
                ? detailRes.cluster_label_map
                : {};
            state.exportAllClusters = true;
            state.selectedExportClusters = new Set(
                state.clusterCounts ? Object.keys(state.clusterCounts).map((k) => Number(k)) : []
            );
            renderRawTraceTab();
        } catch (err) {
            if (state.activeEntityType !== "clustering" || state.activeEntityId !== clusteringId) return;
            state.stagesInfo = { error: err.message };
            renderRawTraceTab();
        }
    }

    /* ------------------------------------------------------------------------
     * KPI Strip & Mode Toggle
     * ------------------------------------------------------------------------ */

    function renderKpiStrip(summary) {
        const strip = document.getElementById("rf-kpi-strip");
        if (!strip) return;
        const modelsAndRuns = Number(summary.model_count || 0) + Number(summary.training_run_count || 0);
        const items = [
            { label: "Raw Files", count: summary.raw_file_count || 0, color: NODE_KIND_COLORS.raw_file },
            { label: "Datasets", count: summary.dataset_count || 0, color: NODE_KIND_COLORS.raw_dataset },
            { label: "Models / Trainings", count: modelsAndRuns, color: NODE_KIND_COLORS.model },
            { label: "Features", count: summary.feature_count || 0, color: NODE_KIND_COLORS.feature_extraction },
            { label: "Clusterings", count: summary.clustering_count || 0, color: NODE_KIND_COLORS.clustering },
        ];
        strip.innerHTML = items
            .map(
                (it) => `
                <div class="rf-kpi-pill">
                    <span class="rf-kpi-dot" style="background: ${it.color};"></span>
                    <span>${esc(it.label)}</span>
                    <strong>${Number(it.count).toLocaleString("en-US")}</strong>
                </div>
            `
            )
            .join("");
    }

    function syncModeButtonsUI() {
        const ovBtn = document.getElementById("rf-mode-overview-btn");
        const isoBtn = document.getElementById("rf-mode-isolated-btn");
        const isIso = state.mode === "isolated";
        if (ovBtn) {
            ovBtn.classList.toggle("btn-primary", !isIso);
            ovBtn.classList.toggle("btn-ghost", isIso);
            ovBtn.setAttribute("aria-pressed", !isIso ? "true" : "false");
        }
        if (isoBtn) {
            isoBtn.classList.toggle("btn-primary", isIso);
            isoBtn.classList.toggle("btn-ghost", !isIso);
            isoBtn.setAttribute("aria-pressed", isIso ? "true" : "false");
        }
    }

    /* ------------------------------------------------------------------------
     * Layered Left-to-Right SVG DAG Layout & Rendering
     * ------------------------------------------------------------------------ */

    function getActiveGraphData() {
        if (state.mode === "isolated" && state.activeLineage && state.activeLineage.subgraph) {
            return {
                nodes: state.activeLineage.subgraph.nodes || [],
                edges: state.activeLineage.subgraph.edges || [],
                title: `Isolated Lineage: ${(state.activeLineage.target_node && state.activeLineage.target_node.label) || ""}`,
                subtitle: `${(state.activeLineage.subgraph.nodes || []).length} nodes · ${(state.activeLineage.subgraph.edges || []).length} edges`,
            };
        }
        const flow = state.projectFlow || { nodes: [], edges: [], summary: {} };
        return {
            nodes: flow.nodes || [],
            edges: flow.edges || [],
            title: `Project Provenance DAG${flow.summary && flow.summary.project_name ? " — " + flow.summary.project_name : ""}`,
            subtitle: `${(flow.nodes || []).length} nodes · ${(flow.edges || []).length} edges`,
        };
    }

    function findNodeInCurrentGraph(nodeId) {
        if (!nodeId) return null;
        const g = getActiveGraphData();
        return g.nodes.find((n) => n.id === nodeId) || null;
    }

    function computeConnectedPathSet(nodeId, edges) {
        if (!nodeId) return null;
        const connectedNodes = new Set([nodeId]);
        const connectedEdges = new Set();

        const incoming = new Map();
        const outgoing = new Map();
        edges.forEach((e) => {
            if (!incoming.has(e.target)) incoming.set(e.target, []);
            incoming.get(e.target).push(e);
            if (!outgoing.has(e.source)) outgoing.set(e.source, []);
            outgoing.get(e.source).push(e);
        });

        // Upstream BFS
        const upQueue = [nodeId];
        while (upQueue.length > 0) {
            const curr = upQueue.shift();
            const list = incoming.get(curr) || [];
            list.forEach((e) => {
                connectedEdges.add(e.id);
                if (!connectedNodes.has(e.source)) {
                    connectedNodes.add(e.source);
                    upQueue.push(e.source);
                }
            });
        }

        // Downstream BFS
        const downQueue = [nodeId];
        while (downQueue.length > 0) {
            const curr = downQueue.shift();
            const list = outgoing.get(curr) || [];
            list.forEach((e) => {
                connectedEdges.add(e.id);
                if (!connectedNodes.has(e.target)) {
                    connectedNodes.add(e.target);
                    downQueue.push(e.target);
                }
            });
        }

        return { nodes: connectedNodes, edges: connectedEdges };
    }

    function computeDagLayout(nodes, edges) {
        const NODE_W = 228;
        const NODE_H = 82;
        const COL_GAP = 86;
        const ROW_GAP = 24;
        const PAD_X = 32;
        const HEADER_H = 40;
        const PAD_TOP = 24;
        const PAD_BOTTOM = 36;

        // Group nodes by stage
        const stageMap = new Map();
        nodes.forEach((n) => {
            const st = Number.isFinite(Number(n.stage)) ? Number(n.stage) : 0;
            if (!stageMap.has(st)) stageMap.set(st, []);
            stageMap.get(st).push(n);
        });

        const sortedStages = Array.from(stageMap.keys()).sort((a, b) => a - b);

        // Sort nodes within each stage deterministically (by parent average y when available, then created_at)
        const incomingByTarget = new Map();
        edges.forEach((e) => {
            if (!incomingByTarget.has(e.target)) incomingByTarget.set(e.target, []);
            incomingByTarget.get(e.target).push(e.source);
        });

        const positionedById = new Map();
        const columns = [];
        let maxColHeight = 0;

        sortedStages.forEach((st, colIdx) => {
            const colNodes = stageMap.get(st).slice();
            colNodes.sort((a, b) => {
                const pa = (incomingByTarget.get(a.id) || [])
                    .map((pid) => positionedById.get(pid))
                    .filter(Boolean);
                const pb = (incomingByTarget.get(b.id) || [])
                    .map((pid) => positionedById.get(pid))
                    .filter(Boolean);
                const ya = pa.length ? pa.reduce((s, p) => s + p.y, 0) / pa.length : Number.POSITIVE_INFINITY;
                const yb = pb.length ? pb.reduce((s, p) => s + p.y, 0) / pb.length : Number.POSITIVE_INFINITY;
                if (ya !== yb) return ya - yb;
                const ca = String(a.created_at || "");
                const cb = String(b.created_at || "");
                if (ca !== cb) return ca.localeCompare(cb);
                return String(a.id).localeCompare(String(b.id));
            });

            const x = PAD_X + colIdx * (NODE_W + COL_GAP);
            const colH = colNodes.length * NODE_H + Math.max(0, colNodes.length - 1) * ROW_GAP;
            if (colH > maxColHeight) maxColHeight = colH;

            columns.push({
                stage: st,
                title: getStageTitle(st),
                x,
                width: NODE_W,
                count: colNodes.length,
            });

            colNodes.forEach((n, rowIdx) => {
                const y = PAD_TOP + HEADER_H + rowIdx * (NODE_H + ROW_GAP);
                positionedById.set(n.id, {
                    ...n,
                    x,
                    y,
                    w: NODE_W,
                    h: NODE_H,
                    colIdx,
                    rowIdx,
                });
            });
        });

        const layoutNodes = Array.from(positionedById.values());
        const layoutEdges = edges
            .map((e) => {
                const src = positionedById.get(e.source);
                const tgt = positionedById.get(e.target);
                if (!src || !tgt) return null;
                return { ...e, src, tgt };
            })
            .filter(Boolean);

        const skipEdgeCount = layoutEdges.filter((e) => Math.abs(e.tgt.colIdx - e.src.colIdx) >= 2).length;
        const extraBottomPad = skipEdgeCount > 0 ? Math.min(120, 26 + skipEdgeCount * 16) : 0;

        const totalWidth = Math.max(
            640,
            PAD_X * 2 + sortedStages.length * NODE_W + Math.max(0, sortedStages.length - 1) * COL_GAP
        );
        const totalHeight = Math.max(360, PAD_TOP + HEADER_H + maxColHeight + PAD_BOTTOM + extraBottomPad);

        return {
            width: totalWidth,
            height: totalHeight,
            nodes: layoutNodes,
            edges: layoutEdges,
            columns,
        };
    }

    function createSvgEl(tag, attrs = {}) {
        const el = document.createElementNS(SVG_NS, tag);
        Object.entries(attrs).forEach(([k, v]) => {
            if (v !== null && v !== undefined) {
                el.setAttribute(k, String(v));
            }
        });
        return el;
    }

    function buildDagSvgContents(svgEl, layout, options = {}) {
        const pal = getPalette(options.forceTheme);
        const isExport = Boolean(options.isExport);
        const isOrthogonal = true;
        const bgColor = options.backgroundColor || pal.surface1;
        const highlight = isExport ? null : computeConnectedPathSet(state.selectedNodeId, layout.edges);

        while (svgEl.firstChild) svgEl.removeChild(svgEl.firstChild);

        const defs = createSvgEl("defs");

        // Arrowhead markers (default + highlighted)
        const makeMarker = (id, color) => {
            const m = createSvgEl("marker", {
                id,
                viewBox: "0 0 10 10",
                refX: "8.5",
                refY: "5",
                markerWidth: "7",
                markerHeight: "7",
                orient: "auto-start-reverse",
            });
            m.appendChild(
                createSvgEl("path", {
                    d: "M 1 1.5 L 9 5 L 1 8.5 z",
                    fill: color,
                })
            );
            return m;
        };
        defs.appendChild(makeMarker("rf-arrow-default", pal.borderStrong));
        defs.appendChild(makeMarker("rf-arrow-active", pal.accent));
        defs.appendChild(makeMarker("rf-arrow-dim", pal.borderSubtle));

        // Subtle dot grid pattern for interactive canvas
        if (!isExport) {
            const pat = createSvgEl("pattern", {
                id: "rf-dot-grid",
                width: "22",
                height: "22",
                patternUnits: "userSpaceOnUse",
            });
            pat.appendChild(
                createSvgEl("circle", {
                    cx: "11",
                    cy: "11",
                    r: "1",
                    fill: pal.canvasDot,
                })
            );
            defs.appendChild(pat);
        }

        svgEl.appendChild(defs);

        if (isExport) {
            svgEl.setAttribute("viewBox", `0 0 ${layout.width} ${layout.height}`);
            svgEl.setAttribute("width", String(layout.width));
            svgEl.setAttribute("height", String(layout.height));
            svgEl.appendChild(
                createSvgEl("rect", {
                    x: 0,
                    y: 0,
                    width: layout.width,
                    height: layout.height,
                    fill: bgColor,
                })
            );
        } else {
            svgEl.removeAttribute("viewBox");
            svgEl.appendChild(
                createSvgEl("rect", {
                    x: 0,
                    y: 0,
                    width: "100%",
                    height: "100%",
                    fill: "url(#rf-dot-grid)",
                    class: "rf-canvas-bg",
                })
            );
        }

        const viewport = createSvgEl("g", {
            id: isExport ? "rf-export-root" : "rf-viewport",
            transform: isExport
                ? ""
                : `translate(${state.view.tx}, ${state.view.ty}) scale(${state.view.scale})`,
        });

        const fontSans = 'Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif';
        const fontMono = '"JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';

        // 1. Stage column headers & subtle column rails
        const colsGroup = createSvgEl("g", { class: "rf-columns-layer" });
        layout.columns.forEach((col) => {
            colsGroup.appendChild(
                createSvgEl("rect", {
                    x: col.x - 10,
                    y: 12,
                    width: col.width + 20,
                    height: layout.height - 24,
                    rx: 8,
                    fill: pal.surface2,
                    "fill-opacity": isExport ? "0.45" : "0.35",
                    stroke: pal.borderSubtle,
                    "stroke-width": "1",
                    "stroke-dasharray": "4 4",
                })
            );
            const headerBg = createSvgEl("rect", {
                x: col.x - 4,
                y: 18,
                width: col.width + 8,
                height: 26,
                rx: 5,
                fill: pal.surface3,
                stroke: pal.borderSubtle,
                "stroke-width": "1",
            });
            colsGroup.appendChild(headerBg);

            const headerText = createSvgEl("text", {
                x: col.x + col.width / 2,
                y: 35,
                "text-anchor": "middle",
                fill: pal.textSecondary,
                "font-family": fontSans,
                "font-size": "11",
                "font-weight": "600",
            });
            headerText.textContent = truncateText(col.title, 30);
            colsGroup.appendChild(headerText);
        });
        viewport.appendChild(colsGroup);

        // 2. Edges (100% rectangular 90-degree orthogonal connectors in Overview + Isolated modes)
        const edgesGroup = createSvgEl("g", { class: "rf-edges-layer" });
        const getObstructedMaxY = (e) => {
            if (e.src.colIdx === e.tgt.colIdx) return null;
            const colSpan = Math.abs(e.tgt.colIdx - e.src.colIdx);
            if (colSpan < 2) return null;
            const minCol = Math.min(e.src.colIdx, e.tgt.colIdx);
            const maxCol = Math.max(e.src.colIdx, e.tgt.colIdx);
            const y1 = e.src.y + e.src.h / 2;
            const y2 = e.tgt.y + e.tgt.h / 2;
            const bandTop = Math.min(y1, y2) - 18;
            const bandBot = Math.max(y1, y2) + 18;
            const midNodes = layout.nodes.filter((nd) => nd.colIdx > minCol && nd.colIdx < maxCol);
            const hits = midNodes.some((nd) => nd.y <= bandBot && nd.y + nd.h >= bandTop);
            if (hits && midNodes.length > 0) {
                return Math.max(...midNodes.map((nd) => nd.y + nd.h));
            }
            return null;
        };

        // Pre-count non-obstructed cross-stage edges per (minCol, maxCol) gap to stagger parallel vertical segments
        const gapTotals = new Map();
        const gapCursors = new Map();
        layout.edges.forEach((e) => {
            if (e.src.colIdx === e.tgt.colIdx) return;
            if (getObstructedMaxY(e) !== null) return;
            const minCol = Math.min(e.src.colIdx, e.tgt.colIdx);
            const maxCol = Math.max(e.src.colIdx, e.tgt.colIdx);
            const gapKey = `${minCol}:${maxCol}`;
            gapTotals.set(gapKey, (gapTotals.get(gapKey) || 0) + 1);
        });

        let skipLaneIdx = 0;
        layout.edges.forEach((e) => {
            const isHighlighted = highlight ? highlight.edges.has(e.id) : false;
            const isDimmed = highlight ? !isHighlighted : false;

            let pathD;
            let midX;
            let midY;

            if (e.src.colIdx === e.tgt.colIdx) {
                // Same-stage vertical connection
                if (e.tgt.rowIdx === e.src.rowIdx + 1) {
                    const cx = e.src.x + e.src.w / 2;
                    const y1 = e.src.y + e.src.h;
                    const y2 = e.tgt.y - 2;
                    pathD = `M ${cx} ${y1} L ${cx} ${y2}`;
                    midX = cx;
                    midY = (y1 + y2) / 2;
                } else if (e.src.rowIdx === e.tgt.rowIdx + 1) {
                    const cx = e.src.x + e.src.w / 2;
                    const y1 = e.src.y;
                    const y2 = e.tgt.y + e.tgt.h + 2;
                    pathD = `M ${cx} ${y1} L ${cx} ${y2}`;
                    midX = cx;
                    midY = (y1 + y2) / 2;
                } else {
                    const x1 = e.src.x + e.src.w;
                    const y1 = e.src.y + e.src.h / 2;
                    const x2 = e.tgt.x + e.tgt.w;
                    const y2 = e.tgt.y + e.tgt.h / 2;
                    const ox = x1 + 28;
                    pathD = `M ${x1} ${y1} L ${ox} ${y1} L ${ox} ${y2} L ${x2} ${y2}`;
                    midX = ox;
                    midY = (y1 + y2) / 2;
                }
            } else {
                const forward = e.tgt.x >= e.src.x;
                const x1 = forward ? e.src.x + e.src.w : e.src.x;
                const y1 = e.src.y + e.src.h / 2;
                const x2 = forward ? e.tgt.x : e.tgt.x + e.tgt.w;
                const y2 = e.tgt.y + e.tgt.h / 2;

                // Check if intermediate stage cards obstruct a direct horizontal path
                const obstructedMaxY = getObstructedMaxY(e);

                if (obstructedMaxY !== null) {
                    const laneY = Math.max(obstructedMaxY, Math.max(e.src.y + e.src.h, e.tgt.y + e.tgt.h)) + 20 + skipLaneIdx * 16;
                    skipLaneIdx += 1;
                    const sx = e.src.x + e.src.w / 2;
                    const sy = e.src.y + e.src.h;
                    const tx = e.tgt.x + e.tgt.w / 2;
                    const ty = e.tgt.y + e.tgt.h + 2;
                    pathD = `M ${sx} ${sy} L ${sx} ${laneY} L ${tx} ${laneY} L ${tx} ${ty}`;
                    midX = (sx + tx) / 2;
                    midY = laneY - 8;
                } else {
                    const minCol = Math.min(e.src.colIdx, e.tgt.colIdx);
                    const maxCol = Math.max(e.src.colIdx, e.tgt.colIdx);
                    const gapKey = `${minCol}:${maxCol}`;
                    const totalInGap = gapTotals.get(gapKey) || 1;
                    const slotIdx = gapCursors.get(gapKey) || 0;
                    gapCursors.set(gapKey, slotIdx + 1);

                    const loX = Math.min(x1, x2) + 14;
                    const hiX = Math.max(x1, x2) - 14;
                    const baseMidX = (x1 + x2) / 2;
                    if (totalInGap > 1 && hiX > loX) {
                        const span = hiX - loX;
                        const step = Math.min(12, span / Math.max(1, totalInGap - 1));
                        const startX = baseMidX - (step * (totalInGap - 1)) / 2;
                        midX = Math.max(loX, Math.min(hiX, startX + slotIdx * step));
                    } else {
                        midX = baseMidX;
                    }
                    midY = (y1 + y2) / 2;
                    pathD = `M ${x1} ${y1} L ${midX} ${y1} L ${midX} ${y2} L ${x2} ${y2}`;
                }
            }

            const strokeColor = isHighlighted ? pal.accent : isDimmed ? pal.borderSubtle : pal.borderStrong;
            const markerUrl = isHighlighted
                ? "url(#rf-arrow-active)"
                : isDimmed
                ? "url(#rf-arrow-dim)"
                : "url(#rf-arrow-default)";

            edgesGroup.appendChild(
                createSvgEl("path", {
                    d: pathD,
                    fill: "none",
                    stroke: strokeColor,
                    "stroke-width": isHighlighted ? "2.4" : "1.6",
                    "stroke-opacity": isDimmed ? "0.35" : "0.95",
                    "marker-end": markerUrl,
                })
            );

            if (e.label) {
                const lbl = truncateText(e.label, 18);
                const pillW = Math.max(42, lbl.length * 6.1 + 10);
                edgesGroup.appendChild(
                    createSvgEl("rect", {
                        x: midX - pillW / 2,
                        y: midY - 9,
                        width: pillW,
                        height: 16,
                        rx: 4,
                        fill: pal.surface1,
                        "fill-opacity": isDimmed ? "0.4" : "0.92",
                        stroke: isHighlighted ? pal.accent : pal.borderSubtle,
                        "stroke-width": "0.8",
                    })
                );
                const tEl = createSvgEl("text", {
                    x: midX,
                    y: midY + 2.5,
                    "text-anchor": "middle",
                    fill: isHighlighted ? pal.accent : pal.textMuted,
                    "fill-opacity": isDimmed ? "0.4" : "1",
                    "font-family": fontSans,
                    "font-size": "9.5",
                    "font-weight": isHighlighted ? "600" : "500",
                });
                tEl.textContent = lbl;
                edgesGroup.appendChild(tEl);
            }
        });
        viewport.appendChild(edgesGroup);

        // 3. Nodes (rounded cards with colored left stripe, badges, shape)
        const nodesGroup = createSvgEl("g", { class: "rf-nodes-layer" });
        layout.nodes.forEach((n) => {
            const isSelected = !isExport && state.selectedNodeId === n.id;
            const isInPath = highlight ? highlight.nodes.has(n.id) : true;
            const isDimmed = highlight ? !isInPath : false;
            const accent = getNodeAccent(n.node_kind);

            const g = createSvgEl("g", {
                class: "rf-dag-node",
                "data-node-id": n.id,
                opacity: isDimmed ? "0.32" : "1",
                style: isExport ? "" : "cursor: pointer;",
            });

            // Selection glow ring
            if (isSelected) {
                g.appendChild(
                    createSvgEl("rect", {
                        x: n.x - 3,
                        y: n.y - 3,
                        width: n.w + 6,
                        height: n.h + 6,
                        rx: isOrthogonal ? 5 : 10,
                        fill: "none",
                        stroke: pal.accent,
                        "stroke-width": "2.2",
                        "stroke-opacity": "0.85",
                    })
                );
            }

            // Card background
            g.appendChild(
                createSvgEl("rect", {
                    x: n.x,
                    y: n.y,
                    width: n.w,
                    height: n.h,
                    rx: isOrthogonal ? 3 : 8,
                    fill: pal.surface2,
                    stroke: isSelected ? pal.accent : pal.borderDefault,
                    "stroke-width": isSelected ? "1.6" : "1.1",
                })
            );

            // Colored left accent stripe
            g.appendChild(
                createSvgEl("rect", {
                    x: n.x,
                    y: n.y,
                    width: 5,
                    height: n.h,
                    rx: isOrthogonal ? 1 : 2,
                    fill: accent,
                })
            );

            // Title
            const titleEl = createSvgEl("text", {
                x: n.x + 14,
                y: n.y + 22,
                fill: pal.textPrimary,
                "font-family": fontSans,
                "font-size": "12.5",
                "font-weight": "600",
            });
            titleEl.textContent = truncateText(n.label || n.id, 27);
            g.appendChild(titleEl);

            // Subtitle
            const subEl = createSvgEl("text", {
                x: n.x + 14,
                y: n.y + 40,
                fill: pal.textSecondary,
                "font-family": fontSans,
                "font-size": "10.5",
            });
            subEl.textContent = truncateText(n.subtitle || n.node_kind || "", 32);
            g.appendChild(subEl);

            // Bottom badges + shape
            const badges = Array.isArray(n.badges) ? n.badges.slice(0, 2) : [];
            let bx = n.x + 14;
            const by = n.y + 54;
            badges.forEach((bText) => {
                const shortB = truncateText(String(bText), 13);
                const bw = Math.max(36, shortB.length * 6.2 + 12);
                if (bx + bw > n.x + n.w - 60) return;
                g.appendChild(
                    createSvgEl("rect", {
                        x: bx,
                        y: by,
                        width: bw,
                        height: 18,
                        rx: 4,
                        fill: pal.surface3,
                        stroke: pal.borderSubtle,
                        "stroke-width": "0.8",
                    })
                );
                const bt = createSvgEl("text", {
                    x: bx + bw / 2,
                    y: by + 12.5,
                    "text-anchor": "middle",
                    fill: pal.textSecondary,
                    "font-family": fontMono,
                    "font-size": "9.5",
                    "font-weight": "500",
                });
                bt.textContent = shortB;
                g.appendChild(bt);
                bx += bw + 5;
            });

            if (n.shape) {
                const shapeEl = createSvgEl("text", {
                    x: n.x + n.w - 10,
                    y: by + 12.5,
                    "text-anchor": "end",
                    fill: pal.textMuted,
                    "font-family": fontMono,
                    "font-size": "9.5",
                });
                shapeEl.textContent = truncateText(n.shape, 18);
                g.appendChild(shapeEl);
            }

            if (!isExport) {
                g.addEventListener("click", (evt) => {
                    evt.stopPropagation();
                    onDagNodeClick(n);
                });
            }

            nodesGroup.appendChild(g);
        });
        viewport.appendChild(nodesGroup);

        svgEl.appendChild(viewport);
    }

    function renderActiveGraph(autoFit = false) {
        const svgEl = document.getElementById("rf-dag-svg");
        if (!svgEl) return;

        const graph = getActiveGraphData();
        const titleEl = document.getElementById("rf-dag-title");
        const subEl = document.getElementById("rf-dag-subtitle");
        if (titleEl) titleEl.textContent = graph.title;
        if (subEl) subEl.textContent = graph.subtitle;

        state.layout = computeDagLayout(graph.nodes, graph.edges);
        if (autoFit) {
            fitDagToView(false);
        }
        buildDagSvgContents(svgEl, state.layout, { isExport: false });
        updateZoomReadout();
    }

    function applyViewportTransform() {
        const vp = document.getElementById("rf-viewport");
        if (vp) {
            vp.setAttribute("transform", `translate(${state.view.tx}, ${state.view.ty}) scale(${state.view.scale})`);
        }
        updateZoomReadout();
    }

    function updateZoomReadout() {
        const el = document.getElementById("rf-zoom-readout");
        if (el) el.textContent = `${Math.round(state.view.scale * 100)}%`;
    }

    function fitDagToView(applyDom = true) {
        const wrap = document.getElementById("rf-dag-stage-wrap");
        if (!wrap) return;
        const rect = wrap.getBoundingClientRect();
        const cw = Math.max(300, rect.width || 800);
        const ch = Math.max(300, rect.height || 480);
        const gw = Math.max(1, state.layout.width);
        const gh = Math.max(1, state.layout.height);

        const pad = 28;
        const scale = Math.min(1.15, Math.max(0.25, Math.min((cw - pad * 2) / gw, (ch - pad * 2) / gh)));
        state.view.scale = scale;
        state.view.tx = Math.round((cw - gw * scale) / 2);
        state.view.ty = Math.round((ch - gh * scale) / 2);
        if (applyDom) applyViewportTransform();
    }

    function zoomAroundCenter(factor) {
        const wrap = document.getElementById("rf-dag-stage-wrap");
        if (!wrap) return;
        const rect = wrap.getBoundingClientRect();
        zoomAroundPoint(factor, rect.width / 2, rect.height / 2);
    }

    function zoomAroundPoint(factor, cx, cy) {
        const oldScale = state.view.scale;
        const newScale = Math.min(2.5, Math.max(0.2, oldScale * factor));
        const ratio = newScale / oldScale;
        state.view.tx = cx - (cx - state.view.tx) * ratio;
        state.view.ty = cy - (cy - state.view.ty) * ratio;
        state.view.scale = newScale;
        applyViewportTransform();
    }

    function onDagNodeClick(node) {
        if (!node) return;
        const now = Date.now();
        if (state.lastDagClick.nodeId === node.id && (now - state.lastDagClick.time) <= 380) {
            state.lastDagClick = { nodeId: null, time: 0 };
            onDagNodeDblClick(node);
            return;
        }
        state.lastDagClick = { nodeId: node.id, time: now };
        state.selectedNodeId = node.id;
        renderInspector(node);
        renderActiveGraph(false);
    }

    async function onDagNodeDblClick(node) {
        if (!node) return;
        const now = Date.now();
        if (state.lastDagDblClick.nodeId === node.id && (now - state.lastDagDblClick.time) <= 400) {
            return;
        }
        state.lastDagDblClick = { nodeId: node.id, time: now };
        state.selectedNodeId = node.id;
        renderInspector(node);

        if (VALID_LINEAGE_TYPES.has(node.entity_type) && node.entity_id) {
            state.mode = "isolated";
            syncModeButtonsUI();
            await selectTargetEntity(node.entity_type, node.entity_id, { autoFit: true });
        }
    }

    /* ------------------------------------------------------------------------
     * Pure Client-Side SVG & 2x PNG Export (100% Offline)
     * ------------------------------------------------------------------------ */

    function buildStandaloneSvgString(forceTheme, backgroundColor) {
        const tempSvg = document.createElementNS(SVG_NS, "svg");
        tempSvg.setAttribute("xmlns", SVG_NS);
        buildDagSvgContents(tempSvg, state.layout, {
            isExport: true,
            forceTheme: forceTheme || undefined,
            backgroundColor: backgroundColor || undefined,
        });
        const serializer = new XMLSerializer();
        return '<?xml version="1.0" encoding="UTF-8"?>\n' + serializer.serializeToString(tempSvg);
    }

    function triggerBlobDownload(blob, filename) {
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = filename;
        a.style.display = "none";
        document.body.appendChild(a);
        a.click();
        setTimeout(() => {
            if (a.parentNode) a.parentNode.removeChild(a);
            URL.revokeObjectURL(url);
        }, 1500);
    }

    function exportDagSvg() {
        const svgStr = buildStandaloneSvgString(null, null);
        const blob = new Blob([svgStr], { type: "image/svg+xml;charset=utf-8" });
        const slug = state.mode === "isolated" && state.activeEntityId ? `lineage_${state.activeEntityId.slice(0, 8)}` : "project_research_flow";
        triggerBlobDownload(blob, `${slug}.svg`);
        toast(`Exported ${slug}.svg`, "success");
    }

    function exportDagPng2x() {
        const svgStr = buildStandaloneSvgString("light", "#ffffff");
        const svgBlob = new Blob([svgStr], { type: "image/svg+xml;charset=utf-8" });
        const url = URL.createObjectURL(svgBlob);
        const img = new Image();
        img.onload = () => {
            try {
                const scale = 2;
                const w = Math.max(1, Math.round(state.layout.width * scale));
                const h = Math.max(1, Math.round(state.layout.height * scale));
                const canvas = document.createElement("canvas");
                canvas.width = w;
                canvas.height = h;
                const ctx = canvas.getContext("2d");
                ctx.fillStyle = "#ffffff";
                ctx.fillRect(0, 0, w, h);
                ctx.scale(scale, scale);
                ctx.drawImage(img, 0, 0);
                canvas.toBlob((pngBlob) => {
                    URL.revokeObjectURL(url);
                    if (!pngBlob) {
                        toast("Failed to rasterize PNG", "error");
                        return;
                    }
                    const slug = state.mode === "isolated" && state.activeEntityId ? `lineage_${state.activeEntityId.slice(0, 8)}` : "project_research_flow";
                    triggerBlobDownload(pngBlob, `${slug}_2x.png`);
                    toast(`Exported ${slug}_2x.png`, "success");
                }, "image/png");
            } catch (err) {
                URL.revokeObjectURL(url);
                toast(`PNG export failed: ${err.message}`, "error");
            }
        };
        img.onerror = () => {
            URL.revokeObjectURL(url);
            toast("Could not render SVG to PNG canvas", "error");
        };
        img.src = url;
    }

    /* ------------------------------------------------------------------------
     * Side Inspector Panel
     * ------------------------------------------------------------------------ */

    function renderInspector(node) {
        const body = document.getElementById("rf-inspector-body");
        const clearBtn = document.getElementById("rf-clear-selection-btn");
        if (!body) return;

        if (!node) {
            if (clearBtn) clearBtn.style.display = "none";
            body.innerHTML = `
                <div class="text-sm text-muted">
                    Select any node in the flowchart to inspect its full configuration, hyperparameters, shape, and metrics, or isolate its upstream lineage.
                </div>
            `;
            return;
        }

        if (clearBtn) clearBtn.style.display = "inline-flex";
        const accent = getNodeAccent(node.node_kind);
        const canIsolate = VALID_LINEAGE_TYPES.has(node.entity_type) && Boolean(node.entity_id);
        const directLinks = getDirectPageLinks(node);

        const badgesHtml = (Array.isArray(node.badges) ? node.badges : [])
            .map((b) => `<span class="badge">${esc(b)}</span>`)
            .join("");

        const paramsEntries = Object.entries(node.params || {}).filter(([, v]) => v !== null && v !== undefined && v !== "");
        const metricsEntries = Object.entries(node.metrics || {}).filter(([, v]) => v !== null && v !== undefined && v !== "");

        body.innerHTML = `
            <div style="border-left: 3px solid ${accent}; padding-left: 10px; margin-bottom: 12px;">
                <div class="text-xs text-muted">${esc(getStageTitle(Number(node.stage || 0)))}</div>
                <div class="fw-600" style="font-size: 14px; color: var(--text-primary); margin-top: 2px;">${esc(node.label || node.id)}</div>
                <div class="text-xs text-secondary" style="margin-top: 2px;">${esc(node.subtitle || "")}</div>
                <div class="row gap-1 flex-wrap mt-2">
                    ${badgesHtml}
                    ${node.shape ? `<span class="badge mono">${esc(node.shape)}</span>` : ""}
                </div>
            </div>

            <div class="row gap-2 flex-wrap mb-3">
                ${
                    canIsolate
                        ? `<button type="button" id="rf-inspector-isolate-btn" class="btn btn-primary btn-xs">
                               ${iconHtml("git-branch", "icon-xs")}
                               <span>Isolate This Lineage</span>
                           </button>`
                        : ""
                }
                ${directLinks
                    .map(
                        (lnk) => `
                        <a href="${esc(lnk.href)}" class="btn btn-secondary btn-xs">
                            ${iconHtml(lnk.icon || "external-link", "icon-xs")}
                            <span>${esc(lnk.label)}</span>
                        </a>
                    `
                    )
                    .join("")}
            </div>

            <div class="text-xs text-muted mb-3">
                <div><strong>Entity ID:</strong> <span class="mono">${esc(node.entity_id || node.id)}</span></div>
                <div><strong>Created:</strong> ${esc(formatTimestamp(node.created_at))}</div>
            </div>

            ${
                metricsEntries.length > 0
                    ? `
                    <div class="mb-3">
                        <div class="text-xs fw-600 text-secondary mb-1">Metrics</div>
                        <div class="rf-metric-pills">
                            ${metricsEntries
                                .map(
                                    ([k, v]) => `
                                    <span class="rf-metric-pill">
                                        <span>${esc(k)}</span>
                                        <strong>${esc(formatValueCompact(v))}</strong>
                                    </span>
                                `
                                )
                                .join("")}
                        </div>
                    </div>
                `
                    : ""
            }

            <div>
                <div class="text-xs fw-600 text-secondary mb-1">Parameters &amp; Configuration</div>
                ${renderParameterTableHtml(node.params || {})}
            </div>
        `;

        const isoBtn = document.getElementById("rf-inspector-isolate-btn");
        if (isoBtn && canIsolate) {
            isoBtn.addEventListener("click", async () => {
                state.mode = "isolated";
                syncModeButtonsUI();
                await selectTargetEntity(node.entity_type, node.entity_id, { autoFit: true });
            });
        }
    }

    function renderArchitectureLayersTableHtml(layers, includeConfig = false) {
        if (!Array.isArray(layers) || layers.length === 0) {
            return `<div class="text-xs text-muted">No layer details recorded.</div>`;
        }
        const rowsHtml = layers
            .map((ly, idx) => {
                const layerIdx = ly.index !== undefined && ly.index !== null ? ly.index : idx + 1;
                const layerName = ly.name || ly.id || `layer_${idx + 1}`;
                const layerType = ly.layer_type || ly.type || "—";
                const inShape = ly.input_shape ? formatValueCompact(ly.input_shape) : "—";
                const outShape = ly.output_shape ? formatValueCompact(ly.output_shape) : "—";
                const activation = ly.activation || "—";
                const paramsNum = Number(ly.params || 0);
                const paramsStr = Number.isFinite(paramsNum) ? paramsNum.toLocaleString("en-US") : "0";
                const trainable = ly.trainable === false ? "No" : "Yes";
                let cfgCol = "";
                if (includeConfig) {
                    const cfgEntries = Object.entries(ly.config || {}).filter(
                        ([, v]) => v !== null && v !== undefined && v !== ""
                    );
                    const cfgText =
                        cfgEntries.length > 0
                            ? cfgEntries
                                  .slice(0, 8)
                                  .map(([k, v]) => `${k}=${formatValueCompact(v)}`)
                                  .join(", ")
                            : "—";
                    cfgCol = `<td class="rf-mono-cell rf-wrap-cell">${esc(cfgText)}</td>`;
                }
                return `
                    <tr>
                        <td class="rf-num-cell">${esc(layerIdx)}</td>
                        <td class="rf-mono-cell">${esc(layerName)}</td>
                        <td class="rf-mono-cell">${esc(layerType)}</td>
                        <td class="rf-mono-cell">${esc(inShape)}</td>
                        <td class="rf-mono-cell">${esc(outShape)}</td>
                        <td class="rf-mono-cell">${esc(activation)}</td>
                        <td class="rf-num-cell">${esc(paramsStr)}</td>
                        <td class="rf-mono-cell">${esc(trainable)}</td>
                        ${cfgCol}
                    </tr>
                `;
            })
            .join("");

        return `
            <div class="rf-arch-table-wrap">
                <table class="rf-arch-table">
                    <thead>
                        <tr>
                            <th>#</th>
                            <th>Layer</th>
                            <th>Type</th>
                            <th>Input</th>
                            <th>Output</th>
                            <th>Activation</th>
                            <th style="text-align: right;">Params</th>
                            <th>Trainable</th>
                            ${includeConfig ? "<th>Config</th>" : ""}
                        </tr>
                    </thead>
                    <tbody>${rowsHtml}</tbody>
                </table>
            </div>
        `;
    }

    function renderParameterTableHtml(params) {
        const rawEntries = Object.entries(params || {}).filter(([, v]) => v !== null && v !== undefined && v !== "");
        const hasArchLayers =
            params && Array.isArray(params.architecture_layers) && params.architecture_layers.length > 0;
        const entries = rawEntries.filter(([k]) => !(hasArchLayers && k === "connections"));

        if (entries.length === 0) {
            return `<div class="text-xs text-muted">No recorded parameters for this node.</div>`;
        }

        const rowsHtml = entries
            .map(([key, val]) => {
                if (key === "architecture_layers" && Array.isArray(val) && val.length > 0) {
                    return `
                        <tr>
                            <td colspan="2" style="padding: 8px 0; white-space: normal;">
                                <div class="text-xs fw-600 text-secondary mb-1">architecture_layers (${val.length})</div>
                                ${renderArchitectureLayersTableHtml(val, false)}
                            </td>
                        </tr>
                    `;
                }
                if (key === "pipeline_steps" && Array.isArray(val)) {
                    const opsHtml = val
                        .map((step, idx) => {
                            if (!step || typeof step !== "object") {
                                return `<div class="rf-pipeline-op-row"><span class="mono text-muted">#${idx + 1}</span><span>${esc(String(step))}</span></div>`;
                            }
                            const opName = step.op || step.type || step.name || "operation";
                            const opParams = step.params && typeof step.params === "object"
                                ? step.params
                                : Object.fromEntries(Object.entries(step).filter(([k]) => !["op", "type", "name"].includes(k)));
                            const pStr = Object.entries(opParams)
                                .map(([pk, pv]) => `${pk}=${formatValueCompact(pv)}`)
                                .join(", ");
                            return `
                                <div class="rf-pipeline-op-row">
                                    <span class="badge mono">#${idx + 1}</span>
                                    <strong class="mono">${esc(opName)}</strong>
                                    <span class="text-secondary mono">${esc(pStr || "(defaults)")}</span>
                                </div>
                            `;
                        })
                        .join("");
                    return `
                        <tr>
                            <th>pipeline_steps (${val.length})</th>
                            <td><div class="rf-pipeline-ops">${opsHtml || "—"}</div></td>
                        </tr>
                    `;
                }
                if (val && typeof val === "object" && !Array.isArray(val)) {
                    const subEntries = Object.entries(val).filter(([, sv]) => sv !== null && sv !== undefined && sv !== "");
                    if (subEntries.length > 0 && subEntries.length <= 12) {
                        const subText = subEntries.map(([sk, sv]) => `${sk}: ${formatValueCompact(sv)}`).join("\n");
                        return `<tr><th>${esc(key)}</th><td>${esc(subText)}</td></tr>`;
                    }
                }
                return `<tr><th>${esc(key)}</th><td>${esc(formatValueCompact(val))}</td></tr>`;
            })
            .join("");

        return `<table class="rf-kv-table"><tbody>${rowsHtml}</tbody></table>`;
    }

    /* ------------------------------------------------------------------------
     * Bottom Analysis Tabs (Recipe, Academic Methods, Raw Signal Trace, Record)
     * ------------------------------------------------------------------------ */

    function renderAllTabs() {
        renderRecipeTab();
        renderMethodsTab();
        renderRawTraceTab();
        renderExperimentRecordTab();
    }

    function renderRecipeTab() {
        const container = document.getElementById("rf-recipe-content");
        if (!container) return;

        const lineage = state.activeLineage;
        const steps = lineage && Array.isArray(lineage.steps) ? lineage.steps : [];
        if (steps.length === 0) {
            container.innerHTML = `<div class="text-sm text-muted">Select a target entity from the dropdown or click a node in the DAG to view its chronological step-by-step recipe.</div>`;
            return;
        }

        container.innerHTML = `
            <div class="rf-timeline">
                ${steps
                    .map((st) => {
                        const accent = getNodeAccent(st.node_kind);
                        const metricsEntries = Object.entries(st.metrics || {}).filter(
                            ([, v]) => v !== null && v !== undefined && v !== ""
                        );
                        return `
                            <div class="rf-step-card" style="border-left-color: ${accent};">
                                <div class="rf-step-header">
                                    <div class="row gap-2 align-items-center flex-wrap">
                                        <span class="rf-step-num">Step ${esc(st.step_number)}</span>
                                        <span class="badge">${esc(st.stage_label || st.node_kind)}</span>
                                        <strong style="color: var(--text-primary);">${esc(st.title || st.entity_id)}</strong>
                                    </div>
                                    <div class="row gap-2 align-items-center flex-wrap">
                                        ${st.shape ? `<span class="badge mono">${esc(st.shape)}</span>` : ""}
                                        <span class="text-xs text-muted">${esc(formatTimestamp(st.created_at))}</span>
                                    </div>
                                </div>
                                <div class="rf-step-summary">${esc(st.summary_text || "")}</div>
                                ${renderParameterTableHtml(st.parameters || {})}
                                ${
                                    metricsEntries.length > 0
                                        ? `
                                        <div class="rf-metric-pills">
                                            ${metricsEntries
                                                .map(
                                                    ([mk, mv]) => `
                                                    <span class="rf-metric-pill">
                                                        <span>${esc(mk)}</span>
                                                        <strong>${esc(formatValueCompact(mv))}</strong>
                                                    </span>
                                                `
                                                )
                                                .join("")}
                                        </div>
                                    `
                                        : ""
                                }
                            </div>
                        `;
                    })
                    .join("")}
            </div>
        `;
    }

    async function copyTextToClipboard(text, successMsg) {
        if (!text) return;
        try {
            if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
                await navigator.clipboard.writeText(text);
            } else {
                const ta = document.createElement("textarea");
                ta.value = text;
                ta.style.position = "fixed";
                ta.style.opacity = "0";
                document.body.appendChild(ta);
                ta.select();
                document.execCommand("copy");
                document.body.removeChild(ta);
            }
            toast(successMsg || "Copied to clipboard", "success");
        } catch (err) {
            toast(`Copy failed: ${err.message}`, "error");
        }
    }

    function syncPaperModeButtonsUI() {
        document.querySelectorAll("[data-rf-paper-toggle]").forEach((btn) => {
            btn.classList.toggle("btn-primary", state.paperPrintMode);
            btn.classList.toggle("btn-secondary", !state.paperPrintMode);
            btn.setAttribute("aria-pressed", state.paperPrintMode ? "true" : "false");
        });
        document.querySelectorAll(".rf-paper-sheet").forEach((el) => {
            el.classList.toggle("is-print-paper", state.paperPrintMode);
        });
    }

    function formatAcademicVal(val, maxLen = 240) {
        if (val === null || val === undefined) return "—";
        if (typeof val === "boolean") return val ? "true" : "false";
        if (typeof val === "number") {
            if (!Number.isFinite(val)) return String(val);
            if (Number.isInteger(val)) return val.toLocaleString("en-US");
            if (Math.abs(val) > 0 && Math.abs(val) < 1e-4) return val.toExponential(3);
            return Number(val.toFixed(4)).toString();
        }
        if (Array.isArray(val)) {
            if (val.length === 0) return "—";
            if (val.every((x) => typeof x !== "object" || x === null)) {
                return truncateText(val.map((x) => formatAcademicVal(x, 40)).join(", "), maxLen);
            }
            return truncateText(val.map((x) => formatAcademicVal(x, 70)).join("; "), maxLen);
        }
        if (typeof val === "object") {
            const entries = Object.entries(val).filter(([, v]) => v !== null && v !== undefined && v !== "");
            if (entries.length === 0) return "—";
            return truncateText(entries.slice(0, 12).map(([k, v]) => `${k}=${formatAcademicVal(v, 60)}`).join("; "), maxLen);
        }
        return truncateText(String(val), maxLen);
    }

    function formatTensorShape(val) {
        if (val === null || val === undefined || val === "") return "—";
        const isBatchDim = (d) => {
            if (d === null || d === undefined || d === -1) return true;
            const s = String(d).trim().toLowerCase();
            return s === "none" || s === "null" || s === "-1" || s === "?";
        };
        const formatDimArr = (arr) => {
            if (!Array.isArray(arr) || arr.length === 0) return "—";
            const cleaned = arr.length > 1 && isBatchDim(arr[0]) ? arr.slice(1) : arr.slice();
            if (cleaned.length === 0) return "—";
            const strs = cleaned.map((d) => (d === null || d === undefined ? "?" : String(d).trim()));
            return strs.length === 1 ? `(${strs[0]},)` : `(${strs.join(", ")})`;
        };

        if (Array.isArray(val)) {
            if (val.length === 0) return "—";
            if (val.every((x) => Array.isArray(x))) {
                return val.map(formatDimArr).join(", ");
            }
            if (val.every((x) => typeof x === "string" && /[\(\[]/.test(x))) {
                return val.map(formatTensorShape).join(", ");
            }
            return formatDimArr(val);
        }

        if (typeof val === "string") {
            let s = val.trim();
            if (!s || s === "—" || s === "N/A") return "—";
            if (s.startsWith("[")) {
                try {
                    const parsed = JSON.parse(s);
                    if (Array.isArray(parsed)) return formatTensorShape(parsed);
                } catch (_err) {
                    // Fallback to regex tuple parsing below
                }
            }
            if (s.startsWith("[") && s.endsWith("]") && s.includes("(")) {
                s = s.slice(1, -1).trim();
            }
            const groupMatches = [];
            const re = /[\(\[]\s*([^\(\)\[\]]*?)\s*[\)\]]/g;
            let m;
            while ((m = re.exec(s)) !== null) {
                const parts = m[1]
                    .split(",")
                    .map((p) => p.trim())
                    .filter((p) => p.length > 0);
                if (parts.length > 0) {
                    groupMatches.push(formatDimArr(parts));
                }
            }
            if (groupMatches.length > 0) {
                return groupMatches.join(", ");
            }
            return s;
        }

        return formatAcademicVal(val, 60);
    }

    function renderBooktabsTable(headers, rows, opts = {}) {
        const rightCols = new Set(opts.rightCols || []);
        const monoCols = new Set(opts.monoCols || []);
        const keyCol = opts.keyCol === true;
        const theadHtml = headers
            .map((h, i) => `<th${rightCols.has(i) ? ' style="text-align: right;"' : ""}>${esc(h)}</th>`)
            .join("");
        const tbodyHtml = rows
            .map((row) => {
                const cells = headers
                    .map((_, i) => {
                        const cell = i < row.length ? row[i] : "—";
                        const isRawHtml = cell && typeof cell === "object" && cell.html;
                        const content = isRawHtml ? cell.value : esc(cell);
                        const classes = [];
                        if (rightCols.has(i)) classes.push("rf-num");
                        else if (monoCols.has(i)) classes.push("rf-mono");
                        if (keyCol && i === 0) classes.push("rf-key");
                        const clsAttr = classes.length ? ` class="${classes.join(" ")}"` : "";
                        return `<td${clsAttr}>${content}</td>`;
                    })
                    .join("");
                return `<tr>${cells}</tr>`;
            })
            .join("");
        return `
            <div class="rf-booktabs-wrap">
                <table class="rf-booktabs-table">
                    <thead><tr>${theadHtml}</tr></thead>
                    <tbody>${tbodyHtml}</tbody>
                </table>
            </div>
        `;
    }

    function renderBooktabsKvTable(pairs, isTr, customHeaders) {
        const headers = customHeaders || (isTr ? ["Parametre", "Değer"] : ["Parameter", "Value"]);
        const rows = pairs.map(([k, v]) => [
            k,
            v && typeof v === "object" && v.html ? v : formatAcademicVal(v),
        ]);
        return renderBooktabsTable(headers, rows, { keyCol: true });
    }

    function renderBooktabsArchTable(layers, isTr) {
        if (!Array.isArray(layers) || layers.length === 0) {
            return `<div class="rf-na-note">${isTr ? "Katman bilgisi kaydedilmemiştir." : "No layer details recorded."}</div>`;
        }
        const headers = isTr
            ? ["#", "Katman", "Tip", "Giriş Şekli", "Çıkış Şekli", "Aktivasyon", "Parametre", "Eğitilebilir", "Yapılandırma"]
            : ["#", "Layer", "Type", "Input Shape", "Output Shape", "Activation", "Params", "Trainable", "Config"];
        const rows = layers.map((ly, idx) => {
            const cfgEntries = Object.entries(ly.config || {}).filter(([, v]) => v !== null && v !== undefined && v !== "");
            const cfgText =
                cfgEntries.length > 0
                    ? cfgEntries.slice(0, 6).map(([k, v]) => `${k}=${formatAcademicVal(v, 30)}`).join(", ")
                    : "—";
            const trainable = ly.trainable === false ? (isTr ? "Hayır" : "No") : (isTr ? "Evet" : "Yes");
            const paramsNum = Number(ly.params || 0);
            return [
                ly.index !== undefined && ly.index !== null ? String(ly.index) : String(idx + 1),
                ly.name || ly.id || `layer_${idx + 1}`,
                ly.layer_type || ly.type || "—",
                ly.input_shape ? formatTensorShape(ly.input_shape) : "—",
                ly.output_shape ? formatTensorShape(ly.output_shape) : "—",
                ly.activation || "—",
                Number.isFinite(paramsNum) ? paramsNum.toLocaleString("en-US") : "0",
                trainable,
                cfgText,
            ];
        });
        return renderBooktabsTable(headers, rows, { rightCols: [0, 6], monoCols: [1, 2, 3, 4] });
    }

    function renderDigestChipHtml(hash) {
        if (!hash) return `<span class="text-muted">N/A</span>`;
        const h = String(hash);
        const shortH = h.length > 24 ? `${h.slice(0, 16)}…${h.slice(-8)}` : h;
        return `<button type="button" class="rf-digest-chip" data-rf-copy-hash="${esc(h)}" title="Click to copy full SHA-256: ${esc(h)}">${esc(shortH)}</button>`;
    }

    function buildTrainingLossSvgHtml(run, isTr, figNum) {
        const epochsTable = Array.isArray(run && run.epochs_table) ? run.epochs_table : [];
        const lossPts = [];
        const valLossPts = [];
        epochsTable.forEach((row, idx) => {
            const ep = Number.isFinite(Number(row.epoch)) ? Number(row.epoch) : idx + 1;
            const lv = Number(row.loss);
            if (row.loss !== null && row.loss !== undefined && Number.isFinite(lv)) lossPts.push([ep, lv]);
            const vlv = Number(row.val_loss);
            if (row.val_loss !== null && row.val_loss !== undefined && Number.isFinite(vlv)) valLossPts.push([ep, vlv]);
        });
        if (lossPts.length === 0 && valLossPts.length === 0) return "";

        const W = 680;
        const H = 220;
        const padL = 62;
        const padR = 24;
        const padT = 26;
        const padB = 38;
        const plotW = W - padL - padR;
        const plotH = H - padT - padB;

        const allEp = lossPts.map((p) => p[0]).concat(valLossPts.map((p) => p[0]));
        const allVal = lossPts.map((p) => p[1]).concat(valLossPts.map((p) => p[1]));
        let xMin = Math.min(...allEp);
        let xMax = Math.max(...allEp);
        if (xMax === xMin) {
            xMin -= 0.5;
            xMax += 0.5;
        }
        let yMin = Math.min(...allVal);
        let yMax = Math.max(...allVal);
        if (Math.abs(yMax - yMin) < 1e-12) {
            const pad = Math.max(Math.abs(yMin) * 0.15, 0.05);
            yMin -= pad;
            yMax += pad;
        } else {
            const m = (yMax - yMin) * 0.08;
            yMin -= m;
            yMax += m;
        }
        const mapX = (x) => padL + ((x - xMin) / Math.max(1e-9, xMax - xMin)) * plotW;
        const mapY = (y) => padT + plotH - ((y - yMin) / Math.max(1e-12, yMax - yMin)) * plotH;

        let gridSvg = "";
        for (let i = 0; i < 5; i++) {
            const frac = i / 4;
            const yv = yMin + frac * (yMax - yMin);
            const py = mapY(yv);
            if (i > 0) {
                gridSvg += `<line x1="${padL}" y1="${py.toFixed(1)}" x2="${padL + plotW}" y2="${py.toFixed(1)}" stroke="currentColor" stroke-opacity="0.14" stroke-dasharray="3 3" stroke-width="1"/>`;
            }
            const lbl = Math.abs(yv) > 0 && (Math.abs(yv) < 1e-3 || Math.abs(yv) >= 1e4) ? yv.toExponential(2) : Number(yv.toFixed(4)).toString();
            gridSvg += `<line x1="${padL - 4}" y1="${py.toFixed(1)}" x2="${padL}" y2="${py.toFixed(1)}" stroke="currentColor" stroke-opacity="0.7" stroke-width="1"/>`;
            gridSvg += `<text x="${padL - 8}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" font-size="10" font-family="JetBrains Mono, monospace" fill="currentColor" fill-opacity="0.75">${esc(lbl)}</text>`;
        }

        const uniqEp = Array.from(new Set(allEp)).sort((a, b) => a - b);
        const xTicks = uniqEp.length <= 7 ? uniqEp : uniqEp.filter((_, i) => i === 0 || i === uniqEp.length - 1 || i % Math.ceil(uniqEp.length / 6) === 0);
        let xAxisSvg = "";
        xTicks.forEach((ep) => {
            const px = mapX(ep);
            xAxisSvg += `<line x1="${px.toFixed(1)}" y1="${padT + plotH}" x2="${px.toFixed(1)}" y2="${padT + plotH + 4}" stroke="currentColor" stroke-opacity="0.7" stroke-width="1"/>`;
            xAxisSvg += `<text x="${px.toFixed(1)}" y="${padT + plotH + 16}" text-anchor="middle" font-size="10" font-family="JetBrains Mono, monospace" fill="currentColor" fill-opacity="0.75">${esc(ep)}</text>`;
        });

        let bestSvg = "";
        const bestEp = Number(run.best_epoch);
        if (run.best_epoch !== null && run.best_epoch !== undefined && Number.isFinite(bestEp) && bestEp >= xMin && bestEp <= xMax) {
            const bx = mapX(bestEp);
            const anchor = bx > padL + plotW * 0.78 ? "end" : "start";
            const lx = anchor === "end" ? bx - 5 : bx + 5;
            bestSvg = `
                <line x1="${bx.toFixed(1)}" y1="${padT}" x2="${bx.toFixed(1)}" y2="${padT + plotH}" stroke="#15803d" stroke-width="1.3" stroke-dasharray="3 3"/>
                <text x="${lx.toFixed(1)}" y="${padT + 12}" text-anchor="${anchor}" font-size="10" font-weight="600" font-family="Inter, sans-serif" fill="#15803d">Best ep ${esc(bestEp)}</text>
            `;
        }

        const buildCurve = (pts, color, dash) => {
            let s = "";
            if (pts.length >= 2) {
                const pStr = pts.map(([ep, v]) => `${mapX(ep).toFixed(1)},${mapY(v).toFixed(1)}`).join(" ");
                s += `<polyline points="${pStr}" fill="none" stroke="${color}" stroke-width="2"${dash ? ` stroke-dasharray="${dash}"` : ""}/>`;
            }
            if (pts.length <= 24) {
                pts.forEach(([ep, v]) => {
                    s += `<circle cx="${mapX(ep).toFixed(1)}" cy="${mapY(v).toFixed(1)}" r="2.8" fill="${color}"/>`;
                });
            }
            return s;
        };

        const trainCurve = buildCurve(lossPts, "#1e40af", null);
        const valCurve = buildCurve(valLossPts, "#b91c1c", "5 3");
        const figLbl = isTr ? "Şekil" : "Figure";
        const capTxt = isTr
            ? `Eğitim ve doğrulama kayıp eğrisi (${run.training_run_id || ""}).`
            : `Training and validation loss trajectory across epochs (${run.training_run_id || ""}).`;

        let legX = W - padR - 8;
        let legSvg = "";
        if (valLossPts.length > 0) {
            legX -= 92;
            legSvg += `<line x1="${legX}" y1="14" x2="${legX + 18}" y2="14" stroke="#b91c1c" stroke-width="2" stroke-dasharray="5 3"/>`;
            legSvg += `<text x="${legX + 22}" y="17.5" font-size="10.5" font-family="Inter, sans-serif" fill="currentColor">${isTr ? "doğrulama" : "val_loss"}</text>`;
        }
        if (lossPts.length > 0) {
            legX -= 86;
            legSvg += `<line x1="${legX}" y1="14" x2="${legX + 18}" y2="14" stroke="#1e40af" stroke-width="2"/>`;
            legSvg += `<text x="${legX + 22}" y="17.5" font-size="10.5" font-family="Inter, sans-serif" fill="currentColor">${isTr ? "eğitim" : "train_loss"}</text>`;
        }

        return `
            <div class="rf-figure-box">
                <svg xmlns="${SVG_NS}" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${esc(capTxt)}">
                    ${gridSvg}
                    <line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="currentColor" stroke-width="1.2"/>
                    <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="currentColor" stroke-width="1.2"/>
                    ${xAxisSvg}
                    ${bestSvg}
                    ${trainCurve}
                    ${valCurve}
                    <text x="${padL}" y="16" font-size="11" font-weight="700" font-family="Georgia, serif" fill="currentColor">${isTr ? "Kayıp (Loss)" : "Loss"}</text>
                    <text x="${padL + plotW / 2}" y="${H - 6}" text-anchor="middle" font-size="11" font-weight="700" font-family="Georgia, serif" fill="currentColor">${isTr ? "Epok (Epoch)" : "Epoch"}</text>
                    ${legSvg}
                </svg>
                <div class="rf-figure-caption"><strong>${figLbl} ${figNum}.</strong> ${esc(capTxt)}</div>
            </div>
        `;
    }

    function clampWaveformCols(val) {
        const n = parseInt(val, 10);
        if (!Number.isFinite(n)) return 2;
        return Math.max(1, Math.min(12, n));
    }

    function normalizeWaveformStats(rawStats) {
        const order = ["mean", "median", "mode"];
        const arr = Array.isArray(rawStats)
            ? rawStats
            : (typeof rawStats === "string" ? rawStats.split(",") : []);
        const picked = new Set(arr.map((s) => String(s || "").trim().toLowerCase()));
        const out = order.filter((k) => picked.has(k));
        return out.length > 0 ? out : ["mean"];
    }

    function formatClusterProfileLabel(p, isTr) {
        const rawLbl = String(p && p.label ? p.label : "").trim();
        const isNoise = Boolean(p && p.is_noise) || (p && p.cluster_id === -1) || /^(noise|gürültü)/i.test(rawLbl);
        if (isNoise) {
            if (!rawLbl) {
                return isTr ? "Gürültü (-1)" : "Noise (-1)";
            }
            if (isTr && /^noise(\s*\(-1\))?$/i.test(rawLbl)) {
                return "Gürültü (-1)";
            }
            return rawLbl;
        }
        return rawLbl || `Cluster ${p.cluster_id}`;
    }

    function buildClusterWaveformsSvgHtml(profilesInfo, isTr, figNum, clName, opts = {}) {
        const profiles = Array.isArray(profilesInfo && profilesInfo.profiles) ? profilesInfo.profiles : [];
        const plottable = profiles.filter((p) => Array.isArray(p.mean_waveform) && p.mean_waveform.length > 0);
        if (plottable.length === 0) return "";

        const figId = String(opts.figId || `rf-wf-fig-${figNum}`);
        const layout = opts.layout === "grid" ? "grid" : "overlay";
        const isGrid = layout === "grid";
        const cols = clampWaveformCols(opts.cols !== undefined ? opts.cols : state.waveformGridCols);
        const sharedY = opts.sharedY !== undefined ? Boolean(opts.sharedY) : Boolean(state.waveformGridSharedY);

        const hasMedianData = plottable.some((p) => Array.isArray(p.median_waveform) && p.median_waveform.length > 0);
        const hasModeData = plottable.some((p) => Array.isArray(p.mode_waveform) && p.mode_waveform.length > 0);
        const hasStdData = plottable.some((p) => Array.isArray(p.std_waveform) && p.std_waveform.length > 0);

        const requestedStats = normalizeWaveformStats(opts.stats !== undefined ? opts.stats : state.waveformStats);
        let activeStats = requestedStats.filter((st) => {
            if (st === "median") return hasMedianData;
            if (st === "mode") return hasModeData;
            return true;
        });
        if (activeStats.length === 0) activeStats = ["mean"];
        const showStd = Boolean(opts.showStd !== undefined ? opts.showStd : state.waveformShowStd) && hasStdData;

        const COLORS = ["#1e40af", "#b91c1c", "#15803d", "#b45309", "#6d28d9", "#0f766e", "#be185d", "#374151"];
        const NOISE_COLOR = "#64748b";
        const xIndices = Array.isArray(profilesInfo.x_axis_indices) ? profilesInfo.x_axis_indices : null;

        const extractPts = (wfArr) => {
            if (!Array.isArray(wfArr) || wfArr.length === 0) return [];
            const useCustomX = xIndices && xIndices.length === wfArr.length;
            const pts = [];
            wfArr.forEach((yv, i) => {
                const numY = Number(yv);
                if (!Number.isFinite(numY)) return;
                const xv = useCustomX && Number.isFinite(Number(xIndices[i])) ? Number(xIndices[i]) : i;
                pts.push([xv, numY]);
            });
            return pts;
        };

        let colorIdx = 0;
        const seriesList = plottable.map((p) => {
            const isNoise = Boolean(p.is_noise) || p.cluster_id === -1 || /^(noise|gürültü)/i.test(String(p.label || "").trim());
            const color = isNoise ? NOISE_COLOR : COLORS[colorIdx++ % COLORS.length];
            const curves = {};
            activeStats.forEach((st) => {
                const rawArr = st === "median"
                    ? p.median_waveform
                    : (st === "mode" ? p.mode_waveform : p.mean_waveform);
                const pts = extractPts(rawArr);
                if (pts.length > 0) curves[st] = pts;
            });
            if (Object.keys(curves).length === 0) {
                const fallbackPts = extractPts(p.mean_waveform);
                if (fallbackPts.length > 0) curves.mean = fallbackPts;
            }

            let stdBand = null;
            if (showStd && Array.isArray(p.mean_waveform) && Array.isArray(p.std_waveform) && p.mean_waveform.length === p.std_waveform.length) {
                const useCustomX = xIndices && xIndices.length === p.mean_waveform.length;
                const upper = [];
                const lower = [];
                for (let i = 0; i < p.mean_waveform.length; i++) {
                    const mVal = Number(p.mean_waveform[i]);
                    const sVal = Math.max(0, Number(p.std_waveform[i]));
                    if (!Number.isFinite(mVal) || !Number.isFinite(sVal)) continue;
                    const xv = useCustomX && Number.isFinite(Number(xIndices[i])) ? Number(xIndices[i]) : i;
                    upper.push([xv, mVal + sVal]);
                    lower.push([xv, mVal - sVal]);
                }
                if (upper.length >= 2) {
                    stdBand = { upper, lower };
                }
            }

            return {
                profile: p,
                isNoise,
                color,
                curves,
                stdBand,
            };
        }).filter((s) => Object.keys(s.curves).length > 0);

        if (seriesList.length === 0) return "";

        const padYRange = (lo, hi) => {
            if (Math.abs(hi - lo) < 1e-12) {
                const pad = Math.max(Math.abs(lo) * 0.15, 0.05);
                return [lo - pad, hi + pad];
            }
            const m = (hi - lo) * 0.08;
            return [lo - m, hi + m];
        };

        const fmtTick = (yv) => (
            Math.abs(yv) > 0 && (Math.abs(yv) < 1e-3 || Math.abs(yv) >= 1e4)
                ? yv.toExponential(2)
                : Number(yv.toFixed(3)).toString()
        );

        let xMin = Infinity;
        let xMax = -Infinity;
        let yMinRaw = Infinity;
        let yMaxRaw = -Infinity;
        const absorbPts = (pts) => {
            pts.forEach(([x, y]) => {
                if (x < xMin) xMin = x;
                if (x > xMax) xMax = x;
                if (y < yMinRaw) yMinRaw = y;
                if (y > yMaxRaw) yMaxRaw = y;
            });
        };
        seriesList.forEach((s) => {
            Object.values(s.curves).forEach(absorbPts);
            if (s.stdBand) {
                absorbPts(s.stdBand.upper);
                absorbPts(s.stdBand.lower);
            }
        });

        if (xMax === xMin) {
            xMin -= 0.5;
            xMax += 0.5;
        }
        const [globalYMin, globalYMax] = padYRange(yMinRaw, yMaxRaw);

        const statLabelTr = { mean: "Ortalama", median: "Medyan", mode: "Mod" };
        const statLabelEn = { mean: "Mean", median: "Median", mode: "Mode" };
        const statNames = activeStats.map((st) => (isTr ? statLabelTr[st] : statLabelEn[st]));
        if (showStd) statNames.push("±1σ");
        const isDefaultMeanOnly = activeStats.length === 1 && activeStats[0] === "mean" && !showStd;

        const figLbl = isTr ? "Şekil" : "Figure";
        const srcLabel = profilesInfo.signal_source_name || clName || "";
        const rawNote = profilesInfo.is_root_raw
            ? (isTr ? "; kök ham sinyal" : "; root raw signal")
            : "";
        const gridNote = isGrid
            ? (isTr ? `; grid, ${cols} kolon` : `; grid, ${cols} cols`)
            : "";
        const statNote = isDefaultMeanOnly ? "" : `; ${statNames.join(", ")}`;
        const capTxt = isTr
            ? `Kümelere göre ortalama sinyal dalga formları (${srcLabel}${rawNote}${statNote}${gridNote}).`
            : `Mean signal waveforms by cluster (${srcLabel}${rawNote}${statNote}${gridNote}).`;

        const multiStat = activeStats.length > 1;
        const curveStyleFor = (st, baseWidth) => {
            if (!multiStat) return { dashAttr: "", width: baseWidth };
            if (st === "median") return { dashAttr: ` stroke-dasharray="6 3"`, width: Math.max(1.4, baseWidth - 0.15) };
            if (st === "mode") return { dashAttr: ` stroke-dasharray="2 2.5"`, width: Math.max(1.4, baseWidth - 0.15) };
            return { dashAttr: "", width: baseWidth };
        };

        const renderStdBandSvg = (band, color, mx, my, fillOpacity, strokeOpacity) => {
            if (!band || band.upper.length < 2) return "";
            const upPts = band.upper.map(([x, y]) => `${mx(x).toFixed(1)},${my(y).toFixed(1)}`);
            const loPts = band.lower.map(([x, y]) => `${mx(x).toFixed(1)},${my(y).toFixed(1)}`);
            const polyPts = upPts.concat(loPts.slice().reverse()).join(" ");
            return (
                `<polygon points="${polyPts}" fill="${color}" fill-opacity="${fillOpacity}" stroke="none"/>` +
                `<polyline points="${upPts.join(" ")}" fill="none" stroke="${color}" stroke-opacity="${strokeOpacity}" stroke-width="0.9" stroke-dasharray="3 2"/>` +
                `<polyline points="${loPts.join(" ")}" fill="none" stroke="${color}" stroke-opacity="${strokeOpacity}" stroke-width="0.9" stroke-dasharray="3 2"/>`
            );
        };

        const renderCurvesSvg = (s, mx, my, baseWidth) => {
            let out = "";
            activeStats.forEach((st) => {
                const pts = s.curves[st];
                if (!pts || pts.length === 0) return;
                const { dashAttr, width } = curveStyleFor(st, baseWidth);
                if (pts.length >= 2) {
                    const pStr = pts.map(([x, y]) => `${mx(x).toFixed(1)},${my(y).toFixed(1)}`).join(" ");
                    out += `<polyline points="${pStr}" fill="none" stroke="${s.color}" stroke-width="${width}"${dashAttr} stroke-linejoin="round" stroke-linecap="round"/>`;
                } else {
                    const [x, y] = pts[0];
                    out += `<circle cx="${mx(x).toFixed(1)}" cy="${my(y).toFixed(1)}" r="3" fill="${s.color}"/>`;
                }
            });
            return out;
        };

        let bodyHtml = "";
        if (!isGrid) {
            const W = 680;
            const padL = 66;
            const padR = 24;
            const colsPerRow = 4;
            const legendRows = Math.max(1, Math.ceil(seriesList.length / colsPerRow));
            const padT = 18 + legendRows * 16 + 10;
            const plotH = 190;
            const padB = 40;
            const H = padT + plotH + padB;
            const plotW = W - padL - padR;

            const mapX = (x) => padL + ((x - xMin) / Math.max(1e-9, xMax - xMin)) * plotW;
            const mapY = (y) => padT + plotH - ((y - globalYMin) / Math.max(1e-12, globalYMax - globalYMin)) * plotH;

            let gridSvg = "";
            for (let i = 0; i < 5; i++) {
                const frac = i / 4;
                const yv = globalYMin + frac * (globalYMax - globalYMin);
                const py = mapY(yv);
                if (i > 0) {
                    gridSvg += `<line x1="${padL}" y1="${py.toFixed(1)}" x2="${padL + plotW}" y2="${py.toFixed(1)}" stroke="currentColor" stroke-opacity="0.14" stroke-dasharray="3 3" stroke-width="1"/>`;
                }
                gridSvg += `<line x1="${padL - 4}" y1="${py.toFixed(1)}" x2="${padL}" y2="${py.toFixed(1)}" stroke="currentColor" stroke-opacity="0.7" stroke-width="1"/>`;
                gridSvg += `<text x="${padL - 8}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" font-size="10" font-family="JetBrains Mono, monospace" fill="currentColor" fill-opacity="0.75">${esc(fmtTick(yv))}</text>`;
            }

            let xAxisSvg = "";
            const tickCount = 6;
            for (let i = 0; i <= tickCount; i++) {
                const frac = i / tickCount;
                const xv = Math.round(xMin + frac * (xMax - xMin));
                const px = mapX(xv);
                xAxisSvg += `<line x1="${px.toFixed(1)}" y1="${padT + plotH}" x2="${px.toFixed(1)}" y2="${padT + plotH + 4}" stroke="currentColor" stroke-opacity="0.7" stroke-width="1"/>`;
                xAxisSvg += `<text x="${px.toFixed(1)}" y="${padT + plotH + 16}" text-anchor="middle" font-size="10" font-family="JetBrains Mono, monospace" fill="currentColor" fill-opacity="0.75">${esc(xv)}</text>`;
            }

            let bandsSvg = "";
            let curvesSvg = "";
            let legendSvg = "";
            const colW = Math.floor(plotW / colsPerRow);
            seriesList.forEach((s, idx) => {
                if (s.stdBand) {
                    bandsSvg += renderStdBandSvg(s.stdBand, s.color, mapX, mapY, "0.12", "0.30");
                }
                curvesSvg += renderCurvesSvg(s, mapX, mapY, 1.8);

                const row = Math.floor(idx / colsPerRow);
                const col = idx % colsPerRow;
                const lx = padL + col * colW;
                const ly = 15 + row * 16;
                const p = s.profile;
                const baseLbl = formatClusterProfileLabel(p, isTr);
                const legTxt = truncateText(`${baseLbl} (n=${Number(p.sample_count || 0)})`, 22);
                legendSvg += `<line x1="${lx}" y1="${ly - 3.5}" x2="${lx + 16}" y2="${ly - 3.5}" stroke="${s.color}" stroke-width="2.2"/>`;
                legendSvg += `<text x="${lx + 21}" y="${ly}" font-size="10.2" font-family="Inter, sans-serif" fill="currentColor">${esc(legTxt)}</text>`;
            });

            const yTitle = isTr ? "Genlik" : "Amplitude";
            const yMid = padT + plotH / 2;
            const xTitle = profilesInfo.signal_length
                ? (isTr ? `Örnek İndeksi (uzunluk = ${profilesInfo.signal_length})` : `Sample Index (length = ${profilesInfo.signal_length})`)
                : (isTr ? "Örnek İndeksi" : "Sample Index");

            bodyHtml = `
                <svg xmlns="${SVG_NS}" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${esc(capTxt)}">
                    ${legendSvg}
                    ${gridSvg}
                    <line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="currentColor" stroke-width="1.2"/>
                    <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="currentColor" stroke-width="1.2"/>
                    ${xAxisSvg}
                    ${bandsSvg}
                    ${curvesSvg}
                    <text transform="rotate(-90 15 ${yMid.toFixed(1)})" x="15" y="${yMid.toFixed(1)}" text-anchor="middle" font-size="11" font-weight="700" font-family="Georgia, serif" fill="currentColor">${esc(yTitle)}</text>
                    <text x="${padL + plotW / 2}" y="${H - 7}" text-anchor="middle" font-size="11" font-weight="700" font-family="Georgia, serif" fill="currentColor">${esc(xTitle)}</text>
                </svg>
            `;
        } else {
            const CW = 320;
            const CH = 175;
            const cPadL = 48;
            const cPadR = 12;
            const cPadT = 10;
            const cPadB = 26;
            const cPlotW = CW - cPadL - cPadR;
            const cPlotH = CH - cPadT - cPadB;

            const cellsHtml = seriesList.map((s) => {
                const p = s.profile;
                const baseLbl = formatClusterProfileLabel(p, isTr);
                const headTxt = `${baseLbl} (n=${Number(p.sample_count || 0)})`;

                let cyMin = globalYMin;
                let cyMax = globalYMax;
                if (!sharedY) {
                    let lo = Infinity;
                    let hi = -Infinity;
                    const scanY = (pts) => {
                        pts.forEach(([, y]) => {
                            if (y < lo) lo = y;
                            if (y > hi) hi = y;
                        });
                    };
                    Object.values(s.curves).forEach(scanY);
                    if (s.stdBand) {
                        scanY(s.stdBand.upper);
                        scanY(s.stdBand.lower);
                    }
                    [cyMin, cyMax] = padYRange(lo, hi);
                }

                const cMapX = (x) => cPadL + ((x - xMin) / Math.max(1e-9, xMax - xMin)) * cPlotW;
                const cMapY = (y) => cPadT + cPlotH - ((y - cyMin) / Math.max(1e-12, cyMax - cyMin)) * cPlotH;

                let cGridSvg = "";
                for (let i = 0; i < 4; i++) {
                    const frac = i / 3;
                    const yv = cyMin + frac * (cyMax - cyMin);
                    const py = cMapY(yv);
                    if (i > 0) {
                        cGridSvg += `<line x1="${cPadL}" y1="${py.toFixed(1)}" x2="${cPadL + cPlotW}" y2="${py.toFixed(1)}" stroke="currentColor" stroke-opacity="0.14" stroke-dasharray="3 3" stroke-width="1"/>`;
                    }
                    cGridSvg += `<line x1="${cPadL - 3}" y1="${py.toFixed(1)}" x2="${cPadL}" y2="${py.toFixed(1)}" stroke="currentColor" stroke-opacity="0.65" stroke-width="1"/>`;
                    cGridSvg += `<text x="${cPadL - 6}" y="${(py + 3.2).toFixed(1)}" text-anchor="end" font-size="9.5" font-family="JetBrains Mono, monospace" fill="currentColor" fill-opacity="0.75">${esc(fmtTick(yv))}</text>`;
                }

                let cXSvg = "";
                const cXTicks = 3;
                for (let i = 0; i <= cXTicks; i++) {
                    const frac = i / cXTicks;
                    const xv = Math.round(xMin + frac * (xMax - xMin));
                    const px = cMapX(xv);
                    cXSvg += `<line x1="${px.toFixed(1)}" y1="${cPadT + cPlotH}" x2="${px.toFixed(1)}" y2="${cPadT + cPlotH + 3}" stroke="currentColor" stroke-opacity="0.65" stroke-width="1"/>`;
                    cXSvg += `<text x="${px.toFixed(1)}" y="${cPadT + cPlotH + 15}" text-anchor="middle" font-size="9.5" font-family="JetBrains Mono, monospace" fill="currentColor" fill-opacity="0.75">${esc(xv)}</text>`;
                }

                const bandSvg = s.stdBand ? renderStdBandSvg(s.stdBand, s.color, cMapX, cMapY, "0.16", "0.42") : "";
                const curveSvg = renderCurvesSvg(s, cMapX, cMapY, 1.9);

                return `
                    <div class="rf-wf-grid-cell">
                        <div class="rf-wf-cell-head" title="${esc(headTxt)}">
                            <span class="rf-wf-cell-swatch" style="background: ${s.color};"></span>
                            <span class="rf-wf-cell-title">${esc(headTxt)}</span>
                        </div>
                        <svg xmlns="${SVG_NS}" viewBox="0 0 ${CW} ${CH}" role="img" aria-label="${esc(headTxt)}">
                            ${cGridSvg}
                            <line x1="${cPadL}" y1="${cPadT + cPlotH}" x2="${cPadL + cPlotW}" y2="${cPadT + cPlotH}" stroke="currentColor" stroke-width="1.1"/>
                            <line x1="${cPadL}" y1="${cPadT}" x2="${cPadL}" y2="${cPadT + cPlotH}" stroke="currentColor" stroke-width="1.1"/>
                            ${cXSvg}
                            ${bandSvg}
                            ${curveSvg}
                        </svg>
                    </div>
                `;
            }).join("");

            bodyHtml = `<div class="rf-wf-grid" style="--rf-wf-cols: ${cols};">${cellsHtml}</div>`;
        }

        const isStatActive = (st) => activeStats.includes(st);
        const statLegendItems = [];
        if (multiStat || showStd) {
            if (isStatActive("mean")) {
                statLegendItems.push(`<span class="rf-wf-stat-legend-item"><span class="rf-wf-stat-swatch"></span><span>${isTr ? "Mean (Ortalama)" : "Mean"}</span></span>`);
            }
            if (isStatActive("median")) {
                statLegendItems.push(`<span class="rf-wf-stat-legend-item"><span class="rf-wf-stat-swatch${multiStat ? " is-dashed" : ""}"></span><span>${isTr ? "Median (Medyan)" : "Median"}</span></span>`);
            }
            if (isStatActive("mode")) {
                statLegendItems.push(`<span class="rf-wf-stat-legend-item"><span class="rf-wf-stat-swatch${multiStat ? " is-dotted" : ""}"></span><span>${isTr ? "Mode (Mod)" : "Mode"}</span></span>`);
            }
            if (showStd) {
                statLegendItems.push(`<span class="rf-wf-stat-legend-item"><span class="rf-wf-stat-swatch is-band"></span><span>&plusmn;1&sigma;</span></span>`);
            }
        }
        const statLegendHtml = statLegendItems.length > 0
            ? `<div class="rf-wf-stat-legend">${statLegendItems.join("")}</div>`
            : "";

        const gridOptsHtml = isGrid
            ? `
                <div class="rf-wf-grid-opts">
                    <label class="rf-wf-cols-label">
                        <span>${isTr ? "Kolon" : "Cols"}</span>
                        <input type="number" min="1" max="12" step="1" value="${cols}" data-rf-wf-cols class="form-control form-control-sm mono rf-wf-cols-input" aria-label="${isTr ? "Izgara kolon sayısı" : "Grid columns"}">
                    </label>
                    <label class="rf-opt-check">
                        <input type="checkbox" data-rf-wf-shared-y ${sharedY ? "checked" : ""}>
                        <span>${isTr ? "Ortak Y" : "Shared Y"}</span>
                    </label>
                </div>
            `
            : "";

        return `
            <div class="rf-figure-box" data-rf-wf-fig-id="${esc(figId)}">
                <div class="rf-wf-controls">
                    <div class="rf-mode-toggle" role="group" aria-label="${isTr ? "Dalga formu görünümü" : "Waveform view layout"}">
                        <button type="button" class="btn ${!isGrid ? "btn-primary" : "btn-ghost"} btn-xs" data-rf-wf-layout="overlay" aria-pressed="${!isGrid ? "true" : "false"}">Overlay</button>
                        <button type="button" class="btn ${isGrid ? "btn-primary" : "btn-ghost"} btn-xs" data-rf-wf-layout="grid" aria-pressed="${isGrid ? "true" : "false"}">Grid</button>
                    </div>
                    <div class="rf-mode-toggle" role="group" aria-label="${isTr ? "Dalga formu istatistikleri" : "Waveform statistics"}">
                        <button type="button" class="btn ${isStatActive("mean") ? "btn-primary" : "btn-ghost"} btn-xs" data-rf-wf-stat="mean" aria-pressed="${isStatActive("mean") ? "true" : "false"}" title="${isTr ? "Ortalama (Mean) — düz çizgi" : "Mean — solid line"}">Mean</button>
                        <button type="button" class="btn ${isStatActive("median") ? "btn-primary" : "btn-ghost"} btn-xs" data-rf-wf-stat="median" aria-pressed="${isStatActive("median") ? "true" : "false"}" ${hasMedianData ? "" : "disabled"} title="${isTr ? "Medyan (Median) — kesikli çizgi" : "Median — dashed line"}">Median</button>
                        <button type="button" class="btn ${isStatActive("mode") ? "btn-primary" : "btn-ghost"} btn-xs" data-rf-wf-stat="mode" aria-pressed="${isStatActive("mode") ? "true" : "false"}" ${hasModeData ? "" : "disabled"} title="${isTr ? "Mod (Mode) — noktalı çizgi" : "Mode — dotted line"}">Mode</button>
                    </div>
                    <label class="rf-opt-check" title="${isTr ? "±1σ standart sapma bandını göster" : "Show ±1σ standard deviation band"}">
                        <input type="checkbox" data-rf-wf-show-std ${showStd ? "checked" : ""} ${hasStdData ? "" : "disabled"}>
                        <span>&plusmn;1&sigma;</span>
                    </label>
                    ${gridOptsHtml}
                </div>
                <div class="rf-wf-body">${statLegendHtml}${bodyHtml}</div>
                <div class="rf-figure-caption"><strong>${figLbl} ${figNum}.</strong> ${esc(capTxt)}</div>
            </div>
        `;
    }

    function renderStatusBadgeHtml(status) {
        const s = String(status || "unknown").trim().toLowerCase();
        let cls = "";
        if (s === "verified" || s === "ok" || s === "valid") cls = "is-verified";
        else if (s === "missing" || s === "missing_on_disk" || s === "missing_file" || s === "not_found" || s === "mismatch" || s === "checksum_mismatch" || s === "corrupted" || s === "error") cls = "is-missing";
        else if (s === "unreadable" || s === "unverified" || s === "unavailable" || s === "invalid" || s === "modified") cls = "is-warning";
        return `<span class="rf-status-badge${cls ? " " + cls : ""}">${esc(s || "unknown")}</span>`;
    }

    function renderSeverityBadgeHtml(severity) {
        const s = String(severity || "info").trim().toLowerCase();
        let cls = "is-info";
        if (s === "critical" || s === "error" || s === "high") cls = "is-error";
        else if (s === "warning" || s === "warn" || s === "medium") cls = "is-warning";
        return `<span class="rf-severity-badge ${cls}">${esc(s || "info")}</span>`;
    }

    function severityBoxClass(severity) {
        const s = String(severity || "info").trim().toLowerCase();
        if (s === "critical" || s === "error" || s === "high") return "is-error";
        if (s === "warning" || s === "warn" || s === "medium") return "is-warning";
        return "is-info";
    }

    function humanizeFieldKey(key) {
        return String(key || "")
            .replace(/_/g, " ")
            .replace(/\b\w/g, (ch) => ch.toUpperCase());
    }

    function wireManuscriptTocLinks(containerEl) {
        if (!containerEl) return;
        containerEl.querySelectorAll("[data-rf-toc-target]").forEach((lnk) => {
            lnk.addEventListener("click", (e) => {
                e.preventDefault();
                const targetId = lnk.getAttribute("data-rf-toc-target");
                const targetEl = targetId ? document.getElementById(targetId) : null;
                if (targetEl) targetEl.scrollIntoView({ behavior: "smooth", block: "start" });
            });
        });
    }

    function formatShapeDtypeCell(shapeVal, dtypeVal) {
        let shapeStr = "—";
        if (Array.isArray(shapeVal) && shapeVal.length > 0) {
            shapeStr = shapeVal.map((x) => (Number.isFinite(Number(x)) ? Number(x).toLocaleString("en-US") : String(x))).join(" × ");
        } else if (typeof shapeVal === "string" && shapeVal.trim()) {
            shapeStr = shapeVal.trim();
        }
        if (dtypeVal && String(dtypeVal).trim()) {
            return shapeStr !== "—" ? `${shapeStr} (${String(dtypeVal).trim()})` : String(dtypeVal).trim();
        }
        return shapeStr;
    }

    function formatMissingValuesCell(mv) {
        if (!mv || typeof mv !== "object") return "—";
        if (mv.nan_count === null || mv.nan_count === undefined) return "—";
        const ratio = mv.missing_ratio !== null && mv.missing_ratio !== undefined
            ? Number(mv.missing_ratio) === 0
                ? "0%"
                : `${(Number(mv.missing_ratio) * 100).toFixed(4)}%`
            : "—";
        return `NaN=${mv.nan_count}, Inf=${mv.inf_count ?? 0} (${ratio})`;
    }

    function renderProvenanceReportPaperHtml(lineage, prov) {
        const isTr = (prov.lang || lineage.lang || state.reportLang) === "tr";
        const secs = prov.sections || {};
        const titles = prov.section_titles || {};
        const idSec = secs.report_identification || {};
        const execSec = secs.executive_summary || {};
        const dsSec = secs.dataset_provenance || {};
        const linSec = secs.dataset_lineage || {};
        const histSec = secs.processing_history || {};
        const txSec = secs.transformation_parameters || {};
        const dagSec = secs.provenance_lineage_graph || {};
        const regSec = secs.artifact_registry || {};
        const intSec = secs.data_integrity_and_checksums || {};
        const reproSec = secs.reproducibility_statement || {};

        const targetEnt = idSec.target_entity || {};
        const targetLabel = prov.target_label || targetEnt.label || (lineage.target_node && lineage.target_node.label) || lineage.entity_id || "Entity";
        const reportId = prov.report_id || idSec.report_id || "PROV-—";
        const reportVer = idSec.report_version || prov.schema_version || "2.0";
        const linkedExpId = prov.linked_experiment_id || idSec.linked_experiment_id || "EXP-—";
        const projectName = prov.project_name || idSec.project_name || lineage.project_id || "—";
        const projectId = prov.project_id || idSec.project_id || lineage.project_id || "—";
        const entityType = prov.entity_type || targetEnt.type || lineage.entity_type || "—";
        const entityId = prov.entity_id || targetEnt.id || lineage.entity_id || "—";
        const genUtc = prov.generated_at_utc || idSec.generated_at_utc || "";
        const narrative = execSec.narrative || prov.narrative || lineage.methods_narrative || "";

        const tblLbl = isTr ? "Tablo" : "Table";
        let tblNum = 0;
        const capHtml = (txt) => {
            tblNum += 1;
            return `<div class="rf-table-caption"><strong>${tblLbl} ${tblNum}.</strong> ${esc(txt)}</div>`;
        };
        const secHeading = (key, fallbackTitle) => {
            const t = titles[key] || fallbackTitle;
            return `<h2 class="rf-paper-h2">${esc(t)}</h2>`;
        };

        const provSpecs = [
            { key: "report_identification", toc: isTr ? "Kimlik" : "Identification", title: "1. Report Identification" },
            { key: "executive_summary", toc: isTr ? "Özet" : "Executive Summary", title: "2. Executive Summary" },
            { key: "dataset_provenance", toc: isTr ? "Veri Kökeni" : "Dataset Provenance", title: "3. Dataset Provenance" },
            { key: "dataset_lineage", toc: isTr ? "Soy Ağacı" : "Dataset Lineage", title: "4. Dataset Lineage" },
            { key: "processing_history", toc: isTr ? "İşlem Geçmişi" : "Processing History", title: "5. Processing History" },
            { key: "transformation_parameters", toc: isTr ? "Dönüşümler" : "Transformations", title: "6. Transformation Parameters" },
            { key: "provenance_lineage_graph", toc: isTr ? "Köken DAG" : "Lineage DAG", title: "7. Provenance Lineage Graph (DAG)" },
            { key: "artifact_registry", toc: isTr ? "Artefaktlar" : "Artifact Registry", title: "8. Artifact Registry" },
            { key: "data_integrity_and_checksums", toc: isTr ? "Bütünlük" : "Data Integrity", title: "9. Data Integrity & Checksums" },
            { key: "reproducibility_statement", toc: isTr ? "Tekrarlanabilirlik" : "Reproducibility", title: "10. Reproducibility Statement" },
        ];

        const tocHtml = `
            <nav class="rf-paper-toc" aria-label="${isTr ? "Bölüm dizini" : "Provenance section index"}">
                ${provSpecs
                    .map((sp, i) => `<a href="#rf-prov-sec-${esc(sp.key)}" class="rf-paper-toc-link" data-rf-toc-target="rf-prov-sec-${esc(sp.key)}">${i + 1}. ${esc(sp.toc)}</a>`)
                    .join("")}
            </nav>
        `;

        // 1. Report Identification
        const idPairs = [
            [isTr ? "Rapor ID" : "Report ID", reportId],
            [isTr ? "Rapor Sürümü" : "Report Version", `v${reportVer}`],
            [isTr ? "Eşlik Eden Deney ID" : "Linked Experiment ID", linkedExpId],
            [isTr ? "Proje" : "Project", `${projectName} (${projectId})`],
            [isTr ? "Hedef Varlık" : "Target Entity", `${entityType} (${entityId}) — ${targetLabel}`],
            [isTr ? "Hedef Aşama" : "Target Stage", targetEnt.stage || "—"],
            [isTr ? "Kök Veri Seti ID" : "Root Dataset ID", idSec.root_dataset_id || "—"],
            [isTr ? "Aktif Veri Seti ID" : "Active Dataset ID", idSec.active_dataset_id || "—"],
            [isTr ? "Model ID Listesi" : "Model IDs", Array.isArray(idSec.model_ids) && idSec.model_ids.length ? idSec.model_ids.join(", ") : "—"],
            [isTr ? "Eğitim Koşusu ID Listesi" : "Training Run IDs", Array.isArray(idSec.training_run_ids) && idSec.training_run_ids.length ? idSec.training_run_ids.join(", ") : "—"],
            [isTr ? "Kümeleme ID Listesi" : "Clustering IDs", Array.isArray(idSec.clustering_ids) && idSec.clustering_ids.length ? idSec.clustering_ids.join(", ") : "—"],
            [isTr ? "Oluşturulma (UTC)" : "Generated (UTC)", genUtc ? formatTimestamp(genUtc) : "—"],
        ];
        const sec1Html = `
            <section id="rf-prov-sec-report_identification" class="rf-paper-section">
                ${secHeading("report_identification", "1. Report Identification")}
                ${capHtml(isTr ? "Rapor kimliği ve çapraz referans özet bilgileri." : "Report identification and cross-reference metadata.")}
                ${renderBooktabsKvTable(idPairs, isTr, isTr ? ["Alan", "Değer"] : ["Field", "Value"])}
            </section>
        `;

        // 2. Executive Summary
        const sm = execSec.summary_metrics || {};
        const kpiCards = [
            { label: isTr ? "Veri Seti Sürümleri" : "Dataset Revisions", val: Number(sm.dataset_revisions ?? (dsSec.datasets || []).length).toLocaleString("en-US") },
            { label: isTr ? "Dönüşüm Adımları" : "Transformation Steps", val: Number(sm.transformation_steps ?? (txSec.transformations || []).length).toLocaleString("en-US") },
            { label: isTr ? "Toplam Artefakt" : "Total Artifacts", val: Number(sm.total_artifacts ?? (regSec.artifacts || []).length).toLocaleString("en-US") },
            { label: isTr ? "Doğrulanmış Artefakt" : "Verified Artifacts", val: Number(sm.verified_artifacts ?? 0).toLocaleString("en-US") },
            { label: isTr ? "Bütünlük Uyuşmazlığı" : "Discrepancies", val: Number(sm.discrepancy_count ?? (intSec.discrepancies || []).length).toLocaleString("en-US") },
        ];
        const sec2Html = `
            <section id="rf-prov-sec-executive_summary" class="rf-paper-section">
                ${secHeading("executive_summary", "2. Executive Summary")}
                <div class="rf-paper-abstract" style="margin-top: 8px;">
                    <div class="rf-paper-abstract-head">
                        <span class="rf-paper-abstract-label">${isTr ? "Özet ve Yöntem Anlatımı." : "Executive Narrative."}</span>
                        <button type="button" id="rf-copy-narrative-btn" class="btn btn-secondary btn-xs" style="font-family: Inter, sans-serif;">
                            ${iconHtml("copy", "icon-xs")}
                            <span>${isTr ? "Metni Kopyala" : "Copy Narrative"}</span>
                        </button>
                    </div>
                    <div>${esc(narrative || "—")}</div>
                </div>
                <div class="rf-prov-kpi-strip">
                    ${kpiCards
                        .map(
                            (k) => `
                            <div class="rf-prov-kpi-item">
                                <div class="rf-prov-kpi-label">${esc(k.label)}</div>
                                <div class="rf-prov-kpi-val">${esc(k.val)}</div>
                            </div>
                        `
                        )
                        .join("")}
                </div>
            </section>
        `;

        // 3. Dataset Provenance
        const dsRowsList = Array.isArray(dsSec.datasets) ? dsSec.datasets : [];
        let dsProvBody = `<div class="rf-na-note">${esc(isTr ? "Bu varlık için veri seti kaydı bulunmamaktadır." : "No datasets linked in this entity's provenance subgraph.")}</div>`;
        if (dsRowsList.length > 0) {
            const dsHdr = isTr
                ? ["Veri Seti", "Aşama", "Boyut", "Dtype", "Eksik Değerler", "Boyut (Bayt)", "Veri Sürümü"]
                : ["Dataset", "Stage", "Shape", "Dtype", "Missing Values", "Size", "Data Version"];
            const dsRows = dsRowsList.map((d) => {
                const subBits = [d.artifact_id || d.dataset_id, d.original_filename].filter(Boolean).join(" · ");
                const dsCell = {
                    html: true,
                    value: `<strong>${esc(d.name || d.dataset_id || "—")}</strong>${subBits ? `<div class="rf-cell-sub rf-mono">${esc(subBits)}</div>` : ""}`,
                };
                return [
                    dsCell,
                    d.stage_label || d.node_kind || "—",
                    d.shape || "—",
                    d.dtype || "—",
                    formatMissingValuesCell(d.missing_values),
                    formatFileSize(d.file_size_bytes),
                    d.data_version || "—",
                ];
            });
            dsProvBody =
                capHtml(isTr ? "Köken grafiğindeki veri setlerinin boyut, tür, eksik değer ve sürüm özeti." : "Dataset provenance, dimensions, data types, missingness audit, and data versions.") +
                renderBooktabsTable(dsHdr, dsRows, { rightCols: [5], monoCols: [2, 3, 6], keyCol: true });
        }
        const sec3Html = `
            <section id="rf-prov-sec-dataset_provenance" class="rf-paper-section">
                ${secHeading("dataset_provenance", "3. Dataset Provenance")}
                ${dsProvBody}
            </section>
        `;

        // 4. Dataset Lineage
        const linChain = Array.isArray(linSec.chain) ? linSec.chain : [];
        let dsLinBody = `<div class="rf-na-note">${esc(isTr ? "Veri seti türetme zinciri bulunmamaktadır." : "No dataset derivation chain is present.")}</div>`;
        if (linChain.length > 0) {
            const linHdr = isTr
                ? ["#", "Üst → Alt Veri Seti", "Aşama", "Boyut", "Rol", "Artefakt ID"]
                : ["#", "Parent → Child", "Stage", "Shape", "Role", "Artifact ID"];
            const linRows = linChain.map((item) => {
                const arrow = item.parent_dataset_id
                    ? `${item.parent_dataset_id} → ${item.dataset_id}`
                    : `ORIGIN → ${item.dataset_id}`;
                return [
                    String(item.step_order ?? ""),
                    {
                        html: true,
                        value: `<span class="rf-mono">${esc(arrow)}</span>${item.dataset_name ? `<div class="rf-cell-sub">${esc(item.dataset_name)}</div>` : ""}`,
                    },
                    item.stage_label || item.node_kind || "—",
                    item.shape || "—",
                    item.role || "—",
                    item.artifact_id || "—",
                ];
            });
            dsLinBody =
                capHtml(isTr ? "Sıralı veri seti türetme zinciri (üst → alt)." : "Ordered dataset derivation lineage chain (parent → child).") +
                renderBooktabsTable(linHdr, linRows, { rightCols: [0], monoCols: [3, 5] });
        }
        const sec4Html = `
            <section id="rf-prov-sec-dataset_lineage" class="rf-paper-section">
                ${secHeading("dataset_lineage", "4. Dataset Lineage")}
                ${dsLinBody}
            </section>
        `;

        // 5. Processing History (concise cross-ref for model/training, NO model layer table dump!)
        const histSteps = Array.isArray(histSec.steps) ? histSec.steps : [];
        let histBody = `<div class="rf-na-note">${esc(isTr ? "İşlem adımı kaydedilmemiştir." : "No processing steps recorded.")}</div>`;
        if (histSteps.length > 0) {
            const hHdr = isTr
                ? ["Adım", "Aşama", "Varlık", "Giriş → Çıkış", "Boyut", "Oluşturulma"]
                : ["Step", "Stage", "Entity", "Input → Output", "Shape", "Created"];
            const hRows = histSteps.map((st) => {
                const inStr = Array.isArray(st.input_ids) && st.input_ids.length ? st.input_ids.join(", ") : "origin";
                const outStr = st.output_id || st.entity_id || "—";
                const isMlCrossRef = st.node_kind === "model" || st.node_kind === "training_run" || Boolean(st.cross_reference);
                const xref = st.cross_reference || {};
                const xrefBadge = isMlCrossRef
                    ? `<div class="rf-cell-sub"><em>${esc(isTr ? "Çapraz Ref:" : "Companion Ref:")}</em> <code>${esc(xref.linked_experiment_id || linkedExpId)}</code></div>`
                    : "";
                const noteText = st.summary_text ? `<div class="rf-cell-sub">${esc(truncateText(st.summary_text, 150))}</div>` : "";
                const entityCell = {
                    html: true,
                    value: `<strong>${esc(st.title || st.entity_id || "—")}</strong>${st.artifact_id ? `<div class="rf-cell-sub rf-mono">${esc(st.artifact_id)}</div>` : ""}${xrefBadge}${noteText}`,
                };
                return [
                    String(st.step_number ?? ""),
                    st.stage_label || st.node_kind || "—",
                    entityCell,
                    `${inStr} → ${outStr}`,
                    st.shape || "—",
                    st.created_at ? formatTimestamp(st.created_at) : "—",
                ];
            });
            histBody =
                capHtml(isTr ? "Kronolojik işlem geçmişi (model ve eğitim düğümleri yalnızca çapraz referans olarak gösterilir)." : "Chronological processing history (model and training steps cross-referenced to companion ML Experiment Record).") +
                renderBooktabsTable(hHdr, hRows, { rightCols: [0], monoCols: [3, 4] });
        }
        const sec5Html = `
            <section id="rf-prov-sec-processing_history" class="rf-paper-section">
                ${secHeading("processing_history", "5. Processing History")}
                ${histBody}
            </section>
        `;

        // 6. Transformation Parameters
        const txParts = [];
        if (txSec.excluded_ml_details_note) {
            txParts.push(`<div class="rf-na-note" style="margin-bottom: 12px;">${esc(txSec.excluded_ml_details_note)}</div>`);
        }
        (txSec.signal_processing_pipelines || []).forEach((pipe) => {
            const pSteps = Array.isArray(pipe.pipeline_steps) ? pipe.pipeline_steps : [];
            const pHdr = isTr ? ["#", "İşlem", "Parametreler"] : ["#", "Operation", "Parameters"];
            const pRows = pSteps.map((ps, idx) => [
                String(ps.step_index ?? idx + 1),
                ps.operation || `op_${idx + 1}`,
                formatAcademicVal(ps.params || {}),
            ]);
            txParts.push(`
                <h3 class="rf-paper-h3">${isTr ? "Sinyal Ön İşleme Hattı" : "Signal Processing Pipeline"}: ${esc(pipe.title || pipe.dataset_id)}</h3>
                ${capHtml(isTr ? `Sinyal ön işleme adımları (${pipe.dataset_id || ""}).` : `Signal processing operations (${pipe.dataset_id || ""}).`)}
                ${pRows.length ? renderBooktabsTable(pHdr, pRows, { rightCols: [0], monoCols: [1] }) : `<div class="rf-na-note">${esc(isTr ? "İşlem adımı yok." : "No pipeline operations recorded.")}</div>`}
            `);
        });
        const renderParamKvBlock = (heading, caption, obj) => {
            const entries = Object.entries(obj || {}).filter(([, v]) => v !== null && v !== undefined && v !== "" && !(Array.isArray(v) && v.length === 0));
            if (entries.length === 0) return "";
            return `
                <h3 class="rf-paper-h3">${esc(heading)}</h3>
                ${capHtml(caption)}
                ${renderBooktabsKvTable(entries, isTr)}
            `;
        };
        (txSec.dataset_splits || []).forEach((rec) => {
            txParts.push(renderParamKvBlock(
                `${isTr ? "Veri Seti Bölme" : "Dataset Split"}: ${rec.title || rec.dataset_id}`,
                isTr ? `Bölme parametreleri (${rec.dataset_id || ""}).` : `Split parameters (${rec.dataset_id || ""}).`,
                rec.split_info
            ));
        });
        (txSec.dataset_balancing || []).forEach((rec) => {
            txParts.push(renderParamKvBlock(
                `${isTr ? "Veri Seti Dengeleme" : "Dataset Balancing"}: ${rec.title || rec.dataset_id}`,
                isTr ? `Dengeleme parametreleri (${rec.dataset_id || ""}).` : `Balancing parameters (${rec.dataset_id || ""}).`,
                rec.balance_info
            ));
        });
        (txSec.dataset_shuffles || []).forEach((rec) => {
            txParts.push(renderParamKvBlock(
                `${isTr ? "Veri Seti Karıştırma" : "Dataset Shuffle"}: ${rec.title || rec.dataset_id}`,
                isTr ? `Karıştırma parametreleri (${rec.dataset_id || ""}).` : `Shuffle parameters (${rec.dataset_id || ""}).`,
                rec.shuffle_info
            ));
        });
        (txSec.feature_extractions || []).forEach((rec) => {
            txParts.push(renderParamKvBlock(
                `${isTr ? "Özellik Çıkarımı" : "Feature Extraction"}: ${rec.title || rec.feature_id}`,
                isTr ? `Özellik çıkarım referansı (${rec.feature_id || ""}).` : `Feature extraction reference (${rec.feature_id || ""}).`,
                {
                    layer_id: rec.layer_id,
                    model_id: rec.model_id,
                    dataset_id: rec.dataset_id,
                    shape: rec.shape,
                    linked_experiment_id: rec.linked_experiment_id,
                }
            ));
        });
        (txSec.clustering_operations || []).forEach((rec) => {
            const hp = Object.assign({}, rec.hyperparameters || {});
            if (rec.algorithm && !hp.algorithm) hp.algorithm = rec.algorithm;
            txParts.push(renderParamKvBlock(
                `${isTr ? "Kümeleme Parametreleri" : "Clustering Parameters"}: ${rec.title || rec.clustering_id}`,
                isTr ? `Kümeleme algoritması ve hiperparametreleri (${rec.clustering_id || ""}).` : `Clustering algorithm and hyperparameters (${rec.clustering_id || ""}).`,
                hp
            ));
        });
        (txSec.workflow_operations || []).forEach((rec) => {
            txParts.push(renderParamKvBlock(
                `${isTr ? "İş Akışı Veri Seti" : "Workflow Dataset"}: ${rec.title || rec.dataset_id}`,
                isTr ? `İş akışı parametreleri (${rec.dataset_id || ""}).` : `Workflow parameters (${rec.dataset_id || ""}).`,
                rec.parameters
            ));
        });
        const txContentHtml = txParts.filter(Boolean).join("");
        const sec6Html = `
            <section id="rf-prov-sec-transformation_parameters" class="rf-paper-section">
                ${secHeading("transformation_parameters", "6. Transformation Parameters")}
                ${txContentHtml || `<div class="rf-na-note">${esc(isTr ? "Bu köken zincirinde parametreli veri dönüşümü bulunmamaktadır." : "No parameterized data transformations recorded in this lineage.")}</div>`}
            </section>
        `;

        // 7. Provenance Lineage Graph (DAG)
        const dagStages = Array.isArray(dagSec.stages) ? dagSec.stages : [];
        const dagNote = isTr
            ? `Yönlü çevrimsiz köken grafiği (DAG), ${dagSec.node_count ?? 0} düğüm, ${dagSec.edge_count ?? 0} kenar ve ${dagStages.length} aşamadan oluşmaktadır. Etkileşimli grafik yukarıdaki tuvalde ve dışa aktarılan PDF Şekil 1'de sunulmaktadır.`
            : `The canonical provenance DAG comprises ${dagSec.node_count ?? 0} node(s), ${dagSec.edge_count ?? 0} directed edge(s), and ${dagStages.length} stage(s). See the interactive DAG canvas above and exported PDF Figure 1 for full visual routing.`;
        let dagTableHtml = "";
        if (dagStages.length > 0) {
            const stHdr = isTr ? ["Aşama", "Düğüm Sayısı", "Düğüm Türleri"] : ["Stage", "Node Count", "Node Kinds"];
            const stRows = dagStages.map((s) => [
                String(s.stage ?? 0),
                String(s.node_count ?? 0),
                Array.isArray(s.node_kinds) ? s.node_kinds.join(", ") : "—",
            ]);
            dagTableHtml =
                capHtml(isTr ? "Köken grafiği aşama dağılım özeti." : "Provenance DAG stage distribution summary.") +
                renderBooktabsTable(stHdr, stRows, { rightCols: [0, 1], monoCols: [2] });
        }
        const sec7Html = `
            <section id="rf-prov-sec-provenance_lineage_graph" class="rf-paper-section">
                ${secHeading("provenance_lineage_graph", "7. Provenance Lineage Graph (DAG)")}
                <p class="rf-paper-prose">${esc(dagNote)}</p>
                ${dagTableHtml}
            </section>
        `;

        // 8. Artifact Registry (Artifact ID, Name, Type, Parent, Shape/Dtype, Size, Status)
        const regArts = Array.isArray(regSec.artifacts) ? regSec.artifacts : [];
        let regBody = `<div class="rf-na-note">${esc(isTr ? "Kayıtlı artefakt bulunmamaktadır." : "No artifacts registered.")}</div>`;
        if (regArts.length > 0) {
            const regHdr = isTr
                ? ["Artefakt ID", "Ad", "Tür", "Üst", "Boyut / Tür", "Dosya Boyutu", "Durum"]
                : ["Artifact ID", "Name", "Type", "Parent", "Shape / Dtype", "Size", "Status"];
            const regRows = regArts.map((a) => [
                a.artifact_id || "—",
                a.artifact_name || a.name || a.entity_id || "—",
                a.artifact_type || a.type || a.entity_type || "—",
                a.parent_artifact_id || a.source_id || "—",
                formatShapeDtypeCell(a.shape, a.data_type || a.dtype || a.file_format),
                formatFileSize(a.file_size_bytes ?? a.size_bytes),
                { html: true, value: renderStatusBadgeHtml(a.integrity_status || a.status) },
            ]);
            regBody =
                capHtml(isTr ? "Kayıtlı veri, özellik, model ve kümeleme artefakt envanteri." : "Registered provenance artifact inventory across datasets, models, features, and clusterings.") +
                renderBooktabsTable(regHdr, regRows, { rightCols: [5], monoCols: [0, 2, 3, 4] });
        }
        const sec8Html = `
            <section id="rf-prov-sec-artifact_registry" class="rf-paper-section">
                ${secHeading("artifact_registry", "8. Artifact Registry")}
                ${regBody}
            </section>
        `;

        // 9. Data Integrity & Checksums
        const auditEntries = Array.isArray(intSec.audit_entries) ? intSec.audit_entries : [];
        const discrepancies = Array.isArray(intSec.discrepancies) ? intSec.discrepancies : [];
        let intTableHtml = `<div class="rf-na-note">${esc(isTr ? "Denetlenecek dosya destekli artefakt bulunmamaktadır." : "No file-backed artifacts present for checksum auditing.")}</div>`;
        if (auditEntries.length > 0) {
            const intHdr = isTr
                ? ["Artefakt ID", "Ad", "Durum", "Boyut", "SHA-256"]
                : ["Artifact ID", "Name", "Status", "Size", "SHA-256"];
            const intRows = auditEntries.map((row) => [
                row.artifact_id || "—",
                row.artifact_name || "—",
                { html: true, value: renderStatusBadgeHtml(row.integrity_status) },
                formatFileSize(row.file_size_bytes),
                { html: true, value: renderDigestChipHtml(row.sha256) },
            ]);
            intTableHtml =
                capHtml(isTr ? "Dosya destekli artefaktların SHA-256 doğrulama denetim tablosu." : "Cryptographic SHA-256 integrity audit for file-backed artifacts.") +
                renderBooktabsTable(intHdr, intRows, { rightCols: [3], monoCols: [0] });
        }
        let discBoxHtml = "";
        if (discrepancies.length > 0) {
            discBoxHtml = `
                <div class="rf-discrepancy-box is-error">
                    <div class="rf-discrepancy-box-head">
                        <span>${esc(isTr ? `Veri Bütünlüğü Uyarısı (${discrepancies.length} Uyuşmazlık)` : `Data Integrity Warning (${discrepancies.length} Discrepancy${discrepancies.length === 1 ? "" : "ies"} Flagged)`)}</span>
                        ${renderSeverityBadgeHtml("error")}
                    </div>
                    <ul class="rf-discrepancy-list">
                        ${discrepancies
                            .map(
                                (d) => `
                                <li>
                                    <code>${esc(d.artifact_id || "—")}</code>
                                    ${d.artifact_name ? `<strong>${esc(d.artifact_name)}</strong>` : ""}
                                    ${renderStatusBadgeHtml(d.integrity_status || "discrepancy")}
                                    — ${esc(d.detail || "Integrity discrepancy detected.")}
                                </li>
                            `
                            )
                            .join("")}
                    </ul>
                </div>
            `;
        } else {
            discBoxHtml = `<div class="rf-na-note">${esc(isTr ? `Denetlenen ${auditEntries.length} dosya destekli artefakt genelinde 0 bütünlük uyuşmazlığı tespit edildi.` : `0 integrity discrepancies detected across ${auditEntries.length} audited file-backed artifact(s).`)}</div>`;
        }
        const sec9Html = `
            <section id="rf-prov-sec-data_integrity_and_checksums" class="rf-paper-section">
                ${secHeading("data_integrity_and_checksums", "9. Data Integrity & Checksums")}
                ${intTableHtml}
                ${discBoxHtml}
            </section>
        `;

        // 10. Reproducibility Statement
        const cov = reproSec.checksum_coverage || {};
        const seeds = Array.isArray(reproSec.detected_seeds) ? reproSec.detected_seeds : [];
        const reproPairs = [
            [isTr ? "Rapor ID" : "Report ID", reproSec.report_id || reportId],
            [isTr ? "Eşlik Eden Deney Kaydı" : "Companion ML Experiment Record", reproSec.linked_experiment_id || linkedExpId],
            [isTr ? "Doğrulama Özeti Kapsamı" : "Checksum Verification Coverage", cov.label || "0 / 0"],
            [isTr ? "Bütünlük Uyuşmazlıkları" : "Integrity Discrepancies", Number(reproSec.discrepancy_count ?? discrepancies.length)],
        ];
        let seedsTableHtml = "";
        if (seeds.length > 0) {
            const sHdr = isTr ? ["Adım", "Varlık ID", "Aşama", "Parametre", "Tohum Değeri"] : ["Step", "Entity ID", "Stage", "Parameter", "Seed Value"];
            const sRows = seeds.map((sd) => [
                String(sd.step_number ?? ""),
                sd.entity_id || "—",
                sd.node_kind || "—",
                sd.param_name || "—",
                formatAcademicVal(sd.value),
            ]);
            seedsTableHtml =
                capHtml(isTr ? "Dönüşüm adımlarında tespit edilen deterministik rastgele tohumlar." : "Deterministic random seeds detected across transformation steps.") +
                renderBooktabsTable(sHdr, sRows, { rightCols: [0], monoCols: [1, 2, 3, 4] });
        }
        const sec10Html = `
            <section id="rf-prov-sec-reproducibility_statement" class="rf-paper-section">
                ${secHeading("reproducibility_statement", "10. Reproducibility Statement")}
                <p class="rf-paper-prose">${esc(reproSec.statement || "")}</p>
                ${capHtml(isTr ? "Tekrarlanabilirlik doğrulama özeti." : "Reproducibility verification summary.")}
                ${renderBooktabsKvTable(reproPairs, isTr, isTr ? ["Alan", "Değer"] : ["Field", "Value"])}
                ${seedsTableHtml}
            </section>
        `;

        return `
            <article class="rf-paper-sheet${state.paperPrintMode ? " is-print-paper" : ""}">
                <header class="rf-paper-header">
                    <div class="rf-paper-kicker">${isTr ? "SIGNALML HESAPLAMALI YÖNTEMLER VE KÖKEN RAPORU" : "SIGNALML COMPUTATIONAL METHODS & PROVENANCE REPORT"}</div>
                    <h1 class="rf-paper-title">${isTr ? "Hesaplamalı Yöntemler ve Köken Raporu" : "Computational Methods & Provenance Report"}</h1>
                    <div class="rf-paper-subtitle">${esc(targetLabel)}</div>
                    <div class="rf-paper-double-rule"></div>
                    <div class="rf-paper-meta-bar">
                        <span><strong>${isTr ? "Rapor ID" : "Report ID"}:</strong> <code>${esc(reportId)}</code></span>
                        <span><strong>${isTr ? "Sürüm" : "Version"}:</strong> <code>v${esc(reportVer)}</code></span>
                        <span><strong>${isTr ? "Eşlik Eden Deney ID" : "Linked Experiment ID"}:</strong> <code>${esc(linkedExpId)}</code></span>
                        <span><strong>${isTr ? "Proje" : "Project"}:</strong> <code>${esc(projectName)}</code></span>
                        <span><strong>${isTr ? "Hedef Varlık" : "Target Entity"}:</strong> <code>${esc(entityType)} (${esc(String(entityId).slice(0, 16))})</code></span>
                        <span><strong>UTC:</strong> ${esc(genUtc ? formatTimestamp(genUtc) : "—")}</span>
                    </div>
                </header>

                ${tocHtml}
                ${sec1Html}
                ${sec2Html}
                ${sec3Html}
                ${sec4Html}
                ${sec5Html}
                ${sec6Html}
                ${sec7Html}
                ${sec8Html}
                ${sec9Html}
                ${sec10Html}

                <footer class="rf-paper-footer">
                    <strong>${isTr ? "Bilimsel Ayrım Notu." : "Scientific Scope Note."}</strong>
                    ${
                        isTr
                            ? `Bu veri kökeni raporu (${esc(reportId)}) deterministik veri dönüşümleri ve SHA-256 doğrulama izlerini belgelemektedir. Model katman mimarisi, eğitim geçmişi ve değerlendirme metrikleri eşlik eden ML Deney Kaydı (${esc(linkedExpId)}) içinde sunulmaktadır.`
                            : `This provenance report (${esc(reportId)}) documents deterministic data transformations and SHA-256 verification trails. Neural model layer specifications, training histories, and evaluation metrics reside in the companion ML Experiment Record (${esc(linkedExpId)}).`
                    }
                </footer>
            </article>
        `;
    }

    function renderMethodsPaperHtml(lineage) {
        if (lineage && lineage.provenance_report && lineage.provenance_report.sections) {
            return renderProvenanceReportPaperHtml(lineage, lineage.provenance_report);
        }

        const isTr = (lineage.lang || state.reportLang) === "tr";
        const targetNode = lineage.target_node || {};
        const entityLabel = targetNode.label || lineage.entity_id || "Entity";
        const steps = Array.isArray(lineage.steps) ? lineage.steps : [];
        const ancestors = Array.isArray(lineage.ancestor_datasets) ? lineage.ancestor_datasets : [];
        const narrative = lineage.methods_narrative || "";
        const tblLbl = isTr ? "Tablo" : "Table";
        let tblNum = 0;
        const capHtml = (txt) => {
            tblNum += 1;
            return `<div class="rf-table-caption"><strong>${tblLbl} ${tblNum}.</strong> ${esc(txt)}</div>`;
        };

        let dsSectionHtml = "";
        if (ancestors.length > 0) {
            const dsHeaders = isTr
                ? ["#", "Veri Seti", "Aşama", "Boyut", "Rol", "Kaynak / ID"]
                : ["#", "Dataset", "Stage", "Shape", "Role", "Source / ID"];
            const dsRows = ancestors.map((ds, i) => {
                const tags = [];
                if (ds.is_root_raw) tags.push(isTr ? "Kök Ham" : "Root Raw");
                if (ds.is_active_source) tags.push(isTr ? "Aktif Kaynak" : "Active Source");
                const shapeStr = `${Number(ds.row_count || 0).toLocaleString("en-US")} × ${Number(ds.col_count || 0).toLocaleString("en-US")}`;
                return [
                    String(i + 1),
                    ds.name || ds.dataset_id || "—",
                    ds.stage_label || ds.kind || "—",
                    shapeStr,
                    tags.length ? tags.join(", ") : "—",
                    ds.original_filename || ds.dataset_id || "—",
                ];
            });
            dsSectionHtml = `
                <section class="rf-paper-section">
                    <h2 class="rf-paper-h2">${isTr ? "1. Sinyal Veri Seti Kökeni" : "1. Signal Dataset Lineage"}</h2>
                    ${capHtml(isTr ? "Sinyal veri seti türetme zinciri ve boyut özeti." : "Signal dataset derivation lineage and dimensional summary.")}
                    ${renderBooktabsTable(dsHeaders, dsRows, { rightCols: [0, 3], monoCols: [3, 5] })}
                </section>
            `;
        }

        const stepsHtml = steps
            .map((st) => {
                const params = Object.assign({}, st.parameters || {});
                const nk = st.node_kind || "";
                const archLayers = nk === "model" && Array.isArray(params.architecture_layers) ? params.architecture_layers : null;
                if (nk === "model") {
                    delete params.architecture_layers;
                    delete params.connections;
                }
                const pipeSteps = nk === "signal_processing" && Array.isArray(params.pipeline_steps) ? params.pipeline_steps : null;
                if (nk === "signal_processing") {
                    delete params.pipeline_steps;
                }

                let innerTables = "";
                if (pipeSteps && pipeSteps.length > 0) {
                    const pHeaders = isTr ? ["#", "İşlem", "Parametreler"] : ["#", "Operation", "Parameters"];
                    const pRows = pipeSteps.map((ps, idx) => {
                        if (!ps || typeof ps !== "object") return [String(idx + 1), String(ps), "—"];
                        const opName = ps.operation || ps.op || ps.type || ps.name || `op_${idx + 1}`;
                        const opP = ps.params && typeof ps.params === "object"
                            ? ps.params
                            : Object.fromEntries(Object.entries(ps).filter(([k]) => !["operation", "op", "type", "name", "id", "enabled"].includes(k)));
                        return [String(idx + 1), opName, formatAcademicVal(opP)];
                    });
                    innerTables += capHtml(isTr ? `Sinyal ön işleme adımları (${st.title || ""}).` : `Signal preprocessing operations (${st.title || ""}).`);
                    innerTables += renderBooktabsTable(pHeaders, pRows, { rightCols: [0], monoCols: [1] });
                }

                if (archLayers && archLayers.length > 0) {
                    innerTables += capHtml(isTr ? `Katman bazlı model mimarisi (${st.title || ""}).` : `Layer-by-layer neural network architecture (${st.title || ""}).`);
                    innerTables += renderBooktabsArchTable(archLayers, isTr);
                }

                const cleanParams = Object.entries(params).filter(([, v]) => v !== null && v !== undefined && v !== "" && !(Array.isArray(v) && v.length === 0));
                if (cleanParams.length > 0) {
                    innerTables += capHtml(isTr ? `Adım ${st.step_number} yapılandırma parametreleri.` : `Configuration parameters for Step ${st.step_number}.`);
                    innerTables += renderBooktabsKvTable(cleanParams, isTr);
                }

                const cleanMetrics = Object.entries(st.metrics || {}).filter(([, v]) => v !== null && v !== undefined && v !== "");
                if (cleanMetrics.length > 0) {
                    innerTables += capHtml(isTr ? `Adım ${st.step_number} nicel değerlendirme metrikleri.` : `Quantitative evaluation metrics for Step ${st.step_number}.`);
                    innerTables += renderBooktabsKvTable(cleanMetrics, isTr, isTr ? ["Metrik", "Değer"] : ["Metric", "Value"]);
                }

                const metaLine = [
                    st.shape ? `${isTr ? "Boyut" : "Shape"}: ${st.shape}` : "",
                    st.created_at ? `${isTr ? "Oluşturulma" : "Created"}: ${formatTimestamp(st.created_at)}` : "",
                ]
                    .filter(Boolean)
                    .join(" · ");

                return `
                    <div style="margin-bottom: 18px;">
                        <h3 class="rf-paper-h3">2.${esc(st.step_number)} ${isTr ? "Adım" : "Step"} ${esc(st.step_number)}: ${esc(st.stage_label || nk)} — ${esc(st.title || st.entity_id)}</h3>
                        <p class="rf-paper-prose">${esc(st.summary_text || "")}</p>
                        ${metaLine ? `<div class="rf-paper-meta-sub">${esc(metaLine)}</div>` : ""}
                        ${innerTables}
                    </div>
                `;
            })
            .join("");

        return `
            <article class="rf-paper-sheet${state.paperPrintMode ? " is-print-paper" : ""}">
                <header class="rf-paper-header">
                    <div class="rf-paper-kicker">${isTr ? "SIGNALML HESAPLAMALI YÖNTEMLER VE KÖKEN RAPORU" : "SIGNALML COMPUTATIONAL METHODS & PROVENANCE REPORT"}</div>
                    <h1 class="rf-paper-title">${isTr ? "Hesaplamalı Yöntemler ve Köken Raporu" : "Computational Methods & Provenance Report"}</h1>
                    <div class="rf-paper-subtitle">${esc(entityLabel)}</div>
                    <div class="rf-paper-double-rule"></div>
                    <div class="rf-paper-meta-bar">
                        <span><strong>${isTr ? "Proje ID" : "Project ID"}:</strong> <code>${esc(lineage.project_id || "—")}</code></span>
                        <span><strong>${isTr ? "Hedef Varlık" : "Target Entity"}:</strong> <code>${esc(lineage.entity_type || "")} (${esc(String(lineage.entity_id || "").slice(0, 16))})</code></span>
                        <span><strong>${isTr ? "Adımlar" : "Steps"}:</strong> ${steps.length}</span>
                        <span><strong>${isTr ? "Dil" : "Language"}:</strong> ${esc((lineage.lang || state.reportLang || "en").toUpperCase())}</span>
                    </div>
                </header>

                ${
                    narrative
                        ? `
                        <div class="rf-paper-abstract">
                            <div class="rf-paper-abstract-head">
                                <span class="rf-paper-abstract-label">${isTr ? "Özet ve Yöntem Anlatımı." : "Abstract & Methods Narrative."}</span>
                                <button type="button" id="rf-copy-narrative-btn" class="btn btn-secondary btn-xs" style="font-family: Inter, sans-serif;">
                                    ${iconHtml("copy", "icon-xs")}
                                    <span>${isTr ? "Metni Kopyala" : "Copy Narrative"}</span>
                                </button>
                            </div>
                            <div>${esc(narrative)}</div>
                        </div>
                    `
                        : ""
                }

                ${dsSectionHtml}

                <section class="rf-paper-section">
                    <h2 class="rf-paper-h2">${isTr ? "2. Kronolojik Deney Protokolü" : "2. Chronological Experimental Protocol"}</h2>
                    ${stepsHtml || `<div class="rf-na-note">${isTr ? "Adım kaydı bulunamadı." : "No pipeline steps recorded."}</div>`}
                </section>

                <footer class="rf-paper-footer">
                    <strong>${isTr ? "Tekrarlanabilirlik Beyanı." : "Reproducibility Statement."}</strong>
                    ${
                        isTr
                            ? "Bu hesaplamalı yöntemler raporu, SignalML köken grafiğinden (DAG) deterministik olarak derlenmiştir. Tüm veri seti sürümleri, ön işleme sıralamaları, rastgele tohum değerleri, katman hiperparametreleri ve değerlendirme metrikleri bağımsız bilimsel doğrulama için eksiksiz biçimde korunmaktadır."
                            : "This computational methods report was deterministically compiled from the SignalML provenance DAG. All dataset revisions, preprocessing sequences, random seeds, architectural hyperparameters, and quantitative evaluation metrics are preserved verbatim to support independent scientific verification."
                    }
                </footer>
            </article>
        `;
    }

    function renderMethodsTab() {
        const paperEl = document.getElementById("rf-methods-paper-view");
        const pre = document.getElementById("rf-methods-preview");
        const copyBtn = document.getElementById("rf-copy-md-btn");
        const dlMdBtn = document.getElementById("rf-download-md-btn");
        const dlJsonBtn = document.getElementById("rf-download-json-btn");
        const dlPdfBtn = document.getElementById("rf-download-pdf-btn");
        const viewPaperBtn = document.getElementById("rf-methods-view-paper");
        const viewMdBtn = document.getElementById("rf-methods-view-markdown");
        const sub = document.getElementById("rf-methods-subtitle");

        const isMdView = state.methodsViewMode === "markdown";
        if (viewPaperBtn) {
            viewPaperBtn.classList.toggle("btn-primary", !isMdView);
            viewPaperBtn.classList.toggle("btn-ghost", isMdView);
            viewPaperBtn.setAttribute("aria-pressed", !isMdView ? "true" : "false");
        }
        if (viewMdBtn) {
            viewMdBtn.classList.toggle("btn-primary", isMdView);
            viewMdBtn.classList.toggle("btn-ghost", !isMdView);
            viewMdBtn.setAttribute("aria-pressed", isMdView ? "true" : "false");
        }
        if (paperEl) paperEl.style.display = isMdView ? "none" : "block";
        if (pre) pre.style.display = isMdView ? "block" : "none";

        const lineage = state.activeLineage;
        const prov = lineage && lineage.provenance_report && lineage.provenance_report.sections ? lineage.provenance_report : null;
        const mdText = (lineage && lineage.methods_markdown) || (prov && prov.markdown) || "";
        const hasLineage = Boolean(lineage && mdText);

        if (copyBtn) copyBtn.disabled = !hasLineage;
        if (dlMdBtn) dlMdBtn.disabled = !hasLineage;
        if (dlJsonBtn) dlJsonBtn.disabled = !hasLineage;
        if (dlPdfBtn) dlPdfBtn.disabled = !hasLineage;

        if (!hasLineage) {
            if (paperEl) paperEl.innerHTML = `<div class="text-sm text-muted">Select a target entity to generate its Computational Methods &amp; Provenance report.</div>`;
            if (pre) pre.textContent = "Select a target entity to generate its Computational Methods & Provenance report.";
            if (sub) sub.textContent = "Reproducible Methods & Provenance summary ready for manuscripts and lab notebooks.";
            return;
        }

        if (pre) pre.textContent = mdText;
        if (paperEl) {
            paperEl.innerHTML = renderMethodsPaperHtml(lineage);
            const copyNarBtn = document.getElementById("rf-copy-narrative-btn");
            const narText = (prov && (prov.narrative || (prov.sections && prov.sections.executive_summary && prov.sections.executive_summary.narrative))) || lineage.methods_narrative || "";
            if (copyNarBtn && narText) {
                copyNarBtn.addEventListener("click", () => {
                    copyTextToClipboard(narText, "Copied Methods Narrative to clipboard");
                });
            }
            wireManuscriptTocLinks(paperEl);
        }
        if (sub) {
            const lbl = (lineage.target_node && lineage.target_node.label) || lineage.entity_id;
            if (prov) {
                sub.textContent = `10-Section Provenance Report (${prov.report_id || "PROV"}) for ${lineage.entity_type} "${lbl}" (${(state.reportLang || "en").toUpperCase()}).`;
            } else {
                sub.textContent = `Provenance report for ${lineage.entity_type} "${lbl}" (${(lineage.steps || []).length} steps, ${(state.reportLang || "en").toUpperCase()}).`;
            }
        }
    }

    function formatFileSize(bytes) {
        if (bytes === null || bytes === undefined || !Number.isFinite(Number(bytes))) return "—";
        const n = Number(bytes);
        if (n < 1024) return `${n} B`;
        if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
        if (n < 1024 * 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(2)} MB`;
        return `${(n / (1024 * 1024 * 1024)).toFixed(2)} GB`;
    }

    function renderMetaGrid(items) {
        const filtered = (items || []).filter((it) => it && it.label);
        if (filtered.length === 0) return "";
        return `
            <div class="rf-record-meta-grid">
                ${filtered
                    .map(
                        (it) => `
                        <div class="rf-record-meta-item">
                            <div class="rf-record-meta-label">${esc(it.label)}</div>
                            <div class="rf-record-meta-value">${it.html ? it.value : esc(formatValueCompact(it.value))}</div>
                        </div>
                    `
                    )
                    .join("")}
            </div>
        `;
    }

    function renderChecksumHtml(hash) {
        if (!hash) return `<span class="text-muted">N/A</span>`;
        return `<code class="rf-checksum-code" title="${esc(hash)}">${esc(hash)}</code>`;
    }

    function renderRecordPreprocessingBody(ppSec, secNum, isTr, capHtml) {
        return (ppSec.stages || [])
            .map((st) => {
                let detailHtml = "";
                if (Array.isArray(st.steps) && st.steps.length > 0) {
                    const opHdr = isTr ? ["#", "İşlem", "Parametreler"] : ["#", "Operation", "Parameters"];
                    const opRows = st.steps.map((op) => [
                        String(op.order),
                        op.operation,
                        formatAcademicVal(op.params || {}),
                    ]);
                    detailHtml =
                        capHtml(isTr ? `${st.name || ""} sinyal ön işleme adımları.` : `Signal preprocessing operations for ${st.name || ""}.`) +
                        renderBooktabsTable(opHdr, opRows, { rightCols: [0], monoCols: [1] });
                } else if (st.parameters && Object.keys(st.parameters).length > 0) {
                    const pEntries = Object.entries(st.parameters).filter(([, v]) => v !== null && v !== undefined && v !== "");
                    if (pEntries.length > 0) {
                        detailHtml =
                            capHtml(isTr ? `${st.name || ""} yapılandırma parametreleri.` : `Configuration parameters for ${st.name || ""}.`) +
                            renderBooktabsKvTable(pEntries, isTr);
                    }
                }
                return `
                    <div style="margin-bottom: 14px;">
                        <h3 class="rf-paper-h3">${secNum}.${esc(st.order)} ${esc(st.stage_label || st.node_kind)}: ${esc(st.name || st.output_dataset_id)}</h3>
                        <div class="rf-paper-meta-sub">
                            <strong>${isTr ? "Giriş → Çıkış" : "Input → Output"}:</strong> <code>${esc(st.input_dataset_id || "root")} → ${esc(st.output_dataset_id || "—")}</code>
                            ${st.output_checksum ? ` · <strong>SHA-256:</strong> ${renderDigestChipHtml(st.output_checksum)}` : ""}
                        </div>
                        ${detailHtml}
                    </div>
                `;
            })
            .join("");
    }

    function renderRecordModelArchBody(maSec, secNum, isTr, capHtml) {
        return (maSec.models || [])
            .map((mdl, idx) => {
                const sumPairs = [
                    [isTr ? "Model ID" : "Model ID", mdl.model_id || "—"],
                    [isTr ? "Görev Türü" : "Task Type", mdl.task_type || "—"],
                    [isTr ? "Katman Sayısı" : "Layer Count", Number(mdl.layer_count || 0)],
                    [isTr ? "Toplam Parametre" : "Total Parameters", Number(mdl.total_params || 0)],
                    [isTr ? "Eğitilebilir Parametre" : "Trainable Parameters", Number(mdl.trainable_params || 0)],
                    [isTr ? "Eğitilemez Parametre" : "Non-Trainable Parameters", Number(mdl.non_trainable_params || 0)],
                    [isTr ? "Giriş / Çıkış Şekli" : "Input / Output Shapes", `${formatTensorShape(mdl.input_shapes)} → ${formatTensorShape(mdl.output_shapes)}`],
                ];
                return `
                    <div style="margin-bottom: 16px;">
                        <h3 class="rf-paper-h3">${secNum}.${idx + 1} ${esc(mdl.name || mdl.model_id)}</h3>
                        ${capHtml(isTr ? `${mdl.name || ""} mimari özeti.` : `Architectural summary of ${mdl.name || ""}.`)}
                        ${renderBooktabsKvTable(sumPairs, isTr, isTr ? ["Özellik", "Değer"] : ["Property", "Value"])}
                        ${capHtml(isTr ? `${mdl.name || ""} katman bazlı sinir ağı mimarisi.` : `Layer-by-layer neural specification of ${mdl.name || ""}.`)}
                        ${renderBooktabsArchTable(mdl.layers || [], isTr)}
                    </div>
                `;
            })
            .join("");
    }

    function renderRecordTrainingConfigBody(tcSec, secNum, isTr, capHtml) {
        return (tcSec.runs || [])
            .map((run, idx) => {
                const sp = run.split_configuration || {};
                const spInfo = sp.split_info || {};
                const splitSummaryParts = [];
                if (sp.val_split !== null && sp.val_split !== undefined) splitSummaryParts.push(`val_split=${sp.val_split}`);
                if (sp.test_split !== null && sp.test_split !== undefined) splitSummaryParts.push(`test_split=${sp.test_split}`);
                if (spInfo.train_count !== undefined) splitSummaryParts.push(`train=${spInfo.train_count}`);
                if (spInfo.val_count !== undefined) splitSummaryParts.push(`val=${spInfo.val_count}`);
                if (spInfo.test_count !== undefined) splitSummaryParts.push(`test=${spInfo.test_count}`);
                const spIdx = sp.split_indices || spInfo.split_indices || null;
                if (spIdx && typeof spIdx === "object") {
                    ["train", "val", "test"].forEach((pk) => {
                        if (spIdx[pk] && spIdx[pk].sha256) {
                            splitSummaryParts.push(`${pk}_sha256=${String(spIdx[pk].sha256).slice(0, 14)}…`);
                        }
                    });
                }
                const cbList = Array.isArray(run.callbacks) ? run.callbacks : [];
                const cbText =
                    cbList.length > 0
                        ? cbList.map((c) => `${c.name || "callback"}(${Object.entries(c).filter(([k]) => k !== "name").map(([k, v]) => `${k}=${formatAcademicVal(v, 40)}`).join(", ")})`).join("; ")
                        : isTr ? "Yok" : "None";
                const cfgPairs = [
                    ["Dataset ID", run.dataset_id || "—"],
                    ["Optimizer", run.optimizer || "—"],
                    [isTr ? "Öğrenme Oranı" : "Learning Rate", run.learning_rate],
                    [isTr ? "Kayıp Fonksiyonu" : "Loss Function", run.loss || "—"],
                    [isTr ? "Yığın Boyutu" : "Batch Size", run.batch_size],
                    [isTr ? "Hedef Epok" : "Configured Epochs", run.epochs],
                    [isTr ? "Rastgele Tohum" : "Random Seed", run.seed],
                    [isTr ? "Eğitim Öncesi Ağırlık Sıfırlama" : "Weights Reset Before Training", Boolean(run.reset_weights)],
                    [isTr ? "Ağırlık Seçim Stratejisi" : "Final Weight Selection", run.weight_selection || (run.restore_best_weights === false ? "final_epoch" : "best_epoch")],
                    ["Callbacks", cbText],
                    [isTr ? "Veri Bölme" : "Split Configuration", splitSummaryParts.join(" · ") || "—"],
                ];
                return `
                    <div style="margin-bottom: 14px;">
                        <h3 class="rf-paper-h3">${secNum}.${idx + 1} ${isTr ? "Eğitim Koşusu" : "Training Run"}: <code>${esc(run.training_run_id)}</code></h3>
                        ${capHtml(isTr ? `Eğitim hiperparametreleri (${run.training_run_id}).` : `Training hyperparameters and split configuration (${run.training_run_id}).`)}
                        ${renderBooktabsKvTable(cfgPairs, isTr, isTr ? ["Hiperparametre", "Değer"] : ["Hyperparameter", "Value"])}
                    </div>
                `;
            })
            .join("");
    }

    function renderRecordTrainingHistoryBody(thSec, secNum, isTr, capHtml, nextFigNum) {
        return (thSec.runs || [])
            .map((run, idx) => {
                const metricNames = Array.isArray(run.metric_names) ? run.metric_names : [];
                const epochsTable = Array.isArray(run.epochs_table) ? run.epochs_table : [];
                const bestText =
                    run.best_epoch !== null && run.best_epoch !== undefined
                        ? `Epoch ${run.best_epoch} (${run.best_metric_name || "metric"}=${formatAcademicVal(run.best_metric_value, 24)})`
                        : "—";
                const sumPairs = [
                    [isTr ? "Durum" : "Status", run.status || "unknown"],
                    [isTr ? "Tamamlanan / Hedef Epok" : "Completed / Configured Epochs", `${run.completed_epochs ?? 0} / ${run.configured_epochs ?? "—"}`],
                    [isTr ? "Durma Nedeni" : "Stop Reason", run.stop_reason || "—"],
                    [isTr ? "En İyi Epok" : "Best Epoch", bestText],
                    [isTr ? "Geçen Süre" : "Elapsed Time", run.elapsed_seconds !== null && run.elapsed_seconds !== undefined ? `${run.elapsed_seconds} s` : "—"],
                ];

                let chartHtml = "";
                if (epochsTable.length > 0) {
                    chartHtml = buildTrainingLossSvgHtml(run, isTr, nextFigNum());
                }

                let epTableHtml = "";
                if (epochsTable.length > 0 && metricNames.length > 0) {
                    const epHdr = ["Epoch", ...metricNames];
                    const epRows = epochsTable.map((row) => {
                        const epStr =
                            run.best_epoch !== null && run.best_epoch !== undefined && String(row.epoch) === String(run.best_epoch)
                                ? `${row.epoch} ★`
                                : String(row.epoch);
                        return [epStr, ...metricNames.map((m) => formatAcademicVal(row[m], 20))];
                    });
                    epTableHtml =
                        capHtml(isTr ? `Epok bazlı optimizasyon metrikleri (${epochsTable.length} epok; ★ en iyi epok).` : `Epoch-by-epoch optimization metrics (${epochsTable.length} epochs; ★ denotes best epoch).`) +
                        renderBooktabsTable(epHdr, epRows, { rightCols: epHdr.map((_, i) => i) });
                }

                return `
                    <div style="margin-bottom: 16px;">
                        <h3 class="rf-paper-h3">${secNum}.${idx + 1} ${isTr ? "Eğitim Geçmişi" : "Training Trajectory"}: <code>${esc(run.training_run_id)}</code></h3>
                        ${capHtml(isTr ? `Eğitim yakınsama özeti (${run.training_run_id}).` : `Training convergence summary (${run.training_run_id}).`)}
                        ${renderBooktabsKvTable(sumPairs, isTr)}
                        ${chartHtml}
                        ${epTableHtml}
                    </div>
                `;
            })
            .join("");
    }

    function renderRecordFeatureExtractionBody(featSec, isTr, capHtml) {
        const featList = Array.isArray(featSec.extractions) ? featSec.extractions : [];
        if (featList.length === 0) return "";
        const fHdr = isTr
            ? ["Kaynak Model", "Katman", "Örnek × Boyut", "Dosya Boyutu", "SHA-256"]
            : ["Source Model", "Layer", "Samples × Dim", "File Size", "SHA-256"];
        const fRows = featList.map((fx) => [
            fx.source_model_name || fx.source_model_id || "—",
            fx.layer_id || "—",
            `${Number(fx.sample_count || 0).toLocaleString("en-US")} × ${Number(fx.feature_dim || 0).toLocaleString("en-US")}`,
            formatFileSize(fx.file_size_bytes),
            { html: true, value: renderDigestChipHtml(fx.sha256_checksum || fx.sha256) },
        ]);
        return (
            capHtml(isTr ? "Gizli öznitelik çıkarımı kayıtları ve doğrulama özetleri." : "Latent feature extraction records and integrity checksums.") +
            renderBooktabsTable(fHdr, fRows, { rightCols: [2, 3], monoCols: [1], keyCol: true })
        );
    }

    function renderRecordDimReductionBody(drSec, isTr, capHtml) {
        const drList = Array.isArray(drSec.reductions) ? drSec.reductions : [];
        if (!state.includeDimReduction || drList.length === 0) return "";
        const drHdr = isTr
            ? ["Yöntem", "Ölçekleyici", "Giriş → Bileşen", "2D Açıklanan Varyans", "3D Açıklanan Varyans"]
            : ["Method", "Scaler", "Input → Comp.", "Explained Var. (2D)", "Explained Var. (3D)"];
        const drRows = drList.map((dr) => {
            const sc = dr.scaler || {};
            const scalerText = sc.applied ? `${sc.type || "StandardScaler"}` : isTr ? "Yok" : "None";
            const ev2Text = Array.isArray(dr.explained_variance_2d)
                ? `${dr.explained_variance_2d.map((v) => `${(Number(v) * 100).toFixed(2)}%`).join(", ")} (Σ=${(Number(dr.cumulative_variance_2d || 0) * 100).toFixed(2)}%)`
                : "—";
            const ev3Text = Array.isArray(dr.explained_variance_3d)
                ? `${dr.explained_variance_3d.map((v) => `${(Number(v) * 100).toFixed(2)}%`).join(", ")} (Σ=${(Number(dr.cumulative_variance_3d || 0) * 100).toFixed(2)}%)`
                : "—";
            return [
                `${String(dr.method || "pca").toUpperCase()}${dr.metric ? ` (${dr.metric})` : ""}`,
                scalerText,
                `${dr.input_dim ?? "—"} → 2D(${dr.n_components_2d ?? 2}) / 3D(${dr.n_components_3d ?? 3})`,
                ev2Text,
                ev3Text,
            ];
        });
        const drNote = `<div class="rf-na-note" style="margin-bottom: 10px;">${esc(
            drSec.note ||
                (isTr
                    ? "Not: Boyut indirgeme (PCA / t-SNE / UMAP) yalnızca kullanıcı arayüzünde 2D/3D görselleştirme önizlemesi amacıyla uygulanmıştır; kümeleme algoritmasının girdi öznitelik uzayında kullanılmamıştır."
                    : "Note: Dimensionality reduction (PCA / t-SNE / UMAP) is applied strictly for 2D/3D UI visualization preview and was not used as input to the clustering algorithm.")
        )}</div>`;
        return (
            drNote +
            capHtml(isTr ? "Boyut indirgeme, ölçekleme ve açıklanan varyans oranları." : "Dimensionality reduction, feature scaling, and explained variance ratios.") +
            renderBooktabsTable(drHdr, drRows, { keyCol: true })
        );
    }

    function renderRecordClusteringsBody(clusterings, secNum, isTr, capHtml, nextFigNum) {
        const fmtProfNum = (v) => {
            if (v === null || v === undefined || !Number.isFinite(Number(v))) return "—";
            const n = Number(v);
            if (n === 0) return "0";
            const abs = Math.abs(n);
            if (abs < 1e-3) return n.toExponential(2);
            if (abs < 1) return Number(n.toFixed(4)).toString();
            if (abs < 100) return Number(n.toFixed(3)).toString();
            return Number(n.toFixed(2)).toString();
        };
        const fmtPm = (m, s) => {
            if (m === null || m === undefined || !Number.isFinite(Number(m))) return "—";
            const ms = fmtProfNum(m);
            if (s === null || s === undefined || !Number.isFinite(Number(s))) return ms;
            return `${ms} ± ${fmtProfNum(s)}`;
        };
        return (clusterings || [])
            .map((cl, idx) => {
                const inp = cl.input_data_ref || {};
                const noise = cl.noise_records || {};
                const noisePreview = Array.isArray(noise.noise_sample_ids_preview) ? noise.noise_sample_ids_preview : [];
                let noiseStr = `${Number(noise.noise_count || 0).toLocaleString("en-US")} (${(Number(noise.noise_ratio || 0) * 100).toFixed(2)}%)`;
                if (noisePreview.length > 0) noiseStr += ` — ${truncateText(noisePreview.join(", "), 90)}`;

                const clPairs = [
                    [isTr ? "Algoritma" : "Algorithm", String(cl.algorithm || "—").toUpperCase()],
                    [isTr ? "Çalıştırma Türü" : "Run Kind / Depth", `${cl.run_kind || "standard"} (depth=${cl.hierarchy_depth ?? 0})`],
                    [isTr ? "Giriş Verisi" : "Input Data Reference", `${inp.source_type || "—"}:${(inp.source_id || "").slice(0, 12)} (N=${Number(inp.num_samples || 0).toLocaleString("en-US")}, D=${inp.input_dim ?? "—"})`],
                    [isTr ? "Küme Sayısı" : "Number of Clusters", cl.n_clusters ?? "—"],
                    [isTr ? "Gürültü Kayıtları" : "Noise Records", noiseStr],
                    [isTr ? "Hiperparametreler" : "Hyperparameters", cl.parameters || {}],
                ];

                let distHtml = "";
                if (Array.isArray(cl.cluster_labels) && cl.cluster_labels.length > 0) {
                    const dHdr = isTr ? ["Küme", "Örnek Sayısı", "Oran (%)"] : ["Cluster", "Samples", "Proportion (%)"];
                    const dRows = cl.cluster_labels.map((d) => [
                        d.label || String(d.cluster_id),
                        Number(d.count || 0).toLocaleString("en-US"),
                        `${(Number(d.ratio || 0) * 100).toFixed(2)}%`,
                    ]);
                    distHtml =
                        capHtml(isTr ? `Küme atama dağılımı (${cl.name || ""}).` : `Cluster assignment distribution (${cl.name || ""}).`) +
                        renderBooktabsTable(dHdr, dRows, { rightCols: [1, 2], keyCol: true });
                }

                let profilesHtml = "";
                let waveformsFigHtml = "";
                const spInfo = cl.cluster_signal_profiles;
                if (spInfo && spInfo.available && Array.isArray(spInfo.profiles) && spInfo.profiles.length > 0) {
                    const pHdr = isTr
                        ? ["Küme", "N", "Ort. ± SS", "RMS ± SS", "Tepe |x| ± SS", "Min / Maks", "Tepe İnd."]
                        : ["Cluster", "N", "Mean ± SD", "RMS ± SD", "Peak |x| ± SD", "Min / Max", "Peak Idx"];
                    const pRows = spInfo.profiles.map((p) => [
                        formatClusterProfileLabel(p, isTr),
                        Number(p.sample_count || 0).toLocaleString("en-US"),
                        fmtPm(p.mean_val, p.mean_val_std),
                        fmtPm(p.rms_mean, p.rms_std),
                        fmtPm(p.peak_abs_mean, p.peak_abs_std),
                        `${fmtProfNum(p.min_val)} / ${fmtProfNum(p.max_val)}`,
                        p.peak_index !== null && p.peak_index !== undefined ? String(p.peak_index) : "—",
                    ]);
                    const srcTxt = spInfo.signal_source_name ? ` — ${spInfo.signal_source_name}` : "";
                    const rawTag = spInfo.is_root_raw ? (isTr ? " (kök ham sinyal)" : " (root raw signal)") : "";
                    profilesHtml =
                        capHtml(
                            isTr
                                ? `Küme sinyal profilleri (Ort. ± SS)${srcTxt}${rawTag} (${cl.name || ""}).`
                                : `Cluster signal profiles (Mean ± SD)${srcTxt}${rawTag} (${cl.name || ""}).`
                        ) + renderBooktabsTable(pHdr, pRows, { rightCols: [1, 2, 3, 4, 5, 6], keyCol: true });

                    if (spInfo.profiles.some((p) => Array.isArray(p.mean_waveform) && p.mean_waveform.length > 0)) {
                        const clusterKey = String(cl.clustering_id || cl.name || idx);
                        const safeKey = clusterKey.replace(/[^a-zA-Z0-9_-]/g, "_");
                        const figId = `rf-wf-${secNum}-${idx}-${safeKey}`;
                        const saved = state.waveformPrefsByCluster[clusterKey] || {};
                        const layout = saved.layout || state.waveformLayout || "overlay";
                        const cols = clampWaveformCols(saved.cols !== undefined ? saved.cols : state.waveformGridCols);
                        const sharedY = saved.sharedY !== undefined ? Boolean(saved.sharedY) : Boolean(state.waveformGridSharedY);
                        const stats = normalizeWaveformStats(saved.stats !== undefined ? saved.stats : state.waveformStats);
                        const showStd = saved.showStd !== undefined ? Boolean(saved.showStd) : Boolean(state.waveformShowStd);
                        const myFigNum = nextFigNum();
                        const clLabel = cl.name || cl.clustering_id;
                        state.waveformFigureRegistry[figId] = {
                            profilesInfo: spInfo,
                            isTr,
                            figNum: myFigNum,
                            clName: clLabel,
                            clusterKey,
                        };
                        waveformsFigHtml = buildClusterWaveformsSvgHtml(spInfo, isTr, myFigNum, clLabel, {
                            figId,
                            clusterKey,
                            layout,
                            cols,
                            sharedY,
                            stats,
                            showStd,
                        });
                    }
                }

                return `
                    <div style="margin-bottom: 16px;">
                        <h3 class="rf-paper-h3">${secNum}.${idx + 1} ${esc(cl.name || cl.clustering_id)}</h3>
                        ${capHtml(isTr ? `Kümeleme yapılandırması ve gürültü özeti (${cl.name || ""}).` : `Clustering configuration and noise summary (${cl.name || ""}).`)}
                        ${renderBooktabsKvTable(clPairs, isTr)}
                        ${distHtml}
                        ${profilesHtml}
                        ${waveformsFigHtml}
                    </div>
                `;
            })
            .join("");
    }

    function renderRecordTaskAnalysisBody(taskAnalysisRaw, isTr, capHtml) {
        const items = Array.isArray(taskAnalysisRaw)
            ? taskAnalysisRaw.filter((x) => x && typeof x === "object")
            : taskAnalysisRaw && typeof taskAnalysisRaw === "object" && Object.keys(taskAnalysisRaw).length > 0
            ? [taskAnalysisRaw]
            : [];
        if (items.length === 0) return "";

        const hdr = isTr
            ? ["Görev Türü", "Model", "Veri Seti", "Hedef Sütun", "Giriş → Çıkış Şekli", "Değerlendirilen", "Hesaplanan Özet Metrikler"]
            : ["Task Type", "Model", "Dataset", "Target Col", "Input → Output Shapes", "Evaluated On", "Computed Summary Metrics"];
        const rows = items.map((ta) => {
            const inSh = ta.input_shape !== undefined ? ta.input_shape : ta.input_shapes;
            const outSh = ta.output_shape !== undefined ? ta.output_shape : ta.output_shapes;
            const ioStr = ta.io_shapes || `${formatTensorShape(inSh)} → ${formatTensorShape(outSh)}`;
            const summaryMetrics = ta.computed_summary_metrics || ta.summary_metrics || ta.computed_metrics || ta.metrics || {};
            return [
                ta.task_type || ta.task_category || "—",
                ta.model_name || ta.model_id || "—",
                ta.dataset_name || ta.dataset_id || "—",
                ta.target_col || ta.label_col || "—",
                ioStr,
                ta.evaluated_on || ta.data_scope || ta.split || "—",
                formatAcademicVal(summaryMetrics, 200),
            ];
        });
        return (
            capHtml(isTr ? "Göreve özgü analiz özeti ve model çıkarım kapsamı." : "Task-specific analysis summary and evaluated input/output configuration.") +
            renderBooktabsTable(hdr, rows, { monoCols: [0, 3, 4], keyCol: true })
        );
    }

    function renderRecordEvaluationBody(evSec, isTr, capHtml) {
        const hdr4 = isTr
            ? ["Metrik", "Değer", "Hesaplama Yöntemi", "Veri Kapsamı"]
            : ["Metric", "Value", "Calculation Method", "Data Scope"];

        const renderFourColRows = (rows) =>
            renderBooktabsTable(
                hdr4,
                rows.map((r) => [
                    r.metric || r.name || "—",
                    formatAcademicVal(r.value, 24),
                    r.calculation_method || r.method || r.metric || "—",
                    r.data_scope || r.scope || r.evaluated_on || "—",
                ]),
                { rightCols: [1], monoCols: [0] }
            );

        const buildFallbackRows = (metricsObj, methodsObj, defaultScope) =>
            Object.entries(metricsObj || {}).map(([k, v]) => ({
                metric: k,
                value: v,
                calculation_method: (methodsObj && methodsObj[k]) || k,
                data_scope: defaultScope || "—",
            }));

        const parts = [];
        if (Array.isArray(evSec.metric_rows) && evSec.metric_rows.length > 0) {
            parts.push(
                capHtml(isTr ? "Nicel değerlendirme metrikleri ve veri kapsamı." : "Quantitative evaluation metrics and data scope.") +
                    renderFourColRows(evSec.metric_rows)
            );
        }

        (evSec.training_evaluations || []).forEach((te) => {
            const rows = Array.isArray(te.metric_rows) && te.metric_rows.length > 0
                ? te.metric_rows
                : buildFallbackRows(te.metrics, te.metric_methods, te.evaluated_on || "eval");
            if (rows.length > 0) {
                parts.push(
                    capHtml(isTr ? `Model değerlendirme metrikleri (${te.evaluated_on || "eval"} · ${te.training_run_id || ""}).` : `Model evaluation metrics (${te.evaluated_on || "eval"} · ${te.training_run_id || ""}).`) +
                        renderFourColRows(rows)
                );
            }
        });

        (evSec.clustering_evaluations || []).forEach((ce) => {
            const dref = ce.evaluation_dataset_ref || {};
            const defaultScope = `N=${Number(dref.num_samples || 0).toLocaleString("en-US")}`;
            const rows = Array.isArray(ce.metric_rows) && ce.metric_rows.length > 0
                ? ce.metric_rows
                : buildFallbackRows(ce.metrics, ce.metric_methods, defaultScope);
            if (rows.length > 0) {
                parts.push(
                    capHtml(isTr ? `Kümeleme geçerlilik metrikleri (${String(ce.algorithm || "").toUpperCase()}, ${defaultScope}).` : `Clustering validity indices (${String(ce.algorithm || "").toUpperCase()}, ${defaultScope}).`) +
                        renderFourColRows(rows)
                );
            }
        });

        return parts.join("");
    }

    function renderRecordEnvironmentBody(envSec, isTr, capHtml) {
        const effEnv = envSec.effective_environment || {};
        const py = effEnv.python || {};
        const osInfo = effEnv.os || {};
        const hw = effEnv.hardware || {};
        const gpu = effEnv.gpu_cuda || {};
        const libs = effEnv.libraries || {};
        const libEntries = Object.entries(libs).filter(([, v]) => v !== null && v !== undefined && v !== "");
        const gpuText = gpu.gpu_available
            ? `${gpu.gpu_count || 1} GPU (${(gpu.gpu_devices || []).map((d) => (typeof d === "string" ? d : d.name || JSON.stringify(d))).join(", ") || "CUDA"}${gpu.cuda_version ? ` · CUDA ${gpu.cuda_version}` : ""})`
            : isTr ? "CPU Only (GPU yok)" : "CPU Only (No GPU)";
        const envPairs = [
            [isTr ? "Kayıt Kaynağı" : "Snapshot Source", envSec.source === "recorded_at_run" ? (isTr ? "Çalıştırma Anında Kaydedildi" : "Recorded at Run") : (isTr ? "Canlı Çalışma Ortamı" : "Live Runtime Snapshot")],
            ["Python", `${py.version || "—"} (${py.implementation || "CPython"})`],
            [isTr ? "İşletim Sistemi" : "Operating System", osInfo.platform || `${osInfo.system || "—"} ${osInfo.release || ""} (${osInfo.machine || ""})`],
            ["CPU / RAM", `${hw.cpu_model || "N/A"} (${hw.cpu_count ?? "—"} cores)${hw.ram_total_gb ? ` · ${hw.ram_total_gb} GB RAM` : ""}`],
            ["GPU / CUDA", gpuText],
        ];
        let libTableHtml = "";
        if (libEntries.length > 0) {
            const half = Math.ceil(libEntries.length / 2);
            const libRows = [];
            for (let i = 0; i < half; i++) {
                const [lk, lv] = libEntries[i];
                const right = libEntries[i + half];
                libRows.push([lk, formatAcademicVal(lv, 30), right ? right[0] : "", right ? formatAcademicVal(right[1], 30) : ""]);
            }
            libTableHtml =
                capHtml(isTr ? "Yazılım kütüphane sürümleri." : "Software library versions recorded for reproducibility.") +
                renderBooktabsTable(
                    isTr ? ["Kütüphane", "Sürüm", "Kütüphane", "Sürüm"] : ["Library", "Version", "Library", "Version"],
                    libRows,
                    { monoCols: [0, 1, 2, 3] }
                );
        }
        return (
            capHtml(isTr ? "Sistem ve donanım çalışma ortamı özellikleri." : "Computational hardware and runtime environment specifications.") +
            renderBooktabsKvTable(envPairs, isTr, isTr ? ["Bileşen", "Özellik"] : ["Component", "Specification"]) +
            libTableHtml
        );
    }

    function renderRecordArtifactsAndReproBody(arSec, maArtSec, isTr, capHtml) {
        if (!state.includeModelArtifact) return "";
        const parts = [];

        // 1. Seeds table (array or object)
        const rawSeeds = arSec.seeds || arSec.random_seeds || arSec.detected_seeds;
        if (Array.isArray(rawSeeds) && rawSeeds.length > 0) {
            const hasEntityOrParam = rawSeeds.some((sd) => sd && (sd.entity_id || sd.param_name || sd.name));
            if (hasEntityOrParam) {
                const sHdr = isTr ? ["Kaynak / Aşama", "Varlık ID", "Parametre", "Tohum Değeri"] : ["Source / Stage", "Entity ID", "Parameter", "Seed Value"];
                const sRows = rawSeeds.map((sd) => [
                    sd.stage || sd.source || sd.node_kind || (sd.step_number !== undefined ? `Step ${sd.step_number}` : "—"),
                    sd.entity_id || "—",
                    sd.param_name || sd.name || "seed",
                    formatAcademicVal(sd.value !== undefined ? sd.value : sd.seed),
                ]);
                parts.push(
                    capHtml(isTr ? "Deterministik tekrarlanabilirlik için kaydedilen rastgele tohum değerleri." : "Random seeds recorded across pipeline and training stages.") +
                        renderBooktabsTable(sHdr, sRows, { monoCols: [1, 2, 3], keyCol: true })
                );
            } else {
                const sHdr = isTr ? ["Aşama", "Tohum (Seed)"] : ["Stage", "Seed"];
                const sRows = rawSeeds.map((sd) => [
                    sd.stage || sd.source || "—",
                    formatAcademicVal(sd.seed !== undefined ? sd.seed : sd.value),
                ]);
                parts.push(
                    capHtml(isTr ? "Kayıtlı rastgele tohum (seed) değerleri." : "Recorded random seeds across pipeline stages.") +
                        renderBooktabsTable(sHdr, sRows, { rightCols: [1], monoCols: [1], keyCol: true })
                );
            }
        } else if (rawSeeds && typeof rawSeeds === "object" && Object.keys(rawSeeds).length > 0) {
            const sEntries = Object.entries(rawSeeds).filter(([, v]) => v !== null && v !== undefined && v !== "");
            if (sEntries.length > 0) {
                parts.push(
                    capHtml(isTr ? "Deterministik tekrarlanabilirlik tohum değerleri." : "Deterministic random seed configuration.") +
                        renderBooktabsKvTable(sEntries, isTr, isTr ? ["Tohum Parametresi", "Değer"] : ["Seed Parameter", "Value"])
                );
            }
        }

        // 2. Artifact Registry table with click-to-copy SHA-256 chips
        const regArtifacts = Array.isArray(arSec.artifacts)
            ? arSec.artifacts
            : Array.isArray(arSec.registry_artifacts)
            ? arSec.registry_artifacts
            : arSec.artifact_registry && Array.isArray(arSec.artifact_registry.artifacts)
            ? arSec.artifact_registry.artifacts
            : [];
        if (regArtifacts.length > 0) {
            const aHdr = isTr
                ? ["Artefakt ID", "Ad", "Tür", "Durum", "Boyut", "SHA-256"]
                : ["Artifact ID", "Name", "Type", "Status", "Size", "SHA-256"];
            const aRows = regArtifacts.map((a) => [
                a.artifact_id || "—",
                a.artifact_name || a.name || a.entity_id || "—",
                a.artifact_type || a.type || a.entity_type || "—",
                { html: true, value: renderStatusBadgeHtml(a.integrity_status || a.status) },
                formatFileSize(a.file_size_bytes ?? a.size_bytes),
                { html: true, value: renderDigestChipHtml(a.sha256 || a.sha256_checksum) },
            ]);
            parts.push(
                capHtml(isTr ? "Deney artefakt kayıt defteri ve SHA-256 doğrulama özetleri." : "Experiment artifact registry and SHA-256 integrity checksums.") +
                    renderBooktabsTable(aHdr, aRows, { rightCols: [4], monoCols: [0, 2] })
            );
        }

        // 3. Model Artifact SHA-256 table
        const modelArts = Array.isArray(arSec.model_artifacts)
            ? arSec.model_artifacts
            : Array.isArray(maArtSec && maArtSec.artifacts)
            ? maArtSec.artifacts
            : [];
        if (modelArts.length > 0) {
            const mHdr = isTr
                ? ["Model / Sürüm", "Ağırlık Dosyası", "Boyut", "Ağırlık SHA-256", "Mimari SHA-256"]
                : ["Model / Version", "Weights Path", "Size", "Weights SHA-256", "Architecture SHA-256"];
            const mRows = modelArts.map((art) => [
                `${art.name || art.model_id} (${art.version || "—"})`,
                art.weights_path || "—",
                formatFileSize(art.weights_size_bytes),
                { html: true, value: renderDigestChipHtml(art.weights_sha256) },
                { html: true, value: renderDigestChipHtml(art.architecture_sha256) },
            ]);
            parts.push(
                capHtml(isTr ? "Model artefaktları ve kriptografik bütünlük özetleri." : "Serialized model artifacts and SHA-256 cryptographic integrity digests.") +
                    renderBooktabsTable(mHdr, mRows, { rightCols: [2], monoCols: [1], keyCol: true })
            );
        }

        return parts.join("");
    }

    function renderRecordLimitationsBody(limSec, isTr) {
        const items = Array.isArray(limSec && limSec.items)
            ? limSec.items
            : Array.isArray(limSec && limSec.notes)
            ? limSec.notes
            : [];
        if (items.length === 0) {
            return `
                <div class="rf-discrepancy-box is-info">
                    <div class="rf-discrepancy-box-head">
                        <span>${esc(isTr ? "Bütünlük ve Kapsam Durumu" : "Integrity & Scope Status")}</span>
                        ${renderSeverityBadgeHtml("info")}
                    </div>
                    <div>${esc(isTr ? "Bu deney kaydı için ek kısıtlama veya veri bütünlüğü uyarısı bildirilmemiştir." : "No additional limitations or data integrity warnings were flagged for this experiment record.")}</div>
                </div>
            `;
        }
        return items
            .map((item) => {
                if (typeof item === "string") {
                    return `
                        <div class="rf-discrepancy-box is-warning">
                            <div class="rf-discrepancy-box-head">
                                <span>${esc(isTr ? "Not" : "Note")}</span>
                                ${renderSeverityBadgeHtml("warning")}
                            </div>
                            <div>${esc(item)}</div>
                        </div>
                    `;
                }
                const sev = item.severity || "warning";
                const heading = item.title || item.category || item.code || (isTr ? "Bilimsel Not / Uyarı" : "Limitation / Note");
                const msg = item.text || item.message || item.detail || item.description || "—";
                const refMeta = [item.entity_id, item.artifact_id].filter(Boolean).join(" · ");
                return `
                    <div class="rf-discrepancy-box ${severityBoxClass(sev)}">
                        <div class="rf-discrepancy-box-head">
                            <span>${esc(heading)}${refMeta ? ` <code class="rf-mono">${esc(refMeta)}</code>` : ""}</span>
                            ${renderSeverityBadgeHtml(sev)}
                        </div>
                        <div>${esc(msg)}</div>
                    </div>
                `;
            })
            .join("");
    }

    function renderExperimentRecordTab() {
        state.waveformFigureRegistry = {};
        const structuredEl = document.getElementById("rf-record-structured-view");
        const mdEl = document.getElementById("rf-record-markdown-view");
        const subEl = document.getElementById("rf-record-subtitle");
        const copyBtn = document.getElementById("rf-record-copy-md-btn");
        const dlMdBtn = document.getElementById("rf-record-download-md-btn");
        const dlJsonBtn = document.getElementById("rf-record-download-json-btn");
        const dlPdfBtn = document.getElementById("rf-record-download-pdf-btn");
        const viewStructBtn = document.getElementById("rf-record-view-structured");
        const viewMdBtn = document.getElementById("rf-record-view-markdown");

        const isMdView = state.recordViewMode === "markdown";
        if (viewStructBtn) {
            viewStructBtn.classList.toggle("btn-primary", !isMdView);
            viewStructBtn.classList.toggle("btn-ghost", isMdView);
            viewStructBtn.setAttribute("aria-pressed", !isMdView ? "true" : "false");
        }
        if (viewMdBtn) {
            viewMdBtn.classList.toggle("btn-primary", isMdView);
            viewMdBtn.classList.toggle("btn-ghost", !isMdView);
            viewMdBtn.setAttribute("aria-pressed", isMdView ? "true" : "false");
        }

        const record = state.activeExperimentRecord;
        const hasRecord = Boolean(record && record.sections);

        if (copyBtn) copyBtn.disabled = !hasRecord;
        if (dlMdBtn) dlMdBtn.disabled = !hasRecord;
        if (dlJsonBtn) dlJsonBtn.disabled = !hasRecord;
        if (dlPdfBtn) dlPdfBtn.disabled = !hasRecord;

        if (structuredEl) structuredEl.style.display = isMdView ? "none" : "block";
        if (mdEl) mdEl.style.display = isMdView ? "block" : "none";

        if (!hasRecord) {
            if (subEl) {
                subEl.textContent =
                    "Comprehensive task-aware ML Experiment Record covering identification, provenance references, architecture, training, analysis, evaluation, and reproducibility.";
            }
            if (structuredEl) {
                structuredEl.innerHTML = `<div class="text-sm text-muted">Select a target entity to generate its ML Experiment Record.</div>`;
            }
            if (mdEl) {
                mdEl.textContent = "Select a target entity to generate its ML Experiment Record.";
            }
            return;
        }

        const isTr = (record.lang || state.reportLang) === "tr";
        const naLabel = isTr ? "Uygulanabilir Değil (N/A)" : "Not Applicable (N/A)";
        const naHint = isTr
            ? "Bu varlık aşaması için uygulanabilir kayıt bulunmamaktadır (N/A)."
            : "Not applicable for this entity stage — no upstream records in lineage (N/A).";
        const titles = record.section_titles || {};
        const secs = record.sections || {};
        const tblLbl = isTr ? "Tablo" : "Table";
        let tblNum = 0;
        let figNum = 0;
        const capHtml = (txt) => {
            tblNum += 1;
            return `<div class="rf-table-caption"><strong>${tblLbl} ${tblNum}.</strong> ${esc(txt)}</div>`;
        };
        const nextFigNum = () => {
            figNum += 1;
            return figNum;
        };

        const isV2 = Boolean(
            secs.experiment_identification ||
            secs.dataset_reference ||
            secs.analysis_results ||
            secs.artifacts_and_reproducibility ||
            secs.limitations_and_notes
        );

        const allSectionSpecs = isV2
            ? [
                  { key: "experiment_identification", toc: isTr ? "Kimlik" : "Identification", defaultTitle: "Experiment Identification", optional: false },
                  { key: "executive_summary", toc: isTr ? "Özet" : "Summary", defaultTitle: "Executive Summary", optional: false },
                  { key: "dataset_reference", toc: isTr ? "Veri Ref." : "Dataset Ref", defaultTitle: "Dataset Reference", optional: false },
                  { key: "preprocessing_configuration", toc: isTr ? "Ön İşleme" : "Preproc", defaultTitle: "Preprocessing Configuration", optional: false },
                  { key: "model_architecture", toc: isTr ? "Mimari" : "Architecture", defaultTitle: "Model Architecture", optional: false },
                  { key: "training_configuration", toc: isTr ? "Eğitim Ayar." : "Train Config", defaultTitle: "Training Configuration", optional: false },
                  { key: "training_history", toc: isTr ? "Geçmiş" : "History", defaultTitle: "Training History", optional: false },
                  { key: "feature_extraction", toc: isTr ? "Özellikler" : "Features", defaultTitle: "Feature Extraction", optional: false },
                  { key: "dimensionality_reduction", toc: isTr ? "Boyut İnd." : "Dim. Red.", defaultTitle: "Dimensionality Reduction", optional: "dimred" },
                  { key: "analysis_results", toc: isTr ? "Analiz" : "Analysis", defaultTitle: "Analysis Results", optional: false },
                  { key: "evaluation", toc: isTr ? "Değerlend." : "Evaluation", defaultTitle: "Evaluation", optional: false },
                  { key: "execution_environment", toc: isTr ? "Ortam" : "Runtime", defaultTitle: "Execution Environment", optional: false },
                  { key: "artifacts_and_reproducibility", toc: isTr ? "Artefaktlar" : "Artifacts & Repro", defaultTitle: "Artifacts & Reproducibility", optional: "artifact" },
                  { key: "limitations_and_notes", toc: isTr ? "Notlar" : "Limitations", defaultTitle: "Limitations & Notes", optional: false, alwaysRender: true },
              ]
            : [
                  { key: "dataset_provenance", toc: isTr ? "Köken" : "Provenance", defaultTitle: "Dataset Provenance", optional: false },
                  { key: "preprocessing_configuration", toc: isTr ? "Ön İşleme" : "Preproc", defaultTitle: "Preprocessing Configuration", optional: false },
                  { key: "model_architecture", toc: isTr ? "Mimari" : "Architecture", defaultTitle: "Model Architecture", optional: false },
                  { key: "training_configuration", toc: isTr ? "Eğitim Ayar." : "Train Config", defaultTitle: "Training Configuration", optional: false },
                  { key: "training_history", toc: isTr ? "Geçmiş" : "History", defaultTitle: "Training History", optional: false },
                  { key: "model_artifact", toc: isTr ? "Artefakt" : "Artifact", defaultTitle: "Model Artifact", optional: "artifact" },
                  { key: "feature_extraction", toc: isTr ? "Özellikler" : "Features", defaultTitle: "Feature Extraction", optional: false },
                  { key: "dimensionality_reduction", toc: isTr ? "Boyut İnd." : "Dim. Red.", defaultTitle: "Dimensionality Reduction", optional: "dimred" },
                  { key: "clustering_configuration", toc: isTr ? "Kümeleme" : "Clustering", defaultTitle: "Clustering Configuration", optional: false },
                  { key: "evaluation", toc: isTr ? "Değerlend." : "Evaluation", defaultTitle: "Evaluation", optional: false },
                  { key: "execution_environment", toc: isTr ? "Ortam" : "Runtime", defaultTitle: "Execution Environment", optional: false },
              ];

        const visibleSpecs = allSectionSpecs.filter((s) => {
            if (s.optional === "artifact" && !state.includeModelArtifact) return false;
            if (s.optional === "dimred" && !state.includeDimReduction) return false;
            return true;
        });
        const visibleCount = visibleSpecs.length;
        const visNumByKey = {};
        visibleSpecs.forEach((s, idx) => {
            visNumByKey[s.key] = idx + 1;
        });

        if (viewStructBtn) {
            viewStructBtn.textContent = isTr
                ? `Akademik Rapor (${visibleCount} Bölüm)`
                : `Academic Report (${visibleCount} Sections)`;
        }

        if (subEl) {
            subEl.textContent = isTr
                ? `${record.entity_type} "${record.target_label || record.entity_id}" için ${visibleCount} bölümlük ML Deney Kaydı (${(record.lang || "tr").toUpperCase()} · ${formatTimestamp(record.generated_at_utc)})`
                : `${visibleCount}-Section ML Experiment Record for ${record.entity_type} "${record.target_label || record.entity_id}" (${(record.lang || "en").toUpperCase()} · ${formatTimestamp(record.generated_at_utc)})`;
        }
        if (mdEl) {
            mdEl.textContent = record.markdown || "";
        }
        if (!structuredEl) return;

        const tocHtml = `
            <nav class="rf-paper-toc" aria-label="${isTr ? "Bölüm dizini" : "Section index"}">
                ${visibleSpecs
                    .map((spec, idx) => {
                        const visIdx = idx + 1;
                        const app = spec.alwaysRender ? true : Boolean(secs[spec.key] && secs[spec.key].applicable);
                        const cleanToc = spec.toc.replace(/^\d+\.\s*/, "");
                        return `<a href="#rf-rec-sec-${esc(spec.key)}" class="rf-paper-toc-link${app ? "" : " is-na"}" data-rf-toc-target="rf-rec-sec-${esc(spec.key)}">${visIdx}. ${esc(cleanToc)}</a>`;
                    })
                    .join("")}
            </nav>
        `;

        const wrapSection = (spec, visIdx, sectionObj, bodyHtml) => {
            const rawTitle = String(titles[spec.key] || spec.defaultTitle || "");
            const cleanTitle = rawTitle.replace(/^\d+\.\s*/, "");
            const title = `${visIdx}. ${cleanTitle}`;
            const applicable = spec.alwaysRender ? true : Boolean(sectionObj && sectionObj.applicable);
            return `
                <section id="rf-rec-sec-${esc(spec.key)}" class="rf-paper-section" data-record-section="${esc(spec.key)}">
                    <h2 class="rf-paper-h2">
                        <span>${esc(title)}</span>
                        ${!applicable ? `<span class="rf-na-badge" style="font-family: Inter, sans-serif;">${esc(naLabel)}</span>` : ""}
                    </h2>
                    ${applicable ? bodyHtml : `<div class="rf-na-note">${esc(naHint)}</div>`}
                </section>
            `;
        };

        // Shared bodies
        const ppBody = renderRecordPreprocessingBody(secs.preprocessing_configuration || {}, visNumByKey.preprocessing_configuration, isTr, capHtml);
        const maBody = renderRecordModelArchBody(secs.model_architecture || {}, visNumByKey.model_architecture, isTr, capHtml);
        const tcBody = renderRecordTrainingConfigBody(secs.training_configuration || {}, visNumByKey.training_configuration, isTr, capHtml);
        const thBody = renderRecordTrainingHistoryBody(secs.training_history || {}, visNumByKey.training_history, isTr, capHtml, nextFigNum);
        const featBody = renderRecordFeatureExtractionBody(secs.feature_extraction || {}, isTr, capHtml);
        const drBody = renderRecordDimReductionBody(secs.dimensionality_reduction || {}, isTr, capHtml);
        const evBody = renderRecordEvaluationBody(secs.evaluation || {}, isTr, capHtml);
        const envBody = renderRecordEnvironmentBody(secs.execution_environment || {}, isTr, capHtml);

        const expIdSec = secs.experiment_identification || {};
        const targetEnt = expIdSec.target_entity || {};
        const experimentId = expIdSec.experiment_id || record.experiment_id || "";
        const linkedProvId = expIdSec.linked_provenance_report_id || expIdSec.provenance_report_id || record.linked_provenance_report_id || record.provenance_report_id || "";
        const taskCategory = expIdSec.task_category || record.task_category || "";
        const schemaVer = expIdSec.report_version || expIdSec.schema_version || expIdSec.record_version || record.schema_version || (isV2 ? "2.0" : "1.0");
        const genUtc = expIdSec.generated_at_utc || record.generated_at_utc;

        let sectionBodies = {};
        let abstractTextToCopy = record.abstract || "";

        if (isV2) {
            // 1. experiment_identification
            const eidType = targetEnt.type || expIdSec.entity_type || record.entity_type || "—";
            const eidId = targetEnt.id || expIdSec.entity_id || record.entity_id || "—";
            const eidLabel = targetEnt.label || expIdSec.target_label || record.target_label || "";
            const eidPairs = [
                [isTr ? "Deney ID" : "Experiment ID", experimentId || "—"],
                [isTr ? "Bağlı Köken Raporu ID" : "Linked Provenance Report ID", linkedProvId || "—"],
                [isTr ? "Görev Kategorisi" : "Task Category", taskCategory || "—"],
                [isTr ? "Proje" : "Project", `${expIdSec.project_name || record.project_name || record.project_id || "—"} (${expIdSec.project_id || record.project_id || "—"})`],
                [isTr ? "Hedef Varlık" : "Target Entity", `${eidType} (${eidId})${eidLabel ? " — " + eidLabel : ""}`],
                ...(expIdSec.target_stage || targetEnt.stage ? [[isTr ? "Hedef Aşama" : "Target Stage", expIdSec.target_stage || targetEnt.stage]] : []),
                [isTr ? "Sürüm" : "Version", `v${schemaVer}`],
                [isTr ? "Oluşturulma (UTC)" : "Generated (UTC)", genUtc ? formatTimestamp(genUtc) : "—"],
            ];
            const eidBody =
                capHtml(isTr ? "Deney kaydı kimlik ve görev bilgileri." : "Experiment record identification and provenance cross-reference metadata.") +
                renderBooktabsKvTable(eidPairs, isTr, isTr ? ["Alan", "Değer"] : ["Field", "Value"]);

            // 2. executive_summary
            const exSec = secs.executive_summary || {};
            const exAbs = exSec.abstract || exSec.narrative || exSec.summary || record.abstract || "";
            abstractTextToCopy = exAbs;
            const rawIndicators = exSec.key_indicators || exSec.summary_metrics || exSec.indicators;
            let kiHtml = "";
            if (Array.isArray(rawIndicators) && rawIndicators.length > 0) {
                const kiPairs = rawIndicators.map((item) => [
                    item.label || item.name || item.metric || humanizeFieldKey(item.key),
                    item.unit ? `${formatAcademicVal(item.value)} ${item.unit}` : item.value,
                ]);
                kiHtml =
                    capHtml(isTr ? "Deney temel performans ve yapı göstergeleri." : "Key experiment indicators.") +
                    renderBooktabsKvTable(kiPairs, isTr, isTr ? ["Gösterge", "Değer"] : ["Indicator", "Value"]);
            } else if (rawIndicators && typeof rawIndicators === "object" && Object.keys(rawIndicators).length > 0) {
                const kiPairs = Object.entries(rawIndicators)
                    .filter(([, v]) => v !== null && v !== undefined && v !== "")
                    .map(([k, v]) => [humanizeFieldKey(k), v]);
                if (kiPairs.length > 0) {
                    kiHtml =
                        capHtml(isTr ? "Deney temel performans ve yapı göstergeleri." : "Key experiment indicators.") +
                        renderBooktabsKvTable(kiPairs, isTr, isTr ? ["Gösterge", "Değer"] : ["Indicator", "Value"]);
                }
            }
            const exBody = `
                ${
                    exAbs
                        ? `<div class="rf-paper-abstract" style="margin-top: 8px;">
                               <div class="rf-paper-abstract-head">
                                   <span class="rf-paper-abstract-label">${isTr ? "Özet." : "Abstract."}</span>
                                   <button type="button" id="rf-record-copy-abstract-btn" class="btn btn-secondary btn-xs" style="font-family: Inter, sans-serif;">
                                       ${iconHtml("copy", "icon-xs")}
                                       <span>${isTr ? "Özeti Kopyala" : "Copy Abstract"}</span>
                                   </button>
                               </div>
                               <div>${esc(exAbs)}</div>
                           </div>`
                        : ""
                }
                ${kiHtml}
            `;

            // 3. dataset_reference
            const drefSec = secs.dataset_reference || {};
            const drefList = Array.isArray(drefSec.datasets) ? drefSec.datasets : [];
            const refProvId = drefSec.linked_provenance_report_id || drefSec.provenance_report_id || linkedProvId;
            let drefTableHtml = "";
            if (drefList.length > 0) {
                const dHdr = isTr
                    ? ["Veri Seti", "Rol / Aşama", "Boyut", "Dtype", "Veri Sürümü", "SHA-256"]
                    : ["Dataset", "Role / Stage", "Shape", "Dtype", "Data Version", "SHA-256"];
                const dRows = drefList.map((ds) => [
                    ds.name || ds.dataset_id || "—",
                    ds.role || ds.stage_label || ds.node_kind || "—",
                    ds.shape || formatShapeDtypeCell([ds.row_count, ds.col_count].filter((x) => x !== undefined && x !== null)),
                    ds.dtype || "—",
                    ds.data_version || "—",
                    { html: true, value: renderDigestChipHtml(ds.sha256_checksum || ds.sha256) },
                ]);
                drefTableHtml =
                    capHtml(isTr ? "Deneyde kullanılan veri seti referansları." : "Dataset references consumed in this experiment.") +
                    renderBooktabsTable(dHdr, dRows, { monoCols: [2, 3, 4], keyCol: true });
            }
            const provRefNote = drefSec.note || drefSec.provenance_note || (
                isTr
                    ? `Tam veri türetme zinciri, eksik değer denetimi ve dosya bütünlüğü doğrulaması bağlı Veri Kökeni Raporunda (${refProvId || "PROV-—"}) belgelenmektedir.`
                    : `Full dataset derivation lineage, missingness audit, and raw file checksums are documented in the Linked Provenance Report (${refProvId || "PROV-—"}).`
            );
            const drefBody = `${drefTableHtml}<div class="rf-na-note">${esc(provRefNote)}</div>`;

            // 10. analysis_results (Task-Aware: clusterings + task_analysis)
            const arResSec = secs.analysis_results || {};
            const clList = Array.isArray(arResSec.clusterings) ? arResSec.clusterings : [];
            const taRaw = arResSec.task_analysis;
            const taHtml = renderRecordTaskAnalysisBody(taRaw, isTr, capHtml);
            const clHtml = clList.length > 0 ? renderRecordClusteringsBody(clList, visNumByKey.analysis_results, isTr, capHtml, nextFigNum) : "";
            const arBody = [taHtml, clHtml].filter(Boolean).join("");

            // 13. artifacts_and_reproducibility (optional)
            const artRepBody = renderRecordArtifactsAndReproBody(secs.artifacts_and_reproducibility || {}, secs.model_artifact, isTr, capHtml);

            // 14. limitations_and_notes (NEVER hidden)
            const limBody = renderRecordLimitationsBody(secs.limitations_and_notes || {}, isTr);

            sectionBodies = {
                experiment_identification: eidBody,
                executive_summary: exBody,
                dataset_reference: drefBody,
                preprocessing_configuration: ppBody,
                model_architecture: maBody,
                training_configuration: tcBody,
                training_history: thBody,
                feature_extraction: featBody,
                dimensionality_reduction: drBody,
                analysis_results: arBody,
                evaluation: evBody,
                execution_environment: envBody,
                artifacts_and_reproducibility: artRepBody,
                limitations_and_notes: limBody,
            };
        } else {
            // Legacy 11-section fallback
            const dsSec = secs.dataset_provenance || {};
            const dsList = Array.isArray(dsSec.datasets) ? dsSec.datasets : [];
            let dsBody = "";
            if (dsList.length > 0) {
                const dsHdr1 = isTr
                    ? ["Veri Seti", "Aşama", "Boyut", "Dtype", "Eksik Değerler", "Dosya Boyutu"]
                    : ["Dataset", "Stage", "Shape", "Dtype", "Missing Values", "File Size"];
                const dsRows1 = dsList.map((ds) => {
                    const mv = ds.missing_values || {};
                    const mvText =
                        mv.nan_count !== null && mv.nan_count !== undefined
                            ? `NaN=${mv.nan_count}, Inf=${mv.inf_count} (${mv.missing_ratio})`
                            : "—";
                    return [
                        ds.name || ds.dataset_id || "—",
                        ds.stage_label || ds.node_kind || "—",
                        ds.shape || "—",
                        ds.dtype || "—",
                        mvText,
                        formatFileSize(ds.file_size_bytes),
                    ];
                });
                const dsHdr2 = isTr
                    ? ["Veri Seti", "Kaynak Dosya", "Kolonlar / Etiket", "Veri Sürümü", "SHA-256"]
                    : ["Dataset", "Source File", "Columns / Label", "Data Version", "SHA-256"];
                const dsRows2 = dsList.map((ds) => {
                    const cols = ds.columns || {};
                    const colText = `${cols.count ?? ds.col_count ?? 0}${cols.label_col ? ` (label: ${cols.label_col})` : ""}`;
                    return [
                        ds.name || ds.dataset_id || "—",
                        ds.original_filename || ds.file_path || "—",
                        colText,
                        ds.data_version || "—",
                        { html: true, value: renderDigestChipHtml(ds.sha256_checksum) },
                    ];
                });
                dsBody =
                    capHtml(isTr ? "Veri seti köken zinciri, boyutlar ve eksik değer analizi." : "Dataset provenance chain, array dimensions, and missing-value audit.") +
                    renderBooktabsTable(dsHdr1, dsRows1, { rightCols: [5], monoCols: [2, 3], keyCol: true }) +
                    capHtml(isTr ? "Veri seti şeması ve kriptografik SHA-256 bütünlük doğrulaması." : "Dataset schema metadata and cryptographic SHA-256 integrity checksums.") +
                    renderBooktabsTable(dsHdr2, dsRows2, { monoCols: [1, 3], keyCol: true });
            }
            const artSec = secs.model_artifact || {};
            const artBody = renderRecordArtifactsAndReproBody({ model_artifacts: artSec.artifacts || [] }, artSec, isTr, capHtml);
            const clSec = secs.clustering_configuration || {};
            const clBody = renderRecordClusteringsBody(clSec.clusterings || [], visNumByKey.clustering_configuration, isTr, capHtml, nextFigNum);

            sectionBodies = {
                dataset_provenance: dsBody,
                preprocessing_configuration: ppBody,
                model_architecture: maBody,
                training_configuration: tcBody,
                training_history: thBody,
                model_artifact: artBody,
                feature_extraction: featBody,
                dimensionality_reduction: drBody,
                clustering_configuration: clBody,
                evaluation: evBody,
                execution_environment: envBody,
            };
        }

        const sectionsHtml = visibleSpecs
            .map((spec, idx) =>
                wrapSection(spec, idx + 1, secs[spec.key] || {}, sectionBodies[spec.key] || "")
            )
            .join("");

        const headerMetaItems = [
            experimentId ? `<span><strong>${isTr ? "Deney ID" : "Experiment ID"}:</strong> <code>${esc(experimentId)}</code></span>` : "",
            linkedProvId ? `<span><strong>${isTr ? "Bağlı Köken Raporu" : "Linked Provenance"}:</strong> <code>${esc(linkedProvId)}</code></span>` : "",
            taskCategory ? `<span><strong>${isTr ? "Görev" : "Task"}:</strong> <code>${esc(taskCategory)}</code></span>` : "",
            `<span><strong>${isTr ? "Proje" : "Project"}:</strong> <code>${esc(record.project_name || record.project_id || "—")}</code></span>`,
            `<span><strong>${isTr ? "Hedef Varlık" : "Target Entity"}:</strong> <code>${esc(record.entity_type || "")} (${esc(String(record.entity_id || "").slice(0, 16))})</code></span>`,
            `<span><strong>${isTr ? "Şema" : "Schema"}:</strong> v${esc(schemaVer)}</span>`,
            `<span><strong>UTC:</strong> ${esc(formatTimestamp(genUtc))}</span>`,
        ].filter(Boolean).join("");

        const topAbstractHtml = !isV2 && record.abstract
            ? `<div class="rf-paper-abstract">
                   <div class="rf-paper-abstract-head">
                       <span class="rf-paper-abstract-label">${isTr ? "Özet." : "Abstract."}</span>
                   </div>
                   <div>${esc(record.abstract)}</div>
               </div>`
            : "";

        structuredEl.innerHTML = `
            <article class="rf-paper-sheet${state.paperPrintMode ? " is-print-paper" : ""}">
                <header class="rf-paper-header">
                    <div class="rf-paper-kicker">${isTr ? `SIGNALML TEKRARLANABİLİR ML DENEY KAYDI (${visibleCount} BÖLÜM)` : `SIGNALML REPRODUCIBLE ML EXPERIMENT RECORD (${visibleCount}-SECTION)`}</div>
                    <h1 class="rf-paper-title">${isTr ? "ML Deney Kaydı (Experiment Record)" : "ML Experiment Record"}</h1>
                    <div class="rf-paper-subtitle">${esc(record.target_label || record.entity_id || "")}</div>
                    <div class="rf-paper-double-rule"></div>
                    <div class="rf-paper-meta-bar">${headerMetaItems}</div>
                </header>

                ${topAbstractHtml}

                ${tocHtml}

                ${sectionsHtml}

                <footer class="rf-paper-footer">
                    <strong>${isTr ? "Tekrarlanabilirlik Doğrulaması." : "Reproducibility Verification."}</strong>
                    ${
                        isTr
                            ? `Bu ${visibleCount} bölümlük deney kaydı; kriptografik SHA-256 veri/model özetleri, tam katman mimarisi, optimizasyon yörüngesi ve çalışma ortamı sürümleriyle birlikte SignalML tarafından otomatik olarak üretilmiştir.`
                            : `This ${visibleCount}-section experiment record was automatically compiled by SignalML with SHA-256 cryptographic artifact checksums, complete neural layer specifications, optimization trajectories, and runtime environment metadata.`
                    }
                </footer>
            </article>
        `;

        const copyAbsBtn = document.getElementById("rf-record-copy-abstract-btn");
        if (copyAbsBtn && abstractTextToCopy) {
            copyAbsBtn.addEventListener("click", () => {
                copyTextToClipboard(abstractTextToCopy, "Copied Experiment Record Abstract to clipboard");
            });
        }
        wireManuscriptTocLinks(structuredEl);
    }

    function renderRawTraceTab() {
        const container = document.getElementById("rf-raw-trace-content");
        if (!container) return;

        if (state.activeEntityType !== "clustering" || !state.activeEntityId) {
            const flowNodes = (state.projectFlow && state.projectFlow.nodes) || [];
            const clusterings = flowNodes.filter((n) => n.entity_type === "clustering");
            container.innerHTML = `
                <div class="text-sm text-secondary mb-3">
                    Raw Signal Trace &amp; Export is available when a <strong>Clustering</strong> entity is selected.
                </div>
                ${
                    clusterings.length > 0
                        ? `<div class="row gap-2 flex-wrap">
                               ${clusterings
                                   .slice(0, 6)
                                   .map(
                                       (c) => `
                                       <button type="button" class="btn btn-secondary btn-xs" data-rf-jump-clustering="${esc(c.entity_id)}">
                                           ${iconHtml("orbit", "icon-xs")}
                                           <span>Trace: ${esc(truncateText(c.label, 36))}</span>
                                       </button>
                                   `
                                   )
                                   .join("")}
                           </div>`
                        : `<div class="text-xs text-muted">No clustering runs found in this project yet.</div>`
                }
            `;
            container.querySelectorAll("[data-rf-jump-clustering]").forEach((btn) => {
                btn.addEventListener("click", () => {
                    const cid = btn.getAttribute("data-rf-jump-clustering");
                    if (cid) selectTargetEntity("clustering", cid, { autoFit: state.mode === "isolated" });
                });
            });
            return;
        }

        const stagesInfo = state.stagesInfo;
        if (!stagesInfo) {
            container.innerHTML = `<div class="text-sm text-muted">Tracing root raw signal alignment...</div>`;
            return;
        }
        if (stagesInfo.error) {
            container.innerHTML = `<div class="text-sm text-danger">Could not trace raw signals: ${esc(stagesInfo.error)}</div>`;
            return;
        }

        const rootDs = stagesInfo.root_raw_dataset || {};
        const stats = stagesInfo.alignment_stats || {};
        const availableStages = Array.isArray(stagesInfo.available_stages) ? stagesInfo.available_stages : [];
        const matched = Number(stats.matched_count || 0);
        const total = Number(stats.total_samples || 0);
        const synth = Number(stats.synthetic_count || 0);
        const unmatched = Number(stats.unmatched_count || 0);
        const method = stagesInfo.alignment_method || "unknown";

        const stageOptionsHtml = availableStages
            .map((st) => {
                const tag = st.is_root_raw
                    ? "Root Raw Signal"
                    : st.is_active_source
                    ? "Active Source"
                    : st.stage_label || "Intermediate";
                const val = st.is_root_raw
                    ? `raw::${st.dataset_id}`
                    : st.is_active_source
                    ? `active::${st.dataset_id}`
                    : `dataset::${st.dataset_id}`;
                const shape = st.row_count && st.col_count ? ` (${st.row_count} × ${st.col_count})` : "";
                return `<option value="${esc(val)}"${st.is_root_raw ? " selected" : ""}>${esc(`${tag}: ${st.name}${shape}`)}</option>`;
            })
            .join("");

        const clusterKeys = state.clusterCounts
            ? Object.keys(state.clusterCounts).sort((a, b) => {
                  const na = Number(a);
                  const nb = Number(b);
                  if (na === -1 && nb !== -1) return 1;
                  if (nb === -1 && na !== -1) return -1;
                  return na - nb;
              })
            : [];

        const clusterPillsHtml = clusterKeys
            .map((k) => {
                const cid = Number(k);
                const cnt = state.clusterCounts[k];
                const mapped = state.clusterLabelMap && Object.prototype.hasOwnProperty.call(state.clusterLabelMap, String(cid))
                    ? String(state.clusterLabelMap[String(cid)]).trim()
                    : "";
                const label = mapped
                    ? (mapped.toLowerCase() === "noise" ? "Noise (-1)" : `Cluster ${mapped}`)
                    : (cid === -1 ? "Noise (-1)" : `Cluster ${cid}`);
                const checked = state.exportAllClusters || state.selectedExportClusters.has(cid);
                return `
                    <label class="rf-cluster-pill-check">
                        <input type="checkbox" class="rf-export-cluster-cb" value="${cid}" ${checked ? "checked" : ""}>
                        <span>${esc(label)}</span>
                        <span class="mono text-muted">(${Number(cnt).toLocaleString("en-US")})</span>
                    </label>
                `;
            })
            .join("");

        container.innerHTML = `
            <div class="rf-trace-grid">
                <div class="rf-trace-box">
                    <div class="text-xs fw-600 text-muted mb-2" style="text-transform: uppercase; letter-spacing: 0.04em;">
                        Traced Root Raw Signal Dataset
                    </div>
                    <div class="fw-600" style="font-size: 15px; color: var(--text-primary);">${esc(rootDs.name || "Unknown")}</div>
                    <div class="text-xs text-muted mono mt-1">ID: ${esc(rootDs.dataset_id || "—")}</div>
                    <div class="rf-metric-pills mt-3">
                        <span class="rf-metric-pill"><span>Matched / Total</span><strong>${matched.toLocaleString("en-US")} / ${total.toLocaleString("en-US")}</strong></span>
                        <span class="rf-metric-pill"><span>Signal Length</span><strong>L=${Number(stagesInfo.signal_length || rootDs.col_count || 0)}</strong></span>
                        <span class="rf-metric-pill"><span>Alignment</span><strong>${esc(method)}</strong></span>
                        <span class="rf-metric-pill"><span>Stages</span><strong>${availableStages.length}</strong></span>
                    </div>
                    ${
                        synth > 0
                            ? `<div class="rf-warn-banner">
                                   ${iconHtml("alert-triangle", "icon-sm")}
                                   <span><strong>${synth.toLocaleString("en-US")} synthetic row(s)</strong> from dataset balancing have no 1:1 original raw waveform and will be excluded unless "Include Unmatched Rows" is enabled.</span>
                               </div>`
                            : unmatched > 0
                            ? `<div class="rf-warn-banner">
                                   ${iconHtml("info", "icon-sm")}
                                   <span><strong>${unmatched.toLocaleString("en-US")} row(s)</strong> could not be matched to the target raw dataset.</span>
                               </div>`
                            : ""
                    }
                </div>

                <div class="rf-trace-box">
                    <div class="text-xs fw-600 text-muted mb-2" style="text-transform: uppercase; letter-spacing: 0.04em;">
                        Export Configuration
                    </div>
                    <div class="row gap-3 flex-wrap mb-3">
                        <div class="form-group mb-0" style="flex: 2 1 220px;">
                            <label class="form-label" for="rf-export-stage-select">Signal Stage</label>
                            <select id="rf-export-stage-select" class="form-control form-control-sm">
                                ${stageOptionsHtml || '<option value="raw::">Root Raw Signal</option>'}
                            </select>
                        </div>
                        <div class="form-group mb-0" style="flex: 1 1 110px;">
                            <label class="form-label" for="rf-export-format-select">Format</label>
                            <select id="rf-export-format-select" class="form-control form-control-sm">
                                <option value="csv" selected>CSV (.csv)</option>
                                <option value="npz">Compressed NPZ (.npz)</option>
                            </select>
                        </div>
                    </div>

                    ${
                        clusterKeys.length > 0
                            ? `
                            <div class="mb-3">
                                <div class="row-between align-items-center">
                                    <label class="form-label mb-0">Filter Clusters</label>
                                    <button type="button" id="rf-export-clusters-all-btn" class="btn btn-ghost btn-xs">Select All</button>
                                </div>
                                <div class="rf-cluster-pills">${clusterPillsHtml}</div>
                            </div>
                        `
                            : ""
                    }

                    <div class="row gap-4 flex-wrap mb-4">
                        <label class="check text-sm text-secondary">
                            <input type="checkbox" id="rf-export-inc-probs">
                            <span>Include Probabilities</span>
                        </label>
                        <label class="check text-sm text-secondary">
                            <input type="checkbox" id="rf-export-inc-gt" checked>
                            <span>Include Ground Truth</span>
                        </label>
                        <label class="check text-sm text-secondary">
                            <input type="checkbox" id="rf-export-inc-unmatched">
                            <span>Include Unmatched Rows</span>
                        </label>
                    </div>

                    <button type="button" id="rf-export-raw-signals-btn" class="btn btn-primary btn-sm">
                        ${iconHtml("download", "icon-sm")}
                        <span>Export Raw Signals + Cluster Labels</span>
                    </button>
                </div>
            </div>
        `;

        // Bind cluster checkboxes & export button
        const allBtn = document.getElementById("rf-export-clusters-all-btn");
        if (allBtn) {
            allBtn.addEventListener("click", () => {
                state.exportAllClusters = true;
                container.querySelectorAll(".rf-export-cluster-cb").forEach((cb) => {
                    cb.checked = true;
                    state.selectedExportClusters.add(Number(cb.value));
                });
            });
        }
        container.querySelectorAll(".rf-export-cluster-cb").forEach((cb) => {
            cb.addEventListener("change", () => {
                const cbs = Array.from(container.querySelectorAll(".rf-export-cluster-cb"));
                state.selectedExportClusters = new Set(cbs.filter((x) => x.checked).map((x) => Number(x.value)));
                state.exportAllClusters = state.selectedExportClusters.size === cbs.length;
            });
        });

        const exportBtn = document.getElementById("rf-export-raw-signals-btn");
        if (exportBtn) {
            exportBtn.addEventListener("click", executeRawSignalExport);
        }
    }

    async function executeRawSignalExport() {
        if (state.activeEntityType !== "clustering" || !state.activeEntityId) return;
        const stageVal = document.getElementById("rf-export-stage-select")?.value || "raw::";
        const [stageMode, targetDsId] = stageVal.split("::");
        const outputFormat = document.getElementById("rf-export-format-select")?.value || "csv";
        const includeProbabilities = Boolean(document.getElementById("rf-export-inc-probs")?.checked);
        const includeGroundTruth = Boolean(document.getElementById("rf-export-inc-gt")?.checked);
        const includeUnmatched = Boolean(document.getElementById("rf-export-inc-unmatched")?.checked);

        let clusterLabels = null;
        if (state.clusterCounts && !state.exportAllClusters) {
            clusterLabels = Array.from(state.selectedExportClusters);
            if (clusterLabels.length === 0) {
                toast("Select at least one cluster to export", "warning");
                return;
            }
        }

        const payload = {
            output_format: outputFormat,
            signal_source: stageMode === "active" ? "active" : stageMode === "dataset" ? "dataset" : "raw",
            target_dataset_id: stageMode === "dataset" && targetDsId ? targetDsId : null,
            cluster_labels: clusterLabels,
            include_probabilities: includeProbabilities,
            include_ground_truth: includeGroundTruth,
            include_unmatched: includeUnmatched,
        };

        const btn = document.getElementById("rf-export-raw-signals-btn");
        if (btn) btn.disabled = true;
        try {
            const res = await fetch(
                `/api/lineage/clustering/${encodeURIComponent(state.activeEntityId)}/export_raw_signals`,
                {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(payload),
                }
            );
            if (!res.ok) {
                const err = await SignalML.safeJson(res);
                toast(`Raw signal export failed: ${err.detail || res.statusText}`, "error");
                return;
            }
            const blob = await res.blob();
            const cd = res.headers.get("Content-Disposition") || "";
            const match = /filename\*?=(?:UTF-8'')?["']?([^"';]+)["']?/i.exec(cd);
            const filename = match ? decodeURIComponent(match[1]) : `raw_signals_clustered.${outputFormat}`;
            const matchedCount = res.headers.get("X-SignalML-Matched-Count");
            const totalCount = res.headers.get("X-SignalML-Total-Count");
            triggerBlobDownload(blob, filename);
            const countInfo = matchedCount !== null ? ` (${matchedCount}${totalCount ? "/" + totalCount : ""} matched rows)` : "";
            toast(`Exported ${filename}${countInfo}`, "success");
        } catch (err) {
            toast(`Export error: ${err.message}`, "error");
        } finally {
            if (btn) btn.disabled = false;
        }
    }

    /* ------------------------------------------------------------------------
     * Event Wiring (Pan/Zoom, Tabs, Buttons, Theme & Project Listeners)
     * ------------------------------------------------------------------------ */

    function bindEvents() {
        // Mode toggle
        const ovBtn = document.getElementById("rf-mode-overview-btn");
        const isoBtn = document.getElementById("rf-mode-isolated-btn");
        if (ovBtn) {
            ovBtn.addEventListener("click", () => {
                if (state.mode === "overview") return;
                state.mode = "overview";
                syncModeButtonsUI();
                renderActiveGraph(true);
            });
        }
        if (isoBtn) {
            isoBtn.addEventListener("click", async () => {
                if (state.mode === "isolated") return;
                state.mode = "isolated";
                syncModeButtonsUI();
                if (!state.activeLineage && state.activeEntityType && state.activeEntityId) {
                    await selectTargetEntity(state.activeEntityType, state.activeEntityId, { autoFit: true });
                } else {
                    renderActiveGraph(true);
                }
            });
        }

        // Entity dropdown
        const sel = document.getElementById("rf-entity-select");
        if (sel) {
            sel.addEventListener("change", async (e) => {
                const val = e.target.value;
                if (!val || !val.includes(":")) return;
                const idx = val.indexOf(":");
                const et = val.slice(0, idx);
                const eid = val.slice(idx + 1);
                await selectTargetEntity(et, eid, { autoFit: state.mode === "isolated" });
            });
        }

        // Refresh button
        const refreshBtn = document.getElementById("rf-refresh-btn");
        if (refreshBtn) {
            refreshBtn.addEventListener("click", () => {
                loadProjectFlow({ keepMode: true });
            });
        }

        // Clear selection
        const clearBtn = document.getElementById("rf-clear-selection-btn");
        if (clearBtn) {
            clearBtn.addEventListener("click", () => {
                state.selectedNodeId = null;
                renderInspector(null);
                renderActiveGraph(false);
            });
        }

        // DAG Toolbar controls
        document.getElementById("rf-zoom-in-btn")?.addEventListener("click", () => zoomAroundCenter(1.2));
        document.getElementById("rf-zoom-out-btn")?.addEventListener("click", () => zoomAroundCenter(1 / 1.2));
        document.getElementById("rf-fit-btn")?.addEventListener("click", () => fitDagToView(true));
        document.getElementById("rf-reset-view-btn")?.addEventListener("click", () => {
            state.selectedNodeId = null;
            renderInspector(null);
            fitDagToView(true);
            renderActiveGraph(false);
        });
        document.getElementById("rf-export-svg-btn")?.addEventListener("click", exportDagSvg);
        document.getElementById("rf-export-png-btn")?.addEventListener("click", exportDagPng2x);

        // Delegated dblclick on SVG DAG nodes to isolate lineage
        const dagSvg = document.getElementById("rf-dag-svg");
        if (dagSvg) {
            dagSvg.addEventListener("dblclick", (evt) => {
                const nodeEl = evt.target && evt.target.closest ? evt.target.closest(".rf-dag-node[data-node-id]") : null;
                if (!nodeEl) return;
                evt.stopPropagation();
                const nodeId = nodeEl.getAttribute("data-node-id");
                if (!nodeId) return;
                const matchedNode = (state.layout && Array.isArray(state.layout.nodes) ? state.layout.nodes : []).find(
                    (nd) => nd.id === nodeId
                );
                if (matchedNode) {
                    onDagNodeDblClick(matchedNode);
                }
            });
        }

        // SVG Pan & Wheel Zoom
        const stageWrap = document.getElementById("rf-dag-stage-wrap");
        if (stageWrap) {
            stageWrap.addEventListener(
                "wheel",
                (e) => {
                    e.preventDefault();
                    const rect = stageWrap.getBoundingClientRect();
                    const cx = e.clientX - rect.left;
                    const cy = e.clientY - rect.top;
                    const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
                    zoomAroundPoint(factor, cx, cy);
                },
                { passive: false }
            );

            stageWrap.addEventListener("mousedown", (e) => {
                if (e.button !== 0) return;
                if (e.target && e.target.closest && e.target.closest(".rf-dag-node")) return;
                state.panning.active = true;
                state.panning.moved = false;
                state.panning.startX = e.clientX;
                state.panning.startY = e.clientY;
                state.panning.origTx = state.view.tx;
                state.panning.origTy = state.view.ty;
                stageWrap.classList.add("is-panning");
            });

            window.addEventListener("mousemove", (e) => {
                if (!state.panning.active) return;
                const dx = e.clientX - state.panning.startX;
                const dy = e.clientY - state.panning.startY;
                if (Math.abs(dx) > 3 || Math.abs(dy) > 3) state.panning.moved = true;
                state.view.tx = state.panning.origTx + dx;
                state.view.ty = state.panning.origTy + dy;
                applyViewportTransform();
            });

            window.addEventListener("mouseup", () => {
                if (!state.panning.active) return;
                state.panning.active = false;
                stageWrap.classList.remove("is-panning");
            });
        }

        // Bottom Tabs
        document.querySelectorAll(".rf-tab-btn[data-rf-tab]").forEach((btn) => {
            btn.addEventListener("click", () => {
                const tab = btn.getAttribute("data-rf-tab");
                if (!tab) return;
                state.activeTab = tab;
                document.querySelectorAll(".rf-tab-btn[data-rf-tab]").forEach((b) => {
                    const active = b.getAttribute("data-rf-tab") === tab;
                    b.classList.toggle("is-active", active);
                    b.setAttribute("aria-selected", active ? "true" : "false");
                });
                document.querySelectorAll(".rf-tab-pane").forEach((pane) => {
                    pane.classList.toggle("is-active", pane.id === `rf-tab-${tab}`);
                });
            });
        });

        // Language toggles (synced across Methods & Experiment Record tabs)
        document.querySelectorAll("[data-rf-lang]").forEach((btn) => {
            btn.addEventListener("click", () => {
                const lang = btn.getAttribute("data-rf-lang");
                if (lang) setReportLanguage(lang);
            });
        });

        // Paper Mode toggle (synced across Academic Methods & ML Experiment Record tabs)
        document.querySelectorAll("[data-rf-paper-toggle]").forEach((btn) => {
            btn.addEventListener("click", () => {
                state.paperPrintMode = !state.paperPrintMode;
                syncPaperModeButtonsUI();
            });
        });

        // Delegated click-to-copy for SHA-256 digest chips
        document.addEventListener("click", (e) => {
            const chip = e.target && e.target.closest ? e.target.closest("[data-rf-copy-hash]") : null;
            if (!chip) return;
            const fullHash = chip.getAttribute("data-rf-copy-hash");
            if (fullHash) copyTextToClipboard(fullHash, "Copied SHA-256 checksum to clipboard");
        });

        // Delegated handlers for Experiment Record Cluster Waveform Overlay/Grid controls
        const updateWaveformFigureInPlace = (figBox, figId, opts = {}) => {
            const entry = state.waveformFigureRegistry[figId];
            if (!figBox || !entry) return;
            const prefs = state.waveformPrefsByCluster[entry.clusterKey] || {};
            const html = buildClusterWaveformsSvgHtml(
                entry.profilesInfo,
                entry.isTr,
                entry.figNum,
                entry.clName,
                {
                    figId,
                    clusterKey: entry.clusterKey,
                    layout: prefs.layout || state.waveformLayout || "overlay",
                    cols: clampWaveformCols(prefs.cols !== undefined ? prefs.cols : state.waveformGridCols),
                    sharedY: prefs.sharedY !== undefined ? Boolean(prefs.sharedY) : Boolean(state.waveformGridSharedY),
                    stats: normalizeWaveformStats(prefs.stats !== undefined ? prefs.stats : state.waveformStats),
                    showStd: prefs.showStd !== undefined ? Boolean(prefs.showStd) : Boolean(state.waveformShowStd),
                }
            );
            if (!html) return;
            const tmp = document.createElement("div");
            tmp.innerHTML = html.trim();
            const nextBox = tmp.firstElementChild;
            if (!nextBox) return;
            if (opts.preserveControls) {
                const oldBody = figBox.querySelector(".rf-wf-body");
                const newBody = nextBox.querySelector(".rf-wf-body");
                if (oldBody && newBody) oldBody.replaceWith(newBody);
                const oldCap = figBox.querySelector(".rf-figure-caption");
                const newCap = nextBox.querySelector(".rf-figure-caption");
                if (oldCap && newCap) oldCap.replaceWith(newCap);
            } else {
                figBox.replaceWith(nextBox);
            }
        };

        document.addEventListener("click", (e) => {
            const layoutBtn = e.target && e.target.closest ? e.target.closest("[data-rf-wf-layout]") : null;
            if (layoutBtn) {
                const figBox = layoutBtn.closest("[data-rf-wf-fig-id]");
                if (!figBox) return;
                const figId = figBox.getAttribute("data-rf-wf-fig-id");
                const entry = state.waveformFigureRegistry[figId];
                if (!entry) return;
                const nextLayout = layoutBtn.getAttribute("data-rf-wf-layout") === "grid" ? "grid" : "overlay";
                const prev = state.waveformPrefsByCluster[entry.clusterKey] || {};
                state.waveformLayout = nextLayout;
                state.waveformPrefsByCluster[entry.clusterKey] = {
                    layout: nextLayout,
                    cols: prev.cols !== undefined ? prev.cols : state.waveformGridCols,
                    sharedY: prev.sharedY !== undefined ? prev.sharedY : state.waveformGridSharedY,
                    stats: prev.stats !== undefined ? prev.stats : state.waveformStats,
                    showStd: prev.showStd !== undefined ? prev.showStd : state.waveformShowStd,
                };
                updateWaveformFigureInPlace(figBox, figId);
                return;
            }

            const statBtn = e.target && e.target.closest ? e.target.closest("[data-rf-wf-stat]") : null;
            if (statBtn && !statBtn.disabled) {
                const figBox = statBtn.closest("[data-rf-wf-fig-id]");
                if (!figBox) return;
                const figId = figBox.getAttribute("data-rf-wf-fig-id");
                const entry = state.waveformFigureRegistry[figId];
                if (!entry) return;
                const statKey = String(statBtn.getAttribute("data-rf-wf-stat") || "").trim().toLowerCase();
                if (!["mean", "median", "mode"].includes(statKey)) return;
                const prev = state.waveformPrefsByCluster[entry.clusterKey] || {};
                const curStats = normalizeWaveformStats(prev.stats !== undefined ? prev.stats : state.waveformStats);
                let nextStats;
                if (curStats.includes(statKey)) {
                    if (curStats.length <= 1) return; // Keep at least 1 active statistic
                    nextStats = curStats.filter((s) => s !== statKey);
                } else {
                    nextStats = normalizeWaveformStats(curStats.concat([statKey]));
                }
                state.waveformStats = nextStats;
                state.waveformPrefsByCluster[entry.clusterKey] = {
                    layout: prev.layout || state.waveformLayout || "overlay",
                    cols: prev.cols !== undefined ? prev.cols : state.waveformGridCols,
                    sharedY: prev.sharedY !== undefined ? prev.sharedY : state.waveformGridSharedY,
                    stats: nextStats,
                    showStd: prev.showStd !== undefined ? prev.showStd : state.waveformShowStd,
                };
                updateWaveformFigureInPlace(figBox, figId);
            }
        });

        const handleWaveformColsEvent = (e, isFinalChange) => {
            const inp = e.target && e.target.matches && e.target.matches("[data-rf-wf-cols]") ? e.target : null;
            if (!inp) return;
            const figBox = inp.closest("[data-rf-wf-fig-id]");
            if (!figBox) return;
            const figId = figBox.getAttribute("data-rf-wf-fig-id");
            const entry = state.waveformFigureRegistry[figId];
            if (!entry) return;

            const rawStr = String(inp.value ?? "").trim();
            if (!isFinalChange && rawStr === "") return;
            const parsed = parseInt(rawStr, 10);
            if (!Number.isFinite(parsed)) {
                if (!isFinalChange) return;
            }
            const clamped = clampWaveformCols(Number.isFinite(parsed) ? parsed : state.waveformGridCols);
            if (isFinalChange) {
                inp.value = String(clamped);
            }
            const prev = state.waveformPrefsByCluster[entry.clusterKey] || {};
            state.waveformGridCols = clamped;
            state.waveformPrefsByCluster[entry.clusterKey] = {
                layout: prev.layout || "grid",
                cols: clamped,
                sharedY: prev.sharedY !== undefined ? prev.sharedY : state.waveformGridSharedY,
                stats: prev.stats !== undefined ? prev.stats : state.waveformStats,
                showStd: prev.showStd !== undefined ? prev.showStd : state.waveformShowStd,
            };
            updateWaveformFigureInPlace(figBox, figId, { preserveControls: true });
        };

        document.addEventListener("input", (e) => handleWaveformColsEvent(e, false));
        document.addEventListener("change", (e) => {
            if (e.target && e.target.matches && e.target.matches("[data-rf-wf-cols]")) {
                handleWaveformColsEvent(e, true);
                return;
            }
            const stdCb = e.target && e.target.matches && e.target.matches("[data-rf-wf-show-std]") ? e.target : null;
            if (stdCb) {
                const figBox = stdCb.closest("[data-rf-wf-fig-id]");
                if (!figBox) return;
                const figId = figBox.getAttribute("data-rf-wf-fig-id");
                const entry = state.waveformFigureRegistry[figId];
                if (!entry) return;
                const nextShowStd = Boolean(stdCb.checked);
                const prev = state.waveformPrefsByCluster[entry.clusterKey] || {};
                state.waveformShowStd = nextShowStd;
                state.waveformPrefsByCluster[entry.clusterKey] = {
                    layout: prev.layout || state.waveformLayout || "overlay",
                    cols: prev.cols !== undefined ? prev.cols : state.waveformGridCols,
                    sharedY: prev.sharedY !== undefined ? prev.sharedY : state.waveformGridSharedY,
                    stats: prev.stats !== undefined ? prev.stats : state.waveformStats,
                    showStd: nextShowStd,
                };
                updateWaveformFigureInPlace(figBox, figId, { preserveControls: true });
                return;
            }
            const cb = e.target && e.target.matches && e.target.matches("[data-rf-wf-shared-y]") ? e.target : null;
            if (!cb) return;
            const figBox = cb.closest("[data-rf-wf-fig-id]");
            if (!figBox) return;
            const figId = figBox.getAttribute("data-rf-wf-fig-id");
            const entry = state.waveformFigureRegistry[figId];
            if (!entry) return;
            const nextSharedY = Boolean(cb.checked);
            const prev = state.waveformPrefsByCluster[entry.clusterKey] || {};
            state.waveformGridSharedY = nextSharedY;
            state.waveformPrefsByCluster[entry.clusterKey] = {
                layout: prev.layout || "grid",
                cols: prev.cols !== undefined ? prev.cols : state.waveformGridCols,
                sharedY: nextSharedY,
                stats: prev.stats !== undefined ? prev.stats : state.waveformStats,
                showStd: prev.showStd !== undefined ? prev.showStd : state.waveformShowStd,
            };
            updateWaveformFigureInPlace(figBox, figId, { preserveControls: true });
        });

        // Academic Methods View Mode Toggle
        document.getElementById("rf-methods-view-paper")?.addEventListener("click", () => {
            if (state.methodsViewMode === "paper") return;
            state.methodsViewMode = "paper";
            renderMethodsTab();
        });

        document.getElementById("rf-methods-view-markdown")?.addEventListener("click", () => {
            if (state.methodsViewMode === "markdown") return;
            state.methodsViewMode = "markdown";
            renderMethodsTab();
        });

        // Academic Methods Export Buttons
        document.getElementById("rf-copy-md-btn")?.addEventListener("click", async () => {
            const md = state.activeLineage && state.activeLineage.methods_markdown;
            if (!md) return;
            await copyTextToClipboard(md, "Copied Academic Methods Markdown to clipboard");
        });

        document.getElementById("rf-download-md-btn")?.addEventListener("click", () => {
            if (!state.activeEntityType || !state.activeEntityId) return;
            const url = `/api/lineage/entity/${encodeURIComponent(state.activeEntityType)}/${encodeURIComponent(state.activeEntityId)}/report?format=markdown&lang=${encodeURIComponent(state.reportLang)}`;
            window.location.href = url;
        });

        document.getElementById("rf-download-json-btn")?.addEventListener("click", () => {
            if (!state.activeEntityType || !state.activeEntityId) return;
            const url = `/api/lineage/entity/${encodeURIComponent(state.activeEntityType)}/${encodeURIComponent(state.activeEntityId)}/report?format=json&lang=${encodeURIComponent(state.reportLang)}`;
            window.location.href = url;
        });

        document.getElementById("rf-download-pdf-btn")?.addEventListener("click", () => {
            if (!state.activeEntityType || !state.activeEntityId) return;
            const url = `/api/lineage/entity/${encodeURIComponent(state.activeEntityType)}/${encodeURIComponent(state.activeEntityId)}/report?format=pdf&lang=${encodeURIComponent(state.reportLang)}`;
            window.location.href = url;
        });

        // ML Experiment Record View Mode Toggle & Export Buttons
        document.getElementById("rf-record-view-structured")?.addEventListener("click", () => {
            if (state.recordViewMode === "structured") return;
            state.recordViewMode = "structured";
            renderExperimentRecordTab();
        });

        document.getElementById("rf-record-view-markdown")?.addEventListener("click", () => {
            if (state.recordViewMode === "markdown") return;
            state.recordViewMode = "markdown";
            renderExperimentRecordTab();
        });

        document.getElementById("rf-record-copy-md-btn")?.addEventListener("click", async () => {
            const md = state.activeExperimentRecord && state.activeExperimentRecord.markdown;
            if (!md) return;
            try {
                if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
                    await navigator.clipboard.writeText(md);
                } else {
                    const ta = document.createElement("textarea");
                    ta.value = md;
                    ta.style.position = "fixed";
                    ta.style.opacity = "0";
                    document.body.appendChild(ta);
                    ta.select();
                    document.execCommand("copy");
                    document.body.removeChild(ta);
                }
                toast("Copied ML Experiment Record Markdown to clipboard", "success");
            } catch (err) {
                toast(`Copy failed: ${err.message}`, "error");
            }
        });

        document.getElementById("rf-record-opt-artifact")?.addEventListener("change", (e) => {
            state.includeModelArtifact = Boolean(e.target.checked);
            renderExperimentRecordTab();
            reloadExperimentRecord();
        });

        document.getElementById("rf-record-opt-dimred")?.addEventListener("change", (e) => {
            state.includeDimReduction = Boolean(e.target.checked);
            renderExperimentRecordTab();
            reloadExperimentRecord();
        });

        document.getElementById("rf-record-download-md-btn")?.addEventListener("click", () => {
            if (!state.activeEntityType || !state.activeEntityId) return;
            const url = `/api/lineage/entity/${encodeURIComponent(state.activeEntityType)}/${encodeURIComponent(state.activeEntityId)}/experiment-record/report?${buildRecordQueryParams({ format: "markdown" })}`;
            window.location.href = url;
        });

        document.getElementById("rf-record-download-json-btn")?.addEventListener("click", () => {
            if (!state.activeEntityType || !state.activeEntityId) return;
            const url = `/api/lineage/entity/${encodeURIComponent(state.activeEntityType)}/${encodeURIComponent(state.activeEntityId)}/experiment-record/report?${buildRecordQueryParams({ format: "json" })}`;
            window.location.href = url;
        });

        document.getElementById("rf-record-download-pdf-btn")?.addEventListener("click", () => {
            if (!state.activeEntityType || !state.activeEntityId) return;
            const url = `/api/lineage/entity/${encodeURIComponent(state.activeEntityType)}/${encodeURIComponent(state.activeEntityId)}/experiment-record/report?${buildRecordQueryParams({ format: "pdf" })}`;
            window.location.href = url;
        });

        // Theme change listeners (both SignalML custom event + DOM attribute observer)
        const onThemeChanged = () => {
            if (state.projectFlow) renderActiveGraph(false);
        };
        window.addEventListener("signalml:themechange", onThemeChanged);
        window.addEventListener("signalml:theme-changed", onThemeChanged);
        if (typeof MutationObserver !== "undefined") {
            const obs = new MutationObserver((mutations) => {
                for (const m of mutations) {
                    if (m.attributeName === "data-theme") {
                        onThemeChanged();
                        break;
                    }
                }
            });
            obs.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
        }

        // Project switch listeners
        const onProjectChanged = () => {
            state.activeEntityType = null;
            state.activeEntityId = null;
            state.activeLineage = null;
            state.activeExperimentRecord = null;
            state.selectedNodeId = null;
            loadProjectFlow({ keepMode: false });
        };
        window.addEventListener("signalml:project-changed", onProjectChanged);
        window.addEventListener("projectChanged", onProjectChanged);
    }

    document.addEventListener("DOMContentLoaded", async () => {
        bindEvents();
        if (typeof SignalML !== "undefined" && SignalML && SignalML.ready) {
            await SignalML.ready;
        }
        await loadProjectFlow();
    });
})();
