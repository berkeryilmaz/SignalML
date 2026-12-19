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
        3: "Stage 3 · Model & Training",
        4: "Stage 4 · Feature Extraction",
        5: "Stage 5 · Clustering",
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
        activeEntityType: null,
        activeEntityId: null,
        selectedNodeId: null,
        activeTab: "recipe",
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
        selectedExportClusters: new Set(),
        exportAllClusters: true,
    };

    /* ------------------------------------------------------------------------
     * Helpers
     * ------------------------------------------------------------------------ */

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
        if (stageNum >= 6) {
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

        try {
            const lineage = await SignalML.api(
                `/api/lineage/entity/${encodeURIComponent(entityType)}/${encodeURIComponent(entityId)}`
            );
            state.activeLineage = lineage;
        } catch (err) {
            toast(`Failed to load entity lineage: ${err.message}`, "error");
            state.activeLineage = null;
        }

        state.stagesInfo = null;
        state.clusterCounts = null;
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
                });
            });
        });

        const totalWidth = Math.max(
            640,
            PAD_X * 2 + sortedStages.length * NODE_W + Math.max(0, sortedStages.length - 1) * COL_GAP
        );
        const totalHeight = Math.max(360, PAD_TOP + HEADER_H + maxColHeight + PAD_BOTTOM);

        const layoutNodes = Array.from(positionedById.values());
        const layoutEdges = edges
            .map((e) => {
                const src = positionedById.get(e.source);
                const tgt = positionedById.get(e.target);
                if (!src || !tgt) return null;
                return { ...e, src, tgt };
            })
            .filter(Boolean);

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

        // 2. Edges (cubic Bézier curves)
        const edgesGroup = createSvgEl("g", { class: "rf-edges-layer" });
        layout.edges.forEach((e) => {
            const isHighlighted = highlight ? highlight.edges.has(e.id) : false;
            const isDimmed = highlight ? !isHighlighted : false;

            let pathD;
            let midX;
            let midY;

            if (e.src.x === e.tgt.x) {
                // Same-stage vertical connection (e.g., training_run -> model in Stage 3)
                const x1 = e.src.x + e.src.w;
                const y1 = e.src.y + e.src.h / 2;
                const x2 = e.tgt.x + e.tgt.w;
                const y2 = e.tgt.y + e.tgt.h / 2;
                const loopX = x1 + 38;
                pathD = `M ${x1} ${y1} C ${loopX} ${y1}, ${loopX} ${y2}, ${x2} ${y2}`;
                midX = loopX - 6;
                midY = (y1 + y2) / 2;
            } else {
                const forward = e.tgt.x >= e.src.x;
                const x1 = forward ? e.src.x + e.src.w : e.src.x;
                const y1 = e.src.y + e.src.h / 2;
                const x2 = forward ? e.tgt.x : e.tgt.x + e.tgt.w;
                const y2 = e.tgt.y + e.tgt.h / 2;
                const dx = Math.max(40, Math.abs(x2 - x1) * 0.48);
                const c1x = forward ? x1 + dx : x1 - dx;
                const c2x = forward ? x2 - dx : x2 + dx;
                pathD = `M ${x1} ${y1} C ${c1x} ${y1}, ${c2x} ${y2}, ${x2} ${y2}`;
                midX = (x1 + x2) / 2;
                midY = (y1 + y2) / 2;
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
                        rx: 10,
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
                    rx: 8,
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
                    rx: 2,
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

    async function onDagNodeClick(node) {
        if (!node) return;
        state.selectedNodeId = node.id;
        renderInspector(node);
        renderActiveGraph(false);

        if (VALID_LINEAGE_TYPES.has(node.entity_type) && node.entity_id) {
            if (state.activeEntityType !== node.entity_type || state.activeEntityId !== node.entity_id) {
                await selectTargetEntity(node.entity_type, node.entity_id, { autoFit: false });
            }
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

    function renderParameterTableHtml(params) {
        const entries = Object.entries(params || {}).filter(([, v]) => v !== null && v !== undefined && v !== "");
        if (entries.length === 0) {
            return `<div class="text-xs text-muted">No recorded parameters for this node.</div>`;
        }

        const rowsHtml = entries
            .map(([key, val]) => {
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
     * Bottom Analysis Tabs (Recipe, Academic Methods, Raw Signal Trace)
     * ------------------------------------------------------------------------ */

    function renderAllTabs() {
        renderRecipeTab();
        renderMethodsTab();
        renderRawTraceTab();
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

    function renderMethodsTab() {
        const pre = document.getElementById("rf-methods-preview");
        const copyBtn = document.getElementById("rf-copy-md-btn");
        const dlMdBtn = document.getElementById("rf-download-md-btn");
        const dlJsonBtn = document.getElementById("rf-download-json-btn");
        const sub = document.getElementById("rf-methods-subtitle");

        const lineage = state.activeLineage;
        const hasLineage = Boolean(lineage && lineage.methods_markdown);

        if (copyBtn) copyBtn.disabled = !hasLineage;
        if (dlMdBtn) dlMdBtn.disabled = !hasLineage;
        if (dlJsonBtn) dlJsonBtn.disabled = !hasLineage;

        if (!hasLineage) {
            if (pre) pre.textContent = "Select a target entity to generate its Academic Methods report.";
            if (sub) sub.textContent = "Reproducible Methods & Provenance summary ready for manuscripts and lab notebooks.";
            return;
        }

        if (pre) pre.textContent = lineage.methods_markdown;
        if (sub) {
            const lbl = (lineage.target_node && lineage.target_node.label) || lineage.entity_id;
            sub.textContent = `Provenance report for ${lineage.entity_type} "${lbl}" (${(lineage.steps || []).length} steps).`;
        }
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
                const label = cid === -1 ? "Noise (-1)" : `Cluster ${cid}`;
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

        // Academic Methods Export Buttons
        document.getElementById("rf-copy-md-btn")?.addEventListener("click", async () => {
            const md = state.activeLineage && state.activeLineage.methods_markdown;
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
                toast("Copied Academic Methods Markdown to clipboard", "success");
            } catch (err) {
                toast(`Copy failed: ${err.message}`, "error");
            }
        });

        document.getElementById("rf-download-md-btn")?.addEventListener("click", () => {
            if (!state.activeEntityType || !state.activeEntityId) return;
            const url = `/api/lineage/entity/${encodeURIComponent(state.activeEntityType)}/${encodeURIComponent(state.activeEntityId)}/report?format=markdown`;
            window.location.href = url;
        });

        document.getElementById("rf-download-json-btn")?.addEventListener("click", () => {
            if (!state.activeEntityType || !state.activeEntityId) return;
            const url = `/api/lineage/entity/${encodeURIComponent(state.activeEntityType)}/${encodeURIComponent(state.activeEntityId)}/report?format=json`;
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
