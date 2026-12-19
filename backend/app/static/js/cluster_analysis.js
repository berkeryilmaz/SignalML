/* ============================================================================
 * SignalML — Cluster Pivot Table & Dynamic Custom Chart Studio
 * Academic rigor: sample_id-aligned data, explicit (Missing) grouping,
 * sample standard deviation (ddof=1), CSV/LaTeX export, and standard
 * Highcharts.chart(...) rendering for automatic export hook compatibility.
 * ============================================================================ */

(function () {
    "use strict";

    const MISSING_LABEL = "(Missing)";
    const GROUP_SEP = "\u001f";
    const NUMERIC_AGGS = new Set(["mean", "median", "std", "min", "max", "sum"]);
    const PCT_AGGS = new Set(["pct_total", "pct_row", "pct_col"]);
    const MISSING_STRINGS = new Set(["", "nan", "none", "null", "na", "n/a", "<na>"]);

    const CHART_PALETTE = [
        "#0090ff", "#30a46c", "#ffc53d", "#e5484d",
        "#8e4ec6", "#00b8d9", "#f76b15", "#a0a7b4",
        "#3dd68c", "#ff9592", "#70b8ff", "#d4a72c"
    ];

    const state = {
        runs: [],
        currentRunId: null,
        schema: null,
        colMap: {},
        rows: [],
        // Pivot configuration
        rowCols: ["cluster_label"],
        colCol: "",
        agg: "count",
        valueCol: "",
        filters: {}, // { colName: [val1, val2, ...] } (inclusion)
        excludeFilters: {}, // { colName: [val1, val2, ...] } (exclusion)
        pivotData: null,
        sortRules: [], // [{ col: string, dir: "asc" | "desc", toggled?: boolean }]
        pivotChartMode: "grouped",
        pivotChartInstance: null,
        // Dynamic Custom Charts
        customCharts: [],
        customChartInstances: {}, // { cardId: Highcharts.Chart }
        nextChartSeq: 1,
        // Pending filter builder UI selection & distinct cache
        filterDraftSelected: new Set(),
        filterSearchQuery: "",
        distinctValuesCache: {}
    };

    /* ------------------------------------------------------------------------
     * Formatting & Statistical Helpers
     * ------------------------------------------------------------------------ */

    function isMissing(v) {
        if (typeof SignalML !== "undefined" && SignalML && SignalML.ColumnFilter && typeof SignalML.ColumnFilter.isMissing === "function") {
            return SignalML.ColumnFilter.isMissing(v);
        }
        if (v === null || v === undefined) return true;
        if (typeof v === "number") return !Number.isFinite(v);
        if (typeof v === "boolean") return false;
        const s = String(v).trim().toLowerCase();
        return MISSING_STRINGS.has(s);
    }

    function toFiniteNumber(v) {
        if (typeof SignalML !== "undefined" && SignalML && SignalML.ColumnFilter && typeof SignalML.ColumnFilter.toFiniteNumber === "function") {
            return SignalML.ColumnFilter.toFiniteNumber(v);
        }
        if (isMissing(v) || typeof v === "boolean") return null;
        if (typeof v === "number") return Number.isFinite(v) ? v : null;
        let s = String(v).trim();
        if (/^[+-]?\d+,\d+(?:[eE][+-]?\d+)?$/.test(s)) {
            s = s.replace(",", ".");
        }
        const n = Number(s);
        return Number.isFinite(n) ? n : null;
    }

    function formatGroupKey(v) {
        if (typeof SignalML !== "undefined" && SignalML && SignalML.ColumnFilter && typeof SignalML.ColumnFilter.formatGroupKey === "function") {
            return SignalML.ColumnFilter.formatGroupKey(v);
        }
        if (isMissing(v)) return MISSING_LABEL;
        if (typeof v === "boolean") return v ? "True" : "False";
        if (typeof v === "number") {
            if (Number.isInteger(v)) return String(v);
            return Number(v.toPrecision(6)).toString();
        }
        const s = String(v).trim();
        return MISSING_STRINGS.has(s.toLowerCase()) ? MISSING_LABEL : s;
    }

    function naturalCompare(a, b) {
        if (typeof SignalML !== "undefined" && SignalML && SignalML.ColumnFilter && typeof SignalML.ColumnFilter.naturalCompare === "function") {
            return SignalML.ColumnFilter.naturalCompare(a, b);
        }
        if (a === b) return 0;
        if (a === MISSING_LABEL) return 1;
        if (b === MISSING_LABEL) return -1;
        const na = toFiniteNumber(a);
        const nb = toFiniteNumber(b);
        if (na !== null && nb !== null) {
            if (na !== nb) return na - nb;
        } else if (na !== null) {
            return -1;
        } else if (nb !== null) {
            return 1;
        }
        const cmp = String(a).toLowerCase().localeCompare(String(b).toLowerCase());
        return cmp !== 0 ? cmp : String(a).localeCompare(String(b));
    }

    function displayCategoryValue(colName, rawKey) {
        if (rawKey === MISSING_LABEL) return MISSING_LABEL;
        if (colName === "cluster_label") {
            const lmap = state && state.schema && state.schema.cluster_label_map;
            if (lmap && Object.prototype.hasOwnProperty.call(lmap, String(rawKey))) {
                const mapped = String(lmap[String(rawKey)]);
                return mapped.toLowerCase() === "noise" ? "Noise (-1)" : `Cluster ${mapped}`;
            }
            const n = Number(rawKey);
            if (Number.isInteger(n)) {
                return n === -1 ? "Noise (-1)" : `Cluster ${n}`;
            }
        }
        if (colName === "cluster_path" || colName === "parent_cluster" || colName === "root_cluster") {
            const s = String(rawKey);
            if (s === "-1" || s.toLowerCase() === "noise") return "Noise (-1)";
            return `Cluster ${s}`;
        }
        return String(rawKey);
    }

    function getColLabel(colName) {
        if (!colName) return "";
        if (colName === "__count__") return "Count (n)";
        if (colName === "__pct__") return "Percentage (%)";
        const c = state.colMap[colName];
        return c ? c.label : colName;
    }

    function normalizeGroupCols(groupColsInput, legacyGroupCol) {
        const raw = Array.isArray(groupColsInput)
            ? groupColsInput
            : (legacyGroupCol ? [legacyGroupCol] : []);
        const seen = new Set();
        const out = [];
        for (let i = 0; i < raw.length; i++) {
            const c = typeof raw[i] === "string" ? raw[i].trim() : "";
            if (c && !seen.has(c)) {
                seen.add(c);
                out.push(c);
            }
        }
        return out;
    }

    function getCompositeGroupKey(row, groupCols) {
        if (!Array.isArray(groupCols) || groupCols.length === 0) return "__all__";
        return groupCols.map((col) => formatGroupKey(row[col])).join(GROUP_SEP);
    }

    function displayCompositeGroupKey(groupCols, compositeKey) {
        if (!Array.isArray(groupCols) || groupCols.length === 0 || compositeKey === "__all__") {
            return "";
        }
        const parts = String(compositeKey).split(GROUP_SEP);
        return groupCols
            .map((col, idx) => displayCategoryValue(col, parts[idx] !== undefined ? parts[idx] : MISSING_LABEL))
            .join(" · ");
    }

    function compareCompositeGroupKeys(a, b) {
        if (a === b) return 0;
        if (a === "__all__") return -1;
        if (b === "__all__") return 1;
        const partsA = String(a).split(GROUP_SEP);
        const partsB = String(b).split(GROUP_SEP);
        const len = Math.max(partsA.length, partsB.length);
        for (let i = 0; i < len; i++) {
            const cmp = naturalCompare(
                partsA[i] !== undefined ? partsA[i] : MISSING_LABEL,
                partsB[i] !== undefined ? partsB[i] : MISSING_LABEL
            );
            if (cmp !== 0) return cmp;
        }
        return 0;
    }

    function formatGroupColsLabel(groupCols) {
        if (!Array.isArray(groupCols) || groupCols.length === 0) return "";
        return groupCols.map(getColLabel).join(" · ");
    }

    function formatMetricValue(val, agg) {
        if (val === null || val === undefined || (typeof val === "number" && !Number.isFinite(val))) {
            return "—";
        }
        if (agg === "count") {
            return Number(val).toLocaleString("en-US");
        }
        if (PCT_AGGS.has(agg)) {
            return `${Number(val).toFixed(2)}%`;
        }
        const n = Number(val);
        if (Math.abs(n) >= 1000) {
            return n.toLocaleString("en-US", { maximumFractionDigits: 2 });
        }
        if (Math.abs(n) > 0 && Math.abs(n) < 0.001) {
            return n.toExponential(3);
        }
        return n.toFixed(4).replace(/\.?0+$/, (m) => (m.startsWith(".") ? "" : m));
    }

    function formatFixed4(val) {
        if (val === null || val === undefined || !Number.isFinite(Number(val))) return "—";
        return Number(val).toFixed(4);
    }

    function computeStats(nums) {
        const n = nums.length;
        if (n === 0) {
            return { n: 0, mean: null, median: null, std: null, min: null, max: null, sum: null };
        }
        let sum = 0;
        let minV = nums[0];
        let maxV = nums[0];
        for (let i = 0; i < n; i++) {
            const v = nums[i];
            sum += v;
            if (v < minV) minV = v;
            if (v > maxV) maxV = v;
        }
        const mean = sum / n;
        let std = null;
        if (n >= 2) {
            let sq = 0;
            for (let i = 0; i < n; i++) {
                const d = nums[i] - mean;
                sq += d * d;
            }
            std = Math.sqrt(sq / (n - 1)); // sample std ddof=1
        }
        const sorted = nums.slice().sort((a, b) => a - b);
        const mid = Math.floor(n / 2);
        const median = n % 2 === 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);
        return { n, mean, median, std, min: minV, max: maxV, sum };
    }

    function aggregateValues(nums, agg) {
        const st = computeStats(nums);
        if (agg === "mean") return st.mean;
        if (agg === "median") return st.median;
        if (agg === "std") return st.std;
        if (agg === "min") return st.min;
        if (agg === "max") return st.max;
        if (agg === "sum") return st.sum;
        return st.mean;
    }

    function getFilteredRows() {
        const includeEntries = Object.entries(state.filters).filter(
            ([, vals]) => Array.isArray(vals) && vals.length > 0
        );
        const excludeEntries = Object.entries(state.excludeFilters).filter(
            ([, vals]) => Array.isArray(vals) && vals.length > 0
        );
        if (includeEntries.length === 0 && excludeEntries.length === 0) return state.rows;
        const includeSets = includeEntries.map(([col, vals]) => [col, new Set(vals.map(formatGroupKey))]);
        const excludeSets = excludeEntries.map(([col, vals]) => [col, new Set(vals.map(formatGroupKey))]);
        return state.rows.filter((r) => {
            for (let i = 0; i < includeSets.length; i++) {
                const [col, vSet] = includeSets[i];
                if (!vSet.has(formatGroupKey(r[col]))) return false;
            }
            for (let i = 0; i < excludeSets.length; i++) {
                const [col, vSet] = excludeSets[i];
                if (vSet.has(formatGroupKey(r[col]))) return false;
            }
            return true;
        });
    }

    function getColumnDistinctValues(colName) {
        if (!colName) return [];
        if (state.distinctValuesCache[colName]) {
            return state.distinctValuesCache[colName];
        }
        const colInfo = state.colMap[colName];
        const schemaDistinct = colInfo && Array.isArray(colInfo.distinct_values)
            ? colInfo.distinct_values.map(formatGroupKey)
            : [];
        const uniqueCount = colInfo && typeof colInfo.unique_count === "number" ? colInfo.unique_count : 0;

        let values;
        if (colName === "sample_id" || uniqueCount > schemaDistinct.length || schemaDistinct.length === 0) {
            const seen = new Set();
            for (let i = 0; i < state.rows.length; i++) {
                seen.add(formatGroupKey(state.rows[i][colName]));
            }
            values = Array.from(seen).sort(naturalCompare);
        } else {
            const seen = new Set(schemaDistinct);
            values = Array.from(seen).sort(naturalCompare);
        }
        state.distinctValuesCache[colName] = values;
        return values;
    }

    function getAllClusterEntries() {
        if (!state.colMap["cluster_label"] || state.rows.length === 0) return [];
        const counts = new Map();
        for (let i = 0; i < state.rows.length; i++) {
            const k = formatGroupKey(state.rows[i].cluster_label);
            counts.set(k, (counts.get(k) || 0) + 1);
        }
        const keys = Array.from(counts.keys()).sort(naturalCompare);
        return keys.map((key, idx) => ({
            key,
            label: displayCategoryValue("cluster_label", key),
            count: counts.get(key) || 0,
            color: CHART_PALETTE[idx % CHART_PALETTE.length]
        }));
    }

    function getGloballyExcludedClusterSet() {
        const excluded = new Set();
        const exclArr = state.excludeFilters["cluster_label"];
        if (Array.isArray(exclArr) && exclArr.length > 0) {
            exclArr.forEach((v) => excluded.add(formatGroupKey(v)));
        }
        const inclArr = state.filters["cluster_label"];
        if (Array.isArray(inclArr) && inclArr.length > 0) {
            const inclSet = new Set(inclArr.map(formatGroupKey));
            getAllClusterEntries().forEach((c) => {
                if (!inclSet.has(c.key)) excluded.add(c.key);
            });
        }
        return excluded;
    }

    async function onGlobalFiltersChanged() {
        renderQuickClusterBar();
        renderActiveFilterChips();
        const selCol = document.getElementById("ca-filter-col-select")?.value;
        if (selCol) {
            renderFilterValueCheckboxes(selCol, false);
        }
        renderMetaStrip();
        await refreshPivotTable();
        renderAllCustomCharts();
    }

    async function toggleGlobalCluster(clusterKey) {
        const key = formatGroupKey(clusterKey);
        const excluded = getGloballyExcludedClusterSet();
        if (excluded.has(key)) {
            excluded.delete(key);
        } else {
            excluded.add(key);
        }
        delete state.filters["cluster_label"];
        if (excluded.size === 0) {
            delete state.excludeFilters["cluster_label"];
        } else {
            state.excludeFilters["cluster_label"] = Array.from(excluded).sort(naturalCompare);
        }
        await onGlobalFiltersChanged();
    }

    async function resetGlobalClusterFilter() {
        delete state.filters["cluster_label"];
        delete state.excludeFilters["cluster_label"];
        await onGlobalFiltersChanged();
    }

    function escapeLatex(str) {
        return String(str === null || str === undefined ? "" : str)
            .replace(/\\/g, "\\textbackslash{}")
            .replace(/&/g, "\\&")
            .replace(/%/g, "\\%")
            .replace(/\$/g, "\\$")
            .replace(/#/g, "\\#")
            .replace(/_/g, "\\_")
            .replace(/\{/g, "\\{")
            .replace(/\}/g, "\\}")
            .replace(/~/g, "\\textasciitilde{}")
            .replace(/\^/g, "\\textasciicircum{}");
    }

    function escapeCsvCell(val) {
        const s = val === null || val === undefined ? "" : String(val);
        if (/[",\r\n]/.test(s)) {
            return `"${s.replace(/"/g, '""')}"`;
        }
        return s;
    }

    function formatTimestamp(ts) {
        if (!ts) return "";
        try {
            const d = new Date(ts);
            if (Number.isNaN(d.getTime())) return String(ts);
            return d.toLocaleString(undefined, {
                year: "numeric",
                month: "short",
                day: "2-digit",
                hour: "2-digit",
                minute: "2-digit"
            });
        } catch (_) {
            return String(ts);
        }
    }

    function hexToRgb(hex) {
        const h = hex.replace("#", "");
        return [
            parseInt(h.slice(0, 2), 16),
            parseInt(h.slice(2, 4), 16),
            parseInt(h.slice(4, 6), 16)
        ];
    }

    function interpolateColor(hexA, hexB, t) {
        const clamped = Math.max(0, Math.min(1, t));
        const a = hexToRgb(hexA);
        const b = hexToRgb(hexB);
        const r = Math.round(a[0] + (b[0] - a[0]) * clamped);
        const g = Math.round(a[1] + (b[1] - a[1]) * clamped);
        const bl = Math.round(a[2] + (b[2] - a[2]) * clamped);
        return `rgb(${r}, ${g}, ${bl})`;
    }

    function isLightRgb(rgbStr) {
        const m = rgbStr.match(/(\d+)\s*,\s*(\d+)\s*,\s*(\d+)/);
        if (!m) return false;
        const lum = (0.299 * Number(m[1]) + 0.587 * Number(m[2]) + 0.114 * Number(m[3])) / 255;
        return lum > 0.56;
    }

    /* ------------------------------------------------------------------------
     * Data Loading & Initialization
     * ------------------------------------------------------------------------ */

    async function loadClusteringRuns() {
        const select = document.getElementById("ca-run-select");
        const projectId = SignalML.getProjectId();
        select.innerHTML = `<option value="">Loading runs...</option>`;

        try {
            let runs;
            try {
                runs = await SignalML.api(`/api/analysis/clusterings/${encodeURIComponent(projectId)}`);
            } catch (_) {
                runs = await SignalML.api(`/api/clustering/list/${encodeURIComponent(projectId)}`);
            }
            state.runs = Array.isArray(runs) ? runs : [];

            if (state.runs.length === 0) {
                select.innerHTML = `<option value="">No clustering runs available</option>`;
                document.getElementById("ca-empty-state").style.display = "block";
                document.getElementById("ca-workspace").style.display = "none";
                const rfLink = document.getElementById("ca-research-flow-link");
                if (rfLink) rfLink.href = "/research-flow";
                return;
            }

            document.getElementById("ca-empty-state").style.display = "none";
            document.getElementById("ca-workspace").style.display = "block";

            select.innerHTML = state.runs
                .map((r) => {
                    const algo = String(r.algorithm || "clustering").toUpperCase();
                    const rk = String(r.run_kind || "standard").toLowerCase();
                    let kindTag = "";
                    if (rk === "subcluster") {
                        const pref = r.label_prefix || (Array.isArray(r.parent_clusters) ? r.parent_clusters.join("+") : "");
                        const depthStr = r.hierarchy_depth ? ` L${r.hierarchy_depth}` : "";
                        kindTag = ` [Sub: C${pref}${depthStr}]`;
                    } else if (rk === "merged") {
                        const depthStr = r.hierarchy_depth ? ` L${r.hierarchy_depth}` : "";
                        kindTag = ` [Merged${depthStr}]`;
                    }
                    const ds = r.source_name || r.dataset_name || (r.source_id ? String(r.source_id).slice(0, 8) : "Dataset");
                    const nStr = r.num_samples !== null && r.num_samples !== undefined
                        ? ` (${Number(r.num_samples).toLocaleString("en-US")} samples)`
                        : "";
                    const ts = r.created_at ? ` · ${formatTimestamp(r.created_at)}` : "";
                    return `<option value="${SignalML.escapeHtml(r.id)}">${SignalML.escapeHtml(`${algo}${kindTag} — ${ds}${nStr}${ts}`)}</option>`;
                })
                .join("");

            const urlParams = new URLSearchParams(window.location.search);
            const requestedId = urlParams.get("clustering_id");
            const chosen = state.runs.find((r) => r.id === requestedId) || state.runs[0];
            select.value = chosen.id;
            await selectClusteringRun(chosen.id);
        } catch (err) {
            SignalML.toast(`Failed to load clustering runs: ${err.message}`, "error");
            select.innerHTML = `<option value="">Error loading runs</option>`;
        }
    }

    async function selectClusteringRun(clusteringId) {
        if (!clusteringId) return;
        state.currentRunId = clusteringId;
        const rfLink = document.getElementById("ca-research-flow-link");
        if (rfLink) {
            rfLink.href = `/research-flow?entity_type=clustering&entity_id=${encodeURIComponent(clusteringId)}`;
        }
        state.filters = {};
        state.excludeFilters = {};
        state.distinctValuesCache = {};
        state.filterSearchQuery = "";
        state.rowCols = ["cluster_label"];
        state.colCol = "";
        state.agg = "count";
        state.valueCol = "";
        state.sortRules = [];

        try {
            const [schemaRes, rowsRes] = await Promise.all([
                SignalML.api(`/api/analysis/clustering/${encodeURIComponent(clusteringId)}/schema`),
                SignalML.api(`/api/analysis/clustering/${encodeURIComponent(clusteringId)}/rows`)
            ]);

            state.schema = schemaRes;
            state.rows = Array.isArray(rowsRes.rows) ? rowsRes.rows : [];
            state.colMap = {};
            (schemaRes.columns || []).forEach((c) => {
                state.colMap[c.name] = c;
            });
            if (Array.isArray(schemaRes.default_row_cols) && schemaRes.default_row_cols.length > 0) {
                state.rowCols = schemaRes.default_row_cols.slice();
            }

            renderMetaStrip();
            renderQuickClusterBar();
            populatePivotControls();
            renderActiveFilterChips();
            await refreshPivotTable();
            initDefaultCustomCharts();
        } catch (err) {
            SignalML.toast(`Failed to load clustering analysis data: ${err.message}`, "error");
        }
    }

    function renderMetaStrip() {
        const el = document.getElementById("ca-meta-strip");
        if (!el || !state.schema) return;
        const s = state.schema;
        const algo = String(s.algorithm || "—").toUpperCase();
        const dsName = s.dataset_name || "(Unknown Dataset)";
        const projMethod = String(s.reduction_method || "pca").toUpperCase();
        const totalN = Number(s.num_samples || 0);
        const filteredN = getFilteredRows().length;
        const metrics = s.metrics && typeof s.metrics === "object" ? s.metrics : {};
        const formatOptional = (val, compact = false) => {
            if (val === null || val === undefined || val === "") return null;
            const n = Number(val);
            if (!Number.isFinite(n)) return null;
            if (compact) {
                if (Math.abs(n) >= 1000) return n.toLocaleString("en-US", { maximumFractionDigits: 1 });
                if (Math.abs(n) >= 100) return n.toFixed(2);
            }
            return n.toFixed(4);
        };
        const sil = formatOptional(metrics.silhouette_score);
        const dbcv = formatOptional(metrics.dbcv_score);
        const dbIdx = formatOptional(metrics.davies_bouldin_index, true);
        const chScore = formatOptional(metrics.calinski_harabasz_score, true);

        let html = `
            <span class="badge badge-accent">${SignalML.escapeHtml(algo)}</span>
            <span class="badge">${SignalML.escapeHtml(dsName)}</span>
            <span class="badge mono">${filteredN === totalN ? `${totalN.toLocaleString("en-US")} samples` : `${filteredN.toLocaleString("en-US")} / ${totalN.toLocaleString("en-US")} filtered`}</span>
            <span class="badge">Projection: ${SignalML.escapeHtml(projMethod)}</span>
            <span class="badge">${(s.columns || []).length} aligned columns</span>
        `;
        if (s.run_kind === "subcluster") {
            const pref = s.label_prefix || (Array.isArray(s.parent_clusters) ? s.parent_clusters.join("+") : "");
            html += `<span class="badge badge-accent">Sub-cluster: C${SignalML.escapeHtml(pref)} · Depth ${Number(s.hierarchy_depth || 1)}</span>`;
        } else if (s.run_kind === "merged") {
            html += `<span class="badge badge-success">Merged Hierarchy · Depth ${Number(s.hierarchy_depth || 1)}</span>`;
        }
        if (s.parent_clustering_id && state.runs.some((r) => r.id === s.parent_clustering_id)) {
            html += `<button type="button" class="btn btn-ghost btn-xs" id="ca-jump-parent-btn" data-parent-id="${SignalML.escapeHtml(s.parent_clustering_id)}">&larr; Parent Run</button>`;
        }
        if (sil !== null) {
            html += `<span class="badge" title="Silhouette score (-1 to 1, higher is better)">Silhouette: <span class="mono">${sil}</span></span>`;
        }
        if (dbcv !== null) {
            html += `<span class="badge" title="DBCV (-1 to 1, higher is better)">DBCV: <span class="mono">${dbcv}</span></span>`;
        }
        if (dbIdx !== null) {
            html += `<span class="badge" title="Davies-Bouldin index (lower is better)">DB: <span class="mono">${dbIdx}</span></span>`;
        }
        if (chScore !== null) {
            html += `<span class="badge" title="Calinski-Harabasz score (higher is better)">CH: <span class="mono">${chScore}</span></span>`;
        }
        el.innerHTML = html;
        const jumpBtn = document.getElementById("ca-jump-parent-btn");
        if (jumpBtn) {
            jumpBtn.addEventListener("click", async () => {
                const pid = jumpBtn.getAttribute("data-parent-id");
                const sel = document.getElementById("ca-run-select");
                if (sel && pid) {
                    sel.value = pid;
                    await selectClusteringRun(pid);
                }
            });
        }
    }

    function buildQuickClusterPillsHtml(compact = false) {
        const clusters = getAllClusterEntries();
        if (clusters.length === 0) return "";
        const excluded = getGloballyExcludedClusterSet();
        const sizeCls = compact ? " ca-cluster-pill-sm" : "";
        const pills = clusters.map((c) => {
            const isExcl = excluded.has(c.key);
            return `
                <button type="button" class="ca-cluster-pill${sizeCls}${isExcl ? " is-excluded" : ""}" data-quick-cluster="${SignalML.escapeHtml(c.key)}" aria-pressed="${isExcl ? "false" : "true"}" title="${isExcl ? "Click to show" : "Click to hide"} ${SignalML.escapeHtml(c.label)}">
                    <span class="ca-cluster-dot" style="background:${c.color};"></span>
                    <span class="ca-cluster-pill-label">${SignalML.escapeHtml(c.label)}</span>
                    <span class="ca-cluster-count">${c.count.toLocaleString("en-US")}</span>
                </button>
            `;
        }).join("");
        const showAllBtn = excluded.size > 0
            ? `<button type="button" class="btn btn-ghost btn-xs" data-quick-cluster-all="1" title="Show all clusters">All</button>`
            : `<button type="button" class="btn btn-ghost btn-xs" data-quick-cluster-all="1" disabled style="opacity:0.45;" title="All clusters visible">All</button>`;
        return `${pills}${showAllBtn}`;
    }

    function renderQuickClusterBar() {
        const bar = document.getElementById("ca-quick-cluster-bar");
        if (!bar) return;
        const clusters = getAllClusterEntries();
        if (clusters.length === 0) {
            bar.style.display = "none";
            bar.innerHTML = "";
            return;
        }
        const excluded = getGloballyExcludedClusterSet();
        const visibleCount = clusters.length - excluded.size;
        bar.style.display = "flex";
        bar.innerHTML = `
            <span class="text-xs text-muted fw-500" style="margin-right: 2px;">Quick Cluster Filter (${visibleCount}/${clusters.length}):</span>
            ${buildQuickClusterPillsHtml(false)}
        `;
    }

    /* ------------------------------------------------------------------------
     * Pivot Controls & Column Selectors
     * ------------------------------------------------------------------------ */

    function getGroupableColumns() {
        if (!state.schema) return [];
        return (state.schema.columns || []).filter((c) => c.kind !== "id");
    }

    function getFilterableColumns() {
        if (!state.schema) return [];
        return (state.schema.columns || []).slice();
    }

    function getNumericColumns() {
        if (!state.schema) return [];
        return (state.schema.columns || []).filter((c) => c.kind === "numeric");
    }

    function buildGroupedColumnOptions(columns, includeBlankLabel = null, selectedVal = "") {
        if (typeof SignalML !== "undefined" && SignalML && SignalML.ColumnFilter && typeof SignalML.ColumnFilter.buildGroupedColumnOptions === "function") {
            return SignalML.ColumnFilter.buildGroupedColumnOptions(
                columns,
                selectedVal,
                typeof SignalML.escapeHtml === "function" ? SignalML.escapeHtml.bind(SignalML) : null,
                includeBlankLabel
            );
        }
        const groupLabels = {
            clustering: "Clustering Results",
            id: "Identifiers",
            identifier: "Identifiers",
            export_only: "Export-Only / Split Metadata",
            metadata: "Dataset Columns",
            tabular: "Tabular Features",
            signal_stats: "Signal Summary Stats",
            raw_signal_stats: "Raw Signal Summary Stats",
            projection: "Projection Coordinates"
        };
        const groups = {};
        const groupOrder = ["clustering", "id", "identifier", "export_only", "metadata", "tabular", "signal_stats", "raw_signal_stats", "projection"];
        columns.forEach((c) => {
            const g = c.group || (c.kind === "id" ? "id" : "metadata");
            if (!groups[g]) groups[g] = [];
            groups[g].push(c);
        });
        Object.keys(groups).forEach((gKey) => {
            if (!groupOrder.includes(gKey)) groupOrder.push(gKey);
        });

        let html = "";
        if (includeBlankLabel !== null) {
            html += `<option value=""${selectedVal === "" ? " selected" : ""}>${SignalML.escapeHtml(includeBlankLabel)}</option>`;
        }
        groupOrder.forEach((gKey) => {
            const cols = groups[gKey];
            if (!cols || cols.length === 0) return;
            html += `<optgroup label="${SignalML.escapeHtml(groupLabels[gKey] || gKey)}">`;
            cols.forEach((c) => {
                const sel = c.name === selectedVal ? " selected" : "";
                html += `<option value="${SignalML.escapeHtml(c.name)}"${sel}>${SignalML.escapeHtml(c.label)}</option>`;
            });
            html += `</optgroup>`;
        });
        return html;
    }

    function populatePivotControls() {
        const groupable = getGroupableColumns();
        const filterable = getFilterableColumns();
        const numeric = getNumericColumns();

        // Pivot Column (Cross-Tab)
        const colSel = document.getElementById("ca-col-col-select");
        colSel.innerHTML = buildGroupedColumnOptions(groupable, "(None — Summary)", state.colCol);

        // Numeric Value Column
        const valSel = document.getElementById("ca-value-col-select");
        if (numeric.length > 0) {
            if (!state.valueCol || !numeric.some((c) => c.name === state.valueCol)) {
                const pref = numeric.find((c) => c.name === "sig_rms") || numeric.find((c) => c.name === "confidence") || numeric[0];
                state.valueCol = pref ? pref.name : "";
            }
            valSel.innerHTML = buildGroupedColumnOptions(numeric, null, state.valueCol);
        } else {
            valSel.innerHTML = `<option value="">No numeric columns</option>`;
            state.valueCol = "";
        }

        // Agg selector
        document.getElementById("ca-agg-select").value = state.agg;
        syncValueColEnabled();

        // Filter column selector (all columns including sample_id)
        const filterColSel = document.getElementById("ca-filter-col-select");
        const prevFilterCol = filterColSel.value;
        const chosenFilterCol = filterable.some((c) => c.name === prevFilterCol)
            ? prevFilterCol
            : (filterable[0] ? filterable[0].name : "");
        filterColSel.innerHTML = buildGroupedColumnOptions(filterable, null, chosenFilterCol);
        const searchInput = document.getElementById("ca-filter-search-input");
        if (searchInput) searchInput.value = "";
        state.filterSearchQuery = "";
        if (chosenFilterCol) {
            renderFilterValueCheckboxes(chosenFilterCol, false);
        }

        renderRowColChips();
    }

    function syncValueColEnabled() {
        const valSel = document.getElementById("ca-value-col-select");
        const needsVal = NUMERIC_AGGS.has(state.agg);
        valSel.disabled = !needsVal;
        valSel.style.opacity = needsVal ? "1" : "0.55";
    }

    function renderRowColChips() {
        const container = document.getElementById("ca-row-cols-chips");
        const addSel = document.getElementById("ca-add-row-col-select");
        const groupable = getGroupableColumns();

        container.innerHTML = state.rowCols
            .map((col, idx) => {
                const label = getColLabel(col);
                const canLeft = idx > 0;
                const canRight = idx < state.rowCols.length - 1;
                const canRemove = state.rowCols.length > 1;
                return `
                    <span class="ca-chip" data-col="${SignalML.escapeHtml(col)}">
                        <span>${SignalML.escapeHtml(label)}</span>
                        ${canLeft ? `<button type="button" class="ca-chip-btn" data-action="move-left" data-idx="${idx}" title="Move left">&larr;</button>` : ""}
                        ${canRight ? `<button type="button" class="ca-chip-btn" data-action="move-right" data-idx="${idx}" title="Move right">&rarr;</button>` : ""}
                        ${canRemove ? `<button type="button" class="ca-chip-btn" data-action="remove" data-idx="${idx}" title="Remove">&times;</button>` : ""}
                    </span>
                `;
            })
            .join("");

        const availableToAdd = groupable.filter((c) => !state.rowCols.includes(c.name));
        addSel.innerHTML = buildGroupedColumnOptions(availableToAdd, "+ Add Row Group...", "");
        addSel.disabled = availableToAdd.length === 0;
    }

    /* ------------------------------------------------------------------------
     * Column Value Filter Controls
     * ------------------------------------------------------------------------ */

    function getMatchingFilterValues(colName) {
        const distinct = getColumnDistinctValues(colName);
        if (typeof SignalML !== "undefined" && SignalML && SignalML.ColumnFilter && typeof SignalML.ColumnFilter.getMatchingValues === "function") {
            return SignalML.ColumnFilter.getMatchingValues(
                distinct,
                state.filterSearchQuery,
                (val) => displayCategoryValue(colName, val)
            );
        }
        const q = (state.filterSearchQuery || "").trim().toLowerCase();
        if (!q) return { all: distinct, matched: distinct };
        const matched = distinct.filter((val) => {
            const rawLower = String(val).toLowerCase();
            const dispLower = displayCategoryValue(colName, val).toLowerCase();
            return rawLower.includes(q) || dispLower.includes(q);
        });
        return { all: distinct, matched };
    }

    function updateFilterSearchHint(distinct, matched, maxRendered) {
        const hintEl = document.getElementById("ca-filter-search-hint");
        if (!hintEl) return;
        const q = (state.filterSearchQuery || "").trim();
        if (q || matched.length > maxRendered || state.filterDraftSelected.size < distinct.length) {
            const parts = [];
            if (matched.length > maxRendered) {
                parts.push(`Showing first ${maxRendered} of ${matched.length.toLocaleString("en-US")} matching values`);
            } else {
                parts.push(`Showing ${matched.length.toLocaleString("en-US")} of ${distinct.length.toLocaleString("en-US")} values`);
            }
            if (q) parts.push(`matching "${q}"`);
            parts.push(`(${state.filterDraftSelected.size.toLocaleString("en-US")} / ${distinct.length.toLocaleString("en-US")} selected)`);
            hintEl.textContent = parts.join(" · ");
            hintEl.style.display = "block";
        } else {
            hintEl.style.display = "none";
        }
    }

    function renderFilterValueCheckboxes(colName, keepDraft = false) {
        const list = document.getElementById("ca-filter-values-list");
        const hintEl = document.getElementById("ca-filter-search-hint");
        const colInfo = state.colMap[colName];
        if (!colInfo) {
            list.innerHTML = `<span class="text-xs text-muted">No values available</span>`;
            if (hintEl) hintEl.style.display = "none";
            return;
        }
        const { all: distinct, matched } = getMatchingFilterValues(colName);

        if (!keepDraft) {
            const existingIncl = state.filters[colName];
            const existingExcl = state.excludeFilters[colName];
            if (Array.isArray(existingIncl) && existingIncl.length > 0) {
                state.filterDraftSelected = new Set(existingIncl.map(formatGroupKey));
            } else if (Array.isArray(existingExcl) && existingExcl.length > 0) {
                const exclSet = new Set(existingExcl.map(formatGroupKey));
                state.filterDraftSelected = new Set(distinct.filter((v) => !exclSet.has(v)));
            } else {
                state.filterDraftSelected = new Set(distinct);
            }
        }

        if (distinct.length === 0) {
            list.innerHTML = `<span class="text-xs text-muted">No values in column</span>`;
            if (hintEl) hintEl.style.display = "none";
            return;
        }

        const MAX_RENDERED = 200;
        const visible = matched.slice(0, MAX_RENDERED);
        const q = (state.filterSearchQuery || "").trim();
        updateFilterSearchHint(distinct, matched, MAX_RENDERED);

        if (visible.length === 0) {
            list.innerHTML = `<span class="text-xs text-muted">No values match "${SignalML.escapeHtml(q)}"</span>`;
            return;
        }

        list.innerHTML = visible
            .map((val) => {
                const checked = state.filterDraftSelected.has(val);
                const disp = displayCategoryValue(colName, val);
                return `
                    <button type="button" class="ca-val-toggle${checked ? " selected" : ""}" data-val="${SignalML.escapeHtml(val)}">
                        <span>${SignalML.escapeHtml(disp)}</span>
                    </button>
                `;
            })
            .join("");

        list.querySelectorAll(".ca-val-toggle").forEach((btn) => {
            btn.addEventListener("click", () => {
                const v = btn.getAttribute("data-val");
                if (state.filterDraftSelected.has(v)) {
                    state.filterDraftSelected.delete(v);
                    btn.classList.remove("selected");
                } else {
                    state.filterDraftSelected.add(v);
                    btn.classList.add("selected");
                }
                updateFilterSearchHint(distinct, matched, MAX_RENDERED);
            });
        });
    }

    function getActiveFilterEntries() {
        const includes = Object.entries(state.filters)
            .filter(([, v]) => Array.isArray(v) && v.length > 0)
            .map(([col, vals]) => ({ type: "include", col, vals }));
        const excludes = Object.entries(state.excludeFilters)
            .filter(([, v]) => Array.isArray(v) && v.length > 0)
            .map(([col, vals]) => ({ type: "exclude", col, vals }));
        return [...includes, ...excludes];
    }

    function renderActiveFilterChips() {
        const bar = document.getElementById("ca-active-filters-bar");
        const chipsEl = document.getElementById("ca-active-filters-chips");
        const badge = document.getElementById("ca-filter-count-badge");
        const entries = getActiveFilterEntries();

        if (entries.length === 0) {
            bar.style.display = "none";
            badge.style.display = "none";
            chipsEl.innerHTML = "";
            return;
        }

        badge.textContent = String(entries.length);
        badge.style.display = "inline-flex";
        bar.style.display = "flex";

        chipsEl.innerHTML = entries
            .map(({ type, col, vals }) => {
                const preview = vals.slice(0, 3).map((v) => displayCategoryValue(col, v)).join(", ");
                const more = vals.length > 3 ? ` +${vals.length - 3}` : "";
                const prefix = type === "exclude" ? "Exclude " : "";
                const cls = type === "exclude" ? "ca-chip ca-chip-exclude" : "ca-chip ca-chip-filter";
                return `
                    <span class="${cls}">
                        <span><strong>${SignalML.escapeHtml(prefix + getColLabel(col))}</strong>: ${SignalML.escapeHtml(preview + more)}</span>
                        <button type="button" class="ca-chip-btn" data-filter-type="${type}" data-remove-filter="${SignalML.escapeHtml(col)}" title="Remove filter">&times;</button>
                    </span>
                `;
            })
            .join("");

        chipsEl.querySelectorAll("[data-remove-filter]").forEach((btn) => {
            btn.addEventListener("click", async () => {
                const col = btn.getAttribute("data-remove-filter");
                const fType = btn.getAttribute("data-filter-type");
                if (fType === "exclude") {
                    delete state.excludeFilters[col];
                } else {
                    delete state.filters[col];
                }
                await onGlobalFiltersChanged();
            });
        });
    }

    /* ------------------------------------------------------------------------
     * Pivot Table Computation & Rendering
     * ------------------------------------------------------------------------ */

    async function refreshPivotTable() {
        if (!state.currentRunId) return;

        const hasFilters = Object.keys(state.filters).length > 0;
        const hasExcludeFilters = Object.keys(state.excludeFilters).length > 0;

        const payload = {
            row_cols: state.rowCols,
            col_col: state.colCol || null,
            value_col: NUMERIC_AGGS.has(state.agg) ? (state.valueCol || null) : null,
            agg: state.agg,
            filters: hasFilters ? state.filters : null,
            exclude_filters: hasExcludeFilters ? state.excludeFilters : null
        };

        try {
            const pivot = await SignalML.api(
                `/api/analysis/clustering/${encodeURIComponent(state.currentRunId)}/pivot`,
                {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(payload)
                }
            );
            state.pivotData = pivot;
            pruneInvalidSortRules(pivot);
            renderPivotTable();
            renderPivotSummaryChart();
        } catch (err) {
            SignalML.toast(`Pivot error: ${err.message}`, "error");
        }
    }

    function getPivotColumnDescriptors(pivot) {
        if (!pivot) return [];
        const rowCols = pivot.row_cols || ["cluster_label"];
        const agg = pivot.agg || "count";
        const isCrosstab = Boolean(pivot.is_crosstab);
        const columns = [];

        rowCols.forEach((rc) => {
            columns.push({ id: `row:${rc}`, label: getColLabel(rc), numeric: false, rowColName: rc });
        });

        if (!isCrosstab) {
            const isDefaultSummary = agg === "count" || agg === "pct_total" || agg === "pct_row" || agg === "pct_col";
            if (isDefaultSummary) {
                columns.push({ id: "count", label: "Count (n)", numeric: true });
                columns.push({ id: "pct_total", label: "% of Total", numeric: true });
                columns.push({ id: "mean_confidence", label: "Mean Confidence", numeric: true });
                columns.push({ id: "mean_uncertainty", label: "Mean Uncertainty", numeric: true });
            } else {
                const metricTitle = `${agg.toUpperCase()}(${getColLabel(pivot.value_col)})`;
                columns.push({ id: "count", label: "Count (n)", numeric: true });
                columns.push({ id: "pct_total", label: "% of Total", numeric: true });
                columns.push({ id: "value", label: metricTitle, numeric: true });
                columns.push({ id: "value_std", label: "Std (ddof=1)", numeric: true });
                columns.push({ id: "n_valid", label: "Valid n", numeric: true });
            }
        } else {
            const colKeys = pivot.col_keys || [];
            colKeys.forEach((ck) => {
                columns.push({
                    id: `cell:${ck}`,
                    label: displayCategoryValue(pivot.col_col, ck),
                    numeric: true,
                    colKey: ck
                });
            });
            columns.push({
                id: "row_total",
                label: agg === "count" ? "Row Total" : (PCT_AGGS.has(agg) ? "Row Total" : `Row ${agg.toUpperCase()}`),
                numeric: true,
                isRowTotal: true
            });
        }
        return columns;
    }

    function pruneInvalidSortRules(pivot) {
        if (!Array.isArray(state.sortRules) || state.sortRules.length === 0) return;
        const validIds = new Set(getPivotColumnDescriptors(pivot).map((c) => c.id));
        state.sortRules = state.sortRules.filter((r) => validIds.has(r.col));
    }

    function toggleSortColumn(colId) {
        if (!colId) return;
        const idx = state.sortRules.findIndex((r) => r.col === colId);
        if (idx === -1) {
            state.sortRules.push({
                col: colId,
                dir: colId.startsWith("row:") ? "asc" : "desc",
                toggled: false
            });
        } else {
            const rule = state.sortRules[idx];
            if (!rule.toggled) {
                rule.dir = rule.dir === "asc" ? "desc" : "asc";
                rule.toggled = true;
            } else {
                state.sortRules.splice(idx, 1);
            }
        }
        renderPivotTable();
        renderPivotSummaryChart();
    }

    function extractPivotCellValue(row, colId) {
        if (colId.startsWith("cell:")) {
            const ck = colId.slice(5);
            return row.cells ? row.cells[ck] : null;
        }
        if (colId === "row_total") return row.row_total;
        if (colId === "count") return row.count;
        if (colId === "pct_total") return row.pct_total;
        if (colId === "mean_confidence") return row.mean_confidence;
        if (colId === "mean_uncertainty") return row.mean_uncertainty;
        if (colId === "value") return row.value;
        if (colId === "value_std") return row.value_stats ? row.value_stats.std : null;
        if (colId === "n_valid") return row.n_valid;
        return null;
    }

    function getSortedPivotRows(pivot) {
        const rows = (pivot.rows || []).slice();
        if (!Array.isArray(state.sortRules) || state.sortRules.length === 0) return rows;

        rows.sort((a, b) => {
            for (let i = 0; i < state.sortRules.length; i++) {
                const rule = state.sortRules[i];
                const sc = rule.col;
                const dir = rule.dir === "desc" ? -1 : 1;

                if (sc.startsWith("row:")) {
                    const rc = sc.slice(4);
                    const cmp = naturalCompare(a.row_keys[rc], b.row_keys[rc]);
                    if (cmp !== 0) return cmp * dir;
                    continue;
                }

                const va = extractPivotCellValue(a, sc);
                const vb = extractPivotCellValue(b, sc);
                const na = toFiniteNumber(va);
                const nb = toFiniteNumber(vb);
                if (na === null && nb === null) continue;
                if (na === null) return 1; // nulls always last
                if (nb === null) return -1;
                if (na !== nb) return (na - nb) * dir;
            }
            return 0;
        });
        return rows;
    }

    function buildSortChipsHtml(columns) {
        if (!Array.isArray(state.sortRules) || state.sortRules.length === 0) return "";
        const labelMap = new Map(columns.map((c) => [c.id, c.label]));
        const chips = state.sortRules.map((rule, idx) => {
            const label = labelMap.get(rule.col) || rule.col;
            const arrow = rule.dir === "asc" ? "▲" : "▼";
            const canLeft = idx > 0;
            const canRight = idx < state.sortRules.length - 1;
            return `
                <span class="ca-chip ca-chip-sort" data-sort-idx="${idx}">
                    <span><strong>${idx + 1}.</strong> ${SignalML.escapeHtml(label)}</span>
                    <button type="button" class="ca-chip-btn" data-sort-action="toggle-dir" data-sort-idx="${idx}" title="Toggle sort direction (${rule.dir === "asc" ? "Ascending" : "Descending"})">${arrow}</button>
                    ${canLeft ? `<button type="button" class="ca-chip-btn" data-sort-action="move-left" data-sort-idx="${idx}" title="Higher priority">&larr;</button>` : ""}
                    ${canRight ? `<button type="button" class="ca-chip-btn" data-sort-action="move-right" data-sort-idx="${idx}" title="Lower priority">&rarr;</button>` : ""}
                    <button type="button" class="ca-chip-btn" data-sort-action="remove" data-sort-idx="${idx}" title="Remove sort level">&times;</button>
                </span>
            `;
        }).join("");
        return `${chips}<button type="button" class="btn btn-ghost btn-xs text-danger" data-sort-action="clear" title="Clear all sort levels">Clear Sort</button>`;
    }

    function handleSortActionClick(e) {
        const btn = e.target.closest("[data-sort-action]");
        if (!btn) return false;
        const action = btn.getAttribute("data-sort-action");
        if (action === "clear") {
            state.sortRules = [];
            renderPivotTable();
            renderPivotSummaryChart();
            return true;
        }
        const idx = Number(btn.getAttribute("data-sort-idx"));
        if (!Number.isInteger(idx) || idx < 0 || idx >= state.sortRules.length) return false;
        if (action === "toggle-dir") {
            state.sortRules[idx].dir = state.sortRules[idx].dir === "asc" ? "desc" : "asc";
            state.sortRules[idx].toggled = true;
        } else if (action === "move-left" && idx > 0) {
            const tmp = state.sortRules[idx - 1];
            state.sortRules[idx - 1] = state.sortRules[idx];
            state.sortRules[idx] = tmp;
        } else if (action === "move-right" && idx < state.sortRules.length - 1) {
            const tmp = state.sortRules[idx + 1];
            state.sortRules[idx + 1] = state.sortRules[idx];
            state.sortRules[idx] = tmp;
        } else if (action === "remove") {
            state.sortRules.splice(idx, 1);
        } else {
            return false;
        }
        renderPivotTable();
        renderPivotSummaryChart();
        return true;
    }

    function renderPivotSortBar(columns) {
        const bar = document.getElementById("ca-pivot-sort-bar");
        if (!bar) return;
        if (!Array.isArray(state.sortRules) || state.sortRules.length === 0) {
            bar.style.display = "none";
            bar.innerHTML = "";
            return;
        }
        bar.style.display = "flex";
        bar.innerHTML = `
            <span class="text-xs text-muted fw-500">Sort Order:</span>
            ${buildSortChipsHtml(columns)}
        `;
    }

    function buildPivotTableMatrix() {
        const p = state.pivotData;
        if (!p) return null;

        const sortedRows = getSortedPivotRows(p);
        const rowCols = p.row_cols || ["cluster_label"];
        const agg = p.agg || "count";
        const isCrosstab = Boolean(p.is_crosstab);

        // Build column descriptors: { id, label, numeric, isRowTotal }
        const columns = [];
        rowCols.forEach((rc) => {
            columns.push({ id: `row:${rc}`, label: getColLabel(rc), numeric: false, rowColName: rc });
        });

        const bodyRows = [];
        const footCells = [];

        if (!isCrosstab) {
            const isDefaultSummary = agg === "count" || agg === "pct_total" || agg === "pct_row" || agg === "pct_col";
            if (isDefaultSummary) {
                columns.push({ id: "count", label: "Count (n)", numeric: true });
                columns.push({ id: "pct_total", label: "% of Total", numeric: true });
                columns.push({ id: "mean_confidence", label: "Mean Confidence", numeric: true });
                columns.push({ id: "mean_uncertainty", label: "Mean Uncertainty", numeric: true });

                sortedRows.forEach((r) => {
                    const cells = rowCols.map((rc) => ({
                        raw: r.row_keys[rc],
                        display: displayCategoryValue(rc, r.row_keys[rc]),
                        missing: r.row_keys[rc] === MISSING_LABEL
                    }));
                    cells.push({ raw: r.count, display: formatMetricValue(r.count, "count"), numeric: true });
                    cells.push({ raw: r.pct_total, display: formatMetricValue(r.pct_total, "pct_total"), numeric: true });
                    cells.push({ raw: r.mean_confidence, display: formatFixed4(r.mean_confidence), numeric: true });
                    cells.push({ raw: r.mean_uncertainty, display: formatFixed4(r.mean_uncertainty), numeric: true });
                    bodyRows.push(cells);
                });

                const gt = p.grand_total || {};
                rowCols.forEach((_, i) => footCells.push({ display: i === 0 ? "Grand Total" : "" }));
                footCells.push({ display: formatMetricValue(gt.count, "count"), numeric: true });
                footCells.push({ display: formatMetricValue(gt.pct_total, "pct_total"), numeric: true });
                footCells.push({ display: formatFixed4(gt.mean_confidence), numeric: true });
                footCells.push({ display: formatFixed4(gt.mean_uncertainty), numeric: true });
            } else {
                const metricTitle = `${agg.toUpperCase()}(${getColLabel(p.value_col)})`;
                columns.push({ id: "count", label: "Count (n)", numeric: true });
                columns.push({ id: "pct_total", label: "% of Total", numeric: true });
                columns.push({ id: "value", label: metricTitle, numeric: true });
                columns.push({ id: "value_std", label: `Std (ddof=1)`, numeric: true });
                columns.push({ id: "n_valid", label: "Valid n", numeric: true });

                sortedRows.forEach((r) => {
                    const cells = rowCols.map((rc) => ({
                        raw: r.row_keys[rc],
                        display: displayCategoryValue(rc, r.row_keys[rc]),
                        missing: r.row_keys[rc] === MISSING_LABEL
                    }));
                    const vStd = r.value_stats ? r.value_stats.std : null;
                    cells.push({ raw: r.count, display: formatMetricValue(r.count, "count"), numeric: true });
                    cells.push({ raw: r.pct_total, display: formatMetricValue(r.pct_total, "pct_total"), numeric: true });
                    cells.push({ raw: r.value, display: formatMetricValue(r.value, agg), numeric: true });
                    cells.push({ raw: vStd, display: formatMetricValue(vStd, "std"), numeric: true });
                    cells.push({ raw: r.n_valid, display: formatMetricValue(r.n_valid, "count"), numeric: true });
                    bodyRows.push(cells);
                });

                const gt = p.grand_total || {};
                const gtStd = gt.value_stats ? gt.value_stats.std : null;
                rowCols.forEach((_, i) => footCells.push({ display: i === 0 ? "Grand Total" : "" }));
                footCells.push({ display: formatMetricValue(gt.count, "count"), numeric: true });
                footCells.push({ display: formatMetricValue(gt.pct_total, "pct_total"), numeric: true });
                footCells.push({ display: formatMetricValue(gt.value, agg), numeric: true });
                footCells.push({ display: formatMetricValue(gtStd, "std"), numeric: true });
                footCells.push({ display: formatMetricValue(gt.n_valid, "count"), numeric: true });
            }
        } else {
            // 2D Cross-Tab Mode
            const colKeys = p.col_keys || [];
            colKeys.forEach((ck) => {
                columns.push({
                    id: `cell:${ck}`,
                    label: displayCategoryValue(p.col_col, ck),
                    numeric: true,
                    colKey: ck
                });
            });
            columns.push({
                id: "row_total",
                label: agg === "count" ? "Row Total" : (PCT_AGGS.has(agg) ? "Row Total" : `Row ${agg.toUpperCase()}`),
                numeric: true,
                isRowTotal: true
            });

            sortedRows.forEach((r) => {
                const cells = rowCols.map((rc) => ({
                    raw: r.row_keys[rc],
                    display: displayCategoryValue(rc, r.row_keys[rc]),
                    missing: r.row_keys[rc] === MISSING_LABEL
                }));
                colKeys.forEach((ck) => {
                    const v = r.cells ? r.cells[ck] : null;
                    cells.push({ raw: v, display: formatMetricValue(v, agg), numeric: true });
                });
                cells.push({
                    raw: r.row_total,
                    display: formatMetricValue(r.row_total, agg),
                    numeric: true,
                    isRowTotal: true
                });
                bodyRows.push(cells);
            });

            const colTotals = p.col_totals || {};
            const gt = p.grand_total || {};
            rowCols.forEach((_, i) => footCells.push({ display: i === 0 ? "Column Total" : "" }));
            colKeys.forEach((ck) => {
                footCells.push({ display: formatMetricValue(colTotals[ck], agg), numeric: true });
            });
            footCells.push({
                display: formatMetricValue(gt.value, agg),
                numeric: true,
                isRowTotal: true
            });
        }

        return { columns, bodyRows, footCells, pivot: p };
    }

    function renderPivotTable() {
        const thead = document.getElementById("ca-pivot-thead");
        const tbody = document.getElementById("ca-pivot-tbody");
        const tfoot = document.getElementById("ca-pivot-tfoot");
        const statusEl = document.getElementById("ca-pivot-status");

        const matrix = buildPivotTableMatrix();
        if (!matrix) return;

        const { columns, bodyRows, footCells, pivot } = matrix;

        const metricDesc = NUMERIC_AGGS.has(pivot.agg)
            ? `${pivot.agg.toUpperCase()}(${getColLabel(pivot.value_col)})`
            : pivot.agg.replace("_", " ").toUpperCase();
        statusEl.textContent = `${bodyRows.length} groups · ${Number(pivot.total_rows || 0).toLocaleString("en-US")} of ${Number(pivot.total_unfiltered_rows || 0).toLocaleString("en-US")} samples · Metric: ${metricDesc}`;

        // Render Active Sort Order Bar
        renderPivotSortBar(columns);

        // Render header
        thead.innerHTML = `<tr>${columns
            .map((col) => {
                const ruleIdx = state.sortRules.findIndex((r) => r.col === col.id);
                let indHtml;
                if (ruleIdx !== -1) {
                    const rule = state.sortRules[ruleIdx];
                    const arrow = rule.dir === "asc" ? "▲" : "▼";
                    indHtml = `<span class="ca-sort-ind is-active"><span class="ca-sort-priority">${ruleIdx + 1}</span>${arrow}</span>`;
                } else {
                    indHtml = `<span class="ca-sort-ind">⇅</span>`;
                }
                const cls = [
                    "ca-sortable",
                    col.numeric ? "num" : "",
                    col.isRowTotal ? "ca-row-total-col" : ""
                ].filter(Boolean).join(" ");
                return `<th class="${cls}" data-sort-col="${SignalML.escapeHtml(col.id)}">${SignalML.escapeHtml(col.label)}${indHtml}</th>`;
            })
            .join("")}</tr>`;

        thead.querySelectorAll("th.ca-sortable").forEach((th) => {
            th.addEventListener("click", () => {
                const colId = th.getAttribute("data-sort-col");
                toggleSortColumn(colId);
            });
        });

        // Render body
        if (bodyRows.length === 0) {
            tbody.innerHTML = `<tr><td colspan="${columns.length}" class="text-center text-muted" style="padding: 24px;">No samples match the current filters.</td></tr>`;
            tfoot.innerHTML = "";
            return;
        }

        tbody.innerHTML = bodyRows
            .map((rowCells) => `<tr>${rowCells
                .map((cell) => {
                    const cls = [
                        cell.numeric ? "num mono tabular" : "fw-500",
                        cell.isRowTotal ? "ca-row-total-col" : "",
                        cell.missing ? "ca-missing-cell" : ""
                    ].filter(Boolean).join(" ");
                    return `<td class="${cls}">${SignalML.escapeHtml(cell.display)}</td>`;
                })
                .join("")}</tr>`)
            .join("");

        tfoot.innerHTML = `<tr>${footCells
            .map((cell) => {
                const cls = [
                    cell.numeric ? "num mono tabular" : "",
                    cell.isRowTotal ? "ca-row-total-col" : ""
                ].filter(Boolean).join(" ");
                return `<td class="${cls}">${SignalML.escapeHtml(cell.display)}</td>`;
            })
            .join("")}</tr>`;
    }

    function exportPivotCsv() {
        const matrix = buildPivotTableMatrix();
        if (!matrix) return;
        const lines = [];
        lines.push(matrix.columns.map((c) => escapeCsvCell(c.label)).join(","));
        matrix.bodyRows.forEach((row) => {
            lines.push(row.map((cell) => escapeCsvCell(cell.display)).join(","));
        });
        if (matrix.footCells.length > 0) {
            lines.push(matrix.footCells.map((cell) => escapeCsvCell(cell.display)).join(","));
        }
        const blob = new Blob([lines.join("\n") + "\n"], { type: "text/csv;charset=utf-8;" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `pivot_${(state.currentRunId || "clustering").slice(0, 8)}_${state.agg}.csv`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
        SignalML.toast("Pivot table exported as CSV", "success");
    }

    async function copyPivotLatex() {
        const matrix = buildPivotTableMatrix();
        if (!matrix) return;
        const { columns, bodyRows, footCells, pivot } = matrix;
        const colSpec = columns.map((c) => (c.numeric ? "r" : "l")).join("");
        const caption = `Pivot table (${pivot.row_cols.map(getColLabel).join(" × ")}${pivot.col_col ? ` by ${getColLabel(pivot.col_col)}` : ""}, metric: ${pivot.agg}${pivot.value_col ? ` of ${getColLabel(pivot.value_col)}` : ""}, $N=${pivot.total_rows}$).`;

        const lines = [
            "\\begin{table}[htbp]",
            "  \\centering",
            `  \\caption{${escapeLatex(caption)}}`,
            `  \\begin{tabular}{${colSpec}}`,
            "    \\toprule",
            "    " + columns.map((c) => `\\textbf{${escapeLatex(c.label)}}`).join(" & ") + " \\\\",
            "    \\midrule"
        ];
        bodyRows.forEach((row) => {
            lines.push("    " + row.map((cell) => escapeLatex(cell.display)).join(" & ") + " \\\\");
        });
        if (footCells.length > 0) {
            lines.push("    \\midrule");
            lines.push("    " + footCells.map((cell) => `\\textbf{${escapeLatex(cell.display)}}`).join(" & ") + " \\\\");
        }
        lines.push("    \\bottomrule");
        lines.push("  \\end{tabular}");
        lines.push("\\end{table}");

        const latexText = lines.join("\n");
        try {
            if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
                await navigator.clipboard.writeText(latexText);
            } else {
                const ta = document.createElement("textarea");
                ta.value = latexText;
                ta.style.position = "fixed";
                ta.style.left = "-9999px";
                document.body.appendChild(ta);
                ta.select();
                document.execCommand("copy");
                ta.remove();
            }
            SignalML.toast("LaTeX table (booktabs) copied to clipboard", "success");
        } catch (err) {
            SignalML.toast(`Clipboard copy failed: ${err.message}`, "error");
        }
    }

    /* ------------------------------------------------------------------------
     * Live Pivot Summary Chart (Synced with Pivot Table)
     * ------------------------------------------------------------------------ */

    function renderPivotChartControls() {
        const box = document.getElementById("ca-pivot-chart-controls");
        if (!box || !state.pivotData) return;

        const columns = getPivotColumnDescriptors(state.pivotData);
        const sortedIds = new Set(state.sortRules.map((r) => r.col));
        const availableSortCols = columns.filter((c) => !sortedIds.has(c.id));
        const sortChipsHtml = buildSortChipsHtml(columns);

        const sortOptionsHtml = [
            `<option value="">+ Add Sort Column...</option>`,
            ...availableSortCols.map(
                (c) => `<option value="${SignalML.escapeHtml(c.id)}">${SignalML.escapeHtml(c.label)}</option>`
            )
        ].join("");

        const clusters = getAllClusterEntries();
        const activeFilters = getActiveFilterEntries();
        const filterSummary = activeFilters.length > 0
            ? `<span class="badge badge-accent">${activeFilters.length} active filter${activeFilters.length === 1 ? "" : "s"}</span>`
            : `<span class="text-xs text-muted">No filters</span>`;

        const clusterRowHtml = clusters.length > 0
            ? `<span class="text-xs text-muted fw-500">Clusters:</span>${buildQuickClusterPillsHtml(true)}`
            : "";

        box.innerHTML = `
            <div class="ca-pivot-chart-ctrl-row">
                <span class="text-xs text-muted fw-500">Multi-Sort:</span>
                ${sortChipsHtml || `<span class="text-xs text-muted">Default order</span>`}
                <select id="ca-pivot-chart-add-sort" class="form-control form-control-sm" style="width: 190px;" aria-label="Add sort column"${availableSortCols.length === 0 ? " disabled" : ""}>
                    ${sortOptionsHtml}
                </select>
            </div>
            <div class="ca-pivot-chart-ctrl-row">
                ${clusterRowHtml}
                <span style="margin-left: auto; display: inline-flex; align-items: center; gap: 6px;">
                    ${filterSummary}
                    <button type="button" class="btn btn-secondary btn-xs" data-open-filter-panel="1" title="Open column &amp; sample filter panel">
                        Column / Sample Filters
                    </button>
                </span>
            </div>
        `;
    }

    function renderPivotSummaryChart() {
        const container = document.getElementById("ca-pivot-chart-container");
        if (!container || !state.pivotData) return;

        renderPivotChartControls();

        if (state.pivotChartInstance) {
            try { state.pivotChartInstance.destroy(); } catch (_) {}
            state.pivotChartInstance = null;
        }

        const p = state.pivotData;
        const sortedRows = getSortedPivotRows(p);
        const rowCols = p.row_cols || ["cluster_label"];
        const categories = sortedRows.map((r) =>
            rowCols.map((rc) => displayCategoryValue(rc, r.row_keys[rc])).join(" / ")
        );

        const mode = state.pivotChartMode || "grouped";
        const chartType = mode === "bar" ? "bar" : "column";
        let stacking = undefined;
        if (p.is_crosstab && (mode === "stacked" || mode === "percent")) {
            stacking = mode === "percent" ? "percent" : "normal";
        }

        const agg = p.agg || "count";
        const yAxisLabel = mode === "percent" && stacking === "percent"
            ? "Share (%)"
            : (NUMERIC_AGGS.has(agg)
                ? `${agg.toUpperCase()} (${getColLabel(p.value_col)})`
                : (PCT_AGGS.has(agg) ? "% of Samples" : "Sample Count (n)"));

        let series = [];
        if (p.is_crosstab) {
            const colKeys = p.col_keys || [];
            series = colKeys.map((ck, idx) => ({
                name: displayCategoryValue(p.col_col, ck),
                color: CHART_PALETTE[idx % CHART_PALETTE.length],
                data: sortedRows.map((r) => {
                    const v = r.cells ? r.cells[ck] : null;
                    return toFiniteNumber(v);
                })
            }));
        } else {
            const isDefaultCount = !NUMERIC_AGGS.has(agg);
            series = [
                {
                    name: isDefaultCount ? (agg === "count" ? "Sample Count" : "% of Total") : `${agg.toUpperCase()}(${getColLabel(p.value_col)})`,
                    colorByPoint: sortedRows.length <= 16,
                    data: sortedRows.map((r, idx) => ({
                        y: toFiniteNumber(isDefaultCount ? (agg === "count" ? r.count : r.pct_total) : r.value),
                        color: CHART_PALETTE[idx % CHART_PALETTE.length]
                    }))
                }
            ];
        }

        const chartTitle = `${rowCols.map(getColLabel).join(" × ")}${p.col_col ? ` by ${getColLabel(p.col_col)}` : ""} — ${yAxisLabel}`;

        state.pivotChartInstance = Highcharts.chart(container, {
            chart: {
                type: chartType,
                animation: false
            },
            title: {
                text: chartTitle,
                align: "left"
            },
            subtitle: {
                text: `N = ${Number(p.total_rows || 0).toLocaleString("en-US")} samples`,
                align: "left"
            },
            xAxis: {
                categories: categories,
                title: { text: rowCols.map(getColLabel).join(" / ") }
            },
            yAxis: {
                title: { text: yAxisLabel },
                allowDecimals: agg !== "count" || stacking === "percent"
            },
            legend: {
                enabled: p.is_crosstab
            },
            tooltip: {
                shared: Boolean(p.is_crosstab),
                pointFormatter: function () {
                    const valStr = stacking === "percent"
                        ? `${Number(this.percentage || 0).toFixed(2)}% (${formatMetricValue(this.y, agg)})`
                        : formatMetricValue(this.y, agg);
                    return `<span style="color:${this.color}">\u25CF</span> ${SignalML.escapeHtml(this.series.name)}: <b>${valStr}</b><br/>`;
                }
            },
            plotOptions: {
                column: { stacking: stacking, borderWidth: 0, borderRadius: 2 },
                bar: { stacking: stacking, borderWidth: 0, borderRadius: 2 }
            },
            series: series
        });
    }

    /* ------------------------------------------------------------------------
     * Dynamic Custom Chart Workspace (Unlimited Independent Chart Cards)
     * ------------------------------------------------------------------------ */

    function initDefaultCustomCharts() {
        // Destroy existing instances
        Object.values(state.customChartInstances).forEach((ch) => {
            try { ch.destroy(); } catch (_) {}
        });
        state.customChartInstances = {};
        state.customCharts = [];
        state.nextChartSeq = 1;

        const cols = state.schema ? state.schema.columns || [] : [];
        const hasCol = (n) => Boolean(state.colMap[n]);
        const primaryClusterCol = hasCol("cluster_path") ? "cluster_path" : "cluster_label";
        const skipClusterCols = new Set(["cluster_label", "cluster_path", "parent_cluster", "root_cluster", "ground_truth"]);
        const extraCat = cols.find((c) => c.kind === "categorical" && !skipClusterCols.has(c.name));
        const secondCat = extraCat ? extraCat.name : (hasCol("ground_truth") ? "ground_truth" : "");
        const defaultNum = hasCol("sig_rms") ? "sig_rms" : (hasCol("confidence") ? "confidence" : (getNumericColumns()[0]?.name || "__count__"));

        // Seed 2 rich, immediately useful starter charts
        addCustomChart({
            title: secondCat ? `Cluster Distribution by ${getColLabel(secondCat)}` : "Cluster Distribution (Donut)",
            chartType: secondCat ? "stacked_column" : "pie",
            xCol: primaryClusterCol,
            yCol: "__count__",
            yAgg: "mean",
            groupCols: secondCat ? [secondCat] : [],
            xLabel: "",
            yLabel: ""
        }, false);

        if (hasCol("proj_x") && hasCol("proj_y")) {
            addCustomChart({
                title: `${getColLabel("proj_x")} vs ${getColLabel("proj_y")} by Cluster`,
                chartType: "scatter",
                xCol: "proj_x",
                yCol: "proj_y",
                yAgg: "raw",
                groupCols: [primaryClusterCol],
                xLabel: "",
                yLabel: ""
            }, false);
        } else if (defaultNum !== "__count__") {
            addCustomChart({
                title: `${getColLabel(defaultNum)} (Mean ± SD) by Cluster`,
                chartType: "errorbar",
                xCol: primaryClusterCol,
                yCol: defaultNum,
                yAgg: "mean",
                groupCols: [],
                xLabel: "",
                yLabel: ""
            }, false);
        }

        renderCustomChartsWorkspace();
    }

    function addCustomChart(overrides = {}, shouldRender = true) {
        const id = `ca-chart-${state.nextChartSeq++}`;
        const cols = getGroupableColumns();
        const numCols = getNumericColumns();
        const defaultX = state.colMap["cluster_path"]
            ? "cluster_path"
            : (state.colMap["cluster_label"] ? "cluster_label" : (cols[0]?.name || "cluster_label"));
        const defaultY = overrides.yCol !== undefined ? overrides.yCol : "__count__";
        const defaultNum = numCols.find((c) => c.name === "sig_rms")?.name || numCols[0]?.name || "__count__";

        const chartCfg = {
            id: id,
            title: overrides.title || `Custom Chart #${state.nextChartSeq - 1}`,
            chartType: overrides.chartType || "column",
            xCol: overrides.xCol || defaultX,
            yCol: defaultY === "__auto_num__" ? defaultNum : defaultY,
            yAgg: overrides.yAgg || "mean",
            groupCols: normalizeGroupCols(overrides.groupCols, overrides.groupCol),
            xLabel: overrides.xLabel || "",
            yLabel: overrides.yLabel || "",
            wide: Boolean(overrides.wide),
            excludedClusters: Array.isArray(overrides.excludedClusters)
                ? overrides.excludedClusters.map(formatGroupKey)
                : []
        };
        state.customCharts.push(chartCfg);

        if (shouldRender) {
            renderCustomChartsWorkspace();
            const cardEl = document.getElementById(id);
            if (cardEl && typeof cardEl.scrollIntoView === "function") {
                cardEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
            }
        }
        return chartCfg;
    }

    function duplicateCustomChart(chartId) {
        const orig = state.customCharts.find((c) => c.id === chartId);
        if (!orig) return;
        addCustomChart({
            ...orig,
            groupCols: [...(orig.groupCols || [])],
            excludedClusters: [...(orig.excludedClusters || [])],
            title: `${orig.title} (Copy)`
        }, true);
    }

    function removeCustomChart(chartId) {
        if (state.customChartInstances[chartId]) {
            try { state.customChartInstances[chartId].destroy(); } catch (_) {}
            delete state.customChartInstances[chartId];
        }
        state.customCharts = state.customCharts.filter((c) => c.id !== chartId);
        renderCustomChartsWorkspace();
    }

    function buildChartGroupControlInnerHtml(cfg, allGroupable) {
        const isHeatmap = cfg.chartType === "heatmap";
        const groupCols = normalizeGroupCols(cfg.groupCols, cfg.groupCol);
        cfg.groupCols = groupCols;
        const groupLabel = isHeatmap ? "Y-Axis Categories (Rows — Multi)" : "Group / Color By (Series — Multi)";
        const selectedSet = new Set(groupCols);
        const remainingCols = allGroupable.filter((c) => !selectedSet.has(c.name));

        const chipsHtml = groupCols.length === 0
            ? `<span class="text-xs text-muted px-1">${isHeatmap ? "Select Y-axis category column(s)..." : "None (Single series)"}</span>`
            : groupCols.map((col, idx) => `
                <span class="ca-chip" data-group-col="${SignalML.escapeHtml(col)}">
                    <span>${SignalML.escapeHtml(getColLabel(col))}</span>
                    ${idx > 0 ? `<button type="button" class="ca-chip-btn" data-group-action="move-left" data-group-idx="${idx}" title="Move left" aria-label="Move ${SignalML.escapeHtml(getColLabel(col))} left">&larr;</button>` : ""}
                    ${idx < groupCols.length - 1 ? `<button type="button" class="ca-chip-btn" data-group-action="move-right" data-group-idx="${idx}" title="Move right" aria-label="Move ${SignalML.escapeHtml(getColLabel(col))} right">&rarr;</button>` : ""}
                    <button type="button" class="ca-chip-btn" data-group-action="remove" data-group-idx="${idx}" title="Remove series grouping column" aria-label="Remove ${SignalML.escapeHtml(getColLabel(col))}">&times;</button>
                </span>
            `).join("");

        const addPlaceholder = groupCols.length === 0
            ? (isHeatmap ? "+ Add Y category..." : "+ Add series column...")
            : "+ Add another column...";

        return `
            <label class="form-label">${SignalML.escapeHtml(groupLabel)}</label>
            <div class="ca-chart-group-row">
                <div class="ca-chip-list ca-chart-group-chips" role="list" aria-label="${SignalML.escapeHtml(groupLabel)}">
                    ${chipsHtml}
                </div>
                <div class="ca-chart-group-actions">
                    <select class="form-control form-control-sm ca-chart-group-add" data-action="add-group-col" aria-label="Add series grouping column">
                        ${buildGroupedColumnOptions(remainingCols, addPlaceholder, "")}
                    </select>
                    ${groupCols.length > 0 ? `<button type="button" class="btn btn-ghost btn-xs" data-action="clear-group-cols" title="Clear series grouping">Clear</button>` : ""}
                </div>
            </div>
        `;
    }

    function refreshCardGroupControl(cardEl, cfg) {
        const groupBox = cardEl.querySelector(".ca-chart-group-control");
        if (!groupBox) return;
        groupBox.innerHTML = buildChartGroupControlInnerHtml(cfg, getGroupableColumns());
    }

    function buildChartClusterFilterInnerHtml(cfg) {
        const clusters = getAllClusterEntries();
        if (clusters.length === 0) return "";
        const globalExcl = getGloballyExcludedClusterSet();
        const localExcl = new Set(Array.isArray(cfg.excludedClusters) ? cfg.excludedClusters.map(formatGroupKey) : []);

        const pills = clusters.map((c) => {
            const isGlobalExcl = globalExcl.has(c.key);
            const isLocalExcl = localExcl.has(c.key);
            const isExcl = isGlobalExcl || isLocalExcl;
            const cls = [
                "ca-cluster-pill",
                "ca-cluster-pill-sm",
                isExcl ? "is-excluded" : "",
                isGlobalExcl ? "is-global-excluded" : ""
            ].filter(Boolean).join(" ");
            const title = isGlobalExcl
                ? `${c.label} is hidden by global cluster filter`
                : `${isLocalExcl ? "Show" : "Hide"} ${c.label} in this chart`;
            return `
                <button type="button" class="${cls}" data-chart-cluster="${SignalML.escapeHtml(c.key)}"${isGlobalExcl ? " disabled" : ""} aria-pressed="${isExcl ? "false" : "true"}" title="${SignalML.escapeHtml(title)}">
                    <span class="ca-cluster-dot" style="background:${c.color};"></span>
                    <span class="ca-cluster-pill-label">${SignalML.escapeHtml(c.label)}</span>
                </button>
            `;
        }).join("");

        const resetBtn = localExcl.size > 0
            ? `<button type="button" class="btn btn-ghost btn-xs" data-action="reset-chart-clusters" title="Show all clusters in this chart">All</button>`
            : "";

        return `
            <span class="text-xs text-muted fw-500">Visible Clusters:</span>
            ${pills}
            ${resetBtn}
        `;
    }

    function refreshCardClusterFilter(cardEl, cfg) {
        const box = cardEl ? cardEl.querySelector(".ca-chart-cluster-filter") : null;
        if (!box) return;
        const html = buildChartClusterFilterInnerHtml(cfg);
        if (!html) {
            box.style.display = "none";
            box.innerHTML = "";
        } else {
            box.style.display = "flex";
            box.innerHTML = html;
        }
    }

    function renderCustomChartsWorkspace() {
        const grid = document.getElementById("ca-custom-charts-grid");
        if (!grid) return;

        // Destroy old instances before rebuilding DOM
        Object.values(state.customChartInstances).forEach((ch) => {
            try { ch.destroy(); } catch (_) {}
        });
        state.customChartInstances = {};

        if (state.customCharts.length === 0) {
            grid.innerHTML = `
                <div class="empty-state" style="grid-column: 1 / -1; padding: 36px 16px;">
                    ${SignalML.icon("chart-column", "icon-xl")}
                    <div class="empty-state-title">No custom charts yet</div>
                    <div class="empty-state-hint">Click <strong>+ Add Chart</strong> above to create column, stacked, line, scatter, donut, Mean±SD error bar, or 2D heatmap charts.</div>
                </div>
            `;
            return;
        }

        const allGroupable = getGroupableColumns();
        const numericCols = getNumericColumns();

        grid.innerHTML = state.customCharts
            .map((cfg) => {
                const isHeatmap = cfg.chartType === "heatmap";
                const isScatter = cfg.chartType === "scatter";
                const isErrorBar = cfg.chartType === "errorbar";
                const isCountOrPct = cfg.yCol === "__count__" || cfg.yCol === "__pct__";

                const yOptions = `
                    <optgroup label="Frequency Metrics">
                        <option value="__count__"${cfg.yCol === "__count__" ? " selected" : ""}>Count (n)</option>
                        <option value="__pct__"${cfg.yCol === "__pct__" ? " selected" : ""}>Percentage (%)</option>
                    </optgroup>
                    ${buildGroupedColumnOptions(numericCols, null, cfg.yCol)}
                `;

                return `
                    <div class="card ca-chart-card${cfg.wide ? " is-wide" : ""}" id="${SignalML.escapeHtml(cfg.id)}">
                        <div class="ca-chart-card-header">
                            <input type="text" class="ca-chart-title-input" data-field="title" value="${SignalML.escapeHtml(cfg.title)}" aria-label="Chart title" />
                            <div class="row gap-1">
                                <button type="button" class="btn btn-ghost btn-xs" data-action="toggle-wide" title="${cfg.wide ? "Half width" : "Full width"}">
                                    ${cfg.wide ? "Half" : "Wide"}
                                </button>
                                <button type="button" class="btn btn-ghost btn-xs" data-action="duplicate" title="Duplicate chart">
                                    ${SignalML.icon("copy", "icon-xs")}
                                    <span>Duplicate</span>
                                </button>
                                <button type="button" class="btn btn-ghost btn-xs text-danger" data-action="remove" title="Remove chart">
                                    ${SignalML.icon("trash", "icon-xs")}
                                </button>
                            </div>
                        </div>

                        <div class="ca-chart-config-grid">
                            <div class="form-group mb-0">
                                <label class="form-label">Chart Type</label>
                                <select class="form-control form-control-sm" data-field="chartType">
                                    <option value="column"${cfg.chartType === "column" ? " selected" : ""}>Column / Bar</option>
                                    <option value="stacked_column"${cfg.chartType === "stacked_column" ? " selected" : ""}>Stacked Column</option>
                                    <option value="bar"${cfg.chartType === "bar" ? " selected" : ""}>Horizontal Bar</option>
                                    <option value="line"${cfg.chartType === "line" ? " selected" : ""}>Line</option>
                                    <option value="scatter"${cfg.chartType === "scatter" ? " selected" : ""}>Scatter</option>
                                    <option value="pie"${cfg.chartType === "pie" ? " selected" : ""}>Pie / Donut</option>
                                    <option value="errorbar"${cfg.chartType === "errorbar" ? " selected" : ""}>Mean ± Std Error Bar</option>
                                    <option value="heatmap"${cfg.chartType === "heatmap" ? " selected" : ""}>Heatmap (2D Cross-tab)</option>
                                </select>
                            </div>

                            <div class="form-group mb-0">
                                <label class="form-label">Horizontal Axis (X)</label>
                                <select class="form-control form-control-sm" data-field="xCol">
                                    ${buildGroupedColumnOptions(allGroupable, null, cfg.xCol)}
                                </select>
                            </div>

                            <div class="form-group mb-0">
                                <label class="form-label">${isHeatmap ? "Cell Value Metric" : "Vertical Axis (Y)"}</label>
                                <select class="form-control form-control-sm" data-field="yCol">
                                    ${yOptions}
                                </select>
                            </div>

                            <div class="form-group mb-0">
                                <label class="form-label">Y Aggregation</label>
                                <select class="form-control form-control-sm" data-field="yAgg"${(isCountOrPct || isErrorBar) ? " disabled" : ""}>
                                    <option value="mean"${cfg.yAgg === "mean" ? " selected" : ""}>Mean</option>
                                    <option value="median"${cfg.yAgg === "median" ? " selected" : ""}>Median</option>
                                    <option value="sum"${cfg.yAgg === "sum" ? " selected" : ""}>Sum</option>
                                    <option value="std"${cfg.yAgg === "std" ? " selected" : ""}>Std Dev (ddof=1)</option>
                                    <option value="min"${cfg.yAgg === "min" ? " selected" : ""}>Min</option>
                                    <option value="max"${cfg.yAgg === "max" ? " selected" : ""}>Max</option>
                                    <option value="raw"${cfg.yAgg === "raw" ? " selected" : ""}>Raw Points</option>
                                </select>
                            </div>

                            <div class="form-group mb-0 ca-chart-labels-col">
                                <label class="form-label">Custom X / Y Labels</label>
                                <div class="row gap-1">
                                    <input type="text" class="form-control form-control-sm" data-field="xLabel" placeholder="X label" value="${SignalML.escapeHtml(cfg.xLabel)}" />
                                    <input type="text" class="form-control form-control-sm" data-field="yLabel" placeholder="Y label" value="${SignalML.escapeHtml(cfg.yLabel)}" />
                                </div>
                            </div>

                            <div class="form-group mb-0 ca-chart-group-control">
                                ${buildChartGroupControlInnerHtml(cfg, allGroupable)}
                            </div>
                        </div>

                        ${state.colMap["cluster_label"] ? `<div class="ca-chart-cluster-filter">${buildChartClusterFilterInnerHtml(cfg)}</div>` : ""}

                        <div class="ca-chart-canvas" id="${SignalML.escapeHtml(cfg.id)}-canvas"></div>
                    </div>
                `;
            })
            .join("");

        // Wire card event handlers & render charts
        state.customCharts.forEach((cfg) => {
            const cardEl = document.getElementById(cfg.id);
            if (!cardEl) return;

            cardEl.querySelectorAll("[data-field]").forEach((input) => {
                const field = input.getAttribute("data-field");
                const evName = input.tagName === "INPUT" ? "input" : "change";
                input.addEventListener(evName, () => {
                    cfg[field] = input.value;
                    if (field === "chartType") {
                        // Sensible automatic adjustments when switching chart type
                        if (cfg.chartType === "scatter") {
                            if (cfg.yCol === "__count__" || cfg.yCol === "__pct__") {
                                const nums = getNumericColumns();
                                cfg.yCol = nums.find((c) => c.name === "proj_y")?.name || nums[0]?.name || cfg.yCol;
                            }
                            cfg.yAgg = "raw";
                        } else if (cfg.chartType === "errorbar") {
                            if (cfg.yCol === "__count__" || cfg.yCol === "__pct__") {
                                const nums = getNumericColumns();
                                cfg.yCol = nums.find((c) => c.name === "sig_rms")?.name || nums.find((c) => c.name === "confidence")?.name || nums[0]?.name || cfg.yCol;
                            }
                            cfg.yAgg = "mean";
                        } else if (cfg.chartType === "heatmap") {
                            if (!Array.isArray(cfg.groupCols) || cfg.groupCols.length === 0) {
                                const other = getGroupableColumns().find((c) => c.name !== cfg.xCol);
                                if (other) cfg.groupCols = [other.name];
                            }
                        }
                        renderCustomChartsWorkspace();
                        return;
                    }
                    if (field === "yCol") {
                        const aggSel = cardEl.querySelector('[data-field="yAgg"]');
                        if (aggSel) {
                            aggSel.disabled = cfg.yCol === "__count__" || cfg.yCol === "__pct__" || cfg.chartType === "errorbar";
                        }
                    }
                    renderSingleCustomChart(cfg);
                });
            });

            // Delegated multi-column Group / Color By (Series) events
            const groupBox = cardEl.querySelector(".ca-chart-group-control");
            if (groupBox) {
                groupBox.addEventListener("change", (e) => {
                    const addSel = e.target.closest('select[data-action="add-group-col"]');
                    if (!addSel) return;
                    const col = addSel.value;
                    if (!col) return;
                    if (!Array.isArray(cfg.groupCols)) cfg.groupCols = [];
                    if (!cfg.groupCols.includes(col)) {
                        cfg.groupCols.push(col);
                        refreshCardGroupControl(cardEl, cfg);
                        renderSingleCustomChart(cfg);
                    }
                });

                groupBox.addEventListener("click", (e) => {
                    const clearBtn = e.target.closest('button[data-action="clear-group-cols"]');
                    if (clearBtn) {
                        cfg.groupCols = [];
                        refreshCardGroupControl(cardEl, cfg);
                        renderSingleCustomChart(cfg);
                        return;
                    }
                    const chipBtn = e.target.closest("button[data-group-action]");
                    if (!chipBtn) return;
                    const action = chipBtn.getAttribute("data-group-action");
                    const idx = Number(chipBtn.getAttribute("data-group-idx"));
                    if (!Array.isArray(cfg.groupCols) || !Number.isInteger(idx) || idx < 0 || idx >= cfg.groupCols.length) {
                        return;
                    }
                    if (action === "remove") {
                        cfg.groupCols.splice(idx, 1);
                    } else if (action === "move-left" && idx > 0) {
                        const tmp = cfg.groupCols[idx - 1];
                        cfg.groupCols[idx - 1] = cfg.groupCols[idx];
                        cfg.groupCols[idx] = tmp;
                    } else if (action === "move-right" && idx < cfg.groupCols.length - 1) {
                        const tmp = cfg.groupCols[idx + 1];
                        cfg.groupCols[idx + 1] = cfg.groupCols[idx];
                        cfg.groupCols[idx] = tmp;
                    } else {
                        return;
                    }
                    refreshCardGroupControl(cardEl, cfg);
                    renderSingleCustomChart(cfg);
                });
            }

            // Per-chart cluster exclusion pills
            const clusterFilterBox = cardEl.querySelector(".ca-chart-cluster-filter");
            if (clusterFilterBox) {
                clusterFilterBox.addEventListener("click", (e) => {
                    const resetBtn = e.target.closest('button[data-action="reset-chart-clusters"]');
                    if (resetBtn) {
                        cfg.excludedClusters = [];
                        refreshCardClusterFilter(cardEl, cfg);
                        renderSingleCustomChart(cfg);
                        return;
                    }
                    const pill = e.target.closest("button[data-chart-cluster]");
                    if (!pill || pill.disabled) return;
                    const key = formatGroupKey(pill.getAttribute("data-chart-cluster"));
                    if (!Array.isArray(cfg.excludedClusters)) cfg.excludedClusters = [];
                    const idx = cfg.excludedClusters.indexOf(key);
                    if (idx === -1) {
                        cfg.excludedClusters.push(key);
                    } else {
                        cfg.excludedClusters.splice(idx, 1);
                    }
                    refreshCardClusterFilter(cardEl, cfg);
                    renderSingleCustomChart(cfg);
                });
            }

            const dupBtn = cardEl.querySelector('[data-action="duplicate"]');
            if (dupBtn) dupBtn.addEventListener("click", () => duplicateCustomChart(cfg.id));

            const remBtn = cardEl.querySelector('[data-action="remove"]');
            if (remBtn) remBtn.addEventListener("click", () => removeCustomChart(cfg.id));

            const wideBtn = cardEl.querySelector('[data-action="toggle-wide"]');
            if (wideBtn) {
                wideBtn.addEventListener("click", () => {
                    cfg.wide = !cfg.wide;
                    renderCustomChartsWorkspace();
                });
            }

            renderSingleCustomChart(cfg);
        });
    }

    function renderAllCustomCharts() {
        state.customCharts.forEach((cfg) => renderSingleCustomChart(cfg));
    }

    function renderSingleCustomChart(cfg) {
        const canvasEl = document.getElementById(`${cfg.id}-canvas`);
        if (!canvasEl) return;

        if (state.customChartInstances[cfg.id]) {
            try { state.customChartInstances[cfg.id].destroy(); } catch (_) {}
            delete state.customChartInstances[cfg.id];
        }

        const cardEl = document.getElementById(cfg.id);
        if (cardEl) {
            refreshCardClusterFilter(cardEl, cfg);
        }

        let rows = getFilteredRows();
        if (Array.isArray(cfg.excludedClusters) && cfg.excludedClusters.length > 0 && state.colMap["cluster_label"]) {
            const exclSet = new Set(cfg.excludedClusters.map(formatGroupKey));
            rows = rows.filter((r) => !exclSet.has(formatGroupKey(r.cluster_label)));
        }
        const xTitle = cfg.xLabel.trim() || getColLabel(cfg.xCol);
        const defaultYTitle = cfg.yCol === "__count__"
            ? "Count (n)"
            : (cfg.yCol === "__pct__"
                ? "Percentage (%)"
                : (cfg.chartType === "errorbar"
                    ? `${getColLabel(cfg.yCol)} (Mean ± SD)`
                    : (cfg.yAgg === "raw"
                        ? getColLabel(cfg.yCol)
                        : `${cfg.yAgg.toUpperCase()} (${getColLabel(cfg.yCol)})`)));
        const yTitle = cfg.yLabel.trim() || defaultYTitle;

        if (rows.length === 0) {
            state.customChartInstances[cfg.id] = Highcharts.chart(canvasEl, {
                chart: { type: "column", animation: false },
                title: { text: cfg.title || "Custom Chart", align: "left" },
                subtitle: { text: "No samples match current filters", align: "left" },
                series: []
            });
            return;
        }

        if (cfg.chartType === "pie") {
            renderPieCustomChart(canvasEl, cfg, rows);
        } else if (cfg.chartType === "scatter") {
            renderScatterCustomChart(canvasEl, cfg, rows, xTitle, yTitle);
        } else if (cfg.chartType === "errorbar") {
            renderErrorBarCustomChart(canvasEl, cfg, rows, xTitle, yTitle);
        } else if (cfg.chartType === "heatmap") {
            renderHeatmapCustomChart(canvasEl, cfg, rows, xTitle, yTitle);
        } else {
            renderCategorySeriesChart(canvasEl, cfg, rows, xTitle, yTitle);
        }
    }

    function computeBucketValue(bucketRows, yCol, yAgg, totalRowsCount) {
        if (yCol === "__count__") return bucketRows.length;
        if (yCol === "__pct__") return totalRowsCount > 0 ? (100.0 * bucketRows.length) / totalRowsCount : 0.0;
        const nums = [];
        for (let i = 0; i < bucketRows.length; i++) {
            const v = toFiniteNumber(bucketRows[i][yCol]);
            if (v !== null) nums.push(v);
        }
        return aggregateValues(nums, yAgg === "raw" ? "mean" : yAgg);
    }

    function renderCategorySeriesChart(canvasEl, cfg, rows, xTitle, yTitle) {
        const xCol = cfg.xCol;
        const groupCols = normalizeGroupCols(cfg.groupCols, cfg.groupCol);
        const hasGrouping = groupCols.length > 0;
        const xKeysSet = new Set();
        const gKeysSet = new Set();
        const buckets = new Map();

        rows.forEach((r) => {
            const xk = formatGroupKey(r[xCol]);
            const gk = hasGrouping ? getCompositeGroupKey(r, groupCols) : "__all__";
            xKeysSet.add(xk);
            gKeysSet.add(gk);
            const bKey = `${xk}\u0000${gk}`;
            if (!buckets.has(bKey)) buckets.set(bKey, []);
            buckets.get(bKey).push(r);
        });

        const xKeys = Array.from(xKeysSet).sort(naturalCompare);
        const gKeys = Array.from(gKeysSet).sort(compareCompositeGroupKeys);
        const categories = xKeys.map((xk) => displayCategoryValue(xCol, xk));

        const hcType = cfg.chartType === "stacked_column" ? "column" : cfg.chartType;
        const stacking = cfg.chartType === "stacked_column" ? "normal" : undefined;

        const series = gKeys.map((gk, gIdx) => {
            const isSingle = !hasGrouping;
            return {
                name: isSingle ? yTitle : displayCompositeGroupKey(groupCols, gk),
                color: CHART_PALETTE[gIdx % CHART_PALETTE.length],
                colorByPoint: isSingle && hcType !== "line" && xKeys.length <= 16,
                data: xKeys.map((xk, xIdx) => {
                    const bucket = buckets.get(`${xk}\u0000${gk}`) || [];
                    const val = computeBucketValue(bucket, cfg.yCol, cfg.yAgg, rows.length);
                    if (isSingle && hcType !== "line" && xKeys.length <= 16) {
                        return { y: val, n: bucket.length, color: CHART_PALETTE[xIdx % CHART_PALETTE.length] };
                    }
                    return { y: val, n: bucket.length };
                })
            };
        });

        const fmtAgg = cfg.yCol === "__count__" ? "count" : (cfg.yCol === "__pct__" ? "pct_total" : cfg.yAgg);

        state.customChartInstances[cfg.id] = Highcharts.chart(canvasEl, {
            chart: { type: hcType, animation: false },
            title: { text: cfg.title || "Custom Chart", align: "left" },
            subtitle: {
                text: `${hasGrouping ? `Series: ${formatGroupColsLabel(groupCols)} · ` : ""}N = ${rows.length.toLocaleString("en-US")} samples`,
                align: "left"
            },
            xAxis: {
                categories: categories,
                title: { text: xTitle }
            },
            yAxis: {
                title: { text: yTitle },
                allowDecimals: cfg.yCol !== "__count__"
            },
            legend: { enabled: hasGrouping },
            tooltip: {
                shared: hasGrouping && hcType !== "line",
                pointFormatter: function () {
                    const nTxt = this.n !== undefined ? ` (n=${this.n})` : "";
                    return `<span style="color:${this.color}">\u25CF</span> ${SignalML.escapeHtml(this.series.name)}: <b>${formatMetricValue(this.y, fmtAgg)}</b>${nTxt}<br/>`;
                }
            },
            plotOptions: {
                column: { stacking: stacking, borderWidth: 0, borderRadius: 2 },
                bar: { stacking: stacking, borderWidth: 0, borderRadius: 2 },
                line: { marker: { enabled: xKeys.length <= 40, radius: 3 } }
            },
            series: series
        });
    }

    function renderPieCustomChart(canvasEl, cfg, rows) {
        const groupCols = normalizeGroupCols(cfg.groupCols, cfg.groupCol);
        const sliceCols = groupCols.length > 0 ? [cfg.xCol, ...groupCols.filter((c) => c !== cfg.xCol)] : [cfg.xCol];
        const buckets = new Map();
        rows.forEach((r) => {
            const k = sliceCols.length === 1 ? formatGroupKey(r[sliceCols[0]]) : getCompositeGroupKey(r, sliceCols);
            if (!buckets.has(k)) buckets.set(k, []);
            buckets.get(k).push(r);
        });
        const keys = Array.from(buckets.keys()).sort(sliceCols.length === 1 ? naturalCompare : compareCompositeGroupKeys);
        const fmtAgg = cfg.yCol === "__count__" ? "count" : (cfg.yCol === "__pct__" ? "pct_total" : cfg.yAgg);

        const data = keys.map((k, idx) => {
            const bucket = buckets.get(k);
            const val = computeBucketValue(bucket, cfg.yCol, cfg.yAgg, rows.length);
            return {
                name: sliceCols.length === 1 ? displayCategoryValue(sliceCols[0], k) : displayCompositeGroupKey(sliceCols, k),
                y: val !== null && val >= 0 ? val : 0,
                n: bucket.length,
                color: CHART_PALETTE[idx % CHART_PALETTE.length]
            };
        });

        state.customChartInstances[cfg.id] = Highcharts.chart(canvasEl, {
            chart: { type: "pie", animation: false },
            title: { text: cfg.title || "Distribution", align: "left" },
            subtitle: { text: `${formatGroupColsLabel(sliceCols)} · N = ${rows.length.toLocaleString("en-US")}`, align: "left" },
            tooltip: {
                pointFormatter: function () {
                    return `<b>${SignalML.escapeHtml(this.name)}</b>: ${formatMetricValue(this.y, fmtAgg)} (${Number(this.percentage || 0).toFixed(2)}%, n=${this.n})`;
                }
            },
            plotOptions: {
                pie: {
                    innerSize: "42%",
                    allowPointSelect: true,
                    borderWidth: 1,
                    borderColor: SignalML.getThemePalette().surface2,
                    dataLabels: {
                        enabled: keys.length <= 14,
                        format: "{point.name}: {point.percentage:.1f}%",
                        style: {
                            color: SignalML.getThemePalette().textSecondary,
                            textOutline: "none",
                            fontSize: "11px"
                        }
                    }
                }
            },
            series: [{ name: formatGroupColsLabel(sliceCols), data: data }]
        });
    }

    function renderScatterCustomChart(canvasEl, cfg, rows, xTitle, yTitle) {
        const xInfo = state.colMap[cfg.xCol];
        const xIsNumeric = xInfo && xInfo.kind === "numeric";
        const groupCols = normalizeGroupCols(cfg.groupCols, cfg.groupCol);
        const hasGrouping = groupCols.length > 0;

        // If Y is raw numeric -> sample-level scatter; otherwise aggregated scatter per X/Group
        const useRaw = cfg.yAgg === "raw" && cfg.yCol !== "__count__" && cfg.yCol !== "__pct__";

        let xCategories = null;
        let xCatIndexMap = null;
        if (!xIsNumeric) {
            const keys = Array.from(new Set(rows.map((r) => formatGroupKey(r[cfg.xCol])))).sort(naturalCompare);
            xCategories = keys.map((k) => displayCategoryValue(cfg.xCol, k));
            xCatIndexMap = new Map(keys.map((k, idx) => [k, idx]));
        }

        const seriesMap = new Map();
        if (useRaw) {
            rows.forEach((r, rowIdx) => {
                const yv = toFiniteNumber(r[cfg.yCol]);
                if (yv === null) return;
                let xv;
                if (xIsNumeric) {
                    xv = toFiniteNumber(r[cfg.xCol]);
                    if (xv === null) return;
                } else {
                    const baseIdx = xCatIndexMap.get(formatGroupKey(r[cfg.xCol]));
                    if (baseIdx === undefined) return;
                    // Deterministic subtle jitter within [-0.22, 0.22] so overlapping points are visible
                    const jitter = (((rowIdx * 2654435761) % 1000) / 1000 - 0.5) * 0.44;
                    xv = baseIdx + jitter;
                }
                const gk = hasGrouping ? getCompositeGroupKey(r, groupCols) : "__all__";
                if (!seriesMap.has(gk)) seriesMap.set(gk, []);
                seriesMap.get(gk).push({
                    x: xv,
                    y: yv,
                    sampleId: r.sample_id,
                    clusterDisplay: displayCategoryValue("cluster_label", formatGroupKey(r.cluster_label))
                });
            });
        } else {
            // Aggregated scatter
            const grouped = new Map();
            rows.forEach((r) => {
                const xk = formatGroupKey(r[cfg.xCol]);
                const gk = hasGrouping ? getCompositeGroupKey(r, groupCols) : "__all__";
                const bKey = `${xk}\u0000${gk}`;
                if (!grouped.has(bKey)) grouped.set(bKey, { xk, gk, items: [] });
                grouped.get(bKey).items.push(r);
            });
            grouped.forEach(({ xk, gk, items }) => {
                const yv = computeBucketValue(items, cfg.yCol, cfg.yAgg, rows.length);
                if (yv === null) return;
                const xv = xIsNumeric ? toFiniteNumber(xk) : xCatIndexMap.get(xk);
                if (xv === null || xv === undefined) return;
                if (!seriesMap.has(gk)) seriesMap.set(gk, []);
                seriesMap.get(gk).push({ x: xv, y: yv, n: items.length });
            });
        }

        const gKeys = Array.from(seriesMap.keys()).sort(compareCompositeGroupKeys);
        const series = gKeys.map((gk, idx) => ({
            name: hasGrouping ? displayCompositeGroupKey(groupCols, gk) : yTitle,
            color: CHART_PALETTE[idx % CHART_PALETTE.length],
            data: seriesMap.get(gk),
            marker: { radius: useRaw ? 3.5 : 5, symbol: "circle" }
        }));

        state.customChartInstances[cfg.id] = Highcharts.chart(canvasEl, {
            chart: { type: "scatter", zoomType: "xy", animation: false },
            title: { text: cfg.title || "Scatter Plot", align: "left" },
            subtitle: {
                text: `${useRaw ? "Sample-level" : `Aggregated (${cfg.yAgg})`}${hasGrouping ? ` · Series: ${formatGroupColsLabel(groupCols)}` : ""} · N = ${rows.length.toLocaleString("en-US")}`,
                align: "left"
            },
            xAxis: xCategories
                ? { categories: xCategories, title: { text: xTitle } }
                : { title: { text: xTitle } },
            yAxis: { title: { text: yTitle } },
            legend: { enabled: hasGrouping },
            tooltip: {
                pointFormatter: function () {
                    const idPart = this.sampleId !== undefined ? `ID: <b>${SignalML.escapeHtml(this.sampleId)}</b> (${SignalML.escapeHtml(this.clusterDisplay)})<br/>` : "";
                    const seriesPart = hasGrouping ? `Series: <b>${SignalML.escapeHtml(this.series.name)}</b><br/>` : "";
                    const nPart = this.n !== undefined ? `<br/>n = ${this.n}` : "";
                    const xDisp = xCategories ? xCategories[Math.round(this.x)] : formatMetricValue(this.x, "mean");
                    return `${idPart}${seriesPart}${SignalML.escapeHtml(xTitle)}: <b>${xDisp}</b><br/>${SignalML.escapeHtml(yTitle)}: <b>${formatMetricValue(this.y, "mean")}</b>${nPart}`;
                }
            },
            plotOptions: {
                scatter: {
                    turboThreshold: 0
                }
            },
            series: series
        });
    }

    /**
     * Renders a publication-grade Mean ± 1 SD (sample std, ddof=1) Error Bar chart
     * using ONLY core Highcharts series types (column + native line whisker segments),
     * ensuring 100% offline compatibility and exact SVG/PDF cloning for Academic Save.
     */
    function renderErrorBarCustomChart(canvasEl, cfg, rows, xTitle, yTitle) {
        const yCol = cfg.yCol;
        if (yCol === "__count__" || yCol === "__pct__") {
            state.customChartInstances[cfg.id] = Highcharts.chart(canvasEl, {
                chart: { type: "column", animation: false },
                title: { text: cfg.title || "Mean ± Std Error Bar", align: "left" },
                subtitle: { text: "Select a numeric Y-Axis column for Mean ± SD error bars", align: "left" },
                series: []
            });
            return;
        }

        const xCol = cfg.xCol;
        const groupCols = normalizeGroupCols(cfg.groupCols, cfg.groupCol);
        const hasGrouping = groupCols.length > 0;
        const xKeysSet = new Set();
        const gKeysSet = new Set();
        const buckets = new Map();

        rows.forEach((r) => {
            const xk = formatGroupKey(r[xCol]);
            const gk = hasGrouping ? getCompositeGroupKey(r, groupCols) : "__all__";
            xKeysSet.add(xk);
            gKeysSet.add(gk);
            const bKey = `${xk}\u0000${gk}`;
            if (!buckets.has(bKey)) buckets.set(bKey, []);
            const fv = toFiniteNumber(r[yCol]);
            if (fv !== null) buckets.get(bKey).push(fv);
        });

        const xKeys = Array.from(xKeysSet).sort(naturalCompare);
        const gKeys = Array.from(gKeysSet).sort(compareCompositeGroupKeys);
        const categories = xKeys.map((xk) => displayCategoryValue(xCol, xk));

        const pal = SignalML.getThemePalette();
        const whiskerColor = pal.textPrimary;
        const numSeries = gKeys.length;
        const groupWidth = 0.72; // matches Highcharts groupPadding: 0.14
        const slotWidth = groupWidth / Math.max(1, numSeries);
        const capHalf = Math.min(0.12, slotWidth * 0.28);

        const series = [];
        const whiskerPoints = [];

        gKeys.forEach((gk, gIdx) => {
            const isSingle = !hasGrouping;
            const offset = numSeries === 1 ? 0 : -groupWidth / 2 + slotWidth * (gIdx + 0.5);

            const colData = xKeys.map((xk, xIdx) => {
                const vals = buckets.get(`${xk}\u0000${gk}`) || [];
                const st = computeStats(vals);
                if (st.mean !== null && st.std !== null && st.std > 0) {
                    const cx = xIdx + offset;
                    const lo = st.mean - st.std;
                    const hi = st.mean + st.std;
                    // Vertical stem
                    whiskerPoints.push([cx, lo], [cx, hi], [cx, null]);
                    // Top cap
                    whiskerPoints.push([cx - capHalf, hi], [cx + capHalf, hi], [cx, null]);
                    // Bottom cap
                    whiskerPoints.push([cx - capHalf, lo], [cx + capHalf, lo], [cx, null]);
                }
                return {
                    y: st.mean,
                    std: st.std,
                    n: st.n,
                    color: isSingle && xKeys.length <= 16 ? CHART_PALETTE[xIdx % CHART_PALETTE.length] : undefined
                };
            });

            series.push({
                type: "column",
                name: isSingle ? `${getColLabel(yCol)} (Mean)` : displayCompositeGroupKey(groupCols, gk),
                color: CHART_PALETTE[gIdx % CHART_PALETTE.length],
                colorByPoint: isSingle && xKeys.length <= 16,
                data: colData,
                zIndex: 1
            });
        });

        if (whiskerPoints.length > 0) {
            series.push({
                type: "line",
                name: "±1 SD (ddof=1)",
                color: whiskerColor,
                lineWidth: 1.75,
                marker: { enabled: false },
                states: { hover: { enabled: false } },
                enableMouseTracking: false,
                showInLegend: true,
                connectNulls: false,
                zIndex: 5,
                custom: { academicRole: "errorbar_whisker" },
                data: whiskerPoints
            });
        }

        state.customChartInstances[cfg.id] = Highcharts.chart(canvasEl, {
            chart: { type: "column", animation: false },
            title: { text: cfg.title || `${getColLabel(yCol)} (Mean ± SD)`, align: "left" },
            subtitle: { text: `Error bars show ±1 sample SD (ddof=1) · N = ${rows.length.toLocaleString("en-US")}`, align: "left" },
            xAxis: {
                categories: categories,
                title: { text: xTitle }
            },
            yAxis: {
                title: { text: yTitle }
            },
            legend: { enabled: true },
            plotOptions: {
                column: {
                    groupPadding: 0.14,
                    pointPadding: 0.06,
                    borderWidth: 0,
                    borderRadius: 2
                }
            },
            tooltip: {
                pointFormatter: function () {
                    const meanStr = formatMetricValue(this.y, "mean");
                    const stdStr = this.std !== null && this.std !== undefined ? formatMetricValue(this.std, "std") : "— (n<2)";
                    return `<span style="color:${this.color}">\u25CF</span> ${SignalML.escapeHtml(this.series.name)}: <b>${meanStr} ± ${stdStr}</b> (n=${this.n})<br/>`;
                }
            },
            series: series
        });
    }

    /**
     * Renders a 2D Cross-Tab Heatmap using core Highcharts (scatter + SVG rect cell renderer
     * in chart.events.render) so it works 100% offline without modules/heatmap.js AND clones
     * cleanly at any journal aspect ratio when exported.
     */
    function renderHeatmapCustomChart(canvasEl, cfg, rows, xTitle, yTitle) {
        const xCol = cfg.xCol;
        const groupCols = normalizeGroupCols(cfg.groupCols, cfg.groupCol);
        const yCatCols = groupCols.length > 0
            ? groupCols
            : [getGroupableColumns().find((c) => c.name !== xCol)?.name || xCol];
        const xKeysSet = new Set();
        const yKeysSet = new Set();
        const cellBuckets = new Map();

        rows.forEach((r) => {
            const xk = formatGroupKey(r[xCol]);
            const yk = getCompositeGroupKey(r, yCatCols);
            xKeysSet.add(xk);
            yKeysSet.add(yk);
            const key = `${xk}\u0000${yk}`;
            if (!cellBuckets.has(key)) cellBuckets.set(key, []);
            cellBuckets.get(key).push(r);
        });

        const xKeys = Array.from(xKeysSet).sort(naturalCompare);
        const yKeys = Array.from(yKeysSet).sort(compareCompositeGroupKeys);
        const xCats = xKeys.map((k) => displayCategoryValue(xCol, k));
        const yCats = yKeys.map((k) => displayCompositeGroupKey(yCatCols, k));

        const fmtAgg = cfg.yCol === "__count__" ? "count" : (cfg.yCol === "__pct__" ? "pct_total" : cfg.yAgg);
        const cells = [];
        let minVal = Infinity;
        let maxVal = -Infinity;

        xKeys.forEach((xk, xi) => {
            yKeys.forEach((yk, yi) => {
                const bucket = cellBuckets.get(`${xk}\u0000${yk}`) || [];
                const val = computeBucketValue(bucket, cfg.yCol, cfg.yAgg, rows.length);
                if (val !== null && Number.isFinite(val)) {
                    if (val < minVal) minVal = val;
                    if (val > maxVal) maxVal = val;
                }
                cells.push({
                    x: xi,
                    y: yi,
                    val: val,
                    n: bucket.length,
                    pct: rows.length > 0 ? (100.0 * bucket.length) / rows.length : 0,
                    xName: xCats[xi],
                    yName: yCats[yi]
                });
            });
        });

        const pal = SignalML.getThemePalette();
        const isDark = pal.theme === "dark";
        const lowHex = isDark ? "#1a2332" : "#e8f3ff";
        const highHex = "#0077e6";
        const span = maxVal > minVal ? (maxVal - minVal) : 1;

        const points = cells.map((c) => {
            const t = c.val === null ? 0 : (maxVal === minVal ? (c.val > 0 ? 0.75 : 0) : (c.val - minVal) / span);
            const fill = c.val === null ? pal.surface3 : interpolateColor(lowHex, highHex, t);
            const textColor = c.val === null ? pal.textMuted : (isLightRgb(fill) ? "#111113" : "#ffffff");
            return {
                x: c.x,
                y: c.y,
                val: c.val,
                n: c.n,
                pct: c.pct,
                xName: c.xName,
                yName: c.yName,
                cellFill: fill,
                cellTextColor: textColor,
                cellLabel: formatMetricValue(c.val, fmtAgg),
                marker: {
                    symbol: "square",
                    radius: 10,
                    fillColor: "rgba(0,0,0,0)",
                    lineWidth: 0
                }
            };
        });

        const yAxisLabel = cfg.yLabel.trim() || formatGroupColsLabel(yCatCols);

        state.customChartInstances[cfg.id] = Highcharts.chart(canvasEl, {
            chart: {
                type: "scatter",
                animation: false,
                events: {
                    render: function () {
                        const chart = this;
                        if (chart._hmGroup) {
                            chart._hmGroup.destroy();
                            chart._hmGroup = null;
                        }
                        const xAx = chart.xAxis && chart.xAxis[0];
                        const yAx = chart.yAxis && chart.yAxis[0];
                        const ser = chart.series && chart.series[0];
                        if (!xAx || !yAx || !ser || !ser.points) return;

                        const grp = chart.renderer.g("heatmap-cells").attr({ zIndex: 2 }).add();
                        chart._hmGroup = grp;
                        const borderStroke = SignalML.getThemePalette().surface2;
                        const showText = xCats.length * yCats.length <= 120;

                        ser.points.forEach((pt) => {
                            const x1 = xAx.toPixels(pt.x - 0.5, false);
                            const x2 = xAx.toPixels(pt.x + 0.5, false);
                            const y1 = yAx.toPixels(pt.y - 0.5, false);
                            const y2 = yAx.toPixels(pt.y + 0.5, false);
                            const rx = Math.min(x1, x2);
                            const ry = Math.min(y1, y2);
                            const rw = Math.max(2, Math.abs(x2 - x1));
                            const rh = Math.max(2, Math.abs(y2 - y1));

                            chart.renderer
                                .rect(rx, ry, rw, rh, 2)
                                .attr({
                                    fill: pt.cellFill || "#0090ff",
                                    stroke: borderStroke,
                                    "stroke-width": 1
                                })
                                .add(grp);

                            if (showText && rw >= 26 && rh >= 18) {
                                chart.renderer
                                    .text(pt.cellLabel, rx + rw / 2, ry + rh / 2 + 4)
                                    .attr({ align: "center", zIndex: 3 })
                                    .css({
                                        color: pt.cellTextColor || "#ffffff",
                                        fontSize: rw < 42 ? "10px" : "11px",
                                        fontWeight: "600",
                                        fontFamily: '"JetBrains Mono", monospace',
                                        pointerEvents: "none"
                                    })
                                    .add(grp);
                            }
                        });
                    }
                }
            },
            title: { text: cfg.title || `${getColLabel(xCol)} × ${formatGroupColsLabel(yCatCols)}`, align: "left" },
            subtitle: { text: `Cell value: ${yTitle} · N = ${rows.length.toLocaleString("en-US")}`, align: "left" },
            xAxis: {
                categories: xCats,
                min: 0,
                max: Math.max(0, xCats.length - 1),
                gridLineWidth: 0,
                title: { text: xTitle }
            },
            yAxis: {
                categories: yCats,
                min: 0,
                max: Math.max(0, yCats.length - 1),
                reversed: true,
                gridLineWidth: 0,
                title: { text: yAxisLabel }
            },
            legend: { enabled: false },
            tooltip: {
                pointFormatter: function () {
                    return `<b>${SignalML.escapeHtml(this.xName)} × ${SignalML.escapeHtml(this.yName)}</b><br/>` +
                        `${SignalML.escapeHtml(yTitle)}: <b>${SignalML.escapeHtml(this.cellLabel)}</b><br/>` +
                        `Samples: <b>${this.n}</b> (${Number(this.pct).toFixed(2)}%)`;
                }
            },
            plotOptions: {
                scatter: {
                    turboThreshold: 0,
                    states: { hover: { enabled: false } }
                }
            },
            series: [{
                name: yTitle,
                data: points,
                zIndex: 4,
                custom: {
                    academicRole: "heatmap",
                    heatmapMeta: {
                        minVal: Number.isFinite(minVal) ? minVal : null,
                        maxVal: Number.isFinite(maxVal) ? maxVal : null,
                        metricLabel: yTitle,
                        fmtAgg: fmtAgg,
                        xCount: xCats.length,
                        yCount: yCats.length
                    }
                }
            }]
        });
    }

    /* ------------------------------------------------------------------------
     * Event Binding
     * ------------------------------------------------------------------------ */

    function bindEvents() {
        document.getElementById("ca-run-select").addEventListener("change", (e) => {
            if (e.target.value) selectClusteringRun(e.target.value);
        });

        document.getElementById("ca-refresh-btn").addEventListener("click", () => {
            loadClusteringRuns();
        });

        const exportRawBtn = document.getElementById("ca-export-raw-signals-btn");
        if (exportRawBtn) {
            exportRawBtn.addEventListener("click", async () => {
                if (!state.currentRunId) {
                    SignalML.toast("Select a clustering run first", "warning");
                    return;
                }
                const cleanFilters = {};
                Object.entries(state.filters || {}).forEach(([k, v]) => {
                    if (Array.isArray(v) && v.length > 0) cleanFilters[k] = v;
                });
                const cleanExcludeFilters = {};
                Object.entries(state.excludeFilters || {}).forEach(([k, v]) => {
                    if (Array.isArray(v) && v.length > 0) cleanExcludeFilters[k] = v;
                });

                const payload = {
                    output_format: "csv",
                    signal_source: "raw",
                    filters: Object.keys(cleanFilters).length > 0 ? cleanFilters : null,
                    exclude_filters: Object.keys(cleanExcludeFilters).length > 0 ? cleanExcludeFilters : null,
                    include_ground_truth: true,
                    include_probabilities: false,
                    include_unmatched: false
                };

                exportRawBtn.disabled = true;
                try {
                    const res = await fetch(
                        `/api/lineage/clustering/${encodeURIComponent(state.currentRunId)}/export_raw_signals`,
                        {
                            method: "POST",
                            headers: { "Content-Type": "application/json" },
                            body: JSON.stringify(payload)
                        }
                    );
                    if (!res.ok) {
                        const errData = await SignalML.safeJson(res);
                        SignalML.toast(`Raw signal export failed: ${errData.detail || errData.error || res.statusText}`, "error");
                        return;
                    }
                    const blob = await res.blob();
                    const cd = res.headers.get("Content-Disposition") || "";
                    const match = /filename\*?=(?:UTF-8'')?["']?([^"';]+)["']?/i.exec(cd);
                    const filename = match ? decodeURIComponent(match[1]) : `raw_signals_clustered_${state.currentRunId.slice(0, 8)}.csv`;
                    const matchedCount = res.headers.get("X-SignalML-Matched-Count");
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
                    SignalML.toast(
                        matchedCount !== null ? `Exported ${filename} (${matchedCount} matched rows)` : `Exported ${filename}`,
                        "success"
                    );
                } catch (err) {
                    SignalML.toast(`Export error: ${err.message}`, "error");
                } finally {
                    exportRawBtn.disabled = false;
                }
            });
        }

        // Global Quick Cluster Filter Bar
        document.getElementById("ca-quick-cluster-bar").addEventListener("click", async (e) => {
            const allBtn = e.target.closest("[data-quick-cluster-all]");
            if (allBtn && !allBtn.disabled) {
                await resetGlobalClusterFilter();
                return;
            }
            const pill = e.target.closest("[data-quick-cluster]");
            if (pill) {
                await toggleGlobalCluster(pill.getAttribute("data-quick-cluster"));
            }
        });

        // Active Multi-Column Sort Order Bar (above Pivot Table)
        document.getElementById("ca-pivot-sort-bar").addEventListener("click", (e) => {
            handleSortActionClick(e);
        });

        // Pivot Summary Chart Built-in Multi-Sort & Quick Cluster/Filter Toolbar
        const pivotChartControls = document.getElementById("ca-pivot-chart-controls");
        pivotChartControls.addEventListener("click", async (e) => {
            if (handleSortActionClick(e)) return;
            const allBtn = e.target.closest("[data-quick-cluster-all]");
            if (allBtn && !allBtn.disabled) {
                await resetGlobalClusterFilter();
                return;
            }
            const pill = e.target.closest("[data-quick-cluster]");
            if (pill) {
                await toggleGlobalCluster(pill.getAttribute("data-quick-cluster"));
                return;
            }
            const openFilterBtn = e.target.closest("[data-open-filter-panel]");
            if (openFilterBtn) {
                const panel = document.getElementById("ca-filter-panel");
                if (panel) {
                    const opening = panel.style.display === "none";
                    panel.style.display = opening ? "block" : "none";
                    if (opening && typeof panel.scrollIntoView === "function") {
                        panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
                    }
                }
            }
        });

        pivotChartControls.addEventListener("change", (e) => {
            const addSortSel = e.target.closest("#ca-pivot-chart-add-sort");
            if (!addSortSel || !addSortSel.value) return;
            const colId = addSortSel.value;
            if (!state.sortRules.some((r) => r.col === colId)) {
                state.sortRules.push({
                    col: colId,
                    dir: colId.startsWith("row:") ? "asc" : "desc",
                    toggled: false
                });
            }
            addSortSel.value = "";
            renderPivotTable();
            renderPivotSummaryChart();
        });

        // Row Grouping Chips (move left/right/remove)
        document.getElementById("ca-row-cols-chips").addEventListener("click", async (e) => {
            const btn = e.target.closest("[data-action]");
            if (!btn) return;
            const action = btn.getAttribute("data-action");
            const idx = Number(btn.getAttribute("data-idx"));
            if (!Number.isInteger(idx) || idx < 0 || idx >= state.rowCols.length) return;

            if (action === "move-left" && idx > 0) {
                const tmp = state.rowCols[idx - 1];
                state.rowCols[idx - 1] = state.rowCols[idx];
                state.rowCols[idx] = tmp;
            } else if (action === "move-right" && idx < state.rowCols.length - 1) {
                const tmp = state.rowCols[idx + 1];
                state.rowCols[idx + 1] = state.rowCols[idx];
                state.rowCols[idx] = tmp;
            } else if (action === "remove" && state.rowCols.length > 1) {
                state.rowCols.splice(idx, 1);
            }
            renderRowColChips();
            await refreshPivotTable();
        });

        // Add Row Grouping Column
        document.getElementById("ca-add-row-col-select").addEventListener("change", async (e) => {
            const col = e.target.value;
            if (!col) return;
            if (!state.rowCols.includes(col)) {
                state.rowCols.push(col);
            }
            e.target.value = "";
            renderRowColChips();
            await refreshPivotTable();
        });

        // Pivot Column (Cross-Tab)
        document.getElementById("ca-col-col-select").addEventListener("change", async (e) => {
            state.colCol = e.target.value || "";
            await refreshPivotTable();
        });

        // Value Metric (Aggregation)
        document.getElementById("ca-agg-select").addEventListener("change", async (e) => {
            state.agg = e.target.value || "count";
            syncValueColEnabled();
            await refreshPivotTable();
        });

        // Numeric Value Column
        document.getElementById("ca-value-col-select").addEventListener("change", async (e) => {
            state.valueCol = e.target.value || "";
            await refreshPivotTable();
        });

        // Reset Pivot
        document.getElementById("ca-reset-pivot-btn").addEventListener("click", async () => {
            state.rowCols = (state.schema && Array.isArray(state.schema.default_row_cols) && state.schema.default_row_cols.length > 0)
                ? state.schema.default_row_cols.slice()
                : ["cluster_label"];
            state.colCol = "";
            state.agg = "count";
            state.filters = {};
            state.excludeFilters = {};
            state.sortRules = [];
            populatePivotControls();
            renderQuickClusterBar();
            renderActiveFilterChips();
            renderMetaStrip();
            await refreshPivotTable();
            renderAllCustomCharts();
        });

        // Export CSV & Copy LaTeX
        document.getElementById("ca-export-csv-btn").addEventListener("click", exportPivotCsv);
        document.getElementById("ca-copy-latex-btn").addEventListener("click", copyPivotLatex);

        // Pivot Summary Chart Mode
        document.getElementById("ca-pivot-chart-mode").addEventListener("change", (e) => {
            state.pivotChartMode = e.target.value || "grouped";
            renderPivotSummaryChart();
        });

        // Filter Panel Toggle
        document.getElementById("ca-toggle-filter-btn").addEventListener("click", () => {
            const panel = document.getElementById("ca-filter-panel");
            panel.style.display = panel.style.display === "none" ? "block" : "none";
        });

        document.getElementById("ca-filter-col-select").addEventListener("change", (e) => {
            state.filterSearchQuery = "";
            const searchInput = document.getElementById("ca-filter-search-input");
            if (searchInput) searchInput.value = "";
            renderFilterValueCheckboxes(e.target.value, false);
        });

        const filterSearchInput = document.getElementById("ca-filter-search-input");
        if (filterSearchInput) {
            filterSearchInput.addEventListener("input", (e) => {
                state.filterSearchQuery = e.target.value || "";
                const col = document.getElementById("ca-filter-col-select").value;
                if (col) renderFilterValueCheckboxes(col, true);
            });
        }

        document.getElementById("ca-filter-select-all-btn").addEventListener("click", () => {
            const col = document.getElementById("ca-filter-col-select").value;
            if (!col || !state.colMap[col]) return;
            const { matched } = getMatchingFilterValues(col);
            matched.forEach((v) => state.filterDraftSelected.add(v));
            renderFilterValueCheckboxes(col, true);
        });

        document.getElementById("ca-filter-clear-col-btn").addEventListener("click", () => {
            const col = document.getElementById("ca-filter-col-select").value;
            if (!col || !state.colMap[col]) return;
            const { matched } = getMatchingFilterValues(col);
            matched.forEach((v) => state.filterDraftSelected.delete(v));
            renderFilterValueCheckboxes(col, true);
        });

        document.getElementById("ca-filter-apply-btn").addEventListener("click", async () => {
            const col = document.getElementById("ca-filter-col-select").value;
            if (!col || !state.colMap[col]) return;
            const allDistinct = getColumnDistinctValues(col);
            let update;
            if (typeof SignalML !== "undefined" && SignalML && SignalML.ColumnFilter && typeof SignalML.ColumnFilter.computeFilterUpdate === "function") {
                update = SignalML.ColumnFilter.computeFilterUpdate(allDistinct, state.filterDraftSelected);
            } else {
                const selected = allDistinct.filter((v) => state.filterDraftSelected.has(v));
                const unchecked = allDistinct.filter((v) => !state.filterDraftSelected.has(v));
                if (unchecked.length === 0) {
                    update = { mode: "clear", values: [] };
                } else if (selected.length === 0) {
                    update = { mode: "exclude", values: allDistinct.slice() };
                } else if (unchecked.length < selected.length) {
                    update = { mode: "exclude", values: unchecked };
                } else {
                    update = { mode: "include", values: selected };
                }
            }

            if (update.mode === "clear") {
                delete state.filters[col];
                delete state.excludeFilters[col];
            } else if (update.mode === "exclude") {
                delete state.filters[col];
                state.excludeFilters[col] = update.values;
            } else {
                delete state.excludeFilters[col];
                state.filters[col] = update.values;
            }
            await onGlobalFiltersChanged();
        });

        document.getElementById("ca-filter-remove-col-btn").addEventListener("click", async () => {
            const col = document.getElementById("ca-filter-col-select").value;
            if (!col) return;
            delete state.filters[col];
            delete state.excludeFilters[col];
            await onGlobalFiltersChanged();
        });

        document.getElementById("ca-clear-all-filters-btn").addEventListener("click", async () => {
            state.filters = {};
            state.excludeFilters = {};
            await onGlobalFiltersChanged();
        });

        // Dynamic Custom Chart Workspace buttons
        document.getElementById("ca-add-chart-btn").addEventListener("click", () => {
            addCustomChart({}, true);
        });

        document.getElementById("ca-preset-errorbar-btn").addEventListener("click", () => {
            const nums = getNumericColumns();
            const targetNum = nums.find((c) => c.name === "sig_rms")?.name || nums.find((c) => c.name === "confidence")?.name || nums[0]?.name || "__count__";
            addCustomChart({
                title: `${getColLabel(targetNum)} (Mean ± SD) by Cluster`,
                chartType: "errorbar",
                xCol: "cluster_label",
                yCol: targetNum,
                yAgg: "mean",
                groupCols: []
            }, true);
        });

        document.getElementById("ca-preset-heatmap-btn").addEventListener("click", () => {
            const otherCat = getGroupableColumns().find((c) => c.kind === "categorical" && c.name !== "cluster_label")
                || getGroupableColumns().find((c) => c.name !== "cluster_label");
            const yCat = otherCat ? otherCat.name : "cluster_label";
            addCustomChart({
                title: `Cluster × ${getColLabel(yCat)} Heatmap`,
                chartType: "heatmap",
                xCol: "cluster_label",
                yCol: "__count__",
                yAgg: "mean",
                groupCols: [yCat]
            }, true);
        });

        // Re-render custom charts & pivot chart on dark/light theme toggle
        window.addEventListener("signalml:themechange", () => {
            if (state.pivotData) renderPivotSummaryChart();
            renderAllCustomCharts();
        });
    }

    document.addEventListener("DOMContentLoaded", async () => {
        bindEvents();
        if (typeof SignalML !== "undefined" && SignalML && SignalML.ready) {
            await SignalML.ready;
        }
        loadClusteringRuns();
    });
})();
