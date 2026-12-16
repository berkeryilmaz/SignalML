// Shared Column Filter Utilities (Browser IIFE + CommonJS export)

(function (root) {
    "use strict";

    var MISSING_LABEL = "(Missing)";
    var MISSING_STRINGS = {
        "": true,
        "nan": true,
        "none": true,
        "null": true,
        "na": true,
        "n/a": true,
        "<na>": true
    };

    function isMissing(v) {
        if (v === null || v === undefined) return true;
        if (typeof v === "number") return !isFinite(v);
        if (typeof v === "boolean") return false;
        var s = String(v).replace(/^\s+|\s+$/g, "").toLowerCase();
        return Boolean(MISSING_STRINGS[s]);
    }

    function toFiniteNumber(v) {
        if (isMissing(v) || typeof v === "boolean") return null;
        if (typeof v === "number") return isFinite(v) ? v : null;
        var s = String(v).replace(/^\s+|\s+$/g, "");
        if (/^[+-]?\d+,\d+(?:[eE][+-]?\d+)?$/.test(s)) {
            s = s.replace(",", ".");
        }
        var n = Number(s);
        return (typeof n === "number" && isFinite(n)) ? n : null;
    }

    function formatGroupKey(v) {
        if (isMissing(v)) return MISSING_LABEL;
        if (typeof v === "boolean") return v ? "True" : "False";
        if (typeof v === "number") {
            if (Math.floor(v) === v && isFinite(v)) return String(v);
            return Number(v.toPrecision(6)).toString();
        }
        var s = String(v).replace(/^\s+|\s+$/g, "");
        return MISSING_STRINGS[s.toLowerCase()] ? MISSING_LABEL : s;
    }

    function naturalCompare(a, b) {
        if (a === b) return 0;
        if (a === MISSING_LABEL) return 1;
        if (b === MISSING_LABEL) return -1;
        var na = toFiniteNumber(a);
        var nb = toFiniteNumber(b);
        if (na !== null && nb !== null) {
            if (na !== nb) return na - nb;
        } else if (na !== null) {
            return -1;
        } else if (nb !== null) {
            return 1;
        }
        var sa = String(a);
        var sb = String(b);
        var cmp = sa.toLowerCase().localeCompare(sb.toLowerCase());
        return cmp !== 0 ? cmp : sa.localeCompare(sb);
    }

    function defaultEscapeHtml(str) {
        if (str === null || str === undefined) return "";
        return String(str)
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#39;");
    }

    function buildGroupedColumnOptions(cols, selectedName, escapeHtmlFn, includeBlankLabel) {
        var esc = typeof escapeHtmlFn === "function" ? escapeHtmlFn : defaultEscapeHtml;
        var selectedVal = (selectedName !== undefined && selectedName !== null) ? String(selectedName) : "";
        var blankLabel = null;
        if (typeof includeBlankLabel === "string") {
            blankLabel = includeBlankLabel;
        } else if (includeBlankLabel && typeof includeBlankLabel === "object" && typeof includeBlankLabel.includeBlankLabel === "string") {
            blankLabel = includeBlankLabel.includeBlankLabel;
        }

        var groupLabels = {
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
        var groups = {};
        var groupOrder = ["clustering", "id", "identifier", "export_only", "metadata", "tabular", "signal_stats", "raw_signal_stats", "projection"];
        var list = Array.isArray(cols) ? cols : [];
        var i, c, g;

        for (i = 0; i < list.length; i++) {
            c = list[i];
            if (!c) continue;
            g = c.group || (c.kind === "id" ? "id" : "metadata");
            if (!groups[g]) {
                groups[g] = [];
                if (groupOrder.indexOf(g) === -1) {
                    groupOrder.push(g);
                }
            }
            groups[g].push(c);
        }

        var html = "";
        if (blankLabel !== null) {
            html += '<option value=""' + (selectedVal === "" ? " selected" : "") + ">" + esc(blankLabel) + "</option>";
        }
        for (i = 0; i < groupOrder.length; i++) {
            var gKey = groupOrder[i];
            var gCols = groups[gKey];
            if (!gCols || gCols.length === 0) continue;
            html += '<optgroup label="' + esc(groupLabels[gKey] || gKey) + '">';
            for (var j = 0; j < gCols.length; j++) {
                c = gCols[j];
                var sel = c.name === selectedVal ? " selected" : "";
                html += '<option value="' + esc(c.name) + '"' + sel + ">" + esc(c.label) + "</option>";
            }
            html += "</optgroup>";
        }
        return html;
    }

    function getMatchingValues(allDistinct, query, displayFn) {
        var distinct = Array.isArray(allDistinct) ? allDistinct : [];
        var q = (query === null || query === undefined ? "" : String(query)).replace(/^\s+|\s+$/g, "").toLowerCase();
        if (!q) {
            return { all: distinct, matched: distinct };
        }
        var hasDisplayFn = typeof displayFn === "function";
        var matched = [];
        for (var i = 0; i < distinct.length; i++) {
            var val = distinct[i];
            var rawLower = String(val).toLowerCase();
            var dispLower = hasDisplayFn ? String(displayFn(val)).toLowerCase() : rawLower;
            if (rawLower.indexOf(q) !== -1 || dispLower.indexOf(q) !== -1) {
                matched.push(val);
            }
        }
        return { all: distinct, matched: matched };
    }

    function computeFilterUpdate(allDistinct, draftSelectedSet) {
        var distinct = Array.isArray(allDistinct) ? allDistinct : [];
        var hasFn = draftSelectedSet && typeof draftSelectedSet.has === "function";
        var lookup = null;
        if (!hasFn && Array.isArray(draftSelectedSet)) {
            lookup = {};
            for (var k = 0; k < draftSelectedSet.length; k++) {
                lookup[String(draftSelectedSet[k])] = true;
            }
        }
        function isSelected(v) {
            if (hasFn) return draftSelectedSet.has(v);
            if (lookup) return Boolean(lookup[String(v)]);
            return false;
        }

        var selected = [];
        var unchecked = [];
        for (var i = 0; i < distinct.length; i++) {
            var v = distinct[i];
            if (isSelected(v)) {
                selected.push(v);
            } else {
                unchecked.push(v);
            }
        }

        if (unchecked.length === 0) {
            return { mode: "clear", values: [] };
        }
        if (selected.length === 0) {
            return { mode: "exclude", values: distinct.slice() };
        }
        if (unchecked.length < selected.length) {
            return { mode: "exclude", values: unchecked };
        }
        return { mode: "include", values: selected };
    }

    var ColumnFilter = {
        MISSING_LABEL: MISSING_LABEL,
        isMissing: isMissing,
        toFiniteNumber: toFiniteNumber,
        formatGroupKey: formatGroupKey,
        naturalCompare: naturalCompare,
        buildGroupedColumnOptions: buildGroupedColumnOptions,
        getMatchingValues: getMatchingValues,
        computeFilterUpdate: computeFilterUpdate
    };

    if (typeof root !== "undefined" && root) {
        if (!root.SignalML) root.SignalML = {};
        root.SignalML.ColumnFilter = ColumnFilter;
    }
    if (typeof module !== "undefined" && module.exports) {
        module.exports = ColumnFilter;
    }
})(typeof window !== "undefined" ? window : (typeof global !== "undefined" ? global : this));
