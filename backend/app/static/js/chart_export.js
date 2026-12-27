/*
 * SignalML chart export: 100% offline "Save" + "Academic Save" for every chart.
 *
 * - Highcharts (core only, no exporting module / no export server): a global
 *   hook adds a compact toolbar to every chart, including dynamically created ones.
 * - Canvas charts (e.g. #pca-3d-canvas): SignalML.ChartExport.attachCanvas().
 *
 * Everything (SVG extraction, PNG rasterisation, PDF print flow) is pure
 * client-side. No network requests are ever made from this file.
 */
(function () {
    "use strict";

    var SVG_NS = "http://www.w3.org/2000/svg";
    var XLINK_NS = "http://www.w3.org/1999/xlink";
    var CSS_DPI = 96;

    var FONT_STACKS = {
        serif: '"Times New Roman", Times, Georgia, serif',
        sans: "Arial, Helvetica, sans-serif"
    };

    var PRESETS = {
        ieee1: { label: "IEEE Single Column (3.5 \u00d7 2.6 in)", w: 3.5, h: 2.6 },
        ieee2: { label: "IEEE Double Column (7.16 \u00d7 3.8 in)", w: 7.16, h: 3.8 },
        nature: { label: "Nature Full Width (7.2 \u00d7 4.2 in)", w: 7.2, h: 4.2 },
        els1: { label: "Elsevier Single (3.54 \u00d7 2.6 in)", w: 3.54, h: 2.6 },
        els2: { label: "Elsevier Double (7.48 \u00d7 4.0 in)", w: 7.48, h: 4.0 },
        custom: { label: "Custom size", w: 5, h: 3.5 }
    };

    var PALETTES = {
        okabe: {
            label: "Okabe-Ito Colorblind-Safe",
            colors: ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#56B4E9", "#CC79A7", "#F0E442", "#000000"]
        },
        contrast: {
            label: "High-Contrast Print",
            colors: ["#000000", "#D00000", "#0000CC", "#007A00", "#8000A0", "#E67300", "#006E7F", "#7A4B00"]
        },
        gray: {
            label: "Grayscale + Dash Styles/Markers (B&W print)",
            colors: ["#000000", "#6e6e6e", "#b0b0b0", "#303030", "#8c8c8c", "#cfcfcf", "#505050", "#a0a0a0"]
        },
        original: { label: "Keep Original", colors: null }
    };
    var GRAY_DASHES = ["Solid", "Dash", "ShortDot", "LongDash", "DashDot", "ShortDash", "Dot", "LongDashDot"];
    var GRAY_MARKERS = ["circle", "square", "diamond", "triangle", "triangle-down", "circle", "square", "diamond"];
    var LINE_TYPES = { line: 1, spline: 1, area: 1, areaspline: 1, arearange: 1, areasplinerange: 1, stepline: 1 };
    var LINE_WIDTHS = ["auto", 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 3.5, 4];

    function S() {
        return (typeof SignalML !== "undefined") ? SignalML : (window.SignalML = window.SignalML || {});
    }

    /* ------------------------------------------------------------------ utils */

    function escXml(s) {
        return String(s == null ? "" : s)
            .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;");
    }

    function num(n) {
        return String(Math.round(n * 100) / 100);
    }

    function plainText(html) {
        if (html == null) return "";
        var d = document.createElement("div");
        d.innerHTML = String(html).replace(/<br\s*\/?>/gi, " ");
        return (d.textContent || "").trim();
    }

    function slug(s) {
        var out = String(s || "chart").toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "");
        return out.slice(0, 60) || "chart";
    }

    function themeBg() {
        try {
            var p = S().getThemePalette ? S().getThemePalette() : null;
            if (p && p.surface1) return p.surface1;
        } catch (e) { /* ignore */ }
        return "#111113";
    }

    function isOpaque(c) {
        if (!c || c === "transparent") return false;
        var m = /^rgba?\(([^)]+)\)$/.exec(c);
        if (m) {
            var parts = m[1].split(",");
            if (parts.length === 4 && parseFloat(parts[3]) < 0.99) return false;
        }
        return true;
    }

    /** Opaque background that the chart currently sits on (walks up the DOM), else the theme palette. */
    function resolveBackground(el) {
        var node = el;
        while (node && node.nodeType === 1) {
            var bg = window.getComputedStyle(node).backgroundColor;
            if (isOpaque(bg)) return bg;
            node = node.parentElement;
        }
        return themeBg();
    }

    function downloadBlob(blob, filename) {
        var url = URL.createObjectURL(blob);
        var a = document.createElement("a");
        a.href = url;
        a.download = filename;
        a.style.display = "none";
        document.body.appendChild(a);
        a.click();
        setTimeout(function () {
            if (a.parentNode) a.parentNode.removeChild(a);
            URL.revokeObjectURL(url);
        }, 1500);
    }

    var toastTimer = null;
    function toast(msg, isError) {
        var el = document.getElementById("cex-toast");
        if (!el) {
            el = document.createElement("div");
            el.id = "cex-toast";
            el.className = "cex-toast";
            el.setAttribute("role", "status");
            document.body.appendChild(el);
        }
        el.textContent = msg;
        el.classList.toggle("is-error", !!isError);
        el.classList.add("is-visible");
        clearTimeout(toastTimer);
        toastTimer = setTimeout(function () { el.classList.remove("is-visible"); }, isError ? 5000 : 2200);
    }

    /* ----------------------------------------------------- PNG (+ pHYs / DPI) */

    var crcTable = null;
    function crc32(bytes) {
        if (!crcTable) {
            crcTable = new Uint32Array(256);
            for (var n = 0; n < 256; n++) {
                var c = n;
                for (var k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
                crcTable[n] = c >>> 0;
            }
        }
        var crc = 0xffffffff;
        for (var i = 0; i < bytes.length; i++) crc = crcTable[(crc ^ bytes[i]) & 0xff] ^ (crc >>> 8);
        return (crc ^ 0xffffffff) >>> 0;
    }

    /** Embed a pHYs chunk so image editors / LaTeX see the true DPI. */
    function pngWithDpi(blob, dpi) {
        return blob.arrayBuffer().then(function (buf) {
            var src = new Uint8Array(buf);
            if (src.length < 33 || src[1] !== 0x50) return blob;
            var ppm = Math.round(dpi / 0.0254);
            var chunk = new Uint8Array(21);
            var dv = new DataView(chunk.buffer);
            dv.setUint32(0, 9);
            chunk.set([0x70, 0x48, 0x59, 0x73], 4); // "pHYs"
            dv.setUint32(8, ppm);
            dv.setUint32(12, ppm);
            chunk[16] = 1; // metres
            dv.setUint32(17, crc32(chunk.subarray(4, 17)));
            var out = new Uint8Array(src.length + chunk.length);
            out.set(src.subarray(0, 33), 0);
            out.set(chunk, 33);
            out.set(src.subarray(33), 33 + chunk.length);
            return new Blob([out], { type: "image/png" });
        }).catch(function () { return blob; });
    }

    function svgToPngBlob(svgString, widthPx, heightPx, scale, bg) {
        return new Promise(function (resolve, reject) {
            var img = new Image();
            img.onload = function () {
                try {
                    var cw = Math.max(1, Math.round(widthPx * scale));
                    var ch = Math.max(1, Math.round(heightPx * scale));
                    var cv = document.createElement("canvas");
                    cv.width = cw;
                    cv.height = ch;
                    var ctx = cv.getContext("2d");
                    ctx.fillStyle = bg || "#FFFFFF";
                    ctx.fillRect(0, 0, cw, ch);
                    ctx.imageSmoothingEnabled = true;
                    ctx.imageSmoothingQuality = "high";
                    ctx.drawImage(img, 0, 0, cw, ch);
                    cv.toBlob(function (b) {
                        if (b) resolve(b); else reject(new Error("PNG encoding failed"));
                    }, "image/png");
                } catch (e) { reject(e); }
            };
            img.onerror = function () { reject(new Error("Could not rasterise SVG")); };
            img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svgString);
        });
    }

    /* ----------------------------------------------- SVG extraction (offline) */

    /**
     * Serialise a Highcharts-rendered <svg> into a clean standalone SVG string.
     * opts: {widthPx, heightPx, background, widthAttr, heightAttr}
     */
    function serializeSvg(svgEl, opts) {
        var clone = svgEl.cloneNode(true);
        var junk = clone.querySelectorAll(
            ".highcharts-tooltip, .highcharts-button, .highcharts-credits, .highcharts-crosshair, .highcharts-label-box.highcharts-tooltip-box"
        );
        for (var i = 0; i < junk.length; i++) {
            if (junk[i].parentNode) junk[i].parentNode.removeChild(junk[i]);
        }
        var w = opts.widthPx, h = opts.heightPx;
        clone.setAttribute("xmlns", SVG_NS);
        clone.setAttribute("xmlns:xlink", XLINK_NS);
        clone.setAttribute("version", "1.1");
        clone.setAttribute("viewBox", "0 0 " + num(w) + " " + num(h));
        clone.setAttribute("width", opts.widthAttr || num(w));
        clone.setAttribute("height", opts.heightAttr || num(h));
        clone.removeAttribute("aria-hidden");
        var st = clone.getAttribute("style") || "";
        st = st.replace(/(^|;)\s*(cursor|user-select|-webkit-[a-z-]+|-moz-[a-z-]+|touch-action)\s*:[^;]*/gi, "$1")
            .replace(/;;+/g, ";").replace(/^;/, "");
        if (st) clone.setAttribute("style", st); else clone.removeAttribute("style");

        var bgRect = document.createElementNS(SVG_NS, "rect");
        bgRect.setAttribute("x", "0");
        bgRect.setAttribute("y", "0");
        bgRect.setAttribute("width", num(w));
        bgRect.setAttribute("height", num(h));
        bgRect.setAttribute("fill", opts.background || "#FFFFFF");
        var ref = null;
        for (var c = clone.firstChild; c; c = c.nextSibling) {
            var n = c.nodeName.toLowerCase();
            if (n !== "desc" && n !== "defs" && n !== "title") { ref = c; break; }
        }
        clone.insertBefore(bgRect, ref);
        return '<?xml version="1.0" encoding="UTF-8" standalone="no"?>\n' + new XMLSerializer().serializeToString(clone);
    }

    function chartSvgElement(chart) {
        return chart && chart.container ? chart.container.querySelector("svg") : null;
    }

    /* ----------------------------------------------------- 1-click Save (2x) */

    function quickSaveChart(chart) {
        try {
            var svgEl = chartSvgElement(chart);
            if (!svgEl) throw new Error("Chart has no rendered SVG");
            var w = chart.chartWidth || svgEl.clientWidth || 600;
            var h = chart.chartHeight || svgEl.clientHeight || 400;
            var bg = resolveBackground(chart.renderTo || chart.container);
            var svg = serializeSvg(svgEl, { widthPx: w, heightPx: h, background: bg });
            svgToPngBlob(svg, w, h, 2, bg).then(function (blob) {
                return pngWithDpi(blob, 192);
            }).then(function (blob) {
                downloadBlob(blob, chartBaseName(chart) + ".png");
                toast("Saved " + chartBaseName(chart) + ".png");
            }).catch(function (e) { toast("Save failed: " + (e && e.message || e), true); });
        } catch (e) {
            toast("Save failed: " + (e && e.message || e), true);
        }
    }

    function chartBaseName(chart) {
        var t = chart.title && chart.title.textStr ? plainText(chart.title.textStr) : "";
        var id = chart.renderTo && chart.renderTo.id ? chart.renderTo.id : "";
        return slug(t || id || "chart");
    }

    function quickSaveCanvas(canvas, spec) {
        try {
            var cssW = canvas.clientWidth || Math.round(canvas.width / (window.devicePixelRatio || 1));
            var cssH = canvas.clientHeight || Math.round(canvas.height / (window.devicePixelRatio || 1));
            var cw = Math.max(canvas.width, cssW * 2);
            var ch = Math.max(canvas.height, cssH * 2);
            var cv = document.createElement("canvas");
            cv.width = cw;
            cv.height = ch;
            var ctx = cv.getContext("2d");
            ctx.fillStyle = resolveBackground(canvas);
            ctx.fillRect(0, 0, cw, ch);
            ctx.imageSmoothingQuality = "high";
            ctx.drawImage(canvas, 0, 0, cw, ch);
            cv.toBlob(function (b) {
                if (!b) { toast("Save failed", true); return; }
                pngWithDpi(b, 192).then(function (blob) {
                    var name = slug((spec && spec.filename) || canvas.id || "canvas");
                    downloadBlob(blob, name + ".png");
                    toast("Saved " + name + ".png");
                });
            }, "image/png");
        } catch (e) {
            toast("Save failed: " + (e && e.message || e), true);
        }
    }

    /* ---------------------------- Publication render: Highcharts (hidden clone) */

    function toArray(v) {
        if (v == null) return [{}];
        return Array.isArray(v) ? v : [v];
    }

    function zipSeriesData(s) {
        var xs = s.xData || [], ys = s.yData || [], out = [];
        for (var i = 0; i < ys.length; i++) out.push([xs[i], ys[i]]);
        return out;
    }

    function stripPointColors(data) {
        return data.map(function (p) {
            if (p && typeof p === "object" && !Array.isArray(p)) {
                var q = Object.assign({}, p);
                delete q.color;
                delete q.events;
                return q;
            }
            return p;
        });
    }

    function isPrimaryStatRole(role) {
        return role === "mean" || role === "median" || role === "mode";
    }

    function resolveAcademicRole(so, s) {
        var role = (so && so.custom && so.custom.academicRole) ||
            (s && s.options && s.options.custom && s.options.custom.academicRole) || null;
        if (role) return role;
        var nm = String((so && so.name) || (s && s.name) || "");
        if (/\+1\u03c3/.test(nm)) return "std_upper";
        if (/-1\u03c3/.test(nm)) return "std_lower";
        if (/Group Median|\bMedian\b/i.test(nm)) return "median";
        if (/Group Mode|\bMode\b/i.test(nm)) return "mode";
        if (/Group Mean|\bMean\b/i.test(nm)) return "mean";
        return null;
    }

    function resolveAcademicGroupKey(so, s) {
        var gk = (so && so.custom && so.custom.academicGroupKey) ||
            (s && s.options && s.options.custom && s.options.custom.academicGroupKey);
        return (gk != null && gk !== "") ? String(gk) : "__default__";
    }

    function extractXYPairs(data) {
        var out = [];
        for (var i = 0; i < data.length; i++) {
            var p = data[i];
            if (Array.isArray(p) && p.length >= 2) {
                out.push([Number(p[0]), Number(p[1])]);
            } else if (p && typeof p === "object") {
                out.push([Number(p.x != null ? p.x : i), Number(p.y)]);
            } else if (typeof p === "number") {
                out.push([i, p]);
            }
        }
        return out;
    }

    var stdBandClipSeq = 0;

    function injectStdBandsIntoSvg(clone, svgEl, bands) {
        if (!clone || !svgEl || !bands || !bands.length) return;
        var xAxis = clone.xAxis && clone.xAxis[0];
        var yAxis = clone.yAxis && clone.yAxis[0];
        if (!xAxis || !yAxis || typeof xAxis.toPixels !== "function" || typeof yAxis.toPixels !== "function") return;

        var seriesGroup = svgEl.querySelector(".highcharts-series-group") || svgEl;
        var defs = svgEl.querySelector("defs");
        if (!defs) {
            defs = document.createElementNS(SVG_NS, "defs");
            svgEl.insertBefore(defs, svgEl.firstChild || null);
        }

        var clipId = "cex-std-clip-" + (++stdBandClipSeq);
        var clipPath = document.createElementNS(SVG_NS, "clipPath");
        clipPath.setAttribute("id", clipId);
        var clipRect = document.createElementNS(SVG_NS, "rect");
        clipRect.setAttribute("x", num(clone.plotLeft || 0));
        clipRect.setAttribute("y", num(clone.plotTop || 0));
        clipRect.setAttribute("width", num(clone.plotWidth || 0));
        clipRect.setAttribute("height", num(clone.plotHeight || 0));
        clipPath.appendChild(clipRect);
        defs.appendChild(clipPath);

        for (var b = 0; b < bands.length; b++) {
            var band = bands[b];
            var upperPts = [];
            var rawUpper = band.upper || [];
            for (var i = 0; i < rawUpper.length; i++) {
                var up = rawUpper[i];
                if (!up || !isFinite(up[0]) || !isFinite(up[1])) continue;
                var ux = xAxis.toPixels(up[0], false);
                var uy = yAxis.toPixels(up[1], false);
                if (isFinite(ux) && isFinite(uy)) upperPts.push([ux, uy]);
            }
            var lowerPts = [];
            var rawLower = band.lower || [];
            for (var j = 0; j < rawLower.length; j++) {
                var lp = rawLower[j];
                if (!lp || !isFinite(lp[0]) || !isFinite(lp[1])) continue;
                var lx = xAxis.toPixels(lp[0], false);
                var ly = yAxis.toPixels(lp[1], false);
                if (isFinite(lx) && isFinite(ly)) lowerPts.push([lx, ly]);
            }
            if (!upperPts.length || !lowerPts.length) continue;

            var cmds = [];
            for (var u = 0; u < upperPts.length; u++) {
                cmds.push((u === 0 ? "M " : "L ") + num(upperPts[u][0]) + " " + num(upperPts[u][1]));
            }
            for (var l = lowerPts.length - 1; l >= 0; l--) {
                cmds.push("L " + num(lowerPts[l][0]) + " " + num(lowerPts[l][1]));
            }
            cmds.push("Z");

            var pathEl = document.createElementNS(SVG_NS, "path");
            pathEl.setAttribute("class", "cex-std-band");
            pathEl.setAttribute("d", cmds.join(" "));
            pathEl.setAttribute("fill", band.fill || "#808080");
            pathEl.setAttribute("fill-opacity", String(band.fillOpacity != null ? band.fillOpacity : 0.22));
            pathEl.setAttribute("stroke", "none");
            pathEl.setAttribute("clip-path", "url(#" + clipId + ")");
            seriesGroup.insertBefore(pathEl, seriesGroup.firstChild || null);
        }
    }

    var heatmapClipSeq = 0;

    var HEATMAP_RAMPS = {
        okabe: ["#F2F8FC", "#0072B2"],
        contrast: ["#F5F5F5", "#0000A8"],
        gray: ["#F7F7F7", "#1A1A1A"],
        original: ["#EBF4FF", "#0077E6"]
    };

    function hexToRgb(hex) {
        var h = String(hex || "#000000").replace(/^#/, "");
        if (h.length === 3) {
            h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2];
        }
        var n = parseInt(h, 16);
        if (isNaN(n)) return [0, 0, 0];
        return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
    }

    function lerpHex(hexA, hexB, t) {
        var c = Math.max(0, Math.min(1, isFinite(t) ? t : 0));
        var a = hexToRgb(hexA);
        var b = hexToRgb(hexB);
        var r = Math.round(a[0] + (b[0] - a[0]) * c);
        var g = Math.round(a[1] + (b[1] - a[1]) * c);
        var bl = Math.round(a[2] + (b[2] - a[2]) * c);
        return "#" +
            (r < 16 ? "0" : "") + r.toString(16) +
            (g < 16 ? "0" : "") + g.toString(16) +
            (bl < 16 ? "0" : "") + bl.toString(16);
    }

    function isLightColor(hex) {
        var rgb = hexToRgb(hex);
        var lum = (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]) / 255;
        return lum >= 0.58;
    }

    function isHeatmapSeries(so, s, data) {
        if (resolveAcademicRole(so, s) === "heatmap") return true;
        if (s && s.type === "scatter" && Array.isArray(data)) {
            for (var i = 0; i < data.length; i++) {
                var pt = data[i];
                if (pt && typeof pt === "object" && pt.cellFill != null && pt.cellLabel != null) {
                    return true;
                }
            }
        }
        return false;
    }

    function injectHeatmapIntoSvg(clone, svgEl, hm) {
        if (!clone || !svgEl || !hm || !Array.isArray(hm.points) || !hm.points.length) return;
        var xAxis = clone.xAxis && clone.xAxis[0];
        var yAxis = clone.yAxis && clone.yAxis[0];
        if (!xAxis || !yAxis || typeof xAxis.toPixels !== "function" || typeof yAxis.toPixels !== "function") return;

        var plotLeft = clone.plotLeft || 0;
        var plotTop = clone.plotTop || 0;
        var plotWidth = clone.plotWidth || 0;
        var plotHeight = clone.plotHeight || 0;

        var defs = svgEl.querySelector("defs");
        if (!defs) {
            defs = document.createElementNS(SVG_NS, "defs");
            svgEl.insertBefore(defs, svgEl.firstChild || null);
        }

        var seq = ++heatmapClipSeq;
        var clipId = "cex-hm-clip-" + seq;
        var clipPath = document.createElementNS(SVG_NS, "clipPath");
        clipPath.setAttribute("id", clipId);
        var clipRect = document.createElementNS(SVG_NS, "rect");
        clipRect.setAttribute("x", num(plotLeft));
        clipRect.setAttribute("y", num(plotTop));
        clipRect.setAttribute("width", num(plotWidth));
        clipRect.setAttribute("height", num(plotHeight));
        clipPath.appendChild(clipRect);
        defs.appendChild(clipPath);

        var ramp = HEATMAP_RAMPS[hm.palette] || HEATMAP_RAMPS.okabe;
        var lowHex = ramp[0];
        var highHex = ramp[1];
        var hasRange = hm.minVal != null && hm.maxVal != null && isFinite(hm.minVal) && isFinite(hm.maxVal);
        var span = (hasRange && hm.maxVal > hm.minVal) ? (hm.maxVal - hm.minVal) : 1;
        var baseFontPx = hm.fontPx || 12;
        var fontFamily = hm.fontFamily || FONT_STACKS.serif;
        var showText = hm.points.length <= 120;

        var cellGroup = document.createElementNS(SVG_NS, "g");
        cellGroup.setAttribute("class", "cex-heatmap-cells");
        cellGroup.setAttribute("clip-path", "url(#" + clipId + ")");

        for (var i = 0; i < hm.points.length; i++) {
            var pt = hm.points[i];
            if (!pt || typeof pt !== "object") continue;

            var x1 = xAxis.toPixels(pt.x - 0.5, false);
            var x2 = xAxis.toPixels(pt.x + 0.5, false);
            var y1 = yAxis.toPixels(pt.y - 0.5, false);
            var y2 = yAxis.toPixels(pt.y + 0.5, false);

            if (hm.xCount <= 1 || !isFinite(x1) || !isFinite(x2) || Math.abs(x2 - x1) < 1) {
                x1 = plotLeft;
                x2 = plotLeft + plotWidth;
            }
            if (hm.yCount <= 1 || !isFinite(y1) || !isFinite(y2) || Math.abs(y2 - y1) < 1) {
                y1 = plotTop;
                y2 = plotTop + plotHeight;
            }

            var rx = Math.min(x1, x2);
            var ry = Math.min(y1, y2);
            var rw = Math.max(1, Math.abs(x2 - x1));
            var rh = Math.max(1, Math.abs(y2 - y1));

            var isMissing = pt.val == null || !isFinite(pt.val);
            var fill, textFill;
            if (isMissing) {
                fill = "#F0F0F0";
                textFill = "#666666";
            } else {
                var nv = Number(pt.val);
                var t = !hasRange ? 0.5 : (hm.maxVal === hm.minVal ? (nv > 0 ? 0.75 : 0) : (nv - hm.minVal) / span);
                fill = lerpHex(lowHex, highHex, t);
                textFill = isLightColor(fill) ? "#000000" : "#FFFFFF";
            }

            var rectEl = document.createElementNS(SVG_NS, "rect");
            rectEl.setAttribute("x", num(rx));
            rectEl.setAttribute("y", num(ry));
            rectEl.setAttribute("width", num(rw));
            rectEl.setAttribute("height", num(rh));
            rectEl.setAttribute("fill", fill);
            rectEl.setAttribute("stroke", "#FFFFFF");
            rectEl.setAttribute("stroke-width", "0.8");
            cellGroup.appendChild(rectEl);

            if (showText && rw >= 16 && rh >= 11) {
                var label = pt.cellLabel != null ? String(pt.cellLabel) : (isMissing ? "\u2014" : fmtTick(Number(pt.val)));
                var fontSize = Math.min(baseFontPx * 0.9, rw < 34 ? 8 : baseFontPx * 0.9);
                var textEl = document.createElementNS(SVG_NS, "text");
                textEl.setAttribute("x", num(rx + rw / 2));
                textEl.setAttribute("y", num(ry + rh / 2));
                textEl.setAttribute("text-anchor", "middle");
                textEl.setAttribute("dominant-baseline", "central");
                textEl.setAttribute("fill", textFill);
                textEl.setAttribute("font-family", fontFamily);
                textEl.setAttribute("font-size", num(fontSize) + "px");
                textEl.setAttribute("font-weight", "600");
                textEl.textContent = label;
                cellGroup.appendChild(textEl);
            }
        }

        var seriesGroup = svgEl.querySelector(".highcharts-series-group") || svgEl;
        seriesGroup.appendChild(cellGroup);

        if (hm.showColorbar && hasRange) {
            var gradId = "cex-hm-grad-" + seq;
            var grad = document.createElementNS(SVG_NS, "linearGradient");
            grad.setAttribute("id", gradId);
            grad.setAttribute("x1", "0");
            grad.setAttribute("y1", "1");
            grad.setAttribute("x2", "0");
            grad.setAttribute("y2", "0");

            var stop0 = document.createElementNS(SVG_NS, "stop");
            stop0.setAttribute("offset", "0%");
            stop0.setAttribute("stop-color", lowHex);
            grad.appendChild(stop0);

            var stop1 = document.createElementNS(SVG_NS, "stop");
            stop1.setAttribute("offset", "100%");
            stop1.setAttribute("stop-color", highHex);
            grad.appendChild(stop1);
            defs.appendChild(grad);

            var cbGroup = document.createElementNS(SVG_NS, "g");
            cbGroup.setAttribute("class", "cex-heatmap-colorbar");

            var barX = plotLeft + plotWidth + 10;
            var barW = 12;
            var barRect = document.createElementNS(SVG_NS, "rect");
            barRect.setAttribute("x", num(barX));
            barRect.setAttribute("y", num(plotTop));
            barRect.setAttribute("width", num(barW));
            barRect.setAttribute("height", num(plotHeight));
            barRect.setAttribute("fill", "url(#" + gradId + ")");
            barRect.setAttribute("stroke", "#000000");
            barRect.setAttribute("stroke-width", "0.8");
            cbGroup.appendChild(barRect);

            var midVal = (hm.minVal + hm.maxVal) / 2;
            var ticks = [
                { val: hm.maxVal, y: plotTop, baseline: "hanging" },
                { val: midVal, y: plotTop + plotHeight / 2, baseline: "central" },
                { val: hm.minVal, y: plotTop + plotHeight, baseline: "auto" }
            ];
            var tickFontPx = baseFontPx * 0.85;
            for (var ti = 0; ti < ticks.length; ti++) {
                var tk = ticks[ti];
                var lineEl = document.createElementNS(SVG_NS, "line");
                lineEl.setAttribute("x1", num(barX + barW));
                lineEl.setAttribute("y1", num(tk.y));
                lineEl.setAttribute("x2", num(barX + barW + 3));
                lineEl.setAttribute("y2", num(tk.y));
                lineEl.setAttribute("stroke", "#000000");
                lineEl.setAttribute("stroke-width", "0.8");
                cbGroup.appendChild(lineEl);

                var lblEl = document.createElementNS(SVG_NS, "text");
                lblEl.setAttribute("x", num(barX + barW + 5));
                lblEl.setAttribute("y", num(tk.y));
                lblEl.setAttribute("text-anchor", "start");
                lblEl.setAttribute("dominant-baseline", tk.baseline);
                lblEl.setAttribute("fill", "#000000");
                lblEl.setAttribute("font-family", fontFamily);
                lblEl.setAttribute("font-size", num(tickFontPx) + "px");
                lblEl.textContent = fmtTick(tk.val);
                cbGroup.appendChild(lblEl);
            }

            svgEl.appendChild(cbGroup);
        }
    }

    function buildCloneOptions(chart, o, widthPx, heightPx) {
        var H = Highcharts;
        var u = chart.userOptions || {};
        var fpx = o.fontPt * CSS_DPI / 72;
        var ff = FONT_STACKS[o.font] || FONT_STACKS.serif;
        var pal = PALETTES[o.palette] && PALETTES[o.palette].colors;
        var gray = o.palette === "gray";
        var customLw = (o.lineWidth != null && o.lineWidth !== "auto" && o.lineWidth !== "" &&
            isFinite(Number(o.lineWidth)) && Number(o.lineWidth) > 0) ? Number(o.lineWidth) : null;

        var base = H.merge({}, u);
        delete base.responsive;
        delete base.navigation;
        delete base.annotations;
        base.chart = base.chart || {};
        ["margin", "marginTop", "marginBottom", "marginLeft", "marginRight", "events", "renderTo",
            "scrollablePlotArea", "zooming", "zoomType", "panning", "panKey", "animation", "plotBackgroundImage"
        ].forEach(function (k) { delete base.chart[k]; });

        var textStyle = { color: "#000000", fontFamily: ff, fontSize: fpx + "px", fontWeight: "normal", textOutline: "none" };

        base.chart = H.merge(base.chart, {
            width: Math.round(widthPx),
            height: Math.round(heightPx),
            backgroundColor: "#FFFFFF",
            plotBackgroundColor: "#FFFFFF",
            borderWidth: 0,
            borderRadius: 0,
            plotShadow: false,
            shadow: false,
            animation: false,
            spacingTop: o._isGridCell ? 4 : 8,
            spacingRight: o._isGridCell ? 6 : 10,
            spacingBottom: o._isGridCell ? 4 : 6,
            spacingLeft: o._isGridCell ? 4 : 6,
            plotBorderWidth: o.frame ? 1 : 0,
            plotBorderColor: "#000000",
            style: { fontFamily: ff, fontSize: fpx + "px", color: "#000000" }
        });

        base.title = H.merge(base.title || {}, {
            text: o.title || "",
            style: H.merge(textStyle, { fontSize: (fpx * (o._isGridCell ? 1.02 : 1.15)) + "px", fontWeight: "bold" })
        });
        base.subtitle = H.merge(base.subtitle || {}, {
            text: o.subtitle || "",
            style: H.merge(textStyle, { fontSize: fpx + "px" })
        });
        if (!o.title) base.title.text = "";
        if (!o.subtitle) base.subtitle.text = "";

        var axisOverride = function (a, labelText, hasLabel) {
            var ax = H.merge({}, a || {}, {
                lineColor: "#000000", lineWidth: 1,
                tickColor: "#000000", tickWidth: 1, tickLength: 4,
                minorTickColor: "#000000",
                gridLineWidth: o.grid ? 0.5 : 0,
                gridLineColor: "#cccccc",
                gridLineDashStyle: "Dash",
                minorGridLineWidth: 0,
                labels: { style: H.merge(textStyle, { fontSize: (fpx * 0.92) + "px" }) },
                title: { style: textStyle }
            });
            if (hasLabel) {
                ax.title.text = labelText || "";
                ax.title.enabled = !!labelText;
            }
            return ax;
        };
        var liveX = (chart.xAxis && chart.xAxis.length)
            ? chart.xAxis.map(function (ax) { return ax.userOptions || {}; })
            : toArray(u.xAxis);
        var liveY = (chart.yAxis && chart.yAxis.length)
            ? chart.yAxis.map(function (ax) { return ax.userOptions || {}; })
            : toArray(u.yAxis);
        base.xAxis = liveX.map(function (a, i) { return axisOverride(a, o.xLabel, i === 0); });
        base.yAxis = liveY.map(function (a, i) { return axisOverride(a, o.yLabel, i === 0); });
        if (o._sharedXRange && base.xAxis && base.xAxis[0] && !base.xAxis[0].categories) {
            base.xAxis[0].min = o._sharedXRange[0];
            base.xAxis[0].max = o._sharedXRange[1];
            base.xAxis[0].startOnTick = false;
            base.xAxis[0].endOnTick = false;
        }
        if (o._sharedYRange && base.yAxis && base.yAxis[0]) {
            base.yAxis[0].min = o._sharedYRange[0];
            base.yAxis[0].max = o._sharedYRange[1];
            base.yAxis[0].startOnTick = false;
            base.yAxis[0].endOnTick = false;
        }

        var legendOpt = { itemStyle: textStyle, itemHoverStyle: textStyle, itemHiddenStyle: { color: "#999999" },
            backgroundColor: "#FFFFFF", borderWidth: 0, floating: false, x: 0, y: 0, shadow: false };
        if (o.legend === "hidden") {
            legendOpt.enabled = false;
        } else {
            legendOpt.enabled = true;
            if (o.legend === "top") { legendOpt.align = "center"; legendOpt.verticalAlign = "top"; legendOpt.layout = "horizontal"; }
            else if (o.legend === "right") { legendOpt.align = "right"; legendOpt.verticalAlign = "middle"; legendOpt.layout = "vertical"; }
            else { legendOpt.align = "center"; legendOpt.verticalAlign = "bottom"; legendOpt.layout = "horizontal"; }
        }
        base.legend = H.merge(base.legend || {}, legendOpt);

        base.plotOptions = H.merge(base.plotOptions || {}, {
            series: {
                turboThreshold: 0,
                animation: false,
                enableMouseTracking: false,
                shadow: false,
                states: { hover: { enabled: false }, inactive: { enabled: false } },
                dataLabels: { style: textStyle }
            }
        });
        base.tooltip = { enabled: false };
        base.credits = { enabled: false };
        base.exporting = { enabled: false };
        base.accessibility = { enabled: false };
        if (pal) base.colors = pal.slice();

        var liveSeries = (chart.series || []).filter(function (s) {
            return s && s.visible !== false && !(s.options && s.options.isInternal) &&
                !(s.options && /navigator/i.test(String(s.options.id || "")));
        });

        var groupKeys = [];
        var groupMap = {};
        liveSeries.forEach(function (s) {
            var uo = s.userOptions || {};
            var r = resolveAcademicRole(uo, s);
            if (!r) return;
            var gk = resolveAcademicGroupKey(uo, s);
            var info = groupMap[gk];
            if (!info) {
                info = {
                    key: gk,
                    idx: groupKeys.length,
                    hasStdUpper: false,
                    hasStdLower: false,
                    statRoles: [],
                    originalMeanColor: null,
                    fallbackColor: null,
                    stdUpperData: null,
                    stdLowerData: null
                };
                groupMap[gk] = info;
                groupKeys.push(gk);
            }
            if (r === "std_upper") info.hasStdUpper = true;
            else if (r === "std_lower") info.hasStdLower = true;
            else if (isPrimaryStatRole(r)) {
                if (info.statRoles.indexOf(r) === -1) info.statRoles.push(r);
                if (!info.originalMeanColor) {
                    info.originalMeanColor = uo.color || s.color || null;
                }
            } else if (!info.fallbackColor) {
                info.fallbackColor = uo.color || s.color || null;
            }
        });

        var isMultiGroup = groupKeys.length > 1;
        var singleInfo = groupKeys.length === 1 ? groupMap[groupKeys[0]] : null;
        var singleHasStdPair = singleInfo ? (singleInfo.hasStdUpper && singleInfo.hasStdLower) : false;
        var singleOriginalMeanColor = singleInfo ? (singleInfo.originalMeanColor || singleInfo.fallbackColor) : null;
        var paletteIdx = 0;
        var heatmapSpec = null;

        base.series = liveSeries.map(function (s) {
            var so = H.merge({}, s.userOptions || {});
            delete so.events;
            delete so.index;
            if (so.point) delete so.point.events;
            so.type = s.type;
            so.visible = true;
            so.animation = false;
            var data = (s.options && s.options.data && s.options.data.length)
                ? Array.prototype.slice.call(s.options.data) : zipSeriesData(s);
            var role = resolveAcademicRole(so, s);
            var gInfo = role ? groupMap[resolveAcademicGroupKey(so, s)] : null;
            var gIdx = gInfo ? gInfo.idx : 0;
            var groupHasStdPair = isMultiGroup ? (gInfo ? (gInfo.hasStdUpper && gInfo.hasStdLower) : false) : singleHasStdPair;
            var groupOriginalColor = (gInfo && (gInfo.originalMeanColor || gInfo.fallbackColor)) || so.color || null;

            if (isHeatmapSeries(so, s, data)) {
                var hmMeta = (so.custom && so.custom.heatmapMeta) ||
                    (s.options && s.options.custom && s.options.custom.heatmapMeta) || {};
                var hasMetaMin = hmMeta.minVal != null && isFinite(hmMeta.minVal);
                var hasMetaMax = hmMeta.maxVal != null && isFinite(hmMeta.maxVal);
                var scanMin = Infinity;
                var scanMax = -Infinity;
                var maxXIdx = -1;
                var maxYIdx = -1;
                var hmPoints = [];
                for (var hi = 0; hi < data.length; hi++) {
                    var hp = data[hi];
                    if (!hp || typeof hp !== "object") continue;
                    hmPoints.push(hp);
                    if (hp.val != null && isFinite(hp.val)) {
                        var nv = Number(hp.val);
                        if (nv < scanMin) scanMin = nv;
                        if (nv > scanMax) scanMax = nv;
                    }
                    if (hp.x != null && isFinite(hp.x) && hp.x > maxXIdx) maxXIdx = hp.x;
                    if (hp.y != null && isFinite(hp.y) && hp.y > maxYIdx) maxYIdx = hp.y;
                }
                heatmapSpec = {
                    minVal: hasMetaMin ? Number(hmMeta.minVal) : (isFinite(scanMin) ? scanMin : null),
                    maxVal: hasMetaMax ? Number(hmMeta.maxVal) : (isFinite(scanMax) ? scanMax : null),
                    metricLabel: hmMeta.metricLabel || so.name || s.name || "",
                    xCount: (hmMeta.xCount != null && isFinite(hmMeta.xCount)) ? Number(hmMeta.xCount) : (maxXIdx >= 0 ? maxXIdx + 1 : 0),
                    yCount: (hmMeta.yCount != null && isFinite(hmMeta.yCount)) ? Number(hmMeta.yCount) : (maxYIdx >= 0 ? maxYIdx + 1 : 0),
                    points: hmPoints,
                    palette: o.palette || "okabe",
                    fontFamily: ff,
                    fontPx: fpx,
                    showColorbar: o.legend !== "hidden"
                };
                so.data = data;
                so.marker = { enabled: false, radius: 0, fillColor: "rgba(0,0,0,0)", lineWidth: 0 };
                so.opacity = 0;
                so.showInLegend = false;
                so.enableMouseTracking = false;
                return so;
            }

            if (role === "errorbar_whisker") {
                so.data = data;
                so.color = "#000000";
                so.dashStyle = "Solid";
                so.marker = { enabled: false };
                so.lineWidth = customLw != null
                    ? Math.max(0.5, Math.round(customLw * 0.75 * 100) / 100)
                    : Math.max(Number(so.lineWidth) || 1.5, 1.5);
                so.zIndex = 50;
                return so;
            }

            if (role === "faded_sample") {
                if (pal) {
                    data = stripPointColors(data);
                    ["negativeColor", "fillColor", "lineColor", "borderColor"].forEach(function (k) { delete so[k]; });
                    delete so.zones;
                }
                so.data = data;
                so.dashStyle = "Solid";
                so.lineWidth = customLw != null
                    ? Math.max(0.3, Math.round(customLw * 0.35 * 100) / 100)
                    : 0.7;
                so.opacity = isMultiGroup ? 0.10 : 0.14;
                so.marker = { enabled: false };
                so.showInLegend = false;
                so.zIndex = 1;
                if (o._cellPaletteColor) {
                    so.color = gray ? "#999999" : o._cellPaletteColor;
                } else if (isMultiGroup) {
                    so.color = gray ? "#808080" : (pal ? pal[gIdx % pal.length] : groupOriginalColor);
                } else {
                    so.color = gray ? "#999999" : (pal ? pal[0] : so.color);
                }
                return so;
            }

            if (groupHasStdPair && (role === "std_upper" || role === "std_lower")) {
                var pairs = extractXYPairs(data);
                if (gInfo) {
                    if (role === "std_upper") gInfo.stdUpperData = pairs;
                    else gInfo.stdLowerData = pairs;
                }
                so.data = data;
                so.lineWidth = 0;
                so.opacity = 0;
                so.marker = { enabled: false };
                so.showInLegend = false;
                so.enableMouseTracking = false;
                return so;
            }

            if (isPrimaryStatRole(role)) {
                if (pal) {
                    data = stripPointColors(data);
                    ["negativeColor", "fillColor", "lineColor", "borderColor"].forEach(function (k) { delete so[k]; });
                    delete so.zones;
                }
                so.data = data;
                so.marker = { enabled: false };
                if (gInfo && gInfo.statRoles.length > 1) {
                    if (role === "mean") {
                        so.dashStyle = "Solid";
                        so.lineWidth = customLw != null ? customLw : Math.max(Number(so.lineWidth) || 2, 2);
                        so.zIndex = 100;
                    } else if (role === "median") {
                        so.dashStyle = "Dash";
                        so.lineWidth = customLw != null
                            ? Math.max(0.4, Math.round(customLw * 0.9 * 100) / 100)
                            : Math.max(Number(so.lineWidth) || 1.8, 1.8);
                        so.zIndex = 98;
                    } else {
                        so.dashStyle = "ShortDot";
                        so.lineWidth = customLw != null
                            ? Math.max(0.4, Math.round(customLw * 0.9 * 100) / 100)
                            : Math.max(Number(so.lineWidth) || 1.8, 1.8);
                        so.zIndex = 96;
                    }
                } else {
                    so.dashStyle = (isMultiGroup && gray && !o._isGridCell) ? GRAY_DASHES[gIdx % GRAY_DASHES.length] : "Solid";
                    so.lineWidth = customLw != null ? customLw : Math.max(Number(so.lineWidth) || 2, 2);
                    so.zIndex = 100;
                }
                if (o._cellPaletteColor) {
                    so.color = gray ? "#000000" : o._cellPaletteColor;
                } else if (isMultiGroup) {
                    so.color = gray ? "#000000" : (pal ? pal[gIdx % pal.length] : groupOriginalColor);
                } else {
                    so.color = gray ? "#000000" : (pal ? pal[0] : so.color);
                }
                paletteIdx++;
                return so;
            }

            var idx = paletteIdx++;
            if (o._cellPaletteColor) {
                if (pal) {
                    data = stripPointColors(data);
                    ["negativeColor", "fillColor", "lineColor", "borderColor"].forEach(function (k) { delete so[k]; });
                    delete so.zones;
                    if (so.marker) { delete so.marker.fillColor; delete so.marker.lineColor; }
                    if (/area/.test(s.type)) so.fillOpacity = 0.25;
                }
                so.color = gray ? "#000000" : o._cellPaletteColor;
            } else if (pal) {
                data = stripPointColors(data);
                so.color = pal[idx % pal.length];
                ["negativeColor", "fillColor", "lineColor", "borderColor"].forEach(function (k) { delete so[k]; });
                delete so.zones;
                if (so.marker) { delete so.marker.fillColor; delete so.marker.lineColor; }
                if (/area/.test(s.type)) so.fillOpacity = 0.25;
            }
            so.data = data;
            if (LINE_TYPES[s.type]) {
                if (customLw != null) so.lineWidth = customLw;
                else if (so.lineWidth == null) so.lineWidth = 1.5;
                if (gray) so.dashStyle = GRAY_DASHES[idx % GRAY_DASHES.length];
            }
            if (gray && (so.type === "scatter" || so.type === "line" || so.type === "spline")) {
                so.marker = H.merge(so.marker || {}, { symbol: GRAY_MARKERS[idx % GRAY_MARKERS.length] });
            }
            if (s.type === "scatter") {
                so.marker = H.merge(so.marker || {}, { radius: Math.min((so.marker && so.marker.radius) || 4, 3) });
            }
            return so;
        });

        if (isMultiGroup) {
            var bands = [];
            for (var gi = 0; gi < groupKeys.length; gi++) {
                var info = groupMap[groupKeys[gi]];
                if (info && info.hasStdUpper && info.hasStdLower && info.stdUpperData && info.stdLowerData) {
                    var grpBandColor = gray
                        ? "#808080"
                        : (pal ? pal[info.idx % pal.length] : (info.originalMeanColor || info.fallbackColor || "#0072B2"));
                    bands.push({
                        upper: info.stdUpperData,
                        lower: info.stdLowerData,
                        fill: grpBandColor,
                        fillOpacity: gray ? 0.14 : 0.16
                    });
                }
            }
            if (bands.length > 0) {
                var legendSwatchColor = gray ? "#808080" : "#6b7280";
                base.series.push({
                    type: "area",
                    name: "\u00b11\u03c3",
                    data: [],
                    color: legendSwatchColor,
                    fillOpacity: gray ? 0.28 : 0.25,
                    lineWidth: 0,
                    marker: { enabled: false },
                    showInLegend: true,
                    enableMouseTracking: false
                });
                base._academicStdBands = bands;
            }
        } else if (singleHasStdPair && singleInfo && singleInfo.stdUpperData && singleInfo.stdLowerData) {
            var bandColor = gray
                ? "#808080"
                : (o._cellPaletteColor || (pal ? pal[0] : (singleOriginalMeanColor || "#0072B2")));
            base.series.push({
                type: "area",
                name: "\u00b11\u03c3",
                data: [],
                color: bandColor,
                fillOpacity: gray ? 0.28 : 0.25,
                lineWidth: 0,
                marker: { enabled: false },
                showInLegend: true,
                enableMouseTracking: false
            });
            base._academicStdBands = [{
                upper: singleInfo.stdUpperData,
                lower: singleInfo.stdLowerData,
                fill: bandColor,
                fillOpacity: gray ? 0.24 : 0.22
            }];
        }

        if (heatmapSpec) {
            base._academicHeatmap = heatmapSpec;
            base.xAxis.forEach(function (ax) { ax.gridLineWidth = 0; });
            base.yAxis.forEach(function (ax) { ax.gridLineWidth = 0; });
            base.legend.enabled = false;
            if (o.legend !== "hidden" && heatmapSpec.minVal != null && isFinite(heatmapSpec.minVal) &&
                heatmapSpec.maxVal != null && isFinite(heatmapSpec.maxVal)) {
                base.chart.marginRight = Math.max(54, Math.round(fpx * 5.2));
            }
        }

        return base;
    }

    var gridRenderSeq = 0;

    function panelLetter(idx) {
        var n = idx;
        var out = "";
        do {
            out = String.fromCharCode(97 + (n % 26)) + out;
            n = Math.floor(n / 26) - 1;
        } while (n >= 0);
        return out;
    }

    function detectExportGroups(chart) {
        var liveSeries = (chart && chart.series ? chart.series : []).filter(function (s) {
            return s && s.visible !== false && !(s.options && s.options.isInternal) &&
                !(s.options && /navigator/i.test(String(s.options.id || "")));
        });
        if (!liveSeries.length) return [];

        var hasAnyRole = false;
        for (var i = 0; i < liveSeries.length; i++) {
            var s = liveSeries[i];
            var uo = s.userOptions || {};
            var data = (s.options && s.options.data && s.options.data.length)
                ? s.options.data : zipSeriesData(s);
            if (isHeatmapSeries(uo, s, data)) return [];
            if (resolveAcademicRole(uo, s)) hasAnyRole = true;
        }

        if (hasAnyRole) {
            var ordered = [];
            var map = {};
            for (var j = 0; j < liveSeries.length; j++) {
                var sr = liveSeries[j];
                var suo = sr.userOptions || {};
                var role = resolveAcademicRole(suo, sr);
                var gk = resolveAcademicGroupKey(suo, sr);
                var grp = map[gk];
                if (!grp) {
                    grp = {
                        key: gk,
                        label: "",
                        series: [],
                        hasStdUpper: false,
                        hasStdLower: false,
                        hasStdPair: false,
                        _explicitLabel: null,
                        _primaryName: null
                    };
                    map[gk] = grp;
                    ordered.push(grp);
                }
                grp.series.push(sr);
                if (role === "std_upper") grp.hasStdUpper = true;
                else if (role === "std_lower") grp.hasStdLower = true;
                var customLabel = (suo.custom && suo.custom.academicGroupLabel) ||
                    (sr.options && sr.options.custom && sr.options.custom.academicGroupLabel) || null;
                if (customLabel && !grp._explicitLabel) grp._explicitLabel = String(customLabel);
                if (isPrimaryStatRole(role) && !grp._primaryName) {
                    grp._primaryName = String(suo.name || sr.name || "");
                }
            }
            return ordered.map(function (g, idx) {
                var lbl = g._explicitLabel;
                if (!lbl) {
                    var rawName = g._primaryName || (g.series[0] && g.series[0].name) || ("Group " + (idx + 1));
                    var stripped = String(rawName)
                        .replace(/\s*\u00b7\s*(?:Mean|Median|Mode)(?:\s*\([^)]*\))?\s*$/i, "")
                        .trim();
                    lbl = stripped || String(rawName);
                }
                return {
                    key: g.key,
                    label: lbl,
                    series: g.series,
                    hasStdPair: !!(g.hasStdUpper && g.hasStdLower)
                };
            });
        }

        return liveSeries.map(function (s, idx) {
            return {
                key: "s_" + idx,
                label: s.name || ("Series " + (idx + 1)),
                series: [s],
                hasStdPair: false
            };
        });
    }

    function extractSvgInner(svgEl) {
        var clone = svgEl.cloneNode(true);
        var junk = clone.querySelectorAll(
            ".highcharts-tooltip, .highcharts-button, .highcharts-credits, .highcharts-crosshair, .highcharts-label-box.highcharts-tooltip-box"
        );
        for (var i = 0; i < junk.length; i++) {
            if (junk[i].parentNode) junk[i].parentNode.removeChild(junk[i]);
        }
        var raw = (typeof XMLSerializer !== "undefined")
            ? new XMLSerializer().serializeToString(clone)
            : (clone.outerHTML || "");
        return raw.replace(/^<svg\b[^>]*>/i, "").replace(/<\/svg>\s*$/i, "");
    }

    function namespaceSvgIds(svgFragment, prefix) {
        return svgFragment
            .replace(/\bid="([^"]+)"/g, 'id="' + prefix + '$1"')
            .replace(/url\((['"]?)#([^)'"]+)\1\)/g, "url($1#" + prefix + "$2$1)")
            .replace(/\b(xlink:href|href)="#([^"]+)"/g, '$1="#' + prefix + '$2"');
    }

    function renderHighchartsGridSvg(chart, o, dim) {
        var groups = detectExportGroups(chart);
        var n = groups.length;
        var W = dim.widthPx;
        var Hh = dim.heightPx;
        var fpx = o.fontPt * CSS_DPI / 72;
        var ff = FONT_STACKS[o.font] || FONT_STACKS.serif;
        var gray = o.palette === "gray";
        var pal = PALETTES[o.palette] && PALETTES[o.palette].colors;

        var cols;
        if (o.gridCols === "auto" || !o.gridCols) {
            cols = (n <= 2 ? n : (n <= 4 ? 2 : (n <= 9 ? 3 : 4)));
        } else {
            cols = Math.max(1, Math.min(n, parseInt(o.gridCols, 10) || 2));
        }
        var rows = Math.ceil(n / cols);

        var pad = 10;
        var topY = pad;
        var bottomY = Hh - pad;

        var titleY = null;
        var subtitleY = null;
        if (o.title) {
            topY += fpx * 1.15;
            titleY = topY;
            topY += fpx * 0.45;
        }
        if (o.subtitle) {
            topY += fpx * 1.05;
            subtitleY = topY;
            topY += fpx * 0.4;
        }

        // Detect active stat line styles and ±1σ bands across all groups for shared legend
        var hasMean = false, hasMedian = false, hasMode = false, hasAnyStdPair = false;
        for (var gi0 = 0; gi0 < groups.length; gi0++) {
            if (groups[gi0].hasStdPair) hasAnyStdPair = true;
            var gs0 = groups[gi0].series;
            for (var si0 = 0; si0 < gs0.length; si0++) {
                var r0 = resolveAcademicRole(gs0[si0].userOptions || {}, gs0[si0]);
                if (r0 === "mean") hasMean = true;
                else if (r0 === "median") hasMedian = true;
                else if (r0 === "mode") hasMode = true;
            }
        }
        var statCount = (hasMean ? 1 : 0) + (hasMedian ? 1 : 0) + (hasMode ? 1 : 0);
        var legendItems = [];
        if (o.legend !== "hidden") {
            if (hasMean) legendItems.push({ kind: "line", label: "Mean", dash: "" });
            if (hasMedian) legendItems.push({ kind: "line", label: "Median", dash: statCount > 1 ? "5,3" : "" });
            if (hasMode) legendItems.push({ kind: "line", label: "Mode", dash: statCount > 1 ? "2,2" : "" });
            if (hasAnyStdPair) legendItems.push({ kind: "band", label: "\u00b11\u03c3" });
        }

        var legendBandY = null;
        if (legendItems.length > 0) {
            var legendH = fpx * 1.6 + 4;
            if (o.legend === "top") {
                legendBandY = topY;
                topY += legendH;
            } else {
                bottomY -= legendH;
                legendBandY = bottomY;
            }
        }

        var gapX = 8;
        var gapY = 8;
        var availW = Math.max(60, W - 2 * pad);
        var availH = Math.max(60, bottomY - topY);
        var cellW = Math.max(40, (availW - gapX * (cols - 1)) / cols);
        var cellH = Math.max(40, (availH - gapY * (rows - 1)) / rows);

        // Shared Y (and X) scales across all subplot cells
        var sharedYRange = null;
        var sharedXRange = null;
        if (o.gridSharedY !== false) {
            var yMin = Infinity, yMax = -Infinity;
            var xMin = Infinity, xMax = -Infinity;
            for (var gi = 0; gi < groups.length; gi++) {
                var gSeries = groups[gi].series;
                for (var si = 0; si < gSeries.length; si++) {
                    var s = gSeries[si];
                    var rawData = (s.options && s.options.data && s.options.data.length)
                        ? s.options.data : zipSeriesData(s);
                    var pairs = extractXYPairs(rawData);
                    for (var pi = 0; pi < pairs.length; pi++) {
                        var px = pairs[pi][0], py = pairs[pi][1];
                        if (isFinite(px)) {
                            if (px < xMin) xMin = px;
                            if (px > xMax) xMax = px;
                        }
                        if (isFinite(py)) {
                            if (py < yMin) yMin = py;
                            if (py > yMax) yMax = py;
                        }
                    }
                }
            }
            if (isFinite(yMin) && isFinite(yMax)) {
                var ySpan = yMax - yMin;
                var yPad = ySpan > 0 ? ySpan * 0.05 : (Math.abs(yMin) * 0.05 || 1);
                sharedYRange = [yMin - yPad, yMax + yPad];
            }
            if (isFinite(xMin) && isFinite(xMax) && xMax > xMin) {
                sharedXRange = [xMin, xMax];
            }
        }

        var gridSeq = ++gridRenderSeq;
        var cellFontPt = Math.max(7, o.fontPt * (cols >= 3 ? 0.85 : 0.92));

        var out = [];
        out.push('<?xml version="1.0" encoding="UTF-8" standalone="no"?>\n');
        out.push('<svg xmlns="' + SVG_NS + '" xmlns:xlink="' + XLINK_NS + '" version="1.1" width="' + dim.widthAttr +
            '" height="' + dim.heightAttr + '" viewBox="0 0 ' + num(W) + ' ' + num(Hh) + '">');
        out.push('<rect x="0" y="0" width="' + num(W) + '" height="' + num(Hh) + '" fill="#FFFFFF"/>');

        if (o.title && titleY != null) {
            out.push('<text x="' + num(W / 2) + '" y="' + num(titleY) + '" text-anchor="middle" font-family="' +
                escXml(ff) + '" font-size="' + num(fpx * 1.15) + 'px" font-weight="bold" fill="#000000">' +
                escXml(o.title) + "</text>");
        }
        if (o.subtitle && subtitleY != null) {
            out.push('<text x="' + num(W / 2) + '" y="' + num(subtitleY) + '" text-anchor="middle" font-family="' +
                escXml(ff) + '" font-size="' + num(fpx) + 'px" fill="#000000">' +
                escXml(o.subtitle) + "</text>");
        }

        if (legendItems.length > 0 && legendBandY != null) {
            var lgFontPx = fpx * 0.92;
            var itemGap = 14;
            var swatchW = 18;
            var swatchGap = 5;
            var itemWidths = legendItems.map(function (it) {
                return swatchW + swatchGap + it.label.length * lgFontPx * 0.58;
            });
            var totalW = 0;
            for (var li = 0; li < itemWidths.length; li++) {
                totalW += itemWidths[li] + (li > 0 ? itemGap : 0);
            }
            var curX = (W - totalW) / 2;
            var midY = legendBandY + (fpx * 1.6) / 2;
            var lgStrokeW = (o.lineWidth != null && o.lineWidth !== "auto" && o.lineWidth !== "" &&
                isFinite(Number(o.lineWidth)) && Number(o.lineWidth) > 0) ? num(Number(o.lineWidth)) : "2";
            out.push('<g class="cex-grid-legend">');
            for (var lj = 0; lj < legendItems.length; lj++) {
                var item = legendItems[lj];
                if (item.kind === "line") {
                    out.push('<line x1="' + num(curX) + '" y1="' + num(midY) + '" x2="' + num(curX + swatchW) +
                        '" y2="' + num(midY) + '" stroke="#000000" stroke-width="' + lgStrokeW + '"' +
                        (item.dash ? ' stroke-dasharray="' + item.dash + '"' : "") + "/>");
                } else {
                    var boxH = Math.max(8, lgFontPx * 0.85);
                    var swCol = gray ? "#808080" : "#6b7280";
                    out.push('<rect x="' + num(curX) + '" y="' + num(midY - boxH / 2) + '" width="' + num(swatchW) +
                        '" height="' + num(boxH) + '" fill="' + swCol + '" fill-opacity="0.28" stroke="' + swCol +
                        '" stroke-width="0.6"/>');
                }
                out.push('<text x="' + num(curX + swatchW + swatchGap) + '" y="' + num(midY) +
                    '" dominant-baseline="central" font-family="' + escXml(ff) + '" font-size="' + num(lgFontPx) +
                    'px" fill="#000000">' + escXml(item.label) + "</text>");
                curX += itemWidths[lj] + itemGap;
            }
            out.push("</g>");
        }

        for (var pIdx = 0; pIdx < n; pIdx++) {
            var grp = groups[pIdx];
            var row = Math.floor(pIdx / cols);
            var col = pIdx % cols;
            var cellX = pad + col * (cellW + gapX);
            var cellY = topY + row * (cellH + gapY);
            var panelTitle = (o.gridPanelLabels !== false ? "(" + panelLetter(pIdx) + ") " : "") + grp.label;
            var cellColor = gray ? "#000000" : (pal ? pal[pIdx % pal.length] : null);

            var synthChart = {
                userOptions: chart.userOptions,
                series: grp.series,
                xAxis: chart.xAxis,
                yAxis: chart.yAxis,
                title: chart.title,
                subtitle: chart.subtitle,
                legend: chart.legend
            };
            var cellOpts = Object.assign({}, o, {
                title: panelTitle,
                subtitle: "",
                legend: "hidden",
                xLabel: (pIdx + cols >= n) ? o.xLabel : "",
                yLabel: (col === 0) ? o.yLabel : "",
                fontPt: cellFontPt,
                _isGridCell: true,
                _cellPaletteColor: cellColor,
                _sharedYRange: sharedYRange,
                _sharedXRange: sharedXRange
            });

            var holder = document.createElement("div");
            holder.setAttribute("data-chart-export-clone", "1");
            holder.setAttribute("aria-hidden", "true");
            holder.style.cssText = "position:fixed;left:-30000px;top:0;pointer-events:none;width:" +
                Math.round(cellW) + "px;height:" + Math.round(cellH) + "px;";
            document.body.appendChild(holder);
            var clone = null;
            var cellInner = "";
            try {
                var cloneOpts = buildCloneOptions(synthChart, cellOpts, cellW, cellH);
                var stdBands = cloneOpts._academicStdBands || null;
                delete cloneOpts._academicStdBands;
                delete cloneOpts._academicHeatmap;
                clone = Highcharts.chart(holder, cloneOpts);
                var svgEl = chartSvgElement(clone);
                if (!svgEl) throw new Error("Offscreen cell render failed");
                if (stdBands && stdBands.length) {
                    injectStdBandsIntoSvg(clone, svgEl, stdBands);
                }
                cellInner = namespaceSvgIds(extractSvgInner(svgEl), "cexg" + gridSeq + "_p" + pIdx + "_");
            } finally {
                try { if (clone) clone.destroy(); } catch (e) { /* ignore */ }
                if (holder.parentNode) holder.parentNode.removeChild(holder);
            }

            out.push('<g class="cex-grid-cell" data-panel-index="' + pIdx + '" transform="translate(' +
                num(cellX) + ", " + num(cellY) + ')">' + cellInner + "</g>");
        }

        out.push("</svg>");
        return out.join("");
    }

    function highchartsSource(chart) {
        function titleOf(x) { return x && x.textStr ? plainText(x.textStr) : ""; }
        function legendDefault() {
            var lg = chart.legend && chart.legend.options;
            if (!lg || lg.enabled === false) return "hidden";
            if (lg.align === "right" && lg.layout === "vertical") return "right";
            if (lg.verticalAlign === "top") return "top";
            return "bottom";
        }
        return {
            kind: "highcharts",
            name: chartBaseName(chart),
            is3d: false,
            groupCount: function () { return detectExportGroups(chart).length; },
            defaults: function () {
                return {
                    title: titleOf(chart.title),
                    subtitle: titleOf(chart.subtitle),
                    xLabel: titleOf(chart.xAxis && chart.xAxis[0] && chart.xAxis[0].axisTitle),
                    yLabel: titleOf(chart.yAxis && chart.yAxis[0] && chart.yAxis[0].axisTitle),
                    legend: legendDefault()
                };
            },
            render: function (o, dim) {
                if (o.layout === "grid" && detectExportGroups(chart).length > 1) {
                    return renderHighchartsGridSvg(chart, o, dim);
                }
                var holder = document.createElement("div");
                holder.setAttribute("data-chart-export-clone", "1");
                holder.setAttribute("aria-hidden", "true");
                holder.style.cssText = "position:fixed;left:-30000px;top:0;pointer-events:none;width:" +
                    Math.round(dim.widthPx) + "px;height:" + Math.round(dim.heightPx) + "px;";
                document.body.appendChild(holder);
                var clone = null;
                try {
                    var cloneOpts = buildCloneOptions(chart, o, dim.widthPx, dim.heightPx);
                    var stdBands = cloneOpts._academicStdBands || null;
                    delete cloneOpts._academicStdBands;
                    var heatmapSpec = cloneOpts._academicHeatmap || null;
                    delete cloneOpts._academicHeatmap;
                    clone = Highcharts.chart(holder, cloneOpts);
                    var svgEl = chartSvgElement(clone);
                    if (!svgEl) throw new Error("Offscreen render failed");
                    if (stdBands && stdBands.length) {
                        injectStdBandsIntoSvg(clone, svgEl, stdBands);
                    }
                    if (heatmapSpec) {
                        injectHeatmapIntoSvg(clone, svgEl, heatmapSpec);
                    }
                    return serializeSvg(svgEl, {
                        widthPx: dim.widthPx, heightPx: dim.heightPx, background: "#FFFFFF",
                        widthAttr: dim.widthAttr, heightAttr: dim.heightAttr
                    });
                } finally {
                    try { if (clone) clone.destroy(); } catch (e) { /* ignore */ }
                    if (holder.parentNode) holder.parentNode.removeChild(holder);
                }
            }
        };
    }

    /* ----------------------------- Publication render: 3D scatter (canvas) -> SVG */

    function markerPath(kind, x, y, r) {
        switch (kind) {
            case "square":
                return '<rect x="' + num(x - r) + '" y="' + num(y - r) + '" width="' + num(2 * r) + '" height="' + num(2 * r) + '"';
            case "diamond":
                return '<path d="M' + num(x) + " " + num(y - r * 1.25) + "L" + num(x + r * 1.25) + " " + num(y) +
                    "L" + num(x) + " " + num(y + r * 1.25) + "L" + num(x - r * 1.25) + " " + num(y) + 'Z"';
            case "triangle":
                return '<path d="M' + num(x) + " " + num(y - r * 1.2) + "L" + num(x + r * 1.1) + " " + num(y + r * 0.9) +
                    "L" + num(x - r * 1.1) + " " + num(y + r * 0.9) + 'Z"';
            default:
                return '<circle cx="' + num(x) + '" cy="' + num(y) + '" r="' + num(r) + '"';
        }
    }

    function fmtTick(v) {
        if (!isFinite(v)) return "";
        var a = Math.abs(v);
        if (a !== 0 && (a >= 1000 || a < 0.01)) return v.toExponential(1);
        return String(parseFloat(v.toPrecision(2)));
    }

    function render3DSvg(spec, o, dim) {
        var W = dim.widthPx, Hh = dim.heightPx;
        var fpx = o.fontPt * CSS_DPI / 72;
        var ff = FONT_STACKS[o.font] || FONT_STACKS.serif;
        var gray = o.palette === "gray";
        var palCfg = PALETTES[o.palette] && PALETTES[o.palette].colors;
        var groups = (spec.groups || []).filter(function (g) { return !g.hidden; });
        var gIndex = {};
        groups.forEach(function (g, i) { gIndex[g.id] = i; });

        function groupColor(i) {
            if (palCfg) return palCfg[i % palCfg.length];
            return groups[i].color || "#0072B2";
        }

        var m = { top: 6, bottom: 6, left: 6, right: 6 };
        var out = [];
        if (o.title) {
            m.top += fpx * 1.15 * 1.35;
        }
        if (o.subtitle) {
            m.top += fpx * 1.35;
        }
        var legendSvg = [];
        var legendItems = o.legend === "hidden" ? [] : groups;
        if (legendItems.length) {
            var itemW = function (g) { return 16 + String(g.name).length * fpx * 0.62 + 12; };
            if (o.legend === "right") {
                var maxW = 0;
                legendItems.forEach(function (g) { maxW = Math.max(maxW, itemW(g)); });
                m.right += maxW + 4;
            } else {
                var rows = [[]], cur = 0, avail = W - 16;
                legendItems.forEach(function (g) {
                    var w = itemW(g);
                    if (cur + w > avail && rows[rows.length - 1].length) { rows.push([]); cur = 0; }
                    rows[rows.length - 1].push(g);
                    cur += w;
                });
                var rowH = fpx * 1.5;
                var legendH = rows.length * rowH + 4;
                var y0 = o.legend === "top" ? m.top : Hh - m.bottom - legendH;
                if (o.legend === "top") m.top += legendH; else m.bottom += legendH;
                rows.forEach(function (row, ri) {
                    var tw = 0;
                    row.forEach(function (g) { tw += itemW(g); });
                    var x = (W - tw) / 2;
                    row.forEach(function (g) {
                        legendSvg.push({ g: g, x: x, y: y0 + ri * rowH + rowH * 0.6 });
                        x += itemW(g);
                    });
                });
            }
            if (o.legend === "right") {
                var rowH2 = fpx * 1.5;
                var totalH = legendItems.length * rowH2;
                var startY = (Hh - totalH) / 2 + rowH2 * 0.6;
                var lx = W - m.right + 4;
                legendItems.forEach(function (g, i) {
                    legendSvg.push({ g: g, x: lx, y: startY + i * rowH2 });
                });
            }
        }

        var px = m.left, py = m.top, pw = Math.max(40, W - m.left - m.right), ph = Math.max(40, Hh - m.top - m.bottom);
        var cx = px + pw / 2, cy = py + ph / 2;
        var zoom = Math.max(0.6, Math.min(1.35, Number(spec.zoom) || 1));
        var scale = Math.min(pw, ph) * 0.28 * zoom;
        var rotX = Number(spec.rotX) || 0, rotY = Number(spec.rotY) || 0;
        var cosX = Math.cos(rotX), sinX = Math.sin(rotX), cosY = Math.cos(rotY), sinY = Math.sin(rotY);
        function project(x, y, z) {
            var x1 = x * cosY + z * sinY;
            var z1 = -x * sinY + z * cosY;
            var y2 = y * cosX - z1 * sinX;
            var z2 = y * sinX + z1 * cosX;
            var persp = 1.0 / (1.0 - Math.max(-0.6, Math.min(0.6, z2 * 0.18)));
            return { sx: cx + x1 * scale * persp, sy: cy - y2 * scale * persp, depth: z2 };
        }
        function line(a, b, stroke, sw, dash) {
            return '<line x1="' + num(a.sx) + '" y1="' + num(a.sy) + '" x2="' + num(b.sx) + '" y2="' + num(b.sy) +
                '" stroke="' + stroke + '" stroke-width="' + sw + '"' + (dash ? ' stroke-dasharray="' + dash + '"' : "") +
                ' stroke-linecap="round"/>';
        }

        out.push('<?xml version="1.0" encoding="UTF-8" standalone="no"?>\n');
        out.push('<svg xmlns="' + SVG_NS + '" xmlns:xlink="' + XLINK_NS + '" version="1.1" width="' + dim.widthAttr +
            '" height="' + dim.heightAttr + '" viewBox="0 0 ' + num(W) + " " + num(Hh) + '" font-family="' +
            escXml(ff) + '" font-size="' + num(fpx) + '">');
        out.push('<rect x="0" y="0" width="' + num(W) + '" height="' + num(Hh) + '" fill="#FFFFFF"/>');

        var ty = 6;
        if (o.title) {
            ty += fpx * 1.15;
            out.push('<text x="' + num(W / 2) + '" y="' + num(ty) + '" text-anchor="middle" font-size="' + num(fpx * 1.15) +
                '" font-weight="bold" fill="#000000">' + escXml(o.title) + "</text>");
            ty += fpx * 0.2;
        }
        if (o.subtitle) {
            ty += fpx * 1.15;
            out.push('<text x="' + num(W / 2) + '" y="' + num(ty) + '" text-anchor="middle" fill="#000000">' +
                escXml(o.subtitle) + "</text>");
        }

        // Normalise point cloud like the live view: centre on mean, scale by max span.
        var pts = spec.points || [];
        var n = pts.length, mx = 0, my = 0, mz = 0, span = 1e-6;
        pts.forEach(function (p) { mx += p.x; my += p.y; mz += p.z; });
        if (n) { mx /= n; my /= n; mz /= n; }
        pts.forEach(function (p) {
            span = Math.max(span, Math.abs(p.x - mx), Math.abs(p.y - my), Math.abs(p.z - mz));
        });

        if (o.frame) {
            var cs = [-1, 1], corners = [];
            cs.forEach(function (x) { cs.forEach(function (y) { cs.forEach(function (z) { corners.push([x, y, z]); }); }); });
            corners.forEach(function (a, i) {
                corners.forEach(function (b, j) {
                    if (j <= i) return;
                    var diff = (a[0] !== b[0]) + (a[1] !== b[1]) + (a[2] !== b[2]);
                    if (diff === 1) out.push(line(project(a[0], a[1], a[2]), project(b[0], b[1], b[2]), "#000000", 0.6));
                });
            });
        }
        if (o.grid) {
            [-1, -0.5, 0, 0.5, 1].forEach(function (g) {
                out.push(line(project(g, -1, -1), project(g, -1, 1), "#cccccc", 0.5, "3 2"));
                out.push(line(project(-1, -1, g), project(1, -1, g), "#cccccc", 0.5, "3 2"));
            });
        }

        // Axes through the origin with ticks (black).
        var labels = [
            o.xLabel !== undefined ? o.xLabel : "X",
            o.yLabel !== undefined ? o.yLabel : "Y",
            o.zLabel !== undefined ? o.zLabel : "Z"
        ];
        var centers = [mx, my, mz];
        var axisLen = 1.18, tickFs = fpx * 0.8;
        var axesDefs = [
            { d: [1, 0, 0], off: [0, -0.04, 0] },
            { d: [0, 1, 0], off: [-0.04, 0, 0] },
            { d: [0, 0, 1], off: [-0.04, 0, 0] }
        ];
        axesDefs.forEach(function (a, ai) {
            var s0 = project(-a.d[0], -a.d[1], -a.d[2]);
            var s1 = project(a.d[0] * axisLen, a.d[1] * axisLen, a.d[2] * axisLen);
            out.push(line(s0, s1, "#000000", 1));
            [-1, -0.5, 0, 0.5, 1].forEach(function (t) {
                var p0 = project(a.d[0] * t, a.d[1] * t, a.d[2] * t);
                var p1 = project(a.d[0] * t + a.off[0], a.d[1] * t + a.off[1], a.d[2] * t + a.off[2]);
                out.push(line(p0, p1, "#000000", 0.8));
                if (t === -1 || t === 0 || t === 1) {
                    var val = centers[ai] + t * span;
                    var anchor = ai === 0 ? "middle" : "end";
                    var dx = ai === 0 ? 0 : -3;
                    var dy = ai === 0 ? tickFs + 1 : tickFs * 0.35;
                    out.push('<text x="' + num(p1.sx + dx) + '" y="' + num(p1.sy + dy) + '" text-anchor="' + anchor +
                        '" font-size="' + num(tickFs) + '" fill="#000000">' + escXml(fmtTick(val)) + "</text>");
                }
            });
            out.push('<text x="' + num(s1.sx + 5) + '" y="' + num(s1.sy + fpx * 0.35) + '" fill="#000000">' +
                escXml(labels[ai]) + "</text>");
        });

        // Points, back-to-front.
        var proj = [];
        pts.forEach(function (p) {
            var gi = gIndex[p.group];
            if (gi === undefined) return;
            var q = project((p.x - mx) / span, (p.y - my) / span, (p.z - mz) / span);
            q.gi = gi;
            proj.push(q);
        });
        proj.sort(function (a, b) { return a.depth - b.depth; });
        proj.forEach(function (q) {
            var r = Math.max(1.8, Math.min(3.6, fpx * 0.26 + q.depth * 0.6));
            var kind = gray ? GRAY_MARKERS[q.gi % GRAY_MARKERS.length] : "circle";
            out.push(markerPath(kind, q.sx, q.sy, r) + ' fill="' + groupColor(q.gi) +
                '" stroke="' + (gray ? "#000000" : "#FFFFFF") + '" stroke-width="0.4"/>');
        });

        legendSvg.forEach(function (it) {
            var gi = gIndex[it.g.id];
            var kind = gray ? GRAY_MARKERS[gi % GRAY_MARKERS.length] : "circle";
            out.push(markerPath(kind, it.x + 6, it.y - fpx * 0.3, fpx * 0.3) + ' fill="' + groupColor(gi) +
                '" stroke="' + (gray ? "#000000" : "none") + '" stroke-width="0.4"/>');
            out.push('<text x="' + num(it.x + 16) + '" y="' + num(it.y) + '" fill="#000000">' + escXml(it.g.name) + "</text>");
        });

        out.push("</svg>");
        return out.join("");
    }

    function canvasSource(canvas, getSpec) {
        function spec() {
            var s = (typeof getSpec === "function" ? getSpec() : getSpec) || {};
            return s;
        }
        return {
            kind: "canvas",
            name: slug(spec().filename || canvas.id || "canvas"),
            is3d: true,
            defaults: function () {
                var s = spec(), al = s.axisLabels || [];
                return {
                    title: s.title || "",
                    subtitle: s.subtitle || "",
                    xLabel: al[0] || "X",
                    yLabel: al[1] || "Y",
                    zLabel: al[2] || "Z",
                    legend: "right"
                };
            },
            render: function (o, dim) {
                return render3DSvg(spec(), o, dim);
            }
        };
    }

    /* ------------------------------------------------ PDF (isolated print flow) */

    function printPdf(svgString, dim, name) {
        var wIn = dim.widthIn, hIn = dim.heightIn;
        var iframe = document.createElement("iframe");
        iframe.setAttribute("aria-hidden", "true");
        iframe.style.cssText = "position:fixed;right:0;bottom:0;width:" + Math.ceil(wIn * CSS_DPI) +
            "px;height:" + Math.ceil(hIn * CSS_DPI) + "px;border:0;opacity:0;pointer-events:none;";
        var svgBody = svgString.replace(/^<\?xml[^>]*\?>\s*/, "");
        var html = '<!DOCTYPE html><html><head><meta charset="utf-8"><title>' + escXml(name) + "</title><style>" +
            "@page{size:" + wIn + "in " + hIn + "in;margin:0}" +
            "html,body{margin:0;padding:0;background:#fff;-webkit-print-color-adjust:exact;print-color-adjust:exact}" +
            "svg{display:block;width:" + wIn + "in;height:" + hIn + "in;page-break-inside:avoid}" +
            "</style></head><body>" + svgBody + "</body></html>";
        var cleaned = false;
        function cleanup() {
            if (cleaned) return;
            cleaned = true;
            if (iframe.parentNode) iframe.parentNode.removeChild(iframe);
        }
        iframe.onload = function () {
            var w = iframe.contentWindow;
            if (!w) { cleanup(); return; }
            try { w.addEventListener("afterprint", function () { setTimeout(cleanup, 500); }); } catch (e) { /* ignore */ }
            setTimeout(function () {
                try { w.focus(); w.print(); } catch (e) { toast("Print failed: " + e.message, true); cleanup(); }
            }, 150);
        };
        iframe.srcdoc = html;
        document.body.appendChild(iframe);
        setTimeout(cleanup, 5 * 60 * 1000);
    }

    /* ------------------------------------------------------- Academic modal */

    var modal = null;
    var state = null;

    var MODAL_HTML =
        '<div class="cex-dialog" role="dialog" aria-modal="true" aria-labelledby="cex-title">' +
        '<div class="cex-head"><h2 id="cex-title">Academic Figure Export</h2>' +
        '<button type="button" class="cex-close" data-cex="close" aria-label="Close">\u00d7</button></div>' +
        '<div class="cex-body">' +
        '<div class="cex-preview-col"><div class="cex-preview" id="cex-preview"></div>' +
        '<div class="cex-info" id="cex-info"></div></div>' +
        '<div class="cex-controls">' +
        '<fieldset class="cex-fs"><legend>Output</legend>' +
        '<label>Format<select id="cex-format"><option value="png">High-Res PNG</option>' +
        '<option value="svg">Vector SVG</option><option value="pdf">PDF (print-ready vector)</option></select></label>' +
        '<label id="cex-dpi-row">Resolution<select id="cex-dpi"><option value="300">300 DPI</option><option value="600">600 DPI</option></select></label>' +
        '<label>Journal size<select id="cex-preset"></select></label>' +
        '<div class="cex-size-row"><label>Width<input type="number" id="cex-w" step="0.01" min="0.5"></label>' +
        '<label>Height<input type="number" id="cex-h" step="0.01" min="0.5"></label>' +
        '<label>Unit<select id="cex-unit"><option value="in">in</option><option value="mm">mm</option></select></label></div>' +
        '<div class="cex-hint" id="cex-hint"></div></fieldset>' +
        '<fieldset class="cex-fs"><legend>Publication styling</legend>' +
        '<div class="cex-row2"><label>Font<select id="cex-font"><option value="serif">Serif (Times)</option><option value="sans">Sans-Serif (Arial)</option></select></label>' +
        '<label>Base size<select id="cex-fsize"></select></label></div>' +
        '<label>Color palette<select id="cex-palette"></select></label>' +
        '<div class="cex-row2"><label class="cex-check"><input type="checkbox" id="cex-frame" checked> Plot box frame</label>' +
        '<label class="cex-check"><input type="checkbox" id="cex-grid"> Light dashed gridlines</label></div>' +
        '<div class="cex-row2"><label>Legend<select id="cex-legend"><option value="top">Top</option><option value="bottom">Bottom</option>' +
        '<option value="right">Right</option><option value="hidden">Hidden</option></select></label>' +
        '<label id="cex-lwidth-row">Line width<select id="cex-lwidth"></select></label></div>' +
        '<label id="cex-layout-row">Layout<select id="cex-layout"><option value="overlay">Overlay (Single Plot)</option>' +
        '<option value="grid">Grid (Subplots)</option></select></label>' +
        '<div id="cex-grid-opts" style="display:none">' +
        '<label>Grid columns<select id="cex-grid-cols"><option value="auto">Auto</option><option value="1">1 column</option>' +
        '<option value="2">2 columns</option><option value="3">3 columns</option><option value="4">4 columns</option></select></label>' +
        '<div class="cex-row2"><label class="cex-check"><input type="checkbox" id="cex-grid-shared-y" checked> Shared Y-axis</label>' +
        '<label class="cex-check"><input type="checkbox" id="cex-grid-panel-labels" checked> Panel labels (a), (b)</label></div>' +
        '<label class="cex-check"><input type="checkbox" id="cex-grid-auto-size" checked> Auto width &amp; height for subplots</label>' +
        '</div></fieldset>' +
        '<fieldset class="cex-fs"><legend>Labels</legend>' +
        '<label>Title<input type="text" id="cex-ftitle"></label>' +
        '<label>Subtitle<input type="text" id="cex-fsub"></label>' +
        '<label>X-axis label<input type="text" id="cex-fx"></label>' +
        '<label>Y-axis label<input type="text" id="cex-fy"></label>' +
        '<label id="cex-fz-row">Z-axis label<input type="text" id="cex-fz"></label></fieldset>' +
        '</div></div>' +
        '<div class="cex-foot"><span class="cex-status" id="cex-status"></span>' +
        '<button type="button" class="btn btn-secondary btn-sm" data-cex="close">Cancel</button>' +
        '<button type="button" class="btn btn-primary btn-sm" id="cex-go" data-cex="export">Export</button></div></div>';

    function $(id) { return document.getElementById(id); }

    function computeAutoGridDimensions(groupCount, gridCols, opts) {
        var n = Math.max(1, parseInt(groupCount, 10) || 1);
        var cols;
        if (!gridCols || gridCols === "auto") {
            cols = n <= 2 ? n : (n <= 4 ? 2 : (n <= 9 ? 3 : 4));
        } else {
            cols = Math.max(1, Math.min(n, parseInt(gridCols, 10) || 2));
        }
        var rows = Math.ceil(n / cols);
        var panelW = cols === 1 ? 4.2 : (cols === 2 ? 3.4 : (cols === 3 ? 2.75 : 2.35));
        var panelH = rows === 1 ? 2.6 : (rows === 2 ? 2.25 : 2.0);
        var headerExtra = ((opts && opts.title) ? 0.35 : 0) + ((opts && opts.subtitle) ? 0.22 : 0);
        var legendExtra = (opts && opts.legend && opts.legend !== "hidden") ? 0.35 : 0;
        var wIn = Math.round(Math.max(3.5, Math.min(16.0, cols * panelW + 0.35)) * 100) / 100;
        var hIn = Math.round(Math.max(2.4, Math.min(18.0, rows * panelH + headerExtra + legendExtra + 0.25)) * 100) / 100;
        return { cols: cols, rows: rows, wIn: wIn, hIn: hIn };
    }

    function applyAutoGridSizeIfEnabled() {
        if (!state || state.layout !== "grid" || !state.gridAutoSize) return;
        var gc = (typeof state.source.groupCount === "function")
            ? state.source.groupCount()
            : (Number(state.source.groupCount) || 0);
        if (gc <= 1) return;
        var auto = computeAutoGridDimensions(gc, state.gridCols, state);
        state.wIn = auto.wIn;
        state.hIn = auto.hIn;
        state.presetKey = "custom";
        syncSizeInputs();
    }

    function ensureModal() {
        if (modal) return modal;
        modal = document.createElement("div");
        modal.className = "cex-overlay";
        modal.id = "chart-export-modal";
        modal.hidden = true;
        modal.innerHTML = MODAL_HTML;
        document.body.appendChild(modal);

        var preset = $("cex-preset");
        Object.keys(PRESETS).forEach(function (k) {
            var op = document.createElement("option");
            op.value = k; op.textContent = PRESETS[k].label;
            preset.appendChild(op);
        });
        var palSel = $("cex-palette");
        Object.keys(PALETTES).forEach(function (k) {
            var op = document.createElement("option");
            op.value = k; op.textContent = PALETTES[k].label;
            palSel.appendChild(op);
        });
        var fs = $("cex-fsize");
        [8, 9, 10, 11, 12, 13, 14].forEach(function (v) {
            var op = document.createElement("option");
            op.value = String(v); op.textContent = v + " pt";
            fs.appendChild(op);
        });
        var lwSel = $("cex-lwidth");
        LINE_WIDTHS.forEach(function (v) {
            var op = document.createElement("option");
            op.value = String(v);
            op.textContent = v === "auto" ? "Auto" : (v + " px");
            lwSel.appendChild(op);
        });

        modal.addEventListener("mousedown", function (e) { if (e.target === modal) closeModal(); });
        modal.addEventListener("click", function (e) {
            var t = e.target.closest ? e.target.closest("[data-cex]") : null;
            if (!t) return;
            if (t.getAttribute("data-cex") === "close") closeModal();
            else if (t.getAttribute("data-cex") === "export") doExport();
        });
        document.addEventListener("keydown", function (e) {
            if (modal && !modal.hidden && e.key === "Escape") closeModal();
        });

        $("cex-preset").addEventListener("change", function () {
            if (this.value !== "custom") {
                state.presetKey = this.value;
                state.wIn = PRESETS[this.value].w;
                state.hIn = PRESETS[this.value].h;
                if (state.layout === "grid" && state.gridAutoSize) {
                    state.gridAutoSize = false;
                    if ($("cex-grid-auto-size")) $("cex-grid-auto-size").checked = false;
                }
            } else {
                state.presetKey = "custom";
            }
            syncSizeInputs();
            schedulePreview();
        });
        ["cex-w", "cex-h"].forEach(function (id) {
            $(id).addEventListener("input", function () {
                var mult = state.unit === "mm" ? 1 / 25.4 : 1;
                var wv = parseFloat($("cex-w").value), hv = parseFloat($("cex-h").value);
                if (wv > 0) state.wIn = wv * mult;
                if (hv > 0) state.hIn = hv * mult;
                state.presetKey = "custom";
                $("cex-preset").value = "custom";
                if (state.layout === "grid" && state.gridAutoSize) {
                    state.gridAutoSize = false;
                    if ($("cex-grid-auto-size")) $("cex-grid-auto-size").checked = false;
                }
                schedulePreview();
            });
        });
        $("cex-unit").addEventListener("change", function () {
            state.unit = this.value;
            syncSizeInputs();
        });
        $("cex-format").addEventListener("change", function () { state.format = this.value; syncFormatUi(); schedulePreview(); });
        $("cex-dpi").addEventListener("change", function () { state.dpi = parseInt(this.value, 10); updateInfo(); });
        $("cex-font").addEventListener("change", function () { state.font = this.value; schedulePreview(); });
        $("cex-fsize").addEventListener("change", function () { state.fontPt = parseInt(this.value, 10); schedulePreview(); });
        $("cex-palette").addEventListener("change", function () { state.palette = this.value; schedulePreview(); });
        $("cex-frame").addEventListener("change", function () { state.frame = this.checked; schedulePreview(); });
        $("cex-grid").addEventListener("change", function () { state.grid = this.checked; schedulePreview(); });
        $("cex-legend").addEventListener("change", function () {
            state.legend = this.value;
            applyAutoGridSizeIfEnabled();
            schedulePreview();
        });
        $("cex-lwidth").addEventListener("change", function () {
            state.lineWidth = this.value;
            schedulePreview();
        });
        $("cex-layout").addEventListener("change", function () {
            var prevLayout = state.layout;
            state.layout = this.value;
            $("cex-grid-opts").style.display = state.layout === "grid" ? "" : "none";
            if (state.layout === "grid" && prevLayout !== "grid") {
                state.prevOverlaySize = { presetKey: state.presetKey, wIn: state.wIn, hIn: state.hIn };
                applyAutoGridSizeIfEnabled();
            } else if (state.layout === "overlay" && prevLayout === "grid" && state.prevOverlaySize) {
                state.presetKey = state.prevOverlaySize.presetKey;
                state.wIn = state.prevOverlaySize.wIn;
                state.hIn = state.prevOverlaySize.hIn;
                syncSizeInputs();
            }
            schedulePreview();
        });
        $("cex-grid-cols").addEventListener("change", function () {
            state.gridCols = this.value;
            applyAutoGridSizeIfEnabled();
            schedulePreview();
        });
        $("cex-grid-shared-y").addEventListener("change", function () { state.gridSharedY = this.checked; schedulePreview(); });
        $("cex-grid-panel-labels").addEventListener("change", function () { state.gridPanelLabels = this.checked; schedulePreview(); });
        $("cex-grid-auto-size").addEventListener("change", function () {
            state.gridAutoSize = this.checked;
            applyAutoGridSizeIfEnabled();
            schedulePreview();
        });
        [["cex-ftitle", "title"], ["cex-fsub", "subtitle"], ["cex-fx", "xLabel"], ["cex-fy", "yLabel"], ["cex-fz", "zLabel"]].forEach(function (p) {
            $(p[0]).addEventListener("input", function () {
                state[p[1]] = this.value;
                if (p[1] === "title" || p[1] === "subtitle") {
                    applyAutoGridSizeIfEnabled();
                }
                schedulePreview();
            });
        });
        return modal;
    }

    function dimensions() {
        var wIn = Math.max(0.5, Math.min(20, state.wIn)), hIn = Math.max(0.5, Math.min(20, state.hIn));
        return {
            widthIn: wIn, heightIn: hIn,
            widthPx: wIn * CSS_DPI, heightPx: hIn * CSS_DPI,
            widthAttr: num(wIn) + "in", heightAttr: num(hIn) + "in"
        };
    }

    function syncSizeInputs() {
        var mult = state.unit === "mm" ? 25.4 : 1;
        var dec = state.unit === "mm" ? 1 : 2;
        $("cex-w").value = (state.wIn * mult).toFixed(dec);
        $("cex-h").value = (state.hIn * mult).toFixed(dec);
        $("cex-w").step = state.unit === "mm" ? "0.1" : "0.01";
        $("cex-h").step = state.unit === "mm" ? "0.1" : "0.01";
        $("cex-unit").value = state.unit;
        $("cex-preset").value = state.presetKey;
        updateInfo();
    }

    function syncFormatUi() {
        $("cex-format").value = state.format;
        $("cex-dpi-row").style.display = state.format === "png" ? "" : "none";
        var hint = $("cex-hint");
        if (state.format === "pdf") {
            hint.textContent = "Opens the print dialog with an exact @page size. Choose \u201cSave as PDF\u201d as the destination (margins: none).";
        } else if (state.format === "svg") {
            hint.textContent = "Clean standalone SVG (xmlns, viewBox, physical size) for LaTeX, Illustrator or Inkscape.";
        } else {
            hint.textContent = "PNG is rendered at the chosen DPI with the DPI embedded in the file metadata.";
        }
        $("cex-go").textContent = state.format === "pdf" ? "Print / Save PDF" : "Download " + state.format.toUpperCase();
        updateInfo();
    }

    function updateInfo() {
        if (!state) return;
        var d = dimensions();
        var txt = d.widthIn.toFixed(2) + " \u00d7 " + d.heightIn.toFixed(2) + " in (" +
            (d.widthIn * 25.4).toFixed(1) + " \u00d7 " + (d.heightIn * 25.4).toFixed(1) + " mm)";
        if (state.format === "png") {
            txt += " \u00b7 " + Math.round(d.widthIn * state.dpi) + " \u00d7 " + Math.round(d.heightIn * state.dpi) + " px @ " + state.dpi + " DPI";
        }
        $("cex-info").textContent = txt;
    }

    var previewTimer = null;
    function schedulePreview() {
        updateInfo();
        clearTimeout(previewTimer);
        previewTimer = setTimeout(renderPreview, 120);
    }

    function currentOptions() {
        return {
            title: state.title, subtitle: state.subtitle,
            xLabel: state.xLabel, yLabel: state.yLabel, zLabel: state.zLabel,
            legend: state.legend, font: state.font, fontPt: state.fontPt,
            palette: state.palette, frame: state.frame, grid: state.grid,
            lineWidth: state.lineWidth || "auto",
            layout: state.layout || "overlay",
            gridCols: state.gridCols || "auto",
            gridSharedY: state.gridSharedY !== false,
            gridPanelLabels: state.gridPanelLabels !== false
        };
    }

    function renderPreview() {
        if (!modal || modal.hidden || !state) return;
        var host = $("cex-preview");
        try {
            var svg = state.source.render(currentOptions(), dimensions());
            state.lastSvg = svg;
            var img = document.createElement("img");
            img.alt = "Publication figure preview";
            img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg);
            host.innerHTML = "";
            host.appendChild(img);
            $("cex-status").textContent = "";
        } catch (e) {
            host.textContent = "Preview failed: " + (e && e.message || e);
            $("cex-status").textContent = "";
        }
    }

    function openAcademic(source, initialOverrides) {
        ensureModal();
        var d = source.defaults();
        var ov = (initialOverrides && typeof initialOverrides === "object") ? initialOverrides : {};
        state = {
            source: source,
            format: "png", dpi: 300,
            presetKey: "ieee1", wIn: PRESETS.ieee1.w, hIn: PRESETS.ieee1.h, unit: "in",
            font: "serif", fontPt: 9, palette: "okabe", frame: true, grid: false,
            lineWidth: (ov.lineWidth != null && ov.lineWidth !== "") ? String(ov.lineWidth) : "auto",
            layout: "overlay", gridCols: "auto", gridSharedY: true, gridPanelLabels: true,
            gridAutoSize: true, prevOverlaySize: null,
            legend: d.legend || "bottom",
            title: d.title || "", subtitle: d.subtitle || "",
            xLabel: d.xLabel || "", yLabel: d.yLabel || "", zLabel: d.zLabel || "",
            lastSvg: null, opener: document.activeElement
        };
        var gc = (typeof source.groupCount === "function") ? source.groupCount() : (Number(source.groupCount) || 0);
        var canGrid = (source.kind === "highcharts" && gc > 1);
        if (canGrid && ov.layout === "grid") {
            state.prevOverlaySize = { presetKey: state.presetKey, wIn: state.wIn, hIn: state.hIn };
            state.layout = "grid";
            if (ov.gridCols) state.gridCols = String(ov.gridCols);
            if (typeof ov.gridSharedY === "boolean") state.gridSharedY = ov.gridSharedY;
            if (typeof ov.gridPanelLabels === "boolean") state.gridPanelLabels = ov.gridPanelLabels;
            if (typeof ov.gridAutoSize === "boolean") state.gridAutoSize = ov.gridAutoSize;
        }
        $("cex-format").value = "png";
        $("cex-dpi").value = "300";
        $("cex-font").value = "serif";
        $("cex-fsize").value = "9";
        $("cex-palette").value = "okabe";
        $("cex-frame").checked = true;
        $("cex-grid").checked = false;
        $("cex-legend").value = state.legend;
        var lwEl = $("cex-lwidth");
        if (lwEl) {
            lwEl.value = state.lineWidth;
            if (lwEl.value !== state.lineWidth) {
                state.lineWidth = "auto";
                lwEl.value = "auto";
            }
        }
        $("cex-lwidth-row").style.display = source.is3d ? "none" : "";
        $("cex-layout").value = state.layout;
        $("cex-grid-cols").value = state.gridCols;
        $("cex-grid-shared-y").checked = state.gridSharedY;
        $("cex-grid-panel-labels").checked = state.gridPanelLabels;
        $("cex-grid-auto-size").checked = state.gridAutoSize;
        $("cex-layout-row").style.display = canGrid ? "" : "none";
        $("cex-grid-opts").style.display = (canGrid && state.layout === "grid") ? "" : "none";
        $("cex-ftitle").value = state.title;
        $("cex-fsub").value = state.subtitle;
        $("cex-fx").value = state.xLabel;
        $("cex-fy").value = state.yLabel;
        $("cex-fz").value = state.zLabel;
        $("cex-fz-row").style.display = source.is3d ? "" : "none";
        $("cex-title").textContent = "Academic Figure Export";
        if (canGrid && state.layout === "grid" && state.gridAutoSize) {
            applyAutoGridSizeIfEnabled();
        } else {
            syncSizeInputs();
        }
        syncFormatUi();
        modal.hidden = false;
        document.documentElement.classList.add("cex-open");
        renderPreview();
        var go = $("cex-go");
        if (go && go.focus) go.focus();
    }

    function closeModal() {
        if (!modal || modal.hidden) return;
        modal.hidden = true;
        clearTimeout(previewTimer);
        document.documentElement.classList.remove("cex-open");
        $("cex-preview").innerHTML = "";
        var opener = state && state.opener;
        state = null;
        if (opener && opener.focus) { try { opener.focus(); } catch (e) { /* ignore */ } }
    }

    function doExport() {
        if (!state) return;
        var btn = $("cex-go");
        var st = $("cex-status");
        var d = dimensions();
        var o = currentOptions();
        var fmt = state.format, dpi = state.dpi;
        var name = state.source.name || "figure";
        var svg;
        try {
            svg = state.source.render(o, d);
        } catch (e) {
            st.textContent = "Export failed: " + (e && e.message || e);
            return;
        }
        if (fmt === "svg") {
            downloadBlob(new Blob([svg], { type: "image/svg+xml;charset=utf-8" }), name + "_academic.svg");
            st.textContent = "SVG saved.";
            toast("Saved " + name + "_academic.svg");
        } else if (fmt === "pdf") {
            printPdf(svg, d, name + "_academic");
            st.textContent = "Print dialog opened \u2013 choose Save as PDF.";
        } else {
            btn.disabled = true;
            st.textContent = "Rendering " + dpi + " DPI PNG\u2026";
            svgToPngBlob(svg, d.widthPx, d.heightPx, dpi / CSS_DPI, "#FFFFFF").then(function (b) {
                return pngWithDpi(b, dpi);
            }).then(function (b) {
                var fname = name + "_academic_" + dpi + "dpi.png";
                downloadBlob(b, fname);
                st.textContent = "PNG saved.";
                toast("Saved " + fname);
            }).catch(function (e) {
                st.textContent = "Export failed: " + (e && e.message || e);
            }).then(function () { btn.disabled = false; });
        }
    }

    /* ------------------------------------------------------------- Toolbars */

    var ICON_SAVE = '<svg class="cex-ico" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3v12m0 0 4-4m-4 4-4-4M5 21h14"/></svg>';
    var ICON_ACAD = '<svg class="cex-ico" viewBox="0 0 24 24" aria-hidden="true"><path d="M22 10 12 5 2 10l10 5 10-5zM6 12v5c3 2.2 9 2.2 12 0v-5"/></svg>';

    function buildToolbar(onSave, onAcademic, extraClass) {
        var tb = document.createElement("div");
        tb.className = "chart-export-toolbar" + (extraClass ? " " + extraClass : "");
        tb.setAttribute("role", "toolbar");
        tb.setAttribute("aria-label", "Chart export");
        tb.setAttribute("data-chart-export-toolbar", "1");
        tb.innerHTML =
            '<button type="button" class="cex-btn" data-act="save" title="Save as PNG (2x, current theme)" aria-label="Save chart as PNG">' +
            ICON_SAVE + '<span class="cex-label">Save</span></button>' +
            '<button type="button" class="cex-btn" data-act="academic" title="Academic Save: publication-ready PNG / SVG / PDF" aria-label="Academic Save">' +
            ICON_ACAD + '<span class="cex-label">Academic Save</span></button>';
        ["mousedown", "mouseup", "click", "dblclick", "touchstart", "pointerdown"].forEach(function (ev) {
            tb.addEventListener(ev, function (e) { e.stopPropagation(); });
        });
        tb.addEventListener("click", function (e) {
            var b = e.target.closest ? e.target.closest("button[data-act]") : null;
            if (!b) return;
            e.preventDefault();
            if (b.getAttribute("data-act") === "save") onSave(); else onAcademic();
        });
        return tb;
    }

    function ensureChartToolbar(chart) {
        if (!chart || !chart.container || !chart.renderTo) return null;
        var rt = chart.renderTo;
        if (rt.hasAttribute && (rt.hasAttribute("data-chart-export-clone") || rt.hasAttribute("data-no-chart-export"))) return null;
        var host = chart.container;
        var tb = null;
        for (var i = 0; i < host.children.length; i++) {
            if (host.children[i].getAttribute && host.children[i].getAttribute("data-chart-export-toolbar")) { tb = host.children[i]; break; }
        }
        if (!tb) {
            tb = buildToolbar(
                function () { quickSaveChart(chart); },
                function () { openAcademic(highchartsSource(chart)); }
            );
            host.appendChild(tb);
        }
        tb.classList.toggle("is-compact", (chart.chartWidth || host.clientWidth || 0) < 420);
        return tb;
    }

    var canvasHandles = new WeakMap();

    function attachCanvas(canvasEl, getExportSpec) {
        if (!canvasEl || !canvasEl.parentElement) return null;
        var existing = canvasHandles.get(canvasEl);
        if (existing) { existing.getSpec = getExportSpec || existing.getSpec; return existing; }
        var parent = canvasEl.parentElement;
        if (window.getComputedStyle(parent).position === "static") parent.style.position = "relative";
        var handle = { getSpec: getExportSpec };
        var tb = buildToolbar(
            function () { quickSaveCanvas(canvasEl, safeSpec(handle)); },
            function () { openAcademic(canvasSource(canvasEl, function () { return safeSpec(handle); })); },
            "is-canvas-toolbar"
        );
        tb.setAttribute("data-canvas-id", canvasEl.id || "");
        parent.appendChild(tb);
        function syncVisibility() {
            var cs = window.getComputedStyle(canvasEl);
            var hidden = cs.display === "none" || canvasEl.classList.contains("is-hidden");
            tb.style.display = hidden ? "none" : "";
        }
        syncVisibility();
        if (typeof MutationObserver !== "undefined") {
            handle.observer = new MutationObserver(syncVisibility);
            handle.observer.observe(canvasEl, { attributes: true, attributeFilter: ["class", "style"] });
        }
        handle.toolbar = tb;
        handle.destroy = function () {
            if (handle.observer) handle.observer.disconnect();
            if (tb.parentNode) tb.parentNode.removeChild(tb);
            canvasHandles.delete(canvasEl);
        };
        canvasHandles.set(canvasEl, handle);
        return handle;
    }

    function safeSpec(handle) {
        try { return (typeof handle.getSpec === "function" ? handle.getSpec() : handle.getSpec) || {}; }
        catch (e) { return {}; }
    }

    /* ------------------------------------------------------------- Bootstrap */

    function installHighchartsHook() {
        if (typeof Highcharts === "undefined" || typeof Highcharts.addEvent !== "function" || !Highcharts.Chart) return;
        if (Highcharts.__signalmlExportHooked) return;
        Highcharts.__signalmlExportHooked = true;
        try {
            // Never reach for a remote export server; the exporting module is not used at all.
            Highcharts.setOptions({ exporting: { enabled: false } });
        } catch (e) { /* ignore */ }
        Highcharts.addEvent(Highcharts.Chart, "load", function () { ensureChartToolbar(this); });
        // Re-ensure after redraws (container re-creation, chart.update) without duplicating.
        Highcharts.addEvent(Highcharts.Chart, "redraw", function () { ensureChartToolbar(this); });
        sweep();
    }

    function sweep() {
        if (typeof Highcharts === "undefined" || !Array.isArray(Highcharts.charts)) return;
        Highcharts.charts.forEach(function (c) { if (c) ensureChartToolbar(c); });
    }

    var api = {
        attachCanvas: attachCanvas,
        attachChart: ensureChartToolbar,
        sweep: sweep,
        openAcademic: function (chartOrSource, initialOverrides) {
            if (chartOrSource && chartOrSource.render && chartOrSource.defaults) openAcademic(chartOrSource, initialOverrides);
            else openAcademic(highchartsSource(chartOrSource), initialOverrides);
        },
        quickSave: quickSaveChart,
        // exposed for tests / advanced use
        serializeSvg: serializeSvg,
        svgToPngBlob: svgToPngBlob,
        render3DSvg: render3DSvg,
        buildCloneOptions: buildCloneOptions,
        injectStdBandsIntoSvg: injectStdBandsIntoSvg,
        injectHeatmapIntoSvg: injectHeatmapIntoSvg,
        detectExportGroups: detectExportGroups,
        renderHighchartsGridSvg: renderHighchartsGridSvg,
        computeAutoGridDimensions: computeAutoGridDimensions,
        PRESETS: PRESETS,
        PALETTES: PALETTES,
        FONT_STACKS: FONT_STACKS
    };
    S().ChartExport = api;
    window.ChartExport = api;

    installHighchartsHook();
    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", sweep);
    }
})();
