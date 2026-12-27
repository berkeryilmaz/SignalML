import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.database import ensure_default_project, init_database
from app.main import app


ROOT_DIR = Path(__file__).resolve().parents[2]
CHART_EXPORT_JS = ROOT_DIR / "backend" / "app" / "static" / "js" / "chart_export.js"
PCA_VISUALIZER_JS = ROOT_DIR / "backend" / "app" / "static" / "js" / "pca_visualizer.js"
CLUSTER_ANALYSIS_JS = ROOT_DIR / "backend" / "app" / "static" / "js" / "cluster_analysis.js"
STYLE_CSS = ROOT_DIR / "backend" / "app" / "static" / "css" / "style.css"
BASE_HTML = ROOT_DIR / "backend" / "app" / "templates" / "base.html"


@pytest.fixture(scope="module")
def client():
    init_database()
    ensure_default_project()
    with TestClient(app) as c:
        yield c


def test_static_serving_and_offline_guarantees(client):
    res = client.get("/static/js/chart_export.js")
    assert res.status_code == 200
    js = res.text
    assert len(js) > 1000

    # Zero external export servers or network calls (only W3C SVG/xlink XML namespaces allowed)
    assert "export.highcharts.com" not in js
    assert "fetch(" not in js
    assert "XMLHttpRequest" not in js
    urls = re.findall(r"https?://[^\s'\"`<>]+", js)
    assert all(u in {"http://www.w3.org/2000/svg", "http://www.w3.org/1999/xlink"} for u in urls), urls

    res_pca = client.get("/static/js/pca_visualizer.js")
    assert res_pca.status_code == 200
    assert "ChartExport.attachCanvas" in res_pca.text

    res_css = client.get("/static/css/style.css")
    assert res_css.status_code == 200
    assert ".chart-export-toolbar" in res_css.text
    assert ".cex-overlay" in res_css.text
    assert ".cex-dialog" in res_css.text


def test_base_html_and_pages_include_chart_export_after_app_js(client):
    base_src = BASE_HTML.read_text(encoding="utf-8")
    app_idx = base_src.find('/static/js/app.js')
    export_idx = base_src.find('/static/js/chart_export.js')
    assert app_idx != -1
    assert export_idx != -1
    assert app_idx < export_idx
    assert "exporting.js" not in base_src

    for route in ["/dashboard", "/clustering", "/training", "/signal-processing", "/data-manager"]:
        r = client.get(route)
        assert r.status_code == 200
        html = r.text
        pos_app = html.find('/static/js/app.js')
        pos_exp = html.find('/static/js/chart_export.js')
        assert pos_app != -1 and pos_exp != -1 and pos_app < pos_exp


def test_js_syntax_with_node():
    node = shutil.which("node")
    assert node is not None, "node binary is required for JS syntax checks"
    proc = subprocess.run(
        [node, "--check", str(CHART_EXPORT_JS), str(PCA_VISUALIZER_JS), str(CLUSTER_ANALYSIS_JS)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_key_export_apis_presets_and_styles_present():
    js = CHART_EXPORT_JS.read_text(encoding="utf-8")
    for token in [
        "SignalML",
        "ChartExport",
        "attachCanvas",
        "attachChart",
        "openAcademic",
        "quickSave",
        "serializeSvg",
        "svgToPngBlob",
        "render3DSvg",
        'Highcharts.addEvent(Highcharts.Chart, "load"',
        'Highcharts.addEvent(Highcharts.Chart, "redraw"',
        "getThemePalette",
        "IEEE Single Column",
        "IEEE Double Column",
        "Nature Full Width",
        "Elsevier Single",
        "Elsevier Double",
        "Okabe-Ito",
        "High-Contrast Print",
        "Grayscale",
        "Keep Original",
        "plotBorderWidth",
        "plotBorderColor",
        "@page",
        "pHYs",
        "300",
        "600",
    ]:
        assert token in js, f"Missing expected export feature token: {token}"


def test_node_runtime_chart_export_apis_and_3d_svg():
    node = shutil.which("node")
    assert node is not None

    script = r"""
const fs = require("fs");
const vm = require("vm");

function makeEl(tag) {
    const attrs = {};
    const style = {};
    const children = [];
    const cls = new Set();
    const el = {
        tagName: tag.toUpperCase(),
        nodeType: 1,
        nodeName: tag.toLowerCase(),
        style,
        children,
        parentElement: null,
        parentNode: null,
        classList: {
            add: (...xs) => xs.forEach(x => cls.add(x)),
            remove: (...xs) => xs.forEach(x => cls.delete(x)),
            contains: (x) => cls.has(x),
            toggle: (x, force) => {
                if (force === undefined) {
                    if (cls.has(x)) cls.delete(x); else cls.add(x);
                } else if (force) cls.add(x); else cls.delete(x);
            }
        },
        set className(v) { cls.clear(); String(v).split(/\s+/).filter(Boolean).forEach(x => cls.add(x)); },
        get className() { return Array.from(cls).join(" "); },
        setAttribute: (k, v) => { attrs[k] = String(v); if (k === "id") el.id = String(v); },
        getAttribute: (k) => (k in attrs ? attrs[k] : null),
        hasAttribute: (k) => k in attrs,
        appendChild: (c) => { c.parentElement = el; c.parentNode = el; children.push(c); return c; },
        removeChild: (c) => {
            const idx = children.indexOf(c);
            if (idx >= 0) children.splice(idx, 1);
            c.parentElement = null; c.parentNode = null;
            return c;
        },
        addEventListener: () => {},
        querySelector: () => null,
        querySelectorAll: () => []
    };
    return el;
}

const listeners = {};
const hcEvents = {};
const mockWindow = {
    SignalML: {
        getThemePalette: () => ({ surface1: "#111113", textPrimary: "#edeef0" })
    },
    devicePixelRatio: 2,
    getComputedStyle: (el) => ({
        backgroundColor: el && el.style && el.style.backgroundColor ? el.style.backgroundColor : "transparent",
        position: el && el.style && el.style.position ? el.style.position : "relative",
        display: el && el.style && el.style.display ? el.style.display : "block"
    }),
    Highcharts: {
        Chart: function () {},
        charts: [],
        setOptions: () => {},
        addEvent: (cls, ev, fn) => { (hcEvents[ev] = hcEvents[ev] || []).push(fn); }
    },
    document: {
        readyState: "complete",
        documentElement: makeEl("html"),
        body: makeEl("body"),
        createElement: makeEl,
        getElementById: () => null,
        addEventListener: (ev, fn) => { listeners[ev] = fn; }
    },
    MutationObserver: class { observe() {} disconnect() {} }
};
mockWindow.window = mockWindow;
mockWindow.SignalML = mockWindow.SignalML;

const code = fs.readFileSync(process.argv[1], "utf8");
vm.runInNewContext(code, mockWindow);

const CE = mockWindow.SignalML.ChartExport;
if (!CE) throw new Error("SignalML.ChartExport not registered");

// 1. Highcharts toolbar hook + no duplicate toolbars on repeated load/redraw
const renderTo = makeEl("div");
const container = makeEl("div");
const chart = { renderTo, container, chartWidth: 640, chartHeight: 400 };
hcEvents.load.forEach(fn => fn.call(chart));
hcEvents.redraw.forEach(fn => fn.call(chart));
hcEvents.redraw.forEach(fn => fn.call(chart));
if (container.children.length !== 1) {
    throw new Error("Expected exactly 1 toolbar, got " + container.children.length);
}
const tb = container.children[0];
if (!tb.innerHTML.includes("Save") || !tb.innerHTML.includes("Academic Save")) {
    throw new Error("Toolbar missing Save / Academic Save buttons");
}

// 2. Hidden clone containers must not receive a toolbar
const cloneRt = makeEl("div");
cloneRt.setAttribute("data-chart-export-clone", "1");
const cloneContainer = makeEl("div");
hcEvents.load.forEach(fn => fn.call({ renderTo: cloneRt, container: cloneContainer }));
if (cloneContainer.children.length !== 0) {
    throw new Error("Clone chart should not get a toolbar");
}

// 3. Canvas attachCanvas wiring
const parent = makeEl("div");
const cvs = makeEl("canvas");
cvs.id = "pca-3d-canvas";
parent.appendChild(cvs);
const handle = CE.attachCanvas(cvs, () => ({
    filename: "pca_3d",
    title: "3D PCA <Test>",
    axisLabels: ["PC1", "PC2", "PC3"],
    rotX: 0.4,
    rotY: 0.6,
    zoom: 1,
    groups: [
        { id: 0, name: "Cluster 0 (2)", color: "#0090ff", hidden: false },
        { id: 1, name: "Cluster 1 (1)", color: "#30a46c", hidden: false }
    ],
    points: [
        { x: -1, y: 0, z: 1, group: 0 },
        { x: 1, y: 1, z: -1, group: 0 },
        { x: 0, y: -1, z: 0, group: 1 }
    ]
}));
if (!handle || !handle.toolbar || !parent.children.includes(handle.toolbar)) {
    throw new Error("attachCanvas failed to append toolbar");
}

// 4. 3D SVG rendering (Okabe-Ito + Grayscale)
const svgOkabe = CE.render3DSvg({
    axisLabels: ["PC1", "PC2", "PC3"],
    rotX: 0.4, rotY: 0.6, zoom: 1,
    groups: [{ id: 0, name: "C0", hidden: false }, { id: 1, name: "C1", hidden: false }],
    points: [{ x: 0, y: 0, z: 0, group: 0 }, { x: 1, y: 1, z: 1, group: 1 }]
}, {
    title: "3D PCA <Test>", subtitle: "", xLabel: "PC1", yLabel: "PC2", zLabel: "PC3",
    legend: "right", font: "serif", fontPt: 9, palette: "okabe", frame: true, grid: true
}, { widthIn: 3.5, heightIn: 2.6, widthPx: 336, heightPx: 249.6, widthAttr: "3.5in", heightAttr: "2.6in" });

const svgGray = CE.render3DSvg({
    axisLabels: ["PC1", "PC2", "PC3"],
    rotX: 0.4, rotY: 0.6, zoom: 1,
    groups: [{ id: 0, name: "C0", hidden: false }, { id: 1, name: "C1", hidden: false }],
    points: [{ x: 0, y: 0, z: 0, group: 0 }, { x: 1, y: 1, z: 1, group: 1 }]
}, {
    title: "Gray", subtitle: "", xLabel: "PC1", yLabel: "PC2", zLabel: "PC3",
    legend: "bottom", font: "sans", fontPt: 10, palette: "gray", frame: false, grid: false
}, { widthIn: 3.5, heightIn: 2.6, widthPx: 336, heightPx: 249.6, widthAttr: "3.5in", heightAttr: "2.6in" });

console.log(JSON.stringify({
    presetCount: Object.keys(CE.PRESETS).length,
    paletteCount: Object.keys(CE.PALETTES).length,
    okabeHasXmlns: svgOkabe.includes('xmlns="http://www.w3.org/2000/svg"'),
    okabeHasSize: svgOkabe.includes('width="3.5in"') && svgOkabe.includes('height="2.6in"'),
    okabeHasWhiteBg: svgOkabe.includes('fill="#FFFFFF"'),
    okabeHasColor: svgOkabe.includes("#0072B2") && svgOkabe.includes("#D55E00"),
    okabeEscapedTitle: svgOkabe.includes("3D PCA &lt;Test&gt;"),
    grayHasRectMarker: svgGray.includes("<rect ")
}));
"""

    proc = subprocess.run(
        [node, "-e", script, str(CHART_EXPORT_JS)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    res = json.loads(proc.stdout.strip())
    assert res["presetCount"] == 6
    assert res["paletteCount"] == 4
    assert res["okabeHasXmlns"] is True
    assert res["okabeHasSize"] is True
    assert res["okabeHasWhiteBg"] is True
    assert res["okabeHasColor"] is True
    assert res["okabeEscapedTitle"] is True
    assert res["grayHasRectMarker"] is True


def test_node_runtime_cluster_waveform_mean_solid_and_std_band():
    node = shutil.which("node")
    assert node is not None

    script = r"""
const fs = require("fs");
const vm = require("vm");

function deepMerge(...objs) {
    const out = {};
    for (const src of objs) {
        if (!src || typeof src !== "object") continue;
        for (const [k, v] of Object.entries(src)) {
            if (Array.isArray(v)) {
                out[k] = v.map(item => (item && typeof item === "object" && !Array.isArray(item) ? deepMerge(item) : item));
            } else if (v && typeof v === "object") {
                out[k] = deepMerge(out[k] && typeof out[k] === "object" && !Array.isArray(out[k]) ? out[k] : {}, v);
            } else {
                out[k] = v;
            }
        }
    }
    return out;
}

function makeEl(tag) {
    const attrs = {};
    const style = {};
    const children = [];
    const cls = new Set();
    const el = {
        tagName: tag.toUpperCase(),
        nodeType: 1,
        nodeName: tag.toLowerCase(),
        style,
        children,
        attrs,
        parentElement: null,
        parentNode: null,
        get firstChild() { return children.length ? children[0] : null; },
        classList: {
            add: (...xs) => xs.forEach(x => cls.add(x)),
            remove: (...xs) => xs.forEach(x => cls.delete(x)),
            contains: (x) => cls.has(x),
            toggle: (x, force) => {
                if (force === undefined) {
                    if (cls.has(x)) cls.delete(x); else cls.add(x);
                } else if (force) cls.add(x); else cls.delete(x);
            }
        },
        set className(v) { cls.clear(); String(v).split(/\s+/).filter(Boolean).forEach(x => cls.add(x)); },
        get className() { return Array.from(cls).join(" "); },
        setAttribute: (k, v) => {
            attrs[k] = String(v);
            if (k === "id") el.id = String(v);
            if (k === "class") el.className = String(v);
        },
        getAttribute: (k) => (k in attrs ? attrs[k] : null),
        hasAttribute: (k) => k in attrs,
        appendChild: (c) => { c.parentElement = el; c.parentNode = el; children.push(c); return c; },
        insertBefore: (c, ref) => {
            c.parentElement = el;
            c.parentNode = el;
            const idx = ref ? children.indexOf(ref) : -1;
            if (idx >= 0) children.splice(idx, 0, c);
            else children.push(c);
            return c;
        },
        removeChild: (c) => {
            const idx = children.indexOf(c);
            if (idx >= 0) children.splice(idx, 1);
            c.parentElement = null; c.parentNode = null;
            return c;
        },
        addEventListener: () => {},
        querySelector: (sel) => {
            const match = (node) => {
                if (sel.startsWith(".")) return node.classList.contains(sel.slice(1));
                return node.nodeName === sel.toLowerCase();
            };
            for (const c of children) {
                if (match(c)) return c;
                const found = c.querySelector(sel);
                if (found) return found;
            }
            return null;
        },
        querySelectorAll: () => []
    };
    return el;
}

const mockWindow = {
    SignalML: {
        getThemePalette: () => ({ surface1: "#111113", textPrimary: "#edeef0" })
    },
    devicePixelRatio: 2,
    getComputedStyle: () => ({ backgroundColor: "transparent", position: "relative", display: "block" }),
    Highcharts: {
        Chart: function () {},
        charts: [],
        merge: deepMerge,
        setOptions: () => {},
        addEvent: () => {}
    },
    document: {
        readyState: "complete",
        documentElement: makeEl("html"),
        body: makeEl("body"),
        createElement: makeEl,
        createElementNS: (_ns, tag) => makeEl(tag),
        getElementById: () => null,
        addEventListener: () => {}
    },
    MutationObserver: class { observe() {} disconnect() {} }
};
mockWindow.window = mockWindow;

const code = fs.readFileSync(process.argv[1], "utf8");
vm.runInNewContext(code, mockWindow);

const CE = mockWindow.SignalML.ChartExport;
if (typeof CE.buildCloneOptions !== "function") throw new Error("buildCloneOptions not exposed");
if (typeof CE.injectStdBandsIntoSvg !== "function") throw new Error("injectStdBandsIntoSvg not exposed");

function makeMockWaveformChart(withCustomRoles) {
    const mkSeries = (opts) => ({
        type: opts.type || "line",
        name: opts.name,
        color: opts.color,
        visible: true,
        userOptions: opts,
        options: opts
    });
    const series = [
        mkSeries({
            name: "Sample #1", type: "line", color: "#ff5500",
            data: [[0, 0.8], [1, 1.9], [2, 1.1]],
            ...(withCustomRoles ? { custom: { academicRole: "faded_sample" } } : {})
        }),
        mkSeries({
            name: "Sample #2", type: "line", color: "#ff5500",
            data: [[0, 1.2], [1, 2.1], [2, 0.9]],
            ...(withCustomRoles ? { custom: { academicRole: "faded_sample" } } : {})
        }),
        mkSeries({
            name: "+1\u03c3 Upper Bound", type: "line", color: "#777b84", dashStyle: "Dash",
            data: [[0, 1.5], [1, 2.6], [2, 1.4]],
            ...(withCustomRoles ? { custom: { academicRole: "std_upper" } } : {})
        }),
        mkSeries({
            name: "-1\u03c3 Lower Bound", type: "line", color: "#777b84", dashStyle: "Dash",
            data: [[0, 0.5], [1, 1.4], [2, 0.6]],
            ...(withCustomRoles ? { custom: { academicRole: "std_lower" } } : {})
        }),
        mkSeries({
            name: "Group Mean (N=42)", type: "line", color: "#ff5500", lineWidth: 2.5,
            data: [[0, 1.0], [1, 2.0], [2, 1.0]],
            ...(withCustomRoles ? { custom: { academicRole: "mean" } } : {})
        })
    ];
    return {
        userOptions: { chart: { type: "line" }, xAxis: {}, yAxis: {} },
        xAxis: [{ userOptions: {} }],
        yAxis: [{ userOptions: {} }],
        series
    };
}

const results = {};
for (const palette of ["okabe", "gray", "original"]) {
    const opts = CE.buildCloneOptions(
        makeMockWaveformChart(true),
        { title: "Cluster 0", subtitle: "", xLabel: "Time", yLabel: "Amp", legend: "bottom", font: "serif", fontPt: 9, palette, frame: true, grid: false },
        336, 250
    );
    const meanS = opts.series.find(s => s.name === "Group Mean (N=42)");
    const upperS = opts.series.find(s => s.name === "+1\u03c3 Upper Bound");
    const lowerS = opts.series.find(s => s.name === "-1\u03c3 Lower Bound");
    const legendBandS = opts.series.find(s => s.name === "\u00b11\u03c3");
    const fadedS = opts.series.filter(s => s.name.startsWith("Sample #"));
    results[palette] = {
        meanDashStyle: meanS.dashStyle,
        meanColor: meanS.color,
        meanLineWidth: meanS.lineWidth,
        meanMarkerEnabled: meanS.marker && meanS.marker.enabled,
        meanZIndex: meanS.zIndex,
        upperLineWidth: upperS.lineWidth,
        upperShowInLegend: upperS.showInLegend,
        lowerLineWidth: lowerS.lineWidth,
        lowerShowInLegend: lowerS.showInLegend,
        legendBandType: legendBandS && legendBandS.type,
        legendBandShowInLegend: legendBandS && legendBandS.showInLegend,
        legendBandColor: legendBandS && legendBandS.color,
        fadedAllSolid: fadedS.every(s => s.dashStyle === "Solid" && s.showInLegend === false && s.lineWidth === 0.7),
        bandCount: opts._academicStdBands ? opts._academicStdBands.length : 0,
        bandFill: opts._academicStdBands && opts._academicStdBands[0].fill,
        bandUpperLen: opts._academicStdBands && opts._academicStdBands[0].upper.length,
        bandLowerLen: opts._academicStdBands && opts._academicStdBands[0].lower.length
    };
}

// Fallback by name (no custom.academicRole)
const fallbackOpts = CE.buildCloneOptions(
    makeMockWaveformChart(false),
    { title: "", subtitle: "", xLabel: "", yLabel: "", legend: "bottom", font: "serif", fontPt: 9, palette: "gray", frame: true, grid: false },
    336, 250
);
const fallbackMean = fallbackOpts.series.find(s => s.name === "Group Mean (N=42)");

// Test injectStdBandsIntoSvg
const svgEl = makeEl("svg");
const seriesGroup = makeEl("g");
seriesGroup.setAttribute("class", "highcharts-series-group");
const existingMeanGroup = makeEl("g");
existingMeanGroup.setAttribute("class", "highcharts-series-mean");
seriesGroup.appendChild(existingMeanGroup);
svgEl.appendChild(seriesGroup);

const mockClone = {
    plotLeft: 40,
    plotTop: 20,
    plotWidth: 280,
    plotHeight: 180,
    xAxis: [{ toPixels: (x) => 40 + x * 100 }],
    yAxis: [{ toPixels: (y) => 200 - y * 50 }]
};
CE.injectStdBandsIntoSvg(mockClone, svgEl, [{
    upper: [[0, 1.5], [1, 2.6], [2, NaN], [2, 1.4]],
    lower: [[0, 0.5], [1, 1.4], [2, 0.6]],
    fill: "#0072B2",
    fillOpacity: 0.22
}]);

const injectedPath = seriesGroup.children[0];
const defs = svgEl.querySelector("defs");
const clipPath = defs && defs.querySelector("clipPath");
const clipRect = clipPath && clipPath.querySelector("rect");

console.log(JSON.stringify({
    results,
    fallbackMeanDashStyle: fallbackMean.dashStyle,
    fallbackBandCount: fallbackOpts._academicStdBands ? fallbackOpts._academicStdBands.length : 0,
    injectedIsFirstChild: injectedPath && injectedPath.nodeName === "path" && seriesGroup.children[1] === existingMeanGroup,
    injectedClass: injectedPath && injectedPath.getAttribute("class"),
    injectedFill: injectedPath && injectedPath.getAttribute("fill"),
    injectedFillOpacity: injectedPath && injectedPath.getAttribute("fill-opacity"),
    injectedStroke: injectedPath && injectedPath.getAttribute("stroke"),
    injectedClipPath: injectedPath && injectedPath.getAttribute("clip-path"),
    injectedD: injectedPath && injectedPath.getAttribute("d"),
    clipId: clipPath && clipPath.getAttribute("id"),
    clipRectWidth: clipRect && clipRect.getAttribute("width"),
    clipRectHeight: clipRect && clipRect.getAttribute("height")
}));
"""

    proc = subprocess.run(
        [node, "-e", script, str(CHART_EXPORT_JS)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    data = json.loads(proc.stdout.strip())

    for pal, expected_mean_color, expected_band_color in [
        ("okabe", "#0072B2", "#0072B2"),
        ("gray", "#000000", "#808080"),
        ("original", "#ff5500", "#ff5500"),
    ]:
        r = data["results"][pal]
        assert r["meanDashStyle"] == "Solid", (pal, r)
        assert r["meanColor"] == expected_mean_color, (pal, r)
        assert r["meanLineWidth"] >= 2, (pal, r)
        assert r["meanMarkerEnabled"] is False, (pal, r)
        assert r["meanZIndex"] == 100, (pal, r)
        assert r["upperLineWidth"] == 0, (pal, r)
        assert r["upperShowInLegend"] is False, (pal, r)
        assert r["lowerLineWidth"] == 0, (pal, r)
        assert r["lowerShowInLegend"] is False, (pal, r)
        assert r["legendBandType"] == "area", (pal, r)
        assert r["legendBandShowInLegend"] is True, (pal, r)
        assert r["legendBandColor"] == expected_band_color, (pal, r)
        assert r["fadedAllSolid"] is True, (pal, r)
        assert r["bandCount"] == 1, (pal, r)
        assert r["bandFill"] == expected_band_color, (pal, r)
        assert r["bandUpperLen"] == 3, (pal, r)
        assert r["bandLowerLen"] == 3, (pal, r)

    assert data["fallbackMeanDashStyle"] == "Solid"
    assert data["fallbackBandCount"] == 1

    assert data["injectedIsFirstChild"] is True
    assert data["injectedClass"] == "cex-std-band"
    assert data["injectedFill"] == "#0072B2"
    assert data["injectedFillOpacity"] == "0.22"
    assert data["injectedStroke"] == "none"
    assert data["injectedClipPath"] == f"url(#{data['clipId']})"
    assert data["injectedD"].startswith("M ") and data["injectedD"].endswith(" Z")
    assert "NaN" not in data["injectedD"]
    assert data["clipRectWidth"] == "280"
    assert data["clipRectHeight"] == "180"


def test_node_runtime_heatmap_and_errorbar_academic_export():
    node = shutil.which("node")
    assert node is not None

    script = r"""
const fs = require("fs");
const vm = require("vm");

function deepMerge(...objs) {
    const out = {};
    for (const src of objs) {
        if (!src || typeof src !== "object") continue;
        for (const [k, v] of Object.entries(src)) {
            if (Array.isArray(v)) {
                out[k] = v.map(item => (item && typeof item === "object" && !Array.isArray(item) ? deepMerge(item) : item));
            } else if (v && typeof v === "object") {
                out[k] = deepMerge(out[k] && typeof out[k] === "object" && !Array.isArray(out[k]) ? out[k] : {}, v);
            } else {
                out[k] = v;
            }
        }
    }
    return out;
}

function makeEl(tag) {
    const attrs = {};
    const style = {};
    const children = [];
    const cls = new Set();
    const el = {
        tagName: tag.toUpperCase(),
        nodeType: 1,
        nodeName: tag.toLowerCase(),
        textContent: "",
        style,
        children,
        attrs,
        parentElement: null,
        parentNode: null,
        get firstChild() { return children.length ? children[0] : null; },
        classList: {
            add: (...xs) => xs.forEach(x => cls.add(x)),
            remove: (...xs) => xs.forEach(x => cls.delete(x)),
            contains: (x) => cls.has(x),
            toggle: (x, force) => {
                if (force === undefined) {
                    if (cls.has(x)) cls.delete(x); else cls.add(x);
                } else if (force) cls.add(x); else cls.delete(x);
            }
        },
        set className(v) { cls.clear(); String(v).split(/\s+/).filter(Boolean).forEach(x => cls.add(x)); },
        get className() { return Array.from(cls).join(" "); },
        setAttribute: (k, v) => {
            attrs[k] = String(v);
            if (k === "id") el.id = String(v);
            if (k === "class") el.className = String(v);
        },
        getAttribute: (k) => (k in attrs ? attrs[k] : null),
        hasAttribute: (k) => k in attrs,
        appendChild: (c) => { c.parentElement = el; c.parentNode = el; children.push(c); return c; },
        insertBefore: (c, ref) => {
            c.parentElement = el;
            c.parentNode = el;
            const idx = ref ? children.indexOf(ref) : -1;
            if (idx >= 0) children.splice(idx, 0, c);
            else children.push(c);
            return c;
        },
        removeChild: (c) => {
            const idx = children.indexOf(c);
            if (idx >= 0) children.splice(idx, 1);
            c.parentElement = null; c.parentNode = null;
            return c;
        },
        addEventListener: () => {},
        querySelector: (sel) => {
            const match = (node) => {
                if (sel.startsWith(".")) return node.classList.contains(sel.slice(1));
                return node.nodeName === sel.toLowerCase();
            };
            for (const c of children) {
                if (match(c)) return c;
                const found = c.querySelector(sel);
                if (found) return found;
            }
            return null;
        },
        querySelectorAll: (sel) => {
            const out = [];
            const match = (node) => {
                if (sel.startsWith(".")) return node.classList.contains(sel.slice(1));
                return node.nodeName === sel.toLowerCase();
            };
            const walk = (node) => {
                for (const c of node.children) {
                    if (match(c)) out.push(c);
                    walk(c);
                }
            };
            walk(el);
            return out;
        }
    };
    return el;
}

const mockWindow = {
    SignalML: {
        getThemePalette: () => ({ surface1: "#111113", textPrimary: "#edeef0" })
    },
    devicePixelRatio: 2,
    getComputedStyle: () => ({ backgroundColor: "transparent", position: "relative", display: "block" }),
    Highcharts: {
        Chart: function () {},
        charts: [],
        merge: deepMerge,
        setOptions: () => {},
        addEvent: () => {}
    },
    document: {
        readyState: "complete",
        documentElement: makeEl("html"),
        body: makeEl("body"),
        createElement: makeEl,
        createElementNS: (_ns, tag) => makeEl(tag),
        getElementById: () => null,
        addEventListener: () => {}
    },
    MutationObserver: class { observe() {} disconnect() {} }
};
mockWindow.window = mockWindow;

const code = fs.readFileSync(process.argv[1], "utf8");
vm.runInNewContext(code, mockWindow);

const CE = mockWindow.SignalML.ChartExport;
if (typeof CE.injectHeatmapIntoSvg !== "function") throw new Error("injectHeatmapIntoSvg not exposed");

// 1. Heatmap buildCloneOptions + injectHeatmapIntoSvg across palettes
const hmPoints = [
    { x: 0, y: 0, val: 0, cellFill: "#1a2332", cellLabel: "0" },
    { x: 1, y: 0, val: 50, cellFill: "#004d99", cellLabel: "50" },
    { x: 0, y: 1, val: 100, cellFill: "#0077e6", cellLabel: "100" },
    { x: 1, y: 1, val: null, cellFill: "#222", cellLabel: "—" }
];

const hmChart = {
    userOptions: { chart: { type: "scatter" }, xAxis: { categories: ["A", "B"] }, yAxis: { categories: ["R1", "R2"] } },
    xAxis: [{ userOptions: { categories: ["A", "B"] } }],
    yAxis: [{ userOptions: { categories: ["R1", "R2"] } }],
    series: [{
        type: "scatter",
        name: "Count",
        visible: true,
        userOptions: {
            type: "scatter",
            name: "Count",
            data: hmPoints,
            custom: {
                academicRole: "heatmap",
                heatmapMeta: { minVal: 0, maxVal: 100, metricLabel: "Count", fmtAgg: "count", xCount: 2, yCount: 2 }
            }
        },
        options: {
            type: "scatter",
            name: "Count",
            data: hmPoints,
            custom: {
                academicRole: "heatmap",
                heatmapMeta: { minVal: 0, maxVal: 100, metricLabel: "Count", fmtAgg: "count", xCount: 2, yCount: 2 }
            }
        }
    }]
};

const paletteResults = {};
for (const palette of ["okabe", "gray", "original"]) {
    const opts = CE.buildCloneOptions(
        hmChart,
        { title: "Heatmap", subtitle: "", xLabel: "X", yLabel: "Y", legend: "bottom", font: "serif", fontPt: 9, palette, frame: true, grid: true },
        400, 300
    );
    const s0 = opts.series[0];
    const svgEl = makeEl("svg");
    const sg = makeEl("g");
    sg.setAttribute("class", "highcharts-series-group");
    svgEl.appendChild(sg);
    const mockClone = {
        plotLeft: 50,
        plotTop: 30,
        plotWidth: 240,
        plotHeight: 180,
        xAxis: [{ toPixels: (x) => 50 + (x + 0.5) * 120 }],
        yAxis: [{ toPixels: (y) => 30 + (y + 0.5) * 90 }]
    };
    CE.injectHeatmapIntoSvg(mockClone, svgEl, opts._academicHeatmap);

    const cellGroup = svgEl.querySelector(".cex-heatmap-cells");
    const rects = cellGroup ? cellGroup.querySelectorAll("rect") : [];
    const texts = cellGroup ? cellGroup.querySelectorAll("text") : [];
    const cbGroup = svgEl.querySelector(".cex-heatmap-colorbar");
    const defs = svgEl.querySelector("defs");
    const grad = defs ? defs.querySelector("linearGradient") : null;
    const stops = grad ? grad.querySelectorAll("stop") : [];

    paletteResults[palette] = {
        hasAcademicHeatmap: !!opts._academicHeatmap,
        markerEnabled: s0.marker && s0.marker.enabled,
        seriesOpacity: s0.opacity,
        seriesShowInLegend: s0.showInLegend,
        xGridLineWidth: opts.xAxis[0].gridLineWidth,
        yGridLineWidth: opts.yAxis[0].gridLineWidth,
        legendEnabled: opts.legend.enabled,
        marginRight: opts.chart.marginRight,
        hasCellGroup: !!cellGroup,
        rectCount: rects.length,
        rectFills: rects.map(r => r.getAttribute("fill")),
        textCount: texts.length,
        textLabels: texts.map(t => t.textContent),
        textFills: texts.map(t => t.getAttribute("fill")),
        hasColorbar: !!cbGroup,
        hasGradient: !!grad,
        gradStops: stops.map(st => st.getAttribute("stop-color"))
    };
}

// 2. 1x1 matrix edge case
const singleHm = {
    minVal: 42, maxVal: 42, metricLabel: "Count", xCount: 1, yCount: 1,
    points: [{ x: 0, y: 0, val: 42, cellLabel: "42" }],
    palette: "okabe", fontFamily: "serif", fontPx: 12, showColorbar: true
};
const svg1x1 = makeEl("svg");
const sg1x1 = makeEl("g");
sg1x1.setAttribute("class", "highcharts-series-group");
svg1x1.appendChild(sg1x1);
CE.injectHeatmapIntoSvg({
    plotLeft: 40, plotTop: 20, plotWidth: 200, plotHeight: 150,
    xAxis: [{ toPixels: () => NaN }],
    yAxis: [{ toPixels: () => NaN }]
}, svg1x1, singleHm);
const rects1x1 = svg1x1.querySelector(".cex-heatmap-cells").querySelectorAll("rect");

// 3. Error bar whisker series in buildCloneOptions
const ebChart = {
    userOptions: { chart: { type: "column" }, xAxis: { categories: ["C0", "C1"] }, yAxis: {} },
    xAxis: [{ userOptions: { categories: ["C0", "C1"] } }],
    yAxis: [{ userOptions: {} }],
    series: [
        {
            type: "column", name: "Amp (Mean)", color: "#0090ff", visible: true,
            userOptions: { type: "column", name: "Amp (Mean)", color: "#0090ff", data: [{ y: 1.2 }, { y: 2.4 }] },
            options: { type: "column", name: "Amp (Mean)", color: "#0090ff", data: [{ y: 1.2 }, { y: 2.4 }] }
        },
        {
            type: "line", name: "\u00b11 SD (ddof=1)", color: "#edeef0", visible: true,
            userOptions: {
                type: "line", name: "\u00b11 SD (ddof=1)", color: "#edeef0", lineWidth: 1.75,
                custom: { academicRole: "errorbar_whisker" },
                data: [[0, 0.9], [0, 1.5], [0, null]]
            },
            options: {
                type: "line", name: "\u00b11 SD (ddof=1)", color: "#edeef0", lineWidth: 1.75,
                custom: { academicRole: "errorbar_whisker" },
                data: [[0, 0.9], [0, 1.5], [0, null]]
            }
        }
    ]
};
const ebOpts = CE.buildCloneOptions(
    ebChart,
    { title: "Error Bar", subtitle: "", xLabel: "Cluster", yLabel: "Amp", legend: "bottom", font: "serif", fontPt: 9, palette: "original", frame: true, grid: false },
    336, 250
);
const whiskerS = ebOpts.series.find(s => s.name === "\u00b11 SD (ddof=1)");

console.log(JSON.stringify({
    paletteResults,
    singleRect: {
        count: rects1x1.length,
        x: rects1x1[0].getAttribute("x"),
        y: rects1x1[0].getAttribute("y"),
        width: rects1x1[0].getAttribute("width"),
        height: rects1x1[0].getAttribute("height")
    },
    whisker: {
        color: whiskerS.color,
        dashStyle: whiskerS.dashStyle,
        markerEnabled: whiskerS.marker && whiskerS.marker.enabled,
        lineWidth: whiskerS.lineWidth,
        zIndex: whiskerS.zIndex
    }
}));
"""

    proc = subprocess.run(
        [node, "-e", script, str(CHART_EXPORT_JS)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    data = json.loads(proc.stdout.strip())

    expected_ramps = {
        "okabe": ("#f2f8fc", "#0072b2", "#F2F8FC", "#0072B2"),
        "gray": ("#f7f7f7", "#1a1a1a", "#F7F7F7", "#1A1A1A"),
        "original": ("#ebf4ff", "#0077e6", "#EBF4FF", "#0077E6"),
    }
    for pal, (low_cell, high_cell, low_stop, high_stop) in expected_ramps.items():
        r = data["paletteResults"][pal]
        assert r["hasAcademicHeatmap"] is True
        assert r["markerEnabled"] is False
        assert r["seriesOpacity"] == 0
        assert r["seriesShowInLegend"] is False
        assert r["xGridLineWidth"] == 0
        assert r["yGridLineWidth"] == 0
        assert r["legendEnabled"] is False
        assert r["marginRight"] >= 54
        assert r["hasCellGroup"] is True
        assert r["rectCount"] == 4
        assert r["rectFills"][0].lower() == low_cell
        assert r["rectFills"][2].lower() == high_cell
        assert r["rectFills"][3].upper() == "#F0F0F0"
        assert r["textCount"] == 4
        assert r["textLabels"] == ["0", "50", "100", "—"]
        assert r["textFills"][0] == "#000000"
        assert r["textFills"][2] == "#FFFFFF"
        assert r["textFills"][3] == "#666666"
        assert r["hasColorbar"] is True
        assert r["hasGradient"] is True
        assert r["gradStops"] == [low_stop, high_stop]

    assert data["singleRect"] == {"count": 1, "x": "40", "y": "20", "width": "200", "height": "150"}

    assert data["whisker"] == {
        "color": "#000000",
        "dashStyle": "Solid",
        "markerEnabled": False,
        "lineWidth": 1.75,
        "zIndex": 50,
    }


def test_academic_line_width_control_and_rendering():
    js = CHART_EXPORT_JS.read_text(encoding="utf-8")
    assert "cex-lwidth" in js
    assert "LINE_WIDTHS" in js
    assert "lineWidth" in js

    node = shutil.which("node")
    assert node is not None, "node binary is required for chart_export.js runtime test"

    script = r"""
const fs = require("fs");
const vm = require("vm");

function deepMerge() {
    const out = {};
    for (let i = 0; i < arguments.length; i++) {
        const src = arguments[i];
        if (!src || typeof src !== "object") continue;
        for (const k of Object.keys(src)) {
            const v = src[k];
            if (Array.isArray(v)) {
                out[k] = v.slice();
            } else if (v && typeof v === "object") {
                out[k] = deepMerge(out[k] && typeof out[k] === "object" && !Array.isArray(out[k]) ? out[k] : {}, v);
            } else {
                out[k] = v;
            }
        }
    }
    return out;
}

const mockDoc = {
    readyState: "complete",
    documentElement: { classList: { add: () => {}, remove: () => {} } },
    body: { appendChild: () => {}, removeChild: () => {} },
    addEventListener: () => {},
    createElement: () => ({ style: {}, setAttribute: () => {}, appendChild: () => {} }),
    getElementById: () => null,
};

const mockWindow = {
    SignalML: {},
    document: mockDoc,
    Highcharts: {
        Chart: function () {},
        charts: [],
        addEvent: () => {},
        setOptions: () => {},
        merge: deepMerge,
        chart: (holder, opts) => ({
            container: {
                querySelector: () => ({
                    cloneNode: () => ({ querySelectorAll: () => [], outerHTML: "<svg><g/></svg>" })
                })
            },
            destroy: () => {}
        })
    },
    setTimeout,
    clearTimeout,
};

const ctx = vm.createContext({
    window: mockWindow,
    document: mockDoc,
    Highcharts: mockWindow.Highcharts,
    SignalML: mockWindow.SignalML,
    console,
    setTimeout,
    clearTimeout,
});

vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), ctx);
const CE = mockWindow.SignalML.ChartExport;

const baseChart = {
    userOptions: { chart: { type: "line" }, xAxis: [{}], yAxis: [{}] },
    xAxis: [{ userOptions: {} }],
    yAxis: [{ userOptions: {} }],
    series: [
        { type: "line", name: "Raw Signal", visible: true, options: { data: [[0, 1], [1, 2]] }, userOptions: { name: "Raw Signal" } },
        { type: "line", name: "G0 Mean", visible: true, options: { data: [[0, 1], [1, 2]] }, userOptions: { name: "G0 Mean", custom: { academicRole: "mean", academicGroupKey: "g0" } } },
        { type: "line", name: "G0 Median", visible: true, options: { data: [[0, 1], [1, 2]] }, userOptions: { name: "G0 Median", custom: { academicRole: "median", academicGroupKey: "g0" } } },
        { type: "line", name: "G0 Sample", visible: true, options: { data: [[0, 1], [1, 2]] }, userOptions: { name: "G0 Sample", custom: { academicRole: "faded_sample", academicGroupKey: "g0" } } },
        { type: "line", name: "G0 +1SD", visible: true, options: { data: [[0, 2], [1, 3]] }, userOptions: { name: "G0 +1SD", custom: { academicRole: "std_upper", academicGroupKey: "g0" } } },
        { type: "line", name: "G0 -1SD", visible: true, options: { data: [[0, 0], [1, 1]] }, userOptions: { name: "G0 -1SD", custom: { academicRole: "std_lower", academicGroupKey: "g0" } } },
        { type: "line", name: "Whisker", visible: true, options: { data: [[0, 0], [0, 2]] }, userOptions: { name: "Whisker", custom: { academicRole: "errorbar_whisker" } } },
    ]
};

function widthsFor(lw) {
    const opts = CE.buildCloneOptions(
        baseChart,
        { title: "T", subtitle: "", xLabel: "X", yLabel: "Y", legend: "bottom", font: "serif", fontPt: 9, palette: "okabe", frame: true, grid: false, lineWidth: lw },
        336, 250
    );
    const byName = {};
    for (const s of opts.series) byName[s.name] = s.lineWidth;
    return byName;
}

const gridChart = {
    userOptions: { chart: { type: "line" }, xAxis: [{}], yAxis: [{}] },
    xAxis: [{ userOptions: {} }],
    yAxis: [{ userOptions: {} }],
    series: [
        { type: "line", name: "C0 Mean", visible: true, options: { data: [[0, 1], [1, 2]] }, userOptions: { name: "C0 Mean", custom: { academicRole: "mean", academicGroupKey: "c0", academicGroupLabel: "Cluster 0" } } },
        { type: "line", name: "C1 Mean", visible: true, options: { data: [[0, 2], [1, 3]] }, userOptions: { name: "C1 Mean", custom: { academicRole: "mean", academicGroupKey: "c1", academicGroupLabel: "Cluster 1" } } },
    ]
};
const gridSvg = CE.renderHighchartsGridSvg(
    gridChart,
    { title: "Grid", subtitle: "", xLabel: "X", yLabel: "Y", legend: "bottom", font: "serif", fontPt: 9, palette: "okabe", frame: true, grid: false, lineWidth: "3.5", gridCols: "2", gridSharedY: true, gridPanelLabels: true },
    { widthPx: 500, heightPx: 300, widthAttr: "5in", heightAttr: "3in" }
);

console.log(JSON.stringify({
    auto: widthsFor("auto"),
    lw3: widthsFor("3"),
    lw075: widthsFor("0.75"),
    gridHasStroke35: gridSvg.includes('stroke-width="3.5"'),
}));
"""

    proc = subprocess.run(
        [node, "-e", script, str(CHART_EXPORT_JS)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    data = json.loads(proc.stdout.strip())

    assert data["auto"]["Raw Signal"] == 1.5
    assert data["auto"]["G0 Mean"] == 2
    assert data["auto"]["G0 Median"] == 1.8
    assert data["auto"]["G0 Sample"] == 0.7
    assert data["auto"]["G0 +1SD"] == 0
    assert data["auto"]["G0 -1SD"] == 0
    assert data["auto"]["Whisker"] == 1.5

    assert data["lw3"]["Raw Signal"] == 3
    assert data["lw3"]["G0 Mean"] == 3
    assert data["lw3"]["G0 Median"] == 2.7
    assert data["lw3"]["G0 Sample"] == 1.05
    assert data["lw3"]["G0 +1SD"] == 0
    assert data["lw3"]["G0 -1SD"] == 0
    assert data["lw3"]["Whisker"] == 2.25

    assert data["lw075"]["Raw Signal"] == 0.75
    assert data["lw075"]["G0 Mean"] == 0.75
    assert data["lw075"]["G0 Median"] == 0.68
    assert data["lw075"]["G0 Sample"] == 0.3
    assert data["lw075"]["G0 +1SD"] == 0
    assert data["lw075"]["G0 -1SD"] == 0

    assert data["gridHasStroke35"] is True

