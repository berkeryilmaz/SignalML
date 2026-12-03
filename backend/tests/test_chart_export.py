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
        [node, "--check", str(CHART_EXPORT_JS), str(PCA_VISUALIZER_JS)],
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
