"""
Comprehensive tests for:
  1. Point-wise Mode, Median, and Mean cluster pulse shapes (ClusteringService, HTTP API, MCP)
  2. Smoothing of mean/median/mode curves and backwards-compatible + stat_types CSV export
  3. Live Cluster Waveform Inspector UI toggle markers (#wf-stat-mean/median/mode)
  4. Academic Figure Export (`chart_export.js`) multi-stat dash styles and Subplot Grid layout
     (columns, Shared Y-axis, (a)/(b) panel labels, unique clipPath IDs, ±1σ bands)
"""

from __future__ import annotations

import csv
import io
import json
import shutil
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import anyio
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.database import ensure_default_project, get_db_connection, init_database
from app.main import app
from app.mcp.server import create_mcp_server
from app.services.clustering_service import ClusteringService
from app.services.data_manager import DataManager
from tests.test_research_flow_lineage import _call_mcp_tool


ROOT_DIR = Path(__file__).resolve().parents[2]
CHART_EXPORT_JS = ROOT_DIR / "backend" / "app" / "static" / "js" / "chart_export.js"
CLUSTERING_HTML = ROOT_DIR / "backend" / "app" / "templates" / "clustering.html"


@pytest.fixture(autouse=True)
def setup_db():
    init_database()
    ensure_default_project()


def _create_skewed_clustered_fixture(tmp_path: Path) -> Dict[str, Any]:
    proj_id = f"proj-ps-{uuid.uuid4().hex[:8]}"
    now = datetime.now(timezone.utc).isoformat()
    with get_db_connection() as conn:
        conn.execute(
            "INSERT INTO projects (id, name, description, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (proj_id, "PulseShapeStatsProj", "test", now, now),
        )
        conn.commit()

    seq_len = 12
    sig_cols = [f"s{i}" for i in range(seq_len)]
    csv_path = tmp_path / f"skewed_{uuid.uuid4().hex[:6]}.csv"

    # Cluster 0: 15 rows -> 10 tightly clustered near 1.0, 3 around 3.0, 2 extreme outliers at 40.0
    # -> mode (~1.0) < median (~1.0-1.05) < mean (~6.5)
    # Cluster 1: 10 rows -> baseline ~-5.0
    rows = []
    for i in range(10):
        rows.append((f"C0_base_{i}", [1.0 + 0.005 * i + 0.1 * t for t in range(seq_len)], 0))
    for i in range(3):
        rows.append((f"C0_mid_{i}", [3.0 + 0.1 * t for t in range(seq_len)], 0))
    for i in range(2):
        rows.append((f"C0_out_{i}", [40.0 + 0.1 * t for t in range(seq_len)], 0))
    for i in range(10):
        rows.append((f"C1_{i}", [-5.0 - 0.05 * t + 0.01 * i for t in range(seq_len)], 1))

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id"] + sig_cols + ["label"])
        for sid, sig, lbl in rows:
            w.writerow([sid] + [f"{v:.6f}" for v in sig] + [lbl])

    schema_config = {
        "columns": {
            "id": {"role": "id", "type": "categorical"},
            **{c: {"role": "input", "type": "sequence"} for c in sig_cols},
            "label": {"role": "output", "type": "categorical"},
        },
        "sequence_groups": [{"name": "ch0", "columns": sig_cols, "normalization": "none"}],
        "sequence_normalization": "none",
    }
    ds = DataManager.register_dataset(proj_id, "SkewedSignals", csv_path, has_header=True, schema_config=schema_config)
    ds_id = ds["id"]

    # Deterministic clustering matching our two groups
    clust_id = f"cl-ps-{uuid.uuid4().hex[:8]}"
    c_labels = np.array([lbl for _, _, lbl in rows], dtype=np.int64)
    sids = np.array([sid for sid, _, _ in rows], dtype=str)
    sri = np.arange(len(rows), dtype=np.int64)
    npz_path = tmp_path / f"{clust_id}.npz"
    np.savez_compressed(
        str(npz_path),
        cluster_labels=c_labels,
        sample_ids=sids,
        source_row_indices=sri,
        confidence=np.ones(len(rows), dtype=np.float64),
        uncertainty=np.zeros(len(rows), dtype=np.float64),
        probabilities=np.ones((len(rows), 2), dtype=np.float64) * 0.5,
        cluster_ids=np.array([0, 1], dtype=np.int64),
    )
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO clusterings (
                id, project_id, source_type, source_id, algorithm,
                params_json, result_path, pca_path, metrics_json, created_at
            ) VALUES (?, ?, 'dataset', ?, 'kmeans', '{"n_clusters": 2}', ?, ?, '{"n_clusters": 2}', ?)
            """,
            (clust_id, proj_id, ds_id, str(npz_path), str(npz_path), now),
        )
        conn.commit()

    return {"project_id": proj_id, "dataset_id": ds_id, "clustering_id": clust_id, "seq_len": seq_len}


def test_pointwise_mode_accuracy_and_edge_cases():
    # Single sample
    s1 = np.array([[1.5, 2.5, -3.0]])
    np.testing.assert_allclose(ClusteringService._compute_pointwise_mode(s1), [1.5, 2.5, -3.0])

    # Constant column
    sc = np.full((20, 4), 7.25)
    np.testing.assert_allclose(ClusteringService._compute_pointwise_mode(sc), [7.25] * 4)

    # Discrete quantized mode (15 samples at 2.0, 5 samples at 9.0)
    sd = np.vstack([np.full((15, 3), 2.0), np.full((5, 3), 9.0)])
    np.testing.assert_allclose(ClusteringService._compute_pointwise_mode(sd), [2.0, 2.0, 2.0])

    # Continuous skewed distribution (80 samples near 1.0, 20 samples near 20.0)
    rng = np.random.default_rng(123)
    cont = np.vstack([
        rng.normal(loc=1.0, scale=0.05, size=(80, 5)),
        rng.normal(loc=20.0, scale=0.5, size=(20, 5)),
    ])
    mode_est = ClusteringService._compute_pointwise_mode(cont)
    assert np.all(np.abs(mode_est - 1.0) < 0.25)
    assert float(np.mean(cont)) > 4.0  # mean pulled strongly away from mode


def test_waveform_query_legacy_csv_and_mcp_median_mode(tmp_path):
    ctx = _create_skewed_clustered_fixture(tmp_path)
    cl_id = ctx["clustering_id"]
    client = TestClient(app)

    # 1. Query endpoint returns mean, median, mode + smoothed equivalents
    r_q = client.post(
        f"/api/clustering/group_waveforms/{cl_id}/query",
        json={
            "cluster_labels": [0, 1],
            "mode": "overlay",
            "smooth_method": "savgol",
            "smooth_window": 5,
            "smooth_polyorder": 2,
        },
    )
    assert r_q.status_code == 200
    data = r_q.json()
    assert len(data["groups"]) == 2
    g0 = data["groups"][0]
    assert len(g0["mean"]) == ctx["seq_len"]
    assert len(g0["median"]) == ctx["seq_len"]
    assert len(g0["mode"]) == ctx["seq_len"]
    assert len(g0["smoothed_mean"]) == ctx["seq_len"]
    assert len(g0["smoothed_median"]) == ctx["seq_len"]
    assert len(g0["smoothed_mode"]) == ctx["seq_len"]
    # Skewed cluster 0: mean >> median and mean >> mode
    assert g0["mean"][0] > 5.0
    assert g0["median"][0] < 1.5
    assert g0["mode"][0] < 1.5
    assert "peak_median" in g0["stats"] and "peak_mode" in g0["stats"]

    # 2. Legacy GET endpoint also includes median & mode
    r_leg = client.get(f"/api/clustering/group_waveforms/{cl_id}/0")
    assert r_leg.status_code == 200
    leg = r_leg.json()
    assert len(leg["median"]) == ctx["seq_len"]
    assert len(leg["mode"]) == ctx["seq_len"]

    # 3. Export CSV with stat_types=["mean", "median", "mode"] + smoothing
    r_csv = client.post(
        f"/api/clustering/group_waveforms/{cl_id}/export_csv",
        json={
            "cluster_labels": [0],
            "mode": "overlay",
            "stat_types": ["mean", "median", "mode"],
            "smooth_method": "moving_avg",
            "smooth_window": 3,
        },
    )
    assert r_csv.status_code == 200
    rows = list(csv.reader(io.StringIO(r_csv.text)))
    assert rows[0] == [
        "x",
        "mean", "median", "mode",
        "std", "upper_std", "lower_std", "min", "max",
        "smoothed_mean", "smoothed_median", "smoothed_mode",
        "smoothed_upper_std", "smoothed_lower_std",
    ]
    assert len(rows) == 1 + ctx["seq_len"]

    # 4. Invalid stat_types returns 400
    r_bad = client.post(
        f"/api/clustering/group_waveforms/{cl_id}/export_csv",
        json={"cluster_labels": [0], "stat_types": ["invalid_stat"]},
    )
    assert r_bad.status_code == 400

    # 5. MCP export_cluster_waveforms_csv supports stat_types
    async def _run():
        mcp = create_mcp_server()
        res = await _call_mcp_tool(
            mcp,
            "export_cluster_waveforms_csv",
            {
                "clustering_id": cl_id,
                "cluster_labels": [0],
                "stat_types": ["median", "mode"],
                "filename": "mcp_median_mode_test.csv",
            },
        )
        assert res.get("filename") == "mcp_median_mode_test.csv"
        p = Path(res["file_path"])
        assert p.exists()
        header = p.read_text(encoding="utf-8").splitlines()[0].split(",")
        assert header == ["x", "median", "mode", "std", "upper_std", "lower_std", "min", "max"]
        p.unlink(missing_ok=True)

    anyio.run(_run)


def test_clustering_html_has_pulse_shape_toggles():
    html = CLUSTERING_HTML.read_text(encoding="utf-8")
    for el_id in (
        "wf-stat-mean",
        "wf-stat-median",
        "wf-stat-mode",
        "wf-view-overlay",
        "wf-view-grid",
        "wf-live-grid-cols",
        "wf-live-grid-shared-y",
        "wf-grid-academic-export-btn",
        "cluster-group-grid",
    ):
        assert el_id in html, f"Missing waveform control '{el_id}' in clustering.html"


def test_chart_export_multi_stat_and_subplot_grid_node():
    node_bin = shutil.which("node")
    assert node_bin is not None, "node binary required for ChartExport runtime test"

    script = f"""
const fs = require("fs");
const vm = require("vm");

// Minimal DOM stub for chart_export.js SVG construction
class FakeEl {{
    constructor(tag, ns) {{
        this.tagName = tag;
        this.namespaceURI = ns || null;
        this.attrs = {{}};
        this.children = [];
        this.style = {{}};
        this._text = "";
        this.parentNode = null;
        this.classList = {{ add() {{}}, remove() {{}}, toggle() {{}} }};
    }}
    setAttribute(k, v) {{ this.attrs[k] = String(v); }}
    getAttribute(k) {{ return this.attrs[k] !== undefined ? this.attrs[k] : null; }}
    removeAttribute(k) {{ delete this.attrs[k]; }}
    appendChild(c) {{ c.parentNode = this; this.children.push(c); return c; }}
    insertBefore(c, ref) {{
        c.parentNode = this;
        const idx = ref ? this.children.indexOf(ref) : -1;
        if (idx >= 0) this.children.splice(idx, 0, c);
        else this.children.push(c);
        return c;
    }}
    removeChild(c) {{
        const i = this.children.indexOf(c);
        if (i >= 0) this.children.splice(i, 1);
        c.parentNode = null;
        return c;
    }}
    get firstChild() {{ return this.children[0] || null; }}
    set textContent(v) {{ this._text = String(v ?? ""); }}
    get textContent() {{ return this._text; }}
    set innerHTML(v) {{ this._inner = String(v ?? ""); this.children = []; }}
    get innerHTML() {{ return this._inner || ""; }}
    querySelector(sel) {{
        if (sel === "defs") return this.children.find(c => c.tagName === "defs") || null;
        if (sel === ".highcharts-series-group") return this.children.find(c => c.attrs.class === "highcharts-series-group") || null;
        return null;
    }}
    querySelectorAll() {{ return []; }}
    cloneNode(deep) {{
        const c = new FakeEl(this.tagName, this.namespaceURI);
        c.attrs = Object.assign({{}}, this.attrs);
        c._text = this._text;
        c._inner = this._inner;
        if (deep) {{
            for (const ch of this.children) c.appendChild(ch.cloneNode(true));
        }}
        return c;
    }}
    addEventListener() {{}}
    toSvg() {{
        const attrStr = Object.entries(this.attrs).map(([k, v]) => ` ${{k}}="${{String(v).replace(/"/g, "&quot;")}}"`).join("");
        const body = this.children.length
            ? this.children.map(c => c.toSvg()).join("")
            : (this._inner || this._text.replace(/&/g, "&amp;").replace(/</g, "&lt;"));
        return `<${{this.tagName}}${{attrStr}}>${{body}}</${{this.tagName}}>`;
    }}
}}

const capturedCloneCalls = [];

const sandbox = {{
    console,
    Math,
    Number,
    String,
    Array,
    Object,
    RegExp,
    JSON,
    Error,
    isFinite,
    isNaN,
    parseInt,
    parseFloat,
    encodeURIComponent,
    setTimeout,
    clearTimeout,
    XMLSerializer: class {{
        serializeToString(el) {{ return el.toSvg(); }}
    }},
    document: {{
        documentElement: new FakeEl("html"),
        head: new FakeEl("head"),
        body: new FakeEl("body"),
        createElement(t) {{ return new FakeEl(t); }},
        createElementNS(ns, t) {{ return new FakeEl(t, ns); }},
        getElementById() {{ return null; }},
        addEventListener() {{}},
    }},
    window: {{}},
    Highcharts: {{
        merge(...objs) {{
            const out = {{}};
            for (const o of objs) {{
                if (!o || typeof o !== "object") continue;
                for (const [k, v] of Object.entries(o)) {{
                    if (v && typeof v === "object" && !Array.isArray(v)) {{
                        out[k] = sandbox.Highcharts.merge(out[k] || {{}}, v);
                    }} else if (Array.isArray(v)) {{
                        out[k] = v.slice();
                    }} else {{
                        out[k] = v;
                    }}
                }}
            }}
            return out;
        }},
        chart(holder, opts) {{
            capturedCloneCalls.push(opts);
            const w = (opts.chart && opts.chart.width) || 300;
            const h = (opts.chart && opts.chart.height) || 200;
            const svg = new FakeEl("svg", "http://www.w3.org/2000/svg");
            svg.setAttribute("width", w);
            svg.setAttribute("height", h);
            svg.setAttribute("viewBox", `0 0 ${{w}} ${{h}}`);
            const defs = new FakeEl("defs", "http://www.w3.org/2000/svg");
            const cp = new FakeEl("clipPath", "http://www.w3.org/2000/svg");
            cp.setAttribute("id", "highcharts-clip-1");
            defs.appendChild(cp);
            svg.appendChild(defs);
            const sg = new FakeEl("g", "http://www.w3.org/2000/svg");
            sg.setAttribute("class", "highcharts-series-group");
            sg.setAttribute("clip-path", "url(#highcharts-clip-1)");
            const titleEl = new FakeEl("text", "http://www.w3.org/2000/svg");
            titleEl.textContent = (opts.title && opts.title.text) || "";
            sg.appendChild(titleEl);
            svg.appendChild(sg);
            return {{
                container: {{ querySelector: () => svg }},
                plotLeft: 36, plotTop: 22, plotWidth: Math.max(40, w - 50), plotHeight: Math.max(40, h - 46),
                xAxis: [{{ toPixels: (x) => 36 + x * 10 }}],
                yAxis: [{{ toPixels: (y) => 120 - y * 5 }}],
                destroy() {{}}
            }};
        }}
    }},
}};
sandbox.window = sandbox;
vm.createContext(sandbox);
const code = fs.readFileSync({json.dumps(str(CHART_EXPORT_JS))}, "utf8");
vm.runInContext(code, sandbox);

// Build fake 2-cluster Highcharts instance with Mean + Median + Mode + ±1σ
function makeSeries(name, role, gk, glabel, data, color) {{
    return {{
        name,
        type: "line",
        visible: true,
        color,
        options: {{ data, custom: {{ academicRole: role, academicGroupKey: gk, academicGroupLabel: glabel }} }},
        userOptions: {{ name, type: "line", color, data, custom: {{ academicRole: role, academicGroupKey: gk, academicGroupLabel: glabel }} }},
    }};
}}

const fakeChart = {{
    userOptions: {{ chart: {{ type: "line" }}, xAxis: {{ title: {{ text: "Time" }} }}, yAxis: {{ title: {{ text: "Amplitude" }} }} }},
    title: {{ textStr: "" }},
    subtitle: {{ textStr: "" }},
    xAxis: [{{ axisTitle: {{ textStr: "Time" }} }}],
    yAxis: [{{ axisTitle: {{ textStr: "Amplitude" }} }}],
    legend: {{ options: {{ enabled: true }} }},
    series: [
        makeSeries("Cluster 0 +1σ", "std_upper", "cluster_0", "Cluster 0 (N=25)", [[0, 2.5], [1, 3.5]], "#0090ff"),
        makeSeries("Cluster 0 -1σ", "std_lower", "cluster_0", "Cluster 0 (N=25)", [[0, 0.5], [1, 1.5]], "#0090ff"),
        makeSeries("Cluster 0 · Mean (N=25)", "mean", "cluster_0", "Cluster 0 (N=25)", [[0, 1.5], [1, 2.5]], "#0090ff"),
        makeSeries("Cluster 0 · Median (N=25)", "median", "cluster_0", "Cluster 0 (N=25)", [[0, 1.2], [1, 2.1]], "#0090ff"),
        makeSeries("Cluster 0 · Mode (N=25)", "mode", "cluster_0", "Cluster 0 (N=25)", [[0, 1.0], [1, 2.0]], "#0090ff"),
        makeSeries("Cluster 1 +1σ", "std_upper", "cluster_1", "Cluster 1 (N=18)", [[0, -1.0], [1, -2.0]], "#e5484d"),
        makeSeries("Cluster 1 -1σ", "std_lower", "cluster_1", "Cluster 1 (N=18)", [[0, -3.0], [1, -4.0]], "#e5484d"),
        makeSeries("Cluster 1 · Mean (N=18)", "mean", "cluster_1", "Cluster 1 (N=18)", [[0, -2.0], [1, -3.0]], "#e5484d"),
        makeSeries("Cluster 1 · Median (N=18)", "median", "cluster_1", "Cluster 1 (N=18)", [[0, -2.1], [1, -3.1]], "#e5484d"),
        makeSeries("Cluster 1 · Mode (N=18)", "mode", "cluster_1", "Cluster 1 (N=18)", [[0, -2.2], [1, -3.2]], "#e5484d"),
    ],
}};

const CE = sandbox.SignalML && sandbox.SignalML.ChartExport;
if (!CE || typeof CE.renderHighchartsGridSvg !== "function" || typeof CE.detectExportGroups !== "function") {{
    throw new Error("SignalML.ChartExport grid APIs not exposed");
}}

const detected = CE.detectExportGroups(fakeChart);
if (detected.length !== 2) throw new Error("Expected 2 detected groups, got " + detected.length);

// Test Grid (Subplots) mode with multi-stat Mean/Median/Mode + ±1σ
capturedCloneCalls.length = 0;
const gridSvg = CE.renderHighchartsGridSvg(fakeChart, {{
    title: "Cluster Pulse Grid", subtitle: "Mean / Median / Mode", xLabel: "Time", yLabel: "Amp",
    legend: "bottom", font: "serif", fontPt: 9, palette: "okabe", frame: true, grid: true,
    layout: "grid", gridCols: 2, gridSharedY: true, gridPanelLabels: true
}}, {{ widthIn: 7, heightIn: 4.5, widthPx: 672, heightPx: 432, widthAttr: "7in", heightAttr: "4.5in" }});

if (capturedCloneCalls.length !== 2) throw new Error("Expected 2 subplot clones, got " + capturedCloneCalls.length);
const cell0Series = capturedCloneCalls[0].series;
const meanS = cell0Series.find(s => s.custom && s.custom.academicRole === "mean");
const medS = cell0Series.find(s => s.custom && s.custom.academicRole === "median");
const modeS = cell0Series.find(s => s.custom && s.custom.academicRole === "mode");
if (!meanS || meanS.dashStyle !== "Solid") throw new Error("Mean must be Solid, got: " + (meanS && meanS.dashStyle));
if (!medS || medS.dashStyle !== "Dash") throw new Error("Median must be Dash, got: " + (medS && medS.dashStyle));
if (!modeS || modeS.dashStyle !== "ShortDot") throw new Error("Mode must be ShortDot, got: " + (modeS && modeS.dashStyle));

if (!gridSvg.includes("cex-grid-cell")) throw new Error("Grid SVG missing .cex-grid-cell groups");
if (!gridSvg.includes("(a) Cluster 0")) throw new Error("Grid SVG missing (a) Cluster 0 panel label");
if (!gridSvg.includes("(b) Cluster 1")) throw new Error("Grid SVG missing (b) Cluster 1 panel label");
if (!gridSvg.includes("cex-std-band")) throw new Error("Grid SVG missing shaded std bands inside panels");
// Check clipPath IDs were uniquely namespaced (no raw duplicate highcharts-clip-1)
if (gridSvg.includes('id="highcharts-clip-1"')) throw new Error("Grid SVG did not namespace cell clipPath IDs");
// Check shared Y-axis min/max applied equally to both cells
const y0 = capturedCloneCalls[0].yAxis[0];
const y1 = capturedCloneCalls[1].yAxis[0];
if (y0.min !== y1.min || y0.max !== y1.max || !isFinite(y0.min) || !isFinite(y0.max)) {{
    throw new Error(`Shared Y mismatch: cell0=[${{y0.min}},${{y0.max}}] vs cell1=[${{y1.min}},${{y1.max}}]`);
}}
// Check computeAutoGridDimensions across 2, 4, 6, 9 clusters and explicit column override
if (typeof CE.computeAutoGridDimensions !== "function") throw new Error("computeAutoGridDimensions not exposed");
const d2 = CE.computeAutoGridDimensions(2, "auto", {{ legend: "bottom" }});
const d4 = CE.computeAutoGridDimensions(4, "auto", {{ legend: "bottom" }});
const d6 = CE.computeAutoGridDimensions(6, "auto", {{ title: "T", legend: "bottom" }});
const d9 = CE.computeAutoGridDimensions(9, "auto", {{ title: "T", legend: "bottom" }});
const d6c2 = CE.computeAutoGridDimensions(6, "2", {{ legend: "bottom" }});
if (d2.cols !== 2 || d2.rows !== 1) throw new Error("d2 layout wrong: " + JSON.stringify(d2));
if (d4.cols !== 2 || d4.rows !== 2 || d4.hIn <= d2.hIn) throw new Error("d4 scaling wrong: " + JSON.stringify(d4));
if (d6.cols !== 3 || d6.rows !== 2 || d6.wIn <= d4.wIn) throw new Error("d6 scaling wrong: " + JSON.stringify(d6));
if (d9.cols !== 3 || d9.rows !== 3 || d9.hIn <= d6.hIn) throw new Error("d9 scaling wrong: " + JSON.stringify(d9));
if (d6c2.cols !== 2 || d6c2.rows !== 3) throw new Error("d6c2 override wrong: " + JSON.stringify(d6c2));
console.log("CHART_EXPORT_GRID_AND_STATS_OK");
"""
    proc = subprocess.run([node_bin, "-e", script], capture_output=True, text=True)
    assert proc.returncode == 0, f"Node runtime test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "CHART_EXPORT_GRID_AND_STATS_OK" in proc.stdout
