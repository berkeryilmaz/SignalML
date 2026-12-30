"""
Tests for Research Flow SVG DAG UX & Noise Cluster Waveforms:
  - research_flow.js syntax check via `node --check`
  - Rectangular 90-degree orthogonal edges in both Overview and Isolated modes (no cubic Bézier C paths)
  - Parallel cross-stage orthogonal edge staggering across shared column gaps
  - Single-click Inspect (no selectTargetEntity / mode switch) vs Double-click Isolate (autoFit: true)
  - Noise cluster slate color (#64748b) with separate non-noise color counter and Turkish Gürültü (-1) localization
  - Updated DAG interaction hint in research_flow.html
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest


BACKEND_ROOT = Path(__file__).resolve().parents[1]
JS_PATH = BACKEND_ROOT / "app" / "static" / "js" / "research_flow.js"
HTML_PATH = BACKEND_ROOT / "app" / "templates" / "research_flow.html"


def _extract_js_function(src: str, func_name: str) -> str:
    """Extract a JS function body starting at `function <name>` or `async function <name>`."""
    m = re.search(rf"(?:async\s+)?function\s+{re.escape(func_name)}\s*\(", src)
    assert m is not None, f"Function '{func_name}' not found in research_flow.js"
    # Find matching closing ')' of parameter list first (handles default params like `options = {}`)
    paren_depth = 1
    pos = m.end()
    while pos < len(src) and paren_depth > 0:
        if src[pos] == "(":
            paren_depth += 1
        elif src[pos] == ")":
            paren_depth -= 1
        pos += 1
    brace_start = src.index("{", pos)
    depth = 0
    for idx in range(brace_start, len(src)):
        ch = src[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[m.start() : idx + 1]
    raise AssertionError(f"Unclosed braces for function '{func_name}'")


def test_research_flow_js_syntax_valid():
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node binary not available in PATH")
    res = subprocess.run(
        [node_bin, "--check", str(JS_PATH)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"node --check failed:\n{res.stderr}\n{res.stdout}"


def test_dag_edges_always_orthogonal_and_staggered():
    js_src = JS_PATH.read_text(encoding="utf-8")
    fn_src = _extract_js_function(js_src, "buildDagSvgContents")

    # Must enforce orthogonal edges in both Overview and Isolated modes
    assert "const isOrthogonal = true;" in fn_src
    assert 'state.mode === "isolated"' not in fn_src

    # Must not contain any cubic Bézier 'C ' path fallback inside buildDagSvgContents
    assert re.search(r"pathD\s*=\s*`M\s+[^`]*\sC\s+", fn_src) is None

    # Must stagger parallel cross-stage edges within [Math.min(x1, x2) + 14, Math.max(x1, x2) - 14]
    assert "Math.min(x1, x2) + 14" in fn_src
    assert "Math.max(x1, x2) - 14" in fn_src
    assert "gapTotals" in fn_src
    assert "gapCursors" in fn_src
    assert "L ${midX} ${y1} L ${midX} ${y2} L ${x2} ${y2}" in fn_src


def test_single_click_inspect_vs_double_click_isolate():
    js_src = JS_PATH.read_text(encoding="utf-8")

    # State tracks click & dblclick timestamps
    assert "lastDagClick:" in js_src
    assert "lastDagDblClick:" in js_src

    click_fn = _extract_js_function(js_src, "onDagNodeClick")
    dbl_fn = _extract_js_function(js_src, "onDagNodeDblClick")
    bind_fn = _extract_js_function(js_src, "bindEvents")

    # Single-click inspects only: must NOT call selectTargetEntity or mutate state.mode
    assert "selectTargetEntity" not in click_fn
    assert "state.mode" not in click_fn
    assert "state.selectedNodeId = node.id;" in click_fn
    assert "renderInspector(node);" in click_fn
    assert "renderActiveGraph(false);" in click_fn
    assert "380" in click_fn
    assert "onDagNodeDblClick(node)" in click_fn

    # Double-click isolates as final step with autoFit: true and 400ms guard
    assert "400" in dbl_fn
    assert "state.lastDagDblClick" in dbl_fn
    assert 'state.mode = "isolated"' in dbl_fn
    assert "syncModeButtonsUI();" in dbl_fn
    assert "selectTargetEntity(node.entity_type, node.entity_id, { autoFit: true })" in dbl_fn

    # Delegated dblclick listener on #rf-dag-svg in bindEvents
    assert 'addEventListener("dblclick"' in bind_fn
    assert '.rf-dag-node[data-node-id]' in bind_fn
    assert "onDagNodeDblClick(" in bind_fn


def test_noise_cluster_waveforms_color_and_turkish_localization():
    js_src = JS_PATH.read_text(encoding="utf-8")
    wf_fn = _extract_js_function(js_src, "buildClusterWaveformsSvgHtml")
    cl_fn = _extract_js_function(js_src, "renderRecordClusteringsBody")
    lbl_fn = _extract_js_function(js_src, "formatClusterProfileLabel")

    # Noise detection, slate #64748b color, and separate colorIdx counter for non-noise clusters
    assert "#64748b" in wf_fn
    assert "let colorIdx = 0;" in wf_fn
    assert "colorIdx++" in wf_fn
    assert "p.is_noise" in wf_fn
    assert "p.cluster_id === -1" in wf_fn

    # Turkish localization "Gürültü (-1)" in label helper, waveform figure, and profiles table
    assert "Gürültü (-1)" in lbl_fn
    assert "formatClusterProfileLabel" in wf_fn
    assert "formatClusterProfileLabel" in cl_fn


def test_research_flow_html_dag_hint_updated():
    html_src = HTML_PATH.read_text(encoding="utf-8")
    expected_hint = (
        "Scroll to zoom &middot; Drag canvas to pan &middot; "
        "Click node to inspect parameters &middot; "
        "Double-click node to isolate as final step"
    )
    assert expected_hint in html_src
