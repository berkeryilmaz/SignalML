"""
Regression tests for MCP <-> NNBuilder LiteGraph connection compatibility.

Verifies that neural network graphs created via MCP (or API / model import / workflow presets)
using either canonical or shorthand formats (unprefixed layer types, string node/link IDs,
5-tuple links, `edges`/`connections` dict links, colliding merge target slots, omitted `pos`
or `inputs`/`outputs` slot links) are normalized into fully wired NNBuilder LiteGraph JSON
that loads cleanly with every connection intact in LiteGraph / NNEditor.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict

import anyio
import keras
import pytest
from fastapi.testclient import TestClient

from app.api.models import keras_model_to_litegraph
from app.core.database import get_db_connection
from app.main import app
from app.mcp.server import create_mcp_server
from app.services.keras_model_builder import KerasModelBuilder
from app.services.workflow_model_ops import ARCHITECTURE_PRESETS, build_preset_graph


async def _call_tool(mcp_server, name: str, arguments: Dict[str, Any] | None = None) -> Any:
    res = await mcp_server.call_tool(name, arguments or {})
    if isinstance(res, tuple) and len(res) == 2:
        content_blocks, structured = res
        if isinstance(structured, dict) and "result" in structured and len(structured) == 1:
            return structured["result"]
        if structured is not None:
            return structured
        res = content_blocks
    if isinstance(res, list) and res and hasattr(res[0], "text"):
        return json.loads(res[0].text)
    return res


async def _read_json_resource(mcp_server, uri: str) -> Any:
    contents = list(await mcp_server.read_resource(uri))
    assert len(contents) >= 1
    return json.loads(contents[0].content)


def _assert_canonical_wired_litegraph(graph: Dict[str, Any], expected_nodes: int, expected_links: int) -> None:
    """Asserts all invariants required by LiteGraph / NNEditor to draw every connection."""
    assert isinstance(graph, dict)
    assert "edges" not in graph
    assert "connections" not in graph

    nodes = graph.get("nodes")
    links = graph.get("links")
    assert isinstance(nodes, list) and len(nodes) == expected_nodes
    assert isinstance(links, list) and len(links) == expected_links

    nodes_by_id = {}
    positions = set()
    for n in nodes:
        assert isinstance(n["id"], int) and not isinstance(n["id"], bool) and n["id"] > 0
        assert n["id"] not in nodes_by_id
        nodes_by_id[n["id"]] = n
        assert isinstance(n["type"], str) and n["type"].startswith("keras/")
        assert isinstance(n["pos"], list) and len(n["pos"]) == 2
        positions.add(tuple(n["pos"]))
        assert isinstance(n["size"], list) and len(n["size"]) == 2
        assert isinstance(n["inputs"], list)
        assert isinstance(n["outputs"], list)

    if expected_nodes > 1:
        assert len(positions) == expected_nodes, f"Nodes should not overlap at identical positions: {positions}"

    assert isinstance(graph.get("last_node_id"), int)
    assert graph["last_node_id"] >= max(nodes_by_id.keys(), default=0)

    link_ids = set()
    for l in links:
        assert isinstance(l, list) and len(l) == 6
        lid, orig_id, orig_slot, targ_id, targ_slot, ltype = l
        assert isinstance(lid, int) and lid > 0 and lid not in link_ids
        link_ids.add(lid)
        assert isinstance(orig_id, int) and orig_id in nodes_by_id
        assert isinstance(targ_id, int) and targ_id in nodes_by_id
        assert isinstance(orig_slot, int) and orig_slot >= 0
        assert isinstance(targ_slot, int) and targ_slot >= 0
        assert isinstance(ltype, str) and ltype != ""

        orig_node = nodes_by_id[orig_id]
        targ_node = nodes_by_id[targ_id]
        assert orig_slot < len(orig_node["outputs"])
        assert targ_slot < len(targ_node["inputs"])
        assert lid in orig_node["outputs"][orig_slot]["links"], (
            f"Origin node {orig_id} output[{orig_slot}].links missing link {lid}"
        )
        assert targ_node["inputs"][targ_slot]["link"] == lid, (
            f"Target node {targ_id} input[{targ_slot}].link != {lid}"
        )

    assert isinstance(graph.get("last_link_id"), int)
    assert graph["last_link_id"] >= max(link_ids, default=0)


def test_normalize_litegraph_minimal_mcp_format_and_idempotency():
    raw_graph = {
        "nodes": [
            {"id": "0", "type": "input", "properties": {"shape": "32, 1"}},
            {"id": "conv_a", "type": "Conv1D", "properties": {"filters": 8, "kernel_size": 3}},
            {"id": "gap", "type": "GlobalAvgPool1D", "properties": {}},
            {"id": "cls", "type": "dense", "properties": {"units": 3, "activation": "softmax"}},
            {"id": "out", "type": "ModelOutput", "properties": {"activation": "softmax"}},
        ],
        "links": [
            ["l1", "0", 0, "conv_a", 0],
            ["l2", "conv_a", 0, "gap", 0],
            ["l3", "gap", 0, "cls", 0],
            ["l4", "cls", 0, "out", 0],
        ],
    }
    snapshot = json.dumps(raw_graph, sort_keys=True)

    norm = KerasModelBuilder.normalize_litegraph(raw_graph)

    # Caller dictionary must never be mutated
    assert json.dumps(raw_graph, sort_keys=True) == snapshot

    _assert_canonical_wired_litegraph(norm, expected_nodes=5, expected_links=4)
    types = [n["type"] for n in norm["nodes"]]
    assert types == [
        "keras/input",
        "keras/conv1d",
        "keras/global_averagepooling1d",
        "keras/dense",
        "keras/output",
    ]
    assert norm["nodes"][0]["inputs"] == []
    assert norm["nodes"][-1]["outputs"] == []

    # Topological left-to-right x coordinates should strictly increase along the chain
    xs = [n["pos"][0] for n in norm["nodes"]]
    assert xs == sorted(xs) and len(set(xs)) == 5

    # Idempotency check
    norm_again = KerasModelBuilder.normalize_litegraph(norm)
    assert norm_again == norm

    # Valid Keras model builds cleanly from normalized graph
    model, summary = KerasModelBuilder.build_model(norm)
    assert isinstance(model, keras.Model)
    assert summary["output_shapes"][0] == [None, 3]


def test_normalize_litegraph_edges_dict_links_and_colliding_merge_slots():
    # LLM-style graph using `edges` with {source, target} dicts and NO target_slot on 3-way Concatenate
    raw_graph = {
        "nodes": [
            {"id": "in1", "type": "input", "properties": {"shape": "16"}},
            {"id": "in2", "type": "input", "properties": {"shape": "16"}},
            {"id": "in3", "type": "input", "properties": {"shape": "16"}},
            {"id": "merge", "type": "concatenate", "properties": {"axis": -1}},
            {"id": "head", "type": "dense", "properties": {"units": 2, "activation": "softmax"}},
        ],
        "edges": [
            {"source": "in1", "target": "merge"},
            {"source": "in2", "target": "merge"},
            {"source": "in3", "target": "merge"},
            {"source": "merge", "target": "head"},
        ],
    }

    norm = KerasModelBuilder.normalize_litegraph(raw_graph)
    _assert_canonical_wired_litegraph(norm, expected_nodes=5, expected_links=4)

    merge_node = next(n for n in norm["nodes"] if n["type"] == "keras/concatenate")
    assert len(merge_node["inputs"]) == 3
    assert [inp["link"] for inp in merge_node["inputs"]] == [1, 2, 3]
    merge_incoming_slots = sorted(l[4] for l in norm["links"] if l[3] == merge_node["id"])
    assert merge_incoming_slots == [0, 1, 2]

    model, summary = KerasModelBuilder.build_model(norm)
    assert summary["output_shapes"][0] == [None, 2]


def test_normalize_litegraph_connections_alias_and_self_attention_slots():
    # LLM-style graph using `connections` with {from, to} dicts and self-attention (two links from same node)
    raw_graph = {
        "nodes": [
            {"id": "x", "type": "input", "properties": {"shape": "16, 8"}},
            {"id": "mha", "type": "multihead_attention", "properties": {"num_heads": 2, "key_dim": 4}},
            {"id": "add", "type": "add", "properties": {}},
            {"id": "pool", "type": "global_averagepooling1d", "properties": {}},
            {"id": "out", "type": "dense", "properties": {"units": 2, "activation": "softmax"}},
        ],
        "connections": [
            {"from": "x", "to": "mha", "to_port": "query"},
            {"from": "x", "to": "mha", "to_port": "value"},
            {"from": "x", "to": "add"},
            {"from": "mha", "to": "add"},
            {"from": "add", "to": "pool"},
            {"from": "pool", "to": "out"},
        ],
    }

    norm = KerasModelBuilder.normalize_litegraph(raw_graph)
    _assert_canonical_wired_litegraph(norm, expected_nodes=5, expected_links=6)

    mha_node = next(n for n in norm["nodes"] if n["type"] == "keras/multihead_attention")
    assert [inp["name"] for inp in mha_node["inputs"]] == ["query", "value"]
    assert all(inp["link"] is not None for inp in mha_node["inputs"])
    assert mha_node["inputs"][0]["link"] != mha_node["inputs"][1]["link"]

    add_node = next(n for n in norm["nodes"] if n["type"] == "keras/add")
    assert all(inp["link"] is not None for inp in add_node["inputs"])

    model, summary = KerasModelBuilder.build_model(norm)
    assert summary["output_shapes"][0] == [None, 2]


def test_keras_model_to_litegraph_and_workflow_presets_are_fully_wired():
    # 1. Branched Keras Functional model -> keras_model_to_litegraph
    inp = keras.Input(shape=(16, 1), name="sig_in")
    b1 = keras.layers.Conv1D(4, 3, padding="same", activation="relu", name="conv_a")(inp)
    b2 = keras.layers.Conv1D(4, 5, padding="same", activation="relu", name="conv_b")(inp)
    merged = keras.layers.Concatenate(name="merge_ab")([b1, b2])
    pooled = keras.layers.GlobalAveragePooling1D(name="gap")(merged)
    out = keras.layers.Dense(2, activation="softmax", name="head")(pooled)
    fn_model = keras.Model(inputs=inp, outputs=out)

    lg = keras_model_to_litegraph(fn_model)
    _assert_canonical_wired_litegraph(lg, expected_nodes=6, expected_links=6)

    # 2. All workflow preset graphs
    for preset in ARCHITECTURE_PRESETS:
        preset_graph = build_preset_graph(preset, input_len=32, n_classes=3, latent_dim=8)
        assert preset_graph.get("preset") == preset
        _assert_canonical_wired_litegraph(
            preset_graph,
            expected_nodes=len(preset_graph["nodes"]),
            expected_links=len(preset_graph["links"]),
        )


def test_mcp_build_update_get_legacy_and_nneditor_roundtrip():
    async def _run():
        mcp = create_mcp_server()
        proj = await _call_tool(mcp, "create_project", {"name": "NNBuilder Wiring Project"})
        proj_id = proj["id"]

        # 1. Build a branched model via MCP using shorthand `edges`, string IDs, unprefixed types, no pos/slots
        shorthand_graph = {
            "nodes": [
                {"id": "sig", "type": "input", "properties": {"shape": "16, 1"}},
                {"id": "conv", "type": "conv1d", "properties": {"filters": 8, "kernel_size": 3, "activation": "relu"}},
                {"id": "gap", "type": "globalavgpool1d", "properties": {}},
                {"id": "tab", "type": "input", "properties": {"shape": "4"}},
                {"id": "tab_d", "type": "dense", "properties": {"units": 8, "activation": "relu"}},
                {"id": "cat", "type": "concatenate", "properties": {"axis": -1}},
                {"id": "cls", "type": "dense", "properties": {"units": 2, "activation": "softmax"}},
                {"id": "out", "type": "output", "properties": {"activation": "softmax"}},
            ],
            "edges": [
                {"source": "sig", "target": "conv"},
                {"source": "conv", "target": "gap"},
                {"source": "tab", "target": "tab_d"},
                {"source": "gap", "target": "cat"},
                {"source": "tab_d", "target": "cat"},
                {"source": "cat", "target": "cls"},
                {"source": "cls", "target": "out"},
            ],
        }

        val_res = await _call_tool(mcp, "validate_model_graph", {"graph": shorthand_graph})
        assert val_res["valid"] is True

        built = await _call_tool(
            mcp,
            "build_model",
            {"project_id": proj_id, "name": "Hybrid MCP Model", "graph": shorthand_graph, "task_type": "classification"},
        )
        model_id = built["model_id"]

        # 2. Verify persisted SQLite graph_json, MCP get_model, and MCP resource signalml://models/{id}
        with get_db_connection() as conn:
            row = conn.execute("SELECT graph_json FROM models WHERE id = ?", (model_id,)).fetchone()
        db_graph = json.loads(row["graph_json"])
        _assert_canonical_wired_litegraph(db_graph, expected_nodes=8, expected_links=7)

        fetched = await _call_tool(mcp, "get_model", {"model_id": model_id})
        _assert_canonical_wired_litegraph(fetched["graph"], expected_nodes=8, expected_links=7)

        res_model = await _read_json_resource(mcp, f"signalml://models/{model_id}")
        _assert_canonical_wired_litegraph(res_model["graph"], expected_nodes=8, expected_links=7)

        # Verify summary layer node_ids match normalized graph node IDs
        graph_node_ids = {str(n["id"]) for n in fetched["graph"]["nodes"]}
        summary_node_ids = {str(l["node_id"]) for l in fetched["summary"]["layers"]}
        assert summary_node_ids.issubset(graph_node_ids)

        # 3. Update via MCP with minimal 5-tuple links & string IDs
        updated_shorthand = {
            "nodes": [
                {"id": "a", "type": "input", "properties": {"shape": "16, 1"}},
                {"id": "b", "type": "flatten", "properties": {}},
                {"id": "c", "type": "dense", "properties": {"units": 2, "activation": "softmax"}},
            ],
            "links": [
                ["l1", "a", 0, "b", 0],
                ["l2", "b", 0, "c", 0],
            ],
        }
        updated = await _call_tool(
            mcp,
            "update_model",
            {"model_id": model_id, "graph": updated_shorthand, "name": "Updated Shorthand Model"},
        )
        _assert_canonical_wired_litegraph(updated["graph"], expected_nodes=3, expected_links=2)

        # 4. Simulate an already-saved legacy model row in SQLite with broken/unwired graph_json
        legacy_broken_graph = {
            "nodes": [
                {"id": "1", "type": "input", "properties": {"shape": "16, 1"}},
                {"id": "2", "type": "flatten", "properties": {}},
                {"id": "3", "type": "dense", "properties": {"units": 2, "activation": "softmax"}},
            ],
            "links": [
                ["l1", "1", 0, "2", 0],
                ["l2", "2", 0, "3", 0],
            ],
        }
        with get_db_connection() as conn:
            conn.execute(
                "UPDATE models SET graph_json = ? WHERE id = ?",
                (json.dumps(legacy_broken_graph), model_id),
            )
            conn.commit()

        # Reading via API GET /api/models/{id}, export_json, and MCP get_model must normalize on read
        with TestClient(app) as client:
            api_get = client.get(f"/api/models/{model_id}")
            assert api_get.status_code == 200
            _assert_canonical_wired_litegraph(api_get.json()["graph"], expected_nodes=3, expected_links=2)

            api_export = client.get(f"/api/models/{model_id}/export_json")
            assert api_export.status_code == 200
            _assert_canonical_wired_litegraph(api_export.json(), expected_nodes=3, expected_links=2)

        mcp_legacy_get = await _call_tool(mcp, "get_model", {"model_id": model_id})
        _assert_canonical_wired_litegraph(mcp_legacy_get["graph"], expected_nodes=3, expected_links=2)

        # 5. Real LiteGraph + NNEditor JS load & re-serialize round-trip (if node is available)
        if shutil.which("node"):
            repo_root = Path(__file__).resolve().parents[2]
            js_script = r"""
const fs = require("fs");
global.window = global;
global.document = { getElementById: () => null, addEventListener: () => {}, querySelectorAll: () => [] };
const lg = require("./backend/app/static/vendor/litegraph.min.js");
Object.assign(global, lg);
require("./backend/app/static/js/nn_editor.js");

const inputGraph = JSON.parse(fs.readFileSync(0, "utf8"));
const editor = Object.create(global.NNEditor.prototype);
editor.graph = new LGraph();
editor.flowMode = "lr";
editor.canvas = { setDirty: () => {}, snap_grid_size: 20 };
editor.toast = () => {};
editor.validateGraph = () => {};
editor.updateFlowToolbarUI = () => {};
editor.registerKerasNodes();

editor.loadGraph(inputGraph);

let drawnConnections = 0;
let errorNodes = 0;
for (const c of editor.graph._nodes) {
  if (c.has_errors) errorNodes++;
  if (c.inputs) {
    for (const q of c.inputs) {
      if (q && q.link != null && editor.graph.links[q.link]) {
        const linkObj = editor.graph.links[q.link];
        const g = editor.graph.getNodeById(linkObj.origin_id);
        if (g && g.outputs && g.outputs[linkObj.origin_slot]) drawnConnections++;
      }
    }
  }
}

const serialized = editor.serializeGraph();
process.stdout.write(JSON.stringify({
  nodeCount: editor.graph._nodes.length,
  drawnConnections,
  errorNodes,
  lastNodeId: editor.graph.last_node_id,
  lastLinkId: editor.graph.last_link_id,
  serialized
}));
"""
            proc = subprocess.run(
                ["node", "-e", js_script],
                input=json.dumps(fetched["graph"]),
                text=True,
                capture_output=True,
                cwd=str(repo_root),
                check=True,
            )
            js_out = json.loads(proc.stdout)
            assert js_out["nodeCount"] == 8
            assert js_out["drawnConnections"] == 7
            assert js_out["errorNodes"] == 0
            assert js_out["lastNodeId"] == 8
            assert js_out["lastLinkId"] == 7

            # Re-serialized graph from NNEditor must still validate cleanly via MCP
            reval = await _call_tool(mcp, "validate_model_graph", {"graph": js_out["serialized"]})
            assert reval["valid"] is True

        await _call_tool(mcp, "delete_model", {"model_id": model_id})
        await _call_tool(mcp, "delete_project", {"project_id": proj_id})

    anyio.run(_run)
