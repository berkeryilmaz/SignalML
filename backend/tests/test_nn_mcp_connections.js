/**
 * Regression tests for NNEditor LiteGraph loading & connection wiring
 * on MCP-generated, shorthand, legacy, and multi-input neural network graphs.
 */
const assert = require("assert");

// Mock browser environment for Node.js
global.window = global;
global.document = {
    getElementById: () => null,
    addEventListener: () => {},
    querySelectorAll: () => []
};

const lg = require("../app/static/vendor/litegraph.min.js");
const { LiteGraph, LGraph, LGraphNode, LGraphCanvas } = lg;
global.LiteGraph = LiteGraph;
global.LGraph = LGraph;
global.LGraphNode = LGraphNode;
global.LGraphCanvas = LGraphCanvas;

require("../app/static/js/nn_editor.js");
const NNEditor = global.NNEditor;

function createHeadlessEditor() {
    const editor = Object.create(NNEditor.prototype);
    editor.graph = new LGraph();
    editor.flowMode = "lr";
    editor.canvas = { setDirty: () => {}, draw: () => {}, snap_grid_size: 20 };
    editor.toast = () => {};
    editor.validateGraph = () => {};
    editor.updateFlowToolbarUI = () => {};
    editor.registerKerasNodes();
    return editor;
}

function countDrawableConnections(graph) {
    let count = 0;
    for (const c of graph._nodes) {
        if (!c.inputs || !c.inputs.length) continue;
        for (let n = 0; n < c.inputs.length; n++) {
            const q = c.inputs[n];
            if (q && q.link != null) {
                const link = graph.links[q.link];
                if (!link) continue;
                const g = graph.getNodeById(link.origin_id);
                if (g && g.outputs && g.outputs[link.origin_slot]) {
                    count++;
                }
            }
        }
    }
    return count;
}

console.log("Running NNBuilder MCP Connection Regression Test Suite...");

// Test 1: Minimal MCP graph (string IDs, "l1" link IDs, 5-tuples, unprefixed types, no pos/slots)
{
    const editor = createHeadlessEditor();
    const mcpGraph = {
        nodes: [
            { id: "0", type: "input", properties: { shape: "32, 1" } },
            { id: "conv1", type: "Conv1D", properties: { filters: 8, kernel_size: 3 } },
            { id: "bn1", type: "batch_norm", properties: {} },
            { id: "gap1", type: "globalavgpool1d", properties: {} },
            { id: "dense1", type: "dense", properties: { units: 2, activation: "softmax" } }
        ],
        links: [
            ["l1", "0", 0, "conv1", 0],
            ["l2", "conv1", 0, "bn1", 0],
            ["l3", "bn1", 0, "gap1", 0],
            ["l4", "gap1", 0, "dense1", 0]
        ]
    };
    const snapshot = JSON.stringify(mcpGraph);

    editor.loadGraph(mcpGraph);

    // Caller object must not be mutated
    assert.strictEqual(JSON.stringify(mcpGraph), snapshot, "loadGraph must not mutate input object");

    assert.strictEqual(editor.graph._nodes.length, 5);
    assert.strictEqual(countDrawableConnections(editor.graph), 4, "All 4 connections must be drawable in LiteGraph");
    assert.strictEqual(editor.graph.last_node_id, 5);
    assert.strictEqual(editor.graph.last_link_id, 4);

    // Every node should have a positive numeric ID, no errors, and increasing topological X positions
    const xs = editor.graph._nodes.map(n => {
        assert.strictEqual(typeof n.id, "number");
        assert.ok(n.id > 0);
        assert.ok(!n.has_errors, `Node ${n.type} should not have errors`);
        return n.pos[0];
    });
    for (let i = 1; i < xs.length; i++) {
        assert.ok(xs[i] > xs[i - 1], `Expected increasing X layout, got ${JSON.stringify(xs)}`);
    }

    // Adding & wiring a new node must not collide with existing IDs
    const extra = LiteGraph.createNode("keras/output");
    editor.graph.add(extra);
    assert.strictEqual(extra.id, 6, "Next node ID should be 6 without collision");
    const newLink = editor.graph.getNodeById(5).connect(0, extra, 0);
    assert.ok(newLink && newLink.id === 5, "Next link ID should be 5 without collision");
    assert.strictEqual(countDrawableConnections(editor.graph), 5);

    console.log("✓ Test 1: Minimal MCP graph loads wired, laid out, and collision-free");
}

// Test 2: `edges` with {source, target} dicts & colliding target_slot on 3-way Concatenate
{
    const editor = createHeadlessEditor();
    const edgesGraph = {
        nodes: [
            { id: "in1", type: "input", properties: { shape: "16" } },
            { id: "in2", type: "input", properties: { shape: "16" } },
            { id: "in3", type: "input", properties: { shape: "16" } },
            { id: "merge", type: "concatenate", properties: { axis: -1 } },
            { id: "out", type: "output", properties: { activation: "linear" } }
        ],
        edges: [
            { source: "in1", target: "merge" },
            { source: "in2", target: "merge" },
            { source: "in3", target: "merge" },
            { source: "merge", target: "out" }
        ]
    };

    editor.loadGraph(edgesGraph);
    assert.strictEqual(countDrawableConnections(editor.graph), 4, "All 4 edge connections must be drawable");

    const mergeNode = editor.graph._nodes.find(n => n.type === "keras/concatenate");
    assert.ok(mergeNode);
    assert.strictEqual(mergeNode.inputs.length, 3, "Concatenate must auto-expand to 3 input ports");
    assert.deepStrictEqual(
        mergeNode.inputs.map(i => i.link),
        [1, 2, 3],
        "Each incoming branch must wire to its own distinct input port"
    );

    console.log("✓ Test 2: `edges` dict links and 3-way Concatenate slot deduplication work");
}

// Test 3: `connections` alias with {from, to} dicts & MultiHeadAttention self-attention slots
{
    const editor = createHeadlessEditor();
    const attnGraph = {
        nodes: [
            { id: "x", type: "input", properties: { shape: "16, 8" } },
            { id: "mha", type: "multihead_attention", properties: { num_heads: 2, key_dim: 4 } },
            { id: "gap", type: "globalmaxpool1d", properties: {} },
            { id: "cls", type: "dense", properties: { units: 2 } }
        ],
        connections: [
            { from: "x", to: "mha", to_port: "query" },
            { from: "x", to: "mha", to_port: "value" },
            { from: "mha", to: "gap" },
            { from: "gap", to: "cls" }
        ]
    };

    editor.loadGraph(attnGraph);
    assert.strictEqual(countDrawableConnections(editor.graph), 4, "All 4 attention connections must be drawable");

    const mhaNode = editor.graph._nodes.find(n => n.type === "keras/multihead_attention");
    assert.ok(mhaNode && !mhaNode.has_errors);
    assert.strictEqual(mhaNode.inputs.length, 2);
    assert.strictEqual(mhaNode.inputs[0].link, 1);
    assert.strictEqual(mhaNode.inputs[1].link, 2);

    const gapNode = editor.graph._nodes.find(n => n.type === "keras/global_maxpooling1d");
    assert.ok(gapNode && !gapNode.has_errors, "globalmaxpool1d alias must map to registered keras/global_maxpooling1d");

    console.log("✓ Test 3: `connections` dict links, self-attention ports, and type aliases work");
}

// Test 4: Legacy graph with identical stacked [0, 0] positions gets clean auto-layout
{
    const editor = createHeadlessEditor();
    const stackedGraph = {
        nodes: [
            { id: 1, type: "keras/input", pos: [0, 0] },
            { id: 2, type: "keras/dense", pos: [0, 0] },
            { id: 3, type: "keras/output", pos: [0, 0] }
        ],
        links: [
            [1, 1, 0, 2, 0, "Tensor"],
            [2, 2, 0, 3, 0, "Tensor"]
        ]
    };

    editor.loadGraph(stackedGraph);
    assert.strictEqual(countDrawableConnections(editor.graph), 2);
    const posKeys = new Set(editor.graph._nodes.map(n => `${n.pos[0]},${n.pos[1]}`));
    assert.strictEqual(posKeys.size, 3, "Stacked [0,0] nodes must be separated via topological layout");

    console.log("✓ Test 4: Stacked [0,0] legacy graphs get separated topological layout");
}

console.log("ALL 4 NNBUILDER MCP CONNECTION REGRESSION TESTS PASSED!");
