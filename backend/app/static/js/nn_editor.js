// Neural Network Visual Node Editor (LiteGraph integration for Keras Functional API)

// ==========================================================================
// LiteGraph Extensions: 4-Way Node Flow (LR, RL, TB, BT) & Real-time Grid Snapping
// ==========================================================================
(function() {
    if (typeof LiteGraph === "undefined") return;

    // Synchronize LiteGraph canvas grid size to 20px (matching background dot pattern)
    LiteGraph.CANVAS_GRID_SIZE = 20;

    // 1. Enhanced Connection / Port Positioning supporting LR, RL, TB, BT
    LGraphNode.prototype.getConnectionPos = function(is_input, slot_number, out) {
        out = out || new Float32Array(2);
        const flow = this.flowMode || (this.graph && this.graph.flowMode) || "lr";
        const numInputs = (this.inputs && this.inputs.length) || 1;
        const numOutputs = (this.outputs && this.outputs.length) || 1;
        const slotH = LiteGraph.NODE_SLOT_HEIGHT || 20;
        const startY = this.constructor.slot_start_y || 0;
        const f = 0.5 * slotH; // 10px offset for side ports
        const titleH = LiteGraph.NODE_TITLE_HEIGHT || 30;

        if (slot_number === -1) {
            out[0] = this.pos[0] + 0.5 * titleH;
            out[1] = this.pos[1] + 0.5 * titleH;
            return out;
        }

        if (is_input && this.inputs && this.inputs[slot_number] && this.inputs[slot_number].pos) {
            out[0] = this.pos[0] + this.inputs[slot_number].pos[0];
            out[1] = this.pos[1] + this.inputs[slot_number].pos[1];
            return out;
        }
        if (!is_input && this.outputs && this.outputs[slot_number] && this.outputs[slot_number].pos) {
            out[0] = this.pos[0] + this.outputs[slot_number].pos[0];
            out[1] = this.pos[1] + this.outputs[slot_number].pos[1];
            return out;
        }

        if (this.flags && this.flags.collapsed) {
            const w = this._collapsed_width || LiteGraph.NODE_COLLAPSED_WIDTH || 80;
            if (flow === "tb" || flow === "bt") {
                out[0] = this.pos[0] + 0.5 * w;
                out[1] = (flow === "tb")
                    ? (is_input ? this.pos[1] - titleH : this.pos[1])
                    : (is_input ? this.pos[1] : this.pos[1] - titleH);
            } else if (flow === "rl") {
                out[0] = is_input ? this.pos[0] + w : this.pos[0];
                out[1] = this.pos[1] - 0.5 * titleH;
            } else {
                out[0] = is_input ? this.pos[0] : this.pos[0] + w;
                out[1] = this.pos[1] - 0.5 * titleH;
            }
            return out;
        }

        if (flow === "rl") {
            // Right-to-Left: Inputs on Right edge, Outputs on Left edge
            if (is_input) {
                out[0] = this.pos[0] + this.size[0] + 1 - f;
                out[1] = this.pos[1] + (slot_number + 0.7) * slotH + startY;
            } else {
                out[0] = this.pos[0] + f;
                out[1] = this.pos[1] + (slot_number + 0.7) * slotH + startY;
            }
        } else if (flow === "tb") {
            // Top-to-Bottom: Inputs on Top edge (below title bar), Outputs on Bottom edge
            if (is_input) {
                out[0] = this.pos[0] + (this.size[0] / (numInputs + 1)) * (slot_number + 1);
                out[1] = this.pos[1];
            } else {
                out[0] = this.pos[0] + (this.size[0] / (numOutputs + 1)) * (slot_number + 1);
                out[1] = this.pos[1] + this.size[1];
            }
        } else if (flow === "bt") {
            // Bottom-to-Top: Inputs on Bottom edge, Outputs on Top edge
            if (is_input) {
                out[0] = this.pos[0] + (this.size[0] / (numInputs + 1)) * (slot_number + 1);
                out[1] = this.pos[1] + this.size[1];
            } else {
                out[0] = this.pos[0] + (this.size[0] / (numOutputs + 1)) * (slot_number + 1);
                out[1] = this.pos[1];
            }
        } else {
            // Left-to-Right (Default): Inputs on Left edge, Outputs on Right edge
            if (is_input) {
                out[0] = this.pos[0] + f;
                out[1] = this.pos[1] + (slot_number + 0.7) * slotH + startY;
            } else {
                out[0] = this.pos[0] + this.size[0] + 1 - f;
                out[1] = this.pos[1] + (slot_number + 0.7) * slotH + startY;
            }
        }
        return out;
    };

    // 2. Symmetric Radial Hit-Testing for Input Connection Dropping
    if (typeof LGraphCanvas !== "undefined") {
        LGraphCanvas.prototype.isOverNodeInput = function(node, canvasX, canvasY, out) {
            if (node.inputs) {
                for (let i = 0; i < node.inputs.length; ++i) {
                    const pos = node.getConnectionPos(true, i);
                    const dx = canvasX - pos[0];
                    const dy = canvasY - pos[1];
                    // 20px hit-radius around slot center (symmetrical across all 4 flow directions)
                    if (dx * dx + dy * dy <= 400) {
                        if (out) { out[0] = pos[0]; out[1] = pos[1]; }
                        return i;
                    }
                }
            }
            return -1;
        };
    }

    // 3. Symmetric Radial Hit-Testing for Slot Interaction
    LGraphNode.prototype.getSlotInPosition = function(canvasX, canvasY) {
        const pos = new Float32Array(2);
        if (this.inputs) {
            for (let i = 0; i < this.inputs.length; ++i) {
                this.getConnectionPos(true, i, pos);
                const dx = canvasX - pos[0];
                const dy = canvasY - pos[1];
                if (dx * dx + dy * dy <= 400) {
                    return { input: this.inputs[i], slot: i, link_pos: pos };
                }
            }
        }
        if (this.outputs) {
            for (let i = 0; i < this.outputs.length; ++i) {
                this.getConnectionPos(false, i, pos);
                const dx = canvasX - pos[0];
                const dy = canvasY - pos[1];
                if (dx * dx + dy * dy <= 400) {
                    return { output: this.outputs[i], slot: i, link_pos: pos };
                }
            }
        }
        return null;
    };

    // 4. Direction-Aware Node & Slot Label Drawing
    if (typeof LGraphCanvas !== "undefined") {
        LGraphCanvas.prototype.drawNode = function(node, ctx) {
            this.current_node = node;
            const color = node.color || node.constructor.color || LiteGraph.NODE_DEFAULT_COLOR;
            let bgcolor = node.bgcolor || node.constructor.bgcolor || LiteGraph.NODE_DEFAULT_BGCOLOR;
            const lowScale = this.ds.scale < 0.6;

            if (this.live_mode) {
                if (!node.flags.collapsed && node.onDrawForeground) {
                    ctx.shadowColor = "transparent";
                    node.onDrawForeground(ctx, this, this.canvas);
                }
                return;
            }

            const alpha = this.editor_alpha;
            ctx.globalAlpha = alpha;
            if (this.render_shadows && !lowScale) {
                ctx.shadowColor = LiteGraph.DEFAULT_SHADOW_COLOR;
                ctx.shadowOffsetX = 2 * this.ds.scale;
                ctx.shadowOffsetY = 2 * this.ds.scale;
                ctx.shadowBlur = 3 * this.ds.scale;
            } else {
                ctx.shadowColor = "transparent";
            }

            if (node.flags.collapsed && node.onDrawCollapsed && node.onDrawCollapsed(ctx, this)) {
                return;
            }

            const shape = node._shape || LiteGraph.BOX_SHAPE;
            const size = [node.size[0], node.size[1]];
            const flow = node.flowMode || (node.graph && node.graph.flowMode) || "lr";

            if (node.flags.collapsed) {
                ctx.font = this.inner_text_font;
                const title = node.getTitle ? node.getTitle() : node.title;
                if (title != null) {
                    node._collapsed_width = Math.min(node.size[0], ctx.measureText(title).width + 2 * (LiteGraph.NODE_TITLE_HEIGHT || 30));
                    size[0] = node._collapsed_width;
                    size[1] = 0;
                }
            }

            if (node.clip_area) {
                ctx.save();
                ctx.beginPath();
                if (shape === LiteGraph.BOX_SHAPE) ctx.rect(0, 0, size[0], size[1]);
                else if (shape === LiteGraph.ROUND_SHAPE) ctx.roundRect ? ctx.roundRect(0, 0, size[0], size[1], 10) : ctx.rect(0, 0, size[0], size[1]);
                else if (shape === LiteGraph.CIRCLE_SHAPE) ctx.arc(0.5 * size[0], 0.5 * size[1], 0.5 * size[0], 0, 2 * Math.PI);
                ctx.clip();
            }

            if (node.has_errors) bgcolor = "red";
            this.drawNodeShape(node, ctx, size, color, bgcolor, node.is_selected, node.mouseOver);
            ctx.shadowColor = "transparent";

            if (node.onDrawForeground) {
                node.onDrawForeground(ctx, this, this.canvas);
            }

            ctx.font = this.inner_text_font;
            const showLabels = !lowScale;
            const connectingOutput = this.connecting_output;
            ctx.lineWidth = 1;
            const posHelper = new Float32Array(2);

            if (!node.flags.collapsed) {
                // Draw Inputs
                if (node.inputs) {
                    for (let i = 0; i < node.inputs.length; i++) {
                        const slot = node.inputs[i];
                        ctx.globalAlpha = alpha;
                        if (this.connecting_node && !LiteGraph.isValidConnection(slot.type, connectingOutput && connectingOutput.type)) {
                            ctx.globalAlpha = 0.4 * alpha;
                        }
                        ctx.fillStyle = (slot.link != null)
                            ? (slot.color_on || this.default_connection_color.input_on)
                            : (slot.color_off || this.default_connection_color.input_off);

                        const slotPos = node.getConnectionPos(true, i, posHelper);
                        const localX = slotPos[0] - node.pos[0];
                        const localY = slotPos[1] - node.pos[1];

                        ctx.beginPath();
                        if (lowScale) {
                            ctx.rect(localX - 4, localY - 4, 8, 8);
                        } else {
                            ctx.arc(localX, localY, 4.5, 0, 2 * Math.PI);
                        }
                        ctx.fill();

                        if (showLabels) {
                            const label = slot.label != null ? slot.label : slot.name;
                            if (label) {
                                ctx.fillStyle = LiteGraph.NODE_TEXT_COLOR;
                                if (flow === "rl") {
                                    ctx.textAlign = "right";
                                    ctx.fillText(label, localX - 10, localY + 4);
                                } else if (flow === "tb") {
                                    ctx.textAlign = "center";
                                    ctx.fillText(label, localX, localY + 16);
                                } else if (flow === "bt") {
                                    ctx.textAlign = "center";
                                    ctx.fillText(label, localX, localY - 8);
                                } else { // "lr"
                                    ctx.textAlign = "left";
                                    ctx.fillText(label, localX + 10, localY + 4);
                                }
                            }
                        }
                    }
                }

                // Draw Outputs
                if (this.connecting_node) {
                    ctx.globalAlpha = 0.4 * alpha;
                }
                ctx.strokeStyle = "black";
                if (node.outputs) {
                    for (let i = 0; i < node.outputs.length; i++) {
                        const slot = node.outputs[i];
                        ctx.fillStyle = (slot.links && slot.links.length)
                            ? (slot.color_on || this.default_connection_color.output_on)
                            : (slot.color_off || this.default_connection_color.output_off);

                        const slotPos = node.getConnectionPos(false, i, posHelper);
                        const localX = slotPos[0] - node.pos[0];
                        const localY = slotPos[1] - node.pos[1];

                        ctx.beginPath();
                        if (lowScale) {
                            ctx.rect(localX - 4, localY - 4, 8, 8);
                        } else {
                            ctx.arc(localX, localY, 4.5, 0, 2 * Math.PI);
                        }
                        ctx.fill();
                        if (!lowScale) ctx.stroke();

                        if (showLabels) {
                            const label = slot.label != null ? slot.label : slot.name;
                            if (label) {
                                ctx.fillStyle = LiteGraph.NODE_TEXT_COLOR;
                                if (flow === "rl") {
                                    ctx.textAlign = "left";
                                    ctx.fillText(label, localX + 10, localY + 4);
                                } else if (flow === "tb") {
                                    ctx.textAlign = "center";
                                    ctx.fillText(label, localX, localY - 8);
                                } else if (flow === "bt") {
                                    ctx.textAlign = "center";
                                    ctx.fillText(label, localX, localY + 16);
                                } else { // "lr"
                                    ctx.textAlign = "right";
                                    ctx.fillText(label, localX - 10, localY + 4);
                                }
                            }
                        }
                    }
                }

                ctx.textAlign = "left";
                ctx.globalAlpha = 1;
                if (node.widgets) {
                    let startY = 2;
                    if (node.widgets_start_y != null) startY = node.widgets_start_y;
                    this.drawNodeWidgets(node, startY, ctx, this.node_widget && this.node_widget[0] === node ? this.node_widget[1] : null);
                }
            } else if (this.render_collapsed_slots) {
                const w = node._collapsed_width || LiteGraph.NODE_COLLAPSED_WIDTH || 80;
                const titleH = LiteGraph.NODE_TITLE_HEIGHT || 30;
                let hasConnectedInput = false;
                let hasConnectedOutput = false;
                if (node.inputs) {
                    for (let d = 0; d < node.inputs.length; d++) {
                        if (node.inputs[d].link != null) { hasConnectedInput = true; break; }
                    }
                }
                if (node.outputs) {
                    for (let d = 0; d < node.outputs.length; d++) {
                        if (node.outputs[d].links && node.outputs[d].links.length) { hasConnectedOutput = true; break; }
                    }
                }

                ctx.fillStyle = (this.default_connection_color && this.default_connection_color.input_on) || "#0090ff";
                if (hasConnectedInput) {
                    let ix, iy;
                    if (flow === "tb") { ix = 0.5 * w; iy = -titleH; }
                    else if (flow === "bt") { ix = 0.5 * w; iy = 0; }
                    else if (flow === "rl") { ix = w; iy = -0.5 * titleH; }
                    else { ix = 0; iy = -0.5 * titleH; }

                    ctx.beginPath();
                    ctx.arc(ix, iy, 4, 0, 2 * Math.PI);
                    ctx.fill();
                }

                ctx.fillStyle = (this.default_connection_color && this.default_connection_color.output_on) || "#0090ff";
                if (hasConnectedOutput) {
                    let ox, oy;
                    if (flow === "tb") { ox = 0.5 * w; oy = 0; }
                    else if (flow === "bt") { ox = 0.5 * w; oy = -titleH; }
                    else if (flow === "rl") { ox = 0; oy = -0.5 * titleH; }
                    else { ox = w; oy = -0.5 * titleH; }

                    ctx.beginPath();
                    ctx.arc(ox, oy, 4, 0, 2 * Math.PI);
                    ctx.fill();
                }
            }

            if (node.clip_area) ctx.restore();
            ctx.globalAlpha = 1;
        };

        // 5. Real-Time Grid Snapping on Node Drag
        const origProcessMouseDown = LGraphCanvas.prototype.processMouseDown;
        LGraphCanvas.prototype.processMouseDown = function(e) {
            const res = origProcessMouseDown ? origProcessMouseDown.apply(this, arguments) : undefined;
            if (this.node_dragged) {
                this._dragStartMouse = [e.canvasX, e.canvasY];
                this._dragStartPosMap = new Map();
                if (this.selected_nodes) {
                    for (const id in this.selected_nodes) {
                        const n = this.selected_nodes[id];
                        if (n && n.pos) {
                            this._dragStartPosMap.set(n.id, [n.pos[0], n.pos[1]]);
                        }
                    }
                }
                if (this.node_dragged && !this._dragStartPosMap.has(this.node_dragged.id)) {
                    this._dragStartPosMap.set(this.node_dragged.id, [this.node_dragged.pos[0], this.node_dragged.pos[1]]);
                }
            }
            return res;
        };

        const origProcessMouseMove = LGraphCanvas.prototype.processMouseMove;
        LGraphCanvas.prototype.processMouseMove = function(e) {
            const res = origProcessMouseMove ? origProcessMouseMove.apply(this, arguments) : undefined;
            if (this.snap_to_grid && this.node_dragged && this._dragStartMouse && this._dragStartPosMap) {
                const grid = this.snap_grid_size || LiteGraph.CANVAS_GRID_SIZE || 20;
                const totalDx = e.canvasX - this._dragStartMouse[0];
                const totalDy = e.canvasY - this._dragStartMouse[1];
                const snappedDx = Math.round(totalDx / grid) * grid;
                const snappedDy = Math.round(totalDy / grid) * grid;

                this._dragStartPosMap.forEach((origPos, nId) => {
                    const n = (this.graph && this.graph._nodes_by_id) ? this.graph._nodes_by_id[nId] : null;
                    if (n && n.pos) {
                        n.pos[0] = Math.round((origPos[0] + snappedDx) / grid) * grid;
                        n.pos[1] = Math.round((origPos[1] + snappedDy) / grid) * grid;
                    }
                });
                this.dirty_bgcanvas = this.dirty_canvas = true;
            }
            return res;
        };

        const origProcessMouseUp = LGraphCanvas.prototype.processMouseUp;
        LGraphCanvas.prototype.processMouseUp = function(e) {
            if (this.snap_to_grid && this._dragStartPosMap) {
                const grid = this.snap_grid_size || LiteGraph.CANVAS_GRID_SIZE || 20;
                this._dragStartPosMap.forEach((_, nId) => {
                    const n = (this.graph && this.graph._nodes_by_id) ? this.graph._nodes_by_id[nId] : null;
                    if (n && n.pos) {
                        n.pos[0] = Math.round(n.pos[0] / grid) * grid;
                        n.pos[1] = Math.round(n.pos[1] / grid) * grid;
                    }
                });
            }
            this._dragStartMouse = null;
            this._dragStartPosMap = null;
            return origProcessMouseUp ? origProcessMouseUp.apply(this, arguments) : undefined;
        };
    }
})();

class NNEditor {
    constructor(canvasId) {
        this.canvasId = canvasId;
        this.graph = new LGraph();
        this.canvas = null;
        this.selectedNode = null;
        this.flowMode = "lr"; // Default flow mode: Left-to-Right
        this.snapToGrid = true; // Default: Snap to Grid enabled
        this.snapGridSize = 20; // 20px grid matches canvas background dot pattern
        this.datasetContext = null; // Active dataset context schema
        this.projectDatasets = []; // Cached project datasets
        this.init();
        window.nnEditorInstance = this;
    }

    init() {
        const canvasElement = document.getElementById(this.canvasId);
        if (!canvasElement) return;

        // Resize canvas to container
        canvasElement.width = canvasElement.parentElement.clientWidth;
        canvasElement.height = canvasElement.parentElement.clientHeight;

        this.canvas = new LGraphCanvas(canvasElement, this.graph);
        this.canvas.snap_to_grid = this.snapToGrid;
        this.canvas.align_to_grid = this.snapToGrid;
        this.canvas.snap_grid_size = this.snapGridSize;

        if (window.SignalML && typeof window.SignalML.applyGraphTheme === "function") {
            window.SignalML.applyGraphTheme(this.canvas);
        }

        // Snap newly added nodes to 20px grid and inherit active flow
        this.graph.onNodeAdded = (node) => {
            if (node && node.pos) {
                const grid = this.snapGridSize || 20;
                node.pos[0] = Math.round(node.pos[0] / grid) * grid;
                node.pos[1] = Math.round(node.pos[1] / grid) * grid;
            }
            this.applyNodeSlotDirections(node, node.flowMode || this.flowMode);
        };

        this.registerKerasNodes();
        this.setupDefaultGraph();
        this.loadProjectDatasets();
        if (window.SignalML && typeof window.SignalML.applyGraphTheme === "function") {
            window.SignalML.applyGraphTheme(this.canvas);
        }
        window.addEventListener("signalml:themechange", () => {
            if (window.SignalML && typeof window.SignalML.applyGraphTheme === "function") {
                window.SignalML.applyGraphTheme(this.canvas);
            }
        });
        this.setupEventHandlers();

        this.updateFlowToolbarUI(this.flowMode);
        this.updateSnapToolbarUI();

        this.graph.start();
    }

    toast(message, type = "info") {
        const sml = (typeof window !== "undefined" && window.SignalML) || (typeof SignalML !== "undefined" ? SignalML : null);
        if (sml && typeof sml.toast === "function") {
            sml.toast(message, type);
        } else {
            console.log(`[${type}] ${message}`);
        }
    }

    getActiveProjectId() {
        const sml = (typeof window !== "undefined" && window.SignalML) || (typeof SignalML !== "undefined" ? SignalML : null);
        if (sml) {
            if (typeof sml.getProjectId === "function") return sml.getProjectId();
            if (sml.currentProjectId) return sml.currentProjectId;
        }
        if (typeof localStorage !== "undefined") {
            const saved = localStorage.getItem("signalml_active_project");
            if (saved) return saved;
        }
        return "default-project";
    }

    registerKerasNodes() {
        if (typeof LiteGraph !== "undefined" && typeof LiteGraph.clearRegisteredTypes === "function") {
            LiteGraph.clearRegisteredTypes();
        }

        const createLayerConstructor = (title, inputs, outputs, properties) => {
            function KerasNode() {
                for (let inp of inputs) {
                    this.addInput(inp.name, inp.type || "Tensor");
                }
                for (let out of outputs) {
                    this.addOutput(out.name, out.type || "Tensor");
                }
                this.properties = { ...properties };
                this.title = title;
                this.size = [180, 50 + Object.keys(properties).length * 20];
            }
            KerasNode.title = title;
            KerasNode.prototype.onPropertyChanged = function() {
                if (window.nnEditorInstance) {
                    window.nnEditorInstance.updateInspector(this);
                }
            };
            return KerasNode;
        };

        const registerLayer = (type, title, inputs, outputs, properties, aliases = [], category = "Core & IO") => {
            const PrimaryNode = createLayerConstructor(title, inputs, outputs, properties);
            LiteGraph.registerNodeType(`keras/${type}`, PrimaryNode);
            PrimaryNode.type = `keras/${type}`;
            PrimaryNode.category = category;
            PrimaryNode.skip_list = false;

            const allAliases = [type, ...aliases, ...aliases.map(a => `keras/${a}`)];
            for (const alias of allAliases) {
                if (alias === `keras/${type}`) continue;
                const AliasNode = createLayerConstructor(title, inputs, outputs, properties);
                LiteGraph.registerNodeType(alias, AliasNode);
                AliasNode.type = `keras/${type}`;
                AliasNode.category = null;
                AliasNode.skip_list = true;
            }
        };

        // 1. Core & IO
        registerLayer("input", "Input", [], [{ name: "tensor", type: "Tensor" }], {
            shape: "512, 1",
            input_source: "signal_1d",
            channels: "raw",
            normalize_channels: false,
            region_threshold: 2.0,
            selected_columns: "",
            dataset_id: "",
            dataset_name: ""
        }, ["inputlayer"], "Core & IO");
        registerLayer("output", "Model Output", [{ name: "in", type: "Tensor" }], [], {
            activation: "linear",
            target_source: "auto",
            loss: "auto",
            loss_weight: 1.0,
            target_channels: "all",
            target_column: "",
            dataset_id: "",
            dataset_name: ""
        }, ["modeloutput"], "Core & IO");
        registerLayer("dense", "Dense", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { units: 64, activation: "relu" }, [], "Core & IO");
        registerLayer("activation", "Activation", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { activation: "relu" }, [], "Core & IO");
        registerLayer("embedding", "Embedding", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { input_dim: 1000, output_dim: 64 }, [], "Core & IO");
        registerLayer("identity", "Identity", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], {}, [], "Core & IO");

        // 2. Parametric Activations
        registerLayer("leaky_relu", "LeakyReLU", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { negative_slope: 0.2 }, ["leakyrelu"], "Parametric Activations");
        registerLayer("elu", "ELU", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { alpha: 1.0 }, [], "Parametric Activations");
        registerLayer("prelu", "PReLU", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], {}, [], "Parametric Activations");
        registerLayer("softmax", "Softmax", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { axis: -1 }, [], "Parametric Activations");

        // 3. 1D Convolution
        registerLayer("conv1d", "Conv1D", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { filters: 32, kernel_size: 5, strides: 1, padding: "same", activation: "relu" }, [], "1D Convolution");
        registerLayer("conv1dtranspose", "Conv1DTranspose", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { filters: 32, kernel_size: 5, strides: 2, padding: "same", activation: "relu" }, ["deconv1d", "conv1d_transpose"], "1D Convolution");
        registerLayer("upsampling1d", "UpSampling1D", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { size: 2 }, [], "1D Convolution");
        registerLayer("separable_conv1d", "SeparableConv1D", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { filters: 32, kernel_size: 5, strides: 1, padding: "same", activation: "relu" }, ["separableconv1d"], "1D Convolution");
        registerLayer("depthwise_conv1d", "DepthwiseConv1D", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { kernel_size: 3, strides: 1, padding: "same", depth_multiplier: 1, activation: "relu" }, ["depthwiseconv1d"], "1D Convolution");
        registerLayer("zeropadding1d", "ZeroPadding1D", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { padding: 1 }, ["zeropadding"], "1D Convolution");
        registerLayer("cropping1d", "Cropping1D", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { cropping: "1, 1" }, [], "1D Convolution");
        registerLayer("maxpooling1d", "MaxPooling1D", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { pool_size: 2, padding: "same" }, ["max_pooling1d", "maxpool1d"], "1D Convolution");
        registerLayer("averagepooling1d", "AveragePooling1D", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { pool_size: 2, padding: "same" }, ["avgpooling1d", "avg_pooling1d", "avgpool1d"], "1D Convolution");
        registerLayer("global_maxpooling1d", "GlobalMaxPooling1D", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], {}, ["globalmaxpooling1d"], "1D Convolution");
        registerLayer("global_averagepooling1d", "GlobalAveragePooling1D", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], {}, ["globalaveragepooling1d", "globalavgpooling1d"], "1D Convolution");
        registerLayer("spatial_dropout1d", "SpatialDropout1D", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { rate: 0.2 }, ["spatialdropout1d"], "1D Convolution");

        // 4. 2D Convolution
        registerLayer("conv2d", "Conv2D", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { filters: 32, kernel_size: 3, strides: 1, padding: "same", activation: "relu" }, [], "2D Convolution");
        registerLayer("conv2d_transpose", "Conv2DTranspose", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { filters: 32, kernel_size: 3, strides: 2, padding: "same", activation: "relu" }, ["conv2dtranspose", "deconv2d"], "2D Convolution");
        registerLayer("separable_conv2d", "SeparableConv2D", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { filters: 32, kernel_size: 3, strides: 1, padding: "same", activation: "relu" }, ["separableconv2d"], "2D Convolution");
        registerLayer("depthwise_conv2d", "DepthwiseConv2D", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { kernel_size: 3, strides: 1, padding: "same", depth_multiplier: 1, activation: "relu" }, ["depthwiseconv2d"], "2D Convolution");
        registerLayer("upsampling2d", "UpSampling2D", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { size: 2 }, [], "2D Convolution");
        registerLayer("zeropadding2d", "ZeroPadding2D", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { padding: 1 }, [], "2D Convolution");
        registerLayer("cropping2d", "Cropping2D", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { cropping: "1, 1" }, [], "2D Convolution");
        registerLayer("maxpooling2d", "MaxPooling2D", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { pool_size: 2, padding: "valid" }, ["max_pooling2d", "maxpool2d"], "2D Convolution");
        registerLayer("averagepooling2d", "AveragePooling2D", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { pool_size: 2, padding: "valid" }, ["avgpooling2d", "avg_pooling2d", "avgpool2d"], "2D Convolution");
        registerLayer("global_maxpooling2d", "GlobalMaxPooling2D", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], {}, ["globalmaxpooling2d", "globalmaxpool2d"], "2D Convolution");
        registerLayer("global_averagepooling2d", "GlobalAveragePooling2D", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], {}, ["globalaveragepooling2d", "globalavgpooling2d", "globalavgpool2d"], "2D Convolution");
        registerLayer("spatial_dropout2d", "SpatialDropout2D", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { rate: 0.2 }, ["spatialdropout2d"], "2D Convolution");

        // 5. Recurrent & Seq2Seq
        registerLayer("lstm", "LSTM", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { units: 64, return_sequences: false, dropout: 0.0 }, [], "Recurrent");
        registerLayer("gru", "GRU", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { units: 64, return_sequences: false }, [], "Recurrent");
        registerLayer("simplernn", "SimpleRNN", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { units: 64, return_sequences: false, activation: "tanh" }, [], "Recurrent");
        registerLayer("bidirectional", "Bidirectional", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { units: 64, recurrent_type: "lstm", return_sequences: false }, [], "Recurrent");
        registerLayer("repeat_vector", "RepeatVector", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { n: 512 }, ["repeatvector"], "Recurrent");
        registerLayer("masking", "Masking", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { mask_value: 0.0 }, [], "Recurrent");
        registerLayer("timedistributed", "TimeDistributed", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { layer_type: "Dense", units: 32, activation: "linear" }, ["time_distributed"], "Recurrent");

        // 6. Attention & Transformer
        registerLayer("multihead_attention", "MultiHeadAttention", [{ name: "query", type: "Tensor" }, { name: "value", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { num_heads: 4, key_dim: 32, dropout: 0.1 }, ["multiheadattention", "mha"], "Attention & Transformer");
        registerLayer("attention", "Attention", [{ name: "query", type: "Tensor" }, { name: "value", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { use_scale: false, score_mode: "dot", dropout: 0.0 }, [], "Attention & Transformer");
        registerLayer("additive_attention", "AdditiveAttention", [{ name: "query", type: "Tensor" }, { name: "value", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { use_scale: true, dropout: 0.0 }, ["additiveattention"], "Attention & Transformer");
        registerLayer("positional_encoding", "PositionalEncoding", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { d_model: 64, max_len: 2048 }, ["positionalencoding"], "Attention & Transformer");

        // 7. Reshape, Noise & Regularization
        registerLayer("flatten", "Flatten", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], {}, [], "Reshape & Regularization");
        registerLayer("reshape", "Reshape", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { target_shape: "-1, 1" }, [], "Reshape & Regularization");
        registerLayer("permute", "Permute", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { dims: "2, 1" }, [], "Reshape & Regularization");
        registerLayer("dropout", "Dropout", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { rate: 0.2 }, [], "Reshape & Regularization");
        registerLayer("gaussian_noise", "GaussianNoise", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { stddev: 0.1 }, ["gaussiannoise"], "Reshape & Regularization");
        registerLayer("gaussian_dropout", "GaussianDropout", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { rate: 0.2 }, ["gaussiandropout"], "Reshape & Regularization");
        registerLayer("batchnorm", "BatchNormalization", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], {}, ["batchnormalization", "bn"], "Reshape & Regularization");
        registerLayer("layernorm", "LayerNormalization", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], {}, ["layernormalization", "ln"], "Reshape & Regularization");
        registerLayer("group_norm", "GroupNormalization", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { groups: 8, axis: -1 }, ["groupnorm", "groupnormalization"], "Reshape & Regularization");
        registerLayer("unitnorm", "UnitNormalization", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], {}, ["unitnormalization"], "Reshape & Regularization");

        // 8. Merge & Arithmetic
        registerLayer("concatenate", "Concatenate", [{ name: "in1", type: "Tensor" }, { name: "in2", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { axis: -1 }, [], "Merge & Arithmetic");
        registerLayer("add", "Add", [{ name: "in1", type: "Tensor" }, { name: "in2", type: "Tensor" }], [{ name: "out", type: "Tensor" }], {}, [], "Merge & Arithmetic");
        registerLayer("subtract", "Subtract", [{ name: "in1", type: "Tensor" }, { name: "in2", type: "Tensor" }], [{ name: "out", type: "Tensor" }], {}, [], "Merge & Arithmetic");
        registerLayer("multiply", "Multiply", [{ name: "in1", type: "Tensor" }, { name: "in2", type: "Tensor" }], [{ name: "out", type: "Tensor" }], {}, [], "Merge & Arithmetic");
        registerLayer("average", "Average", [{ name: "in1", type: "Tensor" }, { name: "in2", type: "Tensor" }], [{ name: "out", type: "Tensor" }], {}, [], "Merge & Arithmetic");
        registerLayer("maximum", "Maximum", [{ name: "in1", type: "Tensor" }, { name: "in2", type: "Tensor" }], [{ name: "out", type: "Tensor" }], {}, [], "Merge & Arithmetic");
        registerLayer("minimum", "Minimum", [{ name: "in1", type: "Tensor" }, { name: "in2", type: "Tensor" }], [{ name: "out", type: "Tensor" }], {}, [], "Merge & Arithmetic");
        registerLayer("dot", "Dot", [{ name: "in1", type: "Tensor" }, { name: "in2", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { axes: -1, normalize: false }, [], "Merge & Arithmetic");

        // 9. Clustering & Custom Layers
        registerLayer("clustering", "ClusteringLayer (IDEC)", [{ name: "in", type: "Tensor" }], [{ name: "prob", type: "Tensor" }], { n_clusters: 8, alpha: 1.0 }, ["clusteringlayer"], "Clustering & Custom");
        registerLayer("custom_layer", "Custom Layer", [{ name: "in", type: "Tensor" }], [{ name: "out", type: "Tensor" }], { class_name: "CustomSignalLayer", units: 32, activation: "relu", code: "" }, ["customlayer", "customsignallayer"], "Clustering & Custom");
    }

    isMergeNodeType(nodeType) {
        const t = String(nodeType || "").toLowerCase().replace(/^keras\//, "").replace(/[\s_]+/g, "");
        return ["concatenate", "add", "subtract", "multiply", "average", "maximum", "minimum", "dot"].includes(t);
    }

    isAttentionNodeType(nodeType) {
        const t = String(nodeType || "").toLowerCase().replace(/^keras\//, "").replace(/[\s_]+/g, "");
        return ["multiheadattention", "mha", "attention", "additiveattention"].includes(t);
    }

    normalizeKerasNodeType(rawType) {
        let t = String(rawType || "").toLowerCase().trim().replace(/\s+/g, "");
        if (!t.startsWith("keras/")) {
            t = "keras/" + t;
        }
        const aliasMap = {
            "keras/inputlayer": "keras/input",
            "keras/modeloutput": "keras/output",
            "keras/deconv1d": "keras/conv1dtranspose",
            "keras/conv1d_transpose": "keras/conv1dtranspose",
            "keras/separableconv1d": "keras/separable_conv1d",
            "keras/depthwiseconv1d": "keras/depthwise_conv1d",
            "keras/spatialdropout1d": "keras/spatial_dropout1d",
            "keras/conv2dtranspose": "keras/conv2d_transpose",
            "keras/deconv2d": "keras/conv2d_transpose",
            "keras/separableconv2d": "keras/separable_conv2d",
            "keras/depthwiseconv2d": "keras/depthwise_conv2d",
            "keras/spatialdropout2d": "keras/spatial_dropout2d",
            "keras/time_distributed": "keras/timedistributed",
            "keras/repeatvector": "keras/repeat_vector",
            "keras/batchnormalization": "keras/batchnorm",
            "keras/batch_norm": "keras/batchnorm",
            "keras/bn": "keras/batchnorm",
            "keras/layernormalization": "keras/layernorm",
            "keras/layer_norm": "keras/layernorm",
            "keras/ln": "keras/layernorm",
            "keras/groupnorm": "keras/group_norm",
            "keras/groupnormalization": "keras/group_norm",
            "keras/unitnormalization": "keras/unitnorm",
            "keras/unit_norm": "keras/unitnorm",
            "keras/gaussiannoise": "keras/gaussian_noise",
            "keras/gaussiandropout": "keras/gaussian_dropout",
            "keras/leakyrelu": "keras/leaky_relu",
            "keras/max_pooling1d": "keras/maxpooling1d",
            "keras/maxpool1d": "keras/maxpooling1d",
            "keras/avgpooling1d": "keras/averagepooling1d",
            "keras/avg_pooling1d": "keras/averagepooling1d",
            "keras/avgpool1d": "keras/averagepooling1d",
            "keras/globalmaxpooling1d": "keras/global_maxpooling1d",
            "keras/globalmaxpool1d": "keras/global_maxpooling1d",
            "keras/globalaveragepooling1d": "keras/global_averagepooling1d",
            "keras/globalavgpooling1d": "keras/global_averagepooling1d",
            "keras/global_avg_pooling1d": "keras/global_averagepooling1d",
            "keras/globalavgpool1d": "keras/global_averagepooling1d",
            "keras/max_pooling2d": "keras/maxpooling2d",
            "keras/maxpool2d": "keras/maxpooling2d",
            "keras/avgpooling2d": "keras/averagepooling2d",
            "keras/avg_pooling2d": "keras/averagepooling2d",
            "keras/avgpool2d": "keras/averagepooling2d",
            "keras/globalmaxpooling2d": "keras/global_maxpooling2d",
            "keras/globalmaxpool2d": "keras/global_maxpooling2d",
            "keras/globalaveragepooling2d": "keras/global_averagepooling2d",
            "keras/globalavgpooling2d": "keras/global_averagepooling2d",
            "keras/global_avg_pooling2d": "keras/global_averagepooling2d",
            "keras/globalavgpool2d": "keras/global_averagepooling2d",
            "keras/zeropadding": "keras/zeropadding1d",
            "keras/zero_padding1d": "keras/zeropadding1d",
            "keras/zero_padding2d": "keras/zeropadding2d",
            "keras/up_sampling1d": "keras/upsampling1d",
            "keras/up_sampling2d": "keras/upsampling2d",
            "keras/simple_rnn": "keras/simplernn",
            "keras/multiheadattention": "keras/multihead_attention",
            "keras/mha": "keras/multihead_attention",
            "keras/additiveattention": "keras/additive_attention",
            "keras/positionalencoding": "keras/positional_encoding",
            "keras/clusteringlayer": "keras/clustering",
            "keras/clustering_layer": "keras/clustering",
            "keras/customsignallayer": "keras/custom_layer",
            "keras/customlayer": "keras/custom_layer"
        };
        return aliasMap[t] || t;
    }

    applyNodeSlotDirections(node, flow) {
        if (!node) return;
        const mode = flow || node.flowMode || (node.graph && node.graph.flowMode) || this.flowMode || "lr";
        if (mode === "rl") {
            if (node.inputs) node.inputs.forEach(s => { s.dir = LiteGraph.RIGHT; });
            if (node.outputs) node.outputs.forEach(s => { s.dir = LiteGraph.LEFT; });
        } else if (mode === "tb") {
            if (node.inputs) node.inputs.forEach(s => { s.dir = LiteGraph.UP; });
            if (node.outputs) node.outputs.forEach(s => { s.dir = LiteGraph.DOWN; });
        } else if (mode === "bt") {
            if (node.inputs) node.inputs.forEach(s => { s.dir = LiteGraph.DOWN; });
            if (node.outputs) node.outputs.forEach(s => { s.dir = LiteGraph.UP; });
        } else { // "lr"
            if (node.inputs) node.inputs.forEach(s => { s.dir = LiteGraph.LEFT; });
            if (node.outputs) node.outputs.forEach(s => { s.dir = LiteGraph.RIGHT; });
        }

        // Auto-expand node width for multi-port layers in vertical flows so port labels don't collide
        if (mode === "tb" || mode === "bt") {
            const numInputs = (node.inputs && node.inputs.length) || 1;
            const numOutputs = (node.outputs && node.outputs.length) || 1;
            const maxPorts = Math.max(numInputs, numOutputs);
            const minW = Math.max(180, (maxPorts + 1) * 45);
            if (node.size && node.size[0] < minW) {
                node.size[0] = minW;
            }
        }
    }

    setFlowMode(mode, triggerAutoLayout = true) {
        const validModes = ["lr", "rl", "tb", "bt"];
        if (!validModes.includes(mode)) mode = "lr";

        this.flowMode = mode;
        if (this.graph) {
            this.graph.flowMode = mode;
            if (this.graph._nodes) {
                this.graph._nodes.forEach(node => {
                    this.applyNodeSlotDirections(node, node.flowMode || mode);
                });
            }
        }

        if (triggerAutoLayout) {
            this.autoLayout(mode);
        }

        this.updateFlowToolbarUI(mode);

        if (this.selectedNode) {
            this.updateInspector(this.selectedNode);
        }

        if (this.canvas) {
            this.canvas.setDirty(true, true);
            if (typeof this.canvas.draw === "function") {
                this.canvas.draw(true, true);
            }
        }

        const flowLabels = {
            lr: "Left → Right",
            rl: "Right ← Left",
            tb: "Top ↓ Bottom",
            bt: "Bottom ↑ Top"
        };
        this.toast(`Graph flow: ${flowLabels[mode] || mode}`, "info");
    }

    setNodeOrientation(nodeId, orientation) {
        if (!this.graph) return;
        const node = typeof nodeId === "object" ? nodeId : this.graph.getNodeById(nodeId);
        if (!node) return;

        if (orientation === null || orientation === "default" || orientation === "inherit") {
            delete node.flowMode;
        } else {
            node.flowMode = orientation;
        }

        this.applyNodeSlotDirections(node, node.flowMode || this.flowMode || "lr");

        if (this.canvas) {
            this.canvas.setDirty(true, true);
            if (typeof this.canvas.draw === "function") {
                this.canvas.draw(true, true);
            }
        }

        this.updateInspector(node);

        const currentActive = node.flowMode || this.flowMode || "lr";
        const flowLabels = { lr: "L→R", rl: "R←L", tb: "T↓B", bt: "B↑T" };
        const label = node.flowMode
            ? `${flowLabels[node.flowMode] || node.flowMode}`
            : `Graph Default (${flowLabels[this.flowMode] || this.flowMode})`;
        this.toast(`${node.title || "Layer"} ports: ${label}`, "info");
    }

    cycleNodeOrientation(nodeId) {
        if (!this.graph) return;
        const node = typeof nodeId === "object" ? nodeId : this.graph.getNodeById(nodeId);
        if (!node) return;

        const modes = ["lr", "rl", "tb", "bt"];
        const current = node.flowMode || this.flowMode || "lr";
        const nextIdx = (modes.indexOf(current) + 1) % modes.length;
        this.setNodeOrientation(node, modes[nextIdx]);
    }

    toggleSnap() {
        this.snapToGrid = !this.snapToGrid;
        if (this.canvas) {
            this.canvas.snap_to_grid = this.snapToGrid;
            this.canvas.align_to_grid = this.snapToGrid;
        }
        this.updateSnapToolbarUI();
        this.toast(`Snap to grid: ${this.snapToGrid ? "Enabled (20px)" : "Disabled (Free)"}`, "info");
    }

    updateFlowToolbarUI(mode) {
        const current = mode || this.flowMode || "lr";
        ["lr", "rl", "tb", "bt"].forEach(m => {
            const btn = document.getElementById(`flow-btn-${m}`);
            if (btn) {
                btn.classList.toggle("is-active", m === current);
                btn.setAttribute("aria-pressed", m === current ? "true" : "false");
            }
        });
    }

    updateSnapToolbarUI() {
        const btn = document.getElementById("toolbar-snap-btn");
        if (btn) {
            btn.classList.toggle("is-active", Boolean(this.snapToGrid));
            btn.setAttribute("aria-pressed", this.snapToGrid ? "true" : "false");
            const span = btn.querySelector("span");
            if (span) {
                span.textContent = this.snapToGrid ? "Snap: On" : "Snap: Off";
            }
        }
    }

    setupDefaultGraph() {
        this.flowMode = "lr";
        if (this.graph) this.graph.flowMode = "lr";

        // Create an example deep learning pipeline: Input -> Conv1D -> LSTM -> Dense
        const nodeInput = LiteGraph.createNode("keras/input");
        nodeInput.pos = [100, 180];
        nodeInput.properties.shape = "512, 1";
        this.graph.add(nodeInput);

        const nodeConv = LiteGraph.createNode("keras/conv1d");
        nodeConv.pos = [340, 180];
        nodeConv.properties.filters = 32;
        nodeConv.properties.kernel_size = 5;
        this.graph.add(nodeConv);

        const nodeLSTM = LiteGraph.createNode("keras/lstm");
        nodeLSTM.pos = [580, 180];
        nodeLSTM.properties.units = 64;
        nodeLSTM.properties.return_sequences = false;
        this.graph.add(nodeLSTM);

        const nodeDense = LiteGraph.createNode("keras/dense");
        nodeDense.pos = [820, 180];
        nodeDense.properties.units = 6;
        nodeDense.properties.activation = "softmax";
        this.graph.add(nodeDense);

        // Connect
        nodeInput.connect(0, nodeConv, 0);
        nodeConv.connect(0, nodeLSTM, 0);
        nodeLSTM.connect(0, nodeDense, 0);

        if (this.graph && this.graph._nodes) {
            this.graph._nodes.forEach(n => this.applyNodeSlotDirections(n, "lr"));
        }
    }

    setupEventHandlers() {
        this.canvas.onNodeSelected = (node) => {
            this.selectedNode = node;
            this.updateInspector(node);
        };

        this.canvas.onNodeDeselected = () => {
            this.selectedNode = null;
            this.clearInspector();
        };

        // Window resize
        window.addEventListener("resize", () => {
            const canvasEl = document.getElementById(this.canvasId);
            if (canvasEl && canvasEl.parentElement) {
                this.canvas.resize(canvasEl.parentElement.clientWidth, canvasEl.parentElement.clientHeight);
                this.canvas.draw(true, true);
            }
        });

        // Add Graph Flow & Snap Options to Canvas Right-Click Context Menu
        const origGetMenuOptions = this.canvas.getCanvasMenuOptions;
        this.canvas.getCanvasMenuOptions = () => {
            const opts = origGetMenuOptions ? origGetMenuOptions.call(this.canvas) : [];
            const flowSubmenu = {
                content: "Graph Flow Layout",
                has_submenu: true,
                submenu: {
                    options: [
                        { content: "Left to Right (L→R)", callback: () => this.setFlowMode("lr") },
                        { content: "Right to Left (R←L)", callback: () => this.setFlowMode("rl") },
                        { content: "Top to Bottom (T↓B)", callback: () => this.setFlowMode("tb") },
                        { content: "Bottom to Top (B↑T)", callback: () => this.setFlowMode("bt") }
                    ]
                }
            };
            const snapItem = {
                content: this.snapToGrid ? "Disable Snap to Grid" : "Enable Snap to Grid (20px)",
                callback: () => this.toggleSnap()
            };
            return [flowSubmenu, snapItem, null, ...(opts || [])];
        };

        // Add Port Orientation and Merge Port Management to Node Right-Click Context Menu
        const origGetNodeMenuOptions = this.canvas.getNodeMenuOptions;
        this.canvas.getNodeMenuOptions = (node) => {
            const opts = origGetNodeMenuOptions ? origGetNodeMenuOptions.call(this.canvas, node) : [];
            const flowSubmenu = {
                content: "Port Orientation",
                has_submenu: true,
                submenu: {
                    options: [
                        { content: "Left to Right (→ LR)", callback: () => this.setNodeOrientation(node.id, "lr") },
                        { content: "Right to Left (← RL)", callback: () => this.setNodeOrientation(node.id, "rl") },
                        { content: "Top to Bottom (↓ TB)", callback: () => this.setNodeOrientation(node.id, "tb") },
                        { content: "Bottom to Top (↑ BT)", callback: () => this.setNodeOrientation(node.id, "bt") },
                        null,
                        { content: "Inherit Graph Default", callback: () => this.setNodeOrientation(node.id, null) }
                    ]
                }
            };
            const customMenu = [flowSubmenu];
            const isMerge = this.isMergeNodeType(node.type);
            if (isMerge) {
                customMenu.push(null);
                customMenu.push({
                    content: "Add Input Port (+)",
                    callback: () => this.addMergeInputPort(node)
                });
                if (node.inputs && node.inputs.length > 2) {
                    customMenu.push({
                        content: "Remove Input Port (-)",
                        callback: () => this.removeMergeInputPort(node)
                    });
                }
            }
            return [...customMenu, null, ...(opts || [])];
        };
    }

    updateInspector(node) {
        const body = document.getElementById("nn-inspector-body");
        if (!body) return;

        const currentCustomName = (node.properties && node.properties.custom_name) !== undefined ? node.properties.custom_name : (node.title || "");

        const sml = (typeof window !== "undefined" && window.SignalML) || (typeof SignalML !== "undefined" ? SignalML : null);
        const escapeHtml = (sml && typeof sml.escapeHtml === "function") ? sml.escapeHtml.bind(sml) : (s => (s == null ? "" : String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;")));
        const safeCustomName = escapeHtml(currentCustomName);
        const iconFn = (sml && typeof sml.icon === "function") ? sml.icon.bind(sml) : (() => "");

        const nodeType = (node.type || "").toLowerCase();
        const isInputNode = nodeType === "keras/input" || nodeType === "input" || nodeType === "keras/inputlayer" || nodeType.endsWith("input");
        const isOutputNode = nodeType === "keras/output" || nodeType === "output" || nodeType === "keras/modeloutput" || nodeType.endsWith("output");
        const isMergeNode = this.isMergeNodeType(node.type);

        let shapeBadgeHtml = "";
        if (node._inferredShape !== undefined || node._paramCount !== undefined) {
            const shapeStr = Array.isArray(node._inferredShape)
                ? "(" + node._inferredShape.map(d => (d === null || d === -1) ? "?" : d).join(", ") + ")"
                : (node._inferredShape !== undefined ? JSON.stringify(node._inferredShape) : "N/A");
            const paramStr = node._paramCount !== undefined ? Number(node._paramCount).toLocaleString() : "0";
            shapeBadgeHtml = `
                <div class="tile mb-3">
                    <div class="row text-micro text-success mb-2">${iconFn("layers", "icon-xs")} <span>Output shape &amp; parameters</span></div>
                    <div class="row-between text-sm mb-1">
                        <span class="text-muted">Output Shape:</span>
                        <span class="shape-badge">${shapeStr}</span>
                    </div>
                    <div class="row-between text-sm">
                        <span class="text-muted">Parameters:</span>
                        <span class="badge badge-mono badge-success">${paramStr}</span>
                    </div>
                </div>
            `;
        }

        const currentFlow = node.flowMode || this.flowMode || "lr";
        const flowLabels = { lr: "L→R", rl: "R←L", tb: "T↓B", bt: "B↑T" };
        const nodeFlowBadge = node.flowMode
            ? `${flowLabels[node.flowMode] || node.flowMode}`
            : `Graph (${flowLabels[this.flowMode] || this.flowMode})`;

        const orientationTileHtml = `
            <div class="tile mb-3">
                <div class="row-between mb-2">
                    <span class="text-xs text-muted fw-600 uppercase">Port Orientation</span>
                    <span class="badge badge-mono text-xs" id="inspector-node-flow-badge">${nodeFlowBadge}</span>
                </div>
                <div class="btn-group w-full mb-2">
                    <button type="button" class="btn btn-secondary btn-xs flex-1 ${currentFlow === 'lr' ? 'btn-primary' : ''}" data-flow-action="set" data-flow="lr" data-node-id="${node.id}" title="Left to Right (Inputs Left, Outputs Right)">&rarr; LR</button>
                    <button type="button" class="btn btn-secondary btn-xs flex-1 ${currentFlow === 'rl' ? 'btn-primary' : ''}" data-flow-action="set" data-flow="rl" data-node-id="${node.id}" title="Right to Left (Inputs Right, Outputs Left)">&larr; RL</button>
                    <button type="button" class="btn btn-secondary btn-xs flex-1 ${currentFlow === 'tb' ? 'btn-primary' : ''}" data-flow-action="set" data-flow="tb" data-node-id="${node.id}" title="Top to Bottom (Inputs Top, Outputs Bottom)">&darr; TB</button>
                    <button type="button" class="btn btn-secondary btn-xs flex-1 ${currentFlow === 'bt' ? 'btn-primary' : ''}" data-flow-action="set" data-flow="bt" data-node-id="${node.id}" title="Bottom to Top (Inputs Bottom, Outputs Top)">&uarr; BT</button>
                </div>
                <div class="row-between">
                    <button type="button" class="btn btn-ghost btn-xs text-muted" data-flow-action="cycle" data-node-id="${node.id}" title="Cycle orientation">
                        ${iconFn('rotate-cw', 'icon-xs')} <span>Cycle flow</span>
                    </button>
                    <button type="button" class="btn btn-ghost btn-xs text-muted" data-flow-action="reset" data-node-id="${node.id}" title="Inherit graph default flow">Reset default</button>
                </div>
            </div>
        `;

        // 1. Rich Input Node Card
        let richCardHtml = "";
        if (isInputNode) {
            const curSource = node.properties.input_source || "signal_1d";
            const curChannels = (node.properties.channels || "raw").split(",").map(c => c.trim()).filter(Boolean);
            const shapeStr = String(node.properties.shape || "512, 1");
            const shapeParts = shapeStr.split(",").map(p => p.trim()).filter(Boolean);
            const curSeqLen = parseInt(shapeParts[0], 10) || 512;
            const rawChannels = Math.max(1, parseInt((this.datasetContext && this.datasetContext.raw_channels) || 1, 10) || 1);
            const expandedCh = this.computeExpandedChannelCount(curChannels, rawChannels);
            const curChCount = parseInt(shapeParts[1], 10) || expandedCh || 1;
            const hasRegionMask = curChannels.includes("region_mask") || curSource === "region_mask";

            const availSigCh = (this.datasetContext && Array.isArray(this.datasetContext.available_signal_channels))
                ? this.datasetContext.available_signal_channels
                : [];
            const datasetChannelDefs = availSigCh.filter(c => c.kind === "dataset_all" || c.kind === "dataset");

            const channelDefs = [
                { id: "raw", name: "Raw Signal x(t)", tag: "Primary" },
                { id: "derivative_1", name: "1st Derivative dx/dt", tag: "1st deriv" },
                { id: "derivative_2", name: "2nd Derivative d2x/dt2", tag: "2nd deriv" },
                { id: "region_mask", name: "Regional Labels / Mask", tag: "Event mask" },
                { id: "envelope_rms", name: "RMS Envelope", tag: "RMS env" },
                { id: "rolling_mean", name: "Rolling Mean", tag: "Moving avg" },
                { id: "fft_magnitude", name: "FFT Magnitude", tag: "Spectrum" }
            ];

            let datasetChannelsHtml = "";
            if (rawChannels > 1) {
                const dsItems = datasetChannelDefs.length > 0
                    ? datasetChannelDefs
                    : [
                        { id: "raw_all", label: `All Dataset Channels (${rawChannels} ch)`, kind: "dataset_all" },
                        ...Array.from({ length: rawChannels }, (_, i) => {
                            const names = (this.datasetContext && Array.isArray(this.datasetContext.channel_names)) ? this.datasetContext.channel_names : [];
                            const cname = names[i] || `ch_${i}`;
                            return { id: `ch:${i}`, label: `Channel ${i}: ${cname}`, kind: "dataset" };
                        })
                    ];
                const dsChipsHtml = dsItems.map(c => {
                    const isChecked = curChannels.includes(c.id);
                    const tag = c.kind === "dataset_all" ? `${rawChannels} ch` : "Raw ch";
                    return `
                        <label class="channel-chip-label ${isChecked ? 'is-active' : ''}">
                            <input type="checkbox" class="channel-chk" value="${escapeHtml(c.id)}" ${isChecked ? 'checked' : ''}>
                            <span class="channel-chip-name">${escapeHtml(c.label || c.id)}</span>
                            <span class="channel-chip-tag mono">${escapeHtml(tag)}</span>
                        </label>
                    `;
                }).join("");
                datasetChannelsHtml = `
                    <div class="mb-2">
                        <div class="text-xs fw-600 text-primary mb-1">Dataset Channels (${rawChannels} available)</div>
                        <div class="channel-chips-grid">
                            ${dsChipsHtml}
                        </div>
                    </div>
                `;
            }

            const channelChipsHtml = channelDefs.map(c => {
                const isChecked = curChannels.includes(c.id);
                return `
                    <label class="channel-chip-label ${isChecked ? 'is-active' : ''}">
                        <input type="checkbox" class="channel-chk" value="${c.id}" ${isChecked ? 'checked' : ''}>
                        <span class="channel-chip-name">${escapeHtml(c.name)}</span>
                        <span class="channel-chip-tag">${escapeHtml(c.tag)}</span>
                    </label>
                `;
            }).join("");

            let columnsSelectorHtml = "";
            const availCols = (this.datasetContext && this.datasetContext.columns) || [];
            const selectedCols = (node.properties.selected_columns || "").split(",").map(c => c.trim()).filter(Boolean);
            if (availCols.length > 0) {
                const chipsHtml = availCols.map(col => {
                    const isSel = selectedCols.includes(col);
                    return `<span class="col-chip ${isSel ? 'is-active' : ''}" data-col="${escapeHtml(col)}">${escapeHtml(col)}</span>`;
                }).join("");
                columnsSelectorHtml = `
                    <div class="form-group mb-2">
                        <div class="row-between mb-1">
                            <label class="form-label m-0">Dataset columns (${selectedCols.length} selected)</label>
                            <button type="button" class="btn btn-ghost btn-xs text-muted" id="btn-select-all-cols">Select all</button>
                        </div>
                        <div class="col-chips-wrap" id="col-chips-container">${chipsHtml}</div>
                    </div>
                `;
            } else {
                columnsSelectorHtml = `
                    <div class="form-group mb-2">
                        <label class="form-label">Selected columns / features (comma-separated)</label>
                        <input type="text" id="inspector-input-cols-text" class="form-control mono" value="${escapeHtml(node.properties.selected_columns || '')}" placeholder="e.g. col_1, col_2, col_3">
                    </div>
                `;
            }

            richCardHtml = `
                <div class="io-config-card mb-3">
                    <div class="io-card-header">
                        <div class="io-card-title">${iconFn('database', 'icon-xs')} <span>Input Data &amp; Channel Selector</span></div>
                        <span class="io-card-badge" id="inspector-badge-shape">${escapeHtml(node.properties.shape || '512, 1')}</span>
                    </div>

                    <div class="form-group mb-2">
                        <label class="form-label">Source dataset (dataset_id)</label>
                        <select id="inspector-input-dataset" class="form-control" title="Select a dataset in this project specifically for this Input node">
                            <option value="">Use Training / Active Dataset (Default)</option>
                            ${(this.projectDatasets || []).map(d => `<option value="${d.id}" ${node.properties.dataset_id === d.id ? 'selected' : ''}>${escapeHtml(d.name)} (${d.col_count || 0} cols)</option>`).join('')}
                        </select>
                    </div>

                    <div class="form-group mb-2">
                        <label class="form-label">Data source (input_source)</label>
                        <select id="inspector-input-source" class="form-control">
                            <option value="signal_1d" ${curSource === 'signal_1d' ? 'selected' : ''}>1D Signal / Multi-Channel (Conv1D / RNN)</option>
                            <option value="region_mask" ${curSource === 'region_mask' ? 'selected' : ''}>Regional Labels / Event Mask (Bölgesel Etiket)</option>
                            <option value="tabular" ${curSource === 'tabular' ? 'selected' : ''}>Tabular / Metadata Features (2D)</option>
                            <option value="columns" ${curSource === 'columns' ? 'selected' : ''}>Specific Dataset Columns</option>
                        </select>
                    </div>

                    ${(curSource === 'signal_1d' || curSource === 'region_mask') ? `
                        <div class="form-group mb-2">
                            <label class="form-label mb-1">Multi-Channel Feature Channels (<span class="mono">${expandedCh}</span> active)</label>
                            <div class="channel-presets-bar">
                                ${rawChannels > 1 ? `<button type="button" class="btn btn-secondary btn-xs channel-preset-btn" data-preset="raw_all">All (${rawChannels}ch)</button>` : ''}
                                <button type="button" class="btn btn-secondary btn-xs channel-preset-btn" data-preset="raw">Raw (1ch)</button>
                                <button type="button" class="btn btn-secondary btn-xs channel-preset-btn" data-preset="raw,derivative_1,derivative_2">Raw + d1/d2 (3ch)</button>
                                <button type="button" class="btn btn-secondary btn-xs channel-preset-btn" data-preset="raw,region_mask">Raw + Mask (2ch)</button>
                                <button type="button" class="btn btn-secondary btn-xs channel-preset-btn" data-preset="raw,derivative_1,derivative_2,region_mask,envelope_rms">Full (5ch)</button>
                            </div>
                            ${datasetChannelsHtml}
                            <div class="text-xs fw-600 text-secondary mb-1">Derived Feature Channels (Optional)</div>
                            <div class="channel-chips-grid mb-2">
                                ${channelChipsHtml}
                            </div>
                        </div>

                        <div class="form-row mb-2">
                            <div class="form-group m-0 flex-1">
                                <label class="form-label">Sequence length</label>
                                <input type="number" id="inspector-input-seqlen" class="form-control mono" value="${curSeqLen}" min="16" step="16">
                            </div>
                            <div class="form-group m-0 flex-1">
                                <label class="form-label">Channels</label>
                                <input type="number" id="inspector-input-channels" class="form-control mono" value="${curChCount}" min="1" step="1">
                            </div>
                        </div>
                        <div class="form-group mb-2" id="inspector-thresh-group" ${hasRegionMask ? '' : 'hidden'}>
                            <label class="form-label">Region threshold (&sigma;)</label>
                            <input type="number" id="inspector-input-thresh" class="form-control mono" value="${node.properties.region_threshold !== undefined ? node.properties.region_threshold : 2.0}" step="0.1" min="0.1">
                        </div>

                        <div class="form-group mb-2">
                            <label class="check">
                                <input type="checkbox" id="inspector-input-norm" ${node.properties.normalize_channels ? 'checked' : ''}>
                                <span>Normalize channels (Z-Score)</span>
                            </label>
                        </div>
                    ` : ''}

                    ${(curSource === 'tabular' || curSource === 'columns' || (this.datasetContext && this.datasetContext.columns && this.datasetContext.columns.length > 0)) ? columnsSelectorHtml : ''}

                    ${this.datasetContext ? `
                        <button type="button" class="btn btn-secondary btn-xs w-full mt-2" id="inspector-sync-dataset-btn">
                            ${iconFn('sparkles', 'icon-xs')} <span>Sync shape with dataset (${escapeHtml(this.datasetContext.name || 'Context')})</span>
                        </button>
                    ` : ''}
                </div>
            `;
        }
        // 2. Rich Output Node Card
        else if (isOutputNode) {
            const curTarget = node.properties.target_source || "auto";
            const curActivation = node.properties.activation || "linear";
            const curLoss = node.properties.loss || "auto";
            const curLossWeight = node.properties.loss_weight !== undefined ? node.properties.loss_weight : 1.0;

            richCardHtml = `
                <div class="io-config-card mb-3">
                    <div class="io-card-header">
                        <div class="io-card-title">${iconFn('target', 'icon-xs')} <span>Output Target &amp; Task Configuration</span></div>
                        <span class="io-card-badge">${escapeHtml(curLoss)}</span>
                    </div>

                    <div class="form-group mb-2">
                        <label class="form-label">Target dataset (dataset_id)</label>
                        <select id="inspector-output-dataset" class="form-control" title="Select a target dataset in this project specifically for this Output node">
                            <option value="">Use Training Dataset Target (Default)</option>
                            ${(this.projectDatasets || []).map(d => `<option value="${d.id}" ${node.properties.dataset_id === d.id ? 'selected' : ''}>${escapeHtml(d.name)} (${d.col_count || 0} cols)</option>`).join('')}
                        </select>
                    </div>

                    <div class="form-group mb-2">
                        <label class="form-label">Target data (target_source)</label>
                        <select id="inspector-output-target" class="form-control">
                            <option value="auto" ${curTarget === 'auto' ? 'selected' : ''}>Auto-Detect from Architecture</option>
                            <option value="reconstruction" ${curTarget === 'reconstruction' ? 'selected' : ''}>Signal Reconstruction (Autoencoder)</option>
                            <option value="region_labels" ${curTarget === 'region_labels' ? 'selected' : ''}>Regional Labels / 1D Segmentation (Bölgesel Etiketler)</option>
                            <option value="label_class" ${curTarget === 'label_class' ? 'selected' : ''}>Class Label (Whole-Signal Classification y)</option>
                            <option value="regression" ${curTarget === 'regression' ? 'selected' : ''}>Continuous Value (Regression y)</option>
                            <option value="clustering" ${curTarget === 'clustering' ? 'selected' : ''}>Cluster Distribution (IDEC P)</option>
                        </select>
                    </div>

                    <div class="form-row mb-2">
                        <div class="form-group m-0 flex-1">
                            <label class="form-label">Activation</label>
                            <select id="inspector-output-activation" class="form-control">
                                ${['linear', 'sigmoid', 'softmax', 'tanh', 'relu'].map(a => `<option value="${a}" ${curActivation === a ? 'selected' : ''}>${a}</option>`).join('')}
                            </select>
                        </div>
                        <div class="form-group m-0 flex-1">
                            <label class="form-label">Loss function</label>
                            <select id="inspector-output-loss" class="form-control">
                                ${['auto', 'mse', 'mae', 'huber', 'binary_crossentropy', 'sparse_categorical_crossentropy', 'categorical_crossentropy', 'kld'].map(l => `<option value="${l}" ${curLoss === l ? 'selected' : ''}>${l}</option>`).join('')}
                            </select>
                        </div>
                    </div>

                    <div class="form-group mb-2">
                        <label class="form-label">Loss weight</label>
                        <input type="number" id="inspector-output-loss-weight" class="form-control mono" value="${curLossWeight}" step="0.1" min="0">
                    </div>

                    ${curTarget === 'reconstruction' ? `
                        <div class="form-group m-0">
                            <label class="form-label">Target channels</label>
                            <select id="inspector-output-target-channels" class="form-control">
                                <option value="all" ${(node.properties.target_channels || 'all') === 'all' ? 'selected' : ''}>All Input Channels</option>
                                <option value="raw" ${node.properties.target_channels === 'raw' ? 'selected' : ''}>Raw Signal x(t) Only</option>
                                <option value="derivative_1" ${node.properties.target_channels === 'derivative_1' ? 'selected' : ''}>1st Derivative Only</option>
                                <option value="derivative_2" ${node.properties.target_channels === 'derivative_2' ? 'selected' : ''}>2nd Derivative Only</option>
                            </select>
                        </div>
                    ` : ''}

                    ${(curTarget === 'regression' || curTarget === 'label_class') ? `
                        <div class="form-group m-0">
                            <label class="form-label">Target column</label>
                            <input type="text" id="inspector-output-target-col" class="form-control mono" value="${escapeHtml(node.properties.target_column || '')}" placeholder="e.g. y or target_col">
                        </div>
                    ` : ''}
                </div>
            `;
        }
        // 3. Rich Merge / Concatenate Multi-Port Card
        else if (isMergeNode) {
            const inputCount = (node.inputs || []).length;
            const inputNames = (node.inputs || []).map(i => i.name).join(", ");
            richCardHtml = `
                <div class="io-config-card mb-3">
                    <div class="io-card-header">
                        <div class="io-card-title">${iconFn('git-merge', 'icon-xs')} <span>Merge Inputs Management</span></div>
                        <span class="io-card-badge">${inputCount} Ports</span>
                    </div>
                    <div class="text-xs text-muted mb-2">
                        Inputs: <span class="mono">${escapeHtml(inputNames)}</span>
                    </div>
                    <div class="merge-ports-bar">
                        <button type="button" class="btn btn-secondary btn-xs flex-1" id="inspector-add-merge-port-btn">
                            ${iconFn('plus', 'icon-xs')} <span>Add Input Port</span>
                        </button>
                        <button type="button" class="btn btn-secondary btn-xs flex-1" id="inspector-remove-merge-port-btn" ${inputCount > 2 ? '' : 'disabled'}>
                            ${iconFn('minus', 'icon-xs')} <span>Remove Port</span>
                        </button>
                    </div>
                </div>
            `;
        }

        let html = `
            <div class="mb-3">
                <div class="text-subhead">${node.title}</div>
                <div class="text-xs text-muted mono">Type: ${node.type} | ID: ${node.id}</div>
            </div>
            <div class="form-group tile mb-3">
                <label class="form-label">Layer name</label>
                <input class="form-control mono" id="inspector-custom-name" type="text" value="${safeCustomName}" placeholder="e.g. encoder_bottleneck">
            </div>
            ${orientationTileHtml}
            ${shapeBadgeHtml}
            ${richCardHtml}
            <hr class="divider mb-3">
        `;

        // Render generic parameters (filtering out those already rendered in rich cards)
        const skipInputProps = ["input_source", "channels", "normalize_channels", "region_threshold", "selected_columns", "dataset_id", "dataset_name", "shape", "custom_name"];
        const skipOutputProps = ["activation", "target_source", "loss", "loss_weight", "target_channels", "target_column", "dataset_id", "dataset_name", "custom_name"];

        if (node.properties && Object.keys(node.properties).length > 0) {
            let renderedPropsCount = 0;
            let propsHtml = `<div class="section-title">Parameters</div>`;
            for (let [k, v] of Object.entries(node.properties)) {
                if (k === "custom_name") continue;
                if (isInputNode && skipInputProps.includes(k)) continue;
                if (isOutputNode && skipOutputProps.includes(k)) continue;

                renderedPropsCount++;
                if (k === "code") {
                    const safeCode = escapeHtml(v || "");
                    propsHtml += `
                        <div class="form-group">
                            <div class="row-between mb-1">
                                <label class="form-label m-0">Layer code</label>
                                <button class="btn btn-secondary btn-xs" onclick="openCustomLayerModal()">Open Studio</button>
                            </div>
                            <textarea class="form-control prop-input mono text-xs" data-prop="code" rows="5">${safeCode}</textarea>
                        </div>
                    `;
                } else if (typeof v === "boolean") {
                    propsHtml += `
                        <div class="form-group">
                            <label class="form-label">${k}</label>
                            <select class="form-control prop-input-bool" data-prop="${k}">
                                <option value="true" ${v === true ? "selected" : ""}>true</option>
                                <option value="false" ${v === false ? "selected" : ""}>false</option>
                            </select>
                        </div>
                    `;
                } else {
                    const isNum = typeof v === "number";
                    propsHtml += `
                        <div class="form-group">
                            <label class="form-label">${k}</label>
                            <input class="form-control prop-input" data-prop="${k}" type="${isNum ? 'number' : 'text'}" ${isNum ? 'step="any"' : ''} value="${v !== undefined && v !== null ? v : ''}">
                        </div>
                    `;
                }
            }
            if (renderedPropsCount > 0) {
                html += propsHtml;
            }
        }

        body.innerHTML = html;

        // Bind custom name input event
        const nameInput = document.getElementById("inspector-custom-name");
        if (nameInput) {
            nameInput.addEventListener("input", (e) => {
                const val = e.target.value;
                node.properties.custom_name = val.trim();
                node.title = val.trim() || node.type;
                if (this.canvas) {
                    this.canvas.setDirty(true, true);
                }
            });
        }

        // Bind node port orientation action events
        body.querySelectorAll("[data-flow-action]").forEach(btn => {
            btn.addEventListener("click", () => {
                const action = btn.dataset.flowAction;
                const targetId = Number(btn.dataset.nodeId);
                if (action === "set") {
                    this.setNodeOrientation(targetId, btn.dataset.flow);
                } else if (action === "cycle") {
                    this.cycleNodeOrientation(targetId);
                } else if (action === "reset") {
                    this.setNodeOrientation(targetId, null);
                }
            });
        });

        // Bind Input Card Events
        if (isInputNode) {
            const inputDsSel = document.getElementById("inspector-input-dataset");
            if (inputDsSel) {
                inputDsSel.addEventListener("change", async (e) => {
                    const dsId = e.target.value;
                    node.properties.dataset_id = dsId;
                    const ds = (this.projectDatasets || []).find(d => d.id === dsId);
                    node.properties.dataset_name = ds ? ds.name : "";
                    if (dsId) {
                        try {
                            const res = await fetch(`/api/data/${dsId}/io_schema`);
                            if (res.ok) {
                                const sml = (typeof window !== "undefined" && window.SignalML) || (typeof SignalML !== "undefined" ? SignalML : null);
                                const schema = sml && typeof sml.safeJson === "function" ? await sml.safeJson(res) : await res.json();
                                this.datasetContext = schema;
                                const schemaRawCh = Math.max(1, parseInt(schema.raw_channels || 1, 10) || 1);
                                const sigLen = parseInt(schema.seq_len || 0, 10) || (ds && ds.col_count ? (ds.label_col && ds.col_count > 1 ? ds.col_count - 1 : ds.col_count) : 512);
                                const curChs = (node.properties.channels || "raw").split(",").map(c => c.trim()).filter(Boolean);
                                const nextChs = (schemaRawCh > 1 && (curChs.length === 0 || (curChs.length === 1 && curChs[0] === "raw")))
                                    ? ["raw_all"]
                                    : (curChs.length > 0 ? curChs : ["raw"]);
                                node.properties.channels = nextChs.join(",");
                                const chCount = this.computeExpandedChannelCount(nextChs, schemaRawCh);
                                node.properties.shape = `${sigLen}, ${chCount}`;
                            } else if (ds && ds.col_count) {
                                let sigLen = ds.col_count;
                                if (ds.label_col && sigLen > 1) sigLen -= 1;
                                const curChs = (node.properties.channels || "raw").split(",").filter(Boolean);
                                node.properties.shape = `${sigLen}, ${this.computeExpandedChannelCount(curChs, 1)}`;
                            }
                        } catch (_) {
                            if (ds && ds.col_count) {
                                let sigLen = ds.col_count;
                                if (ds.label_col && sigLen > 1) sigLen -= 1;
                                const curChs = (node.properties.channels || "raw").split(",").filter(Boolean);
                                node.properties.shape = `${sigLen}, ${this.computeExpandedChannelCount(curChs, 1)}`;
                            }
                        }
                    }
                    if (this.canvas) this.canvas.setDirty(true, true);
                    this.updateInspector(node);
                    this.validateGraph();
                });
            }

            const inputSrcSel = document.getElementById("inspector-input-source");
            if (inputSrcSel) {
                inputSrcSel.addEventListener("change", (e) => {
                    node.properties.input_source = e.target.value;
                    if (node.properties.input_source === "tabular" || node.properties.input_source === "columns") {
                        const selected = (node.properties.selected_columns || "").split(",").filter(Boolean);
                        node.properties.shape = String(selected.length || 16);
                    } else {
                        const channels = (node.properties.channels || "raw").split(",").filter(Boolean);
                        const seqLen = parseInt((node.properties.shape || "512").split(",")[0], 10) || 512;
                        const chCount = this.computeExpandedChannelCount(channels, rawChannels);
                        node.properties.shape = `${seqLen}, ${chCount}`;
                    }
                    if (this.canvas) this.canvas.setDirty(true, true);
                    this.updateInspector(node);
                    this.validateGraph();
                });
            }

            // Presets
            body.querySelectorAll(".channel-preset-btn").forEach(btn => {
                btn.addEventListener("click", () => {
                    const preset = btn.dataset.preset;
                    node.properties.channels = preset;
                    const channels = preset.split(",").filter(Boolean);
                    const seqLen = parseInt((node.properties.shape || "512").split(",")[0], 10) || 512;
                    const chCount = this.computeExpandedChannelCount(channels, rawChannels);
                    node.properties.shape = `${seqLen}, ${chCount}`;
                    if (this.canvas) this.canvas.setDirty(true, true);
                    this.updateInspector(node);
                    this.validateGraph();
                });
            });

            // Channel checkboxes
            body.querySelectorAll(".channel-chk").forEach(chk => {
                chk.addEventListener("change", () => {
                    const checked = [];
                    body.querySelectorAll(".channel-chk:checked").forEach(c => checked.push(c.value));
                    const finalChannels = checked.length > 0 ? checked : ["raw"];
                    node.properties.channels = finalChannels.join(",");
                    const seqLen = parseInt((node.properties.shape || "512").split(",")[0], 10) || 512;
                    const chCount = this.computeExpandedChannelCount(finalChannels, rawChannels);
                    node.properties.shape = `${seqLen}, ${chCount}`;
                    if (this.canvas) this.canvas.setDirty(true, true);
                    this.updateInspector(node);
                    this.validateGraph();
                });
            });

            // Manual Channels numeric input
            const chInput = document.getElementById("inspector-input-channels");
            if (chInput) {
                chInput.addEventListener("input", (e) => {
                    const newCh = Math.max(1, parseInt(e.target.value, 10) || 1);
                    const seqLen = parseInt((node.properties.shape || "512").split(",")[0], 10) || 512;
                    node.properties.shape = `${seqLen}, ${newCh}`;
                    if (this.canvas) this.canvas.setDirty(true, true);
                    const badge = document.getElementById("inspector-badge-shape");
                    if (badge) badge.textContent = node.properties.shape;
                    this.validateGraph();
                });
            }

            // Sequence Length input
            const seqInput = document.getElementById("inspector-input-seqlen");
            if (seqInput) {
                seqInput.addEventListener("input", (e) => {
                    const newSeq = parseInt(e.target.value, 10) || 512;
                    const parts = (node.properties.shape || "512, 1").split(",").map(p => p.trim());
                    if (parts.length >= 2) {
                        node.properties.shape = `${newSeq}, ${parts.slice(1).join(", ")}`;
                    } else {
                        node.properties.shape = `${newSeq}, 1`;
                    }
                    if (this.canvas) this.canvas.setDirty(true, true);
                    const badge = document.getElementById("inspector-badge-shape");
                    if (badge) badge.textContent = node.properties.shape;
                    this.validateGraph();
                });
            }

            // Normalize checkbox
            const normChk = document.getElementById("inspector-input-norm");
            if (normChk) {
                normChk.addEventListener("change", (e) => {
                    node.properties.normalize_channels = e.target.checked;
                    if (this.canvas) this.canvas.setDirty(true, true);
                });
            }

            // Threshold input
            const threshInput = document.getElementById("inspector-input-thresh");
            if (threshInput) {
                threshInput.addEventListener("input", (e) => {
                    node.properties.region_threshold = parseFloat(e.target.value) || 2.0;
                    if (this.canvas) this.canvas.setDirty(true, true);
                });
            }

            // Sync with dataset context button
            const syncBtn = document.getElementById("inspector-sync-dataset-btn");
            if (syncBtn) {
                syncBtn.addEventListener("click", () => {
                    this.syncGraphWithDatasetContext();
                });
            }

            // Column chips
            body.querySelectorAll(".col-chip").forEach(chip => {
                chip.addEventListener("click", () => {
                    const col = chip.dataset.col;
                    let selected = (node.properties.selected_columns || "").split(",").map(c => c.trim()).filter(Boolean);
                    if (selected.includes(col)) {
                        selected = selected.filter(c => c !== col);
                    } else {
                        selected.push(col);
                    }
                    node.properties.selected_columns = selected.join(",");
                    if (node.properties.input_source === "tabular" || node.properties.input_source === "columns") {
                        node.properties.shape = String(selected.length || 1);
                    }
                    if (this.canvas) this.canvas.setDirty(true, true);
                    this.updateInspector(node);
                    this.validateGraph();
                });
            });

            const selAllColsBtn = document.getElementById("btn-select-all-cols");
            if (selAllColsBtn && this.datasetContext && this.datasetContext.columns) {
                selAllColsBtn.addEventListener("click", () => {
                    node.properties.selected_columns = this.datasetContext.columns.join(",");
                    if (node.properties.input_source === "tabular" || node.properties.input_source === "columns") {
                        node.properties.shape = String(this.datasetContext.columns.length);
                    }
                    if (this.canvas) this.canvas.setDirty(true, true);
                    this.updateInspector(node);
                    this.validateGraph();
                });
            }

            const colsTextInput = document.getElementById("inspector-input-cols-text");
            if (colsTextInput) {
                colsTextInput.addEventListener("input", (e) => {
                    node.properties.selected_columns = e.target.value.trim();
                    if (node.properties.input_source === "tabular" || node.properties.input_source === "columns") {
                        const count = node.properties.selected_columns.split(",").filter(Boolean).length;
                        node.properties.shape = String(count || 1);
                    }
                    if (this.canvas) this.canvas.setDirty(true, true);
                });
            }
        }

        // Bind Output Card Events
        if (isOutputNode) {
            const outDsSel = document.getElementById("inspector-output-dataset");
            if (outDsSel) {
                outDsSel.addEventListener("change", (e) => {
                    const dsId = e.target.value;
                    node.properties.dataset_id = dsId;
                    const ds = (this.projectDatasets || []).find(d => d.id === dsId);
                    node.properties.dataset_name = ds ? ds.name : "";
                    if (this.canvas) this.canvas.setDirty(true, true);
                    this.updateInspector(node);
                    this.validateGraph();
                });
            }

            const outTargetSel = document.getElementById("inspector-output-target");
            if (outTargetSel) {
                outTargetSel.addEventListener("change", (e) => {
                    const target = e.target.value;
                    node.properties.target_source = target;
                    if (target === "reconstruction") {
                        node.properties.activation = "linear";
                        node.properties.loss = "mse";
                    } else if (target === "region_labels") {
                        node.properties.activation = "sigmoid";
                        node.properties.loss = "binary_crossentropy";
                    } else if (target === "label_class") {
                        node.properties.activation = "softmax";
                        node.properties.loss = "sparse_categorical_crossentropy";
                    } else if (target === "regression") {
                        node.properties.activation = "linear";
                        node.properties.loss = "mse";
                    } else if (target === "clustering") {
                        node.properties.activation = "softmax";
                        node.properties.loss = "kld";
                    }
                    if (this.canvas) this.canvas.setDirty(true, true);
                    this.updateInspector(node);
                    this.validateGraph();
                });
            }

            const outActSel = document.getElementById("inspector-output-activation");
            if (outActSel) {
                outActSel.addEventListener("change", (e) => {
                    node.properties.activation = e.target.value;
                    if (this.canvas) this.canvas.setDirty(true, true);
                    this.validateGraph();
                });
            }

            const outLossSel = document.getElementById("inspector-output-loss");
            if (outLossSel) {
                outLossSel.addEventListener("change", (e) => {
                    node.properties.loss = e.target.value;
                    if (this.canvas) this.canvas.setDirty(true, true);
                    this.validateGraph();
                });
            }

            const outWeightInput = document.getElementById("inspector-output-loss-weight");
            if (outWeightInput) {
                outWeightInput.addEventListener("input", (e) => {
                    node.properties.loss_weight = parseFloat(e.target.value) || 1.0;
                    if (this.canvas) this.canvas.setDirty(true, true);
                });
            }

            const outTargetChSel = document.getElementById("inspector-output-target-channels");
            if (outTargetChSel) {
                outTargetChSel.addEventListener("change", (e) => {
                    node.properties.target_channels = e.target.value;
                    if (this.canvas) this.canvas.setDirty(true, true);
                });
            }

            const outTargetColInput = document.getElementById("inspector-output-target-col");
            if (outTargetColInput) {
                outTargetColInput.addEventListener("input", (e) => {
                    node.properties.target_column = e.target.value.trim();
                    if (this.canvas) this.canvas.setDirty(true, true);
                });
            }
        }

        // Bind Merge Card Events
        if (isMergeNode) {
            const addPortBtn = document.getElementById("inspector-add-merge-port-btn");
            if (addPortBtn) {
                addPortBtn.addEventListener("click", () => {
                    this.addMergeInputPort(node);
                });
            }

            const remPortBtn = document.getElementById("inspector-remove-merge-port-btn");
            if (remPortBtn) {
                remPortBtn.addEventListener("click", () => {
                    this.removeMergeInputPort(node);
                });
            }
        }

        // Bind boolean select change events
        body.querySelectorAll(".prop-input-bool").forEach(sel => {
            sel.addEventListener("change", (e) => {
                const prop = e.target.dataset.prop;
                node.properties[prop] = (e.target.value === "true");
                if (this.canvas) {
                    this.canvas.setDirty(true, true);
                }
            });
        });

        // Bind generic input events
        body.querySelectorAll(".prop-input").forEach(input => {
            input.addEventListener("input", (e) => {
                const prop = e.target.dataset.prop;
                let val = e.target.value;
                if (e.target.type === "number") val = val === "" ? 0 : Number(val);
                node.properties[prop] = val;
                if (this.canvas) {
                    this.canvas.setDirty(true, true);
                }
            });
        });
    }

    async loadProjectDatasets() {
        try {
            const projectId = this.getActiveProjectId();
            const res = await fetch(`/api/data/list/${projectId}`);
            if (res.ok) {
                const SML = (typeof window !== "undefined" && window.SignalML) || (typeof SignalML !== "undefined" ? SignalML : null);
                const data = SML && typeof SML.safeJson === "function" ? await SML.safeJson(res) : await res.json();
                if (Array.isArray(data)) {
                    this.projectDatasets = data;
                }
            }
        } catch (e) {
            console.error("Failed to load project datasets for NNEditor", e);
        }
    }

    async setDatasetContext(datasetId) {
        if (!datasetId) {
            this.datasetContext = null;
            if (this.selectedNode) {
                this.updateInspector(this.selectedNode);
            }
            this.toast("Dataset context cleared (Manual mode)", "info");
            return;
        }

        const SML = (typeof window !== "undefined" && window.SignalML) || (typeof SignalML !== "undefined" ? SignalML : null);
        const dsMeta = (this.projectDatasets || []).find(d => d.id === datasetId);

        try {
            let schema = null;
            const res = await fetch(`/api/data/${datasetId}/io_schema`);
            if (res.ok) {
                schema = SML && typeof SML.safeJson === "function" ? await SML.safeJson(res) : await res.json();
            } else {
                const prevRes = await fetch(`/api/data/preview/${datasetId}`);
                if (prevRes.ok) {
                    const prevData = SML && typeof SML.safeJson === "function" ? await SML.safeJson(prevRes) : await prevRes.json();
                    schema = {
                        id: datasetId,
                        name: dsMeta ? dsMeta.name : datasetId,
                        columns: prevData.columns || (prevData.preview && Object.keys(prevData.preview[0] || {})) || [],
                        row_count: prevData.total_rows || (dsMeta && dsMeta.row_count) || 0,
                        col_count: prevData.columns ? prevData.columns.length : ((dsMeta && dsMeta.col_count) || 512),
                        seq_len: dsMeta && dsMeta.col_count ? (dsMeta.label_col ? dsMeta.col_count - 1 : dsMeta.col_count) : 512,
                        label_col: dsMeta && dsMeta.label_col
                    };
                }
            }

            if (!schema) {
                schema = {
                    id: datasetId,
                    name: dsMeta ? dsMeta.name : datasetId,
                    columns: [],
                    seq_len: dsMeta && dsMeta.col_count ? (dsMeta.label_col ? dsMeta.col_count - 1 : dsMeta.col_count) : 512,
                    col_count: dsMeta && dsMeta.col_count ? dsMeta.col_count : 512,
                    label_col: dsMeta && dsMeta.label_col
                };
            }

            if (dsMeta && dsMeta.name && !schema.name) {
                schema.name = dsMeta.name;
            }
            if (!schema.seq_len && schema.col_count) {
                schema.seq_len = schema.label_col && schema.col_count > 1 ? schema.col_count - 1 : schema.col_count;
            }

            this.datasetContext = schema;
            this.toast(`Dataset context: ${schema.name || datasetId} (seq_len: ${schema.seq_len || 512})`, "success");

            if (this.selectedNode) {
                this.updateInspector(this.selectedNode);
            }
        } catch (e) {
            console.error("Failed to load dataset io_schema", e);
            this.toast(`Failed to load dataset schema: ${e.message}`, "error");
        }
    }

    static computeExpandedChannelCount(channelsArr, rawChannels = 1) {
        const list = Array.isArray(channelsArr)
            ? channelsArr.map(c => String(c || "").trim()).filter(Boolean)
            : String(channelsArr || "").split(",").map(c => c.trim()).filter(Boolean);
        if (list.length === 0) return 1;
        const rawC = Math.max(1, parseInt(rawChannels, 10) || 1);
        let total = 0;
        for (const item of list) {
            const base = item.split(":", 1)[0].trim().toLowerCase().replace(/-/g, "_");
            if (base === "raw_all" || base === "all_raw") {
                total += rawC;
            } else {
                total += 1;
            }
        }
        return Math.max(1, total);
    }

    computeExpandedChannelCount(channelsArr, rawChannels = 1) {
        return NNEditor.computeExpandedChannelCount(channelsArr, rawChannels);
    }

    syncGraphWithDatasetContext() {
        if (!this.datasetContext || !this.graph || !this.graph._nodes) {
            this.toast("Select a dataset context first", "warning");
            return;
        }

        const seqLen = this.datasetContext.seq_len || 512;
        const rawChannels = Math.max(1, parseInt(this.datasetContext.raw_channels || 1, 10) || 1);
        let updatedCount = 0;
        let primaryTargetCh = rawChannels;

        this.graph._nodes.forEach(node => {
            const type = (node.type || "").toLowerCase();
            if (type === "keras/input" || type === "input" || type === "keras/inputlayer" || type.endsWith("input")) {
                const curShape = String(node.properties.shape || "512, 1");
                const parts = curShape.split(",").map(p => p.trim());
                if (parts.length >= 2 || node.properties.input_source === "signal_1d") {
                    const curChs = (node.properties.channels || "raw").split(",").map(c => c.trim()).filter(Boolean);
                    const nextChs = (rawChannels > 1 && (curChs.length === 0 || (curChs.length === 1 && curChs[0] === "raw")))
                        ? ["raw_all"]
                        : (curChs.length > 0 ? curChs : ["raw"]);
                    if (rawChannels > 1) {
                        node.properties.channels = nextChs.join(",");
                        const expandedCh = this.computeExpandedChannelCount(nextChs, rawChannels);
                        node.properties.shape = `${seqLen}, ${expandedCh}`;
                        primaryTargetCh = expandedCh;
                    } else if (parts.length >= 2) {
                        node.properties.shape = `${seqLen}, ${parts.slice(1).join(", ")}`;
                        primaryTargetCh = parseInt(parts[1], 10) || 1;
                    } else {
                        node.properties.shape = `${seqLen}, 1`;
                        primaryTargetCh = 1;
                    }
                    updatedCount++;
                }
            }
        });

        // Sync matching AE / IDEC / LSTM-AE reconstruction output layers
        if (updatedCount > 0) {
            const nodesById = new Map();
            this.graph._nodes.forEach(n => nodesById.set(n.id, n));
            const linksById = this.graph.links || {};
            const isReconReshape = (node) => {
                const title = (node.title || "").toLowerCase();
                if (title.includes("target shape reshape")) return true;
                const inLinkId = node.inputs && node.inputs[0] && node.inputs[0].link;
                const inLink = inLinkId != null ? (linksById[inLinkId] || null) : null;
                if (inLink) {
                    const srcNode = nodesById.get(inLink.origin_id);
                    const srcTitle = (srcNode && srcNode.title || "").toLowerCase();
                    if (srcTitle.includes("reconstruct dense") || srcTitle.includes("reconstructed dense") || srcTitle.includes("target dimension dense")) {
                        return true;
                    }
                }
                return false;
            };
            this.graph._nodes.forEach(node => {
                const type = (node.type || "").toLowerCase();
                const title = (node.title || "").toLowerCase();
                if (type === "keras/conv1d" && title.includes("reconstructed waveform")) {
                    node.properties.filters = primaryTargetCh;
                } else if (type === "keras/timedistributed" && title.includes("timedistributed dense")) {
                    node.properties.units = primaryTargetCh;
                } else if (type === "keras/dense" && (title.includes("reconstruct dense") || title.includes("reconstructed dense") || title.includes("target dimension dense"))) {
                    node.properties.units = seqLen * primaryTargetCh;
                } else if (type === "keras/reshape" && isReconReshape(node)) {
                    node.properties.target_shape = `${seqLen}, ${primaryTargetCh}`;
                }
            });
        }

        if (this.canvas) {
            this.canvas.setDirty(true, true);
        }
        if (this.selectedNode) {
            this.updateInspector(this.selectedNode);
        }
        this.validateGraph();
        this.toast(`Synced ${updatedCount} input node(s) with dataset (${seqLen}, ${primaryTargetCh})`, "success");
    }

    addMergeInputPort(node) {
        if (!node) return;
        const newIdx = (node.inputs ? node.inputs.length : 0) + 1;
        node.addInput(`in${newIdx}`, "Tensor");
        node.size[1] = Math.max(node.size[1] || 80, 40 + (node.inputs.length) * 24);
        this.applyNodeSlotDirections(node);
        if (this.canvas) this.canvas.setDirty(true, true);
        if (this.selectedNode === node) this.updateInspector(node);
        this.toast(`Added input port 'in${newIdx}' to ${node.title}`, "info");
    }

    removeMergeInputPort(node) {
        if (!node || !node.inputs || node.inputs.length <= 2) {
            this.toast("Merge nodes require at least 2 input ports", "warning");
            return;
        }
        const lastIdx = node.inputs.length - 1;
        node.removeInput(lastIdx);
        this.applyNodeSlotDirections(node);
        if (this.canvas) this.canvas.setDirty(true, true);
        if (this.selectedNode === node) this.updateInspector(node);
        this.toast(`Removed input port from ${node.title}`, "info");
    }

    clearInspector() {
        const body = document.getElementById("nn-inspector-body");
        if (body) {
            const iconHtml = (window.SignalML && typeof window.SignalML.icon === "function") ? window.SignalML.icon("layers") : "";
            body.innerHTML = `
                <div class="empty-inspector">
                    ${iconHtml}
                    <p>Select any layer node on the canvas to configure units, activation, and hyper-parameters.</p>
                </div>
            `;
        }
    }

    autoLayout(direction) {
        if (!this.graph || !this.graph._nodes || this.graph._nodes.length === 0) {
            this.toast("No nodes to align", "warning");
            return;
        }

        const flow = direction || this.flowMode || "lr";
        const nodes = this.graph._nodes;
        const links = this.graph.links || {};

        // Build adjacency list and in-degree for topological longest-path depth computation
        const adj = {};
        const inDegree = {};
        nodes.forEach(n => {
            adj[n.id] = [];
            inDegree[n.id] = 0;
        });

        // Map node id to node object
        const nodeMap = {};
        nodes.forEach(n => {
            nodeMap[n.id] = n;
        });

        // Collect links from graph.links or node outputs
        const allLinks = [];
        if (Array.isArray(links)) {
            links.forEach(l => {
                if (l) allLinks.push({ origin_id: l[1], target_id: l[3] });
            });
        } else if (typeof links === "object" && links !== null) {
            Object.values(links).forEach(l => {
                if (l) allLinks.push({ origin_id: l.origin_id || l[1], target_id: l.target_id || l[3] });
            });
        }

        // Also check node.outputs/inputs if graph.links is sparse
        nodes.forEach(n => {
            if (n.outputs) {
                n.outputs.forEach((out, outIdx) => {
                    if (out.links) {
                        out.links.forEach(linkId => {
                            const l = (this.graph.links && this.graph.links[linkId]) || (Array.isArray(links) && links.find(x => x && x[0] === linkId));
                            if (l) {
                                allLinks.push({ origin_id: l[1], target_id: l[3] });
                            }
                        });
                    }
                });
            }
        });

        // Deduplicate links
        const uniqueLinks = {};
        allLinks.forEach(l => {
            if (l.origin_id && l.target_id && nodeMap[l.origin_id] && nodeMap[l.target_id]) {
                const key = `${l.origin_id}->${l.target_id}`;
                if (!uniqueLinks[key]) {
                    uniqueLinks[key] = true;
                    adj[l.origin_id].push(l.target_id);
                    inDegree[l.target_id] = (inDegree[l.target_id] || 0) + 1;
                }
            }
        });

        // Compute longest path depth using Kahn's algorithm / BFS topological sort
        const depth = {};
        nodes.forEach(n => { depth[n.id] = 0; });

        const queue = [];
        nodes.forEach(n => {
            if ((inDegree[n.id] || 0) === 0) {
                queue.push(n.id);
                depth[n.id] = 0;
            }
        });

        // If no 0 in-degree nodes found, fallback to node order
        if (queue.length === 0 && nodes.length > 0) {
            queue.push(nodes[0].id);
            depth[nodes[0].id] = 0;
        }

        while (queue.length > 0) {
            const u = queue.shift();
            const currentDepth = depth[u];
            (adj[u] || []).forEach(v => {
                if (depth[v] < currentDepth + 1) {
                    depth[v] = currentDepth + 1;
                }
                inDegree[v]--;
                if (inDegree[v] === 0) {
                    queue.push(v);
                }
            });
        }

        // Check for unvisited nodes (e.g. if graph had an accidental cycle or unreached component)
        const unvisited = nodes.filter(n => (inDegree[n.id] || 0) > 0);
        if (unvisited.length > 0) {
            let nextD = 0;
            nodes.forEach(n => {
                if (depth[n.id] > nextD) nextD = depth[n.id];
            });
            nextD += 1;
            unvisited.forEach(n => {
                depth[n.id] = nextD++;
            });
        }

        // Group nodes by depth
        const depthGroups = {};
        let maxDepth = 0;
        nodes.forEach(n => {
            const d = depth[n.id] !== undefined ? depth[n.id] : 0;
            if (d > maxDepth) maxDepth = d;
            if (!depthGroups[d]) depthGroups[d] = [];
            depthGroups[d].push(n);
        });

        const colWidth = 260;
        const rowHeight = 160;
        const startX = 80;
        const startY = 140;
        const grid = (this.canvas && this.canvas.snap_grid_size) || 20;

        Object.keys(depthGroups).sort((a, b) => Number(a) - Number(b)).forEach(dStr => {
            const d = Number(dStr);
            const groupNodes = depthGroups[d];

            groupNodes.forEach((node, idx) => {
                let x, y;
                if (flow === "lr") {
                    x = startX + d * colWidth;
                    y = startY + idx * rowHeight;
                } else if (flow === "rl") {
                    x = startX + (maxDepth - d) * colWidth;
                    y = startY + idx * rowHeight;
                } else if (flow === "tb") {
                    x = startX + idx * colWidth;
                    y = startY + d * rowHeight;
                } else if (flow === "bt") {
                    x = startX + idx * colWidth;
                    y = startY + (maxDepth - d) * rowHeight;
                } else {
                    x = startX + d * colWidth;
                    y = startY + idx * rowHeight;
                }

                node.pos[0] = Math.round(x / grid) * grid;
                node.pos[1] = Math.round(y / grid) * grid;
            });
        });

        if (this.canvas) {
            this.canvas.setDirty(true, true);
            if (typeof this.canvas.draw === "function") {
                this.canvas.draw(true, true);
            }
        }

        const flowLabels = { lr: "Left → Right", rl: "Right ← Left", tb: "Top ↓ Bottom", bt: "Bottom ↑ Top" };
        this.toast(`Nodes aligned (${flowLabels[flow] || flow})`, "success");
    }

    convertKerasConfigToLiteGraph(kerasConfig) {
        const layersList = kerasConfig.config?.layers || kerasConfig.layers || [];
        const nodes = [];
        const links = [];
        const nameToNodeId = {};

        layersList.forEach((layer, idx) => {
            nameToNodeId[layer.name] = idx + 1;
        });

        layersList.forEach((layer, idx) => {
            const nodeId = idx + 1;
            const normalizedFull = this.normalizeKerasNodeType(layer.class_name || "");
            const mappedType = normalizedFull.replace(/^keras\//, "");

            const props = {};
            const cfg = layer.config || {};
            if (cfg.filters !== undefined) props.filters = Number(cfg.filters);
            if (cfg.kernel_size !== undefined) props.kernel_size = Array.isArray(cfg.kernel_size) ? cfg.kernel_size[0] : Number(cfg.kernel_size);
            if (cfg.strides !== undefined) props.strides = Array.isArray(cfg.strides) ? cfg.strides[0] : Number(cfg.strides);
            if (cfg.padding !== undefined) props.padding = String(cfg.padding);
            if (cfg.units !== undefined) props.units = Number(cfg.units);
            if (cfg.activation !== undefined) props.activation = typeof cfg.activation === "string" ? cfg.activation : (cfg.activation?.name || "relu");
            if (cfg.pool_size !== undefined) props.pool_size = Array.isArray(cfg.pool_size) ? cfg.pool_size[0] : Number(cfg.pool_size);
            if (cfg.size !== undefined) props.size = Array.isArray(cfg.size) ? cfg.size[0] : Number(cfg.size);
            if (cfg.rate !== undefined) props.rate = Number(cfg.rate);
            if (cfg.return_sequences !== undefined) props.return_sequences = Boolean(cfg.return_sequences);
            if (cfg.n_clusters !== undefined) props.n_clusters = Number(cfg.n_clusters);
            if (cfg.alpha !== undefined) props.alpha = Number(cfg.alpha);
            if (cfg.n !== undefined) props.n = Number(cfg.n);
            if (cfg.mask_value !== undefined) props.mask_value = Number(cfg.mask_value);
            if (cfg.stddev !== undefined) props.stddev = Number(cfg.stddev);
            if (cfg.groups !== undefined) props.groups = Number(cfg.groups);
            if (cfg.negative_slope !== undefined) props.negative_slope = Number(cfg.negative_slope);
            if (cfg.dims !== undefined) props.dims = Array.isArray(cfg.dims) ? cfg.dims.join(", ") : String(cfg.dims);
            if (cfg.input_dim !== undefined) props.input_dim = Number(cfg.input_dim);
            if (cfg.output_dim !== undefined) props.output_dim = Number(cfg.output_dim);
            if (cfg.depth_multiplier !== undefined) props.depth_multiplier = Number(cfg.depth_multiplier);
            if (cfg.axes !== undefined) props.axes = Number(cfg.axes);
            if (cfg.normalize !== undefined) props.normalize = Boolean(cfg.normalize);
            if (cfg.use_scale !== undefined) props.use_scale = Boolean(cfg.use_scale);
            if (cfg.score_mode !== undefined) props.score_mode = String(cfg.score_mode);
            if (cfg.cropping !== undefined) props.cropping = Array.isArray(cfg.cropping) ? cfg.cropping.flat().join(", ") : String(cfg.cropping);
            if (mappedType === "timedistributed" && cfg.layer && cfg.layer.config) {
                props.layer_type = cfg.layer.class_name || "Dense";
                if (cfg.layer.config.units !== undefined) props.units = Number(cfg.layer.config.units);
                if (cfg.layer.config.activation !== undefined) props.activation = typeof cfg.layer.config.activation === "string" ? cfg.layer.config.activation : (cfg.layer.config.activation?.name || "linear");
            }
            if (mappedType === "input") {
                const shape = cfg.batch_shape || cfg.input_shape || cfg.shape;
                if (Array.isArray(shape)) {
                    const nonBatch = shape[0] === null ? shape.slice(1) : shape;
                    props.shape = nonBatch.join(", ");
                }
            }

            const col = idx % 4;
            const row = Math.floor(idx / 4);
            const pos = [120 + col * 260, 100 + row * 180];

            const isAttention = ["multihead_attention", "attention", "additive_attention"].includes(mappedType);
            const isMerge = this.isMergeNodeType(mappedType);
            let nodeInputs = [];
            if (mappedType === "input") {
                nodeInputs = [];
            } else if (isAttention) {
                nodeInputs = [{ name: "query", type: "Tensor" }, { name: "value", type: "Tensor" }];
            } else if (isMerge) {
                nodeInputs = [{ name: "in1", type: "Tensor" }, { name: "in2", type: "Tensor" }];
            } else {
                nodeInputs = [{ name: "in", type: "Tensor" }];
            }

            const nodeOutputs = (mappedType === "output" ? [] : [{ name: "out", type: "Tensor", links: [] }]);

            nodes.push({
                id: nodeId,
                type: `keras/${mappedType}`,
                title: layer.name || `Layer ${nodeId}`,
                pos: pos,
                size: [200, 90],
                properties: props,
                inputs: nodeInputs,
                outputs: nodeOutputs
            });
        });

        // Reconstruct links from inbound_nodes or fallback to sequential
        let linkIdCounter = 1;
        let hasInboundLinks = false;

        function findInboundLayerNames(obj, list = []) {
            if (!obj) return list;
            if (typeof obj === "string") {
                if (nameToNodeId[obj] !== undefined) list.push(obj);
                return list;
            }
            if (Array.isArray(obj)) {
                if (obj.length >= 1 && typeof obj[0] === "string" && nameToNodeId[obj[0]] !== undefined) {
                    list.push(obj[0]);
                } else {
                    for (let item of obj) {
                        findInboundLayerNames(item, list);
                    }
                }
            } else if (typeof obj === "object") {
                if (obj.keras_history && Array.isArray(obj.keras_history) && typeof obj.keras_history[0] === "string" && nameToNodeId[obj.keras_history[0]] !== undefined) {
                    list.push(obj.keras_history[0]);
                } else if (obj.history && Array.isArray(obj.history) && typeof obj.history[0] === "string" && nameToNodeId[obj.history[0]] !== undefined) {
                    list.push(obj.history[0]);
                } else {
                    for (let v of Object.values(obj)) {
                        findInboundLayerNames(v, list);
                    }
                }
            }
            return list;
        }

        layersList.forEach((layer, idx) => {
            const targetId = idx + 1;
            if (layer.inbound_nodes && Array.isArray(layer.inbound_nodes) && layer.inbound_nodes.length > 0) {
                const inbounds = findInboundLayerNames(layer.inbound_nodes);
                if (inbounds.length > 0) {
                    inbounds.forEach((originName, slotIdx) => {
                        const originId = nameToNodeId[originName];
                        if (originId && originId !== targetId) {
                            links.push([linkIdCounter++, originId, 0, targetId, slotIdx, "Tensor"]);
                            hasInboundLinks = true;
                        }
                    });
                }
            }
        });

        if (!hasInboundLinks && layersList.length > 1) {
            for (let i = 1; i < layersList.length; i++) {
                links.push([linkIdCounter++, i, 0, i + 1, 0, "Tensor"]);
            }
        }

        // Connect node input and output slots to link IDs
        nodes.forEach(node => {
            const nodeInLinks = links.filter(l => l[3] === node.id);
            const nodeOutLinks = links.filter(l => l[1] === node.id);

            while (node.inputs.length < nodeInLinks.length) {
                node.inputs.push({ name: `in${node.inputs.length + 1}`, type: "Tensor" });
            }
            nodeInLinks.forEach(l => {
                const slot = l[4];
                if (node.inputs[slot]) {
                    node.inputs[slot].link = l[0];
                }
            });

            if (node.outputs && node.outputs.length > 0) {
                node.outputs[0].links = nodeOutLinks.map(l => l[0]);
            }
        });

        return {
            last_node_id: nodes.length,
            last_link_id: links.length,
            nodes: nodes,
            links: links
        };
    }

    _parseSlotIndex(rawSlot, defaultIdx = 0, slotDefs = null) {
        if (rawSlot === null || rawSlot === undefined || typeof rawSlot === "boolean") {
            return defaultIdx;
        }
        if (typeof rawSlot === "number" && Number.isFinite(rawSlot)) {
            return Math.max(0, Math.trunc(rawSlot));
        }
        if (typeof rawSlot === "string") {
            const s = rawSlot.trim();
            if (!s) return defaultIdx;
            if (/^\d+$/.test(s)) return Math.max(0, parseInt(s, 10));
            const sLower = s.toLowerCase();
            if (Array.isArray(slotDefs)) {
                for (let i = 0; i < slotDefs.length; i++) {
                    if (slotDefs[i] && String(slotDefs[i].name || "").trim().toLowerCase() === sLower) {
                        return i;
                    }
                }
            }
            if (sLower === "query") return 0;
            if (sLower === "value" || sLower === "key") return 1;
            const mIn = sLower.match(/^(?:in|input)[_-]?(\d+)$/);
            if (mIn) {
                const n = parseInt(mIn[1], 10);
                return n >= 1 ? n - 1 : 0;
            }
            const mSlot = sLower.match(/^(?:slot|port)[_-]?(\d+)$/);
            if (mSlot) {
                return Math.max(0, parseInt(mSlot[1], 10));
            }
        }
        return defaultIdx;
    }

    _tryPositiveInt(val) {
        if (typeof val === "boolean" || val === null || val === undefined) return null;
        if (typeof val === "number" && Number.isInteger(val) && val > 0) return val;
        if (typeof val === "string" && /^\d+$/.test(val.trim())) {
            const iv = parseInt(val.trim(), 10);
            return iv > 0 ? iv : null;
        }
        return null;
    }

    normalizeGraphForLiteGraph(rawGraphData) {
        const data = JSON.parse(JSON.stringify(rawGraphData || {}));
        let rawNodes = data.nodes || [];
        if (!Array.isArray(rawNodes) && typeof rawNodes === "object") {
            rawNodes = Object.values(rawNodes);
        }
        if (!Array.isArray(rawNodes)) rawNodes = [];
        rawNodes = rawNodes.filter(n => n && typeof n === "object");

        let rawLinks = data.links;
        if (!rawLinks || (Array.isArray(rawLinks) && rawLinks.length === 0)) {
            rawLinks = data.edges;
        }
        if (!rawLinks || (Array.isArray(rawLinks) && rawLinks.length === 0)) {
            rawLinks = data.connections;
        }
        if (!Array.isArray(rawLinks) && rawLinks && typeof rawLinks === "object") {
            rawLinks = Object.values(rawLinks);
        }
        if (!Array.isArray(rawLinks)) rawLinks = [];

        const grid = (this.canvas && this.canvas.snap_grid_size) || 20;

        // 1. Assign unique positive integer node IDs
        const usedNodeIds = new Set();
        const prelimNodeIds = rawNodes.map(n => {
            const pid = this._tryPositiveInt(n.id);
            if (pid !== null && !usedNodeIds.has(pid)) {
                usedNodeIds.add(pid);
                return pid;
            }
            return null;
        });

        let nextNodeId = 1;
        const oldToNewId = new Map();
        const normNodes = [];
        const nodeById = new Map();
        const hadValidPos = new Map();

        rawNodes.forEach((rawN, idx) => {
            let newId = prelimNodeIds[idx];
            if (newId === null) {
                while (usedNodeIds.has(nextNodeId)) nextNodeId++;
                newId = nextNodeId++;
                usedNodeIds.add(newId);
            }
            if (rawN.id !== undefined && rawN.id !== null) {
                oldToNewId.set(String(rawN.id), newId);
            }

            const normType = rawN.type ? this.normalizeKerasNodeType(rawN.type) : rawN.type;
            const props = (rawN.properties && typeof rawN.properties === "object") ? { ...rawN.properties } : {};
            const posValid = Array.isArray(rawN.pos) && rawN.pos.length >= 2
                && typeof rawN.pos[0] === "number" && Number.isFinite(rawN.pos[0])
                && typeof rawN.pos[1] === "number" && Number.isFinite(rawN.pos[1]);
            hadValidPos.set(newId, posValid);

            const posVal = posValid
                ? [Math.round(rawN.pos[0] / grid) * grid, Math.round(rawN.pos[1] / grid) * grid]
                : null;

            const sizeValid = Array.isArray(rawN.size) && rawN.size.length >= 2
                && typeof rawN.size[0] === "number" && rawN.size[0] > 0
                && typeof rawN.size[1] === "number" && rawN.size[1] > 0;
            const sizeVal = sizeValid
                ? [rawN.size[0], rawN.size[1]]
                : [180, Math.max(60, 50 + Object.keys(props).length * 20)];

            const nodeCopy = {
                ...rawN,
                id: newId,
                type: normType,
                pos: posVal,
                size: sizeVal,
                properties: props,
                flags: (rawN.flags && typeof rawN.flags === "object") ? { ...rawN.flags } : {},
                mode: typeof rawN.mode === "number" ? rawN.mode : 0,
                _rawInputs: Array.isArray(rawN.inputs) ? rawN.inputs : null,
                _rawOutputs: Array.isArray(rawN.outputs) ? rawN.outputs : null
            };
            normNodes.push(nodeCopy);
            nodeById.set(newId, nodeCopy);
        });

        // 2. Parse & normalize links (supports LiteGraph arrays, 5-tuples, and dict edges)
        const parsedLinks = [];
        for (const l of rawLinks) {
            if (!l) continue;
            if (Array.isArray(l) && l.length >= 5) {
                const origId = oldToNewId.get(String(l[1]));
                const targId = oldToNewId.get(String(l[3]));
                if (origId === undefined || targId === undefined) continue;
                const origNode = nodeById.get(origId);
                const targNode = nodeById.get(targId);
                parsedLinks.push({
                    rawId: l[0],
                    origin_id: origId,
                    origin_slot: this._parseSlotIndex(l[2], 0, origNode._rawOutputs),
                    target_id: targId,
                    target_slot: this._parseSlotIndex(l[4], 0, targNode._rawInputs),
                    type: (l.length > 5 && l[5]) ? String(l[5]) : "Tensor"
                });
            } else if (typeof l === "object") {
                const rawOrig = l.origin_id ?? l.source ?? l.source_id ?? l.from ?? l.from_id ?? l.src;
                const rawTarg = l.target_id ?? l.target ?? l.to ?? l.to_id ?? l.dst;
                if (rawOrig === undefined || rawOrig === null || rawTarg === undefined || rawTarg === null) continue;
                const origId = oldToNewId.get(String(rawOrig));
                const targId = oldToNewId.get(String(rawTarg));
                if (origId === undefined || targId === undefined) continue;
                const origNode = nodeById.get(origId);
                const targNode = nodeById.get(targId);
                const rawOrigSlot = l.origin_slot ?? l.source_slot ?? l.from_slot ?? l.source_port ?? l.from_port ?? l.sourceHandle ?? 0;
                const rawTargSlot = l.target_slot ?? l.to_slot ?? l.target_port ?? l.to_port ?? l.targetHandle ?? 0;
                parsedLinks.push({
                    rawId: l.id,
                    origin_id: origId,
                    origin_slot: this._parseSlotIndex(rawOrigSlot, 0, origNode._rawOutputs),
                    target_id: targId,
                    target_slot: this._parseSlotIndex(rawTargSlot, 0, targNode._rawInputs),
                    type: l.type ? String(l.type) : "Tensor"
                });
            }
        }

        const usedLinkIds = new Set();
        const prelimLinkIds = parsedLinks.map(l => {
            const pid = this._tryPositiveInt(l.rawId);
            if (pid !== null && !usedLinkIds.has(pid)) {
                usedLinkIds.add(pid);
                return pid;
            }
            return null;
        });

        let nextLinkId = 1;
        const usedTargetSlots = new Map();
        const maxTargetSlotByNode = new Map();
        const maxOriginSlotByNode = new Map();
        const normLinks = [];

        parsedLinks.forEach((l, idx) => {
            let lid = prelimLinkIds[idx];
            if (lid === null) {
                while (usedLinkIds.has(nextLinkId)) nextLinkId++;
                lid = nextLinkId++;
                usedLinkIds.add(lid);
            }

            const origNode = nodeById.get(l.origin_id);
            const targNode = nodeById.get(l.target_id);
            const origIsOutput = origNode.type === "keras/output";
            const isMultiInput = this.isMergeNodeType(targNode.type) || this.isAttentionNodeType(targNode.type);

            let origSlot = Math.max(0, l.origin_slot || 0);
            if (!origIsOutput && (!origNode._rawOutputs || origNode._rawOutputs.length <= 1)) {
                origSlot = 0;
            }

            if (!usedTargetSlots.has(l.target_id)) usedTargetSlots.set(l.target_id, new Set());
            const targSlotSet = usedTargetSlots.get(l.target_id);

            let targSlot = Math.max(0, l.target_slot || 0);
            if (isMultiInput) {
                if (targSlotSet.has(targSlot)) {
                    let cand = 0;
                    while (targSlotSet.has(cand)) cand++;
                    targSlot = cand;
                }
                targSlotSet.add(targSlot);
            } else {
                if (!targNode._rawInputs || targNode._rawInputs.length <= 1) {
                    targSlot = 0;
                }
                targSlotSet.add(targSlot);
            }

            normLinks.push([lid, l.origin_id, origSlot, l.target_id, targSlot, l.type || "Tensor"]);
            maxTargetSlotByNode.set(l.target_id, Math.max(maxTargetSlotByNode.get(l.target_id) ?? -1, targSlot));
            maxOriginSlotByNode.set(l.origin_id, Math.max(maxOriginSlotByNode.get(l.origin_id) ?? -1, origSlot));
        });

        // 3. Build canonical inputs/outputs slots on every node and wire link IDs
        normNodes.forEach(n => {
            const rawInputs = n._rawInputs || [];
            const rawOutputs = n._rawOutputs || [];
            delete n._rawInputs;
            delete n._rawOutputs;

            const neededIn = (maxTargetSlotByNode.get(n.id) ?? -1) + 1;
            const neededOut = (maxOriginSlotByNode.get(n.id) ?? -1) + 1;
            const isInput = n.type === "keras/input";
            const isOutput = n.type === "keras/output";
            const isMerge = this.isMergeNodeType(n.type);
            const isAttn = this.isAttentionNodeType(n.type);
            const isClust = n.type === "keras/clustering";

            let inputsList = [];
            if (isInput && neededIn <= 0) {
                inputsList = [];
            } else if (isAttn) {
                const baseNames = ["query", "value"];
                const count = Math.max(2, rawInputs.length, neededIn);
                for (let i = 0; i < count; i++) {
                    const existing = (rawInputs[i] && typeof rawInputs[i] === "object") ? { ...rawInputs[i] } : {};
                    existing.name = existing.name || baseNames[i] || `in${i + 1}`;
                    existing.type = existing.type || "Tensor";
                    existing.link = null;
                    inputsList.push(existing);
                }
            } else if (isMerge) {
                const count = Math.max(2, rawInputs.length, neededIn);
                for (let i = 0; i < count; i++) {
                    const existing = (rawInputs[i] && typeof rawInputs[i] === "object") ? { ...rawInputs[i] } : {};
                    existing.name = existing.name || `in${i + 1}`;
                    existing.type = existing.type || "Tensor";
                    existing.link = null;
                    inputsList.push(existing);
                }
                n.size[1] = Math.max(n.size[1], 40 + count * 24);
            } else {
                const count = Math.max(1, rawInputs.length, neededIn);
                for (let i = 0; i < count; i++) {
                    const existing = (rawInputs[i] && typeof rawInputs[i] === "object") ? { ...rawInputs[i] } : {};
                    existing.name = existing.name || (count === 1 ? "in" : `in${i + 1}`);
                    existing.type = existing.type || "Tensor";
                    existing.link = null;
                    inputsList.push(existing);
                }
            }

            let outputsList = [];
            if (isOutput && neededOut <= 0) {
                outputsList = [];
            } else {
                const defaultOutName = isInput ? "tensor" : (isClust ? "prob" : "out");
                const count = Math.max(1, rawOutputs.length, neededOut);
                for (let i = 0; i < count; i++) {
                    const existing = (rawOutputs[i] && typeof rawOutputs[i] === "object") ? { ...rawOutputs[i] } : {};
                    existing.name = existing.name || (i === 0 ? defaultOutName : `out${i + 1}`);
                    existing.type = existing.type || "Tensor";
                    existing.links = [];
                    outputsList.push(existing);
                }
            }

            n.inputs = inputsList;
            n.outputs = outputsList;
        });

        normLinks.forEach(([lid, origId, origSlot, targId, targSlot]) => {
            const origNode = nodeById.get(origId);
            const targNode = nodeById.get(targId);
            if (targNode && targNode.inputs && targNode.inputs[targSlot]) {
                targNode.inputs[targSlot].link = lid;
            }
            if (origNode && origNode.outputs && origNode.outputs[origSlot]) {
                if (!Array.isArray(origNode.outputs[origSlot].links)) {
                    origNode.outputs[origSlot].links = [];
                }
                if (!origNode.outputs[origSlot].links.includes(lid)) {
                    origNode.outputs[origSlot].links.push(lid);
                }
            }
        });

        // 4. Topological auto-layout for nodes without valid/distinct coordinates
        const adj = new Map();
        const inDeg = new Map();
        normNodes.forEach(n => {
            adj.set(n.id, []);
            inDeg.set(n.id, 0);
        });
        const seenEdges = new Set();
        normLinks.forEach(([, origId, , targId]) => {
            const key = `${origId}->${targId}`;
            if (!seenEdges.has(key)) {
                seenEdges.add(key);
                adj.get(origId).push(targId);
                inDeg.set(targId, (inDeg.get(targId) || 0) + 1);
            }
        });

        const depth = new Map();
        const queue = [];
        normNodes.forEach(n => {
            depth.set(n.id, 0);
            if ((inDeg.get(n.id) || 0) === 0) queue.push(n.id);
        });
        const topoIds = [];
        while (queue.length > 0) {
            const u = queue.shift();
            topoIds.push(u);
            for (const v of (adj.get(u) || [])) {
                if (depth.get(v) < depth.get(u) + 1) {
                    depth.set(v, depth.get(u) + 1);
                }
                inDeg.set(v, inDeg.get(v) - 1);
                if (inDeg.get(v) === 0) queue.push(v);
            }
        }
        if (topoIds.length < normNodes.length) {
            let maxD = 0;
            depth.forEach(d => { if (d > maxD) maxD = d; });
            normNodes.forEach(n => {
                if (!topoIds.includes(n.id)) {
                    maxD += 1;
                    depth.set(n.id, maxD);
                    topoIds.push(n.id);
                }
            });
        }

        const validPosSet = new Set();
        normNodes.forEach(n => {
            if (hadValidPos.get(n.id) && Array.isArray(n.pos)) {
                validPosSet.add(`${n.pos[0]},${n.pos[1]}`);
            }
        });
        const allStacked = normNodes.length > 1 && validPosSet.size <= 1;
        const needsLayout = new Set(
            normNodes.filter(n => !hadValidPos.get(n.id) || allStacked).map(n => n.id)
        );

        if (needsLayout.size > 0) {
            const occupied = new Set();
            normNodes.forEach(n => {
                if (!needsLayout.has(n.id) && Array.isArray(n.pos)) {
                    occupied.add(`${n.pos[0]},${n.pos[1]}`);
                }
            });
            const depthGroups = new Map();
            topoIds.forEach(nid => {
                if (!needsLayout.has(nid)) return;
                const d = depth.get(nid) || 0;
                if (!depthGroups.has(d)) depthGroups.set(d, []);
                depthGroups.get(d).push(nid);
            });
            const startX = 80, startY = 140, colW = 260, rowH = 160;
            Array.from(depthGroups.keys()).sort((a, b) => a - b).forEach(d => {
                depthGroups.get(d).forEach((nid, rowIdx) => {
                    let x = Math.round((startX + d * colW) / grid) * grid;
                    let y = Math.round((startY + rowIdx * rowH) / grid) * grid;
                    while (occupied.has(`${x},${y}`)) {
                        y += rowH;
                    }
                    nodeById.get(nid).pos = [x, y];
                    occupied.add(`${x},${y}`);
                });
            });
        }

        const existingLastNode = this._tryPositiveInt(data.last_node_id) || 0;
        const existingLastLink = this._tryPositiveInt(data.last_link_id) || 0;
        const maxNodeId = normNodes.reduce((acc, n) => Math.max(acc, n.id), existingLastNode);
        const maxLinkId = normLinks.reduce((acc, l) => Math.max(acc, l[0]), existingLastLink);

        delete data.edges;
        delete data.connections;
        data.last_node_id = maxNodeId;
        data.last_link_id = maxLinkId;
        data.nodes = normNodes;
        data.links = normLinks;
        if (!Array.isArray(data.groups)) data.groups = [];
        if (!data.config || typeof data.config !== "object") data.config = {};
        if (!data.extra || typeof data.extra !== "object") data.extra = {};
        if (data.version === undefined) data.version = 0.4;
        data.flowMode = data.flowMode || data.flow_mode || "lr";
        return data;
    }

    loadGraph(graphData) {
        if (!graphData) return;
        if (typeof graphData === "string") {
            try {
                graphData = JSON.parse(graphData);
            } catch (e) {
                console.error("Failed to parse graphData string", e);
                this.toast("Invalid JSON format: " + e.message, "error");
                return;
            }
        }

        // Unwrap wrappers if nested
        if (graphData.graph && (graphData.graph.nodes || typeof graphData.graph === "object")) {
            graphData = graphData.graph;
        } else if (graphData.data && (graphData.data.nodes || graphData.data.graph)) {
            graphData = graphData.data.graph || graphData.data;
        }

        // Check if Keras native config JSON
        if (!graphData.nodes && (graphData.class_name || graphData.config?.layers || graphData.layers)) {
            graphData = this.convertKerasConfigToLiteGraph(graphData);
        }

        // Default to Left-to-Right for loaded models unless explicitly defined
        const loadedFlow = (graphData && (graphData.flowMode || graphData.flow_mode)) || "lr";
        this.flowMode = loadedFlow;
        if (this.graph) this.graph.flowMode = loadedFlow;

        const normalizedGraph = this.normalizeGraphForLiteGraph(graphData);

        this.graph.clear();
        this.graph.configure(normalizedGraph);

        if (this.graph && this.graph._nodes) {
            this.graph._nodes.forEach(node => {
                this.applyNodeSlotDirections(node, node.flowMode || loadedFlow);
            });
        }

        this.updateFlowToolbarUI(loadedFlow);

        if (this.canvas) {
            this.canvas.setDirty(true, true);
        }
        return this.validateGraph();
    }

    serializeGraph() {
        if (!this.graph) return { nodes: [], links: [] };
        const serialized = this.graph.serialize();
        if (serialized) {
            serialized.flowMode = this.flowMode || "lr";
            if (serialized.nodes && this.graph._nodes) {
                serialized.nodes.forEach(n => {
                    const actualNode = this.graph.getNodeById(n.id);
                    if (actualNode) {
                        if (actualNode.title) n.title = actualNode.title;
                        if (actualNode.flowMode) n.flowMode = actualNode.flowMode;
                    }
                });
            }
        }
        return serialized;
    }

    applySummary(summary) {
        if (!summary) return;
        if (Array.isArray(summary.layers) && this.graph) {
            summary.layers.forEach(l => {
                const node = this.graph.getNodeById(Number(l.node_id)) || this.graph.getNodeById(l.node_id);
                if (node) {
                    node._inferredShape = l.output_shape;
                    node._paramCount = l.params;
                    const shapeStr = Array.isArray(l.output_shape)
                        ? "(" + l.output_shape.map(d => (d === null || d === -1) ? "?" : d).join(", ") + ")"
                        : "";
                    if (node.outputs && node.outputs.length > 0 && shapeStr) {
                        node.outputs[0].label = shapeStr;
                    }
                }
            });
            if (this.canvas) this.canvas.setDirty(true, true);
        }

        if (this.selectedNode) {
            this.updateInspector(this.selectedNode);
        }

        this.renderShapesSummary(summary);
    }

    async validateGraph() {
        const payload = { graph: this.serializeGraph() };
        const SML = (typeof window !== "undefined" && window.SignalML) || (typeof SignalML !== "undefined" ? SignalML : {
            toast: (m, t) => this.toast(m, t),
            safeJson: async (r) => { try { return await r.json(); } catch (_) { return {}; } }
        });
        try {
            const res = await fetch("/api/models/validate", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload)
            });
            const data = await SML.safeJson(res);
            if (data.valid) {
                this.toast(`Valid Keras Architecture! Total params: ${data.summary.total_params.toLocaleString()}`, "success");
                this.applySummary(data.summary);
                return data;
            } else {
                SML.toast(`Validation Error: ${data.error || data.detail || "Validation Error"}`, "error");
                return data;
            }
        } catch (e) {
            SML.toast(`Network Error: ${e.message}`, "error");
        }
    }

    renderShapesSummary(summary) {
        const container = document.getElementById("shapes-summary-container");
        if (!container || !summary) return;
        const layersList = Array.isArray(summary.layers) ? summary.layers : [];
        const totalParams = Number(summary.total_params || 0).toLocaleString();

        let html = `
            <div class="tile mt-3">
                <div class="row-between mb-2">
                    <strong class="text-sm">Inferred Layer Shapes</strong>
                    <span class="shape-badge">${totalParams} Params</span>
                </div>
                <div class="max-h-xs scroll-y">
        `;
        for (let l of layersList) {
            html += `
                <div class="row-between text-xs py-1 border-b">
                    <span>${l.layer_type} (<span class="mono">${l.node_id}</span>)</span>
                    <span class="shape-badge">${JSON.stringify(l.output_shape)}</span>
                </div>
            `;
        }
        html += `</div></div>`;
        container.innerHTML = html;
    }

    async buildAndSave(name = "Keras Signal Model", taskType = "classification", optimizer = "adam", learningRate = 0.001) {
        const graphData = this.serializeGraph();
        const activeProjectId = this.getActiveProjectId();
        const SML = (typeof window !== "undefined" && window.SignalML) || (typeof SignalML !== "undefined" ? SignalML : {
            currentProjectId: activeProjectId,
            toast: (m, t) => this.toast(m, t),
            safeJson: async (r) => { try { return await r.json(); } catch (_) { return {}; } }
        });
        const payload = {
            project_id: activeProjectId,
            name: name,
            task_type: taskType,
            optimizer: optimizer,
            learning_rate: Number(learningRate) || 0.001,
            graph: graphData
        };

        try {
            const res = await fetch("/api/models/build", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload)
            });
            if (res.ok) {
                const data = await SML.safeJson(res);
                this.toast(`Model '${name}' compiled and saved successfully!`, "success");
                SML.activeModel = data.model_id;
                if (data.summary) {
                    this.applySummary(data.summary);
                }
                if (typeof window.setLoadedModelState === "function") {
                    window.setLoadedModelState(data.model_id, { ...data, optimizer: optimizer, learning_rate: payload.learning_rate });
                }
                if (typeof window.populateSavedModelsDropdown === "function") {
                    await window.populateSavedModelsDropdown(data.model_id, false);
                } else {
                    const sel = document.getElementById("load-saved-model-select");
                    if (sel && data.model_id) {
                        sel.value = data.model_id;
                        const updateBtn = document.getElementById("update-saved-model-btn");
                        const deleteBtn = document.getElementById("delete-saved-model-btn");
                        if (updateBtn) { updateBtn.hidden = false; updateBtn.style.display = "inline-flex"; }
                        if (deleteBtn) { deleteBtn.hidden = false; deleteBtn.style.display = "inline-flex"; }
                    }
                }
                return data;
            } else {
                const err = await SML.safeJson(res);
                this.toast(`Build Failed: ${err.detail || "Validation Error"}`, "error");
            }
        } catch (e) {
            this.toast(`Network Error: ${e.message}`, "error");
        }
    }

    generateArchitecture(type, params = {}) {
        this.graph.clear();
        const seqLen = params.seqLen || 512;
        const baseFilters = params.baseFilters || 32;
        const latentDim = params.latentDim || 16;
        const numClasses = params.numClasses || 4;
        const act = params.activation || "relu";
        const channelsStr = params.inputChannels || "raw";
        const rawChannels = Math.max(1, parseInt(params.rawChannels || (this.datasetContext && this.datasetContext.raw_channels) || 1, 10) || 1);
        const numChannels = NNEditor.computeExpandedChannelCount(channelsStr, rawChannels);

        if (type === "conv_ae") {
            // 1D Convolutional Autoencoder:
            // Input(seq, C) -> Conv1D(base) -> MaxPool(2) -> Conv1D(base*2) -> MaxPool(2) -> Bottleneck(latent)
            //               -> UpSampling1D(2) -> Conv1D(base*2) -> UpSampling1D(2) -> Conv1D(base) -> Conv1D(C, linear) -> Output
            const nInput = LiteGraph.createNode("keras/input");
            nInput.pos = [80, 160];
            nInput.properties.channels = channelsStr;
            nInput.properties.shape = `${seqLen}, ${numChannels}`;
            this.graph.add(nInput);

            const nEnc1 = LiteGraph.createNode("keras/conv1d");
            nEnc1.pos = [300, 160];
            nEnc1.title = "Encoder Conv1";
            nEnc1.properties.filters = baseFilters;
            nEnc1.properties.kernel_size = 7;
            nEnc1.properties.activation = act;
            this.graph.add(nEnc1);

            const nPool1 = LiteGraph.createNode("keras/maxpooling1d");
            nPool1.pos = [520, 160];
            nPool1.properties.pool_size = 2;
            this.graph.add(nPool1);

            const nEnc2 = LiteGraph.createNode("keras/conv1d");
            nEnc2.pos = [740, 160];
            nEnc2.title = "Encoder Conv2";
            nEnc2.properties.filters = baseFilters * 2;
            nEnc2.properties.kernel_size = 5;
            nEnc2.properties.activation = act;
            this.graph.add(nEnc2);

            const nPool2 = LiteGraph.createNode("keras/maxpooling1d");
            nPool2.pos = [960, 160];
            nPool2.properties.pool_size = 2;
            this.graph.add(nPool2);

            // Bottleneck (Latent Space)
            const nBottle = LiteGraph.createNode("keras/conv1d");
            nBottle.pos = [1180, 260];
            nBottle.title = "Bottleneck (Latent)";
            nBottle.properties.filters = latentDim;
            nBottle.properties.kernel_size = 3;
            nBottle.properties.activation = act;
            this.graph.add(nBottle);

            // Decoder
            const nUp1 = LiteGraph.createNode("keras/upsampling1d");
            nUp1.pos = [960, 420];
            nUp1.properties.size = 2;
            this.graph.add(nUp1);

            const nDec1 = LiteGraph.createNode("keras/conv1d");
            nDec1.pos = [740, 420];
            nDec1.title = "Decoder Conv1";
            nDec1.properties.filters = baseFilters * 2;
            nDec1.properties.kernel_size = 5;
            nDec1.properties.activation = act;
            this.graph.add(nDec1);

            const nUp2 = LiteGraph.createNode("keras/upsampling1d");
            nUp2.pos = [520, 420];
            nUp2.properties.size = 2;
            this.graph.add(nUp2);

            const nDec2 = LiteGraph.createNode("keras/conv1d");
            nDec2.pos = [300, 420];
            nDec2.title = "Decoder Conv2";
            nDec2.properties.filters = baseFilters;
            nDec2.properties.kernel_size = 7;
            nDec2.properties.activation = act;
            this.graph.add(nDec2);

            const nFinal = LiteGraph.createNode("keras/conv1d");
            nFinal.pos = [80, 420];
            nFinal.title = "Reconstructed Waveform";
            nFinal.properties.filters = numChannels;
            nFinal.properties.kernel_size = 3;
            nFinal.properties.activation = "linear";
            this.graph.add(nFinal);

            const nOutput = LiteGraph.createNode("keras/output");
            nOutput.pos = [80, (seqLen % 4 === 0) ? 560 : 740];
            nOutput.title = "AE Output";
            nOutput.properties.activation = "linear";
            this.graph.add(nOutput);

            // Connections
            nInput.connect(0, nEnc1, 0);
            nEnc1.connect(0, nPool1, 0);
            nPool1.connect(0, nEnc2, 0);
            nEnc2.connect(0, nPool2, 0);
            nPool2.connect(0, nBottle, 0);
            nBottle.connect(0, nUp1, 0);
            nUp1.connect(0, nDec1, 0);
            nDec1.connect(0, nUp2, 0);
            nUp2.connect(0, nDec2, 0);

            if (seqLen % 4 !== 0) {
                const nAdjFlat = LiteGraph.createNode("keras/flatten");
                nAdjFlat.pos = [80, 500];
                nAdjFlat.title = "Shape Adjust Flatten";
                this.graph.add(nAdjFlat);

                const nAdjDense = LiteGraph.createNode("keras/dense");
                nAdjDense.pos = [80, 580];
                nAdjDense.title = "Target Dimension Dense";
                nAdjDense.properties.units = seqLen * numChannels;
                nAdjDense.properties.activation = "linear";
                this.graph.add(nAdjDense);

                const nAdjReshape = LiteGraph.createNode("keras/reshape");
                nAdjReshape.pos = [80, 660];
                nAdjReshape.title = "Target Shape Reshape";
                nAdjReshape.properties.target_shape = `${seqLen}, ${numChannels}`;
                this.graph.add(nAdjReshape);

                nDec2.connect(0, nFinal, 0);
                nFinal.connect(0, nAdjFlat, 0);
                nAdjFlat.connect(0, nAdjDense, 0);
                nAdjDense.connect(0, nAdjReshape, 0);
                nAdjReshape.connect(0, nOutput, 0);
            } else {
                nDec2.connect(0, nFinal, 0);
                nFinal.connect(0, nOutput, 0);
            }

        } else if (type === "unet_1d") {
            // 1D U-Net with Skip Connections & Multi-Channel Support
            const nInput = LiteGraph.createNode("keras/input");
            nInput.pos = [80, 140];
            nInput.properties.channels = channelsStr;
            nInput.properties.shape = `${seqLen}, ${numChannels}`;
            this.graph.add(nInput);

            const nEnc1 = LiteGraph.createNode("keras/conv1d");
            nEnc1.pos = [320, 140];
            nEnc1.title = "Encoder L1 (Skip Source)";
            nEnc1.properties.filters = baseFilters;
            nEnc1.properties.kernel_size = 5;
            this.graph.add(nEnc1);

            const nDown1 = LiteGraph.createNode("keras/maxpooling1d");
            nDown1.pos = [540, 140];
            nDown1.properties.pool_size = 2;
            this.graph.add(nDown1);

            const nEnc2 = LiteGraph.createNode("keras/conv1d");
            nEnc2.pos = [760, 240];
            nEnc2.title = "Encoder L2 (Skip Source)";
            nEnc2.properties.filters = baseFilters * 2;
            nEnc2.properties.kernel_size = 5;
            this.graph.add(nEnc2);

            const nDown2 = LiteGraph.createNode("keras/maxpooling1d");
            nDown2.pos = [980, 240];
            nDown2.properties.pool_size = 2;
            this.graph.add(nDown2);

            const nBottle = LiteGraph.createNode("keras/conv1d");
            nBottle.pos = [1200, 360];
            nBottle.title = "U-Net Bottleneck";
            nBottle.properties.filters = baseFilters * 4;
            nBottle.properties.kernel_size = 3;
            this.graph.add(nBottle);

            // Level 2 Decoder with skip from Enc2
            const nUp2 = LiteGraph.createNode("keras/upsampling1d");
            nUp2.pos = [980, 480];
            nUp2.properties.size = 2;
            this.graph.add(nUp2);

            const nConcat2 = LiteGraph.createNode("keras/concatenate");
            nConcat2.pos = [760, 480];
            nConcat2.title = "Skip Concat L2";
            nConcat2.properties.axis = -1;
            this.graph.add(nConcat2);

            const nDec2 = LiteGraph.createNode("keras/conv1d");
            nDec2.pos = [540, 480];
            nDec2.title = "Decoder L2";
            nDec2.properties.filters = baseFilters * 2;
            this.graph.add(nDec2);

            // Level 1 Decoder with skip from Enc1
            const nUp1 = LiteGraph.createNode("keras/upsampling1d");
            nUp1.pos = [320, 480];
            nUp1.properties.size = 2;
            this.graph.add(nUp1);

            const nConcat1 = LiteGraph.createNode("keras/concatenate");
            nConcat1.pos = [100, 480];
            nConcat1.title = "Skip Concat L1";
            nConcat1.properties.axis = -1;
            this.graph.add(nConcat1);

            const nDec1 = LiteGraph.createNode("keras/conv1d");
            nDec1.pos = [100, 620];
            nDec1.title = "Decoder L1";
            nDec1.properties.filters = baseFilters;
            this.graph.add(nDec1);

            const nFinal = LiteGraph.createNode("keras/conv1d");
            nFinal.pos = [360, 620];
            nFinal.title = "1D Regional Segmentation Mask";
            nFinal.properties.filters = 1;
            nFinal.properties.kernel_size = 1;
            nFinal.properties.activation = "sigmoid";
            this.graph.add(nFinal);

            const nOutput = LiteGraph.createNode("keras/output");
            nOutput.pos = [620, 620];
            nOutput.title = "Model Output";
            nOutput.properties.activation = "sigmoid";
            nOutput.properties.target_source = "region_labels";
            nOutput.properties.loss = "binary_crossentropy";
            this.graph.add(nOutput);

            // Connections
            nInput.connect(0, nEnc1, 0);
            nEnc1.connect(0, nDown1, 0);
            nDown1.connect(0, nEnc2, 0);
            nEnc2.connect(0, nDown2, 0);
            nDown2.connect(0, nBottle, 0);
            nBottle.connect(0, nUp2, 0);

            // Skip connection 2: up2 -> concat2[0], enc2 -> concat2[1]
            nUp2.connect(0, nConcat2, 0);
            nEnc2.connect(0, nConcat2, 1);
            nConcat2.connect(0, nDec2, 0);

            nDec2.connect(0, nUp1, 0);
            // Skip connection 1: up1 -> concat1[0], enc1 -> concat1[1]
            nUp1.connect(0, nConcat1, 0);
            nEnc1.connect(0, nConcat1, 1);
            nConcat1.connect(0, nDec1, 0);

            nDec1.connect(0, nFinal, 0);
            nFinal.connect(0, nOutput, 0);

        } else if (type === "dense_ae") {
            // Dense / MLP Autoencoder
            const nInput = LiteGraph.createNode("keras/input");
            nInput.pos = [80, 180];
            nInput.properties.channels = channelsStr;
            nInput.properties.shape = `${seqLen}, ${numChannels}`;
            this.graph.add(nInput);

            const nFlat = LiteGraph.createNode("keras/flatten");
            nFlat.pos = [300, 180];
            this.graph.add(nFlat);

            const nEnc = LiteGraph.createNode("keras/dense");
            nEnc.pos = [520, 180];
            nEnc.title = "Dense Encoder";
            nEnc.properties.units = 128;
            this.graph.add(nEnc);

            const nBottle = LiteGraph.createNode("keras/dense");
            nBottle.pos = [740, 180];
            nBottle.title = "Latent Code";
            nBottle.properties.units = latentDim;
            this.graph.add(nBottle);

            const nDec = LiteGraph.createNode("keras/dense");
            nDec.pos = [960, 180];
            nDec.title = "Dense Decoder";
            nDec.properties.units = 128;
            this.graph.add(nDec);

            const nOutDense = LiteGraph.createNode("keras/dense");
            nOutDense.pos = [1180, 180];
            nOutDense.title = "Reconstruct Dense";
            nOutDense.properties.units = seqLen * numChannels;
            nOutDense.properties.activation = "linear";
            this.graph.add(nOutDense);

            const nReshape = LiteGraph.createNode("keras/reshape");
            nReshape.pos = [1400, 180];
            nReshape.properties.target_shape = `${seqLen}, ${numChannels}`;
            this.graph.add(nReshape);

            const nOutput = LiteGraph.createNode("keras/output");
            nOutput.pos = [1620, 180];
            nOutput.properties.activation = "linear";
            this.graph.add(nOutput);

            nInput.connect(0, nFlat, 0);
            nFlat.connect(0, nEnc, 0);
            nEnc.connect(0, nBottle, 0);
            nBottle.connect(0, nDec, 0);
            nDec.connect(0, nOutDense, 0);
            nOutDense.connect(0, nReshape, 0);
            nReshape.connect(0, nOutput, 0);

        } else if (type === "cnn_classifier") {
            // 1D CNN Classifier
            const nInput = LiteGraph.createNode("keras/input");
            nInput.pos = [80, 200];
            nInput.properties.channels = channelsStr;
            nInput.properties.shape = `${seqLen}, ${numChannels}`;
            this.graph.add(nInput);

            const nConv1 = LiteGraph.createNode("keras/conv1d");
            nConv1.pos = [300, 200];
            nConv1.properties.filters = baseFilters;
            this.graph.add(nConv1);

            const nPool1 = LiteGraph.createNode("keras/maxpooling1d");
            nPool1.pos = [520, 200];
            this.graph.add(nPool1);

            const nConv2 = LiteGraph.createNode("keras/conv1d");
            nConv2.pos = [740, 200];
            nConv2.properties.filters = baseFilters * 2;
            this.graph.add(nConv2);

            const nPool2 = LiteGraph.createNode("keras/global_maxpooling1d");
            nPool2.pos = [960, 200];
            this.graph.add(nPool2);

            const nDense1 = LiteGraph.createNode("keras/dense");
            nDense1.pos = [1180, 200];
            nDense1.properties.units = 64;
            this.graph.add(nDense1);

            const nDrop = LiteGraph.createNode("keras/dropout");
            nDrop.pos = [1380, 200];
            nDrop.properties.rate = 0.3;
            this.graph.add(nDrop);

            const nDenseOut = LiteGraph.createNode("keras/dense");
            nDenseOut.pos = [1580, 200];
            nDenseOut.properties.units = numClasses;
            nDenseOut.properties.activation = "softmax";
            this.graph.add(nDenseOut);

            const nOutput = LiteGraph.createNode("keras/output");
            nOutput.pos = [1780, 200];
            nOutput.properties.activation = "softmax";
            this.graph.add(nOutput);

            nInput.connect(0, nConv1, 0);
            nConv1.connect(0, nPool1, 0);
            nPool1.connect(0, nConv2, 0);
            nConv2.connect(0, nPool2, 0);
            nPool2.connect(0, nDense1, 0);
            nDense1.connect(0, nDrop, 0);
            nDrop.connect(0, nDenseOut, 0);
            nDenseOut.connect(0, nOutput, 0);

        } else if (type === "bilstm") {
            // BiLSTM Time Series Classifier
            const nInput = LiteGraph.createNode("keras/input");
            nInput.pos = [80, 200];
            nInput.properties.channels = channelsStr;
            nInput.properties.shape = `${seqLen}, ${numChannels}`;
            this.graph.add(nInput);

            const nBi = LiteGraph.createNode("keras/bidirectional");
            nBi.pos = [320, 200];
            nBi.properties.units = 64;
            nBi.properties.return_sequences = true;
            this.graph.add(nBi);

            const nLstm = LiteGraph.createNode("keras/lstm");
            nLstm.pos = [580, 200];
            nLstm.properties.units = 32;
            nLstm.properties.return_sequences = false;
            this.graph.add(nLstm);

            const nDense = LiteGraph.createNode("keras/dense");
            nDense.pos = [820, 200];
            nDense.properties.units = 32;
            this.graph.add(nDense);

            const nOut = LiteGraph.createNode("keras/dense");
            nOut.pos = [1040, 200];
            nOut.properties.units = numClasses;
            nOut.properties.activation = "softmax";
            this.graph.add(nOut);

            const nOutput = LiteGraph.createNode("keras/output");
            nOutput.pos = [1260, 200];
            nOutput.properties.activation = "softmax";
            this.graph.add(nOutput);

            nInput.connect(0, nBi, 0);
            nBi.connect(0, nLstm, 0);
            nLstm.connect(0, nDense, 0);
            nDense.connect(0, nOut, 0);
            nOut.connect(0, nOutput, 0);

        } else if (type === "transformer_1d") {
            // 1D Transformer Attention
            const nInput = LiteGraph.createNode("keras/input");
            nInput.pos = [80, 200];
            nInput.properties.channels = channelsStr;
            nInput.properties.shape = `${seqLen}, ${numChannels}`;
            this.graph.add(nInput);

            const nConv = LiteGraph.createNode("keras/conv1d");
            nConv.pos = [300, 200];
            nConv.title = "Linear Projection";
            nConv.properties.filters = 64;
            this.graph.add(nConv);

            const nPos = LiteGraph.createNode("keras/positional_encoding");
            nPos.pos = [520, 200];
            nPos.properties.d_model = 64;
            this.graph.add(nPos);

            const nMha = LiteGraph.createNode("keras/multihead_attention");
            nMha.pos = [760, 200];
            nMha.properties.num_heads = 4;
            nMha.properties.key_dim = 32;
            this.graph.add(nMha);

            const nAdd = LiteGraph.createNode("keras/add");
            nAdd.pos = [1020, 200];
            this.graph.add(nAdd);

            const nNorm = LiteGraph.createNode("keras/layernorm");
            nNorm.pos = [1240, 200];
            nNorm.properties.axis = -1;
            this.graph.add(nNorm);

            const nPool = LiteGraph.createNode("keras/global_averagepooling1d");
            nPool.pos = [1460, 200];
            this.graph.add(nPool);

            const nOut = LiteGraph.createNode("keras/dense");
            nOut.pos = [1680, 200];
            nOut.properties.units = numClasses;
            nOut.properties.activation = "softmax";
            this.graph.add(nOut);

            const nOutput = LiteGraph.createNode("keras/output");
            nOutput.pos = [1900, 200];
            nOutput.properties.activation = "softmax";
            this.graph.add(nOutput);

            nInput.connect(0, nConv, 0);
            nConv.connect(0, nPos, 0);
            nPos.connect(0, nMha, 0);
            nMha.connect(0, nAdd, 0);
            nPos.connect(0, nAdd, 1);
            nAdd.connect(0, nNorm, 0);
            nNorm.connect(0, nPool, 0);
            nPool.connect(0, nOut, 0);
            nOut.connect(0, nOutput, 0);

        } else if (type === "idec_cnn") {
            // 1D-CNN IDEC with editable Encoder, Decoder, and ClusteringLayer branch
            const nInput = LiteGraph.createNode("keras/input");
            nInput.pos = [80, 220];
            nInput.title = "Signal Input";
            nInput.properties.channels = channelsStr;
            nInput.properties.shape = `${seqLen}, ${numChannels}`;
            this.graph.add(nInput);

            // Encoder
            const nEnc1 = LiteGraph.createNode("keras/conv1d");
            nEnc1.pos = [300, 220];
            nEnc1.title = "Encoder Conv1";
            nEnc1.properties.filters = baseFilters;
            nEnc1.properties.kernel_size = 7;
            nEnc1.properties.activation = act;
            this.graph.add(nEnc1);

            const nPool1 = LiteGraph.createNode("keras/maxpooling1d");
            nPool1.pos = [520, 220];
            nPool1.properties.pool_size = 2;
            this.graph.add(nPool1);

            const nEnc2 = LiteGraph.createNode("keras/conv1d");
            nEnc2.pos = [740, 220];
            nEnc2.title = "Encoder Conv2";
            nEnc2.properties.filters = baseFilters * 2;
            nEnc2.properties.kernel_size = 5;
            nEnc2.properties.activation = act;
            this.graph.add(nEnc2);

            const nPool2 = LiteGraph.createNode("keras/maxpooling1d");
            nPool2.pos = [960, 220];
            nPool2.properties.pool_size = 2;
            this.graph.add(nPool2);

            const nFlat = LiteGraph.createNode("keras/flatten");
            nFlat.pos = [1180, 220];
            this.graph.add(nFlat);

            const nBottle = LiteGraph.createNode("keras/dense");
            nBottle.pos = [1400, 220];
            nBottle.title = "Bottleneck Latent (Z)";
            nBottle.properties.units = latentDim;
            nBottle.properties.activation = "linear";
            this.graph.add(nBottle);

            // Branch A: ClusteringLayer
            const nClust = LiteGraph.createNode("keras/clustering");
            nClust.pos = [1640, 100];
            nClust.title = "IDEC ClusteringLayer";
            nClust.properties.n_clusters = numClasses || 8;
            nClust.properties.alpha = 1.0;
            this.graph.add(nClust);

            const nClustOut = LiteGraph.createNode("keras/output");
            nClustOut.pos = [1880, 100];
            nClustOut.title = "Cluster Probabilities (Q)";
            nClustOut.properties.activation = "linear";
            this.graph.add(nClustOut);

            // Branch B: Decoder (Signal Reconstruction)
            const nDecDense = LiteGraph.createNode("keras/dense");
            nDecDense.pos = [1640, 340];
            nDecDense.title = "Decoder Expand";
            nDecDense.properties.units = Math.floor(seqLen / 4) * baseFilters;
            nDecDense.properties.activation = act;
            this.graph.add(nDecDense);

            const nReshape = LiteGraph.createNode("keras/reshape");
            nReshape.pos = [1860, 340];
            nReshape.properties.target_shape = `${Math.floor(seqLen / 4)}, ${baseFilters}`;
            this.graph.add(nReshape);

            const nUp1 = LiteGraph.createNode("keras/upsampling1d");
            nUp1.pos = [2080, 340];
            nUp1.properties.size = 2;
            this.graph.add(nUp1);

            const nDec1 = LiteGraph.createNode("keras/conv1d");
            nDec1.pos = [2300, 340];
            nDec1.title = "Decoder Conv1";
            nDec1.properties.filters = baseFilters;
            nDec1.properties.kernel_size = 5;
            nDec1.properties.activation = act;
            this.graph.add(nDec1);

            const nUp2 = LiteGraph.createNode("keras/upsampling1d");
            nUp2.pos = [2520, 340];
            nUp2.properties.size = 2;
            this.graph.add(nUp2);

            const nDec2 = LiteGraph.createNode("keras/conv1d");
            nDec2.pos = [2740, 340];
            nDec2.title = "Reconstructed Waveform";
            nDec2.properties.filters = numChannels;
            nDec2.properties.kernel_size = 7;
            nDec2.properties.activation = "linear";
            this.graph.add(nDec2);

            const nReconOut = LiteGraph.createNode("keras/output");
            nReconOut.pos = [(seqLen % 4 === 0) ? 2960 : 3620, 340];
            nReconOut.title = "Reconstruction Output";
            nReconOut.properties.activation = "linear";
            this.graph.add(nReconOut);

            // Connections
            nInput.connect(0, nEnc1, 0);
            nEnc1.connect(0, nPool1, 0);
            nPool1.connect(0, nEnc2, 0);
            nEnc2.connect(0, nPool2, 0);
            nPool2.connect(0, nFlat, 0);
            nFlat.connect(0, nBottle, 0);

            // Latent to Clustering branch
            nBottle.connect(0, nClust, 0);
            nClust.connect(0, nClustOut, 0);

            // Latent to Decoder branch
            nBottle.connect(0, nDecDense, 0);
            nDecDense.connect(0, nReshape, 0);
            nReshape.connect(0, nUp1, 0);
            nUp1.connect(0, nDec1, 0);
            nDec1.connect(0, nUp2, 0);
            nUp2.connect(0, nDec2, 0);

            if (seqLen % 4 !== 0) {
                const nAdjFlat = LiteGraph.createNode("keras/flatten");
                nAdjFlat.pos = [2960, 340];
                nAdjFlat.title = "Shape Adjust Flatten";
                this.graph.add(nAdjFlat);

                const nAdjDense = LiteGraph.createNode("keras/dense");
                nAdjDense.pos = [3180, 340];
                nAdjDense.title = "Target Dimension Dense";
                nAdjDense.properties.units = seqLen * numChannels;
                nAdjDense.properties.activation = "linear";
                this.graph.add(nAdjDense);

                const nAdjReshape = LiteGraph.createNode("keras/reshape");
                nAdjReshape.pos = [3400, 340];
                nAdjReshape.title = "Target Shape Reshape";
                nAdjReshape.properties.target_shape = `${seqLen}, ${numChannels}`;
                this.graph.add(nAdjReshape);

                nDec2.connect(0, nAdjFlat, 0);
                nAdjFlat.connect(0, nAdjDense, 0);
                nAdjDense.connect(0, nAdjReshape, 0);
                nAdjReshape.connect(0, nReconOut, 0);
            } else {
                nDec2.connect(0, nReconOut, 0);
            }

        } else if (type === "idec_dense") {
            // Dense IDEC with editable Encoder, Decoder, and ClusteringLayer branch
            const nInput = LiteGraph.createNode("keras/input");
            nInput.pos = [80, 200];
            nInput.properties.channels = channelsStr;
            nInput.properties.shape = `${seqLen}, ${numChannels}`;
            this.graph.add(nInput);

            const nFlat = LiteGraph.createNode("keras/flatten");
            nFlat.pos = [300, 200];
            this.graph.add(nFlat);

            const nEnc1 = LiteGraph.createNode("keras/dense");
            nEnc1.pos = [520, 200];
            nEnc1.title = "Dense Encoder 1";
            nEnc1.properties.units = 128;
            nEnc1.properties.activation = act;
            this.graph.add(nEnc1);

            const nEnc2 = LiteGraph.createNode("keras/dense");
            nEnc2.pos = [740, 200];
            nEnc2.title = "Dense Encoder 2";
            nEnc2.properties.units = 64;
            nEnc2.properties.activation = act;
            this.graph.add(nEnc2);

            const nBottle = LiteGraph.createNode("keras/dense");
            nBottle.pos = [960, 200];
            nBottle.title = "Bottleneck Latent (Z)";
            nBottle.properties.units = latentDim;
            nBottle.properties.activation = "linear";
            this.graph.add(nBottle);

            // Branch A: Clustering branch
            const nClust = LiteGraph.createNode("keras/clustering");
            nClust.pos = [1200, 100];
            nClust.title = "IDEC ClusteringLayer";
            nClust.properties.n_clusters = numClasses || 8;
            nClust.properties.alpha = 1.0;
            this.graph.add(nClust);

            const nClustOut = LiteGraph.createNode("keras/output");
            nClustOut.pos = [1440, 100];
            nClustOut.title = "Cluster Probabilities (Q)";
            nClustOut.properties.activation = "linear";
            this.graph.add(nClustOut);

            // Branch B: Decoder branch
            const nDec1 = LiteGraph.createNode("keras/dense");
            nDec1.pos = [1200, 320];
            nDec1.title = "Dense Decoder 1";
            nDec1.properties.units = 64;
            nDec1.properties.activation = act;
            this.graph.add(nDec1);

            const nDec2 = LiteGraph.createNode("keras/dense");
            nDec2.pos = [1420, 320];
            nDec2.title = "Dense Decoder 2";
            nDec2.properties.units = 128;
            nDec2.properties.activation = act;
            this.graph.add(nDec2);

            const nDecOut = LiteGraph.createNode("keras/dense");
            nDecOut.pos = [1640, 320];
            nDecOut.title = "Reconstructed Dense";
            nDecOut.properties.units = seqLen * numChannels;
            nDecOut.properties.activation = "linear";
            this.graph.add(nDecOut);

            const nReshape = LiteGraph.createNode("keras/reshape");
            nReshape.pos = [1860, 320];
            nReshape.properties.target_shape = `${seqLen}, ${numChannels}`;
            this.graph.add(nReshape);

            const nReconOut = LiteGraph.createNode("keras/output");
            nReconOut.pos = [2080, 320];
            nReconOut.title = "Reconstruction Output";
            nReconOut.properties.activation = "linear";
            this.graph.add(nReconOut);

            // Connections
            nInput.connect(0, nFlat, 0);
            nFlat.connect(0, nEnc1, 0);
            nEnc1.connect(0, nEnc2, 0);
            nEnc2.connect(0, nBottle, 0);

            nBottle.connect(0, nClust, 0);
            nClust.connect(0, nClustOut, 0);

            nBottle.connect(0, nDec1, 0);
            nDec1.connect(0, nDec2, 0);
            nDec2.connect(0, nDecOut, 0);
            nDecOut.connect(0, nReshape, 0);
            nReshape.connect(0, nReconOut, 0);

        } else if (type === "hybrid_cnn_tabular") {
            // Multi-Branch 1D-CNN + Tabular Input merging via Concatenate
            const nSigIn = LiteGraph.createNode("keras/input");
            nSigIn.pos = [80, 140];
            nSigIn.title = "Signal Waveform Input";
            nSigIn.properties.channels = channelsStr;
            nSigIn.properties.shape = `${seqLen}, ${numChannels}`;
            this.graph.add(nSigIn);

            const nConv1 = LiteGraph.createNode("keras/conv1d");
            nConv1.pos = [300, 140];
            nConv1.title = "Signal Conv1D";
            nConv1.properties.filters = baseFilters;
            nConv1.properties.kernel_size = 5;
            nConv1.properties.activation = act;
            this.graph.add(nConv1);

            const nPool1 = LiteGraph.createNode("keras/maxpooling1d");
            nPool1.pos = [520, 140];
            nPool1.properties.pool_size = 2;
            this.graph.add(nPool1);

            const nConv2 = LiteGraph.createNode("keras/conv1d");
            nConv2.pos = [740, 140];
            nConv2.title = "Signal Conv1D 2";
            nConv2.properties.filters = baseFilters * 2;
            nConv2.properties.kernel_size = 3;
            nConv2.properties.activation = act;
            this.graph.add(nConv2);

            const nPool2 = LiteGraph.createNode("keras/global_averagepooling1d");
            nPool2.pos = [960, 140];
            this.graph.add(nPool2);

            const nSigDense = LiteGraph.createNode("keras/dense");
            nSigDense.pos = [1180, 140];
            nSigDense.title = "Signal Embeddings";
            nSigDense.properties.units = 32;
            nSigDense.properties.activation = act;
            this.graph.add(nSigDense);

            // Tabular Stream
            const nTabIn = LiteGraph.createNode("keras/input");
            nTabIn.pos = [80, 360];
            nTabIn.title = "Tabular Features Input";
            nTabIn.properties.shape = "16";
            this.graph.add(nTabIn);

            const nTabDense1 = LiteGraph.createNode("keras/dense");
            nTabDense1.pos = [320, 360];
            nTabDense1.title = "Tabular Dense 1";
            nTabDense1.properties.units = 32;
            nTabDense1.properties.activation = act;
            this.graph.add(nTabDense1);

            const nTabDrop = LiteGraph.createNode("keras/dropout");
            nTabDrop.pos = [540, 360];
            nTabDrop.properties.rate = 0.2;
            this.graph.add(nTabDrop);

            const nTabDense2 = LiteGraph.createNode("keras/dense");
            nTabDense2.pos = [760, 360];
            nTabDense2.title = "Tabular Embeddings";
            nTabDense2.properties.units = 16;
            nTabDense2.properties.activation = act;
            this.graph.add(nTabDense2);

            // Merge Stream
            const nConcat = LiteGraph.createNode("keras/concatenate");
            nConcat.pos = [1420, 240];
            nConcat.title = "Merge (Signal + Tabular)";
            nConcat.properties.axis = -1;
            this.graph.add(nConcat);

            const nFusion = LiteGraph.createNode("keras/dense");
            nFusion.pos = [1640, 240];
            nFusion.title = "Fusion Dense";
            nFusion.properties.units = 64;
            nFusion.properties.activation = act;
            this.graph.add(nFusion);

            const nDropFinal = LiteGraph.createNode("keras/dropout");
            nDropFinal.pos = [1860, 240];
            nDropFinal.properties.rate = 0.3;
            this.graph.add(nDropFinal);

            const nFinal = LiteGraph.createNode("keras/dense");
            nFinal.pos = [2080, 240];
            nFinal.title = "Classifier Head";
            nFinal.properties.units = numClasses || 4;
            nFinal.properties.activation = "softmax";
            this.graph.add(nFinal);

            const nOutput = LiteGraph.createNode("keras/output");
            nOutput.pos = [2300, 240];
            nOutput.title = "Classification Output";
            nOutput.properties.activation = "softmax";
            this.graph.add(nOutput);

            // Connect Signal Stream
            nSigIn.connect(0, nConv1, 0);
            nConv1.connect(0, nPool1, 0);
            nPool1.connect(0, nConv2, 0);
            nConv2.connect(0, nPool2, 0);
            nPool2.connect(0, nSigDense, 0);

            // Connect Tabular Stream
            nTabIn.connect(0, nTabDense1, 0);
            nTabDense1.connect(0, nTabDrop, 0);
            nTabDrop.connect(0, nTabDense2, 0);

            // Connect into Merge Concatenate
            nSigDense.connect(0, nConcat, 0);
            nTabDense2.connect(0, nConcat, 1);

            // Connect Head
            nConcat.connect(0, nFusion, 0);
            nFusion.connect(0, nDropFinal, 0);
            nDropFinal.connect(0, nFinal, 0);
            nFinal.connect(0, nOutput, 0);

        } else if (type === "lstm_ae") {
            // LSTM Autoencoder (Sequence-to-Sequence Reconstruction):
            // Input(seqLen, C) -> LSTM(64, return_sequences=true) -> LSTM(32, return_sequences=false)
            // -> RepeatVector(n=seqLen) -> LSTM(32, return_sequences=true) -> LSTM(64, return_sequences=true)
            // -> TimeDistributed(Dense(C, activation="linear")) -> Output(activation="linear", target_source="reconstruction", loss="mse")
            const nInput = LiteGraph.createNode("keras/input");
            nInput.pos = [80, 200];
            nInput.title = "Signal Input";
            nInput.properties.channels = channelsStr;
            nInput.properties.shape = `${seqLen}, ${numChannels}`;
            this.graph.add(nInput);

            const nEnc1 = LiteGraph.createNode("keras/lstm");
            nEnc1.pos = [300, 200];
            nEnc1.title = "Encoder LSTM 1";
            nEnc1.properties.units = 64;
            nEnc1.properties.return_sequences = true;
            this.graph.add(nEnc1);

            const nEnc2 = LiteGraph.createNode("keras/lstm");
            nEnc2.pos = [540, 200];
            nEnc2.title = "Encoder LSTM 2 (Bottleneck)";
            nEnc2.properties.units = 32;
            nEnc2.properties.return_sequences = false;
            this.graph.add(nEnc2);

            const nRepeat = LiteGraph.createNode("keras/repeat_vector");
            nRepeat.pos = [780, 200];
            nRepeat.title = "RepeatVector";
            nRepeat.properties.n = seqLen;
            this.graph.add(nRepeat);

            const nDec1 = LiteGraph.createNode("keras/lstm");
            nDec1.pos = [1020, 200];
            nDec1.title = "Decoder LSTM 1";
            nDec1.properties.units = 32;
            nDec1.properties.return_sequences = true;
            this.graph.add(nDec1);

            const nDec2 = LiteGraph.createNode("keras/lstm");
            nDec2.pos = [1260, 200];
            nDec2.title = "Decoder LSTM 2";
            nDec2.properties.units = 64;
            nDec2.properties.return_sequences = true;
            this.graph.add(nDec2);

            const nTimeDist = LiteGraph.createNode("keras/timedistributed");
            nTimeDist.pos = [1500, 200];
            nTimeDist.title = "TimeDistributed Dense";
            nTimeDist.properties.layer_type = "Dense";
            nTimeDist.properties.units = numChannels;
            nTimeDist.properties.activation = "linear";
            this.graph.add(nTimeDist);

            const nOutput = LiteGraph.createNode("keras/output");
            nOutput.pos = [1740, 200];
            nOutput.title = "Reconstruction Output";
            nOutput.properties.activation = "linear";
            nOutput.properties.target_source = "reconstruction";
            nOutput.properties.loss = "mse";
            this.graph.add(nOutput);

            nInput.connect(0, nEnc1, 0);
            nEnc1.connect(0, nEnc2, 0);
            nEnc2.connect(0, nRepeat, 0);
            nRepeat.connect(0, nDec1, 0);
            nDec1.connect(0, nDec2, 0);
            nDec2.connect(0, nTimeDist, 0);
            nTimeDist.connect(0, nOutput, 0);
        }

        setTimeout(() => {
            this.validateGraph();
        }, 200);
    }
}

window.NNEditor = NNEditor;
