import pytest
import numpy as np
import keras
from app.services.keras_model_builder import KerasModelBuilder, KerasGraphError


def test_build_conv1d_lstm_dense_model():
    # Input -> Conv1D -> LSTM -> Dense
    graph = {
        "nodes": [
            {"id": "n1", "type": "input", "properties": {"shape": "128, 1"}},
            {"id": "n2", "type": "conv1d", "properties": {"filters": 16, "kernel_size": 3, "activation": "relu"}},
            {"id": "n3", "type": "lstm", "properties": {"units": 32, "return_sequences": False}},
            {"id": "n4", "type": "dense", "properties": {"units": 4, "activation": "softmax"}}
        ],
        "links": [
            ["l1", "n1", 0, "n2", 0],
            ["l2", "n2", 0, "n3", 0],
            ["l3", "n3", 0, "n4", 0]
        ]
    }

    model, summary = KerasModelBuilder.build_model(graph)
    assert isinstance(model, keras.Model)
    assert summary["total_params"] > 0
    assert summary["trainable_params"] > 0
    assert summary["input_shapes"][0] == [None, 128, 1]
    assert summary["output_shapes"][0] == [None, 4]

    # Verify real prediction execution
    dummy_input = np.random.randn(2, 128, 1).astype(np.float32)
    pred = model.predict(dummy_input, verbose=0)
    assert pred.shape == (2, 4)
    assert np.allclose(np.sum(pred, axis=1), 1.0, atol=1e-5)


def test_build_branching_and_concatenate_model():
    # Input -> Branch A (Conv1D) \
    #       -> Branch B (Dense)   -> Concatenate -> Dense
    graph = {
        "nodes": [
            {"id": "1", "type": "input", "properties": {"shape": "64, 1"}},
            {"id": "2", "type": "flatten", "properties": {}},
            {"id": "3", "type": "dense", "properties": {"units": 16, "activation": "relu"}},
            {"id": "4", "type": "conv1d", "properties": {"filters": 8, "kernel_size": 3}},
            {"id": "5", "type": "global_maxpooling1d", "properties": {}},
            {"id": "6", "type": "concatenate", "properties": {"axis": -1}},
            {"id": "7", "type": "dense", "properties": {"units": 2, "activation": "linear"}}
        ],
        "links": [
            ["l1", "1", 0, "2", 0],
            ["l2", "2", 0, "3", 0],
            ["l3", "1", 0, "4", 0],
            ["l4", "4", 0, "5", 0],
            ["l5", "3", 0, "6", 0],
            ["l6", "5", 0, "6", 1],
            ["l7", "6", 0, "7", 0]
        ]
    }

    model, summary = KerasModelBuilder.build_model(graph)
    assert isinstance(model, keras.Model)
    assert summary["output_shapes"][0] == [None, 2]

    # Test forward pass
    dummy = np.random.randn(4, 64, 1).astype(np.float32)
    out = model(dummy)
    assert out.shape == (4, 2)


def test_cycle_detection_in_keras_builder():
    cycle_graph = {
        "nodes": [
            {"id": "1", "type": "input", "properties": {"shape": "32"}},
            {"id": "2", "type": "dense", "properties": {"units": 16}},
            {"id": "3", "type": "dense", "properties": {"units": 16}}
        ],
        "links": [
            ["l1", "1", 0, "2", 0],
            ["l2", "2", 0, "3", 0],
            ["l3", "3", 0, "2", 0]  # Cycle
        ]
    }

    with pytest.raises(KerasGraphError) as exc:
        KerasModelBuilder.build_model(cycle_graph)
    assert "Cycle detected" in str(exc.value)


def test_missing_input_node_error():
    no_input_graph = {
        "nodes": [
            {"id": "1", "type": "dense", "properties": {"units": 10}}
        ],
        "links": []
    }

    with pytest.raises(KerasGraphError) as exc:
        KerasModelBuilder.build_model(no_input_graph)
    assert "must have at least one Input node" in str(exc.value)


def test_sanitize_layer_name():
    used = set()
    name1 = KerasModelBuilder.sanitize_layer_name("Conv1D Özellik Çıkarıcı", "conv_fallback", used)
    assert name1 == "Conv1D_Ozellik_Cikarici"
    assert "Conv1D_Ozellik_Cikarici" in used

    # Duplicate should get suffix
    name2 = KerasModelBuilder.sanitize_layer_name("Conv1D Özellik Çıkarıcı", "conv_fallback", used)
    assert name2 == "Conv1D_Ozellik_Cikarici_1"

    # Turkish characters
    name3 = KerasModelBuilder.sanitize_layer_name("Birleşim Katmanı (Öncelikli)", "concat_fallback", used)
    assert name3 == "Birlesim_Katmani_Oncelikli"

    # Empty raw_name uses fallback
    name4 = KerasModelBuilder.sanitize_layer_name("", "fallback_dense", used)
    assert name4 == "fallback_dense"

    # None raw_name uses fallback
    name5 = KerasModelBuilder.sanitize_layer_name(None, "fallback_dense", used)
    assert name5 == "fallback_dense_1"


def test_custom_layer_naming_and_trainable_in_model_builder():
    graph = {
        "nodes": [
            {
                "id": "1",
                "type": "input",
                "properties": {"shape": "64, 1", "custom_name": "Giris_Katmani", "input_source": "sequence"}
            },
            {
                "id": "2",
                "type": "conv1d",
                "properties": {"filters": 8, "kernel_size": 3, "custom_name": "Conv1D_Ozellik_Cikarici", "trainable": False}
            },
            {
                "id": "3",
                "type": "global_maxpooling1d",
                "title": "Havuzlama_Katmani",
                "properties": {"trainable": True}
            },
            {
                "id": "4",
                "type": "dense",
                "properties": {"units": 2, "custom_name": "Siniflandirici_Cikisi", "activation": "softmax", "trainable": True}
            }
        ],
        "links": [
            ["l1", "1", 0, "2", 0],
            ["l2", "2", 0, "3", 0],
            ["l3", "3", 0, "4", 0]
        ]
    }

    model, summary = KerasModelBuilder.build_model(graph)
    assert isinstance(model, keras.Model)

    # Verify custom layer names in Keras
    layer_names = [l.name for l in model.layers]
    assert "Giris_Katmani" in layer_names
    assert "Conv1D_Ozellik_Cikarici" in layer_names
    assert "Havuzlama_Katmani" in layer_names
    assert "Siniflandirici_Cikisi" in layer_names

    # Verify trainable flags
    conv_layer = model.get_layer("Conv1D_Ozellik_Cikarici")
    assert conv_layer.trainable is False

    dense_layer = model.get_layer("Siniflandirici_Cikisi")
    assert dense_layer.trainable is True

    # Check summary items
    layers_dict = {l["layer_name"]: l for l in summary["layers"]}
    assert layers_dict["Conv1D_Ozellik_Cikarici"]["trainable"] is False
    assert layers_dict["Siniflandirici_Cikisi"]["trainable"] is True
    assert layers_dict["Giris_Katmani"]["input_source"] == "sequence"


def test_multi_branch_hybrid_model_with_concatenate_auto_flatten():
    # Multi-branch:
    # Branch 1 (Sequence): Input (64, 1) -> Conv1D (16 filters) -> MaxPooling1D (3D tensor output)
    # Branch 2 (Tabular): Input (8) -> Dense (16 units) (2D tensor output)
    # Merge: Concatenate (mixed ranks! 3D and 2D -> auto_flatten on Branch 1) -> Dense (2)
    graph = {
        "nodes": [
            {"id": "seq_in", "type": "input", "properties": {"shape": "64, 1", "input_source": "sequence", "custom_name": "Seq_In"}},
            {"id": "conv", "type": "conv1d", "properties": {"filters": 8, "kernel_size": 3, "custom_name": "CNN_Branch"}},
            {"id": "pool", "type": "maxpooling1d", "properties": {"pool_size": 2, "custom_name": "Pool_Branch"}},
            {"id": "tab_in", "type": "input", "properties": {"shape": "8", "input_source": "tabular", "custom_name": "Tab_In"}},
            {"id": "dense_tab", "type": "dense", "properties": {"units": 16, "custom_name": "Tab_Dense"}},
            {"id": "concat", "type": "concatenate", "properties": {"axis": -1, "custom_name": "Birlesim_Katmani"}},
            {"id": "out", "type": "dense", "properties": {"units": 2, "activation": "softmax", "custom_name": "Hybrid_Output"}}
        ],
        "links": [
            ["l1", "seq_in", 0, "conv", 0],
            ["l2", "conv", 0, "pool", 0],
            ["l3", "tab_in", 0, "dense_tab", 0],
            ["l4", "pool", 0, "concat", 0],
            ["l5", "dense_tab", 0, "concat", 1],
            ["l6", "concat", 0, "out", 0]
        ]
    }

    model, summary = KerasModelBuilder.build_model(graph)
    assert isinstance(model, keras.Model)
    assert len(model.inputs) == 2
    assert summary["output_shapes"][0] == [None, 2]

    # Verify that an auto_flatten layer was created between pool and concat
    auto_flatten_layers = [l for l in model.layers if "auto_flatten" in l.name]
    assert len(auto_flatten_layers) >= 1

    # Test forward pass with multi-input tensors
    x_seq = np.random.randn(4, 64, 1).astype(np.float32)
    x_tab = np.random.randn(4, 8).astype(np.float32)

    pred = model([x_seq, x_tab])
    assert pred.shape == (4, 2)
    assert np.allclose(np.sum(pred.numpy(), axis=1), 1.0, atol=1e-5)


def test_clustering_layer_and_idec_model_compilation():
    # IDEC Graph: Input -> Conv1D -> MaxPool -> Dense (Latent) -> Branch A: ClusteringLayer -> Output (Q)
    #                                                          -> Branch B: Dense -> Reshape -> Output (X_recon)
    graph = {
        "nodes": [
            {"id": "1", "type": "input", "properties": {"shape": "64, 1"}},
            {"id": "2", "type": "conv1d", "properties": {"filters": 8, "kernel_size": 3}},
            {"id": "3", "type": "flatten", "properties": {}},
            {"id": "4", "type": "dense", "properties": {"units": 16}},
            {"id": "5", "type": "clustering", "properties": {"n_clusters": 4}},
            {"id": "6", "type": "output", "properties": {"activation": "linear"}},
            {"id": "7", "type": "dense", "properties": {"units": 64}},
            {"id": "8", "type": "reshape", "properties": {"target_shape": "64, 1"}},
            {"id": "9", "type": "output", "properties": {"activation": "linear"}}
        ],
        "links": [
            ["l1", "1", 0, "2", 0],
            ["l2", "2", 0, "3", 0],
            ["l3", "3", 0, "4", 0],
            ["l4", "4", 0, "5", 0],
            ["l5", "5", 0, "6", 0],
            ["l6", "4", 0, "7", 0],
            ["l7", "7", 0, "8", 0],
            ["l8", "8", 0, "9", 0]
        ]
    }

    model, summary = KerasModelBuilder.build_model(graph)
    assert isinstance(model, keras.Model)
    assert len(model.outputs) == 2
    assert summary["output_shapes"][0] == [None, 4]
    assert summary["output_shapes"][1] == [None, 64, 1]

    # Verify automatic IDEC multi-output compile (dual losses: kld and mse)
    compiled = KerasModelBuilder.compile_model(model)
    assert isinstance(compiled.loss, (list, tuple)) or hasattr(compiled.loss, "__iter__")
    losses_list = list(compiled.loss)
    assert "kld" in losses_list
    assert "mse" in losses_list

    # Forward pass
    dummy = np.random.randn(3, 64, 1).astype(np.float32)
    preds = model(dummy)
    assert len(preds) == 2
    q_prob, x_recon = preds[0].numpy(), preds[1].numpy()
    assert q_prob.shape == (3, 4)
    assert x_recon.shape == (3, 64, 1)
    # Probabilities should sum to 1.0 along axis=1
    assert np.allclose(np.sum(q_prob, axis=1), 1.0, atol=1e-5)


def test_custom_layer_execution():
    # Input -> Custom Layer -> Dense
    graph = {
        "nodes": [
            {"id": "1", "type": "input", "properties": {"shape": "32"}},
            {"id": "2", "type": "custom_layer", "properties": {"class_name": "CustomSignalLayer", "units": 16, "activation": "relu"}},
            {"id": "3", "type": "dense", "properties": {"units": 2, "activation": "softmax"}}
        ],
        "links": [
            ["l1", "1", 0, "2", 0],
            ["l2", "2", 0, "3", 0]
        ]
    }

    model, summary = KerasModelBuilder.build_model(graph)
    assert isinstance(model, keras.Model)
    assert summary["output_shapes"][0] == [None, 2]

    dummy = np.random.randn(2, 32).astype(np.float32)
    out = model(dummy)
    assert out.shape == (2, 2)
    assert np.allclose(np.sum(out.numpy(), axis=1), 1.0, atol=1e-5)


def test_generate_functional_python_code_idec():
    graph = {
        "nodes": [
            {"id": "1", "type": "input", "properties": {"shape": "64, 1"}},
            {"id": "2", "type": "conv1d", "properties": {"filters": 8, "kernel_size": 3}},
            {"id": "3", "type": "flatten", "properties": {}},
            {"id": "4", "type": "dense", "properties": {"units": 16}},
            {"id": "5", "type": "clustering", "properties": {"n_clusters": 4}},
            {"id": "6", "type": "dense", "properties": {"units": 64}},
            {"id": "7", "type": "reshape", "properties": {"target_shape": "64, 1"}},
            {"id": "8", "type": "output", "properties": {"activation": "linear"}}
        ],
        "links": [
            ["l1", "1", 0, "2", 0],
            ["l2", "2", 0, "3", 0],
            ["l3", "3", 0, "4", 0],
            ["l4", "4", 0, "5", 0],
            ["l5", "4", 0, "6", 0],
            ["l6", "6", 0, "7", 0],
            ["l7", "7", 0, "8", 0]
        ]
    }

    code = KerasModelBuilder.generate_functional_python_code(
        graph_data=graph,
        model_name="Generated_IDEC_Model",
        task_type="classification"
    )
    assert "class ClusteringLayer" in code
    assert "build_Generated_IDEC_Model" in code
    assert "load_and_preprocess_dataset" in code
    assert "Input ID" in code
    assert "target_distribution" in code
    assert "KMeans" in code

    # Execute code in safe scope to verify no syntax or runtime errors
    exec_scope = {}
    exec(code, exec_scope)
    assert "build_Generated_IDEC_Model" in exec_scope
    built_model = exec_scope["build_Generated_IDEC_Model"]()
    assert isinstance(built_model, keras.Model)
    assert len(built_model.outputs) == 2


def test_generate_functional_python_code_hybrid():
    hybrid_graph = {
        "nodes": [
            {"id": "1", "type": "input", "properties": {"shape": "128, 1"}},
            {"id": "2", "type": "conv1d", "properties": {"filters": 8, "kernel_size": 5}},
            {"id": "3", "type": "global_averagepooling1d", "properties": {}},
            {"id": "4", "type": "dense", "properties": {"units": 16}},
            {"id": "5", "type": "input", "properties": {"shape": "8"}},
            {"id": "6", "type": "dense", "properties": {"units": 16}},
            {"id": "7", "type": "concatenate", "properties": {"axis": -1}},
            {"id": "8", "type": "dense", "properties": {"units": 4, "activation": "softmax"}},
            {"id": "9", "type": "output", "properties": {"activation": "softmax"}}
        ],
        "links": [
            ["l1", "1", 0, "2", 0],
            ["l2", "2", 0, "3", 0],
            ["l3", "3", 0, "4", 0],
            ["l4", "5", 0, "6", 0],
            ["l5", "4", 0, "7", 0],
            ["l6", "6", 0, "7", 1],
            ["l7", "7", 0, "8", 0],
            ["l8", "8", 0, "9", 0]
        ]
    }

    code = KerasModelBuilder.generate_functional_python_code(
        graph_data=hybrid_graph,
        model_name="Generated_Hybrid_Model",
        task_type="classification"
    )
    assert "build_Generated_Hybrid_Model" in code
    assert "Concatenate" in code

    exec_scope = {}
    exec(code, exec_scope)
    built_model = exec_scope["build_Generated_Hybrid_Model"]()
    assert isinstance(built_model, keras.Model)
    assert len(built_model.inputs) == 2


def test_multichannel_1d_cnn_derived_channels_building():
    # Input with 3 derived channels: raw, derivative_1, derivative_2
    graph = {
        "nodes": [
            {
                "id": "1",
                "type": "input",
                "properties": {
                    "shape": "512, 1",
                    "channels": ["raw", "derivative_1", "derivative_2"],
                    "custom_name": "MultiChannel_Input"
                }
            },
            {
                "id": "2",
                "type": "conv1d",
                "properties": {"filters": 16, "kernel_size": 5, "activation": "relu"}
            },
            {
                "id": "3",
                "type": "global_maxpooling1d",
                "properties": {}
            },
            {
                "id": "4",
                "type": "dense",
                "properties": {"units": 4, "activation": "softmax"}
            },
            {
                "id": "5",
                "type": "output",
                "properties": {"activation": "softmax", "target_source": "label_class"}
            }
        ],
        "links": [
            ["l1", "1", 0, "2", 0],
            ["l2", "2", 0, "3", 0],
            ["l3", "3", 0, "4", 0],
            ["l4", "4", 0, "5", 0]
        ]
    }

    model, summary = KerasModelBuilder.build_model(graph)
    assert isinstance(model, keras.Model)
    # Shape synchronized to (None, 512, 3)
    assert summary["input_shapes"][0] == [None, 512, 3]
    assert len(summary["input_configs"]) == 1
    assert summary["input_configs"][0]["channels"] == ["raw", "derivative_1", "derivative_2"]

    # Verify build_signal_channels produces exact (N, 512, 3)
    from app.services.signal_processing import build_signal_channels
    dummy_signal = np.random.randn(8, 512).astype(np.float32)
    ch_array = build_signal_channels(dummy_signal, channels=["raw", "derivative_1", "derivative_2"])
    assert ch_array.shape == (8, 512, 3)
    # Verify 1st and 2nd derivatives mathematically differ from raw
    assert not np.allclose(ch_array[:, :, 0], ch_array[:, :, 1])
    assert not np.allclose(ch_array[:, :, 1], ch_array[:, :, 2])

    pred = model(ch_array)
    assert pred.shape == (8, 4)


def test_separate_datasets_per_input_concatenate_graph():
    # 3 Separate Inputs (each bound to separate dataset_id) -> Concatenate(axis=-1) -> Conv1D -> Output
    graph = {
        "nodes": [
            {"id": "in_raw", "type": "input", "properties": {"shape": "256, 1", "dataset_id": "ds_raw", "custom_name": "Raw_Input"}},
            {"id": "in_d1", "type": "input", "properties": {"shape": "256, 1", "dataset_id": "ds_d1", "custom_name": "D1_Input"}},
            {"id": "in_d2", "type": "input", "properties": {"shape": "256, 1", "dataset_id": "ds_d2", "custom_name": "D2_Input"}},
            {"id": "concat", "type": "concatenate", "properties": {"axis": -1, "custom_name": "Concat_Channels"}},
            {"id": "conv", "type": "conv1d", "properties": {"filters": 16, "kernel_size": 3, "activation": "relu"}},
            {"id": "out", "type": "output", "properties": {"activation": "linear", "target_source": "region_labels", "dataset_id": "ds_target"}}
        ],
        "links": [
            ["l1", "in_raw", 0, "concat", 0],
            ["l2", "in_d1", 0, "concat", 1],
            ["l3", "in_d2", 0, "concat", 2],
            ["l4", "concat", 0, "conv", 0],
            ["l5", "conv", 0, "out", 0]
        ]
    }

    model, summary = KerasModelBuilder.build_model(graph)
    assert isinstance(model, keras.Model)
    assert len(model.inputs) == 3
    # Concatenation of three (None, 256, 1) along axis=-1 produces (None, 256, 3)
    concat_layer = model.get_layer("Concat_Channels")
    assert concat_layer.output.shape[2] == 3

    # Check input and output configs
    assert len(summary["input_configs"]) == 3
    assert summary["input_configs"][0]["dataset_id"] == "ds_raw"
    assert summary["input_configs"][1]["dataset_id"] == "ds_d1"
    assert summary["input_configs"][2]["dataset_id"] == "ds_d2"
    assert summary["output_configs"][0]["dataset_id"] == "ds_target"
    assert summary["output_configs"][0]["target_source"] == "region_labels"


def test_build_and_compile_lstm_autoencoder():
    seq_len = 32
    graph = {
        "nodes": [
            {"id": "1", "type": "keras/input", "properties": {"shape": f"{seq_len}, 1"}},
            {"id": "2", "type": "keras/lstm", "properties": {"units": 64, "return_sequences": True}},
            {"id": "3", "type": "keras/lstm", "properties": {"units": 32, "return_sequences": False}},
            {"id": "4", "type": "keras/repeat_vector", "properties": {"n": seq_len}},
            {"id": "5", "type": "keras/lstm", "properties": {"units": 32, "return_sequences": True}},
            {"id": "6", "type": "keras/lstm", "properties": {"units": 64, "return_sequences": True}},
            {"id": "7", "type": "keras/timedistributed", "properties": {"layer_type": "Dense", "units": 1, "activation": "linear"}},
            {"id": "8", "type": "keras/output", "properties": {"activation": "linear", "target_source": "reconstruction", "loss": "mse"}},
        ],
        "links": [
            ["l1", "1", 0, "2", 0],
            ["l2", "2", 0, "3", 0],
            ["l3", "3", 0, "4", 0],
            ["l4", "4", 0, "5", 0],
            ["l5", "5", 0, "6", 0],
            ["l6", "6", 0, "7", 0],
            ["l7", "7", 0, "8", 0],
        ],
    }

    model, summary = KerasModelBuilder.build_model(graph)
    assert isinstance(model, keras.Model)
    assert summary["input_shapes"][0] == [None, seq_len, 1]
    assert summary["output_shapes"][0] == [None, seq_len, 1]

    # Verify TimeDistributed wraps Dense(1, linear) so negative values aren't zeroed out
    td_layer = next(l for l in model.layers if isinstance(l, keras.layers.TimeDistributed))
    assert td_layer.layer.activation.__name__ == "linear"

    dummy = np.random.randn(4, seq_len, 1).astype(np.float32)
    out = model(dummy)
    assert out.shape == (4, seq_len, 1)

    compiled = KerasModelBuilder.compile_model(model, task_type="reconstruction")
    cfg = compiled.get_compile_config()
    assert cfg["loss"] == "mse"
    assert cfg["metrics"] == ["mae"]

    # Also verify generated Python code executes cleanly
    code = KerasModelBuilder.generate_functional_python_code(
        graph_data=graph,
        model_name="LSTM_Autoencoder",
        task_type="reconstruction"
    )
    assert "RepeatVector" in code
    assert "TimeDistributed" in code
    exec_scope = {}
    exec(code, exec_scope)
    built = exec_scope["build_LSTM_Autoencoder"]()
    assert tuple(built.output_shape) == (None, seq_len, 1)


def test_compile_model_reconstruction_regression_2d_output():
    # Regression / reconstruction with 2D output shape (None, 10) and (None, 1)
    # must NEVER compile with sparse_categorical_crossentropy or accuracy
    for out_units in (1, 10):
        for task in ("reconstruction", "regression"):
            graph = {
                "nodes": [
                    {"id": "1", "type": "keras/input", "properties": {"shape": "16"}},
                    {"id": "2", "type": "keras/dense", "properties": {"units": out_units, "activation": "linear"}},
                    {"id": "3", "type": "keras/output", "properties": {"activation": "linear", "target_source": "auto", "loss": "auto"}},
                ],
                "links": [
                    ["l1", "1", 0, "2", 0],
                    ["l2", "2", 0, "3", 0],
                ],
            }
            model, _ = KerasModelBuilder.build_model(graph)
            compiled = KerasModelBuilder.compile_model(model, loss="auto", task_type=task)
            cfg = compiled.get_compile_config()
            assert cfg["loss"] == "mse"
            assert cfg["metrics"] == ["mae"]


def test_new_and_exposed_1d_sequence_merge_attention_layers():
    # Branch A: Input(32, 8) -> Masking -> ZeroPadding1D -> Cropping1D -> DepthwiseConv1D
    #           -> SpatialDropout1D -> GroupNorm -> LeakyReLU -> ELU -> PReLU -> GaussianNoise -> Permute(2, 1) -> Permute(2, 1)
    # Branch B: Input(32, 8) -> Conv1D(8) -> Identity
    # Merge & Attention tests: Subtract, Maximum, Minimum, Attention, AdditiveAttention, Dot, Softmax
    graph = {
        "nodes": [
            {"id": "in1", "type": "keras/input", "properties": {"shape": "32, 8"}},
            {"id": "mask", "type": "keras/masking", "properties": {"mask_value": 0.0}},
            {"id": "zpad1", "type": "keras/zeropadding1d", "properties": {"padding": 1}},
            {"id": "crop1", "type": "keras/cropping1d", "properties": {"cropping": "1, 1"}},
            {"id": "dw1", "type": "keras/depthwise_conv1d", "properties": {"kernel_size": 3, "padding": "same", "activation": "relu"}},
            {"id": "sdrop1", "type": "keras/spatial_dropout1d", "properties": {"rate": 0.1}},
            {"id": "gn", "type": "keras/group_norm", "properties": {"groups": 4, "axis": -1}},
            {"id": "lrelu", "type": "keras/leaky_relu", "properties": {"negative_slope": 0.2}},
            {"id": "elu", "type": "keras/elu", "properties": {"alpha": 1.0}},
            {"id": "prelu", "type": "keras/prelu", "properties": {}},
            {"id": "gnoise", "type": "keras/gaussian_noise", "properties": {"stddev": 0.05}},
            {"id": "gdrop", "type": "keras/gaussian_dropout", "properties": {"rate": 0.1}},
            {"id": "perm1", "type": "keras/permute", "properties": {"dims": "2, 1"}},
            {"id": "perm2", "type": "keras/permute", "properties": {"dims": "2, 1"}},
            {"id": "ident", "type": "keras/identity", "properties": {}},
            {"id": "sub", "type": "keras/subtract", "properties": {}},
            {"id": "maxi", "type": "keras/maximum", "properties": {}},
            {"id": "mini", "type": "keras/minimum", "properties": {}},
            {"id": "att", "type": "keras/attention", "properties": {"use_scale": True}},
            {"id": "aatt", "type": "keras/additive_attention", "properties": {"use_scale": True}},
            {"id": "dot", "type": "keras/dot", "properties": {"axes": -1}},
            {"id": "smax", "type": "keras/softmax", "properties": {"axis": -1}},
            {"id": "flat", "type": "keras/flatten", "properties": {}},
            {"id": "out", "type": "keras/output", "properties": {"activation": "linear"}},
        ],
        "links": [
            ["l1", "in1", 0, "mask", 0],
            ["l2", "mask", 0, "zpad1", 0],
            ["l3", "zpad1", 0, "crop1", 0],
            ["l4", "crop1", 0, "dw1", 0],
            ["l5", "dw1", 0, "sdrop1", 0],
            ["l6", "sdrop1", 0, "gn", 0],
            ["l7", "gn", 0, "lrelu", 0],
            ["l8", "lrelu", 0, "elu", 0],
            ["l9", "elu", 0, "prelu", 0],
            ["l10", "prelu", 0, "gnoise", 0],
            ["l11", "gnoise", 0, "gdrop", 0],
            ["l12", "gdrop", 0, "perm1", 0],
            ["l13", "perm1", 0, "perm2", 0],
            ["l14", "in1", 0, "ident", 0],
            ["l15", "perm2", 0, "sub", 0],
            ["l16", "ident", 0, "sub", 1],
            ["l17", "sub", 0, "maxi", 0],
            ["l18", "ident", 0, "maxi", 1],
            ["l19", "maxi", 0, "mini", 0],
            ["l20", "ident", 0, "mini", 1],
            ["l21", "mini", 0, "att", 0],
            ["l22", "ident", 0, "att", 1],
            ["l23", "att", 0, "aatt", 0],  # 1-input self-attention test
            ["l24", "aatt", 0, "dot", 0],
            ["l25", "ident", 0, "dot", 1],
            ["l26", "dot", 0, "smax", 0],
            ["l27", "smax", 0, "flat", 0],
            ["l28", "flat", 0, "out", 0],
        ],
    }

    model, summary = KerasModelBuilder.build_model(graph)
    assert isinstance(model, keras.Model)
    assert summary["output_shapes"][0] == [None, 32 * 32]

    dummy = np.random.randn(2, 32, 8).astype(np.float32)
    out = model(dummy)
    assert out.shape == (2, 32 * 32)

    # Verify Python code export covers all these layers and executes cleanly
    code = KerasModelBuilder.generate_functional_python_code(graph, model_name="NewLayers1D")
    for expected in ("Masking", "ZeroPadding1D", "Cropping1D", "DepthwiseConv1D", "SpatialDropout1D", "GroupNormalization", "LeakyReLU", "ELU", "PReLU", "GaussianNoise", "GaussianDropout", "Permute", "Identity", "Subtract", "Maximum", "Minimum", "Attention", "AdditiveAttention", "Dot", "Softmax"):
        assert expected in code
    exec_scope = {}
    exec(code, exec_scope)
    built = exec_scope["build_NewLayers1D"]()
    assert tuple(built.output_shape) == (None, 32 * 32)


def test_new_and_exposed_2d_and_embedding_layers():
    # 2D image/spectrogram pipeline + Embedding pipeline
    graph_2d = {
        "nodes": [
            {"id": "in", "type": "keras/input", "properties": {"shape": "16, 16, 4"}},
            {"id": "zpad2", "type": "keras/zeropadding2d", "properties": {"padding": 1}},
            {"id": "crop2", "type": "keras/cropping2d", "properties": {"cropping": "1, 1"}},
            {"id": "sep2", "type": "keras/separable_conv2d", "properties": {"filters": 8, "kernel_size": 3, "padding": "same"}},
            {"id": "dw2", "type": "keras/depthwise_conv2d", "properties": {"kernel_size": 3, "padding": "same"}},
            {"id": "sdrop2", "type": "keras/spatial_dropout2d", "properties": {"rate": 0.1}},
            {"id": "mp2", "type": "keras/maxpooling2d", "properties": {"pool_size": 2}},
            {"id": "ap2", "type": "keras/averagepooling2d", "properties": {"pool_size": 2}},
            {"id": "up2", "type": "keras/upsampling2d", "properties": {"size": 2}},
            {"id": "deconv2", "type": "keras/conv2d_transpose", "properties": {"filters": 4, "kernel_size": 3, "strides": 2, "padding": "same"}},
            {"id": "gmp2", "type": "keras/global_maxpooling2d", "properties": {}},
            {"id": "gap2", "type": "keras/global_averagepooling2d", "properties": {}},
            {"id": "concat", "type": "keras/concatenate", "properties": {"axis": -1}},
            {"id": "out", "type": "keras/output", "properties": {"activation": "linear"}},
        ],
        "links": [
            ["l1", "in", 0, "zpad2", 0],
            ["l2", "zpad2", 0, "crop2", 0],
            ["l3", "crop2", 0, "sep2", 0],
            ["l4", "sep2", 0, "dw2", 0],
            ["l5", "dw2", 0, "sdrop2", 0],
            ["l6", "sdrop2", 0, "mp2", 0],
            ["l7", "mp2", 0, "ap2", 0],
            ["l8", "ap2", 0, "up2", 0],
            ["l9", "up2", 0, "deconv2", 0],
            ["l10", "deconv2", 0, "gmp2", 0],
            ["l11", "deconv2", 0, "gap2", 0],
            ["l12", "gmp2", 0, "concat", 0],
            ["l13", "gap2", 0, "concat", 1],
            ["l14", "concat", 0, "out", 0],
        ],
    }

    model_2d, summary_2d = KerasModelBuilder.build_model(graph_2d)
    assert summary_2d["output_shapes"][0] == [None, 8]
    out_2d = model_2d(np.random.randn(2, 16, 16, 4).astype(np.float32))
    assert out_2d.shape == (2, 8)

    code_2d = KerasModelBuilder.generate_functional_python_code(graph_2d, model_name="NewLayers2D")
    for expected in ("ZeroPadding2D", "Cropping2D", "SeparableConv2D", "DepthwiseConv2D", "SpatialDropout2D", "MaxPooling2D", "AveragePooling2D", "UpSampling2D", "Conv2DTranspose", "GlobalMaxPooling2D", "GlobalAveragePooling2D"):
        assert expected in code_2d
    scope_2d = {}
    exec(code_2d, scope_2d)
    assert tuple(scope_2d["build_NewLayers2D"]().output_shape) == (None, 8)

    # Embedding layer test
    graph_emb = {
        "nodes": [
            {"id": "1", "type": "keras/input", "properties": {"shape": "10"}},
            {"id": "2", "type": "keras/embedding", "properties": {"input_dim": 50, "output_dim": 12}},
            {"id": "3", "type": "keras/global_averagepooling1d", "properties": {}},
        ],
        "links": [["l1", "1", 0, "2", 0], ["l2", "2", 0, "3", 0]],
    }
    model_emb, summary_emb = KerasModelBuilder.build_model(graph_emb)
    assert summary_emb["output_shapes"][0] == [None, 12]
    emb_out = model_emb(np.random.randint(0, 50, size=(3, 10)))
    assert emb_out.shape == (3, 12)


def test_custom_layer_auto_detection_and_kwargs_preservation():
    custom_code = '''
from keras import layers

class GainScaleLayer(layers.Layer):
    def __init__(self, scale=1.0, **kwargs):
        super().__init__(**kwargs)
        self.scale = float(scale)

    def call(self, inputs):
        return inputs * self.scale

    def compute_output_shape(self, input_shape):
        return input_shape
'''
    # Deliberately set stale class_name='CustomSignalLayer' and extraneous default props (units, activation)
    graph = {
        "nodes": [
            {"id": "1", "type": "keras/input", "properties": {"shape": "8"}},
            {
                "id": "2",
                "type": "keras/custom_layer",
                "properties": {
                    "class_name": "CustomSignalLayer",
                    "units": 32,
                    "activation": "relu",
                    "scale": 3.5,
                    "code": custom_code,
                },
            },
        ],
        "links": [["l1", "1", 0, "2", 0]],
    }

    model, summary = KerasModelBuilder.build_model(graph)
    assert summary["output_shapes"][0] == [None, 8]
    out = model(np.ones((2, 8), dtype=np.float32)).numpy()
    assert np.allclose(out, 3.5)

    # Verify generated Python code also resolves GainScaleLayer and preserves scale=3.5
    py_code = KerasModelBuilder.generate_functional_python_code(graph, model_name="CustomScaleModel")
    assert "GainScaleLayer(scale=3.5" in py_code
    exec_scope = {}
    exec(py_code, exec_scope)
    built = exec_scope["build_CustomScaleModel"]()
    assert np.allclose(built(np.ones((2, 8), dtype=np.float32)).numpy(), 3.5)

    # Invalid code with no layers.Layer subclass must raise KerasGraphError (not silently fall back to Dense)
    bad_graph = {
        "nodes": [
            {"id": "1", "type": "keras/input", "properties": {"shape": "8"}},
            {
                "id": "2",
                "type": "keras/custom_layer",
                "properties": {"class_name": "MissingLayer", "code": "helper_var = 42"},
            },
        ],
        "links": [["l1", "1", 0, "2", 0]],
    }
    with pytest.raises(KerasGraphError) as exc:
        KerasModelBuilder.build_model(bad_graph)
    assert "not found" in str(exc.value)


def test_put_update_model_endpoint():
    from fastapi.testclient import TestClient
    from app.main import app
    from app.core.database import init_database, ensure_default_project
    from app.core.config import resolve_storage_path

    init_database()
    ensure_default_project()

    with TestClient(app) as client:
        # 1. Create a fresh project to isolate list ordering checks
        proj_res = client.post("/api/projects", json={"name": "Update Test Project", "description": "PUT tests"})
        assert proj_res.status_code == 200
        proj_id = proj_res.json()["id"]

        initial_graph = {
            "nodes": [
                {"id": "1", "type": "keras/input", "properties": {"shape": "32, 1"}},
                {"id": "2", "type": "keras/flatten", "properties": {}},
                {"id": "3", "type": "keras/dense", "properties": {"units": 4, "activation": "softmax"}},
                {"id": "4", "type": "keras/output", "properties": {"activation": "softmax"}},
            ],
            "links": [
                ["l1", "1", 0, "2", 0],
                ["l2", "2", 0, "3", 0],
                ["l3", "3", 0, "4", 0],
            ],
        }

        build_res = client.post("/api/models/build", json={
            "project_id": proj_id,
            "name": "Initial Model",
            "task_type": "classification",
            "optimizer": "adam",
            "learning_rate": 0.001,
            "graph": initial_graph,
        })
        assert build_res.status_code == 200
        model_id = build_res.json()["model_id"]
        orig_params = build_res.json()["summary"]["total_params"]

        # Create a second model so active_model_id moves to second_id
        second_res = client.post("/api/models/build", json={
            "project_id": proj_id,
            "name": "Second Model",
            "task_type": "classification",
            "graph": initial_graph,
        })
        assert second_res.status_code == 200
        second_id = second_res.json()["model_id"]

        # 2. Update the first model via PUT /api/models/{model_id}
        updated_graph = {
            "nodes": [
                {"id": "1", "type": "keras/input", "properties": {"shape": "32, 1"}},
                {"id": "2", "type": "keras/lstm", "properties": {"units": 16, "return_sequences": False}},
                {"id": "3", "type": "keras/repeat_vector", "properties": {"n": 32}},
                {"id": "4", "type": "keras/lstm", "properties": {"units": 16, "return_sequences": True}},
                {"id": "5", "type": "keras/timedistributed", "properties": {"units": 1, "activation": "linear"}},
                {"id": "6", "type": "keras/output", "properties": {"activation": "linear", "target_source": "reconstruction", "loss": "mse"}},
            ],
            "links": [
                ["l1", "1", 0, "2", 0],
                ["l2", "2", 0, "3", 0],
                ["l3", "3", 0, "4", 0],
                ["l4", "4", 0, "5", 0],
                ["l5", "5", 0, "6", 0],
            ],
        }

        put_res = client.put(f"/api/models/{model_id}", json={
            "name": "Updated LSTM-AE Model",
            "task_type": "reconstruction",
            "optimizer": "adamw",
            "learning_rate": 0.0005,
            "graph": updated_graph,
        })
        assert put_res.status_code == 200
        put_data = put_res.json()
        assert put_data["model_id"] == model_id
        assert put_data["name"] == "Updated LSTM-AE Model"
        assert put_data["task_type"] == "reconstruction"
        assert put_data["optimizer"] == "adamw"
        assert np.isclose(put_data["learning_rate"], 0.0005)
        assert put_data["summary"]["output_shapes"][0] == [None, 32, 1]
        assert put_data["summary"]["total_params"] != orig_params

        # 3. Verify DB row via GET /api/models/{model_id}
        get_res = client.get(f"/api/models/{model_id}")
        assert get_res.status_code == 200
        get_data = get_res.json()
        assert get_data["name"] == "Updated LSTM-AE Model"
        assert get_data["task_type"] == "reconstruction"
        assert len(get_data["graph"]["nodes"]) == 6

        # 4. Verify list endpoint includes updated_at and orders updated model first
        list_res = client.get(f"/api/models/list/{proj_id}")
        assert list_res.status_code == 200
        listed = list_res.json()
        assert listed[0]["id"] == model_id
        assert "updated_at" in listed[0] and listed[0]["updated_at"] is not None

        # 5. Verify project active_model_id was updated back to model_id
        proj_get = client.get(f"/api/projects/{proj_id}").json()
        assert proj_get["active_model_id"] == model_id

        # 6. Verify saved .keras file on disk reflects updated architecture, optimizer, lr, and loss
        weights_path = resolve_storage_path(put_data["weights_path"])
        assert weights_path.exists()
        loaded_keras = keras.models.load_model(str(weights_path))
        assert tuple(loaded_keras.output_shape) == (None, 32, 1)
        compile_cfg = loaded_keras.get_compile_config()
        assert compile_cfg["loss"] == "mse"
        assert compile_cfg["optimizer"]["class_name"] == "AdamW"
        assert np.isclose(float(loaded_keras.optimizer.learning_rate.numpy()), 0.0005, atol=1e-6)

        # 7. Verify PUT with ClusteringLayer forces task_type = 'idec_clustering'
        idec_graph = {
            "nodes": [
                {"id": "1", "type": "keras/input", "properties": {"shape": "32, 1"}},
                {"id": "2", "type": "keras/flatten", "properties": {}},
                {"id": "3", "type": "keras/dense", "properties": {"units": 8}},
                {"id": "4", "type": "keras/clustering", "properties": {"n_clusters": 3}},
                {"id": "5", "type": "keras/output", "properties": {"activation": "linear"}},
                {"id": "6", "type": "keras/dense", "properties": {"units": 32}},
                {"id": "7", "type": "keras/reshape", "properties": {"target_shape": "32, 1"}},
                {"id": "8", "type": "keras/output", "properties": {"activation": "linear"}},
            ],
            "links": [
                ["l1", "1", 0, "2", 0],
                ["l2", "2", 0, "3", 0],
                ["l3", "3", 0, "4", 0],
                ["l4", "4", 0, "5", 0],
                ["l5", "3", 0, "6", 0],
                ["l6", "6", 0, "7", 0],
                ["l7", "7", 0, "8", 0],
            ],
        }
        put_idec = client.put(f"/api/models/{model_id}", json={
            "name": "Updated IDEC Model",
            "task_type": "classification",
            "graph": idec_graph,
        })
        assert put_idec.status_code == 200
        assert put_idec.json()["task_type"] == "idec_clustering"


def test_nn_builder_wizard_palette_and_modal_markup():
    from fastapi.testclient import TestClient
    from app.main import app

    with TestClient(app) as client:
        nn_html = client.get("/nn-builder").text
        wf_html = client.get("/workflow-builder").text

        # 1A: Only one visible Architecture Wizard trigger in nn_builder, none in workflow_builder
        assert nn_html.count("onclick=\"openWizardModal()\"") == 1
        assert "btn-wizard" not in nn_html
        assert "e.key === \"w\"" not in nn_html
        assert "Open Architecture Wizard" not in wf_html
        assert 'data-type="lstm_ae"' in nn_html

        # 1B: Build modal dual-action buttons & explicit state
        assert 'id="build-modal-update-btn"' in nn_html
        assert 'id="build-modal-save-copy-btn"' in nn_html
        assert 'id="build-modal-create-btn"' in nn_html
        assert "let currentLoadedModelId = null;" in nn_html

        # 1C: Palette search box & exposed/new layers
        assert 'id="palette-layer-search"' in nn_html
        for layer_key in (
            "embedding", "maxpooling2d", "averagepooling2d", "global_maxpooling2d",
            "global_averagepooling2d", "zeropadding1d", "zeropadding2d", "upsampling2d",
            "attention", "identity", "repeat_vector", "masking", "cropping1d",
            "depthwise_conv1d", "spatial_dropout1d", "conv2d_transpose", "separable_conv2d",
            "depthwise_conv2d", "cropping2d", "spatial_dropout2d", "permute",
            "gaussian_noise", "gaussian_dropout", "group_norm", "leaky_relu", "elu",
            "prelu", "softmax", "subtract", "maximum", "minimum", "additive_attention"
        ):
            assert f"addLayerNode('{layer_key}')" in nn_html



