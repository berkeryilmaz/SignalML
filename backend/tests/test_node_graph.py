import pytest
from app.services.node_engine import NODE_CATALOG, NodeEngine, are_types_compatible
from app.schemas.node import PortType, NodeGraph, NodeDefinition, GraphLink


def test_port_type_compatibility():
    assert are_types_compatible(PortType.SIGNAL, PortType.SIGNAL)
    assert are_types_compatible(PortType.SIGNAL, PortType.FEATURE_MATRIX)
    assert are_types_compatible(PortType.FEATURE_MATRIX, PortType.SIGNAL)
    assert are_types_compatible(PortType.PCA_COORDINATES, PortType.FEATURE_MATRIX)
    assert are_types_compatible(PortType.CLUSTER_RESULTS, PortType.LABEL_ARRAY)
    assert are_types_compatible(PortType.SIGNAL, PortType.ANY)
    assert are_types_compatible(PortType.ANY, PortType.TENSOR)

    # Incompatible
    assert not are_types_compatible(PortType.MODEL, PortType.SIGNAL)
    assert not are_types_compatible(PortType.MODEL, PortType.FEATURE_MATRIX)
    assert not are_types_compatible(PortType.SIGNAL, PortType.MODEL)
    assert not are_types_compatible(PortType.DATASET, PortType.SIGNAL)
    assert not are_types_compatible(PortType.CLUSTER_RESULTS, PortType.SIGNAL)


def test_node_catalog_contains_all_model_and_clustering_nodes():
    expected = {
        "data_source",
        "csv_parser",
        "save_dataset",
        "nn_model",
        "model_train",
        "model_predict",
        "model_evaluate",
        "feature_extractor",
        "clustering_kmeans",
        "clustering_dbscan",
        "clustering_hdbscan",
        "clustering_optics",
        "clustering_idec",
        "pca_analysis",
        "signal_export",
    }
    assert expected.issubset(set(NODE_CATALOG.keys()))


def test_end_to_end_model_pipeline_validation():
    graph = {
        "nodes": [
            {"id": "1", "type": "data_source"},
            {"id": "2", "type": "csv_parser"},
            {"id": "3", "type": "normalize"},
            {"id": "4", "type": "model_train"},
            {"id": "5", "type": "feature_extractor"},
            {"id": "6", "type": "clustering_hdbscan"},
            {"id": "7", "type": "model_predict"},
            {"id": "8", "type": "signal_export"},
        ],
        "links": [
            ["l1", "1", 0, "2", 0],
            ["l2", "2", 0, "3", 0],
            ["l3", "3", 0, "4", 0],
            ["l4", "2", 1, "4", 1],
            ["l5", "4", 0, "5", 0],
            ["l6", "3", 0, "5", 1],
            ["l7", "5", 0, "6", 0],
            ["l8", "4", 0, "7", 0],
            ["l9", "3", 0, "7", 1],
            ["l10", "7", 0, "8", 0],
        ],
    }
    result = NodeEngine.validate_graph(graph)
    assert result.valid is True
    assert len(result.errors) == 0
    assert result.execution_order.index("4") < result.execution_order.index("5")
    assert result.execution_order.index("5") < result.execution_order.index("6")


def test_valid_dag_execution_order():
    graph_dict = {
        "nodes": [
            {"id": "1", "type": "data_source", "inputs": [], "outputs": [{"name": "dataset", "type": "Dataset"}]},
            {"id": "2", "type": "csv_parser", "inputs": [{"name": "raw_data", "type": "Dataset"}], "outputs": [{"name": "signals", "type": "Signal"}]},
            {"id": "3", "type": "fixed_length", "inputs": [{"name": "signals", "type": "Signal"}], "outputs": [{"name": "signals", "type": "Signal"}]},
            {"id": "4", "type": "signal_export", "inputs": [{"name": "signals", "type": "Signal"}], "outputs": []}
        ],
        "links": [
            ["l1", "1", 0, "2", 0, "Dataset"],
            ["l2", "2", 0, "3", 0, "Signal"],
            ["l3", "3", 0, "4", 0, "Signal"]
        ]
    }

    result = NodeEngine.validate_graph(graph_dict)
    assert result.valid is True
    assert result.execution_order == ["1", "2", "3", "4"]
    assert len(result.errors) == 0


def test_cycle_detection():
    # 1 -> 2 -> 3 -> 1 (Cycle!)
    cyclic_graph = {
        "nodes": [
            {"id": "1", "type": "fixed_length", "inputs": [{"name": "in", "type": "Signal"}], "outputs": [{"name": "out", "type": "Signal"}]},
            {"id": "2", "type": "normalize", "inputs": [{"name": "in", "type": "Signal"}], "outputs": [{"name": "out", "type": "Signal"}]},
            {"id": "3", "type": "fixed_length", "inputs": [{"name": "in", "type": "Signal"}], "outputs": [{"name": "out", "type": "Signal"}]}
        ],
        "links": [
            ["l1", "1", 0, "2", 0, "Signal"],
            ["l2", "2", 0, "3", 0, "Signal"],
            ["l3", "3", 0, "1", 0, "Signal"]
        ]
    }

    result = NodeEngine.validate_graph(cyclic_graph)
    assert result.valid is False
    assert any("Cycle detected" in err for err in result.errors)


def test_invalid_type_connection():
    bad_type_graph = {
        "nodes": [
            {"id": "1", "type": "nn_model", "inputs": [], "outputs": [{"name": "model", "type": "Model"}]},
            {"id": "2", "type": "signal_export", "inputs": [{"name": "signals", "type": "Signal"}], "outputs": []}
        ],
        "links": [
            ["l1", "1", 0, "2", 0, "Model"]
        ]
    }

    result = NodeEngine.validate_graph(bad_type_graph)
    assert result.valid is False
    assert any("Type mismatch" in err for err in result.errors)
