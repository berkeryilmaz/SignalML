"""
MCP Resource definitions for the SignalML MCP Server.

Exposes read-only JSON resources (`signalml://...`) covering system health,
projects, datasets, neural network models, clustering schemas, workflow node
catalogs, and signal processing pipeline operations.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict

from mcp.server.fastmcp import FastMCP

from app.api import analysis as api_analysis
from app.api import models as api_models
from app.api import projects as api_projects
from app.core import config as app_config
from app.mcp.helpers import (
    SIGNAL_PIPELINE_OPERATIONS,
    is_read_only_mode,
    run_sync,
    sanitize_result,
    unwrap_response_data,
)
from app.services.data_manager import DataManager
from app.services.feature_extraction import FeatureExtractor
from app.services.node_engine import NodeEngine


def _serialize_json(data: Any) -> str:
    """Sanitizes and serializes resource data as strict JSON."""
    return json.dumps(
        sanitize_result(data),
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )


def _get_health_payload() -> Dict[str, Any]:
    """Collects runtime health, TensorFlow/GPU availability, and MCP mode flags."""
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    return {
        "status": "healthy",
        "tensorflow_version": tf.__version__,
        "gpu_available": len(gpus) > 0,
        "gpu_devices": [g.name for g in gpus],
        "storage_writable": os.access(str(app_config.STORAGE_DIR), os.W_OK),
        "storage_dir": str(app_config.STORAGE_DIR),
        "data_dir": str(app_config.DATA_DIR),
        "read_only_mode": is_read_only_mode(),
        "mcp_enabled": True,
    }


def register_resources(mcp: FastMCP) -> None:
    """Registers all SignalML MCP resources onto the given FastMCP server."""

    @mcp.resource(
        "signalml://health",
        name="system_health",
        title="System Health",
        description="System health, TensorFlow/GPU status, storage paths, and MCP mode flags.",
        mime_type="application/json",
    )
    async def get_health_resource() -> str:
        data = await run_sync(_get_health_payload)
        return _serialize_json(data)

    @mcp.resource(
        "signalml://projects",
        name="projects_list",
        title="Projects List",
        description="List of all SignalML projects ordered by last update.",
        mime_type="application/json",
    )
    async def list_projects_resource() -> str:
        data = await run_sync(api_projects.list_projects)
        return _serialize_json(data)

    @mcp.resource(
        "signalml://projects/{project_id}",
        name="project_detail",
        title="Project Detail",
        description="Detailed project metadata including linked datasets, models, workflows, and recent training runs.",
        mime_type="application/json",
    )
    async def get_project_resource(project_id: str) -> str:
        data = await run_sync(api_projects.get_project, project_id)
        return _serialize_json(data)

    @mcp.resource(
        "signalml://datasets/{dataset_id}/schema",
        name="dataset_io_schema",
        title="Dataset IO Schema",
        description="Dataset IO schema reporting sample counts, sequence dimensions, tabular features, and target classes.",
        mime_type="application/json",
    )
    async def get_dataset_schema_resource(dataset_id: str) -> str:
        data = await run_sync(DataManager.get_dataset_io_schema, dataset_id)
        return _serialize_json(data)

    @mcp.resource(
        "signalml://datasets/{dataset_id}/preview",
        name="dataset_preview",
        title="Dataset Preview",
        description="Bounded preview of dataset rows (first 10 rows), column schema, waveforms, and summary stats.",
        mime_type="application/json",
    )
    async def get_dataset_preview_resource(dataset_id: str) -> str:
        data = await run_sync(DataManager.get_preview, dataset_id, offset=0, max_rows=10)
        return _serialize_json(data)

    @mcp.resource(
        "signalml://models/{model_id}",
        name="model_detail",
        title="Model Detail",
        description="Model architecture graph, layer summary, and metadata for a saved Keras model.",
        mime_type="application/json",
    )
    async def get_model_resource(model_id: str) -> str:
        data = await run_sync(lambda: unwrap_response_data(api_models.get_model(model_id)))
        return _serialize_json(data)

    @mcp.resource(
        "signalml://models/{model_id}/layers",
        name="model_layers",
        title="Model Layers",
        description="Inspectable layer list (names, types, custom titles, and output shapes) for a saved model.",
        mime_type="application/json",
    )
    async def get_model_layers_resource(model_id: str) -> str:
        data = await run_sync(FeatureExtractor.get_model_layers, model_id)
        return _serialize_json(data)

    @mcp.resource(
        "signalml://clusterings/{clustering_id}/schema",
        name="clustering_analysis_schema",
        title="Clustering Analysis Schema",
        description="Column schema, types, distinct values, and metrics for a sample-aligned clustering analysis table.",
        mime_type="application/json",
    )
    async def get_clustering_schema_resource(clustering_id: str) -> str:
        data = await run_sync(
            lambda: unwrap_response_data(api_analysis.get_clustering_analysis_schema(clustering_id))
        )
        return _serialize_json(data)

    @mcp.resource(
        "signalml://workflows/catalog",
        name="workflow_node_catalog",
        title="Workflow Node Catalog",
        description="Full catalog of available SignalML visual workflow DAG nodes, ports, and parameters.",
        mime_type="application/json",
    )
    async def get_workflow_catalog_resource() -> str:
        data = await run_sync(NodeEngine.get_node_catalog)
        return _serialize_json(data)

    @mcp.resource(
        "signalml://signals/operations",
        name="signal_pipeline_operations",
        title="Signal Pipeline Operations",
        description="Supported 1D signal preprocessing operations, aliases, categories, and parameter schemas.",
        mime_type="application/json",
    )
    async def get_signal_operations_resource() -> str:
        data = await run_sync(lambda: SIGNAL_PIPELINE_OPERATIONS)
        return _serialize_json(data)
