"""
MCP tools for SignalML visual workflow graph catalog, validation, execution, and persistence.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from mcp.server.fastmcp import FastMCP

from app.api import workflow as api_workflow
from app.mcp.helpers import (
    CREATE_ANNOTATIONS,
    DESTRUCTIVE_ANNOTATIONS,
    READ_ONLY_ANNOTATIONS,
    UPDATE_ANNOTATIONS,
    register_tool,
    run_sync,
    unwrap_response_data,
)
from app.services.node_engine import NodeEngine


def register_workflow_tools(mcp: FastMCP) -> None:
    """Registers visual workflow catalog, validation, execution, and CRUD tools."""

    async def get_workflow_node_catalog() -> Dict[str, Any]:
        """Returns the catalog of supported workflow node types, typed ports, and parameters."""
        return await run_sync(NodeEngine.get_node_catalog)

    async def validate_workflow_graph(graph: Dict[str, Any]) -> Dict[str, Any]:
        """Validates a workflow DAG for cycles and typed port compatibility."""
        return await run_sync(lambda: NodeEngine.validate_graph(graph).model_dump())

    async def save_workflow(
        project_id: str,
        graph: Dict[str, Any],
        name: str = "Saved Workflow",
        workflow_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Saves or updates a workflow graph definition without executing it."""
        payload: Dict[str, Any] = {
            "project_id": project_id,
            "graph": graph,
            "name": name,
        }
        if workflow_id:
            payload["workflow_id"] = workflow_id
        return await run_sync(lambda: unwrap_response_data(api_workflow.save_workflow(payload)))

    async def execute_workflow(
        project_id: str,
        graph: Dict[str, Any],
        name: str = "Workflow Run",
        workflow_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Executes a workflow DAG step by step and persists the run."""
        payload: Dict[str, Any] = {
            "project_id": project_id,
            "graph": graph,
            "name": name,
        }
        if workflow_id:
            payload["workflow_id"] = workflow_id
        return await run_sync(lambda: unwrap_response_data(api_workflow.execute_workflow(payload)))

    async def list_workflows(project_id: str) -> List[Dict[str, Any]]:
        """Lists saved workflows for a project."""
        return await run_sync(lambda: unwrap_response_data(api_workflow.list_workflows(project_id)))

    async def get_workflow(workflow_id: str) -> Dict[str, Any]:
        """Retrieves a saved workflow's graph definition and last run results."""
        return await run_sync(lambda: unwrap_response_data(api_workflow.get_workflow(workflow_id)))

    async def delete_workflow(workflow_id: str) -> Dict[str, Any]:
        """Deletes a saved workflow."""
        return await run_sync(lambda: unwrap_response_data(api_workflow.delete_workflow(workflow_id)))

    register_tool(mcp, get_workflow_node_catalog, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, validate_workflow_graph, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, save_workflow, annotations=UPDATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, execute_workflow, annotations=CREATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, list_workflows, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, get_workflow, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, delete_workflow, annotations=DESTRUCTIVE_ANNOTATIONS, mutating=True)
