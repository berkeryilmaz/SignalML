"""
Tool registry aggregator for the SignalML MCP Server.
"""

from mcp.server.fastmcp import FastMCP

from app.mcp.tools.clustering_tools import register_clustering_and_analysis_tools
from app.mcp.tools.data_tools import register_data_tools
from app.mcp.tools.feature_tools import register_feature_tools
from app.mcp.tools.lineage_tools import register_lineage_tools
from app.mcp.tools.model_tools import register_model_tools
from app.mcp.tools.signal_tools import register_signal_tools
from app.mcp.tools.system_projects import register_system_and_project_tools
from app.mcp.tools.training_tools import register_training_tools
from app.mcp.tools.workflow_tools import register_workflow_tools


def register_all_tools(mcp: FastMCP) -> None:
    """Registers all SignalML domain tools onto the given FastMCP server."""
    register_system_and_project_tools(mcp)
    register_data_tools(mcp)
    register_signal_tools(mcp)
    register_model_tools(mcp)
    register_training_tools(mcp)
    register_feature_tools(mcp)
    register_clustering_and_analysis_tools(mcp)
    register_lineage_tools(mcp)
    register_workflow_tools(mcp)
