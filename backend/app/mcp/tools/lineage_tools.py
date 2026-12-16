"""
MCP tools for SignalML Research Flow DAG, Entity Provenance/Lineage, and Raw Signal Export.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from mcp.server.fastmcp import FastMCP

from app.core import config as app_config
from app.mcp.helpers import (
    CREATE_ANNOTATIONS,
    READ_ONLY_ANNOTATIONS,
    register_tool,
    run_sync,
    sanitize_export_filename,
)
from app.services.lineage_service import LineageService


def register_lineage_tools(mcp: FastMCP) -> None:
    """Registers project research flow, entity lineage, and raw signal export tools."""

    async def get_project_research_flow(project_id: str) -> Dict[str, Any]:
        """Returns the full project-wide Research Flow DAG connecting raw files, datasets, models, training runs, features, and clusterings."""
        return await run_sync(LineageService.get_project_research_flow, project_id)

    async def get_entity_lineage(
        entity_type: str,
        entity_id: str,
        include_methods_markdown: bool = True,
    ) -> Dict[str, Any]:
        """Returns the upstream provenance subgraph, chronological pipeline steps, ancestor signal datasets, and optional academic Methods & Provenance Markdown report for a clustering, dataset, feature, training_run, or model."""

        def _run() -> Dict[str, Any]:
            res = LineageService.get_entity_lineage(entity_type=entity_type, entity_id=entity_id)
            if not include_methods_markdown:
                res = dict(res)
                res.pop("methods_markdown", None)
            return res

        return await run_sync(_run)

    async def export_clustering_raw_signals(
        clustering_id: str,
        output_format: str = "csv",
        signal_source: str = "raw",
        target_dataset_id: Optional[str] = None,
        cluster_labels: Optional[List[int]] = None,
        filters: Optional[Dict[str, List[Any]]] = None,
        exclude_filters: Optional[Dict[str, List[Any]]] = None,
        extra_columns: Optional[List[str]] = None,
        include_probabilities: bool = False,
        include_ground_truth: bool = True,
        include_unmatched: bool = False,
        filename: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Exports raw (or selected ancestor) signals aligned 1:1 with clustering assignments, confidence/uncertainty, optional probabilities, ground truth, and extra columns to EXPORTS_DIR as CSV or NPZ."""

        def _run() -> Dict[str, Any]:
            payload_bytes, _media_type, default_filename, summary = LineageService.export_clustering_raw_signals(
                clustering_id=clustering_id,
                output_format=output_format,
                signal_source=signal_source,
                target_dataset_id=target_dataset_id,
                cluster_labels=cluster_labels,
                filters=filters,
                exclude_filters=exclude_filters,
                extra_columns=extra_columns,
                include_probabilities=include_probabilities,
                include_ground_truth=include_ground_truth,
                include_unmatched=include_unmatched,
            )
            project_id = str(summary.get("project_id") or "default-project")
            safe_proj = sanitize_export_filename(project_id, "default-project")
            safe_name = sanitize_export_filename(filename, default_filename)

            exports_root = app_config.EXPORTS_DIR.resolve()
            dest_dir = (exports_root / safe_proj).resolve()
            try:
                dest_dir.relative_to(exports_root)
            except ValueError as exc:
                raise ValueError("Access denied: export directory escapes EXPORTS_DIR.") from exc
            dest_dir.mkdir(parents=True, exist_ok=True)

            target_path = (dest_dir / safe_name).resolve()
            try:
                target_path.relative_to(exports_root)
            except ValueError as exc:
                raise ValueError("Access denied: export path escapes EXPORTS_DIR.") from exc

            target_path.write_bytes(payload_bytes)
            fmt = str(output_format or "csv").strip().lower()
            return {
                "status": "success",
                "export_path": str(target_path),
                "filename": safe_name,
                "format": fmt,
                "size_bytes": len(payload_bytes),
                "alignment_method": summary.get("alignment_method"),
                "alignment_stats": summary.get("alignment_stats"),
                "target_dataset": summary.get("target_dataset"),
                "row_count": summary.get("exported_row_count", 0),
                "signal_length": summary.get("signal_length", 0),
                "preview_columns": summary.get("preview_columns", []),
            }

        return await run_sync(_run)

    register_tool(mcp, get_project_research_flow, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, get_entity_lineage, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, export_clustering_raw_signals, annotations=CREATE_ANNOTATIONS, mutating=True)
