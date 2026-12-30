"""
System health, project workspace, and export management MCP tools for SignalML.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from mcp.server.fastmcp import FastMCP

from app.api import exports as api_exports
from app.api import projects as api_projects
from app.core import config as app_config
from app.core.database import get_db_connection
from app.core.security import resolve_safe_path
from app.mcp.helpers import (
    CREATE_ANNOTATIONS,
    DESTRUCTIVE_ANNOTATIONS,
    READ_ONLY_ANNOTATIONS,
    UPDATE_ANNOTATIONS,
    is_read_only_mode,
    register_tool,
    run_sync,
)
from app.schemas.project import ProjectCreate, ProjectUpdate
from app.services.environment_info import probe_gpu_execution


def _collect_system_health() -> Dict[str, Any]:
    """Collects runtime TensorFlow, GPU execution verification, storage, and MCP configuration health details."""
    import tensorflow as tf

    try:
        gpu_probe = probe_gpu_execution()
    except Exception:
        try:
            gpus = tf.config.list_physical_devices("GPU")
            gpu_devs = [g.name for g in gpus]
        except Exception:
            gpu_devs = []
        gpu_probe = {
            "gpu_available": len(gpu_devs) > 0,
            "gpu_devices": gpu_devs,
            "logical_gpu_devices": [],
            "gpu_device_names": [],
            "verified_gpu_execution": False,
            "execution_device": None,
            "cuda_version": None,
            "cudnn_version": None,
            "gpu_memory_mb": None,
        }

    mcp_enabled = os.getenv("SIGNALML_MCP_ENABLED", "true").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    return {
        "status": "healthy",
        "tensorflow_version": tf.__version__,
        "gpu_available": bool(gpu_probe.get("gpu_available", False)),
        "gpu_devices": list(gpu_probe.get("gpu_devices") or []),
        "logical_gpu_devices": list(gpu_probe.get("logical_gpu_devices") or []),
        "gpu_device_names": list(gpu_probe.get("gpu_device_names") or []),
        "verified_gpu_execution": bool(gpu_probe.get("verified_gpu_execution", False)),
        "execution_device": gpu_probe.get("execution_device"),
        "cuda_version": gpu_probe.get("cuda_version"),
        "cudnn_version": gpu_probe.get("cudnn_version"),
        "gpu_memory_mb": gpu_probe.get("gpu_memory_mb"),
        "storage_writable": os.access(str(app_config.STORAGE_DIR), os.W_OK),
        "storage_dir": str(app_config.STORAGE_DIR),
        "data_dir": str(app_config.DATA_DIR),
        "read_only_mode": is_read_only_mode(),
        "mcp_enabled": mcp_enabled,
    }


def _fetch_model_export_info(model_id: str) -> Dict[str, Any]:
    """Queries SQLite for a model's saved weights path and inspects its file status on disk."""
    with get_db_connection() as conn:
        row = conn.execute(
            "SELECT id, name, weights_path FROM models WHERE id = ?",
            (model_id,),
        ).fetchone()
        if not row:
            raise ValueError(f"Model '{model_id}' not found")

    raw_weights_path = row["weights_path"]
    resolved = app_config.resolve_storage_path(raw_weights_path)
    exists_on_disk = bool(resolved is not None and resolved.exists() and resolved.is_file())
    size_bytes = int(resolved.stat().st_size) if exists_on_disk and resolved is not None else 0

    return {
        "model_id": row["id"],
        "name": row["name"],
        "weights_path": str(resolved) if resolved is not None else raw_weights_path,
        "exists_on_disk": exists_on_disk,
        "size_bytes": size_bytes,
        "download_url": f"/api/exports/model/{model_id}",
    }


def _read_export_file_sync(
    filename: str,
    offset_line: int = 0,
    max_lines: int = 100,
) -> Dict[str, Any]:
    """Reads a bounded UTF-8 text line slice from an exported file in EXPORTS_DIR."""
    clamped_offset = max(0, int(offset_line))
    clamped_max_lines = max(1, min(int(max_lines), 500))
    target_path = resolve_safe_path(app_config.EXPORTS_DIR, filename)
    if not target_path.exists() or not target_path.is_file():
        raise FileNotFoundError(f"Export file not found: {filename}")

    lines: List[str] = []
    total_lines = 0
    end_line = clamped_offset + clamped_max_lines
    with target_path.open("r", encoding="utf-8", errors="replace") as fh:
        for idx, raw_line in enumerate(fh):
            total_lines = idx + 1
            if clamped_offset <= idx < end_line:
                lines.append(raw_line.rstrip("\r\n"))
    returned_lines = len(lines)
    return {
        "filename": filename,
        "total_lines": total_lines,
        "offset_line": clamped_offset,
        "returned_lines": returned_lines,
        "has_more": (clamped_offset + returned_lines) < total_lines,
        "lines": lines,
    }


def register_system_and_project_tools(mcp: FastMCP) -> None:
    """Registers system health, project workspace, and export management tools."""

    async def get_system_health() -> Dict[str, Any]:
        """Returns TensorFlow version, real op-placement GPU verification (verified_gpu_execution, execution_device, gpu_available, gpu_devices, logical_gpu_devices, gpu_device_names, cuda_version, cudnn_version, gpu_memory_mb), storage/data paths, and MCP mode flags."""
        return await run_sync(_collect_system_health)

    async def list_projects() -> List[Dict[str, Any]]:
        """Lists all SignalML project workspaces ordered by most recently updated."""
        return await run_sync(api_projects.list_projects)

    async def create_project(name: str, description: str = "") -> Dict[str, Any]:
        """Creates a new SignalML project workspace."""
        return await run_sync(
            lambda: api_projects.create_project(
                ProjectCreate(name=name, description=description)
            )
        )

    async def get_project(project_id: str) -> Dict[str, Any]:
        """Retrieves full project details including linked datasets, models, workflows, and recent training runs."""
        return await run_sync(api_projects.get_project, project_id)

    async def update_project(
        project_id: str,
        name: Optional[str] = None,
        description: Optional[str] = None,
        active_dataset_id: Optional[str] = None,
        active_model_id: Optional[str] = None,
        active_workflow_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Updates a project's metadata or active dataset/model/workflow pointers."""
        return await run_sync(
            lambda: api_projects.update_project(
                project_id,
                ProjectUpdate(
                    name=name,
                    description=description,
                    active_dataset_id=active_dataset_id,
                    active_model_id=active_model_id,
                    active_workflow_id=active_workflow_id,
                ),
            )
        )

    async def duplicate_project(project_id: str) -> Dict[str, Any]:
        """Duplicates a project workspace including its datasets, models, and workflows."""
        return await run_sync(api_projects.duplicate_project, project_id)

    async def delete_project(project_id: str) -> Dict[str, Any]:
        """Deletes a project workspace, its database records, and associated disk files."""
        return await run_sync(api_projects.delete_project, project_id)

    async def list_exports(project_id: str = "default-project") -> List[Dict[str, Any]]:
        """Lists all available exported artifact files in EXPORTS_DIR."""
        return await run_sync(api_exports.list_exports, project_id)

    async def get_model_export_info(model_id: str) -> Dict[str, Any]:
        """Returns saved .keras weights path, disk existence, size, and download URL for a model."""
        return await run_sync(_fetch_model_export_info, model_id)

    async def read_export_file(
        filename: str,
        offset_line: int = 0,
        max_lines: int = 100,
    ) -> Dict[str, Any]:
        """Reads a bounded UTF-8 text line range from an exported artifact in EXPORTS_DIR."""
        return await run_sync(_read_export_file_sync, filename, offset_line, max_lines)

    async def delete_export_file(filename: str) -> Dict[str, Any]:
        """Deletes an exported file from EXPORTS_DIR."""
        return await run_sync(api_exports.delete_export_file, filename)

    register_tool(mcp, get_system_health, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, list_projects, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, create_project, annotations=CREATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, get_project, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, update_project, annotations=UPDATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, duplicate_project, annotations=CREATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, delete_project, annotations=DESTRUCTIVE_ANNOTATIONS, mutating=True)
    register_tool(mcp, list_exports, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, get_model_export_info, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, read_export_file, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, delete_export_file, annotations=DESTRUCTIVE_ANNOTATIONS, mutating=True)
