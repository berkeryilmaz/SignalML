"""
Signal waveform inspection, sequential preprocessing pipeline, and signal export MCP tools.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from mcp.server.fastmcp import FastMCP

from app.api import signals as api_signals
from app.mcp.helpers import (
    CREATE_ANNOTATIONS,
    DESTRUCTIVE_ANNOTATIONS,
    READ_ONLY_ANNOTATIONS,
    SIGNAL_PIPELINE_OPERATIONS,
    UPDATE_ANNOTATIONS,
    register_tool,
    run_sync,
    save_export_artifact,
)
from app.schemas.signal import (
    PipelineStep,
    SavedPipelineRequest,
    SignalExportRequest,
    SignalProcessRequest,
    SignalWaveformRequest,
)


def _extract_filename_from_disposition(
    content_disposition: Optional[str],
    fallback: str,
) -> str:
    if not content_disposition:
        return fallback
    match = re.search(r'filename="?([^";]+)"?', content_disposition)
    if match:
        candidate = match.group(1).strip()
        if candidate:
            return candidate
    return fallback


def _export_signal_dataset_sync(
    dataset_id: str,
    output_format: str,
    target_length: Optional[int],
    separate_labels: bool,
    pipeline: Optional[List[Dict[str, Any]]],
    include_id: bool,
    extra_columns: Optional[List[str]],
    filename: Optional[str],
    preview_rows: int,
) -> Dict[str, Any]:
    steps = [PipelineStep(**s) for s in pipeline] if pipeline else None
    resp = api_signals.export_signal_dataset(
        SignalExportRequest(
            dataset_id=dataset_id,
            target_length=target_length,
            output_format=output_format,
            separate_labels=separate_labels,
            pipeline=steps,
            include_id=include_id,
            extra_columns=extra_columns,
        )
    )
    fallback_name = f"signals_{dataset_id[:8]}.{output_format.lower()}"
    default_filename = _extract_filename_from_disposition(
        resp.headers.get("Content-Disposition"),
        fallback_name,
    )
    artifact = save_export_artifact(
        resp.body,
        default_filename=default_filename,
        custom_filename=filename,
        preview_rows=preview_rows,
    )
    artifact["dataset_id"] = dataset_id
    artifact["output_format"] = output_format

    rows_hdr = resp.headers.get("X-Signal-Rows")
    cols_hdr = resp.headers.get("X-Signal-Cols")
    if rows_hdr is not None:
        try:
            artifact["rows"] = int(rows_hdr)
        except ValueError:
            artifact["rows"] = rows_hdr
    if cols_hdr is not None:
        try:
            artifact["cols"] = int(cols_hdr)
        except ValueError:
            artifact["cols"] = cols_hdr
    return artifact


def register_signal_tools(mcp: FastMCP) -> None:
    """Registers signal inspection, preprocessing pipeline, and export tools."""

    async def list_signal_pipeline_operations() -> Dict[str, Any]:
        """Returns the catalog of supported sequential signal processing operations and their parameters."""
        return await run_sync(lambda: SIGNAL_PIPELINE_OPERATIONS)

    async def get_signal_waveforms(
        dataset_id: str,
        sample_indices: Optional[List[int]] = None,
        max_points: int = 500,
    ) -> Dict[str, Any]:
        """Returns downsampled time-series waveforms and summary stats for selected sample indices."""
        return await run_sync(
            lambda: api_signals.get_waveforms(
                SignalWaveformRequest(
                    dataset_id=dataset_id,
                    sample_indices=sample_indices or [0],
                    max_points=max_points,
                )
            )
        )

    async def preview_signal_pipeline(
        dataset_id: str,
        pipeline: List[Dict[str, Any]],
        sample_indices: Optional[List[int]] = None,
        sample_index: Optional[int] = None,
        channel_index: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Applies a sequential signal processing pipeline to sample signals and returns before/after waveforms."""
        return await run_sync(
            lambda: api_signals.process_preview(
                SignalProcessRequest(
                    dataset_id=dataset_id,
                    pipeline=[PipelineStep(**s) for s in pipeline],
                    save_as_new_dataset=False,
                    sample_indices=sample_indices,
                    sample_index=sample_index,
                    channel_index=channel_index,
                )
            )
        )

    async def apply_signal_pipeline(
        dataset_id: str,
        pipeline: List[Dict[str, Any]],
        new_dataset_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Applies a signal preprocessing pipeline to the full dataset and saves it as a new dataset."""
        return await run_sync(
            lambda: api_signals.apply_and_save_pipeline(
                SignalProcessRequest(
                    dataset_id=dataset_id,
                    pipeline=[PipelineStep(**s) for s in pipeline],
                    save_as_new_dataset=True,
                    new_dataset_name=new_dataset_name,
                )
            )
        )

    async def analyze_group_waveforms(
        dataset_id: str,
        sample_indices: Optional[List[int]] = None,
        label_value: Optional[Any] = None,
        max_points: int = 500,
        max_waveforms: int = 50,
    ) -> Dict[str, Any]:
        """Computes mean, std, min, max, and sampled waveforms for a sample index group or label class."""
        payload: Dict[str, Any] = {
            "dataset_id": dataset_id,
            "max_points": max_points,
            "max_waveforms": max_waveforms,
        }
        if sample_indices is not None:
            payload["sample_indices"] = sample_indices
        if label_value is not None:
            payload["label_value"] = label_value
        return await run_sync(api_signals.group_waveform_analysis, payload)

    async def export_signal_dataset(
        dataset_id: str,
        output_format: str = "csv",
        target_length: Optional[int] = None,
        separate_labels: bool = False,
        pipeline: Optional[List[Dict[str, Any]]] = None,
        include_id: bool = False,
        extra_columns: Optional[List[str]] = None,
        filename: Optional[str] = None,
        preview_rows: int = 10,
    ) -> Dict[str, Any]:
        """Exports processed or raw signals to EXPORTS_DIR in csv/txt/npy/npz format and returns artifact info."""
        return await run_sync(
            _export_signal_dataset_sync,
            dataset_id,
            output_format,
            target_length,
            separate_labels,
            pipeline,
            include_id,
            extra_columns,
            filename,
            preview_rows,
        )

    async def list_saved_signal_pipelines(project_id: str) -> List[Dict[str, Any]]:
        """Lists all saved signal preprocessing pipeline presets for a project."""
        return await run_sync(api_signals.list_saved_pipelines, project_id)

    async def get_saved_signal_pipeline(pipeline_id: str) -> Dict[str, Any]:
        """Returns a single saved signal preprocessing pipeline preset by ID."""
        return await run_sync(api_signals.get_saved_pipeline, pipeline_id)

    async def save_signal_pipeline(
        project_id: str,
        name: str,
        steps: List[Dict[str, Any]],
        description: str = "",
        pipeline_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Creates or updates a saved signal preprocessing pipeline preset for a project."""
        return await run_sync(
            lambda: api_signals.save_signal_pipeline(
                SavedPipelineRequest(
                    project_id=project_id,
                    name=name,
                    description=description,
                    steps=[PipelineStep(**s) for s in steps],
                    pipeline_id=pipeline_id,
                )
            )
        )

    async def delete_saved_signal_pipeline(pipeline_id: str) -> Dict[str, Any]:
        """Deletes a saved signal preprocessing pipeline preset."""
        return await run_sync(api_signals.delete_saved_pipeline, pipeline_id)

    register_tool(mcp, list_signal_pipeline_operations, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, get_signal_waveforms, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, preview_signal_pipeline, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, apply_signal_pipeline, annotations=CREATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, analyze_group_waveforms, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, export_signal_dataset, annotations=CREATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, list_saved_signal_pipelines, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, get_saved_signal_pipeline, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, save_signal_pipeline, annotations=UPDATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, delete_saved_signal_pipeline, annotations=DESTRUCTIVE_ANNOTATIONS, mutating=True)
