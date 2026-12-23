"""
Dataset ingestion, inspection, column-splitting, and CSV export MCP tools for SignalML.
"""

from __future__ import annotations

import csv
import io
import json
from typing import Any, Dict, List, Optional, Union

import numpy as np
from mcp.server.fastmcp import FastMCP

from app.api import data as api_data
from app.core import config as app_config
from app.mcp.helpers import (
    CREATE_ANNOTATIONS,
    DESTRUCTIVE_ANNOTATIONS,
    READ_ONLY_ANNOTATIONS,
    UPDATE_ANNOTATIONS,
    register_tool,
    resolve_safe_input_path,
    run_sync,
    save_export_artifact,
)
from app.services.data_manager import DataManager


def _analyze_raw_file_sync(file_path: str) -> Dict[str, Any]:
    resolved = resolve_safe_input_path(file_path)
    return DataManager.analyze_file_format(resolved)


def _preview_raw_file_sync(
    file_path: str,
    delimiter: str,
    has_header: bool,
    encoding: str,
    offset: int,
    max_rows: int,
    exclude_cols: Optional[List[str]],
    label_col: Optional[str],
    transpose: bool,
    column_splits: Optional[List[Dict[str, Any]]],
) -> Dict[str, Any]:
    resolved = resolve_safe_input_path(file_path)
    return DataManager.preview_raw_file(
        file_path=resolved,
        delimiter=delimiter,
        has_header=has_header,
        encoding=encoding,
        offset=offset,
        max_rows=max_rows,
        exclude_cols=exclude_cols,
        label_col=label_col,
        transpose=transpose,
        column_splits=column_splits,
    )


def _register_dataset_sync(
    project_id: str,
    name: str,
    file_path: str,
    delimiter: str,
    has_header: bool,
    encoding: str,
    label_col: Optional[str],
    exclude_cols: Optional[List[str]],
    transpose: bool,
    schema_config: Optional[Union[str, Dict[str, Any]]],
    missing_strategy: str,
    split_config: Optional[Union[str, Dict[str, Any]]],
    column_splits: Optional[List[Dict[str, Any]]],
) -> Dict[str, Any]:
    resolved = resolve_safe_input_path(file_path)
    clean_label_col = label_col if label_col and label_col.strip() else None
    return DataManager.register_dataset(
        project_id=project_id,
        name=name,
        source_path=resolved,
        delimiter=delimiter,
        has_header=has_header,
        encoding=encoding,
        label_col=clean_label_col,
        exclude_cols=exclude_cols,
        transpose=transpose,
        schema_config=schema_config,
        missing_strategy=missing_strategy,
        split_config=split_config,
        column_splits=column_splits,
    )


def _get_dataset_sample_ids_sync(dataset_id: str, offset: int, limit: int) -> Dict[str, Any]:
    ids = DataManager.load_sample_ids(dataset_id)
    safe_offset = max(0, offset)
    safe_limit = max(0, limit)
    return {
        "dataset_id": dataset_id,
        "total_count": len(ids),
        "offset": safe_offset,
        "limit": safe_limit,
        "sample_ids": ids[safe_offset : safe_offset + safe_limit],
    }


def _export_dataset_csv_sync(
    dataset_id: str,
    extra_cols: Optional[List[str]],
    filename: Optional[str],
    preview_rows: int,
) -> Dict[str, Any]:
    data, labels, record = DataManager.load_dataset_arrays(dataset_id)

    if data.ndim == 0:
        data = np.zeros((0, 0), dtype=np.float32)
    elif data.ndim == 1:
        data = data.reshape(1, -1)

    n_rows = int(data.shape[0])
    n_cols = int(data.shape[1]) if data.ndim > 1 else 0

    try:
        sample_ids = DataManager.load_sample_ids(dataset_id, expected_count=n_rows)
    except Exception:
        sample_ids = [str(i) for i in range(n_rows)]
    if len(sample_ids) < n_rows:
        sample_ids = list(sample_ids) + [str(i) for i in range(len(sample_ids), n_rows)]
    elif len(sample_ids) > n_rows:
        sample_ids = list(sample_ids[:n_rows])

    extra_cols_list = [str(c).strip() for c in extra_cols if str(c).strip()] if extra_cols else None
    npz_path = app_config.resolve_storage_path(record.get("file_path"))
    selected_extra_cols, extra_dict = DataManager.resolve_export_columns(
        dataset_id,
        requested_extra_cols=extra_cols_list,
        expected_count=n_rows,
        feature_npz_path=npz_path,
    )

    metadata = record.get("metadata") or {}
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except Exception:
            metadata = {}

    data_cols = DataManager._resolve_preview_columns(metadata, n_cols)

    output = io.StringIO()
    writer = csv.writer(output)

    header = ["input_id"] + selected_extra_cols + data_cols
    has_labels = labels is not None and len(labels) == n_rows
    if has_labels:
        header.append("label")
    writer.writerow(header)

    for i in range(n_rows):
        row: List[Any] = [sample_ids[i]]
        for col in selected_extra_cols:
            vals = extra_dict.get(col, [])
            row.append(vals[i] if i < len(vals) else "")
        row.extend([float(v) if np.isfinite(v) else "" for v in data[i]])
        if has_labels:
            lbl = labels[i]
            if isinstance(lbl, (np.integer, int)):
                row.append(int(lbl))
            elif isinstance(lbl, (np.floating, float)):
                row.append(float(lbl) if np.isfinite(lbl) else "")
            else:
                row.append(str(lbl))
        writer.writerow(row)

    artifact = save_export_artifact(
        output.getvalue(),
        default_filename=f"dataset_{dataset_id[:8]}.csv",
        custom_filename=filename,
        preview_rows=preview_rows,
    )
    artifact["dataset_id"] = dataset_id
    artifact["row_count"] = n_rows
    return artifact


def register_data_tools(mcp: FastMCP) -> None:
    """Registers dataset mount scanning, ingestion, inspection, column editing, and export tools."""

    async def scan_data_mount(subpath: str = "") -> List[Dict[str, Any]]:
        """Safely lists files and folders mounted inside DATA_DIR."""
        return await run_sync(DataManager.scan_data_mount, subpath)

    async def analyze_raw_file(file_path: str) -> Dict[str, Any]:
        """Inspects a raw data file under DATA_DIR/STORAGE_DIR and detects delimiter, header, and format."""
        return await run_sync(_analyze_raw_file_sync, file_path)

    async def preview_raw_file(
        file_path: str,
        delimiter: str = ",",
        has_header: bool = False,
        encoding: str = "utf-8",
        offset: int = 0,
        max_rows: int = 10,
        exclude_cols: Optional[List[str]] = None,
        label_col: Optional[str] = None,
        transpose: bool = False,
        column_splits: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Previews a raw data file before registration with column toggling, pagination, and waveforms."""
        max_rows = max(1, min(int(max_rows), 200))
        return await run_sync(
            _preview_raw_file_sync,
            file_path,
            delimiter,
            has_header,
            encoding,
            offset,
            max_rows,
            exclude_cols,
            label_col,
            transpose,
            column_splits,
        )

    async def register_dataset(
        project_id: str,
        name: str,
        file_path: str,
        delimiter: str = ",",
        has_header: bool = False,
        encoding: str = "utf-8",
        label_col: Optional[str] = None,
        exclude_cols: Optional[List[str]] = None,
        transpose: bool = False,
        schema_config: Optional[Union[str, Dict[str, Any]]] = None,
        missing_strategy: str = "zero",
        split_config: Optional[Union[str, Dict[str, Any]]] = None,
        column_splits: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Registers a raw data file from DATA_DIR/STORAGE_DIR into a project as a persistent dataset."""
        return await run_sync(
            _register_dataset_sync,
            project_id,
            name,
            file_path,
            delimiter,
            has_header,
            encoding,
            label_col,
            exclude_cols,
            transpose,
            schema_config,
            missing_strategy,
            split_config,
            column_splits,
        )

    async def list_datasets(project_id: str) -> List[Dict[str, Any]]:
        """Lists all datasets belonging to a project."""
        return await run_sync(api_data.list_project_datasets, project_id)

    async def get_dataset_preview(
        dataset_id: str,
        offset: int = 0,
        max_rows: int = 10,
        exclude_cols: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Returns sample rows, waveform previews, schema, and summary stats for a registered dataset."""
        max_rows = max(1, min(int(max_rows), 200))
        return await run_sync(
            DataManager.get_preview,
            dataset_id,
            offset=offset,
            max_rows=max_rows,
            exclude_cols=exclude_cols,
        )

    async def get_dataset_io_schema(dataset_id: str) -> Dict[str, Any]:
        """Returns dataset IO schema, signal length, channels, derived channels, and target info."""
        return await run_sync(DataManager.get_dataset_io_schema, dataset_id)

    async def get_dataset_sample_ids(
        dataset_id: str,
        offset: int = 0,
        limit: int = 100,
    ) -> Dict[str, Any]:
        """Returns a paginated slice of sample IDs for input traceability."""
        return await run_sync(_get_dataset_sample_ids_sync, dataset_id, offset, limit)

    async def get_dataset_extra_columns(dataset_id: str) -> Dict[str, Any]:
        """Returns available non-signal extra/metadata column names for a registered dataset."""
        return await run_sync(
            lambda: {
                "dataset_id": dataset_id,
                "extra_columns": DataManager.get_available_extra_columns(dataset_id),
            }
        )

    async def update_dataset(
        dataset_id: str,
        name: Optional[str] = None,
        schema_config: Optional[Union[str, Dict[str, Any]]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Renames a dataset or updates its schema_config and metadata."""
        return await run_sync(
            DataManager.update_dataset,
            dataset_id=dataset_id,
            name=name,
            metadata=metadata,
            schema_config=schema_config,
        )

    async def split_dataset_columns(
        dataset_id: str,
        source_col: str,
        delimiter: str = "_",
        use_regex: bool = False,
        targets: Optional[List[Any]] = None,
        new_columns: Optional[List[Any]] = None,
        keep_source: bool = True,
        export_only: bool = True,
        offset: int = 0,
        max_rows: int = 10,
    ) -> Dict[str, Any]:
        """Applies a column split rule to a registered dataset's metadata/extra columns."""
        rule = {
            "source_col": source_col,
            "delimiter": delimiter,
            "use_regex": use_regex,
            "targets": targets,
            "new_columns": new_columns,
            "keep_source": keep_source,
            "export_only": export_only,
        }
        return await run_sync(
            DataManager.apply_split_to_registered_dataset,
            dataset_id=dataset_id,
            rule=rule,
            offset=offset,
            max_rows=max_rows,
        )

    async def delete_dataset_column_split(
        dataset_id: str,
        split_idx: int,
        offset: int = 0,
        max_rows: int = 10,
    ) -> Dict[str, Any]:
        """Removes a previously applied column split rule and its generated extra columns."""
        return await run_sync(
            DataManager.remove_split_from_registered_dataset,
            dataset_id=dataset_id,
            split_idx=split_idx,
            offset=offset,
            max_rows=max_rows,
        )

    async def update_dataset_extra_column_role(
        dataset_id: str,
        column_name: str,
        role: str,
        offset: int = 0,
        max_rows: int = 10,
    ) -> Dict[str, Any]:
        """Toggles a non-signal extra column between 'export_only' and 'ignore' on a registered dataset."""
        return await run_sync(
            DataManager.update_registered_extra_column_role,
            dataset_id=dataset_id,
            column_name=column_name,
            role=role,
            offset=offset,
            max_rows=max_rows,
        )

    async def export_dataset_csv(
        dataset_id: str,
        extra_cols: Optional[List[str]] = None,
        filename: Optional[str] = None,
        preview_rows: int = 10,
    ) -> Dict[str, Any]:
        """Exports a registered dataset to CSV in EXPORTS_DIR and returns artifact metadata and preview."""
        return await run_sync(
            _export_dataset_csv_sync,
            dataset_id,
            extra_cols,
            filename,
            preview_rows,
        )

    async def delete_dataset(dataset_id: str) -> Dict[str, Any]:
        """Deletes a dataset from the project and removes its .npz file from disk."""
        return await run_sync(DataManager.delete_dataset, dataset_id)

    async def split_dataset(
        dataset_id: str,
        test_size: float = 0.2,
        val_size: float = 0.0,
        seed: Optional[int] = 42,
        shuffle: bool = True,
        stratify: bool = False,
        name_prefix: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Splits a registered dataset into persistent Train, optional Validation, and optional Test child datasets using a configurable ratio and random seed."""
        return await run_sync(
            DataManager.split_dataset,
            dataset_id=dataset_id,
            test_size=test_size,
            val_size=val_size,
            seed=seed,
            shuffle=shuffle,
            stratify=stratify,
            name_prefix=name_prefix,
        )

    async def get_dataset_balance_preview(
        dataset_id: str,
        columns: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Inspects available balance columns (label and extra/metadata columns) and returns the current group distribution for a registered dataset."""
        return await run_sync(
            DataManager.get_balance_preview,
            dataset_id=dataset_id,
            balance_columns=columns,
        )

    async def balance_dataset(
        dataset_id: str,
        balance_columns: List[str],
        strategy: str = "undersample",
        target_count: Optional[int] = None,
        seed: Optional[int] = 42,
        noise_std: float = 0.01,
        k_neighbors: int = 5,
        shuffle: bool = True,
        name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Balances a registered dataset across one or more label/metadata columns (undersample, oversample, hybrid, signal_jitter, or smote) and saves the result as a new persistent dataset."""
        return await run_sync(
            DataManager.balance_dataset,
            dataset_id=dataset_id,
            balance_columns=balance_columns,
            strategy=strategy,
            target_count=target_count,
            seed=seed,
            noise_std=noise_std,
            k_neighbors=k_neighbors,
            shuffle=shuffle,
            name=name,
        )

    async def shuffle_dataset(
        dataset_id: str,
        n_shuffles: int = 1,
        seed: Optional[int] = 42,
        mode: str = "full",
        group_by: Optional[str] = None,
        shuffle_group_order: bool = False,
        block_size: int = 10,
        shuffle_within_blocks: bool = False,
        preserve_head: int = 0,
        preserve_tail: int = 0,
        avoid_identity: bool = False,
        name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Deterministically shuffles a registered dataset's rows across n_shuffles sequential passes (full, within_groups, or block mode), keeping signals, labels, sample IDs, and extra columns aligned while recording source_row_indices in a new persistent dataset."""
        return await run_sync(
            DataManager.shuffle_dataset,
            dataset_id=dataset_id,
            n_shuffles=n_shuffles,
            seed=seed,
            mode=mode,
            group_by=group_by,
            shuffle_group_order=shuffle_group_order,
            block_size=block_size,
            shuffle_within_blocks=shuffle_within_blocks,
            preserve_head=preserve_head,
            preserve_tail=preserve_tail,
            avoid_identity=avoid_identity,
            name=name,
        )

    register_tool(mcp, scan_data_mount, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, analyze_raw_file, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, preview_raw_file, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, register_dataset, annotations=CREATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, list_datasets, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, get_dataset_preview, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, get_dataset_io_schema, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, get_dataset_sample_ids, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, get_dataset_extra_columns, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, get_dataset_balance_preview, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, update_dataset, annotations=UPDATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, split_dataset_columns, annotations=UPDATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, delete_dataset_column_split, annotations=UPDATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, update_dataset_extra_column_role, annotations=UPDATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, split_dataset, annotations=CREATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, balance_dataset, annotations=CREATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, shuffle_dataset, annotations=CREATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, export_dataset_csv, annotations=CREATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, delete_dataset, annotations=DESTRUCTIVE_ANNOTATIONS, mutating=True)
