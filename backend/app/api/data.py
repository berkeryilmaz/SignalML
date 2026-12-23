import csv
import io
import json
import os
import re
from pathlib import Path
from typing import List, Dict, Any, Optional
import anyio
import numpy as np
from fastapi import APIRouter, HTTPException, UploadFile, File, Form, Query
from fastapi.responses import StreamingResponse
from app.core.config import DATA_DIR, STORAGE_DIR, TEMP_DIR, MAX_UPLOAD_SIZE, ALLOWED_DATA_EXTENSIONS, resolve_storage_path
from app.core.security import resolve_safe_path, resolve_allowed_input_path, validate_safe_id, SecurityError
from app.core.database import get_db_connection
from app.services.data_manager import DataManager, DatasetNotFoundError
from app.schemas.data import (
    DatasetCreateConfig,
    DatasetPreview,
    DataFolderItem,
    RawPreviewRequest,
    DatasetUpdateConfig,
    DatasetSplitColumnRequest,
    DatasetSplitRequest,
    DatasetBalanceRequest,
    DatasetShuffleRequest,
    ExtraColumnRoleUpdate,
)

router = APIRouter(prefix="/api/data", tags=["Data Manager"])


@router.get("/mount", response_model=List[DataFolderItem])
def scan_data_mount(subpath: str = Query(default="")):
    """Safely lists files and folders mounted at /data."""
    try:
        items = DataManager.scan_data_mount(subpath)
        return items
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/upload")
async def upload_file(
    project_id: str = Form(...),
    file: UploadFile = File(...)
):
    """
    Uploads a data file or ZIP archive.
    If ZIP, extracts safely with zip-slip and zip-bomb protection.
    Enforces filename sanitization and optional MAX_UPLOAD_SIZE limit (when > 0).
    """
    try:
        safe_project_id = validate_safe_id(project_id, "project_id")
    except SecurityError as e:
        raise HTTPException(status_code=400, detail=str(e))

    safe_filename = Path(file.filename or "").name
    if not safe_filename or safe_filename in (".", "..") or "\x00" in safe_filename:
        raise HTTPException(status_code=400, detail="Invalid filename")

    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    try:
        temp_dir = resolve_safe_path(TEMP_DIR, safe_project_id)
        temp_dir.mkdir(parents=True, exist_ok=True)
        temp_path = resolve_safe_path(temp_dir, safe_filename)
    except SecurityError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Stream uploaded file with optional MAX_UPLOAD_SIZE enforcement (0 = unlimited)
    total_bytes = 0
    chunk_size = 1024 * 1024
    buffer = None
    try:
        buffer = await anyio.to_thread.run_sync(open, temp_path, "wb")
        while True:
            chunk = await file.read(chunk_size)
            if not chunk:
                break
            total_bytes += len(chunk)
            if MAX_UPLOAD_SIZE and MAX_UPLOAD_SIZE > 0 and total_bytes > MAX_UPLOAD_SIZE:
                raise HTTPException(
                    status_code=413,
                    detail=f"File exceeds maximum upload size of {MAX_UPLOAD_SIZE // (1024 * 1024)} MB"
                )
            await anyio.to_thread.run_sync(buffer.write, chunk)
    except HTTPException:
        if buffer is not None:
            await anyio.to_thread.run_sync(buffer.close)
            buffer = None
        if temp_path.exists():
            await anyio.to_thread.run_sync(os.remove, temp_path)
        raise
    except Exception as e:
        if buffer is not None:
            await anyio.to_thread.run_sync(buffer.close)
            buffer = None
        if temp_path.exists():
            await anyio.to_thread.run_sync(os.remove, temp_path)
        raise HTTPException(status_code=500, detail=f"Failed to save file: {str(e)}")
    finally:
        if buffer is not None:
            await anyio.to_thread.run_sync(buffer.close)

    ext = Path(safe_filename).suffix.lower()

    if ext == ".zip":
        try:
            extracted_files = await anyio.to_thread.run_sync(
                DataManager.handle_zip_upload, temp_path, safe_project_id
            )
            return {
                "type": "zip",
                "filename": safe_filename,
                "extracted_count": len(extracted_files),
                "files": extracted_files
            }
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"ZIP extraction error: {str(e)}")
        finally:
            if temp_path.exists():
                await anyio.to_thread.run_sync(os.remove, temp_path)
    else:
        analysis = {}
        if ext in (".csv", ".txt", ".tsv"):
            analysis = await anyio.to_thread.run_sync(DataManager.analyze_file_format, temp_path)

        return {
            "type": "file",
            "filename": safe_filename,
            "temp_path": str(temp_path),
            "analysis": analysis
        }


@router.post("/preview_raw", response_model=Dict[str, Any])
def preview_raw_file(payload: RawPreviewRequest):
    """
    Previews a raw data file (CSV, TXT, TSV, JSON) before registration,
    allowing column toggling, pagination, and signal waveform previews.
    """
    try:
        src = resolve_allowed_input_path(payload.file_path)
    except SecurityError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        return DataManager.preview_raw_file(
            file_path=src,
            delimiter=payload.delimiter,
            has_header=payload.has_header,
            encoding=payload.encoding,
            offset=payload.offset,
            max_rows=payload.max_rows,
            exclude_cols=payload.exclude_cols,
            label_col=payload.label_col,
            transpose=payload.transpose,
            column_splits=payload.column_splits
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Error previewing file: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error previewing file: {str(e)}")


@router.post("/register")
def register_dataset(
    project_id: str = Form(...),
    name: str = Form(...),
    file_path: str = Form(...),
    delimiter: str = Form(default=","),
    has_header: bool = Form(default=False),
    encoding: str = Form(default="utf-8"),
    label_col: Optional[str] = Form(default=None),
    exclude_cols: Optional[str] = Form(default=None),
    transpose: bool = Form(default=False),
    schema_config: Optional[str] = Form(default=None),
    missing_strategy: Optional[str] = Form(default="zero"),
    split_config: Optional[str] = Form(default=None),
    column_splits: Optional[str] = Form(default=None)
):
    """
    Registers a raw data file (CSV, TXT, TSV, JSON, NPY, NPZ) into the project as a persistent dataset.
    Supports excluding columns (e.g. ID, timestamp), specifying label columns, missing value strategy,
    train/val split config, and multi-modal schema config.
    """
    try:
        project_id = validate_safe_id(project_id, "project_id")
    except SecurityError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if not file_path or not file_path.strip():
        raise HTTPException(status_code=400, detail="file_path is required")

    try:
        src = resolve_allowed_input_path(file_path)
    except SecurityError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        res = DataManager.register_dataset(
            project_id=project_id,
            name=name,
            source_path=src,
            delimiter=delimiter,
            has_header=has_header,
            encoding=encoding,
            label_col=label_col if label_col and label_col.strip() else None,
            exclude_cols=exclude_cols if exclude_cols and exclude_cols.strip() else None,
            transpose=transpose,
            schema_config=schema_config if schema_config and schema_config.strip() else None,
            missing_strategy=missing_strategy,
            split_config=split_config,
            column_splits=column_splits if column_splits and column_splits.strip() else None
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except SecurityError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Error registering dataset: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error registering dataset: {str(e)}")

    # Clean up temporary upload file after successful registration
    try:
        src.resolve().relative_to(TEMP_DIR.resolve())
        in_temp = True
    except ValueError:
        in_temp = False
    if in_temp and src.suffix.lower() != ".zip":
        try:
            src.unlink()
        except OSError:
            pass

    return res


@router.put("/{dataset_id}")
def update_dataset(
    dataset_id: str,
    payload: DatasetUpdateConfig
):
    """Renames dataset or updates its schema_config / metadata_json."""
    try:
        return DataManager.update_dataset(
            dataset_id=dataset_id,
            name=payload.name,
            metadata=payload.metadata,
            schema_config=payload.schema_config,
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/{dataset_id}")
def delete_dataset(dataset_id: str):
    """Deletes dataset from project and removes .npz file from disk."""
    try:
        return DataManager.delete_dataset(dataset_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/{dataset_id}/sample_ids", response_model=List[str])
def get_dataset_sample_ids(dataset_id: str):
    """Returns sample IDs list for input traceability."""
    try:
        return DataManager.load_sample_ids(dataset_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/{dataset_id}/extra_columns", response_model=Dict[str, Any])
def get_dataset_extra_columns(dataset_id: str):
    """Returns available extra metadata/non-signal column names from the main table for optional export."""
    try:
        cols = DataManager.get_available_extra_columns(dataset_id)
        return {"dataset_id": dataset_id, "extra_columns": cols}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/{dataset_id}/split", response_model=Dict[str, Any])
def split_registered_dataset(
    dataset_id: str,
    payload: DatasetSplitRequest,
):
    """
    Splits a registered dataset into persistent Train / optional Validation / optional Test child datasets
    using deterministic seeded splitting. Preserves sample IDs, labels, and extra/export-only columns.
    """
    try:
        return DataManager.split_dataset(
            dataset_id=dataset_id,
            test_size=payload.test_size,
            val_size=payload.val_size,
            seed=payload.seed,
            shuffle=payload.shuffle,
            stratify=payload.stratify,
            name_prefix=payload.name_prefix,
        )
    except (DatasetNotFoundError, FileNotFoundError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/{dataset_id}/balance_preview", response_model=Dict[str, Any])
def get_dataset_balance_preview(
    dataset_id: str,
    columns: Optional[str] = Query(default=None, description="Optional comma-separated column names to preview group distribution"),
):
    """
    Returns available balance columns (label + extra/metadata columns) and current group distribution
    for a registered dataset, along with split-role metadata.
    """
    col_list = [c.strip() for c in columns.split(",") if c.strip()] if columns else None
    try:
        return DataManager.get_balance_preview(
            dataset_id=dataset_id,
            balance_columns=col_list,
        )
    except (DatasetNotFoundError, FileNotFoundError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/{dataset_id}/balance", response_model=Dict[str, Any])
def balance_registered_dataset(
    dataset_id: str,
    payload: DatasetBalanceRequest,
):
    """
    Balances a registered dataset across one or more label/metadata columns using undersampling,
    oversampling, hybrid resampling, signal jitter augmentation, or SMOTE interpolation, saving
    the result as a new persistent dataset.
    """
    try:
        return DataManager.balance_dataset(
            dataset_id=dataset_id,
            balance_columns=payload.balance_columns,
            strategy=payload.strategy,
            target_count=payload.target_count,
            seed=payload.seed,
            noise_std=payload.noise_std,
            k_neighbors=payload.k_neighbors,
            shuffle=payload.shuffle,
            name=payload.name,
        )
    except (DatasetNotFoundError, FileNotFoundError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/{dataset_id}/shuffle", response_model=Dict[str, Any])
def shuffle_registered_dataset(
    dataset_id: str,
    payload: DatasetShuffleRequest,
):
    """
    Shuffles a registered dataset's rows deterministically across N sequential permutation passes
    (full, within_groups, or block mode), saving the result as a new persistent dataset with
    aligned signals, labels, sample IDs, extra columns, and source_row_indices.
    """
    try:
        return DataManager.shuffle_dataset(
            dataset_id=dataset_id,
            n_shuffles=payload.n_shuffles,
            seed=payload.seed,
            mode=payload.mode,
            group_by=payload.group_by,
            shuffle_group_order=payload.shuffle_group_order,
            block_size=payload.block_size,
            shuffle_within_blocks=payload.shuffle_within_blocks,
            preserve_head=payload.preserve_head,
            preserve_tail=payload.preserve_tail,
            avoid_identity=payload.avoid_identity,
            name=payload.name,
        )
    except (DatasetNotFoundError, FileNotFoundError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/{dataset_id}/split_columns", response_model=Dict[str, Any])
def split_registered_dataset_columns(
    dataset_id: str,
    payload: DatasetSplitColumnRequest
):
    """Applies a column split rule to a registered dataset's metadata/extra columns without mutating ML signal data."""
    if isinstance(payload.rule, dict):
        rule = dict(payload.rule)
    else:
        rule = {
            "source_col": payload.source_col,
            "delimiter": payload.delimiter,
            "use_regex": payload.use_regex,
            "targets": payload.targets,
            "new_columns": payload.new_columns,
            "keep_source": payload.keep_source,
            "export_only": payload.export_only,
        }
    try:
        return DataManager.apply_split_to_registered_dataset(
            dataset_id=dataset_id,
            rule=rule,
            offset=payload.offset,
            max_rows=payload.max_rows,
        )
    except (DatasetNotFoundError, FileNotFoundError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.delete("/{dataset_id}/split_columns/{split_idx}", response_model=Dict[str, Any])
def delete_registered_dataset_split_column(
    dataset_id: str,
    split_idx: int,
    offset: int = Query(default=0, ge=0),
    max_rows: int = Query(default=10, ge=1, le=200)
):
    """Removes a previously applied column split rule and its generated extra columns from a registered dataset."""
    try:
        return DataManager.remove_split_from_registered_dataset(
            dataset_id=dataset_id,
            split_idx=split_idx,
            offset=offset,
            max_rows=max_rows,
        )
    except (DatasetNotFoundError, FileNotFoundError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.patch("/{dataset_id}/extra_columns", response_model=Dict[str, Any])
def update_registered_dataset_extra_column(
    dataset_id: str,
    payload: ExtraColumnRoleUpdate
):
    """Toggles a non-signal extra column between 'export_only' and 'ignore' on a registered dataset."""
    try:
        return DataManager.update_registered_extra_column_role(
            dataset_id=dataset_id,
            column_name=payload.column_name,
            role=payload.role,
            offset=payload.offset,
            max_rows=payload.max_rows,
        )
    except (DatasetNotFoundError, FileNotFoundError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/{dataset_id}/io_schema", response_model=Dict[str, Any])
def get_dataset_io_schema(dataset_id: str):
    """Returns dataset IO schema, signal length, channels, available derived channels, and targets."""
    try:
        return DataManager.get_dataset_io_schema(dataset_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/{dataset_id}/export_csv")
def export_dataset_csv(
    dataset_id: str,
    extra_cols: Optional[str] = Query(default=None, description="Optional comma-separated extra columns to include alongside export_only columns")
):
    """
    Exports a registered dataset as CSV with input_id, export_only + requested extra columns,
    aligned data columns, and optional label column.
    """
    try:
        data, labels, record = DataManager.load_dataset_arrays(dataset_id)
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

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

    extra_cols_list = [c.strip() for c in extra_cols.split(",") if c.strip()] if extra_cols else None
    npz_path = resolve_storage_path(record.get("file_path"))
    selected_extra_cols, extra_dict = DataManager.resolve_export_columns(
        dataset_id,
        requested_extra_cols=extra_cols_list,
        expected_count=n_rows,
        feature_npz_path=npz_path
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

    output.seek(0)
    safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(record.get("name") or dataset_id)).strip("_") or dataset_id
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}.csv"'}
    )



@router.get("/preview/{dataset_id}", response_model=Dict[str, Any])
def preview_dataset(
    dataset_id: str,
    offset: int = Query(default=0, ge=0),
    max_rows: int = Query(default=10, ge=1, le=200)
):
    """Returns sample rows, waveform previews, and statistics for a dataset with pagination."""
    try:
        return DataManager.get_preview(dataset_id, offset=offset, max_rows=max_rows)
    except (DatasetNotFoundError, FileNotFoundError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        status = 404 if "not found" in str(e).lower() else 400
        raise HTTPException(status_code=status, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to preview dataset: {str(e)}")


@router.get("/list/{project_id}")
def list_project_datasets(project_id: str):
    """Lists all datasets belonging to a project."""
    with get_db_connection() as conn:
        rows = conn.execute("SELECT * FROM datasets WHERE project_id = ? ORDER BY created_at DESC", (project_id,)).fetchall()
        result = []
        for r in rows:
            d = dict(r)
            d["num_rows"] = d.get("row_count", 0)
            d["total_rows"] = d.get("row_count", 0)
            d["num_cols"] = d.get("col_count", 0)
            d["total_cols"] = d.get("col_count", 0)
            result.append(d)
        return result
