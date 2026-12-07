"""
MCP tools for neural network intermediate layer inspection, feature extraction,
feature set management, dataset conversion, and CSV export.
"""

from __future__ import annotations

import csv
import io
from typing import Any, Dict, List, Optional

import numpy as np
from mcp.server.fastmcp import FastMCP

from app.api import feature_extraction as api_features
from app.core.config import resolve_storage_path
from app.mcp.helpers import (
    CREATE_ANNOTATIONS,
    DESTRUCTIVE_ANNOTATIONS,
    READ_ONLY_ANNOTATIONS,
    UPDATE_ANNOTATIONS,
    register_tool,
    run_sync,
    save_export_artifact,
)
from app.schemas.clustering import FeatureExtractionRequest
from app.services.data_manager import DataManager
from app.services.feature_extraction import FeatureExtractor


def register_feature_tools(mcp: FastMCP) -> None:
    """Registers all intermediate layer feature extraction MCP tools."""

    async def get_model_layers(model_id: str) -> Dict[str, Any]:
        """Inspects a saved Keras model and returns selectable intermediate layers with shapes."""
        return await run_sync(api_features.get_model_layers, model_id)

    async def extract_features(
        model_id: str,
        dataset_id: str,
        layer_name: str,
        sample_limit: Optional[int] = None,
        batch_size: int = 32,
    ) -> Dict[str, Any]:
        """Computes intermediate layer outputs for a dataset and saves the extracted feature set."""

        def _do_extract() -> Dict[str, Any]:
            req = FeatureExtractionRequest(
                model_id=model_id,
                dataset_id=dataset_id,
                layer_name=layer_name,
                sample_limit=sample_limit,
                batch_size=batch_size,
            )
            return api_features.extract_features(req)

        return await run_sync(_do_extract)

    async def list_features(project_id: str) -> List[Dict[str, Any]]:
        """Lists all saved feature sets in a project with dataset, model, and extra-column metadata."""
        return await run_sync(api_features.list_extracted_features, project_id)

    async def rename_feature_set(feature_id: str, name: str) -> Dict[str, Any]:
        """Updates the display name/label of an extracted feature set."""
        return await run_sync(api_features.update_feature_name, feature_id, {"name": name})

    async def save_features_as_dataset(
        feature_id: str,
        custom_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Saves an extracted feature matrix as a persistent dataset in the project."""
        payload = {"name": custom_name} if custom_name else {}
        return await run_sync(api_features.save_features_as_dataset, feature_id, payload)

    async def export_features_csv(
        feature_id: str,
        extra_cols: Optional[List[str]] = None,
        filename: Optional[str] = None,
        preview_rows: int = 10,
    ) -> Dict[str, Any]:
        """Exports an extracted feature matrix with sample IDs and optional extra columns to CSV."""

        def _do_export() -> Dict[str, Any]:
            try:
                features, labels, record = FeatureExtractor.load_feature_matrix(feature_id)
            except Exception as exc:
                raise ValueError(f"Feature not found: {exc}") from exc

            num_samples, dim = features.shape
            sample_ids: Optional[List[str]] = None
            fp = resolve_storage_path(record.get("file_path"))

            try:
                if fp and fp.exists():
                    with np.load(str(fp), allow_pickle=False) as fnpz:
                        if "sample_ids" in fnpz:
                            s_ids = [
                                s.decode("utf-8") if isinstance(s, bytes) else str(s)
                                for s in fnpz["sample_ids"]
                            ]
                            if len(s_ids) == num_samples:
                                sample_ids = s_ids
            except Exception:
                pass

            if sample_ids is None or DataManager._is_default_zero_indexed(sample_ids):
                if record.get("dataset_id"):
                    try:
                        resolved_sids = DataManager.load_sample_ids(
                            record["dataset_id"],
                            expected_count=num_samples,
                        )
                        if resolved_sids and len(resolved_sids) == num_samples:
                            sample_ids = resolved_sids
                    except Exception:
                        pass

            if sample_ids is None or len(sample_ids) != num_samples:
                sample_ids = [str(i) for i in range(num_samples)]

            requested_cols = [c.strip() for c in extra_cols if c and c.strip()] if extra_cols else None
            selected_extra_cols, extra_dict = DataManager.resolve_export_columns(
                record.get("dataset_id"),
                requested_extra_cols=requested_cols,
                expected_count=num_samples,
                feature_npz_path=fp,
            )

            layer_prefix = (record.get("layer_id") or "feat").replace(" ", "_")

            output = io.StringIO()
            writer = csv.writer(output)

            header = ["input_id"] + selected_extra_cols + [f"{layer_prefix}_{i}" for i in range(dim)]
            if labels is not None:
                header.append("label")
            writer.writerow(header)

            for i in range(num_samples):
                row: List[Any] = [sample_ids[i]]
                for col in selected_extra_cols:
                    row.append(extra_dict[col][i])
                row.extend([float(val) for val in features[i]])
                if labels is not None:
                    try:
                        row.append(float(labels[i]))
                    except Exception:
                        row.append(str(labels[i]))
                writer.writerow(row)

            default_filename = f"features_{feature_id[:8]}_{layer_prefix.replace('/', '_')}.csv"
            return save_export_artifact(
                content=output.getvalue(),
                default_filename=default_filename,
                custom_filename=filename,
                preview_rows=preview_rows,
            )

        return await run_sync(_do_export)

    async def delete_feature_set(feature_id: str) -> Dict[str, Any]:
        """Deletes a saved feature extraction from the database and disk."""
        return await run_sync(api_features.delete_feature, feature_id)

    register_tool(mcp, get_model_layers, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, extract_features, annotations=CREATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, list_features, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, rename_feature_set, annotations=UPDATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, save_features_as_dataset, annotations=CREATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, export_features_csv, annotations=CREATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, delete_feature_set, annotations=DESTRUCTIVE_ANNOTATIONS, mutating=True)
