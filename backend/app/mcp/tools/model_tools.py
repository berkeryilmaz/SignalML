"""
MCP tools for Neural Network graph validation, model CRUD, layer freezing,
model import/export, custom Keras layers, and IDEC cluster probability analysis.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import keras
import numpy as np
from mcp.server.fastmcp import FastMCP

from app.api import models as api_models
from app.core.config import MODELS_DIR
from app.core.database import get_db_connection
from app.mcp.helpers import (
    CREATE_ANNOTATIONS,
    DESTRUCTIVE_ANNOTATIONS,
    READ_ONLY_ANNOTATIONS,
    UPDATE_ANNOTATIONS,
    is_read_only_mode,
    register_tool,
    resolve_safe_input_path,
    run_sync,
    save_export_artifact,
    unwrap_response_data,
)
from app.services.keras_model_builder import ClusteringLayer, KerasModelBuilder


def _summarize_keras_model(model: keras.Model) -> Dict[str, Any]:
    """Builds a SignalML model summary dictionary from an instantiated Keras model."""
    trainable = int(np.sum([np.prod(v.shape) for v in model.trainable_weights]))
    non_trainable = int(np.sum([np.prod(v.shape) for v in model.non_trainable_weights]))
    layers_info: List[Dict[str, Any]] = []
    for idx, layer in enumerate(model.layers):
        out_shape = getattr(layer, "output_shape", None)
        if out_shape is None and hasattr(layer, "output"):
            try:
                out_shape = tuple(layer.output.shape)
            except Exception:
                out_shape = None
        layers_info.append(
            {
                "node_id": str(idx + 1),
                "layer_type": layer.__class__.__name__,
                "output_shape": list(out_shape) if isinstance(out_shape, tuple) else out_shape,
                "params": int(layer.count_params()),
            }
        )
    input_shape = getattr(model, "input_shape", None)
    output_shape = getattr(model, "output_shape", None)
    return {
        "total_params": trainable + non_trainable,
        "trainable_params": trainable,
        "non_trainable_params": non_trainable,
        "layers": layers_info,
        "input_shapes": [list(input_shape)] if input_shape else [],
        "output_shapes": [list(output_shape)] if output_shape else [],
    }


def _extract_filename_from_disposition(
    headers: Optional[Dict[str, str]],
    fallback: str,
) -> str:
    if not headers:
        return fallback
    for key, val in headers.items():
        if key.lower() == "content-disposition" and val:
            match = re.search(r'filename="([^"]+)"', val)
            if match:
                return match.group(1)
    return fallback


def register_model_tools(mcp: FastMCP) -> None:
    """Registers all Neural Network model, custom layer, and IDEC tools."""

    async def validate_model_graph(graph: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validates a Neural Network graph and infers intermediate tensor shapes and parameter counts.

        Preferred canonical NNBuilder LiteGraph JSON format:
        {
          "nodes": [
            {"id": 1, "type": "keras/input", "title": "Input", "properties": {"shape": "512, 1"}},
            {"id": 2, "type": "keras/conv1d", "properties": {"filters": 32, "kernel_size": 5, "activation": "relu"}},
            {"id": 3, "type": "keras/global_averagepooling1d", "properties": {}},
            {"id": 4, "type": "keras/dense", "properties": {"units": 4, "activation": "softmax"}},
            {"id": 5, "type": "keras/output", "properties": {"activation": "softmax"}}
          ],
          "links": [
            [1, 1, 0, 2, 0, "Tensor"],
            [2, 2, 0, 3, 0, "Tensor"],
            [3, 3, 0, 4, 0, "Tensor"],
            [4, 4, 0, 5, 0, "Tensor"]
          ]
        }
        Link tuple format: [link_id, origin_node_id, origin_slot, target_node_id, target_slot, "Tensor"].
        For multi-input layers (e.g. keras/concatenate, keras/add, keras/multihead_attention), connect
        each branch to distinct target slots (0, 1, ...). Shorthand inputs (unprefixed layer types,
        string IDs, `edges`/`connections` dict links, omitted `pos`/`inputs`/`outputs`) are also accepted.
        Multi-channel Input node `properties.channels` supports `"raw"`, `"raw_all"` (expands to all
        dataset channels), `"group:<name>"`, `"ch:<idx>"` / `"channel:<idx>"` / `"channel_<idx>"`,
        derived ops (`derivative_1`, `derivative_2`, `region_mask`, `envelope_rms`, `rolling_mean`,
        `rolling_std`, `fft_magnitude`), and per-channel derivations (`"<base>:<op>"`, e.g. `"raw_all:derivative_1"`).
        """
        return await run_sync(api_models.validate_keras_graph, {"graph": graph})

    async def build_model(
        project_id: str,
        name: str,
        graph: Dict[str, Any],
        task_type: str = "classification",
        optimizer: str = "adam",
        learning_rate: float = 0.001,
        loss: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Builds, compiles, saves, and registers a Keras Functional API model from a LiteGraph JSON.

        Automatically normalizes the saved graph into canonical NNBuilder LiteGraph format (positive
        integer node/link IDs, `keras/<layer>` types, wired node `inputs[].link` and `outputs[].links`,
        `last_node_id`/`last_link_id`, and topological DAG `pos` coordinates when omitted) so all layers
        render cleanly connected in NNBuilder without manual rewiring.
        Input node `properties.channels` accepts `"raw"`, `"raw_all"`, `"group:<name>"`, `"ch:<idx>"`,
        derived feature channels, and `"<base>:<op>"` per-channel derivations (e.g. `"group:a:derivative_1"`).
        """
        payload = {
            "project_id": project_id,
            "name": name,
            "graph": graph,
            "task_type": task_type,
            "optimizer": optimizer,
            "learning_rate": learning_rate,
            "loss": loss,
        }
        return await run_sync(api_models.build_and_save_model, payload)

    async def list_models(project_id: str) -> List[Dict[str, Any]]:
        """Lists all saved models in a project along with their most recent training dataset metadata."""
        return await run_sync(api_models.list_project_models, project_id)

    async def get_model(model_id: str) -> Dict[str, Any]:
        """Retrieves full model metadata, LiteGraph architecture, and summary for a model ID."""
        return await run_sync(lambda: unwrap_response_data(api_models.get_model(model_id)))

    async def update_model(
        model_id: str,
        graph: Optional[Dict[str, Any]] = None,
        name: Optional[str] = None,
        task_type: Optional[str] = None,
        optimizer: str = "adam",
        learning_rate: float = 0.001,
        loss: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Updates an existing model's graph architecture/configuration and rebuilds weights.
        Automatically normalizes the saved graph into canonical NNBuilder LiteGraph JSON with wired
        input/output slot links and valid layout coordinates. Input node `properties.channels` supports
        `"raw"`, `"raw_all"`, `"group:<name>"`, `"ch:<idx>"`, derived ops, and `"<base>:<op>"`.
        """

        def _do_update() -> Dict[str, Any]:
            resolved_graph = graph
            if resolved_graph is None:
                with get_db_connection() as conn:
                    row = conn.execute(
                        "SELECT graph_json FROM models WHERE id = ?",
                        (model_id,),
                    ).fetchone()
                    if not row:
                        raise ValueError(f"Model '{model_id}' not found")
                    resolved_graph = json.loads(row["graph_json"] or "{}")

            payload: Dict[str, Any] = {"graph": resolved_graph}
            if name is not None:
                payload["name"] = name
            if task_type is not None:
                payload["task_type"] = task_type
            if optimizer is not None:
                payload["optimizer"] = optimizer
            if learning_rate is not None:
                payload["learning_rate"] = learning_rate
            if loss is not None:
                payload["loss"] = loss
            return unwrap_response_data(api_models.update_model(model_id, payload))

        return await run_sync(_do_update)

    async def freeze_model_layers(
        model_id: str,
        frozen_layers: List[str],
        learning_rate: float = 0.001,
        optimizer: str = "adam",
    ) -> Dict[str, Any]:
        """Selectively freezes or unfreezes model layers while preserving trained weights."""
        payload = {
            "frozen_layers": frozen_layers,
            "learning_rate": learning_rate,
            "optimizer": optimizer,
        }
        return await run_sync(api_models.freeze_model_layers, model_id, payload)

    async def reset_model_weights(
        model_id: str,
        seed: Optional[int] = None,
        preserve_freeze_state: bool = True,
        optimizer: Optional[str] = None,
        learning_rate: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Re-initializes a saved model's weights and optimizer state from scratch while preserving its architecture (and optionally its layer freeze state). Fails with an error if a training job is currently active for the model."""
        payload: Dict[str, Any] = {
            "seed": seed,
            "preserve_freeze_state": preserve_freeze_state,
        }
        if optimizer is not None:
            payload["optimizer"] = optimizer
        if learning_rate is not None:
            payload["learning_rate"] = learning_rate
        return await run_sync(lambda: unwrap_response_data(api_models.reset_model_weights(model_id, payload)))

    async def import_model_from_file(
        project_id: str,
        file_path: str,
        name: Optional[str] = None,
        task_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Imports a .keras, .h5, or .json (LiteGraph or Keras model_from_json) model from DATA_DIR/STORAGE_DIR."""

        def _do_import() -> Dict[str, Any]:
            if not project_id or not project_id.strip():
                raise ValueError("project_id is required")

            resolved_path = resolve_safe_input_path(file_path)
            suffix = resolved_path.suffix.lower()
            if suffix not in (".keras", ".h5", ".json"):
                raise ValueError(
                    "Unsupported model format. Only .keras, .h5, or .json files can be imported."
                )

            content = resolved_path.read_bytes()
            if len(content) == 0:
                raise ValueError("Input model file is empty.")

            model_name = name.strip() if name and name.strip() else resolved_path.stem
            model_id = str(uuid.uuid4())
            dest_dir = MODELS_DIR / project_id
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_weights_path = dest_dir / f"{model_id}.keras"

            detected_task_type = task_type or "classification"
            graph_data: Dict[str, Any] = {}
            summary: Dict[str, Any] = {}

            if suffix in (".keras", ".h5"):
                if suffix == ".keras":
                    dest_weights_path.write_bytes(content)
                    load_target = dest_weights_path
                else:
                    load_target = resolved_path

                try:
                    model = keras.models.load_model(
                        str(load_target),
                        custom_objects={"ClusteringLayer": ClusteringLayer},
                    )
                except Exception as exc:
                    if dest_weights_path.exists():
                        dest_weights_path.unlink()
                    raise ValueError(f"Failed to load Keras model: {exc}") from exc

                summary = _summarize_keras_model(model)

                if not task_type:
                    out_shape = getattr(model, "output_shape", None)
                    in_shape = getattr(model, "input_shape", None)
                    if out_shape == in_shape:
                        detected_task_type = "reconstruction"
                    elif out_shape and len(out_shape) > 1 and out_shape[-1] == 1:
                        detected_task_type = "regression"
                    else:
                        detected_task_type = "classification"

                graph_data = api_models.keras_model_to_litegraph(model)

                if not getattr(model, "optimizer", None):
                    loss_fn = (
                        "mse"
                        if detected_task_type in ("regression", "reconstruction")
                        else "sparse_categorical_crossentropy"
                    )
                    metrics_list = (
                        ["mae"]
                        if detected_task_type in ("regression", "reconstruction")
                        else ["accuracy"]
                    )
                    model.compile(optimizer="adam", loss=loss_fn, metrics=metrics_list)
                    model.save(str(dest_weights_path))
                elif suffix == ".h5":
                    model.save(str(dest_weights_path))

            elif suffix == ".json":
                try:
                    parsed = json.loads(content.decode("utf-8"))
                except Exception as exc:
                    raise ValueError(f"Invalid JSON file: {exc}") from exc

                if isinstance(parsed, dict) and ("nodes" in parsed or "last_node_id" in parsed):
                    graph_data = parsed
                elif (
                    isinstance(parsed, dict)
                    and "graph" in parsed
                    and isinstance(parsed["graph"], dict)
                    and ("nodes" in parsed["graph"] or "last_node_id" in parsed["graph"])
                ):
                    graph_data = parsed["graph"]
                else:
                    graph_data = {}

                if graph_data:
                    graph_data = KerasModelBuilder.normalize_litegraph(graph_data)
                    if not task_type and api_models._has_clustering_layer(graph_data):
                        detected_task_type = "idec_clustering"
                    try:
                        model, summary = KerasModelBuilder.build_model(graph_data)
                        compiled_model = KerasModelBuilder.compile_model(
                            model=model,
                            optimizer="adam",
                            learning_rate=0.001,
                            loss=None,
                            task_type=detected_task_type,
                        )
                        compiled_model.save(str(dest_weights_path))
                    except Exception as exc:
                        if dest_weights_path.exists():
                            dest_weights_path.unlink()
                        raise ValueError(f"Failed to build model from graph JSON: {exc}") from exc
                else:
                    try:
                        json_str = json.dumps(parsed) if isinstance(parsed, dict) else str(parsed)
                        model = keras.models.model_from_json(json_str)
                        loss_fn = (
                            "mse"
                            if detected_task_type in ("regression", "reconstruction")
                            else "sparse_categorical_crossentropy"
                        )
                        model.compile(optimizer="adam", loss=loss_fn)
                        model.save(str(dest_weights_path))
                        summary = _summarize_keras_model(model)
                        graph_data = api_models.keras_model_to_litegraph(model)
                    except Exception as exc:
                        if dest_weights_path.exists():
                            dest_weights_path.unlink()
                        raise ValueError(f"Failed to parse Keras architecture JSON: {exc}") from exc

            now = datetime.now(timezone.utc).isoformat()
            with get_db_connection() as conn:
                conn.execute(
                    """
                    INSERT INTO models (
                        id, project_id, name, task_type, graph_json, summary_json,
                        weights_path, trainable_params, non_trainable_params, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        model_id,
                        project_id,
                        model_name,
                        detected_task_type,
                        json.dumps(graph_data),
                        json.dumps(summary),
                        str(dest_weights_path),
                        summary.get("trainable_params", 0),
                        summary.get("non_trainable_params", 0),
                        now,
                        now,
                    ),
                )
                conn.execute(
                    "UPDATE projects SET active_model_id = ?, updated_at = ? WHERE id = ?",
                    (model_id, now, project_id),
                )
                conn.commit()

            return {
                "model_id": model_id,
                "name": model_name,
                "task_type": detected_task_type,
                "trainable_params": summary.get("trainable_params", 0),
                "total_params": summary.get("total_params", 0),
                "weights_path": str(dest_weights_path),
                "summary": summary,
                "graph": graph_data,
            }

        return await run_sync(_do_import)

    async def export_model_python(
        model_id: Optional[str] = None,
        graph: Optional[Dict[str, Any]] = None,
        model_name: str = "SignalML_Model",
        task_type: str = "classification",
        val_split: Optional[float] = None,
        test_split: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Generates standalone runnable Keras Functional API Python code from a saved model or graph."""

        def _do_export() -> Dict[str, Any]:
            if model_id:
                resp = api_models.export_model_python(
                    model_id,
                    val_split=val_split,
                    test_split=test_split,
                    seed=seed,
                )
                body = getattr(resp, "body", b"")
                code = body.decode("utf-8") if isinstance(body, (bytes, bytearray)) else str(body)
                with get_db_connection() as conn:
                    row = conn.execute("SELECT name FROM models WHERE id = ?", (model_id,)).fetchone()
                resolved_name = (row["name"] if row and row["name"] else None) or model_name
                return {
                    "code": code,
                    "model_id": model_id,
                    "model_name": resolved_name,
                }

            if graph is None:
                raise ValueError("Either model_id or graph must be provided.")

            eff_val = float(val_split) if val_split is not None else 0.2
            eff_test = float(test_split) if test_split is not None else 0.0
            eff_seed = int(seed) if seed is not None else 42
            code = KerasModelBuilder.generate_functional_python_code(
                graph_data=graph,
                model_name=model_name,
                task_type=task_type,
                val_split=eff_val,
                test_split=eff_test,
                seed=eff_seed,
            )
            return {
                "code": code,
                "model_id": None,
                "model_name": model_name,
            }

        return await run_sync(_do_export)

    async def delete_model(model_id: str) -> Dict[str, Any]:
        """Deletes a saved model from the database and removes its weights file from disk."""
        return await run_sync(api_models.delete_model, model_id)

    async def get_custom_layer_template() -> Dict[str, Any]:
        """Returns the default starter template for defining custom Keras layers."""
        return await run_sync(api_models.get_default_custom_layer_template)

    async def list_custom_layers(project_id: str) -> List[Dict[str, Any]]:
        """Lists all custom Keras layers registered in a project."""
        return await run_sync(api_models.list_custom_layers, project_id)

    async def create_custom_layer(
        project_id: str,
        name: str,
        code: str,
        class_name: str = "CustomSignalLayer",
        description: str = "",
    ) -> Dict[str, Any]:
        """Registers a new Python custom Keras layer for a project after syntax validation."""
        payload = {
            "project_id": project_id,
            "name": name,
            "class_name": class_name,
            "code": code,
            "description": description,
        }
        return await run_sync(api_models.create_custom_layer, payload)

    async def update_custom_layer(
        layer_id: str,
        name: Optional[str] = None,
        class_name: Optional[str] = None,
        code: Optional[str] = None,
        description: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Updates an existing custom Keras layer definition."""
        payload: Dict[str, Any] = {}
        if name is not None:
            payload["name"] = name
        if class_name is not None:
            payload["class_name"] = class_name
        if code is not None:
            payload["code"] = code
        if description is not None:
            payload["description"] = description
        return await run_sync(api_models.update_custom_layer, layer_id, payload)

    async def delete_custom_layer(layer_id: str) -> Dict[str, Any]:
        """Deletes a registered custom Keras layer."""
        return await run_sync(api_models.delete_custom_layer, layer_id)

    async def get_idec_probabilities(
        model_id: str,
        dataset_id: str,
        n_clusters: Optional[int] = None,
        calibrate: bool = True,
        epochs: int = 0,
        max_samples_preview: int = 50,
        include_pca_points: bool = False,
        include_cluster_waveforms: bool = False,
    ) -> Dict[str, Any]:
        """Computes IDEC soft cluster probabilities, clustering metrics, and cluster waveform summaries."""
        if is_read_only_mode() and epochs > 0:
            raise ValueError("IDEC fine-tuning (epochs > 0) is disabled in read-only mode")
        effective_calibrate = False if is_read_only_mode() else calibrate

        result = await run_sync(
            api_models.get_idec_probabilities,
            model_id,
            dataset_id,
            n_clusters=n_clusters,
            calibrate=effective_calibrate,
            epochs=epochs,
        )

        samples = result.get("samples") or []
        limit = max(0, int(max_samples_preview))
        result["samples_truncated"] = len(samples) > limit
        result["samples"] = samples[:limit]

        if not include_pca_points:
            result.pop("pca_points", None)
            result["pca_points_omitted"] = True
        else:
            result["pca_points_omitted"] = False

        if not include_cluster_waveforms:
            for stat in result.get("cluster_stats") or []:
                if isinstance(stat, dict) and "waveforms" in stat:
                    stat["waveforms"] = []
            result["cluster_waveforms_omitted"] = True
        else:
            result["cluster_waveforms_omitted"] = False

        return result

    async def export_idec_probabilities_csv(
        model_id: str,
        dataset_id: str,
        n_clusters: Optional[int] = None,
        calibrate: bool = True,
        epochs: int = 0,
        extra_cols: Optional[List[str]] = None,
        filename: Optional[str] = None,
        preview_rows: int = 10,
    ) -> Dict[str, Any]:
        """Exports IDEC soft cluster probabilities and assignments to a CSV artifact in EXPORTS_DIR."""

        def _do_export() -> Dict[str, Any]:
            extra_cols_str = ",".join(extra_cols) if extra_cols else None
            resp = api_models.export_idec_probabilities_csv(
                model_id,
                dataset_id,
                n_clusters=n_clusters,
                calibrate=calibrate,
                epochs=epochs,
                extra_cols=extra_cols_str,
            )
            default_name = _extract_filename_from_disposition(
                dict(getattr(resp, "headers", {}) or {}),
                f"idec_cluster_probabilities_{model_id[:8]}_{dataset_id[:8]}.csv",
            )
            return save_export_artifact(
                content=resp.body,
                default_filename=default_name,
                custom_filename=filename,
                preview_rows=preview_rows,
            )

        return await run_sync(_do_export)

    register_tool(mcp, validate_model_graph, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, build_model, annotations=CREATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, list_models, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, get_model, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, update_model, annotations=UPDATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, freeze_model_layers, annotations=UPDATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, reset_model_weights, annotations=UPDATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, import_model_from_file, annotations=CREATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, export_model_python, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, delete_model, annotations=DESTRUCTIVE_ANNOTATIONS, mutating=True)
    register_tool(mcp, get_custom_layer_template, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, list_custom_layers, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, create_custom_layer, annotations=CREATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, update_custom_layer, annotations=UPDATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, delete_custom_layer, annotations=DESTRUCTIVE_ANNOTATIONS, mutating=True)
    register_tool(
        mcp,
        get_idec_probabilities,
        annotations=READ_ONLY_ANNOTATIONS if is_read_only_mode() else UPDATE_ANNOTATIONS,
        mutating=False,
    )
    register_tool(mcp, export_idec_probabilities_csv, annotations=CREATE_ANNOTATIONS, mutating=True)
