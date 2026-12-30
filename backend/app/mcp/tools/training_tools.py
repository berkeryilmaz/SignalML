"""
MCP tools for model training execution, status monitoring, history management,
and batch prediction CSV export.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from mcp.server.fastmcp import FastMCP

from app.api import training as api_training
from app.mcp.helpers import (
    CREATE_ANNOTATIONS,
    DESTRUCTIVE_ANNOTATIONS,
    READ_ONLY_ANNOTATIONS,
    UPDATE_ANNOTATIONS,
    register_tool,
    run_sync,
    save_export_artifact,
)
from app.schemas.training import TrainingConfig


def register_training_tools(mcp: FastMCP) -> None:
    """Registers all model training and batch inference MCP tools."""

    async def start_training(
        model_id: str,
        dataset_id: str,
        val_dataset_id: Optional[str] = None,
        test_dataset_id: Optional[str] = None,
        epochs: int = 20,
        batch_size: int = 32,
        learning_rate: float = 0.001,
        optimizer: str = "adam",
        loss: Optional[str] = None,
        metrics: Optional[List[str]] = None,
        val_split: float = 0.2,
        test_split: float = 0.0,
        shuffle: bool = True,
        stratify: bool = False,
        early_stopping: bool = True,
        patience: int = 5,
        restore_best_weights: bool = True,
        seed: Optional[int] = 42,
        resume: bool = False,
        reset_weights: bool = False,
        frozen_layers: Optional[List[str]] = None,
        idec_mode: bool = False,
        n_clusters: int = 5,
        gamma: float = 0.1,
        pretrain_epochs: int = 5,
        update_interval: int = 1,
    ) -> Dict[str, Any]:
        """Starts asynchronous model training in a background worker thread with configurable train/val/test splits (or optional external val/test datasets), deterministic seed, final weight selection via restore_best_weights (True to restore best-epoch weights with lowest val_loss/loss, False to keep final-epoch weights; operates independently of early_stopping across both standard Keras and IDEC deep clustering training), and optional pre-training weight reset via reset_weights (True to re-initialize model weights from scratch before training; cannot be combined with resume=True)."""

        def _do_start() -> Dict[str, Any]:
            cfg = TrainingConfig(
                model_id=model_id,
                dataset_id=dataset_id,
                val_dataset_id=val_dataset_id,
                test_dataset_id=test_dataset_id,
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                optimizer=optimizer,
                loss=loss,
                metrics=metrics,
                val_split=val_split,
                test_split=test_split,
                shuffle=shuffle,
                stratify=stratify,
                early_stopping=early_stopping,
                patience=patience,
                restore_best_weights=restore_best_weights,
                seed=seed,
                resume=resume,
                reset_weights=reset_weights,
                frozen_layers=frozen_layers,
                idec_mode=idec_mode,
                n_clusters=n_clusters,
                gamma=gamma,
                pretrain_epochs=pretrain_epochs,
                update_interval=update_interval,
            )
            return api_training.start_training(cfg)

        return await run_sync(_do_start)

    async def get_training_status(job_id: str) -> Dict[str, Any]:
        """Returns live or persisted training progress, loss/metric history, evaluation results, compute device & VRAM telemetry (execution_device, gpu_used, gpu_device_name, and evaluation.training_summary.gpu_memory_mb), and weight restoration summary (weight_selection, weights_epoch, restore_best_weights)."""
        return await run_sync(api_training.get_training_status, job_id)

    async def cancel_training(job_id: str) -> Dict[str, Any]:
        """Signals an active training job to stop gracefully at the next epoch boundary."""
        return await run_sync(api_training.cancel_training, job_id)

    async def get_training_history(model_id: str) -> List[Dict[str, Any]]:
        """Retrieves all past training runs and their metrics/evaluations for a model."""
        return await run_sync(api_training.get_model_training_history, model_id)

    async def delete_training_run(run_id: str) -> Dict[str, Any]:
        """Deletes a training run record from the database."""
        return await run_sync(api_training.delete_training_run, run_id)

    async def run_batch_predictions(
        model_id: str,
        dataset_id: str,
        extra_cols: Optional[List[str]] = None,
        filename: Optional[str] = None,
        preview_rows: int = 20,
    ) -> Dict[str, Any]:
        """Runs batch inference on a dataset and saves predictions to a CSV artifact in EXPORTS_DIR."""

        def _do_predict() -> Dict[str, Any]:
            extra_cols_str = ",".join(extra_cols) if extra_cols else None
            resp = api_training.export_predictions_csv(
                model_id,
                dataset_id,
                extra_cols=extra_cols_str,
            )
            default_name = f"predictions_{model_id[:8]}_{dataset_id[:8]}.csv"
            return save_export_artifact(
                content=resp.body,
                default_filename=default_name,
                custom_filename=filename,
                preview_rows=preview_rows,
            )

        return await run_sync(_do_predict)

    register_tool(mcp, start_training, annotations=CREATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, get_training_status, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, cancel_training, annotations=UPDATE_ANNOTATIONS, mutating=True)
    register_tool(mcp, get_training_history, annotations=READ_ONLY_ANNOTATIONS, mutating=False)
    register_tool(mcp, delete_training_run, annotations=DESTRUCTIVE_ANNOTATIONS, mutating=True)
    register_tool(mcp, run_batch_predictions, annotations=CREATE_ANNOTATIONS, mutating=True)
