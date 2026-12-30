import os
import gc
import copy
import time
import json
import uuid
import hashlib
import logging
import threading
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
import numpy as np
import tensorflow as tf
import keras
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    silhouette_score,
    balanced_accuracy_score,
    roc_auc_score,
)

from app.core.config import MODELS_DIR, CHECKPOINTS_DIR, DATASETS_DIR, resolve_storage_path
from app.core.database import get_db_connection
from app.services.data_manager import DataManager
from app.services.split_utils import (
    apply_random_seed,
    compute_train_val_test_split,
    slice_array_or_list as _slice_data,
)
from app.services.keras_model_builder import (
    KerasModelBuilder,
    ClusteringLayer,
    PositionalEncoding,
    CustomSignalLayer,
)
from app.services.environment_info import (
    collect_execution_environment,
    get_gpu_memory_info,
    probe_gpu_execution,
)
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

_TF_ACTIVE_COUNT = 0
_TF_COUNT_LOCK = threading.Lock()


def acquire_tf_session() -> None:
    """Marks a TensorFlow/Keras execution scope as active."""
    global _TF_ACTIVE_COUNT
    with _TF_COUNT_LOCK:
        _TF_ACTIVE_COUNT += 1


def release_tf_session_if_idle(decrement: bool = False) -> bool:
    """
    Clears the Keras/TensorFlow backend session and triggers GC ONLY when no TF jobs are active.
    When decrement=True, atomically decrements _TF_ACTIVE_COUNT under _TF_COUNT_LOCK first.
    """
    global _TF_ACTIVE_COUNT
    with _TF_COUNT_LOCK:
        if decrement:
            _TF_ACTIVE_COUNT = max(0, _TF_ACTIVE_COUNT - 1)
        if _TF_ACTIVE_COUNT == 0:
            keras.backend.clear_session()
            gc.collect()
            return True
    return False


def _sanitize_json_floats(obj: Any) -> Any:
    """Recursively replaces NaN, +inf, -inf with None for compliant JSON serialization."""
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    elif isinstance(obj, dict):
        return {k: _sanitize_json_floats(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_sanitize_json_floats(v) for v in obj]
    return obj


def _summarize_split_indices(
    train_idx: Optional[Any],
    val_idx: Optional[Any],
    test_idx: Optional[Any],
) -> Dict[str, Any]:
    """Summarize train/val/test split indices with counts, SHA-256 digests, and previews."""
    summary: Dict[str, Any] = {}
    for name, idx in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        if idx is None:
            summary[name] = {
                "count": 0,
                "sha256": None,
                "preview_head": [],
                "preview_tail": [],
                "indices": None,
            }
            continue
        int_list = [int(i) for i in idx]
        count = len(int_list)
        if count == 0:
            summary[name] = {
                "count": 0,
                "sha256": None,
                "preview_head": [],
                "preview_tail": [],
                "indices": None,
            }
        else:
            digest = hashlib.sha256(",".join(str(i) for i in int_list).encode("utf-8")).hexdigest()
            summary[name] = {
                "count": count,
                "sha256": digest,
                "preview_head": int_list[:15],
                "preview_tail": int_list[-5:],
                "indices": int_list if 0 < count <= 2000 else None,
            }
    return summary


def _build_custom_objects(model_record: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Builds custom_objects mapping including built-in and user-defined custom_layer classes."""
    custom_objects: Dict[str, Any] = {
        "ClusteringLayer": ClusteringLayer,
        "PositionalEncoding": PositionalEncoding,
        "CustomSignalLayer": CustomSignalLayer,
    }
    if not model_record:
        return custom_objects

    raw_graph = model_record.get("graph_json")
    if not raw_graph:
        return custom_objects

    try:
        graph_data = json.loads(raw_graph) if isinstance(raw_graph, str) else raw_graph
    except Exception:
        return custom_objects

    if not isinstance(graph_data, dict):
        return custom_objects

    nodes = graph_data.get("nodes", [])
    if isinstance(nodes, dict):
        nodes = list(nodes.values())

    from app.core.security import safe_exec_custom_layer

    for node in nodes:
        if not isinstance(node, dict):
            continue
        if KerasModelBuilder.clean_node_type(node.get("type", "")) not in ("customlayer", "customsignallayer"):
            continue
        code = (node.get("properties") or {}).get("code")
        if not code:
            continue
        scope: Dict[str, Any] = {
            "keras": keras,
            "layers": keras.layers,
            "ops": keras.ops,
            "tf": tf,
            "np": np,
        }
        try:
            safe_exec_custom_layer(code, scope)
        except Exception as exc:
            logger.warning("Skipping invalid or unsafe custom layer code for model %s: %s", model_record.get("id"), exc)
            continue
        for name, obj in scope.items():
            if isinstance(obj, type) and issubclass(obj, keras.layers.Layer):
                custom_objects[name] = obj
                custom_objects[obj.__name__] = obj

    return custom_objects


def _encode_labels_deterministically(raw_labels: Any, record: Optional[Dict[str, Any]] = None) -> Optional[np.ndarray]:
    """
    Converts raw label arrays into numeric arrays.
    Numeric arrays are sanitized via nan_to_num; string/object categorical labels
    (e.g., datasets registered without schema_config) are deterministically encoded
    in sorted order (0..K-1) instead of failing with float conversion errors.
    """
    if raw_labels is None:
        return None
    arr = np.asarray(raw_labels)
    if arr.size == 0:
        return arr.astype(np.float32)
    if np.issubdtype(arr.dtype, np.bool_):
        return arr.astype(np.int32)
    if np.issubdtype(arr.dtype, np.number):
        return np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    flat = arr.reshape(-1)
    if arr.dtype == object and not any(isinstance(v, (str, bytes, np.bytes_)) for v in flat if v is not None):
        num_vals: List[float] = []
        all_num = True
        for v in flat:
            if v is None:
                num_vals.append(0.0)
            else:
                try:
                    fv = float(v)
                    num_vals.append(fv if np.isfinite(fv) else 0.0)
                except (TypeError, ValueError):
                    all_num = False
                    break
        if all_num:
            return np.asarray(num_vals, dtype=np.float32).reshape(arr.shape)

    str_vals: List[str] = []
    for v in flat:
        if isinstance(v, (bytes, np.bytes_)):
            s = v.decode("utf-8", errors="ignore").strip()
        elif v is None:
            s = ""
        elif isinstance(v, (float, np.floating)) and not np.isfinite(float(v)):
            s = ""
        else:
            s = str(v).strip()
        str_vals.append(s)

    known_classes: Optional[List[str]] = None
    if isinstance(record, dict):
        meta = record.get("metadata")
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except Exception:
                meta = {}
        if isinstance(meta, dict):
            ps = meta.get("pipeline_state") or {}
            if isinstance(ps, dict) and isinstance(ps.get("classes"), list) and ps["classes"]:
                known_classes = [str(c).strip() for c in ps["classes"]]

    if known_classes and all(s in known_classes for s in str_vals):
        c_map = {c: i for i, c in enumerate(known_classes)}
    else:
        unique_sorted = sorted(set(str_vals))
        c_map = {c: i for i, c in enumerate(unique_sorted)}
    return np.asarray([c_map[s] for s in str_vals], dtype=np.int32).reshape(arr.shape)


def _loss_to_str(loss_obj: Any) -> str:
    """Extracts a lowercase descriptive string from a Keras loss string, object, list, or dict."""
    if loss_obj is None:
        return ""
    if isinstance(loss_obj, (list, tuple)):
        return " ".join(_loss_to_str(item) for item in loss_obj)
    if isinstance(loss_obj, dict):
        return " ".join(_loss_to_str(v) for v in loss_obj.values())
    if isinstance(loss_obj, str):
        return loss_obj.lower()
    parts = [getattr(loss_obj, "name", "") or "", loss_obj.__class__.__name__, str(loss_obj)]
    return " ".join(str(p) for p in parts).lower()


def _compute_r2_accuracy(loss_val: Any, target_var: Optional[float]) -> Optional[float]:
    """Computes bounded R^2 reconstruction accuracy in [0.0, 1.0] from loss and target variance."""
    if loss_val is None or target_var is None:
        return None
    try:
        loss_f = float(loss_val)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(loss_f):
        return None
    if target_var > 1e-12:
        recon_acc = float(np.clip(1.0 - (loss_f / target_var), 0.0, 1.0))
    else:
        recon_acc = 1.0 if loss_f < 1e-9 else 0.0
    return round(recon_acc, 4)


def _align_target_to_shape(raw_arr: Any, out_shape: Any) -> np.ndarray:
    """Converts raw target array to float32, cleans NaNs/Infs, and aligns rank/dims to out_shape."""
    y_arr = np.nan_to_num(np.array(raw_arr, dtype=np.float32), copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    if len(out_shape) == 3:
        if y_arr.ndim == 2:
            y_arr = np.expand_dims(y_arr, axis=-1)
        elif y_arr.ndim == 1:
            y_arr = y_arr.reshape(len(y_arr), 1, 1)
        if out_shape[1] is not None and y_arr.shape[1] != out_shape[1]:
            if y_arr.shape[1] > out_shape[1]:
                y_arr = y_arr[:, :out_shape[1], :]
            else:
                y_arr = np.pad(y_arr, ((0, 0), (0, out_shape[1] - y_arr.shape[1]), (0, 0)))
        if out_shape[2] is not None and y_arr.shape[2] != out_shape[2]:
            if y_arr.shape[2] > out_shape[2]:
                y_arr = y_arr[:, :, :out_shape[2]]
            elif y_arr.shape[2] == 1 and out_shape[2] > 1:
                y_arr = np.repeat(y_arr, out_shape[2], axis=-1)
            else:
                y_arr = np.pad(y_arr, ((0, 0), (0, 0), (0, out_shape[2] - y_arr.shape[2])))
    elif len(out_shape) == 2:
        if y_arr.ndim > 2:
            y_arr = y_arr.reshape(len(y_arr), -1)
        elif y_arr.ndim == 1:
            y_arr = y_arr.reshape(-1, 1)
        if out_shape[1] is not None and y_arr.shape[1] != out_shape[1]:
            if y_arr.shape[1] > out_shape[1]:
                y_arr = y_arr[:, :out_shape[1]]
            else:
                y_arr = np.pad(y_arr, ((0, 0), (0, out_shape[1] - y_arr.shape[1])))
    return y_arr


class TrainingJob:
    def __init__(self, job_id: str, project_id: str, model_id: str, dataset_id: str, config: Dict[str, Any]):
        self.job_id = job_id
        self.project_id = project_id
        self.model_id = model_id
        self.dataset_id = dataset_id
        self.config = config

        self._lock = threading.Lock()
        self.status = "pending"  # pending, running, completed, stopped, failed
        self.current_epoch = 0
        self.total_epochs = config.get("epochs", 20)
        self.current_batch = 0
        self.total_batches: Optional[int] = None
        self.live_loss: Optional[float] = None
        self.history: Dict[str, List[Optional[float]]] = {}
        self.evaluation: Optional[Dict[str, Any]] = None
        self.error_message: Optional[str] = None

        self.start_time: float = 0.0
        self.elapsed_seconds: float = 0.0
        self.finished_at: float = 0.0
        self.execution_device: Optional[str] = None
        self.gpu_used: bool = False
        self.gpu_device_name: Optional[str] = None
        self.cancel_requested = threading.Event()
        self.thread: Optional[threading.Thread] = None

    def to_dict(self) -> Dict[str, Any]:
        with self._lock:
            status = self.status
            current_epoch = self.current_epoch
            total_epochs = self.total_epochs
            current_batch = self.current_batch
            total_batches = self.total_batches
            live_loss = self.live_loss
            history_snap = {k: list(v) for k, v in self.history.items()}
            eval_snap = copy.deepcopy(self.evaluation)
            error_msg = self.error_message
            elapsed = round(self.elapsed_seconds, 2)
            execution_device = self.execution_device
            gpu_used = self.gpu_used
            gpu_device_name = self.gpu_device_name
        return {
            "job_id": self.job_id,
            "project_id": self.project_id,
            "model_id": self.model_id,
            "dataset_id": self.dataset_id,
            "status": status,
            "current_epoch": current_epoch,
            "total_epochs": total_epochs,
            "current_batch": current_batch,
            "total_batches": total_batches,
            "live_loss": _sanitize_json_floats(live_loss),
            "history": _sanitize_json_floats(history_snap),
            "evaluation": _sanitize_json_floats(eval_snap),
            "error": error_msg,
            "elapsed_seconds": elapsed,
            "execution_device": execution_device,
            "gpu_used": gpu_used,
            "gpu_device_name": gpu_device_name,
        }


class PreparedDataset(tuple):
    def __new__(cls, X, y, record, sample_ids=None):
        return super().__new__(cls, (X, y, record))

    def __init__(self, X, y, record, sample_ids=None):
        self.X = X
        self.y = y
        self.record = record
        self.sample_ids = sample_ids or (record.get("sample_ids") if isinstance(record, dict) else [])


class CancelCallback(keras.callbacks.Callback):
    def __init__(
        self,
        job: TrainingJob,
        epoch_offset: int = 0,
        y_train_var: Optional[float] = None,
        y_val_var: Optional[float] = None,
        is_regression_task: bool = False,
        is_idec: bool = False,
        initial_epoch_applied: bool = False,
        best_checkpoint_path: Optional[Path] = None,
        monitor_metric: str = "val_loss",
        track_best_weights: bool = True,
    ):
        super().__init__()
        self.job = job
        self.epoch_offset = epoch_offset
        self.y_train_var = y_train_var
        self.y_val_var = y_val_var
        self.is_regression_task = is_regression_task
        self.is_idec = is_idec
        self.initial_epoch_applied = initial_epoch_applied
        self.best_checkpoint_path = Path(best_checkpoint_path) if best_checkpoint_path is not None else None
        self.monitor_metric: str = monitor_metric
        self.track_best_weights: bool = bool(track_best_weights)
        self.best_metric_value: float = float("inf")
        self.best_epoch: Optional[int] = None
        self.best_weights: Optional[List[np.ndarray]] = None
        self.best_val_loss: float = float("inf")
        self.completed_epochs: int = 0
        self.cancelled_mid_epoch: bool = False

    def on_epoch_begin(self, epoch, logs=None):
        self.cancelled_mid_epoch = False
        steps = self.params.get("steps") if isinstance(self.params, dict) else None
        with self.job._lock:
            self.job.current_batch = 0
            if steps is not None:
                self.job.total_batches = int(steps)

    def on_train_batch_end(self, batch, logs=None):
        logs = logs or {}
        steps = self.params.get("steps") if isinstance(self.params, dict) else None
        loss_val = logs.get("loss")
        loss_rounded: Optional[float] = None
        if loss_val is not None:
            try:
                loss_f = float(loss_val)
                if np.isfinite(loss_f):
                    loss_rounded = round(loss_f, 6)
            except (TypeError, ValueError):
                pass

        cancelled = self.job.cancel_requested.is_set()
        with self.job._lock:
            self.job.current_batch = int(batch) + 1
            if steps is not None:
                self.job.total_batches = int(steps)
            if loss_rounded is not None:
                self.job.live_loss = loss_rounded
            self.job.elapsed_seconds = time.time() - self.job.start_time
            if cancelled:
                self.job.status = "stopped"
        if cancelled:
            self.cancelled_mid_epoch = True
            self.model.stop_training = True

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        if self.cancelled_mid_epoch:
            self.model.stop_training = True
            with self.job._lock:
                self.job.status = "stopped"
                self.job.elapsed_seconds = time.time() - self.job.start_time
            return

        actual_epoch = (epoch + 1) if self.initial_epoch_applied else (epoch + self.epoch_offset + 1)

        # In reconstruction / regression models where native classification accuracy doesn't exist,
        # compute Explained Variance (R^2 reconstruction accuracy) bounded between 0.0 and 1.0 (0% - 100%)
        # so the accuracy curve reflects true reconstruction fidelity instead of an error metric.
        # For IDEC models, accuracy reflects cluster confidence logged by the IDEC loop, NOT R^2 of total loss.
        if not self.is_idec and (self.is_regression_task or ("accuracy" not in logs and "acc" not in logs)):
            train_acc = _compute_r2_accuracy(logs.get("loss"), self.y_train_var)
            if train_acc is not None:
                logs["accuracy"] = train_acc

            val_acc = _compute_r2_accuracy(logs.get("val_loss"), self.y_val_var)
            if val_acc is not None:
                logs["val_accuracy"] = val_acc

        has_diverged = False
        parsed_entries: List[tuple] = []
        for k, v in logs.items():
            if v is not None and np.isfinite(v):
                val = float(round(v, 6))
            else:
                val = None
                has_diverged = True
            parsed_entries.append((k, val))

        with self.job._lock:
            self.job.current_epoch = actual_epoch
            self.job.elapsed_seconds = time.time() - self.job.start_time
            for k, val in parsed_entries:
                if k not in self.job.history:
                    self.job.history[k] = []
                self.job.history[k].append(val)
            if has_diverged:
                self.job.status = "failed"
                self.job.error_message = (
                    f"Eğitim {actual_epoch}. epokta durduruldu: Kayıp (loss) değeri 'NaN' oldu (divergence). "
                    "Lütfen öğrenme oranını (learning rate) düşürün veya veri kümesini kontrol edin."
                )

        if has_diverged:
            self.model.stop_training = True
            return

        self.completed_epochs += 1

        monitored_raw = logs.get(self.monitor_metric)
        if monitored_raw is None and self.monitor_metric != "loss":
            monitored_raw = logs.get("loss")
        if monitored_raw is not None:
            try:
                monitored_f = float(monitored_raw)
                if np.isfinite(monitored_f) and monitored_f < self.best_metric_value:
                    self.best_metric_value = monitored_f
                    self.best_epoch = actual_epoch
                    if self.track_best_weights and callable(getattr(self.model, "get_weights", None)):
                        self.best_weights = [np.array(w, copy=True) for w in self.model.get_weights()]
            except (TypeError, ValueError):
                pass

        val_loss_raw = logs.get("val_loss")
        if self.best_checkpoint_path is not None and val_loss_raw is not None:
            try:
                val_loss_f = float(val_loss_raw)
                if np.isfinite(val_loss_f) and val_loss_f < self.best_val_loss:
                    self.best_val_loss = val_loss_f
                    from app.core.security import atomic_write_keras_model
                    atomic_write_keras_model(self.model, self.best_checkpoint_path)
            except Exception:
                logger.exception("Failed to write best validation checkpoint for job %s", self.job.job_id)

        if self.job.cancel_requested.is_set():
            self.model.stop_training = True
            with self.job._lock:
                self.job.status = "stopped"


class TrainingService:
    _active_jobs: Dict[str, TrainingJob] = {}
    _lock = threading.Lock()
    _MAX_FINISHED_JOBS = 50
    _build_custom_objects = staticmethod(_build_custom_objects)

    @classmethod
    def _prune_finished_jobs_locked(cls) -> None:
        """Prunes finished jobs when _active_jobs exceeds 50, keeping all active and the 50 newest finished."""
        if len(cls._active_jobs) <= cls._MAX_FINISHED_JOBS:
            return
        finished = [
            (idx, jid, j)
            for idx, (jid, j) in enumerate(cls._active_jobs.items())
            if j.status not in ("running", "pending")
        ]
        if len(finished) <= cls._MAX_FINISHED_JOBS:
            return
        finished.sort(key=lambda item: (item[2].finished_at, item[0]))
        to_remove = len(finished) - cls._MAX_FINISHED_JOBS
        for _, jid, _ in finished[:to_remove]:
            cls._active_jobs.pop(jid, None)

    @classmethod
    def get_job(cls, job_id: str) -> Optional[TrainingJob]:
        with cls._lock:
            return cls._active_jobs.get(job_id)

    @classmethod
    def cancel_job(cls, job_id: str) -> bool:
        with cls._lock:
            job = cls._active_jobs.get(job_id)
            if not job:
                return False
            with job._lock:
                if job.status in ("running", "pending"):
                    job.cancel_requested.set()
                    if job.status == "pending":
                        job.status = "stopped"
                    return True
        return False

    @classmethod
    def cancel_jobs_for_model(cls, model_id: str) -> int:
        """Signals cancellation for all pending or running jobs targeting model_id."""
        cancelled = 0
        with cls._lock:
            for job in cls._active_jobs.values():
                if job.model_id == model_id:
                    with job._lock:
                        if job.status in ("running", "pending"):
                            job.cancel_requested.set()
                            if job.status == "pending":
                                job.status = "stopped"
                            cancelled += 1
        return cancelled

    @classmethod
    def has_active_job_for_model(cls, model_id: str) -> bool:
        """Returns True if any pending or running job targets model_id."""
        with cls._lock:
            for job in cls._active_jobs.values():
                if job.model_id == model_id:
                    with job._lock:
                        if job.status in ("pending", "running"):
                            return True
        return False

    @classmethod
    def reinitialize_model(
        cls,
        model: Optional[keras.Model],
        model_record: Optional[Dict[str, Any]] = None,
        preserve_freeze_state: bool = True,
        seed: Optional[int] = None,
    ) -> tuple[keras.Model, str]:
        """Re-initializes all model weights via clone_model or graph rebuild fallback."""
        if seed is not None:
            apply_random_seed(seed)

        custom_objs = _build_custom_objects(model_record)

        frozen_names = set()
        if preserve_freeze_state:
            if model is not None:
                frozen_names = {
                    l.name
                    for l in model.layers
                    if not getattr(l, "trainable", True)
                    and not isinstance(l, keras.layers.InputLayer)
                }
            elif model_record:
                raw_summary = model_record.get("summary_json")
                try:
                    summary = json.loads(raw_summary) if isinstance(raw_summary, str) else (raw_summary or {})
                except Exception:
                    summary = {}
                if isinstance(summary, dict):
                    for l_info in summary.get("layers", []) or []:
                        if isinstance(l_info, dict) and l_info.get("trainable") is False:
                            l_name = l_info.get("layer_name") or l_info.get("name")
                            if l_name:
                                frozen_names.add(l_name)

        fresh_model: Optional[keras.Model] = None
        reset_method = "clone_model"

        if model is not None:
            try:
                with keras.saving.custom_object_scope(custom_objs):
                    fresh_model = keras.models.clone_model(model)
            except Exception as exc:
                logger.warning(
                    "clone_model failed for model %s; falling back to rebuild_from_graph: %s",
                    (model_record or {}).get("id"),
                    exc,
                )
                fresh_model = None

        if fresh_model is None and model_record:
            raw_graph = model_record.get("graph_json")
            if raw_graph:
                try:
                    graph_json = json.loads(raw_graph) if isinstance(raw_graph, str) else raw_graph
                    if isinstance(graph_json, dict) and graph_json:
                        fresh_model, _ = KerasModelBuilder.build_model(graph_json)
                        reset_method = "rebuild_from_graph"
                except Exception as exc:
                    logger.warning(
                        "rebuild_from_graph failed for model %s: %s",
                        model_record.get("id"),
                        exc,
                    )
                    fresh_model = None

        if fresh_model is None:
            raise ValueError("Unable to re-initialize model weights")

        for layer in fresh_model.layers:
            if isinstance(layer, keras.layers.InputLayer):
                continue
            if preserve_freeze_state:
                layer.trainable = (layer.name not in frozen_names)
            else:
                layer.trainable = True

        return fresh_model, reset_method

    @classmethod
    def start_training(
        cls,
        project_id: str,
        model_id: str,
        dataset_id: str,
        config: Dict[str, Any]
    ) -> TrainingJob:
        job_id = str(uuid.uuid4())
        job = TrainingJob(job_id, project_id, model_id, dataset_id, config)

        with cls._lock:
            cls._active_jobs[job_id] = job
            cls._prune_finished_jobs_locked()

        # Record in DB and update active_dataset_id on the project
        now = datetime.now(timezone.utc).isoformat()
        with get_db_connection() as conn:
            conn.execute(
                """
                INSERT INTO training_runs (
                    id, project_id, model_id, dataset_id, status,
                    config_json, history_json, evaluation_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id, project_id, model_id, dataset_id, "pending",
                    json.dumps(config), "{}", "{}", now
                )
            )
            conn.execute(
                "UPDATE projects SET active_dataset_id = ?, active_model_id = ?, updated_at = ? WHERE id = ?",
                (dataset_id, model_id, now, project_id)
            )
            conn.commit()

        # Launch training in worker thread
        thread = threading.Thread(target=cls._run_training_worker, args=(job,), daemon=True)
        job.thread = thread
        thread.start()

        return job

    @classmethod
    def prepare_model_inputs(
        cls,
        arg1: Any,
        arg2: Any,
        model_record: Optional[Dict[str, Any]] = None
    ) -> PreparedDataset:
        """
        Loads dataset (.npz) containing data, X_seq, X_tabular, y, labels, sample_ids.
        Adapts shapes and ranks to match single or multi-input Keras models.
        Supports multi-channel derived signals (np.gradient derivatives, region masks, FFT)
        and per-node dataset_id bindings for Input and Output nodes.
        """
        if isinstance(arg1, keras.Model):
            model = arg1
            dataset_ref = arg2
        else:
            model = arg2
            dataset_ref = arg1

        input_configs = getattr(model, "_input_configs", None)
        output_configs = getattr(model, "_output_configs", None)

        if (not input_configs or not output_configs) and model_record:
            try:
                sum_json = json.loads(model_record.get("summary_json", "{}"))
                if not input_configs and "input_configs" in sum_json:
                    input_configs = sum_json["input_configs"]
                if not output_configs and "output_configs" in sum_json:
                    output_configs = sum_json["output_configs"]
            except Exception:
                pass
            if not input_configs or not output_configs:
                try:
                    graph_json = json.loads(model_record.get("graph_json", "{}"))
                    _, rebuild_sum = KerasModelBuilder.build_model(graph_json)
                    if not input_configs:
                        input_configs = rebuild_sum.get("input_configs")
                    if not output_configs:
                        output_configs = rebuild_sum.get("output_configs")
                except Exception:
                    pass

        if input_configs:
            model._input_configs = input_configs
        if output_configs:
            model._output_configs = output_configs

        dataset_cache: Dict[str, Dict[str, Any]] = {}

        def _get_npz(ds_id_or_path: Any) -> Dict[str, Any]:
            key = str(ds_id_or_path)
            if key in dataset_cache:
                return dataset_cache[key]

            f_path = None
            rec = None
            if str(ds_id_or_path).endswith(".npz") or Path(str(ds_id_or_path)).exists():
                resolved = resolve_storage_path(str(ds_id_or_path))
                f_path = resolved if resolved and resolved.exists() else Path(str(ds_id_or_path))
                rec = {"file_path": str(f_path), "name": f_path.stem, "metadata": {}}
            else:
                rec = DataManager.get_dataset(str(ds_id_or_path))
                if not rec:
                    raise ValueError(f"Dataset {ds_id_or_path} not found")
                resolved = resolve_storage_path(rec["file_path"])
                if resolved and resolved.exists():
                    f_path = resolved
                else:
                    cand = DATASETS_DIR / rec.get("project_id", "") / f"{ds_id_or_path}.npz"
                    if cand.exists():
                        f_path = cand
                    else:
                        raise FileNotFoundError(f"Dataset file missing: {rec.get('file_path')}")

            with np.load(str(f_path), allow_pickle=False) as npz:
                raw_labels = npz["labels"] if "labels" in npz else (npz["y"] if "y" in npz else None)
                cleaned_labels = _encode_labels_deterministically(raw_labels, rec)
                entry = {
                    "record": rec,
                    "file_path": str(f_path),
                    "data": npz["data"] if "data" in npz else None,
                    "X_seq": npz["X_seq"] if "X_seq" in npz else None,
                    "X_tabular": npz["X_tabular"] if "X_tabular" in npz else None,
                    "labels": cleaned_labels,
                    "sample_ids": npz["sample_ids"] if "sample_ids" in npz else None,
                    "region_labels": npz["region_labels"] if "region_labels" in npz else None,
                }
            dataset_cache[key] = entry
            return entry

        primary_entry = _get_npz(dataset_ref)
        record = primary_entry["record"]

        model_input_shapes = model.input_shape
        is_multi_input = isinstance(model_input_shapes, list) and len(model_input_shapes) > 1
        shapes_to_process = model_input_shapes if is_multi_input else [model_input_shapes]

        configured_input_ds_ids = {
            str(ic.get("dataset_id", "")).strip()
            for ic in (input_configs or [])
            if isinstance(ic, dict) and str(ic.get("dataset_id", "")).strip()
        }
        # Only honor per-node dataset_id bindings when the model is a multi-input model AND
        # the caller's dataset_ref is one of the configured input datasets.
        # When training, evaluating, or extracting features on a newly selected dataset_ref,
        # use primary_entry (dataset_ref) so stale dataset_ids from NN Builder never override it.
        honor_node_ds = is_multi_input and (str(dataset_ref) in configured_input_ds_ids)

        input_tensors = []
        sample_counts = []

        def _extract_channel_names(entry_rec: Dict[str, Any]) -> Optional[List[str]]:
            meta = (entry_rec or {}).get("metadata") or {}
            if isinstance(meta, str):
                try:
                    meta = json.loads(meta)
                except Exception:
                    meta = {}
            if not isinstance(meta, dict):
                return None
            pstate = meta.get("pipeline_state") or {}
            if isinstance(pstate, str):
                try:
                    pstate = json.loads(pstate)
                except Exception:
                    pstate = {}
            if isinstance(pstate, dict) and pstate.get("sequence_group_names"):
                return [str(n) for n in pstate["sequence_group_names"]]
            if meta.get("sequence_group_names"):
                return [str(n) for n in meta["sequence_group_names"]]
            seq_grps = (pstate.get("sequence_groups") if isinstance(pstate, dict) else None) or meta.get("sequence_groups")
            if isinstance(seq_grps, dict):
                return [str(k) for k in seq_grps.keys()]
            if isinstance(seq_grps, list) and seq_grps:
                names = []
                for sg in seq_grps:
                    if isinstance(sg, dict) and (sg.get("channel_name") or sg.get("name")):
                        names.append(str(sg.get("channel_name") or sg.get("name")))
                if names:
                    return names
            return None

        def _parse_channel_list(raw_val: Any) -> List[str]:
            if raw_val is None:
                return ["raw"]
            if isinstance(raw_val, str):
                parsed = [c.strip() for c in raw_val.split(",") if c.strip()]
                return parsed or ["raw"]
            if isinstance(raw_val, (list, tuple)):
                parsed = [str(c).strip() for c in raw_val if str(c).strip()]
                return parsed or ["raw"]
            return ["raw"]

        for idx, in_shape in enumerate(shapes_to_process):
            cfg = input_configs[idx] if input_configs and idx < len(input_configs) else {}
            node_ds_id = str(cfg.get("dataset_id", "")).strip()
            entry = _get_npz(node_ds_id) if (honor_node_ds and node_ds_id) else primary_entry

            data = entry["data"]
            X_seq = entry["X_seq"]
            X_tabular = entry["X_tabular"]

            input_source = cfg.get("input_source", "auto")
            channels = _parse_channel_list(cfg.get("channels", ["raw"]))
            normalize_channels = bool(cfg.get("normalize_channels", False))
            region_threshold = float(cfg.get("region_threshold", 2.0))
            selected_cols = cfg.get("selected_columns", [])
            channel_names = _extract_channel_names(entry["record"])

            rank = len(in_shape)
            if rank == 3:
                base = X_seq if X_seq is not None else (data if data is not None else X_tabular)
                if base is None:
                    raise ValueError(f"No signal data available for 3D input {idx}")

                expected_ch = in_shape[2] if len(in_shape) > 2 else None
                base_ndim = getattr(base, "ndim", 0)
                base_channels = base.shape[2] if base_ndim == 3 else 1

                if input_source == "region_mask":
                    effective_channels = ["region_mask"]
                elif base_ndim == 3 and base_channels > 1 and channels == ["raw"] and expected_ch == base_channels:
                    effective_channels = ["raw_all"]
                else:
                    effective_channels = channels

                needs_builder = (
                    input_source == "region_mask"
                    or normalize_channels
                    or len(effective_channels) > 1
                    or any(
                        (
                            c.lower().replace("-", "_") != "raw"
                            or ":" in c
                        )
                        for c in effective_channels
                    )
                )

                if needs_builder:
                    from app.services.signal_processing import build_signal_channels
                    arr = build_signal_channels(
                        base_signal=base,
                        channels=effective_channels,
                        normalize_channels=normalize_channels,
                        region_threshold=region_threshold,
                        existing_region_labels=entry["region_labels"],
                        channel_names=channel_names,
                    )
                else:
                    arr = np.array(base, dtype=np.float32)
                    if arr.ndim == 3 and arr.shape[2] > 1 and effective_channels == ["raw"]:
                        arr = arr[:, :, :1]
                    elif arr.ndim == 2:
                        arr = np.expand_dims(arr, axis=-1)
                    elif arr.ndim == 1:
                        arr = arr.reshape(-1, 1, 1)

                expected_len = in_shape[1]
                if expected_len is not None and arr.shape[1] != expected_len:
                    if arr.shape[1] > expected_len:
                        arr = arr[:, :expected_len, :]
                    else:
                        arr = np.pad(arr, ((0, 0), (0, expected_len - arr.shape[1]), (0, 0)))

                expected_ch = in_shape[2]
                if expected_ch is not None and arr.shape[2] != expected_ch:
                    if arr.shape[2] == 1 and expected_ch > 1:
                        arr = np.repeat(arr, expected_ch, axis=-1)
                    else:
                        raise ValueError(
                            f"Input {idx} channel mismatch: prepared signal produced {arr.shape[2]} channel(s) "
                            f"(from channels={effective_channels}, dataset raw_channels={base_channels}), "
                            f"but model expects {expected_ch} channel(s)."
                        )

                arr = np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
                input_tensors.append(arr)
                sample_counts.append(len(arr))

            elif rank == 2:
                base = X_tabular if X_tabular is not None else (data if data is not None else X_seq)
                if base is None:
                    raise ValueError(f"No tabular data available for 2D input {idx}")
                arr = np.array(base, dtype=np.float32)
                if arr.ndim > 2:
                    arr = arr.reshape(len(arr), -1)
                elif arr.ndim == 1:
                    arr = arr.reshape(-1, 1)

                if selected_cols and entry["record"] and "metadata" in entry["record"]:
                    meta = entry["record"]["metadata"]
                    cols_meta = meta.get("columns", []) if isinstance(meta, dict) else []
                    if cols_meta:
                        matched_indices = [cols_meta.index(c) for c in selected_cols if c in cols_meta]
                        if matched_indices:
                            arr = arr[:, matched_indices]

                expected_dim = in_shape[1]
                if expected_dim is not None and arr.shape[1] != expected_dim:
                    if arr.shape[1] > expected_dim:
                        arr = arr[:, :expected_dim]
                    else:
                        arr = np.pad(arr, ((0, 0), (0, expected_dim - arr.shape[1])))

                arr = np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
                input_tensors.append(arr)
                sample_counts.append(len(arr))
            else:
                base = data if data is not None else (X_seq if X_seq is not None else X_tabular)
                arr = np.nan_to_num(np.array(base, dtype=np.float32), copy=False, nan=0.0, posinf=0.0, neginf=0.0)
                input_tensors.append(arr)
                sample_counts.append(len(arr))

        min_n = min(sample_counts) if sample_counts else 0
        aligned_inputs = [t[:min_n] for t in input_tensors]

        # Target Output Preparation
        task_type = (model_record or {}).get("task_type", "")
        model_outputs = model.outputs if isinstance(model.outputs, list) else [model.output]
        output_tensors = []

        def _select_signal_for_output(entry: Dict[str, Any], out_shape: Any) -> np.ndarray:
            if entry is primary_entry and aligned_inputs:
                for inp_arr in aligned_inputs:
                    if inp_arr.ndim == len(out_shape):
                        return inp_arr[:min_n]
                return aligned_inputs[0][:min_n]
            sig = entry["X_seq"] if entry["X_seq"] is not None else (
                entry["data"] if entry["data"] is not None else entry["X_tabular"]
            )
            if sig is None and aligned_inputs:
                sig = aligned_inputs[0]
            return sig[:min_n]

        for j, out_t in enumerate(model_outputs):
            out_shape = out_t.shape
            out_cfg = output_configs[j] if output_configs and j < len(output_configs) else {}
            node_ds_id = str(out_cfg.get("dataset_id", "")).strip()
            out_entry = _get_npz(node_ds_id) if (honor_node_ds and node_ds_id) else primary_entry

            t_source = out_cfg.get("target_source", "auto")
            ds_data = out_entry["data"]
            ds_seq = out_entry["X_seq"]
            ds_labels = out_entry["labels"]
            ds_reg = out_entry["region_labels"]

            if t_source in ("region_labels", "region_mask"):
                from app.services.signal_processing import compute_regional_labels
                base_sig = ds_seq if ds_seq is not None else ds_data
                if base_sig is None:
                    base_sig = aligned_inputs[0]
                y_arr = compute_regional_labels(
                    base_signal=base_sig[:min_n],
                    threshold_sigma=float(out_cfg.get("region_threshold", 1.5)),
                    existing_region_labels=ds_reg[:min_n] if ds_reg is not None else None
                )
                if len(out_shape) >= 2 and out_shape[1] is not None and y_arr.shape[1] != out_shape[1]:
                    if y_arr.shape[1] > out_shape[1]:
                        y_arr = y_arr[:, :out_shape[1], :]
                    else:
                        y_arr = np.pad(y_arr, ((0, 0), (0, out_shape[1] - y_arr.shape[1]), (0, 0)))
                output_tensors.append(y_arr)

            elif t_source in ("reconstruction", "input_signal"):
                target_channels_cfg = out_cfg.get("target_channels")
                use_specific_target_channels = (
                    target_channels_cfg is not None
                    and str(target_channels_cfg).strip().lower() not in ("", "all")
                )
                if use_specific_target_channels:
                    from app.services.signal_processing import build_signal_channels
                    t_channels = _parse_channel_list(target_channels_cfg)
                    raw_sig = out_entry["X_seq"] if out_entry["X_seq"] is not None else out_entry["data"]
                    if raw_sig is None:
                        raw_sig = _select_signal_for_output(out_entry, out_shape)
                    y_built = build_signal_channels(
                        base_signal=raw_sig[:min_n],
                        channels=t_channels,
                        normalize_channels=bool(out_cfg.get("normalize_channels", False)),
                        region_threshold=float(out_cfg.get("region_threshold", 2.0)),
                        existing_region_labels=out_entry["region_labels"][:min_n] if out_entry["region_labels"] is not None else None,
                        channel_names=_extract_channel_names(out_entry["record"]),
                    )
                    output_tensors.append(_align_target_to_shape(y_built, out_shape))
                else:
                    base_sig = _select_signal_for_output(out_entry, out_shape)
                    output_tensors.append(_align_target_to_shape(base_sig, out_shape))

            elif t_source in ("label_class", "regression"):
                if ds_labels is not None:
                    y_arr = np.array(ds_labels[:min_n], dtype=np.float32)
                else:
                    base_sig = ds_data if ds_data is not None else ds_seq
                    y_arr = np.array(base_sig[:min_n], dtype=np.float32)
                output_tensors.append(y_arr)

            elif t_source == "clustering":
                output_tensors.append(None)

            else:
                matches_3d_input = (
                    len(out_shape) == 3
                    and any(
                        len(s) == 3 and (s[1] is None or out_shape[1] is None or s[1] == out_shape[1])
                        for s in shapes_to_process
                    )
                )
                if task_type == "reconstruction" or len(out_shape) == 3 or matches_3d_input:
                    base_sig = _select_signal_for_output(out_entry, out_shape)
                    y_arr = _align_target_to_shape(base_sig, out_shape)
                elif ds_labels is not None and len(out_shape) == 2:
                    y_arr = np.array(ds_labels[:min_n], dtype=np.float32)
                else:
                    base_sig = _select_signal_for_output(out_entry, out_shape)
                    y_arr = _align_target_to_shape(base_sig, out_shape)
                output_tensors.append(y_arr)

        raw_sample_ids = primary_entry["sample_ids"]
        sample_ids = None
        if raw_sample_ids is not None:
            sample_ids = [s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in raw_sample_ids[:min_n]]
        if (not sample_ids or DataManager._is_default_zero_indexed(sample_ids)) and record and record.get("id"):
            try:
                resolved_sids = DataManager.load_sample_ids(str(record["id"]), expected_count=min_n)
                if resolved_sids and len(resolved_sids) >= min_n:
                    sample_ids = resolved_sids[:min_n]
            except Exception:
                pass
        if not sample_ids:
            sample_ids = [f"sample_{i}" for i in range(min_n)]
        record["sample_ids"] = sample_ids

        final_X = aligned_inputs if is_multi_input else aligned_inputs[0]

        is_multi_out = len(model_outputs) > 1
        if is_multi_out:
            final_y = output_tensors
        elif len(output_tensors) == 1:
            final_y = output_tensors[0]
        else:
            final_y = primary_entry["labels"]

        prep = PreparedDataset(final_X, final_y, record, sample_ids)
        prep.output_targets = output_tensors
        return prep

    @staticmethod
    def _dataset_sample_count(X_data: Any) -> int:
        if X_data is None:
            return 0
        if isinstance(X_data, list):
            return int(len(X_data[0])) if X_data and X_data[0] is not None else 0
        return int(len(X_data))

    @classmethod
    def _load_external_split_dataset(
        cls,
        model: keras.Model,
        dataset_id: str,
        model_record: Optional[Dict[str, Any]] = None,
        is_idec: bool = False,
        label: str = "External",
    ):
        """Loads and aligns an external validation or test dataset using the same input/target coercion as training."""
        X_ext, y_ext, _ = cls.prepare_model_inputs(model, dataset_id, model_record=model_record)
        if cls._dataset_sample_count(X_ext) == 0:
            raise ValueError(f"{label} dataset ({dataset_id}) is empty")
        if not is_idec and y_ext is None:
            y_ext = X_ext.copy() if not isinstance(X_ext, list) else X_ext[0].copy()
        return X_ext, y_ext

    @staticmethod
    def _finalize_split_info(
        split_info: Dict[str, Any],
        val_count: int,
        test_count: int,
        val_dataset_id: Optional[str],
        test_dataset_id: Optional[str],
        has_val: bool,
        has_test: bool,
    ) -> Dict[str, Any]:
        train_count = int(split_info.get("train_count", 0))
        val_count = int(val_count)
        test_count = int(test_count)
        total_used = train_count + val_count + test_count
        split_info["train_count"] = train_count
        split_info["val_count"] = val_count
        split_info["test_count"] = test_count
        split_info["total_samples"] = total_used
        if total_used > 0:
            split_info["train_ratio"] = round(train_count / total_used, 4)
            split_info["val_ratio"] = round(val_count / total_used, 4)
            split_info["test_ratio"] = round(test_count / total_used, 4)
        split_info["val_dataset_id"] = val_dataset_id
        split_info["test_dataset_id"] = test_dataset_id
        split_info["external_val"] = bool(val_dataset_id)
        split_info["external_test"] = bool(test_dataset_id)
        split_info["evaluated_on"] = "test" if has_test else ("val" if has_val else "train")
        return split_info

    @classmethod
    def _run_training_worker(cls, job: TrainingJob):
        model = None
        encoder = None
        ae_model = None
        tf_acquired = False
        restore_best_weights = bool(job.config.get("restore_best_weights", True))
        weights_epoch: Optional[int] = None
        weights_restored: bool = False
        weights_reset_before_training: bool = False
        reset_weights = bool(job.config.get("reset_weights", False))
        saved_existing_loss = None
        saved_compile_cfg = None

        with job._lock:
            if job.cancel_requested.is_set() or job.status == "stopped":
                job.status = "stopped"
                job.start_time = job.start_time or time.time()
                cancelled_before_start = True
            else:
                job.status = "running"
                job.start_time = time.time()
                cancelled_before_start = False

        try:
            if cancelled_before_start:
                return

            try:
                with get_db_connection() as conn:
                    conn.execute(
                        "UPDATE training_runs SET status = ? WHERE id = ?",
                        ("running", job.job_id),
                    )
                    conn.commit()
            except Exception:
                logger.exception("Failed to persist running status for training job %s", job.job_id)

            acquire_tf_session()
            tf_acquired = True

            try:
                gpu_probe = probe_gpu_execution()
                gpu_names = gpu_probe.get("gpu_device_names") or []
                with job._lock:
                    job.execution_device = gpu_probe.get("execution_device")
                    job.gpu_used = bool(gpu_probe.get("verified_gpu_execution", False))
                    job.gpu_device_name = str(gpu_names[0]) if gpu_names else None
            except Exception as probe_exc:
                logger.warning("Failed to probe compute device for training job %s: %s", job.job_id, probe_exc)
            logger.info(
                "Training job %s compute device: %s (gpu_used=%s, gpu_name=%s)",
                job.job_id,
                job.execution_device,
                job.gpu_used,
                job.gpu_device_name,
            )

            # Apply deterministic PRNG seeds across Python, NumPy, TensorFlow, and Keras
            seed = apply_random_seed(job.config.get("seed", 42))

            # Load model record
            with get_db_connection() as conn:
                row = conn.execute("SELECT * FROM models WHERE id = ?", (job.model_id,)).fetchone()
                if not row:
                    raise ValueError(f"Model {job.model_id} not found")
                model_record = dict(row)

            weights_path = resolve_storage_path(model_record.get("weights_path"))
            if not weights_path or not weights_path.exists():
                raise FileNotFoundError(f"Model file not found: {model_record.get('weights_path')}")

            model = keras.models.load_model(str(weights_path), custom_objects=_build_custom_objects(model_record))

            is_resumed = bool(job.config.get("resume", False))
            if is_resumed and reset_weights:
                raise ValueError("Cannot set both resume=True and reset_weights=True.")
            epoch_offset = 0

            if is_resumed:
                # Load previous run's history and compute epoch_offset
                with get_db_connection() as conn:
                    prev_run = conn.execute(
                        """
                        SELECT history_json FROM training_runs
                        WHERE model_id = ? AND id != ? AND status IN ('completed', 'stopped')
                        ORDER BY created_at DESC LIMIT 1
                        """,
                        (job.model_id, job.job_id)
                    ).fetchone()
                    if prev_run and prev_run["history_json"]:
                        try:
                            prev_hist = json.loads(prev_run["history_json"])
                            if isinstance(prev_hist, dict):
                                with job._lock:
                                    for k, v in prev_hist.items():
                                        if isinstance(v, list):
                                            job.history[k] = list(v)
                                    if "loss" in job.history:
                                        epoch_offset = len(job.history["loss"])
                        except Exception:
                            pass
                with job._lock:
                    job.total_epochs = int(job.config.get("epochs", 20)) + epoch_offset
            else:
                if reset_weights:
                    saved_existing_loss = getattr(model, "loss", None)
                    try:
                        saved_compile_cfg = model.get_compile_config() if hasattr(model, "get_compile_config") else None
                    except Exception:
                        saved_compile_cfg = None
                    model, _ = cls.reinitialize_model(
                        model,
                        model_record=model_record,
                        preserve_freeze_state=True,
                        seed=None,
                    )
                    weights_reset_before_training = True
                else:
                    # Weight sanity check: if fresh training and loaded model has NaN weights, rebuild from graph
                    has_corrupt_weights = any(
                        np.isnan(w).any() or np.isinf(w).any()
                        for layer in model.layers
                        for w in layer.get_weights()
                    )
                    if has_corrupt_weights:
                        graph_json = json.loads(model_record.get("graph_json", "{}"))
                        model, _ = KerasModelBuilder.build_model(graph_json)
                        weights_reset_before_training = True

            # Apply frozen_layers if provided
            frozen_layers = job.config.get("frozen_layers")
            if frozen_layers:
                frozen_set = set(frozen_layers)
                for layer in model.layers:
                    layer.trainable = (layer.name not in frozen_set)

            # Prepare dataset inputs (supports single and multi-input)
            X, y, dataset_record = cls.prepare_model_inputs(model, job.dataset_id, model_record=model_record)

            if job.cancel_requested.is_set():
                with job._lock:
                    job.status = "stopped"
                return

            # Determine task type and targets
            task_type = model_record.get("task_type", "classification")
            idec_mode = bool(job.config.get("idec_mode", False))
            n_clusters = int(job.config.get("n_clusters", 5))

            clustering_layer = None
            clustering_out_idx = 0

            outputs = model.outputs if isinstance(model.outputs, list) else [model.output]
            for layer in model.layers:
                if isinstance(layer, ClusteringLayer) or layer.__class__.__name__ == "ClusteringLayer" or "clustering" in getattr(layer, "name", "").lower():
                    clustering_layer = layer
                    break

            # Crucial Feature: Autoencoder-to-IDEC conversion
            # If idec_mode is True or task_type is idec_clustering, and no ClusteringLayer exists yet:
            if (idec_mode or task_type == "idec_clustering") and clustering_layer is None:
                bottleneck_layer = None
                dense_candidates = [
                    l for l in model.layers[:-1]
                    if isinstance(l, keras.layers.Dense) or l.__class__.__name__ == "Dense"
                ]
                if dense_candidates:
                    bottleneck_layer = min(dense_candidates, key=lambda l: getattr(l, "units", 999999))
                else:
                    pool_candidates = [
                        l for l in model.layers[:-1]
                        if any(k in l.__class__.__name__.lower() for k in ("flatten", "globalaveragepooling", "globalmaxpooling", "latent", "bottleneck", "embedding"))
                    ]
                    if pool_candidates:
                        bottleneck_layer = pool_candidates[-1]
                    else:
                        mid_idx = max(0, (len(model.layers) - 1) // 2)
                        bottleneck_layer = model.layers[mid_idx]

                bn_tensor = bottleneck_layer.output
                if len(bn_tensor.shape) > 2:
                    bn_tensor = keras.layers.Flatten(name="flatten_idec_bottleneck")(bn_tensor)

                clustering_layer = ClusteringLayer(n_clusters=n_clusters, name="clustering_idec")(bn_tensor)
                recon_output = model.outputs[0]
                model = keras.Model(inputs=model.inputs, outputs=[clustering_layer, recon_output], name=model.name)
                task_type = "idec_clustering"
                model_record["task_type"] = "idec_clustering"
                clustering_out_idx = 0
                outputs = model.outputs

                try:
                    with get_db_connection() as conn:
                        conn.execute("UPDATE models SET task_type = ? WHERE id = ?", ("idec_clustering", job.model_id))
                        conn.commit()
                    from app.core.security import get_model_file_lock, atomic_write_keras_model
                    with get_model_file_lock(job.model_id):
                        atomic_write_keras_model(model, Path(weights_path))
                except Exception:
                    logger.exception("Failed to persist IDEC model conversion for model %s", job.model_id)

            is_idec = False
            if clustering_layer is not None or idec_mode or task_type == "idec_clustering":
                is_idec = True
                for idx, out_tensor in enumerate(outputs):
                    layer = None
                    if hasattr(out_tensor, "_keras_history"):
                        hist = out_tensor._keras_history
                        layer = hist[0] if isinstance(hist, tuple) else getattr(hist, "operation", None)
                    if layer is not None:
                        if isinstance(layer, ClusteringLayer) or layer.__class__.__name__ == "ClusteringLayer" or "clustering" in getattr(layer, "name", "").lower():
                            clustering_out_idx = idx
                            clustering_layer = layer
                            break

            val_dataset_id = (str(job.config.get("val_dataset_id") or "").strip()) or None
            test_dataset_id = (str(job.config.get("test_dataset_id") or "").strip()) or None
            val_split = float(job.config.get("val_split", 0.2))
            test_split = float(job.config.get("test_split", 0.0))
            effective_val_split = 0.0 if val_dataset_id else val_split
            effective_test_split = 0.0 if test_dataset_id else test_split
            shuffle = bool(job.config.get("shuffle", True))
            stratify = bool(job.config.get("stratify", False))
            batch_size = int(job.config.get("batch_size", 32))
            epochs = int(job.config.get("epochs", 20))
            opt_name = job.config.get("optimizer", "adam")
            lr = float(job.config.get("learning_rate", 0.001))

            best_checkpoint_path = CHECKPOINTS_DIR / job.project_id / f"{job.job_id}_best.keras"
            cancel_cb = CancelCallback(
                job,
                epoch_offset=epoch_offset,
                is_idec=is_idec,
                initial_epoch_applied=is_idec,
                best_checkpoint_path=best_checkpoint_path,
            )
            callbacks = [cancel_cb]

            if is_idec:
                cancel_cb.track_best_weights = False
                recon_out_idx = 1 - clustering_out_idx
                gamma = float(job.config.get("gamma", 0.1))
                pretrain_epochs = int(job.config.get("pretrain_epochs", 5))
                update_interval = int(job.config.get("update_interval", 1))
                k = getattr(clustering_layer, "n_clusters", n_clusters)

                n_samples = len(X[0]) if isinstance(X, list) else len(X)
                idx_train, idx_val, idx_test, split_info = compute_train_val_test_split(
                    n_samples=n_samples,
                    val_split=effective_val_split,
                    test_split=effective_test_split,
                    shuffle=shuffle,
                    seed=seed,
                    stratify=False,
                )
                split_info["split_indices"] = _summarize_split_indices(idx_train, idx_val, idx_test)
                X_train = _slice_data(X, idx_train)
                if val_dataset_id:
                    X_val, _ = cls._load_external_split_dataset(
                        model, val_dataset_id, model_record=model_record, is_idec=True, label="Validation"
                    )
                    val_count = cls._dataset_sample_count(X_val)
                else:
                    X_val = _slice_data(X, idx_val) if idx_val is not None else None
                    val_count = int(split_info.get("val_count", 0))

                if test_dataset_id:
                    X_test, _ = cls._load_external_split_dataset(
                        model, test_dataset_id, model_record=model_record, is_idec=True, label="Test"
                    )
                    test_count = cls._dataset_sample_count(X_test)
                else:
                    X_test = _slice_data(X, idx_test) if idx_test is not None else None
                    test_count = int(split_info.get("test_count", 0))

                split_info = cls._finalize_split_info(
                    split_info=split_info,
                    val_count=val_count,
                    test_count=test_count,
                    val_dataset_id=val_dataset_id,
                    test_dataset_id=test_dataset_id,
                    has_val=X_val is not None,
                    has_test=X_test is not None,
                )

                recon_out_shape = model.outputs[recon_out_idx].shape
                recon_target = _align_target_to_shape(
                    X_train[0] if isinstance(X_train, list) else X_train,
                    recon_out_shape,
                )
                recon_val_target = (
                    _align_target_to_shape(X_val[0] if isinstance(X_val, list) else X_val, recon_out_shape)
                    if X_val is not None
                    else None
                )

                if isinstance(recon_target, np.ndarray) and recon_target.size > 0:
                    callbacks[0].y_train_var = float(np.var(recon_target))
                if isinstance(recon_val_target, np.ndarray) and recon_val_target.size > 0:
                    callbacks[0].y_val_var = float(np.var(recon_val_target))

                # 1. Pre-training phase for Autoencoder submodel
                if pretrain_epochs > 0 and not is_resumed:
                    try:
                        ae_model = keras.Model(inputs=model.inputs, outputs=model.outputs[recon_out_idx])
                        ae_opt = keras.optimizers.get({"class_name": opt_name, "config": {"learning_rate": lr}})
                        ae_model.compile(optimizer=ae_opt, loss="mse", metrics=["mae"])
                        ae_val = (X_val, recon_val_target) if X_val is not None else None
                        ae_model.fit(
                            X_train,
                            recon_target,
                            batch_size=batch_size,
                            epochs=pretrain_epochs,
                            validation_data=ae_val,
                            shuffle=shuffle,
                            verbose=0
                        )
                    except Exception:
                        pass

                # 2. KMeans initialization on Bottleneck embeddings
                try:
                    bn_tensor = getattr(clustering_layer, "input", None)
                    if bn_tensor is None:
                        for l in model.layers:
                            if isinstance(l, ClusteringLayer) or l.__class__.__name__ == "ClusteringLayer" or "clustering" in getattr(l, "name", "").lower():
                                bn_tensor = l.input
                                break
                    encoder = keras.Model(inputs=model.inputs, outputs=bn_tensor)
                    bottleneck_features = encoder.predict(X_train, verbose=0)
                    if bottleneck_features.ndim > 2:
                        bottleneck_features = bottleneck_features.reshape(len(bottleneck_features), -1)
                    kmeans = KMeans(n_clusters=k, n_init=20, random_state=seed)
                    kmeans.fit(bottleneck_features)
                    clustering_layer.set_weights([kmeans.cluster_centers_.astype(np.float32)])
                except Exception:
                    pass

                # 3. Compile IDEC model with dual losses & weights
                losses = ["kld", "mse"] if clustering_out_idx == 0 else ["mse", "kld"]
                loss_weights = [gamma, 1.0] if clustering_out_idx == 0 else [1.0, gamma]
                metrics = [["accuracy"], ["mae"]] if clustering_out_idx == 0 else [["mae"], ["accuracy"]]
                model = KerasModelBuilder.compile_model(
                    model,
                    optimizer=opt_name,
                    learning_rate=lr,
                    loss=losses,
                    loss_weights=loss_weights,
                    metrics=metrics
                )

                def compute_target_distribution(q: np.ndarray) -> np.ndarray:
                    weight = q ** 2 / np.maximum(q.sum(axis=0), 1e-10)
                    return (weight.T / np.maximum(weight.sum(axis=1), 1e-10)).T

                # 4. Iterative Training Loop with periodic P updates
                early_stopping = bool(job.config.get("early_stopping", False))
                patience = int(job.config.get("patience", 5))
                best_monitor_loss = float("inf")
                wait_patience = 0
                best_tracked_loss = float("inf")
                best_weights = None
                best_weights_epoch: Optional[int] = None

                current_epoch = epoch_offset
                target_total_epochs = epoch_offset + epochs

                while current_epoch < target_total_epochs:
                    if job.cancel_requested.is_set() or job.status in ("failed", "stopped"):
                        break

                    preds_train = model.predict(X_train, verbose=0)
                    q_train = preds_train[clustering_out_idx] if isinstance(preds_train, list) else preds_train
                    P_train = compute_target_distribution(q_train)

                    if clustering_out_idx == 0:
                        y_train = [P_train, recon_target]
                    else:
                        y_train = [recon_target, P_train]

                    val_data = None
                    q_val = None
                    if X_val is not None:
                        preds_val = model.predict(X_val, verbose=0)
                        q_val = preds_val[clustering_out_idx] if isinstance(preds_val, list) else preds_val
                        P_val = compute_target_distribution(q_val)
                        if clustering_out_idx == 0:
                            y_val = [P_val, recon_val_target]
                        else:
                            y_val = [recon_val_target, P_val]
                        val_data = (X_val, y_val)

                    step = min(update_interval, target_total_epochs - current_epoch)
                    next_epoch = current_epoch + step

                    hist = model.fit(
                        X_train,
                        y_train,
                        batch_size=batch_size,
                        epochs=next_epoch,
                        initial_epoch=current_epoch,
                        validation_data=val_data,
                        shuffle=shuffle,
                        callbacks=callbacks,
                        verbose=0
                    )

                    # Ensure standard keys for frontend Training Monitor
                    cl_conf_train = float(np.mean(np.max(q_train, axis=1)))
                    cl_conf_val = float(np.mean(np.max(q_val, axis=1))) if q_val is not None else None

                    with job._lock:
                        cur_ep = job.current_epoch
                        if "accuracy" not in job.history:
                            job.history["accuracy"] = []
                        while len(job.history["accuracy"]) < cur_ep:
                            job.history["accuracy"].append(round(cl_conf_train, 4))
                        if val_data is not None:
                            if "val_accuracy" not in job.history:
                                job.history["val_accuracy"] = []
                            while len(job.history["val_accuracy"]) < cur_ep:
                                job.history["val_accuracy"].append(round(cl_conf_val, 4) if cl_conf_val is not None else None)

                        # Early stopping / best-weight check
                        current_loss = None
                        if val_data is not None and "val_loss" in job.history and job.history["val_loss"]:
                            current_loss = job.history["val_loss"][-1]
                        elif "loss" in job.history and job.history["loss"]:
                            current_loss = job.history["loss"][-1]

                    if restore_best_weights and current_loss is not None and np.isfinite(current_loss):
                        if current_loss < best_tracked_loss:
                            best_tracked_loss = current_loss
                            best_weights = [np.array(w, copy=True) for w in model.get_weights()]
                            best_weights_epoch = cur_ep

                    if early_stopping and current_loss is not None and np.isfinite(current_loss):
                        if current_loss < best_monitor_loss - 1e-4:
                            best_monitor_loss = current_loss
                            wait_patience = 0
                        else:
                            wait_patience += step
                            if wait_patience >= patience:
                                break

                    current_epoch = next_epoch

                if job.status == "failed":
                    return

                if restore_best_weights and best_weights is not None:
                    model.set_weights(best_weights)
                    weights_epoch = best_weights_epoch
                    weights_restored = True
                else:
                    weights_epoch = job.current_epoch if job.current_epoch > 0 else None
                    weights_restored = False

                # 5. Rich IDEC Evaluation Metrics (prefer held-out test set, then val, then train)
                eval_X = X_test if X_test is not None else (X_val if X_val is not None else X_train)
                y_pred = model.predict(eval_X, verbose=0)
                q_eval = y_pred[clustering_out_idx] if isinstance(y_pred, list) else y_pred
                recon_eval = y_pred[recon_out_idx] if isinstance(y_pred, list) else y_pred

                pred_clusters = np.argmax(q_eval, axis=1)
                cluster_conf = float(np.mean(np.max(q_eval, axis=1)))
                unique_c, counts_c = np.unique(pred_clusters, return_counts=True)
                eval_X_arr = _align_target_to_shape(
                    eval_X[0] if isinstance(eval_X, list) else eval_X,
                    recon_out_shape,
                )
                rec_mse = float(mean_squared_error(eval_X_arr.flatten(), recon_eval.flatten()))
                rec_mae = float(mean_absolute_error(eval_X_arr.flatten(), recon_eval.flatten()))

                # Silhouette score
                sil_score = None
                try:
                    if len(np.unique(pred_clusters)) > 1 and len(eval_X_arr) >= len(np.unique(pred_clusters)) + 1:
                        lat_tensor = clustering_layer.input if hasattr(clustering_layer, "input") else bn_tensor
                        lat_encoder = keras.Model(inputs=model.inputs, outputs=lat_tensor)
                        lat_feats = lat_encoder.predict(eval_X, verbose=0)
                        if lat_feats.ndim > 2:
                            lat_feats = lat_feats.reshape(len(lat_feats), -1)
                        n_eval = min(1000, len(lat_feats))
                        sil_score = float(silhouette_score(lat_feats[:n_eval], pred_clusters[:n_eval]))
                except Exception:
                    sil_score = None

                evaluation_results = {
                    "task_type": "idec_clustering",
                    "n_clusters": int(q_eval.shape[1]),
                    "mean_cluster_confidence": round(cluster_conf, 4),
                    "cluster_distribution": {str(k): int(v) for k, v in zip(unique_c, counts_c)},
                    "reconstruction_mse": round(rec_mse, 6),
                    "reconstruction_mae": round(rec_mae, 6),
                    "evaluated_on": split_info["evaluated_on"],
                    "split_info": split_info,
                }
                if sil_score is not None:
                    evaluation_results["silhouette_score"] = round(sil_score, 4)
                with job._lock:
                    job.evaluation = evaluation_results

            else:
                # Standard Classification / Regression / Reconstruction Pipeline (supports single or multi-input X)
                if y is None:
                    y = X.copy() if not isinstance(X, list) else X[0].copy()
                    if task_type not in ("reconstruction", "regression"):
                        task_type = "regression"

                n_samples = len(X[0]) if isinstance(X, list) else len(X)
                strat_labels = y if (stratify and task_type == "classification") else None
                train_idx, val_idx, test_idx, split_info = compute_train_val_test_split(
                    n_samples=n_samples,
                    val_split=effective_val_split,
                    test_split=effective_test_split,
                    shuffle=shuffle,
                    seed=seed,
                    stratify=stratify,
                    labels=strat_labels,
                )
                split_info["split_indices"] = _summarize_split_indices(train_idx, val_idx, test_idx)

                X_train = _slice_data(X, train_idx)
                y_train = _slice_data(y, train_idx)
                if val_dataset_id:
                    X_val, y_val = cls._load_external_split_dataset(
                        model, val_dataset_id, model_record=model_record, is_idec=False, label="Validation"
                    )
                    val_count = cls._dataset_sample_count(X_val)
                else:
                    X_val = _slice_data(X, val_idx) if val_idx is not None else None
                    y_val = _slice_data(y, val_idx) if val_idx is not None else None
                    val_count = int(split_info.get("val_count", 0))

                if test_dataset_id:
                    X_test, y_test = cls._load_external_split_dataset(
                        model, test_dataset_id, model_record=model_record, is_idec=False, label="Test"
                    )
                    test_count = cls._dataset_sample_count(X_test)
                else:
                    X_test = _slice_data(X, test_idx) if test_idx is not None else None
                    y_test = _slice_data(y, test_idx) if test_idx is not None else None
                    test_count = int(split_info.get("test_count", 0))

                split_info = cls._finalize_split_info(
                    split_info=split_info,
                    val_count=val_count,
                    test_count=test_count,
                    val_dataset_id=val_dataset_id,
                    test_dataset_id=test_dataset_id,
                    has_val=X_val is not None,
                    has_test=X_test is not None,
                )
                validation_data = (X_val, y_val) if X_val is not None else None

                if y_train is not None:
                    y_tr_arr = (
                        next((arr for arr in y_train if isinstance(arr, np.ndarray) and arr.size > 0), None)
                        if isinstance(y_train, list)
                        else y_train
                    )
                    if isinstance(y_tr_arr, np.ndarray) and y_tr_arr.size > 0:
                        callbacks[0].y_train_var = float(np.var(y_tr_arr))
                if y_val is not None:
                    y_vl_arr = (
                        next((arr for arr in y_val if isinstance(arr, np.ndarray) and arr.size > 0), None)
                        if isinstance(y_val, list)
                        else y_val
                    )
                    if isinstance(y_vl_arr, np.ndarray) and y_vl_arr.size > 0:
                        callbacks[0].y_val_var = float(np.var(y_vl_arr))

                # Resolve loss, task type mode, and metrics before always recompiling (preserving weights)
                existing_loss = getattr(model, "loss", None) or saved_existing_loss
                existing_loss_str = _loss_to_str(existing_loss)
                requested_loss = job.config.get("loss")
                if requested_loss is not None and str(requested_loss).strip().lower() != "auto":
                    loss_name = requested_loss
                elif existing_loss is not None:
                    if isinstance(existing_loss, list):
                        loss_name = list(existing_loss)
                    elif isinstance(existing_loss, dict):
                        loss_name = dict(existing_loss)
                    else:
                        loss_name = existing_loss
                    if task_type == "reconstruction" and "cross" in existing_loss_str:
                        loss_name = "mse"
                elif task_type in ("reconstruction", "regression"):
                    loss_name = "mse"
                else:
                    loss_name = None

                loss_str_combined = f"{existing_loss_str} {_loss_to_str(loss_name)}"
                is_recon_or_reg = (
                    task_type in ("reconstruction", "regression")
                    or any(
                        tok in loss_str_combined
                        for tok in ("mse", "mae", "mean_squared", "mean_absolute", "huber")
                    )
                )
                callbacks[0].is_regression_task = is_recon_or_reg

                raw_metrics = job.config.get("metrics")
                if is_recon_or_reg:
                    filtered = [
                        m for m in (raw_metrics or [])
                        if str(m).strip().lower() not in (
                            "accuracy", "acc", "categorical_accuracy",
                            "sparse_categorical_accuracy", "binary_accuracy"
                        )
                    ]
                    selected_metrics = filtered if filtered else ["mae"]
                else:
                    selected_metrics = list(raw_metrics) if raw_metrics else None

                n_outputs = len(outputs)
                if selected_metrics is None:
                    compile_metrics = None
                elif n_outputs > 1:
                    compile_metrics = (
                        {k: list(selected_metrics) for k in loss_name}
                        if isinstance(loss_name, dict)
                        else [list(selected_metrics) for _ in range(n_outputs)]
                    )
                else:
                    compile_metrics = selected_metrics

                loss_weights_cfg = None
                if (requested_loss is None or str(requested_loss).strip().lower() == "auto") and isinstance(loss_name, (list, dict)):
                    try:
                        compile_cfg = (model.get_compile_config() if hasattr(model, "get_compile_config") else None) or saved_compile_cfg
                        if isinstance(compile_cfg, dict) and compile_cfg.get("loss_weights") is not None:
                            loss_weights_cfg = compile_cfg["loss_weights"]
                    except Exception:
                        pass

                model = KerasModelBuilder.compile_model(
                    model,
                    optimizer=opt_name,
                    learning_rate=lr,
                    loss=loss_name,
                    metrics=compile_metrics,
                    loss_weights=loss_weights_cfg,
                )

                monitor = "val_loss" if validation_data is not None else "loss"
                cancel_cb.monitor_metric = monitor
                cancel_cb.track_best_weights = restore_best_weights

                if job.config.get("early_stopping", False):
                    patience = int(job.config.get("patience", 5))
                    callbacks.append(keras.callbacks.EarlyStopping(
                        monitor=monitor,
                        patience=patience,
                        restore_best_weights=False
                    ))

                model.fit(
                    X_train,
                    y_train,
                    batch_size=batch_size,
                    epochs=epochs,
                    validation_data=validation_data,
                    shuffle=shuffle,
                    callbacks=callbacks,
                    verbose=0
                )

                if job.status == "failed":
                    return

                if restore_best_weights and cancel_cb.best_weights is not None:
                    model.set_weights(cancel_cb.best_weights)
                    weights_epoch = cancel_cb.best_epoch
                    weights_restored = True
                else:
                    weights_epoch = job.current_epoch if job.current_epoch > 0 else None
                    weights_restored = False

                # Run evaluation on held-out test set if present, else validation set, else training set
                if X_test is not None:
                    eval_X, eval_y = X_test, y_test
                elif validation_data is not None:
                    eval_X, eval_y = X_val, y_val
                else:
                    eval_X, eval_y = X_train, y_train

                y_pred = model.predict(eval_X, verbose=0)
                eval_task_type = "regression" if is_recon_or_reg else task_type
                try:
                    evaluation_results = cls._compute_evaluation_metrics(eval_y, y_pred, eval_task_type)
                except Exception as e:
                    evaluation_results = {"info": f"Multi-output evaluation completed: {str(e)}"}
                evaluation_results["evaluated_on"] = split_info["evaluated_on"]
                evaluation_results["split_info"] = split_info
                with job._lock:
                    job.evaluation = evaluation_results

            # Save updated trained model weights as long as weights are finite and
            # job was not cancelled before completing at least 1 epoch.
            has_nan_weights = any(
                np.isnan(w).any() or np.isinf(w).any()
                for layer in model.layers
                for w in layer.get_weights()
            )
            cancelled_before_epoch = job.cancel_requested.is_set() and cancel_cb.completed_epochs < 1
            if not has_nan_weights and not cancelled_before_epoch:
                from app.core.security import get_model_file_lock, atomic_write_keras_model
                dest_model_path = Path(weights_path)
                with get_model_file_lock(job.model_id):
                    atomic_write_keras_model(model, dest_model_path)
                try:
                    from app.services.workflow_model_ops import invalidate_model_cache
                    invalidate_model_cache(dest_model_path)
                except Exception:
                    pass

            with job._lock:
                if job.cancel_requested.is_set():
                    job.status = "stopped"
                elif job.status != "failed":
                    job.status = "completed"

        except Exception as e:
            logger.exception("Training worker failed for job %s", job.job_id)
            with job._lock:
                job.status = "failed"
                job.error_message = str(e)

        finally:
            now_ts = time.time()
            with job._lock:
                job.elapsed_seconds = now_ts - job.start_time if job.start_time else 0.0
                job.finished_at = now_ts
                final_status = job.status
                final_history = copy.deepcopy(job.history)
                final_eval = copy.deepcopy(job.evaluation or {})
                final_error = job.error_message
                elapsed_seconds = round(float(job.elapsed_seconds or 0.0), 3)
                exec_device = job.execution_device
                gpu_used = bool(job.gpu_used)
                gpu_device_name = job.gpu_device_name

            completed_epochs = (
                max((len(v) for v in final_history.values() if isinstance(v, list)), default=0)
                if isinstance(final_history, dict)
                else 0
            )
            configured_epochs = job.config.get("epochs")
            if final_status == "stopped":
                stop_reason = "user_cancelled"
            elif final_status == "failed":
                stop_reason = "failed"
            elif (
                bool(job.config.get("early_stopping"))
                and configured_epochs is not None
                and completed_epochs < int(configured_epochs)
            ):
                stop_reason = "early_stopping"
            else:
                stop_reason = "completed_all_epochs"

            best_metric_name: Optional[str] = None
            best_epoch: Optional[int] = None
            best_metric_value: Optional[float] = None
            if isinstance(final_history, dict):
                if isinstance(final_history.get("val_loss"), list) and len(final_history["val_loss"]) > 0:
                    best_metric_name = "val_loss"
                elif isinstance(final_history.get("loss"), list) and len(final_history["loss"]) > 0:
                    best_metric_name = "loss"
                if best_metric_name is not None:
                    for ep_idx, raw_val in enumerate(final_history[best_metric_name], start=1):
                        try:
                            val = float(raw_val)
                        except (TypeError, ValueError):
                            continue
                        if np.isfinite(val) and (best_metric_value is None or val < best_metric_value):
                            best_metric_value = val
                            best_epoch = ep_idx

            gpu_memory_mb = get_gpu_memory_info() if gpu_used else None
            final_eval["training_summary"] = {
                "stop_reason": stop_reason,
                "completed_epochs": int(completed_epochs),
                "configured_epochs": configured_epochs,
                "best_epoch": best_epoch,
                "best_metric_name": best_metric_name,
                "best_metric_value": best_metric_value,
                "restore_best_weights": restore_best_weights,
                "weight_selection": "best_epoch" if restore_best_weights else "final_epoch",
                "weights_restored": weights_restored,
                "weights_reset_before_training": bool(weights_reset_before_training),
                "weights_epoch": weights_epoch if weights_epoch is not None else (best_epoch if restore_best_weights else (completed_epochs or None)),
                "elapsed_seconds": elapsed_seconds,
                "execution_device": exec_device,
                "gpu_used": gpu_used,
                "gpu_device_name": gpu_device_name,
                "gpu_memory_mb": gpu_memory_mb,
            }
            final_eval["execution_environment"] = collect_execution_environment()
            with job._lock:
                job.evaluation = copy.deepcopy(final_eval)

            with cls._lock:
                cls._prune_finished_jobs_locked()

            now = datetime.now(timezone.utc).isoformat()
            # Update SQLite database
            try:
                with get_db_connection() as conn:
                    conn.execute(
                        """
                        UPDATE training_runs
                        SET status = ?, history_json = ?, evaluation_json = ?,
                            error_message = ?, finished_at = ?
                        WHERE id = ?
                        """,
                        (
                            final_status,
                            json.dumps(_sanitize_json_floats(final_history)),
                            json.dumps(_sanitize_json_floats(final_eval)),
                            final_error,
                            now,
                            job.job_id
                        )
                    )
                    conn.commit()
            except Exception:
                logger.exception("Failed to update training_runs record for job %s", job.job_id)

            model = None
            encoder = None
            ae_model = None
            if tf_acquired:
                release_tf_session_if_idle(decrement=True)

    @staticmethod
    def _compute_evaluation_metrics(
        y_true: Union[np.ndarray, List[Any]],
        y_pred: Union[np.ndarray, List[Any]],
        task_type: str
    ) -> Dict[str, Any]:
        """Calculates evaluation metrics (classification or regression)."""
        eval_metrics = {}
        if isinstance(y_true, list):
            y_true = y_true[0] if len(y_true) > 0 and y_true[0] is not None else np.zeros((1,))
        if isinstance(y_pred, list):
            y_pred = y_pred[0] if len(y_pred) > 0 and y_pred[0] is not None else np.zeros((1,))

        y_true = np.nan_to_num(y_true, nan=0.0, posinf=0.0, neginf=0.0)
        y_pred = np.nan_to_num(y_pred, nan=0.0, posinf=0.0, neginf=0.0)

        if task_type == "classification":
            # For softmax or probabilities
            if y_pred.ndim > 1 and y_pred.shape[1] > 1:
                pred_classes = np.argmax(y_pred, axis=1)
            else:
                pred_classes = (y_pred.flatten() > 0.5).astype(int)

            if y_true.ndim > 1 and y_true.shape[1] > 1:
                true_classes = np.argmax(y_true, axis=1)
            else:
                true_classes = y_true.flatten().astype(int)

            try:
                unique_classes = np.unique(np.concatenate([true_classes, pred_classes]))
                cm = confusion_matrix(true_classes, pred_classes, labels=unique_classes)
                eval_metrics["confusion_matrix"] = cm.tolist()
                eval_metrics["class_labels"] = [str(c) for c in unique_classes]
                eval_metrics["classification_report"] = classification_report(
                    true_classes, pred_classes, labels=unique_classes, output_dict=True, zero_division=0
                )
                eval_metrics["accuracy"] = float(round(np.mean(true_classes == pred_classes), 4))
                try:
                    if len(true_classes) > 0:
                        eval_metrics["balanced_accuracy"] = float(round(balanced_accuracy_score(true_classes, pred_classes), 4))
                except Exception:
                    pass
                try:
                    present_classes = np.unique(true_classes)
                    if len(present_classes) >= 2:
                        if y_pred.ndim == 1 or (y_pred.ndim == 2 and y_pred.shape[1] == 1):
                            if len(present_classes) == 2:
                                auc_val = float(roc_auc_score(true_classes, y_pred.reshape(-1)))
                                if np.isfinite(auc_val):
                                    eval_metrics["roc_auc"] = round(auc_val, 4)
                        elif y_pred.ndim == 2 and y_pred.shape[1] >= 2:
                            if np.all(y_pred >= -1e-6) and np.all(y_pred <= 1.0 + 1e-3):
                                if np.all((present_classes >= 0) & (present_classes < y_pred.shape[1])):
                                    probs = np.clip(y_pred[:, present_classes], 0.0, None)
                                    row_sums = probs.sum(axis=1, keepdims=True)
                                    probs = np.where(row_sums > 0, probs / np.maximum(row_sums, 1e-12), 1.0 / len(present_classes))
                                    if len(present_classes) == 2:
                                        auc_val = float(roc_auc_score((true_classes == present_classes[1]).astype(int), probs[:, 1]))
                                    else:
                                        auc_val = float(roc_auc_score(true_classes, probs, multi_class="ovr", average="macro", labels=present_classes))
                                    if np.isfinite(auc_val):
                                        eval_metrics["roc_auc"] = round(auc_val, 4)
                except Exception:
                    pass
            except Exception as e:
                eval_metrics["error"] = str(e)
        else:
            # Regression metrics
            try:
                y_true_flat = y_true.flatten()
                y_pred_flat = y_pred.flatten()
                
                mse = float(mean_squared_error(y_true_flat, y_pred_flat))
                mae = float(mean_absolute_error(y_true_flat, y_pred_flat))
                rmse = float(np.sqrt(mse))
                r2 = float(r2_score(y_true_flat, y_pred_flat))

                eval_metrics["mse"] = round(mse, 6)
                eval_metrics["mae"] = round(mae, 6)
                eval_metrics["rmse"] = round(rmse, 6)
                eval_metrics["r2"] = round(r2, 4)
            except Exception as e:
                eval_metrics["error"] = str(e)

        return eval_metrics
