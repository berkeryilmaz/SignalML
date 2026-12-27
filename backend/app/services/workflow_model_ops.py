"""
Model, feature, clustering and persistence operations used by the Visual Workflow Builder.

The workflow engine passes plain numpy arrays between nodes. This module bridges those
in-memory arrays with the persistent SignalML world (models / training_runs / features /
clusterings / datasets tables) so that everything a workflow produces is reusable across
the rest of the application (NN Builder, Training, Feature Extraction, Clustering & Analysis).
"""
import json
import re
import threading
import time
import uuid
import warnings
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from app.core.config import DATASETS_DIR, FEATURES_DIR, MODELS_DIR, resolve_storage_path
from app.core.database import get_db_connection
from app.core.responses import sanitize_for_json


class WorkflowModelError(Exception):
    """Raised when a model-related workflow node cannot be executed."""
    pass


ARCHITECTURE_PRESETS: Dict[str, Dict[str, Any]] = {
    "autoencoder_1d": {
        "display_name": "1D Conv Autoencoder",
        "task_type": "reconstruction",
        "needs_labels": False,
    },
    "cnn1d_classifier": {
        "display_name": "1D CNN Classifier",
        "task_type": "classification",
        "needs_labels": True,
    },
    "mlp_classifier": {
        "display_name": "MLP Classifier",
        "task_type": "classification",
        "needs_labels": True,
    },
}

LATENT_NAME_HINTS = ("latent", "bottleneck", "embedding", "encoded", "code", "z_mean")
RECON_TASKS = ("reconstruction", "autoencoder", "regression", "denoising")


# --------------------------------------------------------------------------------------
# Generic helpers
# --------------------------------------------------------------------------------------
def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def to_bool(val: Any, default: bool = False) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    s = str(val).strip().lower()
    if s in ("true", "1", "yes", "y", "on"):
        return True
    if s in ("false", "0", "no", "n", "off", ""):
        return False
    return default


def to_int(val: Any, default: int) -> int:
    try:
        if val is None or (isinstance(val, str) and not val.strip()):
            return default
        return int(float(val))
    except (TypeError, ValueError):
        return default


def to_float(val: Any, default: float) -> float:
    try:
        if val is None or (isinstance(val, str) and not val.strip()):
            return default
        f = float(val)
        return f if np.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def safe_filename(name: Any, default: str = "workflow_output") -> str:
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name or "")).strip("._")
    return s[:80] or default


def sanitize_matrix(x: Any) -> np.ndarray:
    """Converts input to float32 ndarray and replaces NaN/Inf with 0."""
    arr = np.asarray(x)
    if arr.dtype == object:
        arr = arr.astype(np.float32)
    arr = arr.astype(np.float32, copy=False)
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def as_2d(x: np.ndarray) -> np.ndarray:
    arr = sanitize_matrix(x)
    if arr.ndim == 1:
        return arr.reshape(-1, 1)
    if arr.ndim > 2:
        return arr.reshape(arr.shape[0], -1)
    return arr


def coerce_labels(labels: Any, expected: Optional[int] = None) -> Optional[np.ndarray]:
    """Normalizes labels coming from a LABEL_ARRAY port (array, list, or cluster results dict)."""
    if labels is None:
        return None
    if isinstance(labels, dict):
        labels = labels.get("labels", labels.get("cluster_labels"))
        if labels is None:
            return None
    arr = np.asarray(labels)
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim != 1:
        return None
    if expected is not None and len(arr) != expected:
        return None
    return arr


def _clean_label_value(v: Any) -> str:
    if isinstance(v, (bytes, np.bytes_)):
        v = v.decode("utf-8", errors="ignore")
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return str(int(v))
    return str(v)


def encode_class_labels(labels: np.ndarray, class_labels: Optional[List[str]] = None) -> Tuple[np.ndarray, List[str]]:
    """Maps arbitrary labels to contiguous integer class indices."""
    str_labels = np.array([_clean_label_value(v) for v in labels])
    if class_labels:
        lookup = {c: i for i, c in enumerate(class_labels)}
        missing = sorted(set(str_labels.tolist()) - set(lookup))
        if missing:
            raise WorkflowModelError(
                f"Labels {missing[:5]} were not seen during training (known classes: {class_labels[:10]})."
            )
        return np.array([lookup[s] for s in str_labels], dtype=np.int64), list(class_labels)

    uniq = sorted(set(str_labels.tolist()), key=lambda s: (0, float(s)) if _is_number(s) else (1, s))
    lookup = {c: i for i, c in enumerate(uniq)}
    return np.array([lookup[s] for s in str_labels], dtype=np.int64), uniq


def _is_number(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def _shape_tuple(shape: Any) -> Tuple[Optional[int], ...]:
    if isinstance(shape, list) and shape and isinstance(shape[0], (list, tuple)):
        shape = shape[0]
    return tuple(None if d is None else int(d) for d in tuple(shape))


def _fit_length(x: np.ndarray, target_len: Optional[int], axis: int = 1) -> np.ndarray:
    if target_len is None or x.shape[axis] == target_len:
        return x
    cur = x.shape[axis]
    if cur > target_len:
        slicer = [slice(None)] * x.ndim
        slicer[axis] = slice(0, target_len)
        return x[tuple(slicer)]
    pad = [(0, 0)] * x.ndim
    pad[axis] = (0, target_len - cur)
    return np.pad(x, pad, mode="constant")


# --------------------------------------------------------------------------------------
# Model loading / tensor shaping
# --------------------------------------------------------------------------------------
_MODEL_CACHE_MAXSIZE = 8
_MODEL_CACHE: "OrderedDict[Tuple[str, int, int], Any]" = OrderedDict()
_MODEL_CACHE_LOCK = threading.Lock()


def _model_cache_key(weights_path: Union[str, Path]) -> Tuple[str, int, int]:
    resolved = Path(weights_path).resolve()
    st = resolved.stat()
    return (str(resolved), int(st.st_mtime_ns), int(st.st_size))


def _cache_keras_model(weights_path: Union[str, Path], model: Any) -> None:
    try:
        cache_key = _model_cache_key(weights_path)
    except OSError:
        return
    resolved_str = cache_key[0]
    with _MODEL_CACHE_LOCK:
        for existing_key in [k for k in _MODEL_CACHE if k[0] == resolved_str and k != cache_key]:
            _MODEL_CACHE.pop(existing_key, None)
        _MODEL_CACHE[cache_key] = model
        _MODEL_CACHE.move_to_end(cache_key)
        while len(_MODEL_CACHE) > _MODEL_CACHE_MAXSIZE:
            _MODEL_CACHE.popitem(last=False)


def invalidate_model_cache(path: Optional[Union[str, Path]] = None) -> None:
    """Invalidates cached Keras model(s) by path, or clears the entire cache if path is None."""
    with _MODEL_CACHE_LOCK:
        if path is None:
            _MODEL_CACHE.clear()
            return
        targets = {str(path)}
        try:
            targets.add(str(Path(path).resolve()))
        except Exception:
            pass
        try:
            resolved = resolve_storage_path(path)
            if resolved is not None:
                targets.add(str(resolved))
                targets.add(str(resolved.resolve()))
        except Exception:
            pass
        for k in [k for k in _MODEL_CACHE if k[0] in targets]:
            _MODEL_CACHE.pop(k, None)


def get_model_record(model_id: str) -> Dict[str, Any]:
    with get_db_connection() as conn:
        row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
    if not row:
        raise WorkflowModelError(f"Model '{model_id}' not found in this SignalML database.")
    return dict(row)


def load_keras_model(model_id: str) -> Tuple[Any, Dict[str, Any]]:
    """Loads a saved Keras model (cached in a thread-locked LRU by resolved path, mtime_ns, and size)."""
    import keras
    from app.services.training_service import _build_custom_objects

    record = get_model_record(model_id)
    weights_path = resolve_storage_path(record.get("weights_path"))
    if not weights_path or not Path(weights_path).exists():
        raise WorkflowModelError(f"Model file not found on disk for '{record.get('name')}': {record.get('weights_path')}")

    cache_key = _model_cache_key(weights_path)
    with _MODEL_CACHE_LOCK:
        if cache_key in _MODEL_CACHE:
            _MODEL_CACHE.move_to_end(cache_key)
            return _MODEL_CACHE[cache_key], record

    try:
        model = keras.models.load_model(str(weights_path), custom_objects=_build_custom_objects(record), compile=False)
    except Exception as e:
        raise WorkflowModelError(f"Failed to load Keras model '{record.get('name')}': {e}")
    _cache_keras_model(weights_path, model)
    return model, record


def resolve_model_id(model_input: Any, props: Dict[str, Any]) -> Optional[str]:
    """Model id from a connected MODEL port (dict or str) or the node's `model_id` property."""
    if isinstance(model_input, dict) and model_input.get("model_id"):
        return str(model_input["model_id"])
    if isinstance(model_input, str) and model_input.strip():
        return model_input.strip()
    mid = props.get("model_id")
    if mid and str(mid).strip():
        return str(mid).strip()
    return None


def model_ref_from_record(record: Dict[str, Any], model: Any = None) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    try:
        summary = json.loads(record.get("summary_json") or "{}")
    except Exception:
        summary = {}
    ref = {
        "model_id": record["id"],
        "name": record.get("name"),
        "model_path": record.get("weights_path"),
        "architecture_type": summary.get("architecture_type") or summary.get("preset") or "custom_graph",
        "task_type": record.get("task_type"),
    }
    if summary.get("class_labels"):
        ref["class_labels"] = summary.get("class_labels")
    if model is not None:
        try:
            ref["input_shape"] = list(_shape_tuple(model.input_shape))
            ref["output_shape"] = list(_shape_tuple(model.output_shape))
            ref["num_layers"] = len(model.layers)
        except Exception:
            pass
    return ref


def _single_input_shape(model: Any) -> Tuple[Optional[int], ...]:
    inputs = model.inputs if isinstance(model.inputs, list) else [model.inputs]
    if len(inputs) != 1:
        raise WorkflowModelError(
            f"Model has {len(inputs)} inputs; workflow model nodes support single-input models only "
            "(use the Training page for multi-input models)."
        )
    return _shape_tuple(model.input_shape)


def prepare_model_input(
    model: Any,
    signals: Any,
    record: Optional[Dict[str, Any]] = None,
    channel_names: Optional[List[str]] = None,
) -> Tuple[np.ndarray, List[str]]:
    """
    Reshapes a workflow signal matrix to the model's input tensor rank:
      (N, L)    -> (N, L, 1)  for Conv1D / RNN models expecting (L, C)
      (N, L, C) -> (N, L*C)   for Dense models expecting (D,)
    Honors model input_configs (channels / normalize_channels / region_threshold) via
    build_signal_channels when present. Length mismatches are zero-padded / truncated
    (reported as notes).
    """
    notes: List[str] = []
    if isinstance(signals, dict):
        if channel_names is None and signals.get("channel_names"):
            channel_names = [str(c) for c in signals["channel_names"]]
        if signals.get("X_seq") is not None and getattr(signals["X_seq"], "ndim", 0) == 3:
            signals = signals["X_seq"]
        elif "data" in signals:
            signals = signals["data"]

    X = sanitize_matrix(signals)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    in_shape = _single_input_shape(model)
    feat_shape = in_shape[1:]

    input_configs = getattr(model, "_input_configs", None)
    if not input_configs and record:
        try:
            s_json = json.loads(record.get("summary_json") or "{}")
            if isinstance(s_json.get("input_configs"), list):
                input_configs = s_json["input_configs"]
        except Exception:
            pass
    cfg = input_configs[0] if (isinstance(input_configs, list) and input_configs and isinstance(input_configs[0], dict)) else {}

    if len(feat_shape) == 1:
        target = feat_shape[0]
        if X.ndim > 2:
            X = X.reshape(X.shape[0], -1)
        if target is not None and X.shape[1] != target:
            notes.append(f"length {X.shape[1]}->{target}")
            X = _fit_length(X, target, axis=1)
    elif len(feat_shape) == 2:
        target_len, target_ch = feat_shape
        raw_channels_cfg = cfg.get("channels")
        if isinstance(raw_channels_cfg, str):
            channels = [c.strip() for c in raw_channels_cfg.split(",") if c.strip()]
        elif isinstance(raw_channels_cfg, list):
            channels = [str(c).strip() for c in raw_channels_cfg if str(c).strip()]
        else:
            channels = []
        normalize_channels = bool(cfg.get("normalize_channels", False))
        region_threshold = float(cfg.get("region_threshold", 2.0))
        input_source = str(cfg.get("input_source") or "auto")

        base_channels = X.shape[2] if X.ndim == 3 else 1
        use_builder = bool(
            input_source == "region_mask"
            or normalize_channels
            or len(channels) > 1
            or (
                channels
                and any(
                    c.lower().replace("-", "_") != "raw" or ":" in c
                    for c in channels
                )
            )
        )
        if use_builder:
            from app.services.signal_processing import build_signal_channels
            eff_ch = ["region_mask"] if input_source == "region_mask" else channels
            X = build_signal_channels(
                base_signal=X,
                channels=eff_ch,
                normalize_channels=normalize_channels,
                region_threshold=region_threshold,
                channel_names=channel_names,
            )
            notes.append(f"channels={','.join(eff_ch)}")
        elif X.ndim == 2:
            if target_ch in (None, 1):
                X = X[..., np.newaxis]
            elif target_len is not None and X.shape[1] == target_len * target_ch:
                X = X.reshape(X.shape[0], target_len, target_ch)
            else:
                X = np.repeat(X[..., np.newaxis], target_ch, axis=2)
                notes.append(f"single channel replicated to {target_ch} channels")
        elif X.ndim > 3:
            X = X.reshape(X.shape[0], X.shape[1], -1)
        elif X.ndim == 3 and base_channels > 1 and channels == ["raw"] and target_ch == 1:
            X = X[:, :, :1]

        if target_ch is not None and X.shape[2] != target_ch:
            if X.shape[2] == 1:
                X = np.repeat(X, target_ch, axis=2)
                notes.append(f"single channel replicated to {target_ch} channels")
            else:
                raise WorkflowModelError(f"Signal has {X.shape[2]} channels but model expects {target_ch}.")
        if target_len is not None and X.shape[1] != target_len:
            notes.append(f"length {X.shape[1]}->{target_len}")
            X = _fit_length(X, target_len, axis=1)
    elif len(feat_shape) == 3:
        h, w, c = feat_shape
        flat = X.reshape(X.shape[0], -1)
        if None not in (h, w, c) and flat.shape[1] == h * w * c:
            X = flat.reshape(X.shape[0], h, w, c)
        else:
            raise WorkflowModelError(f"Cannot reshape signals {X.shape} to model input {in_shape}.")
    else:
        raise WorkflowModelError(f"Unsupported model input shape {in_shape}.")
    return X.astype(np.float32), notes


def batched_predict(model: Any, X: np.ndarray, batch_size: int = 64) -> np.ndarray:
    batch_size = max(1, int(batch_size or 64))
    outs = []
    for i in range(0, len(X), batch_size):
        out = model.predict_on_batch(X[i:i + batch_size])
        if isinstance(out, (list, tuple)):
            out = out[0]
        if hasattr(out, "numpy"):
            out = out.numpy()
        outs.append(np.asarray(out))
    if not outs:
        raise WorkflowModelError("Model produced no predictions (empty input).")
    return sanitize_matrix(np.concatenate(outs, axis=0))


def is_reconstruction_model(model: Any, record: Optional[Dict[str, Any]] = None) -> bool:
    task = str((record or {}).get("task_type") or "").lower()
    if task in ("reconstruction", "autoencoder", "denoising"):
        return True
    try:
        in_shape = _shape_tuple(model.input_shape)[1:]
        out_shape = _shape_tuple(model.output_shape)[1:]
        return int(np.prod([d or 1 for d in in_shape])) == int(np.prod([d or 1 for d in out_shape])) and len(in_shape) > 0 \
            and in_shape[0] == out_shape[0] and in_shape[0] not in (None, 1)
    except Exception:
        return False


# --------------------------------------------------------------------------------------
# Architecture presets (NN-Builder compatible graphs so they open in the NN Builder)
# --------------------------------------------------------------------------------------
def build_preset_graph(
    preset: str,
    input_len: int,
    n_classes: int = 2,
    latent_dim: int = 16,
    input_channels: int = 1,
) -> Dict[str, Any]:
    if preset not in ARCHITECTURE_PRESETS:
        raise WorkflowModelError(
            f"Unknown architecture preset '{preset}'. Choose one of: {', '.join(ARCHITECTURE_PRESETS)}"
        )
    L = int(input_len)
    C = max(1, int(input_channels or 1))
    latent_dim = max(2, int(latent_dim))
    nodes: List[Dict[str, Any]] = []
    links: List[List[Any]] = []

    def add(ntype: str, props: Dict[str, Any], title: Optional[str] = None) -> str:
        nid = str(len(nodes) + 1)
        node = {"id": nid, "type": f"keras/{ntype}", "properties": props, "pos": [80 + 220 * len(nodes), 200]}
        if title:
            node["title"] = title
        if nodes:
            links.append([len(links) + 1, nodes[-1]["id"], 0, nid, 0, "Tensor"])
        nodes.append(node)
        return nid

    ch_cfg = ["raw_all"] if C > 1 else ["raw"]
    if preset == "autoencoder_1d":
        add("input", {"shape": f"{L}, {C}", "channels": ch_cfg, "input_source": "auto", "custom_name": "signal_input"})
        add("conv1d", {"filters": 16, "kernel_size": 5, "padding": "same", "activation": "relu", "custom_name": "enc_conv1"})
        add("maxpooling1d", {"pool_size": 2, "padding": "same", "custom_name": "enc_pool1"})
        add("conv1d", {"filters": 32, "kernel_size": 5, "padding": "same", "activation": "relu", "custom_name": "enc_conv2"})
        add("maxpooling1d", {"pool_size": 2, "padding": "same", "custom_name": "enc_pool2"})
        add("flatten", {"custom_name": "enc_flatten"})
        add("dense", {"units": max(latent_dim * 4, 32), "activation": "relu", "custom_name": "enc_dense"})
        add("dense", {"units": latent_dim, "activation": "linear", "custom_name": "latent_bottleneck"})
        add("dense", {"units": max(latent_dim * 4, 32), "activation": "relu", "custom_name": "dec_dense"})
        add("dense", {"units": L * C, "activation": "linear", "custom_name": "dec_signal"})
        add("reshape", {"target_shape": f"{L}, {C}", "custom_name": "reconstruction"})
    elif preset == "cnn1d_classifier":
        add("input", {"shape": f"{L}, {C}", "channels": ch_cfg, "input_source": "auto", "custom_name": "signal_input"})
        add("conv1d", {"filters": 16, "kernel_size": 7, "padding": "same", "activation": "relu", "custom_name": "conv1"})
        add("maxpooling1d", {"pool_size": 2, "padding": "same", "custom_name": "pool1"})
        add("conv1d", {"filters": 32, "kernel_size": 5, "padding": "same", "activation": "relu", "custom_name": "conv2"})
        add("globalaveragepooling1d", {"custom_name": "global_pool"})
        add("dense", {"units": latent_dim, "activation": "relu", "custom_name": "embedding"})
        add("dropout", {"rate": 0.2, "custom_name": "dropout"})
        add("dense", {"units": max(2, n_classes), "activation": "softmax", "custom_name": "class_output"})
    elif preset == "mlp_classifier":
        add("input", {"shape": f"{L * C}" if C > 1 else f"{L}", "input_source": "auto", "custom_name": "signal_input"})
        add("dense", {"units": 128, "activation": "relu", "custom_name": "hidden1"})
        add("dropout", {"rate": 0.2, "custom_name": "dropout"})
        add("dense", {"units": latent_dim, "activation": "relu", "custom_name": "embedding"})
        add("dense", {"units": max(2, n_classes), "activation": "softmax", "custom_name": "class_output"})

    from app.services.keras_model_builder import KerasModelBuilder
    return KerasModelBuilder.normalize_litegraph({"nodes": nodes, "links": links, "preset": preset})


# --------------------------------------------------------------------------------------
# Persistence helpers
# --------------------------------------------------------------------------------------
def persist_signal_dataset(
    project_id: str,
    data: np.ndarray,
    name: str,
    labels: Optional[np.ndarray] = None,
    sample_ids: Optional[List[str]] = None,
    parent_dataset_id: Optional[str] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Saves a signal / feature matrix as a project dataset (.npz + datasets row)."""
    arr = sanitize_matrix(data)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    is_3d = arr.ndim == 3
    if is_3d:
        seq_len_3d = int(arr.shape[1])
        seq_ch_3d = int(arr.shape[2])
        flat = arr[:, :, 0].astype(np.float32)
    else:
        flat = arr.reshape(arr.shape[0], -1) if arr.ndim > 2 else arr
    n = int(arr.shape[0])
    if n == 0:
        raise WorkflowModelError("Cannot save an empty matrix as a dataset.")

    sids = [str(s) for s in sample_ids] if sample_ids is not None and len(sample_ids) == n else None
    if sids is None and parent_dataset_id:
        try:
            from app.services.data_manager import DataManager
            loaded = DataManager.load_sample_ids(parent_dataset_id, expected_count=n)
            if loaded and len(loaded) == n:
                sids = [str(s) for s in loaded]
        except Exception:
            sids = None
    if sids is None:
        sids = [str(i) for i in range(n)]

    dataset_id = str(uuid.uuid4())
    dest_dir = DATASETS_DIR / project_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / f"{dataset_id}.npz"

    save_dict: Dict[str, Any] = {"data": flat.astype(np.float32), "sample_ids": np.array(sids, dtype=str)}
    if is_3d:
        save_dict["X_seq"] = arr.astype(np.float32)
    lab = coerce_labels(labels, expected=n)
    has_labels = False
    if lab is not None:
        if lab.dtype.kind in "fiub":
            lab = np.nan_to_num(lab.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        else:
            lab = np.array([_clean_label_value(v) for v in lab], dtype=str)
        save_dict["labels"] = lab
        save_dict["y"] = lab
        has_labels = True
    np.savez_compressed(str(dest_path), **save_dict)

    metadata = {
        "source": "workflow",
        "row_count": n,
        "col_count": int(flat.shape[1]),
        "num_rows": n,
        "num_cols": int(flat.shape[1]),
        "shape": [n, int(flat.shape[1])],
        "has_labels": has_labels,
    }
    if is_3d:
        metadata["seq_length"] = seq_len_3d
        metadata["seq_channels"] = seq_ch_3d
        metadata["seq_shape"] = [n, seq_len_3d, seq_ch_3d]
        metadata["has_sequence"] = True
        if not (extra_metadata and "sequence_group_names" in extra_metadata):
            metadata["sequence_group_names"] = [f"ch_{i}" for i in range(seq_ch_3d)]
    if parent_dataset_id:
        metadata["original_dataset_id"] = parent_dataset_id
        metadata["parent_dataset_id"] = parent_dataset_id
    if extra_metadata:
        metadata.update(extra_metadata)

    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO datasets (
                id, project_id, name, file_path, file_format,
                row_count, col_count, has_header, label_col, created_at, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dataset_id, project_id, name, str(dest_path), "npz", n, int(flat.shape[1]),
                0, "labels" if has_labels else None, _now(), json.dumps(sanitize_for_json(metadata)),
            ),
        )
        conn.commit()
    return {"dataset_id": dataset_id, "name": name, "row_count": n, "col_count": int(flat.shape[1]),
            "file_path": str(dest_path), "has_labels": has_labels}


def _save_model_record(
    project_id: str,
    model: Any,
    name: str,
    task_type: str,
    graph_json: Dict[str, Any],
    summary: Dict[str, Any],
) -> Dict[str, Any]:
    model_id = str(uuid.uuid4())
    dest_dir = MODELS_DIR / project_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    weights_path = dest_dir / f"{model_id}.keras"
    model.save(str(weights_path))

    if isinstance(graph_json, dict) and graph_json.get("nodes"):
        from app.services.keras_model_builder import KerasModelBuilder
        graph_json = KerasModelBuilder.normalize_litegraph(graph_json)

    trainable = int(sum(int(np.prod(w.shape)) for w in model.trainable_weights))
    non_trainable = int(sum(int(np.prod(w.shape)) for w in model.non_trainable_weights))
    summary = dict(summary or {})
    summary.setdefault("trainable_params", trainable)
    summary.setdefault("non_trainable_params", non_trainable)
    summary["total_params"] = trainable + non_trainable
    now = _now()
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO models (
                id, project_id, name, task_type, graph_json, summary_json,
                weights_path, trainable_params, non_trainable_params, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                model_id, project_id, name, task_type, json.dumps(sanitize_for_json(graph_json)),
                json.dumps(sanitize_for_json(summary)), str(weights_path), trainable, non_trainable, now, now,
            ),
        )
        conn.execute("UPDATE projects SET active_model_id = ?, updated_at = ? WHERE id = ?", (model_id, now, project_id))
        conn.commit()
    return {"model_id": model_id, "weights_path": str(weights_path), "summary": summary}


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------
def train_model(
    project_id: str,
    signals: Any,
    props: Dict[str, Any],
    labels: Any = None,
    model_input: Any = None,
    source_dataset_id: Optional[str] = None,
    sample_ids: Optional[List[str]] = None,
    node_id: str = "",
    channel_names: Optional[List[str]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Trains either a saved architecture (connected MODEL / `model_id`) or a built-in preset
    on workflow signals, persists the trained model (.keras + models row) and a training run.
    Returns (model_ref, metrics).
    """
    import keras
    from app.services.keras_model_builder import KerasModelBuilder

    X_raw = sanitize_matrix(signals)
    if X_raw.ndim == 1:
        X_raw = X_raw.reshape(1, -1)
    n = int(X_raw.shape[0])
    if n < 2:
        raise WorkflowModelError("Train Model requires at least 2 signals.")

    epochs = max(1, to_int(props.get("epochs"), 10))
    batch_size = max(1, to_int(props.get("batch_size"), 32))
    lr = to_float(props.get("learning_rate"), 1e-3)
    val_split = min(max(to_float(props.get("validation_split", props.get("val_split")), 0.2), 0.0), 0.5)
    test_split = min(max(to_float(props.get("test_split"), 0.0), 0.0), 0.5)
    if (val_split + test_split) >= 1.0:
        raise WorkflowModelError(
            f"validation_split ({val_split}) + test_split ({test_split}) must be less than 1.0."
        )
    shuffle = to_bool(props.get("shuffle"), True)
    stratify = to_bool(props.get("stratify"), False)
    latent_dim = max(2, to_int(props.get("latent_dim"), 16))
    optimizer = str(props.get("optimizer") or "adam")
    raw_seed = props.get("seed", props.get("random_state", 42))
    seed = None if (raw_seed is None or raw_seed == "") else to_int(raw_seed, 42)
    from app.services.split_utils import apply_random_seed, compute_train_val_test_split
    apply_random_seed(seed)

    labels_arr = coerce_labels(labels, expected=n)
    source_model_id = resolve_model_id(model_input, props)
    preset = str(props.get("architecture") or "autoencoder_1d").strip()
    use_saved = bool(source_model_id) and preset in ("", "saved_model", "from_model", "auto") or (
        bool(source_model_id) and model_input is not None
    )

    flat_len = int(np.prod(X_raw.shape[1:]))
    class_labels: Optional[List[str]] = None
    y_cls: Optional[np.ndarray] = None
    graph_json: Dict[str, Any]
    source_record: Optional[Dict[str, Any]] = None

    if use_saved:
        base_model, source_record = load_keras_model(source_model_id)
        # Fresh copy of architecture + weights so the source model stays untouched
        model = keras.models.clone_model(base_model)
        model.set_weights(base_model.get_weights())
        outputs = model.outputs if isinstance(model.outputs, list) else [model.output]
        if len(outputs) != 1:
            raise WorkflowModelError(
                "Multi-output models (e.g. IDEC) cannot be trained by the Train Model node; "
                "use the IDEC node or the Training page."
            )
        try:
            graph_json = json.loads(source_record.get("graph_json") or "{}")
        except Exception:
            graph_json = {}
        reconstruction = is_reconstruction_model(model, source_record)
        task_type = "reconstruction" if reconstruction else (source_record.get("task_type") or "classification")
        if task_type == "idec_clustering":
            raise WorkflowModelError("IDEC models must be trained with the IDEC Deep Clustering node.")
        architecture_type = f"saved:{source_record.get('name')}"
        base_name = f"{source_record.get('name')} (workflow-trained)"
    else:
        if preset not in ARCHITECTURE_PRESETS:
            raise WorkflowModelError(
                f"Select a saved model or a preset architecture ({', '.join(ARCHITECTURE_PRESETS)}); got '{preset}'."
            )
        task_type = ARCHITECTURE_PRESETS[preset]["task_type"]
        n_classes = 2
        if ARCHITECTURE_PRESETS[preset]["needs_labels"]:
            if labels_arr is None:
                raise WorkflowModelError(
                    f"Preset '{preset}' is a classifier and needs labels: connect a Label Array "
                    "(e.g. CSV Parser 'labels') to the 'labels' input."
                )
            y_cls, class_labels = encode_class_labels(labels_arr)
            n_classes = len(class_labels)
            if n_classes < 2:
                raise WorkflowModelError("Classification requires at least 2 distinct label values.")
        seq_len_in = int(X_raw.shape[1]) if X_raw.ndim == 3 else flat_len
        seq_ch_in = int(X_raw.shape[2]) if X_raw.ndim == 3 else 1
        graph_json = build_preset_graph(
            preset,
            seq_len_in,
            n_classes=n_classes,
            latent_dim=latent_dim,
            input_channels=seq_ch_in,
        )
        try:
            model, _ = KerasModelBuilder.build_model(graph_json)
        except Exception as e:
            raise WorkflowModelError(f"Failed to build preset '{preset}': {e}")
        architecture_type = preset
        base_name = f"WF {ARCHITECTURE_PRESETS[preset]['display_name']}"

    X, notes = prepare_model_input(model, X_raw, record=source_record, channel_names=channel_names)
    out_shape = _shape_tuple(model.output_shape)[1:]

    if task_type in RECON_TASKS and (task_type != "regression" or labels_arr is None):
        task_type = "reconstruction" if task_type != "regression" else "reconstruction"
        y = X.reshape((X.shape[0],) + tuple(d if d is not None else X.shape[1] for d in out_shape)) \
            if int(np.prod(X.shape[1:])) == int(np.prod([d or X.shape[1] for d in out_shape])) else None
        if y is None:
            raise WorkflowModelError(f"Model output {out_shape} does not match input {X.shape[1:]} for reconstruction.")
        loss = "mse"
        metrics = ["mae"]
    elif task_type == "regression":
        y = labels_arr.astype(np.float32).reshape(-1, 1)
        loss, metrics = "mse", ["mae"]
    else:
        if labels_arr is None:
            raise WorkflowModelError("Classification training requires labels (connect the 'labels' input).")
        if y_cls is None:
            summary_prev = {}
            try:
                summary_prev = json.loads((source_record or {}).get("summary_json") or "{}")
            except Exception:
                summary_prev = {}
            prev_classes = summary_prev.get("class_labels")
            try:
                y_cls, class_labels = encode_class_labels(labels_arr, prev_classes)
            except WorkflowModelError:
                y_cls, class_labels = encode_class_labels(labels_arr)
        out_units = out_shape[-1] if out_shape else 1
        if out_units == 1:
            if len(class_labels) > 2:
                raise WorkflowModelError(f"Model has 1 output unit but labels contain {len(class_labels)} classes.")
            y = y_cls.astype(np.float32).reshape(-1, 1)
            loss = "binary_crossentropy"
        else:
            if len(class_labels) > out_units:
                raise WorkflowModelError(f"Model has {out_units} output classes but labels contain {len(class_labels)}.")
            y = y_cls
            loss = "sparse_categorical_crossentropy"
        metrics = ["accuracy"]
        task_type = "classification"

    model = KerasModelBuilder.compile_model(model, optimizer=optimizer, learning_rate=lr, loss=loss, metrics=metrics,
                                            task_type=task_type)

    # Persist the exact training matrix as a dataset so the trained model is reproducible
    persisted_ds = None
    train_dataset_id = None
    if to_bool(props.get("persist_training_data"), True) or not source_dataset_id:
        persisted_ds = persist_signal_dataset(
            project_id, X_raw, name=f"Workflow training data ({architecture_type}) {node_id}".strip(),
            labels=labels_arr, sample_ids=sample_ids, parent_dataset_id=source_dataset_id,
            extra_metadata={"workflow_node": node_id, "purpose": "model_train"},
        )
        train_dataset_id = persisted_ds["dataset_id"]
    else:
        train_dataset_id = source_dataset_id

    strat_labels = y_cls if (stratify and task_type == "classification" and y_cls is not None) else None
    train_idx, val_idx, test_idx, split_info = compute_train_val_test_split(
        n_samples=n,
        val_split=val_split if n >= 3 else 0.0,
        test_split=test_split if n >= 3 else 0.0,
        shuffle=shuffle,
        seed=seed,
        stratify=stratify,
        labels=strat_labels,
    )
    X_train, y_train = X[train_idx], y[train_idx]
    X_val = X[val_idx] if val_idx is not None else None
    y_val = y[val_idx] if val_idx is not None else None
    X_test = X[test_idx] if test_idx is not None else None
    y_test = y[test_idx] if test_idx is not None else None
    validation_data = (X_val, y_val) if X_val is not None else None
    use_val = validation_data is not None

    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hist = model.fit(
            X_train,
            y_train,
            epochs=epochs,
            batch_size=min(batch_size, len(X_train)),
            validation_data=validation_data,
            shuffle=shuffle,
            verbose=0,
        )
    train_seconds = time.time() - t0
    history = {k: [float(v) if np.isfinite(v) else None for v in vals] for k, vals in hist.history.items()}

    has_nan = any(not np.all(np.isfinite(w)) for w in model.get_weights())
    if has_nan:
        raise WorkflowModelError("Training diverged (NaN/Inf weights). Lower the learning rate or normalize signals.")

    # Mark the Input node of the stored graph with the training dataset so NN Builder / Training resolve it
    for node in graph_json.get("nodes", []) if isinstance(graph_json, dict) else []:
        if str(node.get("type", "")).lower().split("/")[-1] in ("input", "inputlayer"):
            node.setdefault("properties", {})["dataset_id"] = train_dataset_id

    name = str(props.get("model_name") or "").strip() or f"{base_name} {datetime.now().strftime('%Y-%m-%d %H:%M')}"
    summary = {
        "architecture_type": architecture_type,
        "preset": preset if not use_saved else None,
        "source_model_id": source_model_id if use_saved else None,
        "created_by": "workflow",
        "workflow_node": node_id,
        "input_shape": list(_shape_tuple(model.input_shape)),
        "output_shape": list(_shape_tuple(model.output_shape)),
        "input_configs": [{"node_id": "1", "dataset_id": train_dataset_id, "input_source": "auto",
                           "channels": ["raw"], "selected_columns": [], "normalize_channels": False,
                           "region_threshold": 2.0, "shape": list(_shape_tuple(model.input_shape))[1:]}],
        "layer_summary": [{"layer_name": l.name, "layer_type": l.__class__.__name__} for l in model.layers],
    }
    if class_labels:
        summary["class_labels"] = class_labels
    saved = _save_model_record(project_id, model, name, task_type, graph_json, summary)
    model_id = saved["model_id"]

    # Evaluate on held-out test set if present, else validation set, else training set
    if X_test is not None:
        eval_idx, eval_X, eval_y = test_idx, X_test, y_test
    elif X_val is not None:
        eval_idx, eval_X, eval_y = val_idx, X_val, y_val
    else:
        eval_idx, eval_X, eval_y = train_idx, X_train, y_train

    y_pred = batched_predict(model, eval_X, batch_size=max(32, batch_size))
    if task_type == "classification":
        evaluation = classification_metrics(y_cls[eval_idx], y_pred, class_labels)
    else:
        evaluation = regression_metrics(eval_y, y_pred)
    evaluation["evaluated_on"] = split_info["evaluated_on"]
    evaluation["split_info"] = split_info

    config = {
        "source": "workflow", "workflow_node": node_id, "architecture": architecture_type,
        "epochs": epochs, "batch_size": batch_size, "learning_rate": lr,
        "validation_split": val_split if use_val else 0.0,
        "val_split": val_split if use_val else 0.0,
        "test_split": test_split if X_test is not None else 0.0,
        "seed": seed, "random_state": seed, "shuffle": shuffle, "stratify": stratify,
        "latent_dim": latent_dim, "optimizer": optimizer, "loss": loss, "task_type": task_type,
        "input_notes": notes,
    }
    run_id = str(uuid.uuid4())
    now = _now()
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO training_runs (
                id, project_id, model_id, dataset_id, status, config_json,
                history_json, evaluation_json, created_at, finished_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id, project_id, model_id, train_dataset_id, "completed",
                json.dumps(sanitize_for_json(config)), json.dumps(sanitize_for_json(history)),
                json.dumps(sanitize_for_json(evaluation)), now, now,
            ),
        )
        conn.commit()

    _cache_keras_model(saved["weights_path"], model)
    record = get_model_record(model_id)
    ref = model_ref_from_record(record, model)
    ref["training_run_id"] = run_id
    ref["dataset_id"] = train_dataset_id

    final = {k: (v[-1] if v else None) for k, v in history.items()}
    metrics_out = {
        "task_type": task_type,
        "architecture": architecture_type,
        "epochs": epochs,
        "samples": n,
        "train_seconds": round(train_seconds, 3),
        "final_loss": final.get("loss"),
        "final_val_loss": final.get("val_loss"),
        "final": final,
        "history": history,
        "evaluation": evaluation,
        "split_info": split_info,
        "seed": seed,
        "model_id": model_id,
        "training_run_id": run_id,
        "training_dataset_id": train_dataset_id,
        "input_notes": notes,
    }
    return ref, sanitize_for_json(metrics_out)


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------
def regression_metrics(y_true: Any, y_pred: Any) -> Dict[str, Any]:
    """MSE, MAE, RMSE and coefficient of determination R^2 = 1 - SS_res / SS_tot (all elements)."""
    yt = sanitize_matrix(y_true).reshape(-1).astype(np.float64)
    yp = sanitize_matrix(y_pred).reshape(-1).astype(np.float64)
    if yt.size != yp.size:
        m = min(yt.size, yp.size)
        yt, yp = yt[:m], yp[:m]
    err = yt - yp
    mse = float(np.mean(err ** 2)) if err.size else 0.0
    mae = float(np.mean(np.abs(err))) if err.size else 0.0
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2)) if yt.size else 0.0
    r2 = (1.0 - ss_res / ss_tot) if ss_tot > 0 else (1.0 if ss_res == 0 else 0.0)
    return {
        "mse": round(mse, 6), "mae": round(mae, 6), "rmse": round(float(np.sqrt(mse)), 6),
        "r2": round(float(r2), 6), "n_values": int(yt.size),
    }


def classification_metrics(y_true_idx: np.ndarray, y_pred: np.ndarray, class_labels: Optional[List[str]] = None) -> Dict[str, Any]:
    """Accuracy and macro-averaged Precision / Recall / F1 (sklearn, zero_division=0)."""
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

    yp = np.asarray(y_pred)
    if yp.ndim > 1 and yp.shape[-1] > 1:
        pred_idx = np.argmax(yp.reshape(yp.shape[0], -1), axis=1)
    else:
        pred_idx = (yp.reshape(-1) > 0.5).astype(np.int64)
    yt = np.asarray(y_true_idx).astype(np.int64).reshape(-1)
    labels_present = sorted(set(yt.tolist()) | set(pred_idx.tolist()))
    p, r, f, _ = precision_recall_fscore_support(yt, pred_idx, labels=labels_present, average="macro", zero_division=0)
    cm = confusion_matrix(yt, pred_idx, labels=labels_present)
    names = [class_labels[i] if class_labels and i < len(class_labels) else str(i) for i in labels_present]
    return {
        "accuracy": round(float(accuracy_score(yt, pred_idx)), 6),
        "macro_precision": round(float(p), 6),
        "macro_recall": round(float(r), 6),
        "macro_f1": round(float(f), 6),
        "n_samples": int(len(yt)),
        "class_labels": names,
        "confusion_matrix": cm.tolist(),
    }


# --------------------------------------------------------------------------------------
# Predict / Evaluate
# --------------------------------------------------------------------------------------
def predict(
    model_input: Any,
    signals: Any,
    props: Dict[str, Any],
    channel_names: Optional[List[str]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    model_id = resolve_model_id(model_input, props)
    if not model_id:
        raise WorkflowModelError("Model Predict requires a connected Model or a model_id selection.")
    if signals is None:
        raise WorkflowModelError("Model Predict requires input signals.")
    model, record = load_keras_model(model_id)
    X, notes = prepare_model_input(model, signals, record=record, channel_names=channel_names)
    preds = batched_predict(model, X, to_int(props.get("batch_size"), 64))
    out = preds.reshape(preds.shape[0], -1)
    info = {"model_id": model_id, "model_name": record.get("name"), "input_shape": list(X.shape),
            "output_shape": list(preds.shape), "notes": notes}
    if record.get("task_type") == "classification" and out.shape[1] > 1:
        info["predicted_class_counts"] = {str(k): int(v) for k, v in zip(*np.unique(np.argmax(out, axis=1), return_counts=True))}
    return out, info


def evaluate(
    model_input: Any,
    signals: Any,
    labels: Any,
    props: Dict[str, Any],
    channel_names: Optional[List[str]] = None,
) -> Tuple[Dict[str, Any], np.ndarray]:
    model_id = resolve_model_id(model_input, props)
    if not model_id:
        raise WorkflowModelError("Model Evaluate requires a connected Model or a model_id selection.")
    if signals is None:
        raise WorkflowModelError("Model Evaluate requires input signals.")
    model, record = load_keras_model(model_id)
    X, notes = prepare_model_input(model, signals, record=record, channel_names=channel_names)
    preds = batched_predict(model, X, to_int(props.get("batch_size"), 64))
    n = X.shape[0]
    labels_arr = coerce_labels(labels, expected=n)
    task = str(props.get("task") or "auto").lower()
    record_task = str(record.get("task_type") or "").lower()

    if task == "auto":
        if is_reconstruction_model(model, record):
            task = "reconstruction"
        elif record_task == "regression" and labels_arr is not None:
            task = "regression"
        elif labels_arr is not None:
            task = "classification"
        else:
            raise WorkflowModelError(
                "Cannot evaluate a non-reconstruction model without labels: connect the 'labels' input."
            )

    if task == "reconstruction":
        metrics = regression_metrics(X.reshape(n, -1), preds.reshape(n, -1))
        per_sample_mse = np.mean((X.reshape(n, -1) - preds.reshape(n, -1)) ** 2, axis=1)
        metrics["per_sample_mse_mean"] = round(float(per_sample_mse.mean()), 6)
        metrics["per_sample_mse_max"] = round(float(per_sample_mse.max()), 6)
    elif task == "regression":
        if labels_arr is None:
            raise WorkflowModelError("Regression evaluation requires numeric labels.")
        metrics = regression_metrics(labels_arr.astype(np.float64), preds.reshape(n, -1)[:, 0])
    else:
        if labels_arr is None:
            raise WorkflowModelError("Classification evaluation requires labels.")
        summary = {}
        try:
            summary = json.loads(record.get("summary_json") or "{}")
        except Exception:
            summary = {}
        class_labels = summary.get("class_labels")
        try:
            y_idx, class_labels = encode_class_labels(labels_arr, class_labels)
        except WorkflowModelError:
            if class_labels:
                raise
            y_idx, class_labels = encode_class_labels(labels_arr)
        metrics = classification_metrics(y_idx, preds, class_labels)
        task = "classification"

    metrics.update({"task": task, "model_id": model_id, "model_name": record.get("name"), "n_samples": int(n),
                    "notes": notes})
    return sanitize_for_json(metrics), preds.reshape(n, -1)


# --------------------------------------------------------------------------------------
# Feature extraction
# --------------------------------------------------------------------------------------
def auto_select_layer(model: Any) -> str:
    """
    Picks the most informative embedding layer:
      1. a layer whose name hints at a latent code (latent/bottleneck/embedding/encoded/code)
      2. autoencoders: the non-input layer with the smallest flattened activation (bottleneck)
      3. classifiers: the last Dense / GlobalPooling / Flatten layer before the output layer
      4. fallback: penultimate layer
    """
    layers_ = [l for l in model.layers if l.__class__.__name__ != "InputLayer"]
    if not layers_:
        raise WorkflowModelError("Model has no layers to extract features from.")
    candidates = layers_[:-1] if len(layers_) > 1 else layers_

    for l in candidates:
        lname = l.name.lower()
        if any(h in lname for h in LATENT_NAME_HINTS):
            return l.name

    def flat_size(layer: Any) -> Optional[int]:
        try:
            shp = layer.output.shape
            dims = [d for d in tuple(shp)[1:]]
            if any(d is None for d in dims):
                return None
            return int(np.prod(dims)) if dims else 1
        except Exception:
            return None

    if is_reconstruction_model(model):
        sized = [(flat_size(l), i, l) for i, l in enumerate(candidates)]
        sized = [s for s in sized if s[0] is not None and s[2].__class__.__name__ not in ("Dropout", "Reshape")]
        if sized:
            return min(sized, key=lambda s: (s[0], s[1]))[2].name

    preferred = ("Dense", "GlobalAveragePooling1D", "GlobalMaxPooling1D", "GlobalAveragePooling2D",
                 "GlobalMaxPooling2D", "Flatten", "LSTM", "GRU", "Bidirectional")
    for l in reversed(candidates):
        if l.__class__.__name__ in preferred:
            return l.name
    for l in reversed(candidates):
        if l.__class__.__name__ not in ("Dropout", "SpatialDropout1D", "GaussianNoise", "GaussianDropout"):
            return l.name
    return candidates[-1].name


def extract_features(
    project_id: str,
    model_input: Any,
    signals: Any,
    props: Dict[str, Any],
    source_dataset_id: Optional[str] = None,
    labels: Any = None,
    sample_ids: Optional[List[str]] = None,
    node_id: str = "",
    channel_names: Optional[List[str]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Runs a sub-model up to `layer_name` (auto-selected if blank) and persists the features."""
    import keras

    model_id = resolve_model_id(model_input, props)
    if not model_id:
        raise WorkflowModelError("Feature Extractor requires a connected Model (Load Saved Model / Train Model) or a model_id.")
    if signals is None:
        raise WorkflowModelError("Feature Extractor requires input signals.")
    if isinstance(signals, dict) and ("data" in signals or "X_seq" in signals):
        source_dataset_id = source_dataset_id or signals.get("dataset_id")
        labels = labels if labels is not None else signals.get("labels")
        channel_names = channel_names or signals.get("channel_names")
        if signals.get("X_seq") is not None and getattr(signals["X_seq"], "ndim", 0) == 3:
            signals = signals["X_seq"]
        else:
            signals = signals["data"]

    model, record = load_keras_model(model_id)
    layer_name = str(props.get("layer_name") or "").strip()
    auto = False
    if not layer_name or layer_name.lower() in ("auto", "(auto)"):
        layer_name = auto_select_layer(model)
        auto = True
    try:
        target_layer = model.get_layer(layer_name)
    except ValueError:
        valid = [l.name for l in model.layers]
        raise WorkflowModelError(f"Layer '{layer_name}' not found. Available layers: {', '.join(valid)}")

    sub = keras.Model(inputs=model.inputs, outputs=target_layer.output)
    X, notes = prepare_model_input(model, signals, record=record, channel_names=channel_names)
    feats = batched_predict(sub, X, to_int(props.get("batch_size"), 32))
    n = feats.shape[0]
    flat = feats.reshape(n, -1) if feats.ndim > 1 else feats.reshape(-1, 1)

    info: Dict[str, Any] = {
        "model_id": model_id, "model_name": record.get("name"), "layer_name": layer_name, "auto_layer": auto,
        "shape": list(feats.shape), "feature_dim": int(flat.shape[1]), "notes": notes, "feature_id": None,
    }

    if to_bool(props.get("save_features"), True):
        dataset_id = source_dataset_id
        if not dataset_id:
            ds = persist_signal_dataset(project_id, signals, name=f"Workflow feature input {node_id}".strip(),
                                        labels=labels, sample_ids=sample_ids,
                                        extra_metadata={"workflow_node": node_id, "purpose": "feature_extractor"})
            dataset_id = ds["dataset_id"]
        feature_id = str(uuid.uuid4())
        dest_dir = FEATURES_DIR / project_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / f"{feature_id}.npz"
        save_dict: Dict[str, Any] = {"features": feats}
        lab = coerce_labels(labels, expected=n)
        if lab is not None:
            if lab.dtype.kind in "fiub":
                save_dict["labels"] = np.nan_to_num(lab.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            else:
                save_dict["labels"] = np.array([_clean_label_value(v) for v in lab], dtype=str)
        sids = sample_ids if sample_ids is not None and len(sample_ids) == n else None
        if sids is None and dataset_id:
            try:
                from app.services.data_manager import DataManager
                sids = DataManager.load_sample_ids(dataset_id, expected_count=n)
            except Exception:
                sids = None
        if sids is not None and len(sids) == n:
            save_dict["sample_ids"] = np.array([str(s) for s in sids], dtype=str)
        np.savez_compressed(str(dest_path), **save_dict)
        with get_db_connection() as conn:
            conn.execute(
                """
                INSERT INTO features (
                    id, project_id, model_id, dataset_id, layer_id,
                    file_path, shape_json, sample_count, feature_dim, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (feature_id, project_id, model_id, dataset_id, layer_name, str(dest_path),
                 json.dumps([int(d) for d in feats.shape]), int(n), int(flat.shape[1]), _now()),
            )
            conn.commit()
        info["feature_id"] = feature_id
        info["dataset_id"] = dataset_id
    return flat.astype(np.float32), sanitize_for_json(info)


# --------------------------------------------------------------------------------------
# Clustering
# --------------------------------------------------------------------------------------
CLUSTER_NODE_ALGOS = {
    "clustering_kmeans": "kmeans",
    "clustering_dbscan": "dbscan",
    "clustering_hdbscan": "hdbscan",
    "clustering_optics": "optics",
    "clustering_idec": "idec",
}


def internal_cluster_metrics(X: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
    """Density-based and partition clustering quality metrics on non-noise/all points."""
    from app.services.clustering_metrics import compute_clustering_quality_metrics

    labels_arr = np.asarray(labels)
    mask = labels_arr != -1
    uniq = np.unique(labels_arr[mask])
    metrics = compute_clustering_quality_metrics(
        eval_features=X,
        cluster_labels=labels_arr,
        ground_truth=None,
        algo_lower="",
        confidence=None,
        exclude_noise_silhouette=True,
    )
    return {
        "n_clusters": int(len(uniq)),
        "n_noise": int((~mask).sum()),
        **metrics,
    }


def _cluster_kwargs(algo: str, props: Dict[str, Any]) -> Dict[str, Any]:
    kw: Dict[str, Any] = {
        "standardize": to_bool(props.get("standardize"), True),
        "random_state": to_int(props.get("random_state"), 42),
    }
    if algo == "kmeans":
        kw["n_clusters"] = max(1, to_int(props.get("n_clusters"), 3))
    elif algo == "dbscan":
        kw["eps"] = max(1e-6, to_float(props.get("eps"), 0.5))
        kw["min_samples"] = max(1, to_int(props.get("min_samples"), 5))
    elif algo == "hdbscan":
        kw["min_cluster_size"] = max(2, to_int(props.get("min_cluster_size"), 5))
        ms = props.get("min_samples")
        kw["min_samples"] = to_int(ms, 0) or None
        kw["cluster_selection_epsilon"] = max(0.0, to_float(props.get("cluster_selection_epsilon"), 0.0))
        kw["cluster_selection_method"] = str(props.get("cluster_selection_method") or "eom")
    elif algo == "optics":
        kw["min_samples"] = max(2, to_int(props.get("min_samples"), 5))
        kw["xi"] = min(max(to_float(props.get("xi"), 0.05), 1e-4), 0.9999)
        me = to_float(props.get("max_eps"), 0.0)
        kw["max_eps"] = me if me > 0 else None
    elif algo == "idec":
        kw["n_clusters"] = max(2, to_int(props.get("n_clusters"), 5))
        kw["epochs"] = max(0, to_int(props.get("epochs"), 15))
        kw["pretrain_epochs"] = max(0, to_int(props.get("pretrain_epochs"), 5))
        kw["gamma"] = max(0.0, to_float(props.get("gamma"), 0.1))
    return kw


def _local_cluster(algo: str, X: np.ndarray, kw: Dict[str, Any]) -> np.ndarray:
    from sklearn.cluster import DBSCAN, HDBSCAN, KMeans, OPTICS

    n = X.shape[0]
    if algo == "kmeans":
        k = min(kw["n_clusters"], n)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return KMeans(n_clusters=k, random_state=kw["random_state"], n_init=10).fit_predict(X)
    if algo == "dbscan":
        return DBSCAN(eps=kw["eps"], min_samples=min(kw["min_samples"], n)).fit_predict(X)
    if algo == "hdbscan":
        from app.services.clustering_service import fit_predict_hdbscan_safe
        ms = kw.get("min_samples")
        return fit_predict_hdbscan_safe(
            X,
            min_cluster_size=min(kw["min_cluster_size"], n),
            min_samples=min(ms, n) if ms else None,
            cluster_selection_epsilon=kw["cluster_selection_epsilon"],
            cluster_selection_method=kw["cluster_selection_method"],
        )
    if algo == "optics":
        return OPTICS(min_samples=min(kw["min_samples"], n), xi=kw["xi"],
                      max_eps=kw["max_eps"] if kw.get("max_eps") else np.inf).fit_predict(X)
    raise WorkflowModelError(f"Algorithm '{algo}' requires a persisted run (save_run=True).")


def run_clustering(
    project_id: str,
    ntype: str,
    feat_input: Any,
    props: Dict[str, Any],
    input_meta: Optional[Dict[str, Any]] = None,
    model_input: Any = None,
    node_id: str = "",
) -> Dict[str, Any]:
    """
    Clusters a feature matrix given as ndarray or feature_id string.
    With save_run=True (default) the run is persisted through ClusteringService so it
    appears in Clustering & Analysis; otherwise it is computed in memory.
    """
    from app.services.clustering_service import ClusteringService
    from app.services.feature_extraction import FeatureExtractor

    algo = CLUSTER_NODE_ALGOS[ntype]
    meta = input_meta or {}
    kw = _cluster_kwargs(algo, props)
    save_run = to_bool(props.get("save_run"), True) or algo == "idec"
    if isinstance(feat_input, dict) and "data" in feat_input:
        meta = {**meta, "dataset_id": feat_input.get("dataset_id"), "labels": feat_input.get("labels")}
        feat_input = feat_input["data"]

    if algo == "idec":
        mid = resolve_model_id(model_input, props)
        if mid:
            kw["model_id"] = mid

    feature_id: Optional[str] = None
    X: Optional[np.ndarray] = None
    if isinstance(feat_input, str):
        feature_id = feat_input.strip()
    elif isinstance(feat_input, np.ndarray) or isinstance(feat_input, list):
        X = as_2d(np.asarray(feat_input))
        if meta.get("feature_id"):
            feature_id = str(meta["feature_id"])
    else:
        raise WorkflowModelError("Clustering requires a feature matrix (array) or a feature_id.")

    if save_run:
        if feature_id and algo != "idec":
            source_type, source_id = "features", feature_id
        else:
            if X is None:
                X, _, _ = FeatureExtractor.load_feature_matrix(feature_id)
            exact_ds = meta.get("dataset_id")
            if exact_ds and algo != "idec":
                source_type, source_id = "dataset", exact_ds
            else:
                ds = persist_signal_dataset(
                    project_id, X, name=f"Workflow {algo.upper()} input {node_id}".strip(),
                    labels=meta.get("labels"), sample_ids=meta.get("sample_ids"),
                    parent_dataset_id=meta.get("source_dataset_id"),
                    extra_metadata={"workflow_node": node_id, "purpose": f"clustering_{algo}"},
                )
                source_type, source_id = "dataset", ds["dataset_id"]
        params = {"n_clusters": kw.get("n_clusters", 3)}
        if algo == "idec":
            params.update({k: kw[k] for k in ("epochs", "pretrain_epochs", "gamma") if k in kw})
        res = ClusteringService.run_clustering(
            project_id=project_id, source_type=source_type, source_id=source_id, algorithm=algo,
            params=params, **{k: v for k, v in kw.items() if k not in ("n_clusters",)} if algo != "idec" else
            {k: v for k, v in kw.items() if k in ("standardize", "random_state", "model_id")},
        )
        points = res.get("points") or []
        labels = np.array([p.get("cluster", -1) for p in points], dtype=np.int64) if points else None
        if labels is None or len(labels) != res.get("num_samples"):
            from app.services.clustering_service import ClusteringService as CS
            detail = CS.get_clustering_detail(res["clustering_id"])
            labels = np.array([p.get("cluster", -1) for p in detail.get("points", [])], dtype=np.int64)
        metrics = res.get("metrics", {}) or {}
        return {
            "algorithm": algo,
            "labels": labels,
            "num_clusters": int(len(set(labels.tolist()) - {-1})) if labels is not None else 0,
            "cluster_distribution": res.get("cluster_distribution"),
            "metrics": {
                k: metrics.get(k)
                for k in (
                    "silhouette_score",
                    "silhouette_score_excl_noise",
                    "silhouette_score_incl_noise",
                    "davies_bouldin_index",
                    "calinski_harabasz_score",
                    "adjusted_rand_index",
                    "normalized_mutual_info",
                    "dbcv_score",
                    "cdbw_score",
                    "s_dbw_score",
                    "noise_ratio",
                    "dunn_index",
                    "xie_beni_index",
                    "pbm_index",
                    "inertia_wcss",
                    "mean_intra_distance",
                    "mean_cluster_confidence",
                )
                if k in metrics
            },
            "clustering_id": res.get("clustering_id"),
            "source_type": source_type,
            "source_id": source_id,
            "num_samples": res.get("num_samples"),
        }

    if X is None:
        X, _, _ = FeatureExtractor.load_feature_matrix(feature_id)
    X = as_2d(X)
    if X.shape[0] < 2:
        raise WorkflowModelError("Clustering requires at least 2 samples.")
    X_proc = X
    if kw["standardize"]:
        from sklearn.preprocessing import StandardScaler
        X_proc = np.nan_to_num(StandardScaler().fit_transform(X), nan=0.0, posinf=0.0, neginf=0.0)
    labels = np.asarray(_local_cluster(algo, X_proc, kw), dtype=np.int64)
    uniq, counts = np.unique(labels, return_counts=True)
    return {
        "algorithm": algo,
        "labels": labels,
        "num_clusters": int(len(set(uniq.tolist()) - {-1})),
        "cluster_distribution": {str(int(u)): int(c) for u, c in zip(uniq, counts)},
        "metrics": internal_cluster_metrics(X_proc, labels),
        "clustering_id": None,
        "num_samples": int(X.shape[0]),
    }
