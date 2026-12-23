import copy
import inspect
import json
import math
import re
from typing import Dict, List, Any, Optional, Tuple, Union
from collections import defaultdict, deque
import numpy as np
import tensorflow as tf
import keras
from keras import layers, ops, models


class KerasGraphError(Exception):
    """Raised when Keras node graph structure or tensor shape is invalid."""
    pass


# Custom Positional Encoding Layer for 1D/Transformer Signals
@keras.saving.register_keras_serializable(package="signalml")
class PositionalEncoding(layers.Layer):
    def __init__(self, d_model: int, max_len: int = 5000, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.max_len = max_len
        
        pe = np.zeros((max_len, d_model), dtype=np.float32)
        position = np.arange(0, max_len, dtype=np.float32)[:, np.newaxis]
        div_term = np.exp(np.arange(0, d_model, 2, dtype=np.float32) * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = np.sin(position * div_term)
        pe[:, 1::2] = np.cos(position * div_term)
        self.pe = tf.constant(pe[np.newaxis, ...], dtype=tf.float32)

    def call(self, inputs):
        seq_len = tf.shape(inputs)[1]
        return inputs + self.pe[:, :seq_len, :]

    def get_config(self):
        config = super().get_config()
        config.update({"d_model": self.d_model, "max_len": self.max_len})
        return config


# Custom Clustering Layer for IDEC / DEC with Student's t-distribution
@keras.saving.register_keras_serializable(package="signalml")
class ClusteringLayer(layers.Layer):
    """
    IDEC / DEC Clustering Layer:
    Transforms latent embedding space into soft cluster assignment probabilities (q_ij)
    using Student's t-distribution kernel.
    """
    def __init__(self, n_clusters: int = 10, alpha: float = 1.0, initial_weights: Any = None, **kwargs):
        super().__init__(**kwargs)
        self.n_clusters = int(n_clusters)
        self.alpha = float(alpha)
        self.initial_weights = initial_weights

    def build(self, input_shape):
        input_dim = int(input_shape[-1])
        self.clusters = self.add_weight(
            shape=(self.n_clusters, input_dim),
            initializer="glorot_uniform",
            trainable=True,
            name="clusters"
        )
        if self.initial_weights is not None:
            self.clusters.assign(self.initial_weights)
        super().build(input_shape)

    def call(self, inputs):
        # inputs shape: (batch_size, input_dim)
        # self.clusters shape: (n_clusters, input_dim)
        # q_ij = (1 + ||z_i - mu_j||^2 / alpha) ** -((alpha + 1) / 2) / sum(...)
        expanded_inputs = ops.expand_dims(inputs, axis=1)
        expanded_clusters = ops.expand_dims(self.clusters, axis=0)
        dist_sq = ops.sum(ops.square(expanded_inputs - expanded_clusters), axis=-1)

        q = 1.0 / (1.0 + (dist_sq / self.alpha))
        q = ops.power(q, (self.alpha + 1.0) / 2.0)
        q = q / ops.maximum(ops.sum(q, axis=-1, keepdims=True), 1e-10)
        q = ops.clip(q, 1e-7, 1.0 - 1e-7)
        return q

    def compute_output_shape(self, input_shape):
        return (input_shape[0], self.n_clusters)

    def get_config(self):
        config = super().get_config()
        config.update({
            "n_clusters": self.n_clusters,
            "alpha": self.alpha
        })
        return config


# Default Custom Layer Template with Turkish comments
DEFAULT_CUSTOM_LAYER_TEMPLATE = '''import keras
from keras import layers, ops

@keras.saving.register_keras_serializable(package="signalml")
class CustomSignalLayer(layers.Layer):
    """
    SignalML Özel Katman Şablonu (Keras 3 / TensorFlow Uyumlu)

    Bu sınıf, özel sinyal işleme veya derin öğrenme katmanları oluşturmak için
    standart Keras Layer arayüzünü uygular.
    """
    def __init__(self, units: int = 32, activation: str = "relu", **kwargs):
        # __init__: Katman hiperparametrelerini tanımlar ve başlatır.
        super().__init__(**kwargs)
        self.units = int(units)
        self.activation = keras.activations.get(activation)

    def build(self, input_shape):
        # build: Giriş tensörünün şekline (input_shape) göre eğitilebilir ağırlıkları (weights) oluşturur.
        input_dim = int(input_shape[-1])
        self.w = self.add_weight(
            shape=(input_dim, self.units),
            initializer="glorot_uniform",
            trainable=True,
            name="kernel"
        )
        self.b = self.add_weight(
            shape=(self.units,),
            initializer="zeros",
            trainable=True,
            name="bias"
        )
        super().build(input_shape)

    def call(self, inputs):
        # call: İleri yönlü hesaplamayı (forward pass) Keras ops ile tensörler üzerinde icra eder.
        output = ops.matmul(inputs, self.w) + self.b
        if self.activation is not None:
            output = self.activation(output)
        return output

    def compute_output_shape(self, input_shape):
        # compute_output_shape: Katmanın üreteceği çıktı tensörünün boyutunu döndürür.
        return (input_shape[0], self.units)

    def get_config(self):
        # get_config: Modelin diske kaydedilmesi (.keras / .h5) ve tekrar serileştirilebilmesi için gereklidir.
        config = super().get_config()
        config.update({
            "units": self.units,
            "activation": keras.activations.serialize(self.activation)
        })
        return config
'''


@keras.saving.register_keras_serializable(package="signalml")
class CustomSignalLayer(layers.Layer):
    """SignalML default custom layer implementation."""
    def __init__(self, units: int = 32, activation: str = "relu", **kwargs):
        super().__init__(**kwargs)
        self.units = int(units)
        self.activation = keras.activations.get(activation)

    def build(self, input_shape):
        input_dim = int(input_shape[-1])
        self.w = self.add_weight(
            shape=(input_dim, self.units),
            initializer="glorot_uniform",
            trainable=True,
            name="kernel"
        )
        self.b = self.add_weight(
            shape=(self.units,),
            initializer="zeros",
            trainable=True,
            name="bias"
        )
        super().build(input_shape)

    def call(self, inputs):
        output = ops.matmul(inputs, self.w) + self.b
        if self.activation is not None:
            output = self.activation(output)
        return output

    def compute_output_shape(self, input_shape):
        return (input_shape[0], self.units)

    def get_config(self):
        config = super().get_config()
        config.update({
            "units": self.units,
            "activation": keras.activations.serialize(self.activation)
        })
        return config


class KerasModelBuilder:
    MERGE_LAYER_CLASSES: Dict[str, str] = {
        "concatenate": "Concatenate",
        "add": "Add",
        "subtract": "Subtract",
        "multiply": "Multiply",
        "average": "Average",
        "maximum": "Maximum",
        "minimum": "Minimum",
        "dot": "Dot",
    }

    ATTENTION_MULTI_INPUT_TYPES: set = {
        "multiheadattention",
        "mha",
        "attention",
        "additiveattention",
    }

    CANONICAL_NODE_TYPES: Dict[str, Tuple[str, str]] = {
        "input": ("keras/input", "Input"),
        "inputlayer": ("keras/input", "Input"),
        "output": ("keras/output", "Model Output"),
        "modeloutput": ("keras/output", "Model Output"),
        "dense": ("keras/dense", "Dense"),
        "activation": ("keras/activation", "Activation"),
        "embedding": ("keras/embedding", "Embedding"),
        "identity": ("keras/identity", "Identity"),
        "leakyrelu": ("keras/leaky_relu", "LeakyReLU"),
        "elu": ("keras/elu", "ELU"),
        "prelu": ("keras/prelu", "PReLU"),
        "softmax": ("keras/softmax", "Softmax"),
        "flatten": ("keras/flatten", "Flatten"),
        "reshape": ("keras/reshape", "Reshape"),
        "permute": ("keras/permute", "Permute"),
        "repeatvector": ("keras/repeat_vector", "RepeatVector"),
        "masking": ("keras/masking", "Masking"),
        "dropout": ("keras/dropout", "Dropout"),
        "spatialdropout1d": ("keras/spatial_dropout1d", "SpatialDropout1D"),
        "spatialdropout2d": ("keras/spatial_dropout2d", "SpatialDropout2D"),
        "gaussiannoise": ("keras/gaussian_noise", "GaussianNoise"),
        "gaussiandropout": ("keras/gaussian_dropout", "GaussianDropout"),
        "batchnormalization": ("keras/batchnorm", "BatchNormalization"),
        "batchnorm": ("keras/batchnorm", "BatchNormalization"),
        "bn": ("keras/batchnorm", "BatchNormalization"),
        "layernormalization": ("keras/layernorm", "LayerNormalization"),
        "layernorm": ("keras/layernorm", "LayerNormalization"),
        "ln": ("keras/layernorm", "LayerNormalization"),
        "groupnormalization": ("keras/group_norm", "GroupNormalization"),
        "groupnorm": ("keras/group_norm", "GroupNormalization"),
        "unitnormalization": ("keras/unitnorm", "UnitNormalization"),
        "unitnorm": ("keras/unitnorm", "UnitNormalization"),
        "conv1d": ("keras/conv1d", "Conv1D"),
        "conv1dtranspose": ("keras/conv1dtranspose", "Conv1DTranspose"),
        "deconv1d": ("keras/conv1dtranspose", "Conv1DTranspose"),
        "separableconv1d": ("keras/separable_conv1d", "SeparableConv1D"),
        "depthwiseconv1d": ("keras/depthwise_conv1d", "DepthwiseConv1D"),
        "upsampling1d": ("keras/upsampling1d", "UpSampling1D"),
        "zeropadding1d": ("keras/zeropadding1d", "ZeroPadding1D"),
        "zeropadding": ("keras/zeropadding1d", "ZeroPadding1D"),
        "cropping1d": ("keras/cropping1d", "Cropping1D"),
        "maxpooling1d": ("keras/maxpooling1d", "MaxPooling1D"),
        "maxpool1d": ("keras/maxpooling1d", "MaxPooling1D"),
        "averagepooling1d": ("keras/averagepooling1d", "AveragePooling1D"),
        "avgpooling1d": ("keras/averagepooling1d", "AveragePooling1D"),
        "avgpool1d": ("keras/averagepooling1d", "AveragePooling1D"),
        "globalmaxpooling1d": ("keras/global_maxpooling1d", "GlobalMaxPooling1D"),
        "globalmaxpool1d": ("keras/global_maxpooling1d", "GlobalMaxPooling1D"),
        "globalaveragepooling1d": ("keras/global_averagepooling1d", "GlobalAveragePooling1D"),
        "globalavgpooling1d": ("keras/global_averagepooling1d", "GlobalAveragePooling1D"),
        "globalavgpool1d": ("keras/global_averagepooling1d", "GlobalAveragePooling1D"),
        "conv2d": ("keras/conv2d", "Conv2D"),
        "conv2dtranspose": ("keras/conv2d_transpose", "Conv2DTranspose"),
        "deconv2d": ("keras/conv2d_transpose", "Conv2DTranspose"),
        "separableconv2d": ("keras/separable_conv2d", "SeparableConv2D"),
        "depthwiseconv2d": ("keras/depthwise_conv2d", "DepthwiseConv2D"),
        "upsampling2d": ("keras/upsampling2d", "UpSampling2D"),
        "zeropadding2d": ("keras/zeropadding2d", "ZeroPadding2D"),
        "cropping2d": ("keras/cropping2d", "Cropping2D"),
        "maxpooling2d": ("keras/maxpooling2d", "MaxPooling2D"),
        "maxpool2d": ("keras/maxpooling2d", "MaxPooling2D"),
        "averagepooling2d": ("keras/averagepooling2d", "AveragePooling2D"),
        "avgpooling2d": ("keras/averagepooling2d", "AveragePooling2D"),
        "avgpool2d": ("keras/averagepooling2d", "AveragePooling2D"),
        "globalmaxpooling2d": ("keras/global_maxpooling2d", "GlobalMaxPooling2D"),
        "globalmaxpool2d": ("keras/global_maxpooling2d", "GlobalMaxPooling2D"),
        "globalaveragepooling2d": ("keras/global_averagepooling2d", "GlobalAveragePooling2D"),
        "globalavgpooling2d": ("keras/global_averagepooling2d", "GlobalAveragePooling2D"),
        "globalavgpool2d": ("keras/global_averagepooling2d", "GlobalAveragePooling2D"),
        "simplernn": ("keras/simplernn", "SimpleRNN"),
        "lstm": ("keras/lstm", "LSTM"),
        "gru": ("keras/gru", "GRU"),
        "bidirectional": ("keras/bidirectional", "Bidirectional"),
        "timedistributed": ("keras/timedistributed", "TimeDistributed"),
        "multiheadattention": ("keras/multihead_attention", "MultiHeadAttention"),
        "mha": ("keras/multihead_attention", "MultiHeadAttention"),
        "attention": ("keras/attention", "Attention"),
        "additiveattention": ("keras/additive_attention", "AdditiveAttention"),
        "positionalencoding": ("keras/positional_encoding", "PositionalEncoding"),
        "concatenate": ("keras/concatenate", "Concatenate"),
        "add": ("keras/add", "Add"),
        "subtract": ("keras/subtract", "Subtract"),
        "multiply": ("keras/multiply", "Multiply"),
        "average": ("keras/average", "Average"),
        "maximum": ("keras/maximum", "Maximum"),
        "minimum": ("keras/minimum", "Minimum"),
        "dot": ("keras/dot", "Dot"),
        "clustering": ("keras/clustering", "ClusteringLayer (IDEC)"),
        "clusteringlayer": ("keras/clustering", "ClusteringLayer (IDEC)"),
        "customlayer": ("keras/custom_layer", "Custom Layer"),
        "customsignallayer": ("keras/custom_layer", "Custom Layer"),
    }

    @staticmethod
    def _parse_int_or_tuple(val: Any, default: Union[int, Tuple[int, ...]] = 2) -> Union[int, Tuple[int, ...]]:
        """Parses an integer or comma-separated/iterable pair of integers for kernel, pool, stride, or padding args."""
        if val is None or val == "":
            return default
        if isinstance(val, bool):
            return default
        if isinstance(val, (int, np.integer)):
            return int(val)
        if isinstance(val, (list, tuple)):
            parts = [int(x) for x in val]
            if len(parts) == 1:
                return parts[0]
            return tuple(parts) if parts else default
        if isinstance(val, str):
            parts = [int(s.strip()) for s in val.split(",") if s.strip()]
            if len(parts) == 1:
                return parts[0]
            return tuple(parts) if parts else default
        return int(val)

    @staticmethod
    def _parse_dims_tuple(val: Any, default: Tuple[int, ...] = (2, 1)) -> Tuple[int, ...]:
        """Parses a tuple of integer axis dimensions (e.g., '2, 1' -> (2, 1)) for Permute."""
        if val is None or val == "":
            return default
        if isinstance(val, (list, tuple)):
            parts = tuple(int(x) for x in val)
            return parts if parts else default
        if isinstance(val, str):
            parts = tuple(int(s.strip()) for s in val.split(",") if s.strip())
            return parts if parts else default
        return (int(val),)

    @staticmethod
    def _parse_cropping2d(val: Any, default: Union[int, Tuple[int, int], Tuple[Tuple[int, int], Tuple[int, int]]] = (1, 1)) -> Any:
        """Parses Cropping2D cropping specification from int, 2-tuple, 4-tuple, or nested 2x2 tuple."""
        if val is None or val == "":
            return default
        if isinstance(val, (int, np.integer)):
            return int(val)
        if isinstance(val, (list, tuple)):
            if len(val) == 2 and all(isinstance(x, (list, tuple)) for x in val):
                return (tuple(int(a) for a in val[0]), tuple(int(b) for b in val[1]))
            parts = [int(x) for x in val]
            if len(parts) == 1:
                return parts[0]
            if len(parts) == 2:
                return (parts[0], parts[1])
            if len(parts) == 4:
                return ((parts[0], parts[1]), (parts[2], parts[3]))
        if isinstance(val, str):
            parts = [int(s.strip()) for s in val.split(",") if s.strip()]
            if len(parts) == 1:
                return parts[0]
            if len(parts) == 2:
                return (parts[0], parts[1])
            if len(parts) == 4:
                return ((parts[0], parts[1]), (parts[2], parts[3]))
        return default

    @staticmethod
    def _resolve_custom_layer(props: Dict[str, Any]) -> Tuple[type, Dict[str, Any]]:
        """
        Compiles custom layer code (if provided), resolves the target layers.Layer subclass,
        and filters constructor kwargs via inspect.signature to avoid dropping valid args.
        """
        code = props.get("code")
        class_name = str(props.get("class_name", "CustomSignalLayer") or "CustomSignalLayer").strip()

        if code and str(code).strip():
            from app.core.security import safe_exec_custom_layer
            scope: Dict[str, Any] = {"keras": keras, "layers": layers, "ops": ops, "tf": tf, "np": np}
            try:
                safe_exec_custom_layer(code, scope)
            except Exception as ex:
                raise KerasGraphError(f"Error compiling custom layer code: {str(ex)}")

            layer_cls = scope.get(class_name)
            if not (isinstance(layer_cls, type) and issubclass(layer_cls, layers.Layer)):
                candidates = [
                    v for v in scope.values()
                    if isinstance(v, type)
                    and issubclass(v, layers.Layer)
                    and v is not layers.Layer
                    and v is not CustomSignalLayer
                    and not getattr(v, "__module__", "").startswith(("keras.", "tensorflow."))
                ]
                if not candidates:
                    raise KerasGraphError(
                        f"Custom layer class '{class_name}' not found in provided code and no layers.Layer subclass was defined."
                    )
                layer_cls = candidates[-1]
        else:
            layer_cls = CustomSignalLayer

        sig = inspect.signature(layer_cls.__init__)
        accepted_params = {
            p_name for p_name, p in sig.parameters.items()
            if p_name != "self"
            and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        }
        excluded = {"code", "class_name", "type", "name", "custom_name", "trainable"}
        filtered_kwargs = {
            k: v for k, v in props.items()
            if k in accepted_params and k not in excluded
        }
        return layer_cls, filtered_kwargs

    @staticmethod
    def coerce_bool(val: Any, default: bool = False) -> bool:
        """Robust boolean coercion handling strings like 'false', '0', 'no', 'true', etc."""
        if val is None:
            return default
        if isinstance(val, bool):
            return val
        if isinstance(val, (int, float)):
            return bool(val)
        if isinstance(val, str):
            s = val.strip().lower()
            if s in ("false", "0", "no", "off", "none", ""):
                return False
            if s in ("true", "1", "yes", "on"):
                return True
        return bool(val)

    @staticmethod
    def _parse_slot_index(raw_slot: Any, default: int = 0, slot_defs: Optional[List[Dict[str, Any]]] = None) -> int:
        """Parses a numeric or named LiteGraph slot reference into a non-negative integer index."""
        if raw_slot is None or isinstance(raw_slot, bool):
            return default
        if isinstance(raw_slot, (int, np.integer)):
            return max(0, int(raw_slot))
        if isinstance(raw_slot, float) and math.isfinite(raw_slot):
            return max(0, int(raw_slot))
        if isinstance(raw_slot, str):
            s = raw_slot.strip()
            if not s:
                return default
            if s.isdigit():
                return max(0, int(s))
            s_lower = s.lower()
            if slot_defs:
                for idx, sdef in enumerate(slot_defs):
                    if isinstance(sdef, dict) and str(sdef.get("name", "")).strip().lower() == s_lower:
                        return idx
            if s_lower == "query":
                return 0
            if s_lower in ("value", "key"):
                return 1
            m_in = re.match(r"^(?:in|input)[_-]?(\d+)$", s_lower)
            if m_in:
                num = int(m_in.group(1))
                return max(0, num - 1) if num >= 1 else 0
            m_slot = re.match(r"^(?:slot|port)[_-]?(\d+)$", s_lower)
            if m_slot:
                return max(0, int(m_slot.group(1)))
        return default

    @staticmethod
    def _try_parse_positive_int(val: Any) -> Optional[int]:
        """Returns a positive integer (> 0) if val represents one, otherwise None."""
        if isinstance(val, bool) or val is None:
            return None
        if isinstance(val, (int, np.integer)):
            iv = int(val)
            return iv if iv > 0 else None
        if isinstance(val, str):
            s = val.strip()
            if s.isdigit():
                iv = int(s)
                return iv if iv > 0 else None
        return None

    @staticmethod
    def parse_graph(graph_data: Dict[str, Any]) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
        """Parses and normalizes nodes and links from graph payload."""
        if not isinstance(graph_data, dict):
            return {}, []
        if "nodes" not in graph_data and isinstance(graph_data.get("graph"), dict):
            graph_data = graph_data["graph"]

        raw_nodes = graph_data.get("nodes", [])
        if isinstance(raw_nodes, dict):
            raw_nodes = list(raw_nodes.values())
        elif not isinstance(raw_nodes, list):
            raw_nodes = []

        raw_links = graph_data.get("links")
        if not raw_links:
            raw_links = graph_data.get("edges")
        if not raw_links:
            raw_links = graph_data.get("connections", [])
        if isinstance(raw_links, dict):
            raw_links = list(raw_links.values())
        elif not isinstance(raw_links, list):
            raw_links = []

        nodes_by_id = {}
        for n in raw_nodes:
            if isinstance(n, dict) and n.get("id") is not None:
                nid = str(n.get("id"))
                nodes_by_id[nid] = n

        links = []
        for l in raw_links:
            if isinstance(l, (list, tuple)) and len(l) >= 5:
                # LiteGraph link: [id, origin_id, origin_slot, target_id, target_slot, type]
                orig_id = str(l[1])
                targ_id = str(l[3])
                orig_node = nodes_by_id.get(orig_id, {})
                targ_node = nodes_by_id.get(targ_id, {})
                links.append({
                    "id": str(l[0]) if l[0] is not None else "",
                    "origin_id": orig_id,
                    "origin_slot": KerasModelBuilder._parse_slot_index(l[2], 0, orig_node.get("outputs")),
                    "target_id": targ_id,
                    "target_slot": KerasModelBuilder._parse_slot_index(l[4], 0, targ_node.get("inputs")),
                    "type": str(l[5]) if len(l) > 5 and l[5] else "Tensor",
                })
            elif isinstance(l, dict):
                orig_id = l.get(
                    "origin_id",
                    l.get("source", l.get("source_id", l.get("from", l.get("from_id", l.get("src"))))),
                )
                targ_id = l.get(
                    "target_id",
                    l.get("target", l.get("to", l.get("to_id", l.get("dst")))),
                )
                if orig_id is None or targ_id is None:
                    continue
                orig_id_str = str(orig_id)
                targ_id_str = str(targ_id)
                orig_node = nodes_by_id.get(orig_id_str, {})
                targ_node = nodes_by_id.get(targ_id_str, {})
                raw_orig_slot = l.get(
                    "origin_slot",
                    l.get("source_slot", l.get("from_slot", l.get("source_port", l.get("from_port", l.get("sourceHandle", 0))))),
                )
                raw_targ_slot = l.get(
                    "target_slot",
                    l.get("to_slot", l.get("target_port", l.get("to_port", l.get("targetHandle", 0)))),
                )
                links.append({
                    "id": str(l.get("id", "")) if l.get("id") is not None else "",
                    "origin_id": orig_id_str,
                    "origin_slot": KerasModelBuilder._parse_slot_index(raw_orig_slot, 0, orig_node.get("outputs")),
                    "target_id": targ_id_str,
                    "target_slot": KerasModelBuilder._parse_slot_index(raw_targ_slot, 0, targ_node.get("inputs")),
                    "type": str(l.get("type") or "Tensor"),
                })

        return nodes_by_id, links

    @classmethod
    def normalize_litegraph(cls, graph_data: Any) -> Dict[str, Any]:
        """
        Normalizes any accepted Keras graph payload (full LiteGraph, minimal MCP JSON,
        edges/connections aliases, dict links, string node/link IDs, missing slots or coordinates)
        into a canonical, fully wired NNBuilder/LiteGraph JSON structure where:
        - Every node has a positive integer ID, canonical 'keras/<type>' type, valid pos/size,
          and populated inputs[slot].link / outputs[slot].links references.
        - Every link is a 6-tuple [link_id, origin_id, origin_slot, target_id, target_slot, "Tensor"]
          with positive integer IDs and conflict-free target slots on multi-input layers.
        - last_node_id and last_link_id match the maximum node/link IDs.
        Never mutates the caller's input dictionary.
        """
        if not isinstance(graph_data, dict):
            return {
                "last_node_id": 0,
                "last_link_id": 0,
                "nodes": [],
                "links": [],
                "groups": [],
                "config": {},
                "extra": {},
                "version": 0.4,
                "flowMode": "lr",
            }

        data = copy.deepcopy(graph_data)
        if "nodes" not in data and isinstance(data.get("graph"), dict) and "nodes" in data["graph"]:
            data = data["graph"]

        raw_nodes = data.get("nodes", [])
        if isinstance(raw_nodes, dict):
            raw_nodes = list(raw_nodes.values())
        elif not isinstance(raw_nodes, list):
            raw_nodes = []
        raw_nodes = [n for n in raw_nodes if isinstance(n, dict)]

        _, parsed_links = cls.parse_graph(data)

        # 1. Assign unique positive integer node IDs (preserving existing valid positive ints)
        used_node_ids: set = set()
        preliminary_ids: List[Optional[int]] = []
        for n in raw_nodes:
            pid = cls._try_parse_positive_int(n.get("id"))
            if pid is not None and pid not in used_node_ids:
                used_node_ids.add(pid)
                preliminary_ids.append(pid)
            else:
                preliminary_ids.append(None)

        next_node_id = 1
        old_to_new_id: Dict[str, int] = {}
        norm_nodes: List[Dict[str, Any]] = []
        norm_nodes_by_id: Dict[int, Dict[str, Any]] = {}
        clean_type_by_id: Dict[int, str] = {}
        had_valid_pos: Dict[int, bool] = {}

        for idx, raw_n in enumerate(raw_nodes):
            new_id = preliminary_ids[idx]
            if new_id is None:
                while next_node_id in used_node_ids:
                    next_node_id += 1
                new_id = next_node_id
                used_node_ids.add(new_id)
                next_node_id += 1

            raw_id = raw_n.get("id")
            if raw_id is not None:
                old_to_new_id[str(raw_id)] = new_id

            raw_type = str(raw_n.get("type", "") or "").strip()
            clean_ntype = cls.clean_node_type(raw_type)
            canonical_entry = cls.CANONICAL_NODE_TYPES.get(clean_ntype)
            if canonical_entry:
                canonical_type, default_title = canonical_entry
            else:
                canonical_type = raw_type if "/" in raw_type or not raw_type else f"keras/{raw_type.lower()}"
                default_title = raw_type or f"Node {new_id}"

            props = raw_n.get("properties")
            props = dict(props) if isinstance(props, dict) else {}

            title = raw_n.get("title")
            if not isinstance(title, str) or not title.strip():
                title = default_title

            raw_pos = raw_n.get("pos")
            pos_valid = (
                isinstance(raw_pos, (list, tuple))
                and len(raw_pos) >= 2
                and not isinstance(raw_pos[0], bool)
                and not isinstance(raw_pos[1], bool)
                and isinstance(raw_pos[0], (int, float, np.number))
                and isinstance(raw_pos[1], (int, float, np.number))
                and math.isfinite(float(raw_pos[0]))
                and math.isfinite(float(raw_pos[1]))
            )
            had_valid_pos[new_id] = pos_valid
            pos_val = [int(round(float(raw_pos[0]))), int(round(float(raw_pos[1])))] if pos_valid else None

            raw_size = raw_n.get("size")
            size_valid = (
                isinstance(raw_size, (list, tuple))
                and len(raw_size) >= 2
                and not isinstance(raw_size[0], bool)
                and not isinstance(raw_size[1], bool)
                and isinstance(raw_size[0], (int, float, np.number))
                and isinstance(raw_size[1], (int, float, np.number))
                and float(raw_size[0]) > 0
                and float(raw_size[1]) > 0
            )
            default_height = max(60, 50 + len(props) * 20)
            size_val = (
                [int(round(float(raw_size[0]))), int(round(float(raw_size[1])))]
                if size_valid
                else [180, default_height]
            )

            node_copy = {
                k: v
                for k, v in raw_n.items()
                if k not in ("id", "type", "title", "pos", "size", "properties", "inputs", "outputs", "flags", "mode")
            }
            node_copy.update({
                "id": new_id,
                "type": canonical_type,
                "title": title,
                "pos": pos_val,
                "size": size_val,
                "flags": dict(raw_n["flags"]) if isinstance(raw_n.get("flags"), dict) else {},
                "mode": int(raw_n["mode"]) if isinstance(raw_n.get("mode"), (int, np.integer)) and not isinstance(raw_n.get("mode"), bool) else 0,
                "properties": props,
                "_raw_inputs": raw_n.get("inputs") if isinstance(raw_n.get("inputs"), list) else None,
                "_raw_outputs": raw_n.get("outputs") if isinstance(raw_n.get("outputs"), list) else None,
            })

            norm_nodes.append(node_copy)
            norm_nodes_by_id[new_id] = node_copy
            clean_type_by_id[new_id] = clean_ntype

        # 2. Normalize links: remap IDs, resolve slot collisions on multi-input nodes, assign positive int link IDs
        used_link_ids: set = set()
        used_target_slots: Dict[int, set] = defaultdict(set)
        norm_links: List[List[Any]] = []

        valid_parsed_links = []
        for l in parsed_links:
            orig_id = old_to_new_id.get(l["origin_id"])
            targ_id = old_to_new_id.get(l["target_id"])
            if orig_id is None or targ_id is None:
                continue
            valid_parsed_links.append((l, orig_id, targ_id))

        preliminary_link_ids: List[Optional[int]] = []
        for l, _, _ in valid_parsed_links:
            plid = cls._try_parse_positive_int(l.get("id"))
            if plid is not None and plid not in used_link_ids:
                used_link_ids.add(plid)
                preliminary_link_ids.append(plid)
            else:
                preliminary_link_ids.append(None)

        next_link_id = 1
        max_target_slot_by_node: Dict[int, int] = defaultdict(lambda: -1)
        max_origin_slot_by_node: Dict[int, int] = defaultdict(lambda: -1)

        for idx, (l, orig_id, targ_id) in enumerate(valid_parsed_links):
            lid = preliminary_link_ids[idx]
            if lid is None:
                while next_link_id in used_link_ids:
                    next_link_id += 1
                lid = next_link_id
                used_link_ids.add(lid)
                next_link_id += 1

            orig_clean = clean_type_by_id.get(orig_id, "")
            targ_clean = clean_type_by_id.get(targ_id, "")
            is_multi_input = (
                targ_clean in cls.MERGE_LAYER_CLASSES
                or targ_clean in cls.ATTENTION_MULTI_INPUT_TYPES
            )

            raw_orig_outputs = norm_nodes_by_id[orig_id].get("_raw_outputs") or []
            orig_slot = max(0, int(l.get("origin_slot", 0)))
            if orig_clean not in ("output", "modeloutput") and len(raw_orig_outputs) <= 1:
                orig_slot = 0

            targ_slot = max(0, int(l.get("target_slot", 0)))
            if is_multi_input:
                if targ_slot in used_target_slots[targ_id]:
                    candidate = 0
                    while candidate in used_target_slots[targ_id]:
                        candidate += 1
                    targ_slot = candidate
                used_target_slots[targ_id].add(targ_slot)
            else:
                raw_targ_inputs = norm_nodes_by_id[targ_id].get("_raw_inputs") or []
                if len(raw_targ_inputs) <= 1:
                    targ_slot = 0
                used_target_slots[targ_id].add(targ_slot)

            link_type = str(l.get("type") or "Tensor")
            norm_links.append([lid, orig_id, orig_slot, targ_id, targ_slot, link_type])
            if targ_slot > max_target_slot_by_node[targ_id]:
                max_target_slot_by_node[targ_id] = targ_slot
            if orig_slot > max_origin_slot_by_node[orig_id]:
                max_origin_slot_by_node[orig_id] = orig_slot

        # 3. Build canonical inputs/outputs slots on every node and wire link IDs bidirectionally
        for n in norm_nodes:
            nid = n["id"]
            clean_ntype = clean_type_by_id.get(nid, "")
            raw_inputs = n.pop("_raw_inputs", None) or []
            raw_outputs = n.pop("_raw_outputs", None) or []
            needed_in = max_target_slot_by_node[nid] + 1
            needed_out = max_origin_slot_by_node[nid] + 1

            # Build inputs
            if clean_ntype in ("input", "inputlayer") and needed_in <= 0:
                inputs_list: List[Dict[str, Any]] = []
            elif clean_ntype in cls.ATTENTION_MULTI_INPUT_TYPES:
                base_names = ["query", "value"]
                count = max(2, len(raw_inputs), needed_in)
                inputs_list = []
                for i in range(count):
                    existing = dict(raw_inputs[i]) if i < len(raw_inputs) and isinstance(raw_inputs[i], dict) else {}
                    default_name = base_names[i] if i < len(base_names) else f"in{i + 1}"
                    existing["name"] = existing.get("name") or default_name
                    existing["type"] = existing.get("type") or "Tensor"
                    existing["link"] = None
                    inputs_list.append(existing)
            elif clean_ntype in cls.MERGE_LAYER_CLASSES:
                count = max(2, len(raw_inputs), needed_in)
                inputs_list = []
                for i in range(count):
                    existing = dict(raw_inputs[i]) if i < len(raw_inputs) and isinstance(raw_inputs[i], dict) else {}
                    existing["name"] = existing.get("name") or f"in{i + 1}"
                    existing["type"] = existing.get("type") or "Tensor"
                    existing["link"] = None
                    inputs_list.append(existing)
                n["size"][1] = max(n["size"][1], 40 + count * 24)
            else:
                count = max(1, len(raw_inputs), needed_in)
                inputs_list = []
                for i in range(count):
                    existing = dict(raw_inputs[i]) if i < len(raw_inputs) and isinstance(raw_inputs[i], dict) else {}
                    default_name = "in" if count == 1 else f"in{i + 1}"
                    existing["name"] = existing.get("name") or default_name
                    existing["type"] = existing.get("type") or "Tensor"
                    existing["link"] = None
                    inputs_list.append(existing)

            # Build outputs
            if clean_ntype in ("output", "modeloutput") and needed_out <= 0:
                outputs_list: List[Dict[str, Any]] = []
            else:
                default_out_name = "tensor" if clean_ntype in ("input", "inputlayer") else (
                    "prob" if clean_ntype in ("clustering", "clusteringlayer") else "out"
                )
                count = max(1, len(raw_outputs), needed_out)
                outputs_list = []
                for i in range(count):
                    existing = dict(raw_outputs[i]) if i < len(raw_outputs) and isinstance(raw_outputs[i], dict) else {}
                    existing["name"] = existing.get("name") or (default_out_name if i == 0 else f"out{i + 1}")
                    existing["type"] = existing.get("type") or "Tensor"
                    existing["links"] = []
                    outputs_list.append(existing)

            n["inputs"] = inputs_list
            n["outputs"] = outputs_list

        for lid, orig_id, orig_slot, targ_id, targ_slot, _ in norm_links:
            orig_node = norm_nodes_by_id[orig_id]
            targ_node = norm_nodes_by_id[targ_id]
            if 0 <= targ_slot < len(targ_node["inputs"]):
                targ_node["inputs"][targ_slot]["link"] = lid
            if 0 <= orig_slot < len(orig_node["outputs"]):
                out_links = orig_node["outputs"][orig_slot]["links"]
                if lid not in out_links:
                    out_links.append(lid)

        # 4. Topological order & auto-layout for nodes missing valid/distinct positions
        adj: Dict[int, List[int]] = defaultdict(list)
        in_deg: Dict[int, int] = {n["id"]: 0 for n in norm_nodes}
        seen_edges: set = set()
        for _, orig_id, _, targ_id, _, _ in norm_links:
            edge = (orig_id, targ_id)
            if edge not in seen_edges:
                seen_edges.add(edge)
                adj[orig_id].append(targ_id)
                in_deg[targ_id] += 1

        depth: Dict[int, int] = {n["id"]: 0 for n in norm_nodes}
        queue = deque([n["id"] for n in norm_nodes if in_deg[n["id"]] == 0])
        topo_ids: List[int] = []
        while queue:
            u = queue.popleft()
            topo_ids.append(u)
            for v in adj[u]:
                if depth[v] < depth[u] + 1:
                    depth[v] = depth[u] + 1
                in_deg[v] -= 1
                if in_deg[v] == 0:
                    queue.append(v)

        if len(topo_ids) < len(norm_nodes):
            max_d = max(depth.values(), default=0)
            for n in norm_nodes:
                if n["id"] not in topo_ids:
                    max_d += 1
                    depth[n["id"]] = max_d
                    topo_ids.append(n["id"])

        topo_index = {nid: idx for idx, nid in enumerate(topo_ids)}
        for n in norm_nodes:
            if not isinstance(n.get("order"), int) or isinstance(n.get("order"), bool):
                n["order"] = topo_index.get(n["id"], 0)

        # Detect if all nodes with valid pos are collapsed onto one identical coordinate
        valid_positions = {tuple(n["pos"]) for n in norm_nodes if had_valid_pos.get(n["id"]) and n["pos"] is not None}
        all_stacked = len(norm_nodes) > 1 and len(valid_positions) <= 1
        needs_layout_ids = {
            n["id"] for n in norm_nodes if (not had_valid_pos.get(n["id"])) or all_stacked
        }

        if needs_layout_ids:
            occupied = {
                tuple(n["pos"])
                for n in norm_nodes
                if n["id"] not in needs_layout_ids and n["pos"] is not None
            }
            depth_groups: Dict[int, List[int]] = defaultdict(list)
            for nid in topo_ids:
                if nid in needs_layout_ids:
                    depth_groups[depth[nid]].append(nid)

            start_x, start_y, col_w, row_h = 80, 140, 260, 160
            for d in sorted(depth_groups.keys()):
                for row_idx, nid in enumerate(depth_groups[d]):
                    x = start_x + d * col_w
                    y = start_y + row_idx * row_h
                    while (x, y) in occupied:
                        y += row_h
                    norm_nodes_by_id[nid]["pos"] = [x, y]
                    occupied.add((x, y))

        # 5. Compute last_node_id / last_link_id and assemble canonical LiteGraph object
        existing_last_node = cls._try_parse_positive_int(data.get("last_node_id")) or 0
        existing_last_link = cls._try_parse_positive_int(data.get("last_link_id")) or 0
        max_node_id = max([existing_last_node] + [n["id"] for n in norm_nodes])
        max_link_id = max([existing_last_link] + [l[0] for l in norm_links])

        result: Dict[str, Any] = {
            k: v
            for k, v in data.items()
            if k not in ("nodes", "links", "edges", "connections", "last_node_id", "last_link_id")
        }
        result["last_node_id"] = max_node_id
        result["last_link_id"] = max_link_id
        result["nodes"] = norm_nodes
        result["links"] = norm_links
        if not isinstance(result.get("groups"), list):
            result["groups"] = []
        if not isinstance(result.get("config"), dict):
            result["config"] = {}
        if not isinstance(result.get("extra"), dict):
            result["extra"] = {}
        result.setdefault("version", 0.4)
        result["flowMode"] = result.get("flowMode") or result.get("flow_mode") or "lr"
        return result

    @staticmethod
    def clean_node_type(node_type: str) -> str:
        """Normalizes node type string by removing prefixes like 'keras/' and normalizing punctuation."""
        t = str(node_type or "").lower().strip()
        if "/" in t:
            t = t.split("/")[-1]
        return t.replace(" ", "").replace("_", "")

    @staticmethod
    def sanitize_layer_name(raw_name: Optional[str], fallback: str, used_names: set) -> str:
        """
        Converts a user's custom node name (props.get('custom_name') or non-generic node.get('title'))
        into a valid, unique Keras layer name (e.g. Conv1D_Ozellik_Cikarici, Birlesim_Katmani).
        """
        candidate = ""
        if raw_name:
            tr_map = str.maketrans({
                'ç': 'c', 'Ç': 'C',
                'ğ': 'g', 'Ğ': 'G',
                'ı': 'i', 'I': 'I', 'İ': 'I',
                'ö': 'o', 'Ö': 'O',
                'ş': 's', 'Ş': 'S',
                'ü': 'u', 'Ü': 'U'
            })
            s = str(raw_name).translate(tr_map)
            import re
            s = re.sub(r'[^a-zA-Z0-9_]+', '_', s)
            s = re.sub(r'_+', '_', s).strip('_')
            if s:
                candidate = s

        if not candidate:
            candidate = fallback

        unique_name = candidate
        counter = 1
        while unique_name in used_names:
            unique_name = f"{candidate}_{counter}"
            counter += 1

        used_names.add(unique_name)
        return unique_name

    @staticmethod
    def _resolve_input_shape(props: Dict[str, Any]) -> Tuple[Tuple[int, ...], List[str]]:
        """Resolves Keras Input shape tuple and channel list, expanding 'raw_all' cleanly."""
        from app.services.signal_processing import _canonical_channel_op, resolve_channel_count

        shape_str = str(props.get("shape", props.get("input_shape", "512, 1")))
        channels_prop = props.get("channels")
        if isinstance(channels_prop, str):
            channels_list = [c.strip() for c in channels_prop.split(",") if c.strip()]
        elif isinstance(channels_prop, list):
            channels_list = [str(c).strip() for c in channels_prop if str(c).strip()]
        else:
            channels_list = []

        shape_parts = [int(s.strip()) for s in shape_str.split(",") if s.strip()]
        if channels_list:
            has_raw_all = any(
                _canonical_channel_op(c.split(":", 1)[0]) == "raw_all"
                for c in channels_list
            )
            raw_ch_hint = shape_parts[1] if len(shape_parts) == 2 and shape_parts[1] > 1 else 1
            dataset_id = str(props.get("dataset_id", "")).strip()
            resolved_from_dm = False

            if has_raw_all and dataset_id and (len(shape_parts) == 1 or shape_parts[1] <= 1):
                try:
                    from app.services.data_manager import DataManager
                    schema = DataManager.get_dataset_io_schema(dataset_id)
                    dm_ch = int(schema.get("raw_channels") or 1)
                    if dm_ch > 1:
                        raw_ch_hint = dm_ch
                        resolved_from_dm = True
                except Exception:
                    pass

            expanded = resolve_channel_count(channels_list, raw_channels=raw_ch_hint)
            if has_raw_all:
                if len(shape_parts) == 2:
                    shape_parts[1] = expanded if resolved_from_dm else max(shape_parts[1], expanded)
                elif len(shape_parts) == 1:
                    shape_parts.append(expanded)
            elif len(channels_list) > 1:
                if len(shape_parts) == 2 and shape_parts[1] == 1:
                    shape_parts[1] = expanded
                elif len(shape_parts) == 1:
                    shape_parts.append(expanded)

        return tuple(shape_parts), channels_list

    @staticmethod
    def _create_keras_layer(node_type: str, props: Dict[str, Any], node_id: str, name: Optional[str] = None) -> Any:
        """Instantiates the corresponding Keras layer based on node type and properties."""
        t = KerasModelBuilder.clean_node_type(node_type)
        if not name:
            name = f"{t}_{node_id}"

        # 1. Core Layers
        if t in ("input", "inputlayer"):
            shape, _ = KerasModelBuilder._resolve_input_shape(props)
            return layers.Input(shape=shape, name=name)

        elif t == "dense":
            units = int(props.get("units", 64))
            act = props.get("activation", "relu")
            return layers.Dense(units=units, activation=act, name=name)

        elif t == "activation":
            act = props.get("activation", "relu")
            return layers.Activation(act, name=name)

        elif t in ("output", "modeloutput"):
            # Explicit output termination marker for AE, U-Net, etc.
            act = props.get("activation", "linear")
            return layers.Activation(act, name=name)

        elif t == "flatten":
            return layers.Flatten(name=name)

        elif t == "reshape":
            shape_str = str(props.get("target_shape", "-1, 1"))
            target_shape = tuple(int(s.strip()) for s in shape_str.split(",") if s.strip())
            return layers.Reshape(target_shape, name=name)

        elif t == "dropout":
            rate = float(props.get("rate", 0.2))
            return layers.Dropout(rate=rate, name=name)

        elif t == "spatialdropout1d":
            rate = float(props.get("rate", 0.2))
            return layers.SpatialDropout1D(rate=rate, name=name)

        elif t == "spatialdropout2d":
            rate = float(props.get("rate", 0.2))
            return layers.SpatialDropout2D(rate=rate, name=name)

        elif t == "gaussiannoise":
            stddev = float(props.get("stddev", 0.1))
            return layers.GaussianNoise(stddev=stddev, name=name)

        elif t == "gaussiandropout":
            rate = float(props.get("rate", 0.2))
            return layers.GaussianDropout(rate=rate, name=name)

        elif t == "permute":
            dims = KerasModelBuilder._parse_dims_tuple(props.get("dims", "2, 1"), (2, 1))
            return layers.Permute(dims=dims, name=name)

        elif t == "repeatvector":
            n = int(props.get("n", 512))
            return layers.RepeatVector(n=n, name=name)

        elif t == "masking":
            mask_value = float(props.get("mask_value", 0.0))
            return layers.Masking(mask_value=mask_value, name=name)

        elif t in ("batchnormalization", "batchnorm", "bn"):
            return layers.BatchNormalization(name=name)

        elif t in ("layernormalization", "layernorm", "ln"):
            return layers.LayerNormalization(name=name)

        elif t in ("groupnormalization", "groupnorm"):
            groups = int(props.get("groups", 8))
            axis = int(props.get("axis", -1))
            return layers.GroupNormalization(groups=groups, axis=axis, name=name)

        elif t in ("unitnormalization", "unitnorm"):
            return layers.UnitNormalization(axis=-1, name=name)

        elif t == "leakyrelu":
            negative_slope = float(props.get("negative_slope", props.get("alpha", 0.3)))
            return layers.LeakyReLU(negative_slope=negative_slope, name=name)

        elif t == "elu":
            alpha = float(props.get("alpha", 1.0))
            return layers.ELU(alpha=alpha, name=name)

        elif t == "prelu":
            return layers.PReLU(name=name)

        elif t == "softmax":
            axis = int(props.get("axis", -1))
            return layers.Softmax(axis=axis, name=name)

        elif t == "embedding":
            input_dim = int(props.get("input_dim", 1000))
            output_dim = int(props.get("output_dim", 64))
            return layers.Embedding(input_dim=input_dim, output_dim=output_dim, name=name)

        # 2. Convolutional Layers
        elif t == "conv1d":
            filters = int(props.get("filters", 32))
            kernel_size = int(props.get("kernel_size", 5))
            strides = int(props.get("strides", 1))
            padding = props.get("padding", "same")
            act = props.get("activation", "relu")
            return layers.Conv1D(filters=filters, kernel_size=kernel_size, strides=strides, padding=padding, activation=act, name=name)

        elif t in ("conv1dtranspose", "deconv1d"):
            filters = int(props.get("filters", 32))
            kernel_size = int(props.get("kernel_size", 5))
            strides = int(props.get("strides", 2))
            padding = props.get("padding", "same")
            act = props.get("activation", "relu")
            return layers.Conv1DTranspose(filters=filters, kernel_size=kernel_size, strides=strides, padding=padding, activation=act, name=name)

        elif t == "separableconv1d":
            filters = int(props.get("filters", 32))
            kernel_size = int(props.get("kernel_size", 5))
            strides = int(props.get("strides", 1))
            padding = props.get("padding", "same")
            act = props.get("activation", "relu")
            return layers.SeparableConv1D(filters=filters, kernel_size=kernel_size, strides=strides, padding=padding, activation=act, name=name)

        elif t == "depthwiseconv1d":
            kernel_size = int(props.get("kernel_size", 3))
            strides = int(props.get("strides", 1))
            padding = props.get("padding", "same")
            depth_multiplier = int(props.get("depth_multiplier", 1))
            act = props.get("activation", "relu")
            return layers.DepthwiseConv1D(kernel_size=kernel_size, strides=strides, padding=padding, depth_multiplier=depth_multiplier, activation=act, name=name)

        elif t == "conv2d":
            filters = int(props.get("filters", 32))
            kernel_size = KerasModelBuilder._parse_int_or_tuple(props.get("kernel_size", 3), 3)
            strides = KerasModelBuilder._parse_int_or_tuple(props.get("strides", 1), 1)
            padding = props.get("padding", "same")
            act = props.get("activation", "relu")
            return layers.Conv2D(filters=filters, kernel_size=kernel_size, strides=strides, padding=padding, activation=act, name=name)

        elif t in ("conv2dtranspose", "deconv2d"):
            filters = int(props.get("filters", 32))
            kernel_size = KerasModelBuilder._parse_int_or_tuple(props.get("kernel_size", 3), 3)
            strides = KerasModelBuilder._parse_int_or_tuple(props.get("strides", 2), 2)
            padding = props.get("padding", "same")
            act = props.get("activation", "relu")
            return layers.Conv2DTranspose(filters=filters, kernel_size=kernel_size, strides=strides, padding=padding, activation=act, name=name)

        elif t == "separableconv2d":
            filters = int(props.get("filters", 32))
            kernel_size = KerasModelBuilder._parse_int_or_tuple(props.get("kernel_size", 3), 3)
            strides = KerasModelBuilder._parse_int_or_tuple(props.get("strides", 1), 1)
            padding = props.get("padding", "same")
            act = props.get("activation", "relu")
            return layers.SeparableConv2D(filters=filters, kernel_size=kernel_size, strides=strides, padding=padding, activation=act, name=name)

        elif t == "depthwiseconv2d":
            kernel_size = KerasModelBuilder._parse_int_or_tuple(props.get("kernel_size", 3), 3)
            strides = KerasModelBuilder._parse_int_or_tuple(props.get("strides", 1), 1)
            padding = props.get("padding", "same")
            depth_multiplier = int(props.get("depth_multiplier", 1))
            act = props.get("activation", "relu")
            return layers.DepthwiseConv2D(kernel_size=kernel_size, strides=strides, padding=padding, depth_multiplier=depth_multiplier, activation=act, name=name)

        elif t in ("maxpooling1d", "maxpool1d"):
            pool_size = int(props.get("pool_size", 2))
            padding = props.get("padding", "same")
            return layers.MaxPooling1D(pool_size=pool_size, padding=padding, name=name)

        elif t in ("averagepooling1d", "avgpooling1d", "avgpool1d"):
            pool_size = int(props.get("pool_size", 2))
            padding = props.get("padding", "same")
            return layers.AveragePooling1D(pool_size=pool_size, padding=padding, name=name)

        elif t in ("maxpooling2d", "maxpool2d"):
            pool_size = KerasModelBuilder._parse_int_or_tuple(props.get("pool_size", 2), 2)
            padding = props.get("padding", "valid")
            return layers.MaxPooling2D(pool_size=pool_size, padding=padding, name=name)

        elif t in ("averagepooling2d", "avgpooling2d", "avgpool2d"):
            pool_size = KerasModelBuilder._parse_int_or_tuple(props.get("pool_size", 2), 2)
            padding = props.get("padding", "valid")
            return layers.AveragePooling2D(pool_size=pool_size, padding=padding, name=name)

        elif t in ("globalmaxpooling1d", "globalmaxpool1d"):
            return layers.GlobalMaxPooling1D(name=name)

        elif t in ("globalaveragepooling1d", "globalavgpooling1d", "globalavgpool1d"):
            return layers.GlobalAveragePooling1D(name=name)

        elif t in ("globalmaxpooling2d", "globalmaxpool2d"):
            return layers.GlobalMaxPooling2D(name=name)

        elif t in ("globalaveragepooling2d", "globalavgpooling2d", "globalavgpool2d"):
            return layers.GlobalAveragePooling2D(name=name)

        elif t in ("zeropadding1d", "zeropadding"):
            pad = KerasModelBuilder._parse_int_or_tuple(props.get("padding", 1), 1)
            return layers.ZeroPadding1D(padding=pad, name=name)

        elif t == "zeropadding2d":
            pad = KerasModelBuilder._parse_int_or_tuple(props.get("padding", 1), 1)
            return layers.ZeroPadding2D(padding=pad, name=name)

        elif t == "cropping1d":
            cropping = KerasModelBuilder._parse_int_or_tuple(props.get("cropping", (1, 1)), (1, 1))
            return layers.Cropping1D(cropping=cropping, name=name)

        elif t == "cropping2d":
            cropping = KerasModelBuilder._parse_cropping2d(props.get("cropping", (1, 1)), (1, 1))
            return layers.Cropping2D(cropping=cropping, name=name)

        elif t == "upsampling1d":
            size = int(props.get("size", 2))
            return layers.UpSampling1D(size=size, name=name)

        elif t == "upsampling2d":
            size = KerasModelBuilder._parse_int_or_tuple(props.get("size", 2), 2)
            return layers.UpSampling2D(size=size, name=name)

        # 3. Recurrent Layers
        elif t == "simplernn":
            units = int(props.get("units", 64))
            ret_seq = KerasModelBuilder.coerce_bool(props.get("return_sequences", False), False)
            act = props.get("activation", "tanh")
            return layers.SimpleRNN(units=units, return_sequences=ret_seq, activation=act, name=name)

        elif t == "lstm":
            units = int(props.get("units", 64))
            ret_seq = KerasModelBuilder.coerce_bool(props.get("return_sequences", False), False)
            drop = float(props.get("dropout", 0.0))
            rec_drop = float(props.get("recurrent_dropout", 0.0))
            return layers.LSTM(units=units, return_sequences=ret_seq, dropout=drop, recurrent_dropout=rec_drop, name=name)

        elif t == "gru":
            units = int(props.get("units", 64))
            ret_seq = KerasModelBuilder.coerce_bool(props.get("return_sequences", False), False)
            return layers.GRU(units=units, return_sequences=ret_seq, name=name)

        elif t == "bidirectional":
            sub_type = props.get("recurrent_type", "lstm").lower()
            units = int(props.get("units", 64))
            ret_seq = KerasModelBuilder.coerce_bool(props.get("return_sequences", False), False)
            if sub_type == "gru":
                rec_layer = layers.GRU(units, return_sequences=ret_seq)
            else:
                rec_layer = layers.LSTM(units, return_sequences=ret_seq)
            return layers.Bidirectional(rec_layer, name=name)

        elif t == "timedistributed":
            units = int(props.get("units", 64))
            act = props.get("activation", "linear")
            return layers.TimeDistributed(layers.Dense(units, activation=act), name=name)

        # 4. Attention & Transformer Layers
        elif t == "multiheadattention":
            num_heads = int(props.get("num_heads", 4))
            key_dim = int(props.get("key_dim", 32))
            dropout = float(props.get("dropout", 0.0))
            return layers.MultiHeadAttention(num_heads=num_heads, key_dim=key_dim, dropout=dropout, name=name)

        elif t == "attention":
            use_scale = KerasModelBuilder.coerce_bool(props.get("use_scale", False), False)
            score_mode = str(props.get("score_mode", "dot"))
            dropout = float(props.get("dropout", 0.0))
            return layers.Attention(use_scale=use_scale, score_mode=score_mode, dropout=dropout, name=name)

        elif t == "additiveattention":
            use_scale = KerasModelBuilder.coerce_bool(props.get("use_scale", True), True)
            dropout = float(props.get("dropout", 0.0))
            return layers.AdditiveAttention(use_scale=use_scale, dropout=dropout, name=name)

        elif t == "positionalencoding":
            d_model = int(props.get("d_model", 64))
            max_len = int(props.get("max_len", 2048))
            return PositionalEncoding(d_model=d_model, max_len=max_len, name=name)

        # 5. Tensor Merge & Combinations
        elif t == "concatenate":
            axis = int(props.get("axis", -1))
            return layers.Concatenate(axis=axis, name=name)

        elif t == "add":
            return layers.Add(name=name)

        elif t == "subtract":
            return layers.Subtract(name=name)

        elif t == "multiply":
            return layers.Multiply(name=name)

        elif t == "average":
            return layers.Average(name=name)

        elif t == "maximum":
            return layers.Maximum(name=name)

        elif t == "minimum":
            return layers.Minimum(name=name)

        elif t == "dot":
            axes = int(props.get("axes", -1))
            normalize = KerasModelBuilder.coerce_bool(props.get("normalize", False), False)
            return layers.Dot(axes=axes, normalize=normalize, name=name)

        elif t == "identity":
            return layers.Identity(name=name)

        # 6. IDEC Clustering & Custom Layers
        elif t in ("clustering", "clusteringlayer"):
            n_clusters = int(props.get("n_clusters", props.get("clusters", 8)))
            alpha = float(props.get("alpha", 1.0))
            return ClusteringLayer(n_clusters=n_clusters, alpha=alpha, name=name)

        elif t in ("customlayer", "custom_layer", "customsignallayer"):
            layer_cls, filtered_kwargs = KerasModelBuilder._resolve_custom_layer(props)
            try:
                return layer_cls(name=name, **filtered_kwargs)
            except Exception as ex:
                raise KerasGraphError(f"Failed to instantiate custom layer '{layer_cls.__name__}': {str(ex)}")

        else:
            raise KerasGraphError(f"Unsupported layer type '{node_type}' in node {node_id}")

    @classmethod
    def build_model(cls, graph_data: Dict[str, Any]) -> Tuple[keras.Model, Dict[str, Any]]:
        """
        Constructs a genuine Keras Functional API model from visual graph.
        Checks cycles, builds topological order, connects layer tensors, and verifies output shapes.
        """
        nodes_by_id, links = cls.parse_graph(graph_data)

        if not nodes_by_id:
            raise KerasGraphError("Graph has no nodes.")

        # Build in/out degree and incoming links map
        in_degree = {nid: 0 for nid in nodes_by_id}
        adj = defaultdict(list)
        # incoming_links: target_node_id -> list of links ordered by target_slot
        incoming_links = defaultdict(list)

        for l in links:
            src = l["origin_id"]
            dst = l["target_id"]
            if src in nodes_by_id and dst in nodes_by_id:
                adj[src].append(dst)
                in_degree[dst] += 1
                incoming_links[dst].append(l)

        # Sort incoming links by target_slot to preserve multi-input order
        for dst in incoming_links:
            incoming_links[dst].sort(key=lambda x: x["target_slot"])

        # Cycle detection & Topological Sort
        queue = deque([nid for nid, deg in in_degree.items() if deg == 0])
        topo_order = []

        while queue:
            curr = queue.popleft()
            topo_order.append(curr)
            for nxt in adj[curr]:
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    queue.append(nxt)

        if len(topo_order) < len(nodes_by_id):
            raise KerasGraphError("Cycle detected in Neural Network graph! Keras requires an acyclic graph.")

        # Identify input nodes (supports both 'input' and prefixed 'keras/input')
        input_nodes = [
            nid for nid in topo_order
            if KerasModelBuilder.clean_node_type(nodes_by_id[nid].get("type", "")) in ("input", "inputlayer")
        ]
        if not input_nodes:
            raise KerasGraphError("Neural Network graph must have at least one Input node.")

        tensor_outputs: Dict[str, Any] = {}
        layer_summary: List[Dict[str, Any]] = []
        used_names: set = set()

        # Construct Functional model layer by layer
        for nid in topo_order:
            node = nodes_by_id[nid]
            ntype = node.get("type", "")
            clean_ntype = KerasModelBuilder.clean_node_type(ntype)
            props = node.get("properties", {})
            # Also read from widgets_values if properties are empty
            w_vals = node.get("widgets_values")
            if isinstance(w_vals, list) and len(w_vals) > 0 and not props:
                props = {"units": w_vals[0]}

            # Determine custom vs fallback layer name
            custom_name = props.get("custom_name")
            title = node.get("title")
            is_generic_title = False
            if title:
                c_title = KerasModelBuilder.clean_node_type(title)
                if c_title in (clean_ntype, f"{clean_ntype}layer", f"{clean_ntype}node", ""):
                    is_generic_title = True

            raw_name = custom_name if custom_name else (title if not is_generic_title else None)
            fallback = f"{clean_ntype}_{nid}"
            layer_name = cls.sanitize_layer_name(raw_name, fallback, used_names)

            # Case A: Input node
            if clean_ntype in ("input", "inputlayer"):
                try:
                    tensor = cls._create_keras_layer(ntype, props, nid, name=layer_name)
                    input_source = str(props.get("input_source", "auto")).strip()
                    channels_prop = props.get("channels")
                    if isinstance(channels_prop, str):
                        channels_list = [c.strip() for c in channels_prop.split(",") if c.strip()]
                    elif isinstance(channels_prop, list):
                        channels_list = [str(c).strip() for c in channels_prop if str(c).strip()]
                    else:
                        channels_list = ["raw"]

                    selected_cols_raw = props.get("selected_columns", [])
                    if isinstance(selected_cols_raw, str):
                        selected_cols = [c.strip() for c in selected_cols_raw.split(",") if c.strip()]
                    elif isinstance(selected_cols_raw, list):
                        selected_cols = [str(c).strip() for c in selected_cols_raw if str(c).strip()]
                    else:
                        selected_cols = []

                    node_dataset_id = str(props.get("dataset_id", "")).strip()
                    node_dataset_name = str(props.get("dataset_name", "")).strip()
                    normalize_channels = cls.coerce_bool(props.get("normalize_channels", False), False)
                    region_threshold = float(props.get("region_threshold", 2.0))

                    input_config = {
                        "node_id": nid,
                        "dataset_id": node_dataset_id,
                        "dataset_name": node_dataset_name,
                        "input_source": input_source,
                        "channels": channels_list,
                        "selected_columns": selected_cols,
                        "normalize_channels": normalize_channels,
                        "region_threshold": region_threshold,
                        "shape": list(tensor.shape[1:])
                    }
                    try:
                        tensor._input_source = input_source
                        tensor._input_config = input_config
                    except Exception:
                        pass
                    tensor_outputs[nid] = tensor
                    layer_summary.append({
                        "node_id": nid,
                        "layer_type": "Input",
                        "layer_name": getattr(tensor, "name", layer_name),
                        "custom_name": props.get("custom_name") or node.get("title") or getattr(tensor, "name", layer_name),
                        "trainable": False,
                        "output_shape": list(tensor.shape),
                        "params": 0,
                        "input_source": input_source,
                        "dataset_id": node_dataset_id,
                        "channels": channels_list,
                        "input_config": input_config
                    })
                except Exception as e:
                    raise KerasGraphError(f"Error configuring Input node {nid}: {str(e)}")
                continue

            # Case B: Intermediate or Output node
            in_links = incoming_links.get(nid, [])
            if not in_links:
                raise KerasGraphError(f"Layer node {node.get('title', ntype)} (id: {nid}) has no input connection.")

            # Gather input tensors
            parent_tensors = []
            for link in in_links:
                origin_id = link["origin_id"]
                if origin_id not in tensor_outputs:
                    raise KerasGraphError(f"Missing predecessor tensor from node {origin_id} for node {nid}")
                parent_tensors.append(tensor_outputs[origin_id])

            try:
                layer_obj = cls._create_keras_layer(ntype, props, nid, name=layer_name)
                # Honor trainable property
                if hasattr(layer_obj, "trainable"):
                    layer_obj.trainable = cls.coerce_bool(props.get("trainable", True), True)

                # Connect layer
                if clean_ntype in cls.MERGE_LAYER_CLASSES:
                    if len(parent_tensors) < 2:
                        # If only one input connected to merge layer, pass it directly
                        out_tensor = parent_tensors[0]
                    else:
                        if clean_ntype == "concatenate":
                            ranks = [len(t.shape) for t in parent_tensors]
                            if len(set(ranks)) > 1:
                                flattened_parents = []
                                for idx, t in enumerate(parent_tensors):
                                    if len(t.shape) > 2:
                                        flat_name = f"auto_flatten_{nid}_{idx}"
                                        used_names.add(flat_name)
                                        flat_layer = layers.Flatten(name=flat_name)
                                        flat_t = flat_layer(t)
                                        flattened_parents.append(flat_t)
                                        layer_summary.append({
                                            "node_id": flat_name,
                                            "layer_type": "Flatten",
                                            "layer_name": flat_layer.name,
                                            "custom_name": flat_layer.name,
                                            "trainable": False,
                                            "output_shape": [dim if dim is not None else -1 for dim in list(flat_t.shape)],
                                            "params": 0
                                        })
                                    else:
                                        flattened_parents.append(t)
                                parent_tensors = flattened_parents
                                if hasattr(layer_obj, "axis") and (layer_obj.axis > 1 or layer_obj.axis < -1):
                                    layer_obj = layers.Concatenate(axis=-1, name=layer_obj.name)

                        out_tensor = layer_obj(parent_tensors)
                elif clean_ntype in ("multiheadattention", "mha"):
                    # MultiHeadAttention query, value (self-attention when 1 input connected)
                    q_t = parent_tensors[0]
                    v_t = parent_tensors[1] if len(parent_tensors) > 1 else parent_tensors[0]
                    out_tensor = layer_obj(query=q_t, value=v_t)
                elif clean_ntype in ("attention", "additiveattention"):
                    # Attention / AdditiveAttention expect [query, value] list
                    q_t = parent_tensors[0]
                    v_t = parent_tensors[1] if len(parent_tensors) > 1 else parent_tensors[0]
                    out_tensor = layer_obj([q_t, v_t])
                else:
                    # Single input layer
                    input_tensor = parent_tensors[0]
                    # Check auto-channel expansion if Conv1D or LSTM gets 2D input (batch, seq)
                    if clean_ntype in ("conv1d", "separableconv1d", "depthwiseconv1d", "conv1dtranspose", "lstm", "gru", "simplernn", "bidirectional"):
                        if len(input_tensor.shape) == 2:
                            input_tensor = ops.expand_dims(input_tensor, axis=-1)
                    
                    out_tensor = layer_obj(input_tensor)

                tensor_outputs[nid] = out_tensor

                output_config = None
                if clean_ntype in ("output", "modeloutput"):
                    target_source = str(props.get("target_source", "auto")).strip()
                    target_channels = props.get("target_channels", "all")
                    target_column = props.get("target_column")
                    loss_prop = props.get("loss", "auto")
                    loss_weight = float(props.get("loss_weight", 1.0))
                    node_dataset_id = str(props.get("dataset_id", "")).strip()
                    node_dataset_name = str(props.get("dataset_name", "")).strip()

                    output_config = {
                        "node_id": nid,
                        "dataset_id": node_dataset_id,
                        "dataset_name": node_dataset_name,
                        "target_source": target_source,
                        "target_channels": target_channels,
                        "target_column": target_column,
                        "loss": loss_prop,
                        "loss_weight": loss_weight,
                        "activation": props.get("activation", "linear"),
                        "shape": [dim if dim is not None else -1 for dim in list(out_tensor.shape[1:])]
                    }
                    try:
                        out_tensor._output_config = output_config
                    except Exception:
                        pass

                # Extract shape and parameter count
                out_shape = [dim if dim is not None else -1 for dim in list(out_tensor.shape)]
                layer_entry = {
                    "node_id": nid,
                    "layer_type": ntype,
                    "layer_name": layer_obj.name,
                    "custom_name": props.get("custom_name") or node.get("title") or layer_obj.name,
                    "trainable": getattr(layer_obj, "trainable", True),
                    "output_shape": out_shape,
                    "params": layer_obj.count_params() if hasattr(layer_obj, "count_params") else 0
                }
                if output_config:
                    layer_entry["output_config"] = output_config
                    layer_entry["dataset_id"] = output_config["dataset_id"]
                    layer_entry["target_source"] = output_config["target_source"]
                layer_summary.append(layer_entry)

            except Exception as e:
                raise KerasGraphError(f"Failed to build layer '{ntype}' (id: {nid}): {str(e)}")

        # Find output nodes: if explicit 'output' nodes exist, prioritize them; else use terminal leaf nodes
        explicit_outputs = [
            nid for nid in topo_order
            if KerasModelBuilder.clean_node_type(nodes_by_id[nid].get("type", "")) in ("output", "modeloutput")
        ]
        if explicit_outputs:
            output_nodes = list(explicit_outputs)
            # Also include clustering nodes that are leaf nodes without outgoing connections
            for nid in topo_order:
                if len(adj[nid]) == 0 and KerasModelBuilder.clean_node_type(nodes_by_id[nid].get("type", "")) in ("clustering", "clusteringlayer"):
                    if nid not in output_nodes:
                        output_nodes.append(nid)
        else:
            output_nodes = [nid for nid in topo_order if len(adj[nid]) == 0]
            if not output_nodes:
                output_nodes = [topo_order[-1]]

        model_inputs = [tensor_outputs[nid] for nid in input_nodes]
        model_outputs = [tensor_outputs[nid] for nid in output_nodes]

        if len(model_inputs) == 1:
            model_inputs = model_inputs[0]
        if len(model_outputs) == 1:
            model_outputs = model_outputs[0]

        try:
            model = models.Model(inputs=model_inputs, outputs=model_outputs, name="SignalML_Keras_Model")
        except Exception as e:
            raise KerasGraphError(f"Keras Functional Model compilation failed: {str(e)}")

        total_params = int(model.count_params())
        trainable_params = int(sum(np.prod(p.shape) for p in model.trainable_weights))
        non_trainable_params = total_params - trainable_params

        input_configs = []
        for idx, inp in enumerate(model_inputs if isinstance(model_inputs, list) else [model_inputs]):
            cfg = getattr(inp, "_input_config", None)
            if not cfg:
                cfg = {
                    "node_id": str(idx),
                    "dataset_id": "",
                    "dataset_name": "",
                    "input_source": "auto",
                    "channels": ["raw"],
                    "selected_columns": [],
                    "normalize_channels": False,
                    "region_threshold": 2.0,
                    "shape": list(inp.shape[1:])
                }
            input_configs.append(cfg)

        output_configs = []
        for idx, outp in enumerate(model_outputs if isinstance(model_outputs, list) else [model_outputs]):
            cfg = getattr(outp, "_output_config", None)
            if not cfg:
                cfg = {
                    "node_id": str(idx),
                    "dataset_id": "",
                    "dataset_name": "",
                    "target_source": "auto",
                    "target_channels": "all",
                    "target_column": None,
                    "loss": "auto",
                    "loss_weight": 1.0,
                    "activation": "linear",
                    "shape": list(outp.shape[1:])
                }
            output_configs.append(cfg)

        model._input_configs = input_configs
        model._output_configs = output_configs

        summary = {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "non_trainable_params": non_trainable_params,
            "layers": layer_summary,
            "input_shapes": [list(t.shape) for t in (model_inputs if isinstance(model_inputs, list) else [model_inputs])],
            "output_shapes": [list(t.shape) for t in (model_outputs if isinstance(model_outputs, list) else [model_outputs])],
            "input_configs": input_configs,
            "output_configs": output_configs
        }

        return model, summary

    @staticmethod
    def compile_model(
        model: keras.Model,
        optimizer: str = "adam",
        learning_rate: float = 0.001,
        loss: Optional[Union[str, List[str], Dict[str, str]]] = None,
        metrics: Optional[Union[List[str], Dict[str, List[str]]]] = None,
        loss_weights: Optional[Union[List[float], Dict[str, float]]] = None,
        task_type: Optional[str] = None
    ) -> keras.Model:
        """
        Compiles Keras model with specified optimizer, loss, metrics, and loss_weights.
        Automatically handles 2-output IDEC models (e.g. loss=['kld', 'mse'] or ['mse', 'kld'] with loss_weights),
        and enforces MSE/MAE compilation when task_type is 'reconstruction' or 'regression' and loss is None/'auto'.
        """
        opt_name = str(optimizer).lower()
        if opt_name == "sgd":
            opt = keras.optimizers.SGD(learning_rate=learning_rate)
        elif opt_name == "rmsprop":
            opt = keras.optimizers.RMSprop(learning_rate=learning_rate)
        elif opt_name == "adamw":
            opt = keras.optimizers.AdamW(learning_rate=learning_rate)
        else:
            opt = keras.optimizers.Adam(learning_rate=learning_rate)

        # Detect multi-output models (e.g. IDEC with ClusteringLayer and Reconstruction)
        is_multi_output = isinstance(model.output, list) or (isinstance(model.output_shape, list) and len(model.output_shape) > 1)
        normalized_task = str(task_type).lower().strip() if task_type else None

        # When loss is None/'auto' and task_type is reconstruction/regression, always use MSE + MAE
        if (loss is None or loss == "auto") and normalized_task in ("reconstruction", "regression"):
            if is_multi_output:
                outputs = model.outputs if isinstance(model.outputs, list) else [model.output]
                loss = ["mse"] * len(outputs)
                if metrics is None:
                    metrics = [["mae"]] * len(outputs)
            else:
                loss = "mse"
                if metrics is None:
                    metrics = ["mae"]

        # Check custom target configurations on model._output_configs
        output_configs = getattr(model, "_output_configs", None)
        has_explicit_cfg = False
        if (loss is None or loss == "auto") and output_configs:
            inferred_losses = []
            inferred_loss_weights = []
            for cfg in output_configs:
                l_prop = cfg.get("loss", "auto")
                ts = cfg.get("target_source", "auto")
                lw = float(cfg.get("loss_weight", 1.0))
                inferred_loss_weights.append(lw)

                if l_prop and l_prop != "auto":
                    inferred_losses.append(l_prop)
                    has_explicit_cfg = True
                elif ts in ("region_labels", "region_mask"):
                    inferred_losses.append("binary_crossentropy")
                    has_explicit_cfg = True
                elif ts == "reconstruction":
                    inferred_losses.append("mse")
                    has_explicit_cfg = True
                elif ts == "label_class":
                    out_shp = cfg.get("shape", [])
                    if out_shp and out_shp[-1] == 1:
                        inferred_losses.append("binary_crossentropy")
                    else:
                        inferred_losses.append("sparse_categorical_crossentropy")
                    has_explicit_cfg = True
                elif ts == "regression":
                    inferred_losses.append("mse")
                    has_explicit_cfg = True
                elif ts == "clustering":
                    inferred_losses.append("kld")
                    has_explicit_cfg = True
                else:
                    out_shp = cfg.get("shape", [])
                    if len(out_shp) == 1 and out_shp[-1] > 1:
                        inferred_losses.append("sparse_categorical_crossentropy")
                    elif len(out_shp) == 1 and out_shp[-1] == 1:
                        inferred_losses.append("binary_crossentropy")
                    else:
                        inferred_losses.append("mse")

            if has_explicit_cfg:
                loss = inferred_losses if is_multi_output else inferred_losses[0]
                if loss_weights is None and is_multi_output:
                    loss_weights = inferred_loss_weights
        elif loss == "auto":
            loss = None

        if is_multi_output:
            outputs = model.outputs if isinstance(model.outputs, list) else [model.output]
            output_shapes = model.output_shape if isinstance(model.output_shape, list) else [model.output_shape]

            is_idec = False
            clustering_idx = 0
            for idx, out_tensor in enumerate(outputs):
                layer = None
                if hasattr(out_tensor, "_keras_history"):
                    hist = out_tensor._keras_history
                    layer = hist[0] if isinstance(hist, tuple) else getattr(hist, "operation", None)
                l_name = getattr(layer, "name", "").lower() if layer else ""
                l_cls = layer.__class__.__name__ if layer else ""
                if l_cls == "ClusteringLayer" or "clustering" in l_name:
                    is_idec = True
                    clustering_idx = idx
                    break

            if not is_idec and len(outputs) == 2:
                # Shape heuristic: if one output is 2D and other has higher dimension or larger size
                if len(output_shapes[0]) == 2 and (len(output_shapes[1]) > 2 or output_shapes[1][-1] != output_shapes[0][-1]):
                    is_idec = True
                    clustering_idx = 0
                elif len(output_shapes[1]) == 2 and (len(output_shapes[0]) > 2 or output_shapes[0][-1] != output_shapes[1][-1]):
                    is_idec = True
                    clustering_idx = 1

            if loss is None:
                if is_idec:
                    if clustering_idx == 0:
                        loss = ["kld", "mse"]
                        if loss_weights is None:
                            loss_weights = [0.1, 1.0]
                    else:
                        loss = ["mse", "kld"]
                        if loss_weights is None:
                            loss_weights = [1.0, 0.1]
                else:
                    loss = ["mse"] * len(outputs)
            elif isinstance(loss, str):
                if "," in loss:
                    loss = [s.strip() for s in loss.split(",")]
                elif is_idec and loss in ("idec", "default"):
                    if clustering_idx == 0:
                        loss = ["kld", "mse"]
                        if loss_weights is None:
                            loss_weights = [0.1, 1.0]
                    else:
                        loss = ["mse", "kld"]
                        if loss_weights is None:
                            loss_weights = [1.0, 0.1]
                else:
                    loss = [loss] * len(outputs)

            if metrics is None:
                if is_idec and not has_explicit_cfg:
                    metrics = [["accuracy"], ["mae"]] if clustering_idx == 0 else [["mae"], ["accuracy"]]
                else:
                    metrics = [["accuracy"] if ("cross" in str(l) or "kld" in str(l)) else ["mae"] for l in (loss if isinstance(loss, list) else [loss])]

            compile_kwargs = {"optimizer": opt, "loss": loss, "metrics": metrics}
            if loss_weights is not None:
                compile_kwargs["loss_weights"] = loss_weights
            model.compile(**compile_kwargs)
            return model

        # Single-output model
        if loss is None:
            out_shape = model.output_shape
            if isinstance(out_shape, list):
                out_shape = out_shape[0]
            if len(out_shape) == 2 and out_shape[-1] > 1:
                loss = "sparse_categorical_crossentropy"
            elif len(out_shape) == 2 and out_shape[-1] == 1:
                loss = "binary_crossentropy"
            else:
                loss = "mse"

        if metrics is None:
            metrics = ["accuracy"] if ("cross" in str(loss) or "kld" in str(loss)) else ["mae"]

        compile_kwargs = {"optimizer": opt, "loss": loss, "metrics": metrics}
        if loss_weights is not None:
            compile_kwargs["loss_weights"] = loss_weights
        model.compile(**compile_kwargs)
        return model

    @classmethod
    def generate_functional_python_code(
        cls,
        graph_data: Dict[str, Any],
        model_name: str = "SignalML_Model",
        task_type: str = "classification",
        dataset_metadata: Optional[Dict[str, Any]] = None,
        val_split: float = 0.2,
        test_split: float = 0.0,
        seed: Optional[int] = 42,
    ) -> str:
        """
        Generates a standalone, runnable Python script implementing the neural network model
        using Keras Functional API (keras.Model(inputs=[...], outputs=[...])).
        Includes complete preprocessing pipeline (CSV loading, Input ID extraction & preservation,
        StandardScaler/MinMaxScaler, OneHotEncoder, 1D-Sequence grouping/reshape),
        Custom Layers (ClusteringLayer, PositionalEncoding, CustomSignalLayer),
        topological Functional API layer definitions with custom node names and trainable flags,
        compilation, automated training (with KMeans IDEC initialization), and CSV export with Input ID!
        """
        nodes_by_id, links = cls.parse_graph(graph_data)
        if not nodes_by_id:
            raise KerasGraphError("Graph has no nodes to export.")

        # Build in-degree and adjacency
        in_degree = {nid: 0 for nid in nodes_by_id}
        adj = defaultdict(list)
        incoming_links = defaultdict(list)

        for l in links:
            src = l["origin_id"]
            dst = l["target_id"]
            if src in nodes_by_id and dst in nodes_by_id:
                adj[src].append(dst)
                in_degree[dst] += 1
                incoming_links[dst].append(l)

        for dst in incoming_links:
            incoming_links[dst].sort(key=lambda x: x["target_slot"])

        # Topological Sort
        queue = deque([nid for nid in nodes_by_id if in_degree[nid] == 0])
        topo_order = []
        while queue:
            curr = queue.popleft()
            topo_order.append(curr)
            for nxt in adj[curr]:
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    queue.append(nxt)

        if len(topo_order) < len(nodes_by_id):
            raise KerasGraphError("Cycle detected in graph! Functional API requires a Directed Acyclic Graph (DAG).")

        # Detect Custom Layers in Graph
        has_clustering = any(cls.clean_node_type(n.get("type", "")) in ("clustering", "clusteringlayer") for n in nodes_by_id.values())
        has_positional = any(cls.clean_node_type(n.get("type", "")) in ("positionalencoding", "positional_encoding") for n in nodes_by_id.values())
        custom_layer_nodes = [
            n for n in nodes_by_id.values()
            if cls.clean_node_type(n.get("type", "")) in ("customlayer", "custom_layer", "customsignallayer")
        ]

        # Gather Input and Output nodes
        input_nodes = [
            nid for nid in topo_order
            if cls.clean_node_type(nodes_by_id[nid].get("type", "")) in ("input", "inputlayer")
        ]
        if not input_nodes:
            raise KerasGraphError("Graph must have at least one Input node.")

        explicit_outputs = [
            nid for nid in topo_order
            if cls.clean_node_type(nodes_by_id[nid].get("type", "")) in ("output", "modeloutput")
        ]
        if explicit_outputs:
            output_nodes = list(explicit_outputs)
            for nid in topo_order:
                if len(adj[nid]) == 0 and cls.clean_node_type(nodes_by_id[nid].get("type", "")) in ("clustering", "clusteringlayer"):
                    if nid not in output_nodes:
                        output_nodes.append(nid)
        else:
            output_nodes = [nid for nid in topo_order if len(adj[nid]) == 0]
            if not output_nodes:
                output_nodes = [topo_order[-1]]

        # Map node id to python variable name
        var_names: Dict[str, str] = {}
        for nid in topo_order:
            node = nodes_by_id[nid]
            ntype = cls.clean_node_type(node.get("type", ""))
            safe_id = str(nid).replace("-", "_")
            var_names[nid] = f"{ntype}_{safe_id}"

        # Generate layer statements
        layer_lines: List[str] = []
        clustering_node_id = None
        clustering_n_clusters = 8

        for nid in topo_order:
            node = nodes_by_id[nid]
            ntype = node.get("type", "")
            clean_ntype = cls.clean_node_type(ntype)
            props = node.get("properties", {})
            w_vals = node.get("widgets_values")
            if isinstance(w_vals, list) and len(w_vals) > 0 and not props:
                props = {"units": w_vals[0]}
            var_name = var_names[nid]
            trainable = cls.coerce_bool(props.get("trainable", True), True)

            # Case 1: Input Layer
            if clean_ntype in ("input", "inputlayer"):
                shape_tuple, channels_list = cls._resolve_input_shape(props)
                ds_comment = f" (bound to dataset '{props.get('dataset_id')}')" if props.get("dataset_id") else ""
                ch_comment = f", channels={channels_list}" if channels_list else ""
                layer_lines.append(f"    # Input Node {nid}{ds_comment}{ch_comment}")
                layer_lines.append(f"    {var_name} = layers.Input(shape={shape_tuple}, name='{var_name}')")
                continue

            # Case 2: Intermediate / Output Layer
            in_links = incoming_links.get(nid, [])
            parent_vars = [var_names[l["origin_id"]] for l in in_links if l["origin_id"] in var_names]
            if not parent_vars:
                continue

            p_in = parent_vars[0]
            if clean_ntype in ("output", "modeloutput"):
                ds_comment = f" (target dataset: '{props.get('dataset_id')}', source: '{props.get('target_source', 'auto')}')" if props.get("dataset_id") or props.get("target_source") else ""
                layer_lines.append(f"    # Output Node {nid}{ds_comment}")

            if clean_ntype == "dense":
                units = int(props.get("units", 64))
                act = props.get("activation", "relu")
                layer_lines.append(f"    {var_name} = layers.Dense(units={units}, activation='{act}', name='{var_name}', trainable={trainable})({p_in})")

            elif clean_ntype == "activation":
                act = props.get("activation", "relu")
                layer_lines.append(f"    {var_name} = layers.Activation('{act}', name='{var_name}')({p_in})")

            elif clean_ntype in ("output", "modeloutput"):
                act = props.get("activation", "linear")
                layer_lines.append(f"    {var_name} = layers.Activation('{act}', name='{var_name}')({p_in})")

            elif clean_ntype == "flatten":
                layer_lines.append(f"    {var_name} = layers.Flatten(name='{var_name}')({p_in})")

            elif clean_ntype == "reshape":
                shape_str = str(props.get("target_shape", "-1, 1"))
                target_shape = tuple(int(s.strip()) for s in shape_str.split(",") if s.strip())
                layer_lines.append(f"    {var_name} = layers.Reshape({target_shape}, name='{var_name}')({p_in})")

            elif clean_ntype == "dropout":
                rate = float(props.get("rate", 0.2))
                layer_lines.append(f"    {var_name} = layers.Dropout(rate={rate}, name='{var_name}')({p_in})")

            elif clean_ntype == "spatialdropout1d":
                rate = float(props.get("rate", 0.2))
                layer_lines.append(f"    {var_name} = layers.SpatialDropout1D(rate={rate}, name='{var_name}')({p_in})")

            elif clean_ntype == "spatialdropout2d":
                rate = float(props.get("rate", 0.2))
                layer_lines.append(f"    {var_name} = layers.SpatialDropout2D(rate={rate}, name='{var_name}')({p_in})")

            elif clean_ntype == "gaussiannoise":
                stddev = float(props.get("stddev", 0.1))
                layer_lines.append(f"    {var_name} = layers.GaussianNoise(stddev={stddev}, name='{var_name}')({p_in})")

            elif clean_ntype == "gaussiandropout":
                rate = float(props.get("rate", 0.2))
                layer_lines.append(f"    {var_name} = layers.GaussianDropout(rate={rate}, name='{var_name}')({p_in})")

            elif clean_ntype == "permute":
                dims = cls._parse_dims_tuple(props.get("dims", "2, 1"), (2, 1))
                layer_lines.append(f"    {var_name} = layers.Permute(dims={dims}, name='{var_name}')({p_in})")

            elif clean_ntype == "repeatvector":
                n_rep = int(props.get("n", 512))
                layer_lines.append(f"    {var_name} = layers.RepeatVector(n={n_rep}, name='{var_name}')({p_in})")

            elif clean_ntype == "masking":
                mask_val = float(props.get("mask_value", 0.0))
                layer_lines.append(f"    {var_name} = layers.Masking(mask_value={mask_val}, name='{var_name}')({p_in})")

            elif clean_ntype in ("batchnormalization", "batchnorm", "bn"):
                layer_lines.append(f"    {var_name} = layers.BatchNormalization(name='{var_name}', trainable={trainable})({p_in})")

            elif clean_ntype in ("layernormalization", "layernorm", "ln"):
                layer_lines.append(f"    {var_name} = layers.LayerNormalization(name='{var_name}', trainable={trainable})({p_in})")

            elif clean_ntype in ("groupnormalization", "groupnorm"):
                groups = int(props.get("groups", 8))
                axis = int(props.get("axis", -1))
                layer_lines.append(f"    {var_name} = layers.GroupNormalization(groups={groups}, axis={axis}, name='{var_name}', trainable={trainable})({p_in})")

            elif clean_ntype in ("unitnormalization", "unitnorm"):
                layer_lines.append(f"    {var_name} = layers.UnitNormalization(axis=-1, name='{var_name}')({p_in})")

            elif clean_ntype == "leakyrelu":
                neg_slope = float(props.get("negative_slope", props.get("alpha", 0.3)))
                layer_lines.append(f"    {var_name} = layers.LeakyReLU(negative_slope={neg_slope}, name='{var_name}')({p_in})")

            elif clean_ntype == "elu":
                alpha = float(props.get("alpha", 1.0))
                layer_lines.append(f"    {var_name} = layers.ELU(alpha={alpha}, name='{var_name}')({p_in})")

            elif clean_ntype == "prelu":
                layer_lines.append(f"    {var_name} = layers.PReLU(name='{var_name}', trainable={trainable})({p_in})")

            elif clean_ntype == "softmax":
                axis = int(props.get("axis", -1))
                layer_lines.append(f"    {var_name} = layers.Softmax(axis={axis}, name='{var_name}')({p_in})")

            elif clean_ntype == "embedding":
                input_dim = int(props.get("input_dim", 1000))
                output_dim = int(props.get("output_dim", 64))
                layer_lines.append(f"    {var_name} = layers.Embedding(input_dim={input_dim}, output_dim={output_dim}, name='{var_name}', trainable={trainable})({p_in})")

            elif clean_ntype == "conv1d":
                filters = int(props.get("filters", 32))
                ksize = int(props.get("kernel_size", 5))
                strides = int(props.get("strides", 1))
                padding = props.get("padding", "same")
                act = props.get("activation", "relu")
                layer_lines.append(f"    {var_name} = layers.Conv1D(filters={filters}, kernel_size={ksize}, strides={strides}, padding='{padding}', activation='{act}', name='{var_name}', trainable={trainable})({p_in})")

            elif clean_ntype in ("conv1dtranspose", "deconv1d"):
                filters = int(props.get("filters", 32))
                ksize = int(props.get("kernel_size", 5))
                strides = int(props.get("strides", 2))
                padding = props.get("padding", "same")
                act = props.get("activation", "relu")
                layer_lines.append(f"    {var_name} = layers.Conv1DTranspose(filters={filters}, kernel_size={ksize}, strides={strides}, padding='{padding}', activation='{act}', name='{var_name}', trainable={trainable})({p_in})")

            elif clean_ntype == "separableconv1d":
                filters = int(props.get("filters", 32))
                ksize = int(props.get("kernel_size", 5))
                strides = int(props.get("strides", 1))
                padding = props.get("padding", "same")
                act = props.get("activation", "relu")
                layer_lines.append(f"    {var_name} = layers.SeparableConv1D(filters={filters}, kernel_size={ksize}, strides={strides}, padding='{padding}', activation='{act}', name='{var_name}', trainable={trainable})({p_in})")

            elif clean_ntype == "depthwiseconv1d":
                ksize = int(props.get("kernel_size", 3))
                strides = int(props.get("strides", 1))
                padding = props.get("padding", "same")
                dm = int(props.get("depth_multiplier", 1))
                act = props.get("activation", "relu")
                layer_lines.append(f"    {var_name} = layers.DepthwiseConv1D(kernel_size={ksize}, strides={strides}, padding='{padding}', depth_multiplier={dm}, activation='{act}', name='{var_name}', trainable={trainable})({p_in})")

            elif clean_ntype == "conv2d":
                filters = int(props.get("filters", 32))
                ksize = cls._parse_int_or_tuple(props.get("kernel_size", 3), 3)
                strides = cls._parse_int_or_tuple(props.get("strides", 1), 1)
                padding = props.get("padding", "same")
                act = props.get("activation", "relu")
                layer_lines.append(f"    {var_name} = layers.Conv2D(filters={filters}, kernel_size={ksize}, strides={strides}, padding='{padding}', activation='{act}', name='{var_name}', trainable={trainable})({p_in})")

            elif clean_ntype in ("conv2dtranspose", "deconv2d"):
                filters = int(props.get("filters", 32))
                ksize = cls._parse_int_or_tuple(props.get("kernel_size", 3), 3)
                strides = cls._parse_int_or_tuple(props.get("strides", 2), 2)
                padding = props.get("padding", "same")
                act = props.get("activation", "relu")
                layer_lines.append(f"    {var_name} = layers.Conv2DTranspose(filters={filters}, kernel_size={ksize}, strides={strides}, padding='{padding}', activation='{act}', name='{var_name}', trainable={trainable})({p_in})")

            elif clean_ntype == "separableconv2d":
                filters = int(props.get("filters", 32))
                ksize = cls._parse_int_or_tuple(props.get("kernel_size", 3), 3)
                strides = cls._parse_int_or_tuple(props.get("strides", 1), 1)
                padding = props.get("padding", "same")
                act = props.get("activation", "relu")
                layer_lines.append(f"    {var_name} = layers.SeparableConv2D(filters={filters}, kernel_size={ksize}, strides={strides}, padding='{padding}', activation='{act}', name='{var_name}', trainable={trainable})({p_in})")

            elif clean_ntype == "depthwiseconv2d":
                ksize = cls._parse_int_or_tuple(props.get("kernel_size", 3), 3)
                strides = cls._parse_int_or_tuple(props.get("strides", 1), 1)
                padding = props.get("padding", "same")
                dm = int(props.get("depth_multiplier", 1))
                act = props.get("activation", "relu")
                layer_lines.append(f"    {var_name} = layers.DepthwiseConv2D(kernel_size={ksize}, strides={strides}, padding='{padding}', depth_multiplier={dm}, activation='{act}', name='{var_name}', trainable={trainable})({p_in})")

            elif clean_ntype == "upsampling1d":
                size = int(props.get("size", 2))
                layer_lines.append(f"    {var_name} = layers.UpSampling1D(size={size}, name='{var_name}')({p_in})")

            elif clean_ntype == "upsampling2d":
                size = cls._parse_int_or_tuple(props.get("size", 2), 2)
                layer_lines.append(f"    {var_name} = layers.UpSampling2D(size={size}, name='{var_name}')({p_in})")

            elif clean_ntype in ("zeropadding1d", "zeropadding"):
                pad = cls._parse_int_or_tuple(props.get("padding", 1), 1)
                layer_lines.append(f"    {var_name} = layers.ZeroPadding1D(padding={pad}, name='{var_name}')({p_in})")

            elif clean_ntype == "zeropadding2d":
                pad = cls._parse_int_or_tuple(props.get("padding", 1), 1)
                layer_lines.append(f"    {var_name} = layers.ZeroPadding2D(padding={pad}, name='{var_name}')({p_in})")

            elif clean_ntype == "cropping1d":
                cropping = cls._parse_int_or_tuple(props.get("cropping", (1, 1)), (1, 1))
                layer_lines.append(f"    {var_name} = layers.Cropping1D(cropping={cropping}, name='{var_name}')({p_in})")

            elif clean_ntype == "cropping2d":
                cropping = cls._parse_cropping2d(props.get("cropping", (1, 1)), (1, 1))
                layer_lines.append(f"    {var_name} = layers.Cropping2D(cropping={cropping}, name='{var_name}')({p_in})")

            elif clean_ntype in ("maxpooling1d", "maxpool1d"):
                pool_size = int(props.get("pool_size", 2))
                padding = props.get("padding", "same")
                layer_lines.append(f"    {var_name} = layers.MaxPooling1D(pool_size={pool_size}, padding='{padding}', name='{var_name}')({p_in})")

            elif clean_ntype in ("averagepooling1d", "avgpool1d"):
                pool_size = int(props.get("pool_size", 2))
                padding = props.get("padding", "same")
                layer_lines.append(f"    {var_name} = layers.AveragePooling1D(pool_size={pool_size}, padding='{padding}', name='{var_name}')({p_in})")

            elif clean_ntype in ("maxpooling2d", "maxpool2d"):
                pool_size = cls._parse_int_or_tuple(props.get("pool_size", 2), 2)
                padding = props.get("padding", "valid")
                layer_lines.append(f"    {var_name} = layers.MaxPooling2D(pool_size={pool_size}, padding='{padding}', name='{var_name}')({p_in})")

            elif clean_ntype in ("averagepooling2d", "avgpool2d"):
                pool_size = cls._parse_int_or_tuple(props.get("pool_size", 2), 2)
                padding = props.get("padding", "valid")
                layer_lines.append(f"    {var_name} = layers.AveragePooling2D(pool_size={pool_size}, padding='{padding}', name='{var_name}')({p_in})")

            elif clean_ntype in ("globalmaxpooling1d", "globalmaxpool1d"):
                layer_lines.append(f"    {var_name} = layers.GlobalMaxPooling1D(name='{var_name}')({p_in})")

            elif clean_ntype in ("globalaveragepooling1d", "globalavgpool1d"):
                layer_lines.append(f"    {var_name} = layers.GlobalAveragePooling1D(name='{var_name}')({p_in})")

            elif clean_ntype in ("globalmaxpooling2d", "globalmaxpool2d"):
                layer_lines.append(f"    {var_name} = layers.GlobalMaxPooling2D(name='{var_name}')({p_in})")

            elif clean_ntype in ("globalaveragepooling2d", "globalavgpool2d"):
                layer_lines.append(f"    {var_name} = layers.GlobalAveragePooling2D(name='{var_name}')({p_in})")

            elif clean_ntype == "lstm":
                units = int(props.get("units", 64))
                ret_seq = cls.coerce_bool(props.get("return_sequences", False), False)
                drop = float(props.get("dropout", 0.0))
                layer_lines.append(f"    {var_name} = layers.LSTM(units={units}, return_sequences={ret_seq}, dropout={drop}, name='{var_name}', trainable={trainable})({p_in})")

            elif clean_ntype == "gru":
                units = int(props.get("units", 64))
                ret_seq = cls.coerce_bool(props.get("return_sequences", False), False)
                layer_lines.append(f"    {var_name} = layers.GRU(units={units}, return_sequences={ret_seq}, name='{var_name}', trainable={trainable})({p_in})")

            elif clean_ntype == "simplernn":
                units = int(props.get("units", 64))
                ret_seq = cls.coerce_bool(props.get("return_sequences", False), False)
                act = props.get("activation", "tanh")
                layer_lines.append(f"    {var_name} = layers.SimpleRNN(units={units}, return_sequences={ret_seq}, activation='{act}', name='{var_name}', trainable={trainable})({p_in})")

            elif clean_ntype == "bidirectional":
                units = int(props.get("units", 64))
                ret_seq = cls.coerce_bool(props.get("return_sequences", False), False)
                sub_type = props.get("recurrent_type", "lstm").lower()
                sub_cls = "GRU" if sub_type == "gru" else "LSTM"
                layer_lines.append(f"    {var_name} = layers.Bidirectional(layers.{sub_cls}({units}, return_sequences={ret_seq}), name='{var_name}', trainable={trainable})({p_in})")

            elif clean_ntype == "timedistributed":
                units = int(props.get("units", 64))
                act = props.get("activation", "linear")
                layer_lines.append(f"    {var_name} = layers.TimeDistributed(layers.Dense(units={units}, activation='{act}'), name='{var_name}', trainable={trainable})({p_in})")

            elif clean_ntype in ("multiheadattention", "mha"):
                num_heads = int(props.get("num_heads", 4))
                key_dim = int(props.get("key_dim", 32))
                drop = float(props.get("dropout", 0.0))
                q_var = parent_vars[0]
                v_var = parent_vars[1] if len(parent_vars) > 1 else parent_vars[0]
                layer_lines.append(f"    {var_name} = layers.MultiHeadAttention(num_heads={num_heads}, key_dim={key_dim}, dropout={drop}, name='{var_name}', trainable={trainable})(query={q_var}, value={v_var})")

            elif clean_ntype == "attention":
                use_scale = cls.coerce_bool(props.get("use_scale", False), False)
                score_mode = str(props.get("score_mode", "dot"))
                drop = float(props.get("dropout", 0.0))
                q_var = parent_vars[0]
                v_var = parent_vars[1] if len(parent_vars) > 1 else parent_vars[0]
                layer_lines.append(f"    {var_name} = layers.Attention(use_scale={use_scale}, score_mode='{score_mode}', dropout={drop}, name='{var_name}', trainable={trainable})([{q_var}, {v_var}])")

            elif clean_ntype == "additiveattention":
                use_scale = cls.coerce_bool(props.get("use_scale", True), True)
                drop = float(props.get("dropout", 0.0))
                q_var = parent_vars[0]
                v_var = parent_vars[1] if len(parent_vars) > 1 else parent_vars[0]
                layer_lines.append(f"    {var_name} = layers.AdditiveAttention(use_scale={use_scale}, dropout={drop}, name='{var_name}', trainable={trainable})([{q_var}, {v_var}])")

            elif clean_ntype == "positionalencoding":
                d_model = int(props.get("d_model", 64))
                max_len = int(props.get("max_len", 2048))
                layer_lines.append(f"    {var_name} = PositionalEncoding(d_model={d_model}, max_len={max_len}, name='{var_name}', trainable={trainable})({p_in})")

            elif clean_ntype in ("clustering", "clusteringlayer"):
                n_clusters = int(props.get("n_clusters", props.get("clusters", 8)))
                alpha = float(props.get("alpha", 1.0))
                clustering_node_id = nid
                clustering_n_clusters = n_clusters
                layer_lines.append(f"    {var_name} = ClusteringLayer(n_clusters={n_clusters}, alpha={alpha}, name='{var_name}', trainable={trainable})({p_in})")

            elif clean_ntype in ("customlayer", "custom_layer", "customsignallayer"):
                layer_cls, filtered_kwargs = cls._resolve_custom_layer(props)
                kw_parts = [f"{k}={repr(v)}" for k, v in filtered_kwargs.items()]
                kw_parts.extend([f"name='{var_name}'", f"trainable={trainable}"])
                layer_lines.append(f"    {var_name} = {layer_cls.__name__}({', '.join(kw_parts)})({p_in})")

            elif clean_ntype in cls.MERGE_LAYER_CLASSES:
                if len(parent_vars) < 2:
                    layer_lines.append(f"    {var_name} = {p_in}")
                else:
                    merge_cls = cls.MERGE_LAYER_CLASSES[clean_ntype]
                    extra_args = ""
                    if clean_ntype == "concatenate":
                        axis = int(props.get("axis", -1))
                        extra_args = f", axis={axis}"
                    elif clean_ntype == "dot":
                        axes = int(props.get("axes", -1))
                        normalize = cls.coerce_bool(props.get("normalize", False), False)
                        extra_args = f", axes={axes}, normalize={normalize}"
                    layer_lines.append(f"    {var_name} = layers.{merge_cls}(name='{var_name}'{extra_args})([{', '.join(parent_vars)}])")

            elif clean_ntype == "identity":
                layer_lines.append(f"    {var_name} = layers.Identity(name='{var_name}')({p_in})")

            else:
                # Fallback activation/identity
                layer_lines.append(f"    {var_name} = layers.Identity(name='{var_name}')({p_in})")

        # Model inputs & outputs code
        inputs_list_str = ", ".join([var_names[nid] for nid in input_nodes])
        outputs_list_str = ", ".join([var_names[nid] for nid in output_nodes])

        model_code = "\n".join(layer_lines)

        # Custom layers code block
        custom_layers_code_parts: List[str] = []

        if has_clustering:
            custom_layers_code_parts.append("""
# =====================================================================
# IDEC Clustering Layer (Student's t-distribution)
# =====================================================================
@keras.saving.register_keras_serializable(package="signalml")
class ClusteringLayer(layers.Layer):
    \"\"\"
    Clustering layer converting latent representation into soft cluster assignments
    using Student's t-distribution kernel (IDEC / DEC).
    \"\"\"
    def __init__(self, n_clusters: int = 10, alpha: float = 1.0, initial_weights=None, **kwargs):
        super().__init__(**kwargs)
        self.n_clusters = int(n_clusters)
        self.alpha = float(alpha)
        self.initial_weights = initial_weights

    def build(self, input_shape):
        input_dim = int(input_shape[-1])
        self.clusters = self.add_weight(
            shape=(self.n_clusters, input_dim),
            initializer="glorot_uniform",
            trainable=True,
            name="clusters"
        )
        if self.initial_weights is not None:
            self.clusters.assign(self.initial_weights)
        super().build(input_shape)

    def call(self, inputs):
        expanded_inputs = ops.expand_dims(inputs, axis=1)
        expanded_clusters = ops.expand_dims(self.clusters, axis=0)
        dist_sq = ops.sum(ops.square(expanded_inputs - expanded_clusters), axis=-1)
        q = 1.0 / (1.0 + (dist_sq / self.alpha))
        q = ops.power(q, (self.alpha + 1.0) / 2.0)
        q = q / ops.maximum(ops.sum(q, axis=-1, keepdims=True), 1e-10)
        q = ops.clip(q, 1e-7, 1.0 - 1e-7)
        return q

    def compute_output_shape(self, input_shape):
        return (input_shape[0], self.n_clusters)

    def get_config(self):
        config = super().get_config()
        config.update({"n_clusters": self.n_clusters, "alpha": self.alpha})
        return config
""")

        if has_positional:
            custom_layers_code_parts.append("""
# =====================================================================
# Positional Encoding Layer for 1D Signals
# =====================================================================
@keras.saving.register_keras_serializable(package="signalml")
class PositionalEncoding(layers.Layer):
    def __init__(self, d_model: int, max_len: int = 5000, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.max_len = max_len
        pe = np.zeros((max_len, d_model), dtype=np.float32)
        position = np.arange(0, max_len, dtype=np.float32)[:, np.newaxis]
        div_term = np.exp(np.arange(0, d_model, 2, dtype=np.float32) * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = np.sin(position * div_term)
        pe[:, 1::2] = np.cos(position * div_term)
        self.pe = tf.constant(pe[np.newaxis, ...], dtype=tf.float32)

    def call(self, inputs):
        seq_len = tf.shape(inputs)[1]
        return inputs + self.pe[:, :seq_len, :]

    def get_config(self):
        config = super().get_config()
        config.update({"d_model": self.d_model, "max_len": self.max_len})
        return config
""")

        if custom_layer_nodes:
            seen_classes = set()
            for cn in custom_layer_nodes:
                cprops = cn.get("properties", {})
                code = cprops.get("code")
                layer_cls, _ = cls._resolve_custom_layer(cprops)
                cname = layer_cls.__name__
                if cname in seen_classes:
                    continue
                seen_classes.add(cname)
                if code and str(code).strip():
                    custom_layers_code_parts.append(f"\n# User Custom Layer: {cname}\n" + code.strip() + "\n")
                else:
                    custom_layers_code_parts.append(DEFAULT_CUSTOM_LAYER_TEMPLATE.strip() + "\n")

        custom_layers_block = "\n".join(custom_layers_code_parts)

        # Detect if model is IDEC (two outputs with one clustering output)
        is_idec = has_clustering and len(output_nodes) >= 2
        clustering_out_idx = 0
        if is_idec:
            for idx, out_id in enumerate(output_nodes):
                if cls.clean_node_type(nodes_by_id[out_id].get("type", "")) in ("clustering", "clusteringlayer"):
                    clustering_out_idx = idx
                    break

        dataset_filename = dataset_metadata.get("name", "dataset.csv") if dataset_metadata else "dataset.csv"
        val_split_val = float(val_split if val_split is not None else 0.2)
        test_split_val = float(test_split if test_split is not None else 0.0)
        seed_repr = repr(int(seed)) if seed is not None else "None"

        # Code generator assembly
        script = f'''"""
SignalML Generated Python Script — Keras Functional API Model
Model Name: {model_name}
Task Type: {task_type}
Architecture: Fully Topological Functional Model with Data Preprocessing Pipeline & CSV Exporter
"""

import os
import random
import sys
import numpy as np
import pandas as pd
import tensorflow as tf
import keras
from keras import layers, ops, models
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.cluster import KMeans

# Reproducibility & Split Configuration
RANDOM_SEED = {seed_repr}
VAL_SPLIT = {val_split_val}
TEST_SPLIT = {test_split_val}

if RANDOM_SEED is not None:
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    keras.utils.set_random_seed(RANDOM_SEED)

{custom_layers_block}

# =====================================================================
# 1. DATA PREPROCESSING & MULTI-CHANNEL DERIVATION PIPELINE
# =====================================================================
def build_signal_channels(base_signal, channels=None, normalize_channels=False, region_threshold=2.0, channel_names=None):
    \"\"\"
    Builds multi-channel derived signal representations:
    - 'raw': Original primary signal waveform x(t) (channel 0 if 3D)
    - 'raw_all': All channels from base_signal (0..C-1)
    - 'group:<name>': Named channel lookup in channel_names (case-insensitive fallback)
    - 'ch:<idx>' / 'channel:<idx>' / 'channel_<idx>': 0-based channel index
    - 'derivative_1': 1st derivative via np.gradient(x, axis=1)
    - 'derivative_2': 2nd derivative via np.gradient(np.gradient(x, axis=1), axis=1)
    - 'region_mask': Event mask where signal exceeds mean + threshold * std
    - 'envelope_rms': Moving RMS envelope
    - 'rolling_mean': Moving average baseline
    - 'rolling_std': Moving standard deviation
    - 'fft_magnitude': Real FFT magnitude spectrum interpolated to seq_len
    Supports per-channel derivation '<base_spec>:<derived_op>' (e.g. 'raw_all:derivative_1', 'ch:1:derivative_2').
    \"\"\"
    import re as _re
    from scipy.ndimage import uniform_filter1d as _uniform_filter1d

    arr = np.nan_to_num(np.asarray(base_signal, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim == 3:
        N, seq_len, num_raw_ch = arr.shape
        sig = arr[:, :, 0]
    else:
        arr = arr if arr.ndim == 2 else arr.reshape(arr.shape[0], -1)
        sig = arr
        N, seq_len = sig.shape
        num_raw_ch = 1

    if not channels:
        channels = ["raw"]

    w = max(3, seq_len // 32) if seq_len > 0 else 1

    def _canon(tok):
        c = str(tok).strip().lower().replace("-", "_")
        aliases = {{
            "raw": "raw", "original": "raw", "sig": "raw", "signal": "raw", "x": "raw",
            "raw_all": "raw_all", "all_raw": "raw_all",
            "derivative_1": "derivative_1", "d1": "derivative_1", "dx_dt": "derivative_1", "first_derivative": "derivative_1",
            "derivative_2": "derivative_2", "d2": "derivative_2", "d2x_dt2": "derivative_2", "second_derivative": "derivative_2",
            "region_mask": "region_mask", "regional_labels": "region_mask", "region_labels": "region_mask", "mask": "region_mask",
            "envelope_rms": "envelope_rms", "rms": "envelope_rms", "envelope": "envelope_rms",
            "rolling_mean": "rolling_mean", "smooth": "rolling_mean", "moving_average": "rolling_mean",
            "rolling_std": "rolling_std", "rolling_sigma": "rolling_std", "moving_std": "rolling_std",
            "fft_magnitude": "fft_magnitude", "fft": "fft_magnitude", "spectrum": "fft_magnitude",
        }}
        return aliases.get(c, c)

    def _get_ch(idx):
        if idx < 0 or idx >= num_raw_ch:
            raise ValueError(f"Channel index {{idx}} out of bounds for {{num_raw_ch}} channel(s).")
        return arr[:, :, idx].copy() if arr.ndim == 3 else sig.copy()

    def _derive(base_2d, op):
        if op == "raw":
            return base_2d.copy()
        if op == "derivative_1":
            return np.zeros_like(base_2d) if seq_len < 2 else np.gradient(base_2d, axis=1).astype(np.float32)
        if op == "derivative_2":
            return np.zeros_like(base_2d) if seq_len < 2 else np.gradient(np.gradient(base_2d, axis=1), axis=1).astype(np.float32)
        if op == "region_mask":
            th = np.mean(base_2d, axis=1, keepdims=True) + float(region_threshold) * np.std(base_2d, axis=1, keepdims=True)
            return (base_2d >= th).astype(np.float32)
        if op == "envelope_rms":
            return np.sqrt(np.maximum(0.0, _uniform_filter1d(base_2d ** 2, size=w, axis=1, mode="reflect"))).astype(np.float32)
        if op == "rolling_mean":
            return _uniform_filter1d(base_2d, size=w, axis=1, mode="reflect").astype(np.float32)
        if op == "rolling_std":
            mu = _uniform_filter1d(base_2d, size=w, axis=1, mode="reflect")
            mu2 = _uniform_filter1d(base_2d ** 2, size=w, axis=1, mode="reflect")
            return np.sqrt(np.maximum(0.0, mu2 - mu ** 2)).astype(np.float32)
        if op == "fft_magnitude":
            rfft = np.abs(np.fft.rfft(base_2d, axis=1))
            if rfft.shape[1] == seq_len:
                return rfft.astype(np.float32)
            x_in = np.linspace(0.0, 1.0, rfft.shape[1], endpoint=True)
            x_out = np.linspace(0.0, 1.0, seq_len, endpoint=True)
            out = np.empty((N, seq_len), dtype=np.float32)
            for i in range(N):
                out[i] = np.interp(x_out, x_in, rfft[i])
            return out
        raise ValueError(f"Unknown derived channel operation: '{{op}}'")

    def _finalize(ch_data, op):
        ch_data = np.nan_to_num(ch_data, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        if normalize_channels and op != "region_mask":
            m = np.mean(ch_data, axis=1, keepdims=True)
            s = np.std(ch_data, axis=1, keepdims=True)
            s = np.where(s < 1e-8, 1.0, s)
            ch_data = np.nan_to_num((ch_data - m) / s, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return ch_data

    ch_list = []
    for raw_c in channels:
        tok = str(raw_c).strip()
        if not tok:
            continue
        low = tok.lower()
        if low.startswith("group:"):
            rest = tok[6:]
            g_name, op = (rest.split(":", 1)[0].strip(), _canon(rest.split(":", 1)[1])) if ":" in rest else (rest.strip(), "raw")
            if not channel_names:
                raise ValueError(f"Channel group '{{g_name}}' requires channel_names.")
            if g_name in channel_names:
                idx = channel_names.index(g_name)
            else:
                lmap = {{str(n).strip().lower(): i for i, n in enumerate(channel_names)}}
                if g_name.lower() not in lmap:
                    raise ValueError(f"Unknown channel group '{{g_name}}'.")
                idx = lmap[g_name.lower()]
            ch_list.append(_finalize(_derive(_get_ch(idx), op), op))
        elif low.startswith("ch:") or low.startswith("channel:"):
            rest = tok[3:] if low.startswith("ch:") else tok[8:]
            idx_p, op = (rest.split(":", 1)[0].strip(), _canon(rest.split(":", 1)[1])) if ":" in rest else (rest.strip(), "raw")
            idx = int(idx_p)
            ch_list.append(_finalize(_derive(_get_ch(idx), op), op))
        elif _re.match(r"^channel_(-?\\d+)(?::(.+))?$", low):
            m = _re.match(r"^channel_(-?\\d+)(?::(.+))?$", low)
            idx = int(m.group(1))
            op = _canon(m.group(2)) if m.group(2) else "raw"
            ch_list.append(_finalize(_derive(_get_ch(idx), op), op))
        elif ":" in tok:
            base_p, op_p = tok.split(":", 1)
            base_k, op_k = _canon(base_p), _canon(op_p)
            if base_k == "raw_all":
                for c_idx in range(num_raw_ch):
                    ch_list.append(_finalize(_derive(_get_ch(c_idx), op_k), op_k))
            elif base_k == "raw":
                ch_list.append(_finalize(_derive(sig, op_k), op_k))
            else:
                raise ValueError(f"Unsupported channel specification: '{{tok}}'")
        else:
            key = _canon(tok)
            if key == "raw_all":
                for c_idx in range(num_raw_ch):
                    ch_list.append(_finalize(_get_ch(c_idx), "raw"))
            else:
                ch_list.append(_finalize(_derive(sig, key), key))
    return np.nan_to_num(np.stack(ch_list, axis=-1).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def load_and_preprocess_dataset(csv_path: str = "{dataset_filename}", scaler_type: str = "standard"):
    """
    Loads raw CSV dataset, extracts and preserves 'Input ID' and target labels,
    splits into Train / Val / Test BEFORE fitting StandardScaler/MinMaxScaler and
    OneHotEncoder strictly on the training split, and transforms Val/Test without leakage.
    """
    if not os.path.exists(csv_path):
        print(f"[!] Warning: File '{{csv_path}}' not found. Generating dummy dataset for demonstration.")
        n_samples = 120
        df = pd.DataFrame(np.random.randn(n_samples, 512))
        df.insert(0, "Input ID", [f"SIG_{{i:04d}}" for i in range(n_samples)])
        df["target"] = np.random.randint(0, 4, size=n_samples)
    else:
        df = pd.read_csv(csv_path)

    print(f"[*] Raw Dataset Loaded: {{df.shape[0]}} rows, {{df.shape[1]}} columns.")

    # 1.1 Input ID Separation
    id_col = None
    for candidate in ["Input ID", "input_id", "ID", "id", "SampleID", "signal_id", "Index"]:
        if candidate in df.columns:
            id_col = candidate
            break

    if id_col is not None:
        input_ids = df[id_col].values
        features_df = df.drop(columns=[id_col])
        print(f"[*] Preserved '{{id_col}}' for identification and final CSV export.")
    else:
        input_ids = np.array([f"sample_{{i}}" for i in range(len(df))])
        features_df = df.copy()

    # 1.2 Target Label Separation (if present)
    label_col = None
    for candidate in ["label", "target", "class", "y", "cluster"]:
        if candidate in features_df.columns:
            label_col = candidate
            break

    if label_col is not None:
        y_raw = features_df[label_col].values
        features_df = features_df.drop(columns=[label_col])
        print(f"[*] Separated target label column: '{{label_col}}'")
    else:
        y_raw = None

    # 1.3 Split indices FIRST before fitting any scaler or encoder (prevents data leakage)
    all_idx = np.arange(len(features_df))
    if TEST_SPLIT > 0.0:
        rem_idx, idx_test = train_test_split(all_idx, test_size=TEST_SPLIT, random_state=RANDOM_SEED)
    else:
        rem_idx, idx_test = all_idx, None
    if VAL_SPLIT > 0.0:
        rel_val = VAL_SPLIT / (1.0 - TEST_SPLIT) if TEST_SPLIT > 0.0 else VAL_SPLIT
        idx_train, idx_val = train_test_split(rem_idx, test_size=rel_val, random_state=RANDOM_SEED)
    else:
        idx_train, idx_val = rem_idx, None

    # 1.4 Numeric Scaling & Categorical One-Hot Encoding (fit STRICTLY on X_train)
    numeric_cols = features_df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = features_df.select_dtypes(exclude=[np.number]).columns.tolist()

    scaler = MinMaxScaler() if str(scaler_type).lower() == "minmax" else StandardScaler()
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")

    if numeric_cols:
        scaler.fit(features_df.iloc[idx_train][numeric_cols].fillna(0.0))
    if categorical_cols:
        encoder.fit(features_df.iloc[idx_train][categorical_cols].fillna("missing"))

    def _transform_split(sub_df):
        if numeric_cols:
            X_num = scaler.transform(sub_df[numeric_cols].fillna(0.0))
        else:
            X_num = np.empty((len(sub_df), 0))
        if categorical_cols:
            X_cat = encoder.transform(sub_df[categorical_cols].fillna("missing"))
            X_combined = np.hstack([X_num, X_cat])
        else:
            X_combined = X_num
        # Sequence Reshape: ensure shape matches 1D Convolutional input (samples, seq_len, 1)
        if X_combined.ndim == 2:
            return np.expand_dims(X_combined, axis=-1)
        return X_combined

    X_train = _transform_split(features_df.iloc[idx_train])
    X_val = _transform_split(features_df.iloc[idx_val]) if idx_val is not None else None
    X_test = _transform_split(features_df.iloc[idx_test]) if idx_test is not None else None
    X_all = _transform_split(features_df)

    y_train = y_raw[idx_train] if y_raw is not None else None
    y_val = y_raw[idx_val] if (y_raw is not None and idx_val is not None) else None
    y_test = y_raw[idx_test] if (y_raw is not None and idx_test is not None) else None

    print(f"[*] Processed Train Tensor Shape: {{X_train.shape}}")
    return {{
        "input_ids": input_ids,
        "X_all": X_all,
        "y_all": y_raw,
        "X_train": X_train,
        "y_train": y_train,
        "ids_train": input_ids[idx_train],
        "X_val": X_val,
        "y_val": y_val,
        "ids_val": input_ids[idx_val] if idx_val is not None else None,
        "X_test": X_test,
        "y_test": y_test,
        "ids_test": input_ids[idx_test] if idx_test is not None else None,
    }}


# =====================================================================
# 2. KERAS FUNCTIONAL API MODEL DEFINITION
# =====================================================================
def build_{model_name.replace(" ", "_")}() -> keras.Model:
    """
    Topologically constructs the Keras Functional API model architecture.
    """
{model_code}

    # Model Instantiation
    model = keras.Model(
        inputs=[{inputs_list_str}],
        outputs=[{outputs_list_str}],
        name="{model_name.replace(' ', '_')}"
    )
    return model


# =====================================================================
# 3. TRAINING & EVALUATION PIPELINE
# =====================================================================
def target_distribution(q: np.ndarray) -> np.ndarray:
    \"\"\"Calculates DEC / IDEC high-confidence target distribution P from soft assignments Q.\"\"\"
    weight = q ** 2 / q.sum(axis=0)
    return (weight.T / weight.sum(axis=1)).T


def main():
    print("=" * 70)
    print(" SignalML — Keras Functional API Model Pipeline")
    print("=" * 70)

    # 1. Load and Split Data (scalers/encoders fitted strictly on X_train)
    data_bundle = load_and_preprocess_dataset()
    input_ids = data_bundle["input_ids"]
    X_data = data_bundle["X_all"]
    X_train = data_bundle["X_train"]
    X_val = data_bundle["X_val"]
    X_test = data_bundle["X_test"]
    y_labels = data_bundle["y_all"]
    y_train_raw = data_bundle["y_train"]
    y_val_raw = data_bundle["y_val"]
    y_test_raw = data_bundle["y_test"]

    # 2. Build Model
    model = build_{model_name.replace(" ", "_")}()
    model.summary()

    # 3. Compile Model
'''

        if is_idec:
            loss_weights_code = "[0.1, 1.0]" if clustering_out_idx == 0 else "[1.0, 0.1]"
            losses_code = "['kld', 'mse']" if clustering_out_idx == 0 else "['mse', 'kld']"
            script += f'''
    print("[*] Detected IDEC Model: Compiling with dual losses {losses_code} and weights {loss_weights_code}...")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss={losses_code},
        loss_weights={loss_weights_code},
        metrics=[["accuracy"], ["mae"]]
    )

    # 4. Automated IDEC Initialization via KMeans STRICTLY on X_train Bottleneck Embeddings
    print("[*] Initializing Clustering centers via KMeans on training bottleneck embeddings...")
    clustering_layer = None
    for l in model.layers:
        if isinstance(l, ClusteringLayer) or l.__class__.__name__ == "ClusteringLayer":
            clustering_layer = l
            break

    if clustering_layer is not None and hasattr(clustering_layer, "input"):
        encoder = keras.Model(inputs=model.inputs, outputs=clustering_layer.input)
        bottleneck_features = encoder.predict(X_train, verbose=0)
        if bottleneck_features.ndim > 2:
            bottleneck_features = bottleneck_features.reshape(len(bottleneck_features), -1)
        n_clusters = clustering_layer.n_clusters
        kmeans = KMeans(n_clusters=n_clusters, n_init=20, random_state=RANDOM_SEED)
        kmeans.fit(bottleneck_features)
        clustering_layer.set_weights([kmeans.cluster_centers_])
        print(f"[+] Successfully initialized {{n_clusters}} cluster centers on X_train!")

    # Compute Initial Target Distributions P separately per split (no leakage across splits)
    preds_train = model.predict(X_train, verbose=0)
    q_train = preds_train[{clustering_out_idx}] if isinstance(preds_train, list) else preds_train
    P_train = target_distribution(q_train)

    if X_val is not None:
        preds_val = model.predict(X_val, verbose=0)
        q_val = preds_val[{clustering_out_idx}] if isinstance(preds_val, list) else preds_val
        P_val = target_distribution(q_val)
    else:
        P_val = None

    # Target sets for dual-output model
    if {clustering_out_idx} == 0:
        targets_train = [P_train, X_train]
        targets_val = [P_val, X_val] if X_val is not None else None
    else:
        targets_train = [X_train, P_train]
        targets_val = [X_val, P_val] if X_val is not None else None

    print("[*] Commencing IDEC Dual-Objective Training...")
    model.fit(
        X_train,
        targets_train,
        validation_data=(X_val, targets_val) if X_val is not None else None,
        epochs=10,
        batch_size=32,
        verbose=1
    )

    # 5. Inference & Exporting Results with Input ID
    print("[*] Running final inference on complete dataset...")
    final_preds = model.predict(X_data, verbose=0)
    q_final = final_preds[{clustering_out_idx}] if isinstance(final_preds, list) else final_preds
    assigned_clusters = np.argmax(q_final, axis=1)
    confidence = np.max(q_final, axis=1)

    export_df = pd.DataFrame({{"Input_ID": input_ids, "Assigned_Cluster": assigned_clusters, "Confidence": confidence}})
    for c in range(q_final.shape[1]):
        export_df[f"Cluster_{{c}}_Prob"] = q_final[:, c]

    output_csv_path = "{model_name.replace(' ', '_')}_idec_results.csv"
    export_df.to_csv(output_csv_path, index=False)
    print(f"[+] Results with Input ID successfully exported to '{{output_csv_path}}'!")
'''
        else:
            loss_choice = "sparse_categorical_crossentropy" if task_type == "classification" else "mse"
            metrics_choice = "['accuracy']" if task_type == "classification" else "['mae']"
            script += f'''
    print("[*] Compiling model with loss='{loss_choice}' and metrics={metrics_choice}...")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="{loss_choice}",
        metrics={metrics_choice}
    )

    # Align targets per pre-split subset (fitting already done strictly on X_train)
    y_train = y_train_raw if y_train_raw is not None else X_train
    y_val = (y_val_raw if y_val_raw is not None else X_val) if X_val is not None else None
    y_test = (y_test_raw if y_test_raw is not None else X_test) if X_test is not None else None

    print("[*] Training model...")
    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val) if X_val is not None else None,
        epochs=10,
        batch_size=32,
        verbose=1
    )
    if X_test is not None:
        test_metrics = model.evaluate(X_test, y_test, verbose=0)
        print(f"[+] Held-out Test Evaluation: {{test_metrics}}")

    # 4. Inference & CSV Export with Input ID
    print("[*] Running inference and exporting predictions...")
    preds = model.predict(X_data, verbose=0)
    export_df = pd.DataFrame({{"Input_ID": input_ids}})
    if preds.ndim > 1 and preds.shape[1] > 1:
        export_df["Predicted_Class"] = np.argmax(preds, axis=1)
        for c in range(preds.shape[1]):
            export_df[f"Class_{{c}}_Prob"] = preds[:, c]
    else:
        export_df["Prediction"] = preds.flatten()

    output_csv_path = "{model_name.replace(' ', '_')}_predictions.csv"
    export_df.to_csv(output_csv_path, index=False)
    print(f"[+] Predictions with Input ID successfully exported to '{{output_csv_path}}'!")
'''

        script += """
if __name__ == "__main__":
    main()
"""
        return script


sanitize_layer_name = KerasModelBuilder.sanitize_layer_name


