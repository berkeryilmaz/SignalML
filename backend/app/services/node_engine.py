from typing import Dict, List, Any, Optional, Set, Tuple, Union
from collections import defaultdict, deque
from app.schemas.node import PortType, NodeGraph, GraphValidationResult, GraphLink, NodeDefinition


class NodeValidationError(Exception):
    """Raised when node graph validation fails."""
    pass


# Comprehensive Node Catalog for SignalML Workflow Engine
NODE_CATALOG: Dict[str, Dict[str, Any]] = {
    # Data & I/O
    "data_source": {
        "display_name": "Data Source",
        "category": "Data & I/O",
        "description": "Selects a registered dataset from the project",
        "inputs": [],
        "outputs": [{"name": "dataset", "type": PortType.DATASET}],
        "parameters": {
            "dataset_id": {"type": "string", "default": "", "description": "Dataset identifier"}
        }
    },
    "csv_parser": {
        "display_name": "CSV / TXT Parser",
        "category": "Data & I/O",
        "description": "Parses raw text/csv into structured numeric signals",
        "inputs": [{"name": "raw_data", "type": PortType.DATASET}],
        "outputs": [
            {"name": "signals", "type": PortType.SIGNAL},
            {"name": "labels", "type": PortType.LABEL_ARRAY}
        ],
        "parameters": {
            "delimiter": {"type": "string", "default": ","},
            "has_header": {"type": "boolean", "default": False},
            "label_col": {"type": "string", "default": ""}
        }
    },
    "train_test_split": {
        "display_name": "Train / Test Split",
        "category": "Data & I/O",
        "description": "Splits signals and optional labels into Train and Test branches with configurable ratio and random seed",
        "inputs": [
            {"name": "signals", "type": PortType.SIGNAL},
            {"name": "labels", "type": PortType.LABEL_ARRAY}
        ],
        "outputs": [
            {"name": "train_signals", "type": PortType.SIGNAL},
            {"name": "train_labels", "type": PortType.LABEL_ARRAY},
            {"name": "test_signals", "type": PortType.SIGNAL},
            {"name": "test_labels", "type": PortType.LABEL_ARRAY}
        ],
        "parameters": {
            "test_size": {"type": "float", "default": 0.2, "min": 0.05, "max": 0.8},
            "random_state": {"type": "int", "default": 42, "min": 0},
            "shuffle": {"type": "boolean", "default": True},
            "stratify": {"type": "boolean", "default": False}
        }
    },
    "balance_classes": {
        "display_name": "Balance Classes",
        "category": "Data & I/O",
        "description": "Balances signal class/group distribution (undersample, oversample, hybrid, signal_jitter, or SMOTE) using labels or dataset extra columns",
        "inputs": [
            {"name": "signals", "type": PortType.SIGNAL},
            {"name": "labels", "type": PortType.LABEL_ARRAY}
        ],
        "outputs": [
            {"name": "signals", "type": PortType.SIGNAL},
            {"name": "labels", "type": PortType.LABEL_ARRAY}
        ],
        "parameters": {
            "balance_columns": {"type": "string", "default": ""},
            "strategy": {
                "type": "select",
                "options": ["undersample", "oversample", "hybrid", "signal_jitter", "smote"],
                "default": "undersample"
            },
            "target_count": {"type": "int", "default": 0, "min": 0},
            "random_state": {"type": "int", "default": 42, "min": 0},
            "noise_std": {"type": "float", "default": 0.01, "min": 0.0, "max": 1.0},
            "k_neighbors": {"type": "int", "default": 5, "min": 1, "max": 50},
            "shuffle": {"type": "boolean", "default": True}
        }
    },
    "shuffle_dataset": {
        "display_name": "Shuffle Dataset",
        "category": "Data & I/O",
        "description": "Applies N deterministic row permutation passes (full, within_groups, or block) to signals, labels, sample IDs, and extra columns",
        "inputs": [
            {"name": "signals", "type": PortType.SIGNAL},
            {"name": "labels", "type": PortType.LABEL_ARRAY}
        ],
        "outputs": [
            {"name": "signals", "type": PortType.SIGNAL},
            {"name": "labels", "type": PortType.LABEL_ARRAY}
        ],
        "parameters": {
            "n_shuffles": {"type": "int", "default": 1, "min": 1, "max": 10000},
            "seed": {"type": "int", "default": 42, "min": 0},
            "mode": {
                "type": "select",
                "options": ["full", "within_groups", "block"],
                "default": "full"
            },
            "block_size": {"type": "int", "default": 10, "min": 2, "max": 100000},
            "shuffle_within_blocks": {"type": "boolean", "default": False},
            "shuffle_group_order": {"type": "boolean", "default": False},
            "preserve_head": {"type": "int", "default": 0, "min": 0},
            "preserve_tail": {"type": "int", "default": 0, "min": 0},
            "avoid_identity": {"type": "boolean", "default": False}
        }
    },
    # Signal Preprocessing
    "signal_truncate": {
        "display_name": "Signal Truncate",
        "category": "Signal Preprocessing",
        "description": "Truncates signals to specified length",
        "inputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "outputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "parameters": {
            "target_length": {"type": "int", "default": 512, "min": 1},
            "position": {"type": "select", "options": ["end", "start", "center"], "default": "end"}
        }
    },
    "signal_pad": {
        "display_name": "Signal Pad",
        "category": "Signal Preprocessing",
        "description": "Pads signals with zeros, edge, or reflect",
        "inputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "outputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "parameters": {
            "target_length": {"type": "int", "default": 1024, "min": 1},
            "mode": {"type": "select", "options": ["constant", "edge", "reflect"], "default": "constant"},
            "constant_value": {"type": "float", "default": 0.0}
        }
    },
    "fixed_length": {
        "display_name": "To Fixed Length",
        "category": "Signal Preprocessing",
        "description": "Truncates or pads signals to exact length N",
        "inputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "outputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "parameters": {
            "target_length": {"type": "int", "default": 512, "min": 1},
            "pad_mode": {"type": "select", "options": ["constant", "edge", "reflect"], "default": "constant"},
            "truncate_pos": {"type": "select", "options": ["end", "start", "center"], "default": "end"}
        }
    },
    "peak_window": {
        "display_name": "Peak Windowing",
        "category": "Signal Preprocessing",
        "description": "Cuts window of size M on left and K on right of max peak",
        "inputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "outputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "parameters": {
            "left_m": {"type": "int", "default": 100, "min": 0},
            "right_k": {"type": "int", "default": 200, "min": 0},
            "mode": {"type": "select", "options": ["max_abs", "max"], "default": "max_abs"}
        }
    },
    "normalize": {
        "display_name": "Normalize",
        "category": "Signal Preprocessing",
        "description": "Normalizes signals using Min-Max, Z-Score, Median, Mode, Gaussian Peak, Min Scaler, or Max Scaler",
        "inputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "outputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "parameters": {
            "method": {
                "type": "select",
                "options": [
                    "zscore",
                    "minmax",
                    "l1",
                    "l2",
                    "mean",
                    "median",
                    "first_n_median",
                    "first_n_mean",
                    "last_n_median",
                    "mode",
                    "gaussian_peak",
                    "linear_baseline",
                    "polynomial_baseline",
                    "rolling_baseline",
                    "scale_min",
                    "scale_max"
                ],
                "default": "zscore"
            },
            "per_signal": {"type": "boolean", "default": True},
            "scope": {"type": "select", "options": ["row", "column", "global"], "default": "row"},
            "min": {"type": "float", "default": 0.0},
            "max": {"type": "float", "default": 1.0}
        }
    },
    "normalize_l1": {
        "display_name": "L1 Normalization",
        "category": "Signal Preprocessing",
        "description": "Applies L1 normalization (unit Manhattan norm) along row, column, or global scope",
        "inputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "outputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "parameters": {
            "scope": {"type": "select", "options": ["row", "column", "global"], "default": "row"}
        }
    },
    "normalize_l2": {
        "display_name": "L2 Normalization",
        "category": "Signal Preprocessing",
        "description": "Applies L2 normalization (unit Euclidean norm) along row, column, or global scope",
        "inputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "outputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "parameters": {
            "scope": {"type": "select", "options": ["row", "column", "global"], "default": "row"}
        }
    },
    "transpose": {
        "display_name": "Transpose Matrix",
        "category": "Signal Preprocessing",
        "description": "Swaps rows and columns: (N, D) -> (D, N)",
        "inputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "outputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "parameters": {}
    },
    "first_n": {
        "display_name": "Select First N Samples",
        "category": "Signal Preprocessing",
        "description": "Selects the first N points from each signal",
        "inputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "outputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "parameters": {
            "n": {"type": "int", "default": 256, "min": 1}
        }
    },
    "last_n": {
        "display_name": "Select Last N Samples",
        "category": "Signal Preprocessing",
        "description": "Selects the last N points from each signal",
        "inputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "outputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "parameters": {
            "n": {"type": "int", "default": 256, "min": 1}
        }
    },
    "slice": {
        "display_name": "Slice Signals",
        "category": "Signal Preprocessing",
        "description": "Slices signals using start, optional stop, and stride",
        "inputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "outputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "parameters": {
            "start": {"type": "int", "default": 0},
            "stop": {"type": "string", "default": ""},
            "stride": {"type": "int", "default": 1, "min": 1}
        }
    },
    "align_starts": {
        "display_name": "Align Signal Onsets",
        "category": "Signal Preprocessing",
        "description": "Shifts each signal so first sample exceeding threshold_ratio * max|x| aligns to index 0",
        "inputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "outputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "parameters": {
            "threshold_ratio": {"type": "float", "default": 0.1, "min": 0.0, "max": 1.0}
        }
    },
    "align_ends": {
        "display_name": "Align Signal Offsets",
        "category": "Signal Preprocessing",
        "description": "Shifts each signal so last sample exceeding threshold_ratio * max|x| aligns to the end",
        "inputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "outputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "parameters": {
            "threshold_ratio": {"type": "float", "default": 0.1, "min": 0.0, "max": 1.0}
        }
    },
    "savgol_filter": {
        "display_name": "Savitzky-Golay Filter",
        "category": "Signal Preprocessing",
        "description": "Applies 1D Savitzky-Golay polynomial smoothing or derivative filter",
        "inputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "outputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "parameters": {
            "window_length": {"type": "int", "default": 11, "min": 3},
            "polyorder": {"type": "int", "default": 3, "min": 1, "max": 7},
            "deriv": {"type": "int", "default": 0, "min": 0, "max": 2},
            "mode": {"type": "select", "options": ["interp", "mirror", "nearest", "constant", "wrap"], "default": "interp"}
        }
    },
    "moving_average": {
        "display_name": "Moving Average Filter",
        "category": "Signal Preprocessing",
        "description": "Applies 1D moving average (boxcar mean) smoothing filter",
        "inputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "outputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "parameters": {
            "window_size": {"type": "int", "default": 11, "min": 1},
            "mode": {"type": "select", "options": ["nearest", "reflect", "mirror", "constant", "wrap"], "default": "nearest"}
        }
    },
    "moving_median": {
        "display_name": "Moving Median Filter",
        "category": "Signal Preprocessing",
        "description": "Applies 1D moving median filter (robust to spikes and impulse noise)",
        "inputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "outputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "parameters": {
            "window_size": {"type": "int", "default": 11, "min": 3},
            "mode": {"type": "select", "options": ["nearest", "reflect", "mirror", "constant", "wrap"], "default": "nearest"}
        }
    },
    "gaussian_filter": {
        "display_name": "Gaussian Filter",
        "category": "Signal Preprocessing",
        "description": "Applies 1D Gaussian smoothing filter",
        "inputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "outputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "parameters": {
            "sigma": {"type": "float", "default": 2.0, "min": 0.1},
            "truncate": {"type": "float", "default": 4.0, "min": 1.0},
            "mode": {"type": "select", "options": ["nearest", "reflect", "mirror", "constant", "wrap"], "default": "nearest"}
        }
    },
    "round_precision": {
        "display_name": "Precision / Rounding",
        "category": "Signal Preprocessing",
        "description": "Rounds or quantizes signal values to specified decimal places or significant figures",
        "inputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "outputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "parameters": {
            "decimals": {"type": "int", "default": 4, "min": -6, "max": 10},
            "mode": {"type": "select", "options": ["round", "floor", "ceil", "trunc", "significant"], "default": "round"}
        }
    },
    "handle_missing": {
        "display_name": "Missing Value Handler",
        "category": "Signal Preprocessing",
        "description": "Handles NaN/Inf values via interpolation, fill value, mean, or row drop",
        "inputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "outputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "parameters": {
            "strategy": {"type": "select", "options": ["interpolate", "fill_value", "fill_mean", "drop"], "default": "interpolate"},
            "fill_value": {"type": "float", "default": 0.0}
        }
    },
    "saved_pipeline": {
        "display_name": "Load Processing Pipeline",
        "category": "Signal Preprocessing",
        "description": "Loads and applies a saved Signal Processing & Preprocessing Pipeline preset",
        "inputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "outputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "parameters": {
            "pipeline_id": {"type": "string", "default": "", "description": "Saved signal preprocessing pipeline"}
        }
    },
    "reverse_signals": {
        "display_name": "Reverse Filter",
        "category": "Signal Preprocessing",
        "description": "Inverts signal polarity (-x) or reverses time axis (x[::-1])",
        "inputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "outputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "parameters": {
            "mode": {"type": "select", "options": ["polarity", "time", "both"], "default": "polarity"}
        }
    },
    "scale_min": {
        "display_name": "Min Scaler",
        "category": "Signal Preprocessing",
        "description": "Scales signal by its minimum value (x / |min|, x / min, or x - min)",
        "inputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "outputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "parameters": {
            "mode": {"type": "select", "options": ["divide_abs_min", "divide_min", "subtract_min"], "default": "divide_abs_min"},
            "per_signal": {"type": "boolean", "default": True}
        }
    },
    "scale_max": {
        "display_name": "Max Scaler",
        "category": "Signal Preprocessing",
        "description": "Scales signal by its maximum value (x / max or x / max|x|) preserving 0 baseline",
        "inputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "outputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "parameters": {
            "mode": {"type": "select", "options": ["divide_max", "divide_max_abs"], "default": "divide_max"},
            "per_signal": {"type": "boolean", "default": True}
        }
    },
    "subtract_median": {
        "display_name": "Median Baseline Subtraction",
        "category": "Signal Preprocessing",
        "description": "Subtracts signal median so baseline is centered at 0",
        "inputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "outputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "parameters": {
            "per_signal": {"type": "boolean", "default": True}
        }
    },
    "subtract_mode": {
        "display_name": "Mode Baseline Subtraction",
        "category": "Signal Preprocessing",
        "description": "Subtracts the most frequent amplitude (mode) so baseline is centered at 0",
        "inputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "outputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "parameters": {
            "bins": {"type": "int", "default": 100, "min": 0},
            "per_signal": {"type": "boolean", "default": True}
        }
    },
    "subtract_gaussian_peak": {
        "display_name": "Gaussian Peak Baseline",
        "category": "Signal Preprocessing",
        "description": "Builds amplitude histogram, fits a Gaussian to the peak lobe, and subtracts peak center",
        "inputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "outputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "parameters": {
            "bins": {"type": "int", "default": 100, "min": 16},
            "fit_window_bins": {"type": "int", "default": 5, "min": 2},
            "per_signal": {"type": "boolean", "default": True}
        }
    },
    "subtract_mean": {
        "display_name": "Mean (DC) Baseline Subtraction",
        "category": "Signal Preprocessing",
        "description": "Subtracts signal arithmetic mean (DC offset) so baseline is centered at 0",
        "inputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "outputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "parameters": {
            "per_signal": {"type": "boolean", "default": True}
        }
    },
    "subtract_first_n_median": {
        "display_name": "First N Median Baseline",
        "category": "Signal Preprocessing",
        "description": "Subtracts the median of the first N pre-trigger samples from the full signal",
        "inputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "outputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "parameters": {
            "n": {"type": "int", "default": 50, "min": 1},
            "per_signal": {"type": "boolean", "default": True}
        }
    },
    "subtract_first_n_mean": {
        "display_name": "First N Mean Baseline",
        "category": "Signal Preprocessing",
        "description": "Subtracts the mean of the first N pre-trigger samples from the full signal",
        "inputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "outputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "parameters": {
            "n": {"type": "int", "default": 50, "min": 1},
            "per_signal": {"type": "boolean", "default": True}
        }
    },
    "subtract_last_n_median": {
        "display_name": "Last N Tail Baseline",
        "category": "Signal Preprocessing",
        "description": "Subtracts the median or mean of the last N tail samples from the full signal",
        "inputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "outputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "parameters": {
            "n": {"type": "int", "default": 50, "min": 1},
            "stat": {"type": "select", "options": ["median", "mean"], "default": "median"},
            "per_signal": {"type": "boolean", "default": True}
        }
    },
    "subtract_linear_baseline": {
        "display_name": "Linear Baseline Detrend",
        "category": "Signal Preprocessing",
        "description": "Subtracts a linear baseline ramp connecting start/end edges or OLS fit",
        "inputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "outputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "parameters": {
            "mode": {"type": "select", "options": ["edge", "ols"], "default": "edge"},
            "n_edge": {"type": "int", "default": 50, "min": 1},
            "stat": {"type": "select", "options": ["median", "mean"], "default": "median"}
        }
    },
    "subtract_polynomial_baseline": {
        "display_name": "Polynomial Baseline Fit",
        "category": "Signal Preprocessing",
        "description": "Fits and subtracts a polynomial curve with automatic pulse peak exclusion",
        "inputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "outputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "parameters": {
            "degree": {"type": "int", "default": 2, "min": 1, "max": 8},
            "exclude_peak_sigma": {"type": "float", "default": 2.0, "min": 0.0}
        }
    },
    "subtract_rolling_baseline": {
        "display_name": "Rolling Baseline Removal",
        "category": "Signal Preprocessing",
        "description": "Subtracts a local sliding-window median, mean, or morphological opening baseline",
        "inputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "outputs": [{"name": "signals", "type": PortType.SIGNAL}],
        "parameters": {
            "window_size": {"type": "int", "default": 101, "min": 3},
            "method": {"type": "select", "options": ["median", "mean", "min_opening"], "default": "median"}
        }
    },
    # Neural Networks & Features
    "nn_model": {
        "display_name": "Load Saved Model",
        "category": "Model & Inference",
        "description": "Loads a saved neural network model from the project",
        "inputs": [],
        "outputs": [{"name": "model", "type": PortType.MODEL}],
        "parameters": {
            "model_id": {"type": "string", "default": "", "description": "Saved project model"}
        }
    },
    "model_train": {
        "display_name": "Train Model",
        "category": "Model & Inference",
        "description": "Trains a connected/saved Keras model or built-in architecture preset on signals",
        "inputs": [
            {"name": "signals", "type": PortType.SIGNAL},
            {"name": "labels", "type": PortType.LABEL_ARRAY},
            {"name": "model", "type": PortType.MODEL}
        ],
        "outputs": [
            {"name": "trained_model", "type": PortType.MODEL},
            {"name": "metrics", "type": PortType.ANY}
        ],
        "parameters": {
            "architecture": {
                "type": "select",
                "options": ["autoencoder_1d", "cnn1d_classifier", "mlp_classifier", "saved_model"],
                "default": "autoencoder_1d"
            },
            "model_id": {"type": "string", "default": "", "description": "Optional saved model to train"},
            "model_name": {"type": "string", "default": "", "description": "Name for trained model"},
            "epochs": {"type": "int", "default": 10, "min": 1},
            "batch_size": {"type": "int", "default": 32, "min": 1},
            "learning_rate": {"type": "float", "default": 0.001, "min": 1e-6},
            "validation_split": {"type": "float", "default": 0.2, "min": 0.0, "max": 0.5},
            "test_split": {"type": "float", "default": 0.0, "min": 0.0, "max": 0.5},
            "random_state": {"type": "int", "default": 42, "min": 0},
            "shuffle": {"type": "boolean", "default": True},
            "stratify": {"type": "boolean", "default": False},
            "latent_dim": {"type": "int", "default": 16, "min": 2},
            "optimizer": {"type": "select", "options": ["adam", "adamw", "sgd", "rmsprop"], "default": "adam"}
        }
    },
    "model_predict": {
        "display_name": "Model Predict / Encode",
        "category": "Model & Inference",
        "description": "Runs forward pass (classification probabilities, regression, or reconstruction)",
        "inputs": [
            {"name": "model", "type": PortType.MODEL},
            {"name": "signals", "type": PortType.SIGNAL}
        ],
        "outputs": [{"name": "predictions", "type": PortType.FEATURE_MATRIX}],
        "parameters": {
            "model_id": {"type": "string", "default": ""},
            "batch_size": {"type": "int", "default": 64, "min": 1}
        }
    },
    "model_evaluate": {
        "display_name": "Model Evaluate",
        "category": "Model & Inference",
        "description": "Computes academic metrics (MSE/MAE/RMSE/R² or Accuracy/Macro-Precision/Recall/F1)",
        "inputs": [
            {"name": "model", "type": PortType.MODEL},
            {"name": "signals", "type": PortType.SIGNAL},
            {"name": "labels", "type": PortType.LABEL_ARRAY}
        ],
        "outputs": [
            {"name": "metrics", "type": PortType.ANY},
            {"name": "predictions", "type": PortType.FEATURE_MATRIX}
        ],
        "parameters": {
            "model_id": {"type": "string", "default": ""},
            "task": {"type": "select", "options": ["auto", "reconstruction", "classification", "regression"], "default": "auto"},
            "batch_size": {"type": "int", "default": 64, "min": 1}
        }
    },
    "feature_extractor": {
        "display_name": "Feature Extractor",
        "category": "Model & Inference",
        "description": "Extracts intermediate layer activations from a model (auto-picks bottleneck if blank)",
        "inputs": [
            {"name": "model", "type": PortType.MODEL},
            {"name": "signals", "type": PortType.SIGNAL}
        ],
        "outputs": [{"name": "features", "type": PortType.FEATURE_MATRIX}],
        "parameters": {
            "model_id": {"type": "string", "default": ""},
            "layer_name": {"type": "string", "default": ""},
            "batch_size": {"type": "int", "default": 32, "min": 1},
            "save_features": {"type": "boolean", "default": True}
        }
    },
    # Clustering & Analysis
    "clustering_kmeans": {
        "display_name": "K-Means Clustering",
        "category": "Clustering & Analysis",
        "description": "Partitions features into K clusters",
        "inputs": [{"name": "features", "type": PortType.FEATURE_MATRIX}],
        "outputs": [{"name": "cluster_results", "type": PortType.CLUSTER_RESULTS}],
        "parameters": {
            "n_clusters": {"type": "int", "default": 3, "min": 2},
            "standardize": {"type": "boolean", "default": True},
            "random_state": {"type": "int", "default": 42},
            "save_run": {"type": "boolean", "default": True}
        }
    },
    "clustering_dbscan": {
        "display_name": "DBSCAN Clustering",
        "category": "Clustering & Analysis",
        "description": "Density-based spatial clustering of applications with noise",
        "inputs": [{"name": "features", "type": PortType.FEATURE_MATRIX}],
        "outputs": [{"name": "cluster_results", "type": PortType.CLUSTER_RESULTS}],
        "parameters": {
            "eps": {"type": "float", "default": 0.5, "min": 0.01},
            "min_samples": {"type": "int", "default": 5, "min": 1},
            "standardize": {"type": "boolean", "default": True},
            "save_run": {"type": "boolean", "default": True}
        }
    },
    "clustering_hdbscan": {
        "display_name": "HDBSCAN Clustering",
        "category": "Clustering & Analysis",
        "description": "Hierarchical density-based clustering",
        "inputs": [{"name": "features", "type": PortType.FEATURE_MATRIX}],
        "outputs": [{"name": "cluster_results", "type": PortType.CLUSTER_RESULTS}],
        "parameters": {
            "min_cluster_size": {"type": "int", "default": 5, "min": 2},
            "min_samples": {"type": "int", "default": 5, "min": 1},
            "cluster_selection_epsilon": {"type": "float", "default": 0.0, "min": 0.0},
            "cluster_selection_method": {"type": "select", "options": ["eom", "leaf"], "default": "eom"},
            "standardize": {"type": "boolean", "default": True},
            "save_run": {"type": "boolean", "default": True}
        }
    },
    "clustering_optics": {
        "display_name": "OPTICS Clustering",
        "category": "Clustering & Analysis",
        "description": "Ordering points to identify the clustering structure",
        "inputs": [{"name": "features", "type": PortType.FEATURE_MATRIX}],
        "outputs": [{"name": "cluster_results", "type": PortType.CLUSTER_RESULTS}],
        "parameters": {
            "min_samples": {"type": "int", "default": 5, "min": 2},
            "xi": {"type": "float", "default": 0.05, "min": 0.001, "max": 0.99},
            "max_eps": {"type": "float", "default": 0.0, "min": 0.0},
            "standardize": {"type": "boolean", "default": True},
            "save_run": {"type": "boolean", "default": True}
        }
    },
    "clustering_idec": {
        "display_name": "IDEC Deep Clustering",
        "category": "Clustering & Analysis",
        "description": "Deep Embedded Clustering with Autoencoder neural network",
        "inputs": [
            {"name": "features", "type": PortType.FEATURE_MATRIX},
            {"name": "model", "type": PortType.MODEL}
        ],
        "outputs": [{"name": "cluster_results", "type": PortType.CLUSTER_RESULTS}],
        "parameters": {
            "model_id": {"type": "string", "default": ""},
            "n_clusters": {"type": "int", "default": 5, "min": 2},
            "epochs": {"type": "int", "default": 15, "min": 0},
            "pretrain_epochs": {"type": "int", "default": 5, "min": 0},
            "gamma": {"type": "float", "default": 0.1, "min": 0.01},
            "save_run": {"type": "boolean", "default": True}
        }
    },
    "pca_analysis": {
        "display_name": "PCA Analysis",
        "category": "Clustering & Analysis",
        "description": "Principal Component Analysis for 2D/3D visualization",
        "inputs": [{"name": "features", "type": PortType.FEATURE_MATRIX}],
        "outputs": [{"name": "pca_coords", "type": PortType.PCA_COORDINATES}],
        "parameters": {
            "n_components": {"type": "int", "default": 3, "min": 2, "max": 3},
            "standardize": {"type": "boolean", "default": True}
        }
    },
    # Export
    "save_dataset": {
        "display_name": "Save Processed Dataset",
        "category": "Export",
        "description": "Persists processed signals or features as a dataset in the project",
        "inputs": [
            {"name": "signals", "type": PortType.SIGNAL},
            {"name": "labels", "type": PortType.LABEL_ARRAY}
        ],
        "outputs": [{"name": "dataset", "type": PortType.DATASET}],
        "parameters": {
            "dataset_name": {"type": "string", "default": "Workflow Processed Dataset"}
        }
    },
    "signal_export": {
        "display_name": "Signal Export",
        "category": "Export",
        "description": "Exports signals to exact N length CSV or NPY",
        "inputs": [
            {"name": "signals", "type": PortType.SIGNAL},
            {"name": "labels", "type": PortType.LABEL_ARRAY}
        ],
        "outputs": [],
        "parameters": {
            "target_length": {"type": "int", "default": 512},
            "output_format": {"type": "select", "options": ["csv", "txt", "npy", "npz"], "default": "csv"},
            "filename": {"type": "string", "default": "exported_signals"},
            "include_id": {"type": "boolean", "default": True}
        }
    }
}


def are_types_compatible(source_type: str, target_type: str) -> bool:
    """
    Checks if an output port type can connect to an input port type.
    """
    if source_type == PortType.ANY or target_type == PortType.ANY:
        return True
    if source_type == target_type:
        return True

    array_types = (PortType.SIGNAL, PortType.NUMERIC_ARRAY, PortType.FEATURE_MATRIX, PortType.PCA_COORDINATES)
    if target_type in (PortType.FEATURE_MATRIX, PortType.NUMERIC_ARRAY, PortType.SIGNAL) and source_type in array_types:
        return True
    if target_type == PortType.LABEL_ARRAY and source_type == PortType.CLUSTER_RESULTS:
        return True

    return False


class NodeEngine:
    @staticmethod
    def get_node_catalog() -> Dict[str, Any]:
        """Returns the full catalog of available workflow nodes."""
        return NODE_CATALOG

    @staticmethod
    def parse_graph(graph_data: Union[Dict[str, Any], NodeGraph]) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Normalizes and parses nodes and links from graph payload.
        Handles both LiteGraph and custom graph JSON layouts.
        """
        if isinstance(graph_data, NodeGraph):
            raw_nodes = [n.model_dump() for n in graph_data.nodes]
            raw_links = graph_data.links
        else:
            raw_nodes = graph_data.get("nodes", [])
            raw_links = graph_data.get("links", [])

        nodes_by_id = {}
        for n in raw_nodes:
            n_id = str(n.get("id"))
            nodes_by_id[n_id] = n

        normalized_links = []
        for l in raw_links:
            if isinstance(l, list):
                # LiteGraph format: [id, origin_id, origin_slot, target_id, target_slot, type]
                if len(l) >= 5:
                    normalized_links.append({
                        "id": str(l[0]),
                        "origin_id": str(l[1]),
                        "origin_slot": int(l[2]),
                        "target_id": str(l[3]),
                        "target_slot": int(l[4]),
                        "type": l[5] if len(l) > 5 else "Any"
                    })
            elif isinstance(l, dict):
                normalized_links.append({
                    "id": str(l.get("id", "")),
                    "origin_id": str(l.get("origin_id")),
                    "origin_slot": int(l.get("origin_slot", 0)),
                    "target_id": str(l.get("target_id")),
                    "target_slot": int(l.get("target_slot", 0)),
                    "type": l.get("type", "Any")
                })

        return nodes_by_id, normalized_links

    @staticmethod
    def validate_graph(graph_data: Union[Dict[str, Any], NodeGraph]) -> GraphValidationResult:
        """
        Validates graph structure, checks port types, and detects cycles.
        Returns execution order if graph is an acyclic DAG.
        """
        nodes_by_id, links = NodeEngine.parse_graph(graph_data)
        errors: List[str] = []
        warnings: List[str] = []

        if not nodes_by_id:
            return GraphValidationResult(
                valid=False,
                errors=["Graph is empty. Please add nodes."],
                warnings=[]
            )

        # Adjacency and in-degree for cycle detection
        adj: Dict[str, List[str]] = defaultdict(list)
        in_degree: Dict[str, int] = {n_id: 0 for n_id in nodes_by_id}

        # Check links
        for link in links:
            origin_id = link["origin_id"]
            target_id = link["target_id"]

            if origin_id not in nodes_by_id:
                errors.append(f"Link references non-existent origin node {origin_id}")
                continue
            if target_id not in nodes_by_id:
                errors.append(f"Link references non-existent target node {target_id}")
                continue

            origin_node = nodes_by_id[origin_id]
            target_node = nodes_by_id[target_id]

            # Port boundary checks: fallback to catalog definitions if not in node dict
            origin_type = origin_node.get("type", "")
            target_type = target_node.get("type", "")

            cat_origin = NODE_CATALOG.get(origin_type, {})
            cat_target = NODE_CATALOG.get(target_type, {})

            origin_outputs = origin_node.get("outputs") or cat_origin.get("outputs", [])
            target_inputs = target_node.get("inputs") or cat_target.get("inputs", [])

            if link["origin_slot"] < 0 or link["origin_slot"] >= len(origin_outputs):
                errors.append(f"Node {origin_id} output slot {link['origin_slot']} out of bounds")
                continue
            if link["target_slot"] < 0 or link["target_slot"] >= len(target_inputs):
                errors.append(f"Node {target_id} input slot {link['target_slot']} out of bounds")
                continue

            origin_port = origin_outputs[link["origin_slot"]]
            target_port = target_inputs[link["target_slot"]]

            src_type = origin_port.get("type", "Any")
            dst_type = target_port.get("type", "Any")

            if not are_types_compatible(src_type, dst_type):
                errors.append(
                    f"Type mismatch: cannot connect {origin_node.get('type')} [{src_type}] to {target_node.get('type')} [{dst_type}]"
                )

            adj[origin_id].append(target_id)
            in_degree[target_id] += 1

        # Cycle detection using Kahn's algorithm
        queue = deque([n_id for n_id, deg in in_degree.items() if deg == 0])
        execution_order: List[str] = []

        while queue:
            curr = queue.popleft()
            execution_order.append(curr)

            for neighbor in adj[curr]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        if len(execution_order) < len(nodes_by_id):
            errors.append("Cycle detected in graph! Workflow must be a Directed Acyclic Graph (DAG).")
            return GraphValidationResult(
                valid=False,
                errors=errors,
                warnings=warnings,
                execution_order=[]
            )

        return GraphValidationResult(
            valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            execution_order=execution_order
        )
