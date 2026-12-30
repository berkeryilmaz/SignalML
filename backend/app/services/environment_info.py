import copy
import functools
import importlib.metadata
import os
import platform
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

try:
    import tensorflow as tf  # type: ignore
except Exception:  # pragma: no cover
    tf = None  # type: ignore

_TRACKED_LIBRARIES = (
    "tensorflow",
    "keras",
    "scikit-learn",
    "numpy",
    "scipy",
    "pandas",
    "umap-learn",
    "fastapi",
    "pydantic",
    "reportlab",
)

_NVIDIA_CUDA_PACKAGES = (
    "nvidia-cuda-runtime-cu12",
    "nvidia-cuda-runtime",
)

_NVIDIA_CUDNN_PACKAGES = (
    "nvidia-cudnn-cu12",
    "nvidia-cudnn",
)


def _resolve_tf() -> Any:
    if tf is not None:
        return tf
    try:
        import tensorflow as tf_mod  # type: ignore

        return tf_mod
    except Exception:
        return None


def _get_cpu_model() -> Optional[str]:
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    parts = line.split(":", 1)
                    if len(parts) == 2:
                        model = parts[1].strip()
                        if model:
                            return model
    except Exception:
        pass
    proc = platform.processor()
    return proc.strip() if proc and proc.strip() else None


def _get_ram_total_gb() -> Optional[float]:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        kb = float(parts[1])
                        return round(kb / (1024.0 * 1024.0), 2)
    except Exception:
        pass

    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        phys_pages = os.sysconf("SC_PHYS_PAGES")
        if page_size > 0 and phys_pages > 0:
            return round((page_size * phys_pages) / (1024.0 ** 3), 2)
    except Exception:
        pass

    return None


def _detect_cuda_cudnn_versions(tf_mod: Any = None) -> Tuple[Optional[str], Optional[str]]:
    """
    Detect CUDA and cuDNN versions from tf.sysconfig.get_build_info(), falling back
    to importlib.metadata for NVIDIA pip wheels (e.g. tensorflow[and-cuda]) when None.
    """
    cuda_ver: Optional[str] = None
    cudnn_ver: Optional[str] = None

    if tf_mod is None:
        tf_mod = _resolve_tf()

    if tf_mod is not None:
        try:
            build_info = tf_mod.sysconfig.get_build_info()
            if isinstance(build_info, dict):
                raw_cuda = build_info.get("cuda_version")
                raw_cudnn = build_info.get("cudnn_version")
                if raw_cuda:
                    cuda_ver = str(raw_cuda)
                if raw_cudnn:
                    cudnn_ver = str(raw_cudnn)
        except Exception:
            pass

    if cuda_ver is None:
        for pkg in _NVIDIA_CUDA_PACKAGES:
            try:
                ver = importlib.metadata.version(pkg)
                if ver:
                    cuda_ver = str(ver)
                    break
            except Exception:
                continue

    if cudnn_ver is None:
        for pkg in _NVIDIA_CUDNN_PACKAGES:
            try:
                ver = importlib.metadata.version(pkg)
                if ver:
                    cudnn_ver = str(ver)
                    break
            except Exception:
                continue

    return cuda_ver, cudnn_ver


def get_gpu_memory_info(device: str = "GPU:0") -> Optional[Dict[str, float]]:
    """
    Return current and peak GPU VRAM usage in MB for `device`, or None when unavailable.
    """
    try:
        tf_mod = _resolve_tf()
        if tf_mod is None:
            return None
        mem_info = tf_mod.config.experimental.get_memory_info(device)
        if isinstance(mem_info, dict) and "current" in mem_info and "peak" in mem_info:
            current = float(mem_info["current"])
            peak = float(mem_info["peak"])
            return {
                "current_mb": round(current / (1024 ** 2), 2),
                "peak_mb": round(peak / (1024 ** 2), 2),
            }
    except Exception:
        pass
    return None


def probe_gpu_execution() -> Dict[str, Any]:
    """
    Uncached runtime GPU execution probe. Lists physical/logical GPUs, queries hardware
    device details, and runs a tiny real TensorFlow matmul op to verify actual GPU op
    placement vs silent CPU fallback.
    """
    result: Dict[str, Any] = {
        "gpu_available": False,
        "gpu_count": 0,
        "gpu_devices": [],
        "logical_gpu_count": 0,
        "logical_gpu_devices": [],
        "gpu_device_names": [],
        "gpu_details": [],
        "verified_gpu_execution": False,
        "execution_device": None,
        "cuda_version": None,
        "cudnn_version": None,
        "gpu_memory_mb": None,
        "built_with_cuda": False,
    }

    tf_mod = _resolve_tf()
    cuda_ver, cudnn_ver = _detect_cuda_cudnn_versions(tf_mod)
    result["cuda_version"] = cuda_ver
    result["cudnn_version"] = cudnn_ver

    if tf_mod is None:
        return result

    try:
        result["built_with_cuda"] = bool(tf_mod.test.is_built_with_cuda())
    except Exception:
        result["built_with_cuda"] = False

    phys_gpus: List[Any] = []
    try:
        phys_gpus = list(tf_mod.config.list_physical_devices("GPU") or [])
        gpu_devices = [str(getattr(d, "name", d)) for d in phys_gpus]
        result["gpu_devices"] = gpu_devices
        result["gpu_count"] = len(gpu_devices)
        result["gpu_available"] = len(gpu_devices) > 0
    except Exception:
        phys_gpus = []

    try:
        logical_gpus = list(tf_mod.config.list_logical_devices("GPU") or [])
        logical_devices = [str(getattr(d, "name", d)) for d in logical_gpus]
        result["logical_gpu_devices"] = logical_devices
        result["logical_gpu_count"] = len(logical_devices)
    except Exception:
        pass

    gpu_device_names: List[str] = []
    gpu_details: List[Dict[str, Any]] = []
    for d in phys_gpus:
        dev_id = str(getattr(d, "name", d))
        raw_details: Dict[str, Any] = {}
        try:
            fetched = tf_mod.config.experimental.get_device_details(d)
            if isinstance(fetched, dict):
                raw_details = fetched
        except Exception:
            raw_details = {}

        raw_name = raw_details.get("device_name")
        dev_name = str(raw_name).strip() if raw_name else None
        raw_cc = raw_details.get("compute_capability")
        if isinstance(raw_cc, (tuple, list)):
            comp_cap: Optional[str] = ".".join(str(part) for part in raw_cc)
        elif raw_cc is not None:
            comp_cap = str(raw_cc)
        else:
            comp_cap = None

        gpu_device_names.append(dev_name if dev_name else dev_id)
        gpu_details.append(
            {
                "device": dev_id,
                "device_name": dev_name,
                "compute_capability": comp_cap,
            }
        )

    result["gpu_device_names"] = gpu_device_names
    result["gpu_details"] = gpu_details

    try:
        a = tf_mod.constant([[1.0, 2.0], [3.0, 4.0]], dtype=tf_mod.float32)
        c = tf_mod.matmul(a, a)
        execution_device = str(getattr(c, "device", "") or "")
        result["execution_device"] = execution_device
        result["verified_gpu_execution"] = "GPU" in execution_device.upper()
    except Exception:
        pass

    if result["logical_gpu_count"] > 0:
        result["gpu_memory_mb"] = get_gpu_memory_info("GPU:0")
    else:
        result["gpu_memory_mb"] = None

    return result


def _get_gpu_cuda_info() -> Dict[str, Any]:
    probe = probe_gpu_execution()
    return {
        "gpu_available": probe["gpu_available"],
        "gpu_count": probe["gpu_count"],
        "gpu_devices": probe["gpu_devices"],
        "gpu_device_names": probe["gpu_device_names"],
        "logical_gpu_count": probe["logical_gpu_count"],
        "verified_gpu_execution": probe["verified_gpu_execution"],
        "execution_device": probe["execution_device"],
        "cuda_version": probe["cuda_version"],
        "cudnn_version": probe["cudnn_version"],
    }


def _get_library_versions() -> Dict[str, Optional[str]]:
    versions: Dict[str, Optional[str]] = {}
    for pkg in _TRACKED_LIBRARIES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except Exception:
            versions[pkg] = None
    return versions


@functools.lru_cache(maxsize=1)
def _collect_cached() -> Dict[str, Any]:
    return {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "platform": platform.platform(),
        },
        "hardware": {
            "cpu_count": os.cpu_count(),
            "cpu_model": _get_cpu_model(),
            "ram_total_gb": _get_ram_total_gb(),
        },
        "gpu_cuda": _get_gpu_cuda_info(),
        "libraries": _get_library_versions(),
    }


def collect_execution_environment() -> Dict[str, Any]:
    """Return a deep copy of the cached execution environment metadata."""
    env = copy.deepcopy(_collect_cached())
    env["captured_at_utc"] = datetime.now(timezone.utc).isoformat()
    return env
