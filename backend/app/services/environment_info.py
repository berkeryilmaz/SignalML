import copy
import functools
import importlib.metadata
import os
import platform
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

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


def _get_gpu_cuda_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "gpu_available": False,
        "gpu_count": 0,
        "gpu_devices": [],
        "cuda_version": None,
        "cudnn_version": None,
    }
    try:
        import tensorflow as tf  # type: ignore

        try:
            gpus = tf.config.list_physical_devices("GPU")
            gpu_devices: List[str] = [str(getattr(d, "name", d)) for d in gpus]
            info["gpu_available"] = len(gpu_devices) > 0
            info["gpu_count"] = len(gpu_devices)
            info["gpu_devices"] = gpu_devices
        except Exception:
            pass

        try:
            build_info = tf.sysconfig.get_build_info()
            if isinstance(build_info, dict):
                cuda_ver = build_info.get("cuda_version")
                cudnn_ver = build_info.get("cudnn_version")
                info["cuda_version"] = str(cuda_ver) if cuda_ver else None
                info["cudnn_version"] = str(cudnn_ver) if cudnn_ver else None
        except Exception:
            pass
    except Exception:
        pass

    return info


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
