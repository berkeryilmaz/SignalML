"""
Tests for TensorFlow GPU execution verification, CUDA/cuDNN fallback version detection,
VRAM telemetry, /health + MCP health payloads, training device telemetry, and Dockerfile.gpu hardening.
"""

from __future__ import annotations

import importlib.metadata
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core import config as app_config
from app.core.database import ensure_default_project, init_database
from app.main import app
from app.mcp.resources import _get_health_payload
from app.mcp.tools.system_projects import _collect_system_health
from app.services import environment_info
from app.services.environment_info import (
    _detect_cuda_cudnn_versions,
    _get_gpu_cuda_info,
    get_gpu_memory_info,
    probe_gpu_execution,
)
from app.services.training_service import TrainingService


EXPECTED_PROBE_KEYS = {
    "gpu_available",
    "gpu_count",
    "gpu_devices",
    "logical_gpu_count",
    "logical_gpu_devices",
    "gpu_device_names",
    "gpu_details",
    "verified_gpu_execution",
    "execution_device",
    "cuda_version",
    "cudnn_version",
    "gpu_memory_mb",
    "built_with_cuda",
}


def _make_fake_tf(
    *,
    physical_gpus: List[str],
    logical_gpus: List[str],
    device_details: Optional[Dict[str, Dict[str, Any]]] = None,
    op_device: str = "/job:localhost/replica:0/task:0/device:CPU:0",
    memory_info: Optional[Dict[str, int]] = None,
    build_info: Optional[Dict[str, Any]] = None,
    built_with_cuda: bool = False,
) -> Any:
    phys_objs = [SimpleNamespace(name=n, device_type="GPU") for n in physical_gpus]
    log_objs = [SimpleNamespace(name=n, device_type="GPU") for n in logical_gpus]
    details_map = device_details or {}

    def _list_physical(dev_type: str = "GPU"):
        return phys_objs if dev_type == "GPU" else []

    def _list_logical(dev_type: str = "GPU"):
        return log_objs if dev_type == "GPU" else []

    def _get_device_details(dev: Any) -> Dict[str, Any]:
        return details_map.get(getattr(dev, "name", str(dev)), {})

    def _get_memory_info(device: str) -> Dict[str, int]:
        if memory_info is None:
            raise ValueError(f"Memory info unavailable for {device}")
        return memory_info

    return SimpleNamespace(
        float32="float32",
        constant=lambda val, dtype=None: SimpleNamespace(val=val, dtype=dtype, device=op_device),
        matmul=lambda a, b: SimpleNamespace(device=op_device),
        sysconfig=SimpleNamespace(get_build_info=lambda: (build_info if build_info is not None else {})),
        test=SimpleNamespace(is_built_with_cuda=lambda: built_with_cuda),
        config=SimpleNamespace(
            list_physical_devices=_list_physical,
            list_logical_devices=_list_logical,
            experimental=SimpleNamespace(
                get_device_details=_get_device_details,
                get_memory_info=_get_memory_info,
            ),
        ),
    )


def test_probe_gpu_execution_real_runtime():
    probe = probe_gpu_execution()
    assert EXPECTED_PROBE_KEYS.issubset(probe.keys())
    assert isinstance(probe["gpu_available"], bool)
    assert isinstance(probe["gpu_count"], int)
    assert isinstance(probe["logical_gpu_count"], int)
    assert isinstance(probe["gpu_devices"], list)
    assert isinstance(probe["logical_gpu_devices"], list)
    assert isinstance(probe["gpu_device_names"], list)
    assert isinstance(probe["gpu_details"], list)
    assert isinstance(probe["verified_gpu_execution"], bool)
    assert isinstance(probe["built_with_cuda"], bool)
    assert isinstance(probe["execution_device"], str)
    assert len(probe["execution_device"]) > 0
    assert probe["verified_gpu_execution"] is ("GPU" in probe["execution_device"].upper())

    gpu_cuda = _get_gpu_cuda_info()
    for key in (
        "gpu_available",
        "gpu_count",
        "gpu_devices",
        "gpu_device_names",
        "logical_gpu_count",
        "verified_gpu_execution",
        "execution_device",
        "cuda_version",
        "cudnn_version",
    ):
        assert key in gpu_cuda


def test_probe_gpu_execution_mocked_active_gpu_and_pip_version_fallback(monkeypatch):
    fake_tf = _make_fake_tf(
        physical_gpus=["/physical_device:GPU:0"],
        logical_gpus=["/device:GPU:0"],
        device_details={
            "/physical_device:GPU:0": {
                "device_name": "NVIDIA GeForce RTX 3060 Laptop GPU",
                "compute_capability": (8, 6),
            }
        },
        op_device="/job:localhost/replica:0/task:0/device:GPU:0",
        memory_info={
            "current": int(312.5 * 1024 * 1024),
            "peak": int(1024 * 1024 * 1024),
        },
        build_info={"cuda_version": None, "cudnn_version": None},
        built_with_cuda=True,
    )
    monkeypatch.setattr(environment_info, "tf", fake_tf)

    fake_pkg_versions = {
        "nvidia-cuda-runtime-cu12": "12.3.107",
        "nvidia-cudnn-cu12": "8.9.7.29",
    }

    def _fake_metadata_version(pkg: str) -> str:
        if pkg in fake_pkg_versions:
            return fake_pkg_versions[pkg]
        raise importlib.metadata.PackageNotFoundError(pkg)

    monkeypatch.setattr(importlib.metadata, "version", _fake_metadata_version)

    cuda_v, cudnn_v = _detect_cuda_cudnn_versions(fake_tf)
    assert cuda_v == "12.3.107"
    assert cudnn_v == "8.9.7.29"

    mem = get_gpu_memory_info("GPU:0")
    assert mem == {"current_mb": 312.5, "peak_mb": 1024.0}

    probe = probe_gpu_execution()
    assert probe["gpu_available"] is True
    assert probe["gpu_count"] == 1
    assert probe["logical_gpu_count"] == 1
    assert probe["gpu_devices"] == ["/physical_device:GPU:0"]
    assert probe["logical_gpu_devices"] == ["/device:GPU:0"]
    assert probe["gpu_device_names"] == ["NVIDIA GeForce RTX 3060 Laptop GPU"]
    assert probe["gpu_details"] == [
        {
            "device": "/physical_device:GPU:0",
            "device_name": "NVIDIA GeForce RTX 3060 Laptop GPU",
            "compute_capability": "8.6",
        }
    ]
    assert probe["verified_gpu_execution"] is True
    assert probe["execution_device"] == "/job:localhost/replica:0/task:0/device:GPU:0"
    assert probe["cuda_version"] == "12.3.107"
    assert probe["cudnn_version"] == "8.9.7.29"
    assert probe["gpu_memory_mb"] == {"current_mb": 312.5, "peak_mb": 1024.0}
    assert probe["built_with_cuda"] is True


def test_probe_gpu_execution_mocked_gpu_detected_cpu_fallback(monkeypatch):
    fake_tf = _make_fake_tf(
        physical_gpus=["/physical_device:GPU:0"],
        logical_gpus=[],
        device_details={
            "/physical_device:GPU:0": {
                "device_name": "NVIDIA GeForce RTX 3060 Laptop GPU",
                "compute_capability": (8, 6),
            }
        },
        op_device="/job:localhost/replica:0/task:0/device:CPU:0",
        memory_info=None,
        build_info={"cuda_version": "12.3", "cudnn_version": "8.9"},
        built_with_cuda=True,
    )
    monkeypatch.setattr(environment_info, "tf", fake_tf)

    probe = probe_gpu_execution()
    assert probe["gpu_available"] is True
    assert probe["gpu_count"] == 1
    assert probe["logical_gpu_count"] == 0
    assert probe["gpu_device_names"] == ["NVIDIA GeForce RTX 3060 Laptop GPU"]
    assert probe["verified_gpu_execution"] is False
    assert "CPU" in probe["execution_device"].upper()
    assert probe["gpu_memory_mb"] is None


def test_health_endpoints_and_mcp_health_include_enriched_gpu_fields(monkeypatch):
    init_database()
    ensure_default_project()

    required_health_keys = {
        "status",
        "tensorflow_version",
        "gpu_available",
        "gpu_devices",
        "logical_gpu_devices",
        "gpu_device_names",
        "verified_gpu_execution",
        "execution_device",
        "cuda_version",
        "cudnn_version",
        "gpu_memory_mb",
        "storage_writable",
        "data_dir",
        "mcp_enabled",
        "mcp_endpoint",
    }

    with TestClient(app) as client:
        for path in ("/health", "/api/health"):
            res = client.get(path)
            assert res.status_code == 200
            data = res.json()
            assert required_health_keys.issubset(data.keys())
            assert data["status"] == "healthy"
            assert isinstance(data["verified_gpu_execution"], bool)
            assert isinstance(data["execution_device"], str)

        mcp_tool_health = _collect_system_health()
        mcp_res_health = _get_health_payload()
        for payload in (mcp_tool_health, mcp_res_health):
            for k in (
                "gpu_available",
                "gpu_devices",
                "logical_gpu_devices",
                "gpu_device_names",
                "verified_gpu_execution",
                "execution_device",
                "cuda_version",
                "cudnn_version",
                "gpu_memory_mb",
            ):
                assert k in payload

        # Also verify safe fallback when probe_gpu_execution raises unexpectedly
        def _boom():
            raise RuntimeError("simulated probe error")

        monkeypatch.setattr("app.main.probe_gpu_execution", _boom)
        fallback_res = client.get("/health")
        assert fallback_res.status_code == 200
        fb = fallback_res.json()
        assert fb["status"] == "healthy"
        assert fb["verified_gpu_execution"] is False


def test_training_telemetry_records_device_and_vram_and_db_fallback(monkeypatch, tmp_path):
    init_database()
    ensure_default_project()

    # Create tiny synthetic dataset
    app_config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = app_config.DATA_DIR / "gpu_telemetry_test.csv"
    header = [f"s_{i}" for i in range(8)] + ["label"]
    rows = [",".join(header)]
    for i in range(16):
        cls = i % 2
        vals = [f"{(1.0 if cls else -1.0) + 0.01 * j:.4f}" for j in range(8)] + [str(cls)]
        rows.append(",".join(vals))
    csv_path.write_text("\n".join(rows), encoding="utf-8")

    with TestClient(app) as client:
        reg_res = client.post(
            "/api/data/register",
            data={
                "project_id": "default-project",
                "name": "GPU Telemetry DS",
                "file_path": "gpu_telemetry_test.csv",
                "has_header": "true",
                "label_col": "label",
            },
        )
        assert reg_res.status_code == 200
        ds_id = reg_res.json()["id"]

        graph = {
            "nodes": [
                {"id": "1", "type": "input", "properties": {"shape": "8, 1"}},
                {"id": "2", "type": "flatten", "properties": {}},
                {"id": "3", "type": "dense", "properties": {"units": 2, "activation": "softmax"}},
            ],
            "links": [
                ["l1", "1", 0, "2", 0],
                ["l2", "2", 0, "3", 0],
            ],
        }
        build_res = client.post(
            "/api/models/build",
            json={
                "project_id": "default-project",
                "name": "GPU Telemetry Model",
                "graph": graph,
                "task_type": "classification",
            },
        )
        assert build_res.status_code == 200
        model_id = build_res.json()["model_id"]

        monkeypatch.setattr(
            "app.services.training_service.probe_gpu_execution",
            lambda: {
                "gpu_available": True,
                "gpu_count": 1,
                "gpu_devices": ["/physical_device:GPU:0"],
                "logical_gpu_count": 1,
                "logical_gpu_devices": ["/device:GPU:0"],
                "gpu_device_names": ["NVIDIA GeForce RTX 3060 Laptop GPU"],
                "gpu_details": [],
                "verified_gpu_execution": True,
                "execution_device": "/job:localhost/replica:0/task:0/device:GPU:0",
                "cuda_version": "12.3",
                "cudnn_version": "8.9",
                "gpu_memory_mb": {"current_mb": 128.0, "peak_mb": 256.0},
                "built_with_cuda": True,
            },
        )
        monkeypatch.setattr(
            "app.services.training_service.get_gpu_memory_info",
            lambda device="GPU:0": {"current_mb": 180.5, "peak_mb": 420.25},
        )

        start_res = client.post(
            "/api/training/start",
            json={
                "model_id": model_id,
                "dataset_id": ds_id,
                "epochs": 1,
                "batch_size": 8,
                "early_stopping": False,
            },
        )
        assert start_res.status_code == 200
        job_id = start_res.json()["job_id"]

        status_data = None
        for _ in range(100):
            st_res = client.get(f"/api/training/status/{job_id}")
            assert st_res.status_code == 200
            st = st_res.json()
            if st["status"] in ("completed", "failed", "stopped"):
                status_data = st
                break
            time.sleep(0.05)

        assert status_data is not None and status_data["status"] == "completed"
        assert status_data["gpu_used"] is True
        assert status_data["gpu_device_name"] == "NVIDIA GeForce RTX 3060 Laptop GPU"
        assert status_data["execution_device"] == "/job:localhost/replica:0/task:0/device:GPU:0"

        ts = status_data["evaluation"]["training_summary"]
        assert ts["gpu_used"] is True
        assert ts["gpu_device_name"] == "NVIDIA GeForce RTX 3060 Laptop GPU"
        assert ts["execution_device"] == "/job:localhost/replica:0/task:0/device:GPU:0"
        assert ts["gpu_memory_mb"] == {"current_mb": 180.5, "peak_mb": 420.25}

        # Evict from in-memory active jobs and verify SQLite DB fallback preserves device fields
        with TrainingService._lock:
            TrainingService._active_jobs.pop(job_id, None)

        db_res = client.get(f"/api/training/status/{job_id}")
        assert db_res.status_code == 200
        db_status = db_res.json()
        assert db_status["gpu_used"] is True
        assert db_status["gpu_device_name"] == "NVIDIA GeForce RTX 3060 Laptop GPU"
        assert db_status["execution_device"] == "/job:localhost/replica:0/task:0/device:GPU:0"

        # Cleanup
        client.delete(f"/api/training/runs/{job_id}")
        client.delete(f"/api/models/{model_id}")
        client.delete(f"/api/data/{ds_id}")
    csv_path.unlink(missing_ok=True)


def test_dockerfile_gpu_contains_lib64_and_ptxas_wiring():
    repo_root = Path(__file__).resolve().parents[2]
    dockerfile_gpu = repo_root / "Dockerfile.gpu"
    assert dockerfile_gpu.exists()
    content = dockerfile_gpu.read_text(encoding="utf-8")

    assert "/etc/ld.so.conf.d/nvidia-pip.conf" in content
    assert "nvidia/*/lib" in content
    assert "nvidia/*/lib64" in content
    assert "/usr/local/lib/python3.12/site-packages/nvidia/cuda_nvcc/bin/ptxas" in content
    assert "/usr/local/bin/ptxas" in content
    assert "ldconfig" in content
