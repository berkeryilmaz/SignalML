@echo off
setlocal EnableExtensions
title SignalML - NVIDIA GPU Launcher

REM Switch to the directory containing this script
cd /d "%~dp0"

echo ============================================================
echo   SignalML - Starting with NVIDIA GPU Support (Docker)
echo ============================================================
echo.

REM 1. Check Docker availability
docker info >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Docker Desktop is not running or Docker CLI is not in PATH.
    echo         Please start Docker Desktop and try again.
    echo.
    pause
    exit /b 1
)

REM 2. Check NVIDIA GPU on host
where nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo [WARN] nvidia-smi not found in PATH. GPU acceleration may not be available.
) else (
    echo [INFO] Detected NVIDIA GPU^(s^):
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
    echo.
)

REM 3. Ensure required local directories exist
if not exist "storage" mkdir "storage"
if not exist "data" mkdir "data"

echo [INFO] Launching SignalML containers with GPU override...
echo [INFO] Web UI  : http://localhost:8080
echo [INFO] API Docs: http://localhost:8080/docs
echo [INFO] Press Ctrl+C to stop ^(or pass -d for background mode^).
echo.

docker compose -f compose.yaml -f compose.gpu.yaml up --build %*
if errorlevel 1 (
    echo.
    echo [ERROR] Failed to start SignalML with GPU support.
    echo         Make sure NVIDIA Container Toolkit / WSL2 GPU support is enabled in Docker Desktop.
    echo.
    pause
    exit /b 1
)

endlocal
