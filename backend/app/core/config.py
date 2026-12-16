import os
from pathlib import Path
from typing import Union, Optional

# Paths
APP_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = APP_DIR.parent
PROJECT_ROOT = BACKEND_DIR.parent


def _load_dotenv(env_path: Path) -> None:
    """Auto-loads KEY=VALUE pairs from a .env file into os.environ without overwriting existing vars."""
    if not env_path.is_file():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[7:].strip()
                if "=" not in line:
                    continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip()
            if not k:
                continue
            if len(v) >= 2 and ((v[0] == v[-1] == '"') or (v[0] == v[-1] == "'")):
                v = v[1:-1]
            os.environ.setdefault(k, v)
    except OSError:
        pass


_load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = Path(os.getenv("SIGNALML_DATA_DIR", PROJECT_ROOT / "data"))
STORAGE_DIR = Path(os.getenv("SIGNALML_STORAGE_DIR", PROJECT_ROOT / "storage"))

DATASETS_DIR = STORAGE_DIR / "datasets"
MODELS_DIR = STORAGE_DIR / "models"
CHECKPOINTS_DIR = STORAGE_DIR / "checkpoints"
EXPORTS_DIR = STORAGE_DIR / "exports"
FEATURES_DIR = STORAGE_DIR / "features"
CLUSTERS_DIR = STORAGE_DIR / "clusters"
WORKFLOWS_DIR = STORAGE_DIR / "workflows"
TEMP_DIR = STORAGE_DIR / "temp"

SQLITE_DB_PATH = STORAGE_DIR / "signalml.db"

# Ensure all critical storage directories exist
for directory in [
    DATA_DIR,
    STORAGE_DIR,
    DATASETS_DIR,
    MODELS_DIR,
    CHECKPOINTS_DIR,
    EXPORTS_DIR,
    FEATURES_DIR,
    CLUSTERS_DIR,
    WORKFLOWS_DIR,
    TEMP_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)

# Limits & Security (0 or unset = unlimited upload size)
_raw_max_upload = os.getenv("MAX_UPLOAD_SIZE", "0").strip()
MAX_UPLOAD_SIZE = int(_raw_max_upload) if _raw_max_upload else 0
ALLOWED_DATA_EXTENSIONS = {".csv", ".txt", ".tsv", ".json", ".jsonl", ".npy", ".npz", ".bin"}
ALLOWED_ARCHIVE_EXTENSIONS = {".zip"}
ALLOW_CUSTOM_LAYER_EXEC = os.getenv("SIGNALML_ALLOW_CUSTOM_LAYER_EXEC", "true").lower() in ("true", "1", "yes")

_DEFAULT_CORS_ORIGINS = [
    "http://localhost:8080",
    "http://127.0.0.1:8080",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
_raw_cors_origins = os.getenv("SIGNALML_CORS_ORIGINS", "").strip()
CORS_ALLOW_ORIGINS = (
    [origin.strip() for origin in _raw_cors_origins.split(",") if origin.strip()]
    if _raw_cors_origins
    else list(_DEFAULT_CORS_ORIGINS)
) or list(_DEFAULT_CORS_ORIGINS)

# Server configuration
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", 8080))
DEBUG = os.getenv("DEBUG", "false").lower() in ("true", "1", "yes")


def resolve_storage_path(saved_path: Union[str, Path, None]) -> Optional[Path]:
    """
    Safely resolves storage paths across different run environments
    (e.g., /app/storage inside Docker vs /workspace/SignalML/storage on host).
    """
    if not saved_path:
        return None
    p = Path(saved_path)
    if p.exists():
        return p
    p_str = str(saved_path).replace("\\", "/")
    if "/storage/" in p_str:
        sub = p_str.split("/storage/", 1)[1]
        candidate = STORAGE_DIR / sub
        if candidate.exists() or candidate.parent.exists():
            return candidate
    candidate = STORAGE_DIR / p.name
    if candidate.exists():
        return candidate
    return p

