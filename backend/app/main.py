import logging
import os
import sys
from pathlib import Path
from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse, RedirectResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf

from app.core.responses import SafeJSONResponse, patch_starlette_json_response
from app.core.config import APP_DIR, STORAGE_DIR, DATA_DIR, HOST, PORT, DEBUG, CORS_ALLOW_ORIGINS
from app.core.database import init_database, ensure_default_project
from app.services.environment_info import probe_gpu_execution
from app.api import (
    projects,
    data,
    signals,
    models,
    training,
    feature_extraction,
    clustering,
    analysis,
    workflow,
    exports,
    lineage,
)

logger = logging.getLogger(__name__)

# Apply global defense-in-depth monkey patch to JSONResponse.render
patch_starlette_json_response()

MCP_ENABLED = os.getenv("SIGNALML_MCP_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on")
mcp_server = None
mcp_http_mount = None
if MCP_ENABLED:
    from app.mcp.server import create_fastapi_mcp_mount, create_mcp_server

    mcp_server = create_mcp_server(stateless_http=True, json_response=True, streamable_http_path="/")
    mcp_http_mount = create_fastapi_mcp_mount(mcp_server)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initializes SQLite database, configures TF GPU memory growth, ensures default project workspace, and manages MCP lifespan."""
    try:
        import tensorflow as tf
        for gpu in tf.config.list_physical_devices("GPU"):
            tf.config.experimental.set_memory_growth(gpu, True)
    except Exception as exc:
        logger.warning("Could not configure TensorFlow GPU memory growth: %s", exc)
    init_database()
    ensure_default_project()
    async with AsyncExitStack() as stack:
        if mcp_http_mount is not None:
            await stack.enter_async_context(mcp_http_mount.run_lifespan())
        yield


app = FastAPI(
    title="SignalML — Visual Node-Based Machine Learning Platform",
    description="Python & Keras Node-Based Machine Learning and Signal Processing Platform",
    version="1.0.0",
    lifespan=lifespan,
    default_response_class=SafeJSONResponse
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ALLOW_ORIGINS,
    allow_credentials=("*" not in CORS_ALLOW_ORIGINS),
    allow_methods=["*"],
    allow_headers=["*"],
)

if mcp_http_mount is not None:

    @app.middleware("http")
    async def normalize_mcp_mount_path(request: Request, call_next):
        """Ensures `/mcp` routes directly to the Streamable HTTP mount without a 307 redirect."""
        if request.scope.get("path") == "/mcp":
            request.scope["path"] = "/mcp/"
            if request.scope.get("raw_path") == b"/mcp":
                request.scope["raw_path"] = b"/mcp/"
        return await call_next(request)

    app.mount("/mcp", mcp_http_mount)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """
    Catches all unhandled exceptions and guarantees a JSON response.
    Prevents plain-text 'Internal Server Error' which breaks browser JSON parsers.
    """
    logger.exception("Unhandled exception on %s %s", request.method, request.url.path, exc_info=exc)
    detail = str(exc) if DEBUG else "Internal server error"
    return SafeJSONResponse(
        status_code=500,
        content={"detail": detail}
    )

# Mount static files
static_dir = APP_DIR / "static"
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# Jinja2 Templates
templates_dir = APP_DIR / "templates"
templates = Jinja2Templates(directory=str(templates_dir))

# Include API Routers
api_routers = [
    projects.router,
    data.router,
    signals.router,
    models.router,
    training.router,
    feature_extraction.router,
    clustering.router,
    analysis.router,
    workflow.router,
    exports.router,
    lineage.router,
]
for r in api_routers:
    r.default_response_class = SafeJSONResponse
    app.include_router(r)

# Guarantee that all registered API routes use SafeJSONResponse
for route in app.routes:
    if getattr(route, "response_class", None) is JSONResponse:
        route.response_class = SafeJSONResponse


@app.get("/health", tags=["System"])
@app.get("/api/health", tags=["System"])
def health_check():
    """System health check endpoint verifying TF, GPU op execution, storage, and database."""
    try:
        gpu_probe = probe_gpu_execution()
    except Exception as exc:
        logger.warning("GPU execution probe failed during health check: %s", exc)
        try:
            gpus = tf.config.list_physical_devices("GPU")
            gpu_devs = [g.name for g in gpus]
        except Exception:
            gpu_devs = []
        gpu_probe = {
            "gpu_available": len(gpu_devs) > 0,
            "gpu_devices": gpu_devs,
            "logical_gpu_devices": [],
            "gpu_device_names": [],
            "verified_gpu_execution": False,
            "execution_device": None,
            "cuda_version": None,
            "cudnn_version": None,
            "gpu_memory_mb": None,
        }

    return {
        "status": "healthy",
        "tensorflow_version": tf.__version__,
        "gpu_available": bool(gpu_probe.get("gpu_available", False)),
        "gpu_devices": list(gpu_probe.get("gpu_devices") or []),
        "logical_gpu_devices": list(gpu_probe.get("logical_gpu_devices") or []),
        "gpu_device_names": list(gpu_probe.get("gpu_device_names") or []),
        "verified_gpu_execution": bool(gpu_probe.get("verified_gpu_execution", False)),
        "execution_device": gpu_probe.get("execution_device"),
        "cuda_version": gpu_probe.get("cuda_version"),
        "cudnn_version": gpu_probe.get("cudnn_version"),
        "gpu_memory_mb": gpu_probe.get("gpu_memory_mb"),
        "storage_writable": os.access(str(STORAGE_DIR), os.W_OK),
        "data_dir": str(DATA_DIR),
        "mcp_enabled": MCP_ENABLED,
        "mcp_endpoint": "/mcp" if MCP_ENABLED else None,
    }


# Template Views for 12 Core Sections
@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return RedirectResponse(url="/dashboard")


@app.get("/dashboard", response_class=HTMLResponse)
def page_dashboard(request: Request):
    return templates.TemplateResponse(request=request, name="dashboard.html", context={"active_page": "dashboard"})


@app.get("/projects", response_class=HTMLResponse)
def page_projects(request: Request):
    return templates.TemplateResponse(request=request, name="projects.html", context={"active_page": "projects"})


@app.get("/data-manager", response_class=HTMLResponse)
def page_data_manager(request: Request):
    return templates.TemplateResponse(request=request, name="data_manager.html", context={"active_page": "data_manager"})


@app.get("/signal-tagger", response_class=HTMLResponse)
def page_signal_tagger(request: Request):
    return templates.TemplateResponse(request=request, name="signal_tagger.html", context={"active_page": "signal_tagger"})


@app.get("/signal-processing", response_class=HTMLResponse)
@app.get("/preprocessing", response_class=HTMLResponse)
def page_signal_processing(request: Request):
    return templates.TemplateResponse(request=request, name="signal_processing.html", context={"active_page": "signal_processing"})


@app.get("/workflow-builder", response_class=HTMLResponse)
@app.get("/workflow", response_class=HTMLResponse)
def page_workflow_builder(request: Request):
    return templates.TemplateResponse(request=request, name="workflow_builder.html", context={"active_page": "workflow_builder"})


@app.get("/nn-builder", response_class=HTMLResponse)
def page_nn_builder(request: Request):
    return templates.TemplateResponse(request=request, name="nn_builder.html", context={"active_page": "nn_builder"})


@app.get("/training", response_class=HTMLResponse)
def page_training(request: Request):
    return templates.TemplateResponse(request=request, name="training.html", context={"active_page": "training"})


@app.get("/feature-extraction", response_class=HTMLResponse)
@app.get("/features", response_class=HTMLResponse)
def page_feature_extraction(request: Request):
    return templates.TemplateResponse(request=request, name="feature_extraction.html", context={"active_page": "feature_extraction"})


@app.get("/clustering", response_class=HTMLResponse)
def page_clustering(request: Request):
    return templates.TemplateResponse(request=request, name="clustering.html", context={"active_page": "clustering"})


@app.get("/cluster-analysis", response_class=HTMLResponse)
def page_cluster_analysis(request: Request):
    return templates.TemplateResponse(request=request, name="cluster_analysis.html", context={"active_page": "cluster_analysis"})


@app.get("/model-evaluation", response_class=HTMLResponse)
@app.get("/evaluation", response_class=HTMLResponse)
def page_model_evaluation(request: Request):
    return templates.TemplateResponse(request=request, name="model_evaluation.html", context={"active_page": "model_evaluation"})


@app.get("/exports", response_class=HTMLResponse)
def page_exports(request: Request):
    return templates.TemplateResponse(request=request, name="exports.html", context={"active_page": "exports"})


@app.get("/research-flow", response_class=HTMLResponse)
def page_research_flow(request: Request):
    return templates.TemplateResponse(request=request, name="research_flow.html", context={"active_page": "research_flow"})


@app.get("/styleguide", response_class=HTMLResponse)
def page_styleguide(request: Request):
    if not DEBUG:
        raise HTTPException(status_code=404, detail="Not found")
    return templates.TemplateResponse(request=request, name="_styleguide.html", context={"active_page": "styleguide"})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=HOST, port=PORT, reload=DEBUG)
