"""
SignalML Model Context Protocol (MCP) server factory, transport runners,
and FastAPI Streamable HTTP mount helper.
"""

from __future__ import annotations

import argparse
import io
import logging
import os
import sys
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Callable, Dict, Optional, Tuple

import anyio
from mcp.server.fastmcp import FastMCP
from mcp.server.stdio import stdio_server
from mcp.server.transport_security import TransportSecuritySettings

from app.mcp.helpers import ensure_db_ready, is_read_only_mode
from app.mcp.prompts import register_prompts
from app.mcp.resources import register_resources
from app.mcp.tools import register_all_tools


DEFAULT_INSTRUCTIONS = (
    "SignalML MCP Server exposes the full SignalML platform in-process: "
    "project workspaces, dataset ingestion/inspection/column-splitting, "
    "1D signal preprocessing pipelines, Keras Functional API neural network builder & "
    "custom layers, async training & batch prediction, intermediate layer feature extraction, "
    "clustering (K-Means, DBSCAN, HDBSCAN, OPTICS, IDEC) with 2D/3D PCA/t-SNE/UMAP, "
    "sample-aligned cluster pivot analysis, visual workflow DAGs, and artifact exports."
)


def _build_transport_security() -> TransportSecuritySettings:
    """
    Configures Host/Origin validation for Streamable HTTP.
    If SIGNALML_MCP_ALLOWED_HOSTS is set, enables DNS rebinding protection for those hosts.
    Otherwise disables strict localhost-only host-header rejection so Docker, LAN, and
    FastAPI TestClient connections work out of the box.
    """
    raw_hosts = os.getenv("SIGNALML_MCP_ALLOWED_HOSTS", "").strip()
    allowed_hosts = [h.strip() for h in raw_hosts.split(",") if h.strip()] if raw_hosts else []
    if allowed_hosts:
        raw_origins = os.getenv("SIGNALML_MCP_ALLOWED_ORIGINS", "").strip()
        allowed_origins = [o.strip() for o in raw_origins.split(",") if o.strip()] if raw_origins else []
        return TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=allowed_hosts,
            allowed_origins=allowed_origins,
        )
    return TransportSecuritySettings(enable_dns_rebinding_protection=False)


def create_mcp_server(
    *,
    name: str = "SignalML",
    instructions: str = DEFAULT_INSTRUCTIONS,
    stateless_http: bool = True,
    json_response: bool = True,
    streamable_http_path: str = "/",
) -> FastMCP:
    """Builds and populates a FastMCP server with all SignalML tools, resources, and prompts."""
    server = FastMCP(
        name=name,
        instructions=instructions,
        stateless_http=stateless_http,
        json_response=json_response,
        streamable_http_path=streamable_http_path,
        transport_security=_build_transport_security(),
    )
    register_all_tools(server)
    register_resources(server)
    register_prompts(server)
    return server


class FastApiMcpMount:
    """
    ASGI mount wrapper for FastMCP Streamable HTTP on FastAPI.
    Handles two Starlette/MCP edge cases cleanly:
    1. Normalizes mounted path to '/' so `/mcp` and `/mcp/` both work without 307 redirects.
    2. Safely recreates `StreamableHTTPSessionManager` if FastAPI's lifespan is entered
       more than once in the same process (e.g. across multiple TestClient contexts).
    """

    def __init__(self, mcp_instance: FastMCP) -> None:
        self.mcp_instance = mcp_instance
        self._inner_app = mcp_instance.streamable_http_app()
        self._entered_once = False

    async def __call__(self, scope: Dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") == "http":
            normalized_scope = dict(scope)
            normalized_scope["path"] = "/"
            if "raw_path" in normalized_scope:
                normalized_scope["raw_path"] = b"/"
            await self._inner_app(normalized_scope, receive, send)
            return
        await self._inner_app(scope, receive, send)

    @asynccontextmanager
    async def run_lifespan(self) -> AsyncIterator[None]:
        if self._entered_once:
            self.mcp_instance._session_manager = None
            self._inner_app = self.mcp_instance.streamable_http_app()
        self._entered_once = True
        async with self.mcp_instance.session_manager.run():
            yield


def create_fastapi_mcp_mount(mcp_instance: FastMCP) -> FastApiMcpMount:
    """Creates a FastAPI-compatible ASGI mount and lifespan manager for `mcp_instance`."""
    return FastApiMcpMount(mcp_instance)


def _configure_stderr_logging() -> None:
    """Ensures Python logging writes exclusively to stderr (safe for stdio MCP transport)."""
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
    else:
        for handler in root_logger.handlers:
            if isinstance(handler, logging.StreamHandler):
                handler.setStream(sys.stderr)


def isolate_stdio_fds() -> Tuple[Any, Any]:
    """
    Redirects both Python `sys.stdout` and OS file descriptor 1 to stderr, while returning
    a clean UTF-8 `anyio.AsyncFile` pair bound to the original stdin and stdout pipes.
    This prevents TensorFlow/Keras C++ or third-party prints from corrupting MCP JSON-RPC frames.
    """
    _configure_stderr_logging()

    real_stdout_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    stdin_stream = anyio.wrap_file(
        io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8", errors="replace")
    )
    real_stdout_bin = os.fdopen(real_stdout_fd, "wb", buffering=0)
    stdout_stream = anyio.wrap_file(
        io.TextIOWrapper(real_stdout_bin, encoding="utf-8", write_through=True)
    )
    return stdin_stream, stdout_stream


async def _serve_stdio_async(mcp_instance: FastMCP, stdin_stream: Any, stdout_stream: Any) -> None:
    ensure_db_ready()
    async with stdio_server(stdin=stdin_stream, stdout=stdout_stream) as (read_stream, write_stream):
        await mcp_instance._mcp_server.run(
            read_stream,
            write_stream,
            mcp_instance._mcp_server.create_initialization_options(),
        )


def run_stdio_server(
    mcp_instance: Optional[FastMCP] = None,
    *,
    isolated_streams: Optional[Tuple[Any, Any]] = None,
) -> None:
    """Runs the SignalML MCP server over stdio with stdout isolated for JSON-RPC."""
    streams = isolated_streams or isolate_stdio_fds()
    server = mcp_instance or create_mcp_server()
    anyio.run(_serve_stdio_async, server, streams[0], streams[1])


def run_http_server(
    host: str = "0.0.0.0",
    port: int = 8081,
    mcp_instance: Optional[FastMCP] = None,
) -> None:
    """Runs the standalone SignalML MCP Streamable HTTP server via Uvicorn."""
    import uvicorn

    ensure_db_ready()
    server = mcp_instance or create_mcp_server(streamable_http_path="/mcp")
    app = server.streamable_http_app()
    uvicorn.run(app, host=host, port=port)


def cli_main(argv: Optional[list[str]] = None) -> None:
    """CLI entrypoint for `python -m app.mcp`."""
    parser = argparse.ArgumentParser(
        prog="signalml-mcp",
        description="Run the SignalML Model Context Protocol (MCP) server.",
    )
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default=os.getenv("SIGNALML_MCP_TRANSPORT", "stdio"),
        help="MCP transport mode (default: stdio)",
    )
    parser.add_argument(
        "--host",
        default=os.getenv("SIGNALML_MCP_HOST", "0.0.0.0"),
        help="Host for streamable-http transport (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("SIGNALML_MCP_PORT", "8081")),
        help="Port for streamable-http transport (default: 8081)",
    )
    parser.add_argument(
        "--read-only",
        action="store_true",
        default=is_read_only_mode(),
        help="Expose only read-only tools (disables mutating and destructive tools)",
    )
    args = parser.parse_args(argv)

    if args.read_only:
        os.environ["SIGNALML_MCP_READ_ONLY"] = "true"

    if args.transport == "stdio":
        streams = isolate_stdio_fds()
        server = create_mcp_server()
        run_stdio_server(server, isolated_streams=streams)
    else:
        run_http_server(host=args.host, port=args.port)
