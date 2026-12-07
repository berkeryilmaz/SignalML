"""
Executable module entrypoint for `python -m app.mcp`.
Configures TensorFlow quiet logging and isolates stdout before importing TensorFlow/SignalML
when running over `stdio` transport.
"""

from __future__ import annotations

import os
import sys


def main() -> None:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

    # Determine early whether we are running in stdio mode so stdout is protected
    # BEFORE TensorFlow or any SignalML service module is imported.
    argv = sys.argv[1:]
    transport = os.getenv("SIGNALML_MCP_TRANSPORT", "stdio")
    for idx, arg in enumerate(argv):
        if arg == "--transport" and idx + 1 < len(argv):
            transport = argv[idx + 1]
        elif arg.startswith("--transport="):
            transport = arg.split("=", 1)[1]

    if transport == "stdio" and "--help" not in argv and "-h" not in argv:
        # Redirect fd 1 -> fd 2 immediately before importing TF, keeping original fd 1 saved
        # by duplicating it first and passing it explicitly into server.
        import io
        import anyio

        real_stdout_fd = os.dup(1)
        os.dup2(2, 1)
        sys.stdout = sys.stderr

        from app.mcp.server import (
            _configure_stderr_logging,
            cli_main,
            create_mcp_server,
            run_stdio_server,
        )
        import argparse

        _configure_stderr_logging()
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--read-only", action="store_true", default=False)
        known, _ = parser.parse_known_args(argv)
        if known.read_only:
            os.environ["SIGNALML_MCP_READ_ONLY"] = "true"

        stdin_stream = anyio.wrap_file(
            io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8", errors="replace")
        )
        real_stdout_bin = os.fdopen(real_stdout_fd, "wb", buffering=0)
        stdout_stream = anyio.wrap_file(
            io.TextIOWrapper(real_stdout_bin, encoding="utf-8", write_through=True)
        )
        server = create_mcp_server()
        run_stdio_server(server, isolated_streams=(stdin_stream, stdout_stream))
        return

    from app.mcp.server import cli_main

    cli_main(argv)


if __name__ == "__main__":
    main()
