"""
Runs the public MCP server over streamable-http, which holds no model and writes only passed runs

Every prompt goes back to the caller, whose serve-local.py answers it with the caller's own CLI
"""

from __future__ import annotations

import argparse
import os

if __name__ == "__main__":
    os.environ["GRAPHIV_PUBLIC"] = "1"
    from src.mcp.server import run

    ap = argparse.ArgumentParser()
    _ = ap.add_argument("--port", type=int, default=0)
    args = ap.parse_args()
    run(http=True, role="api", port=int(args.port))
