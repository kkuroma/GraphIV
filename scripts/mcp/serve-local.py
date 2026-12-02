"""
Serves a public GraphIV server's tools over stdio on the caller's machine, for a coding agent

The prompts the server returns are answered by the caller's own opencode or claude
"""

from __future__ import annotations

import argparse
import asyncio
import logging

from src.mcp.local import COMMANDS, serve

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    _ = ap.add_argument("--url", required=True)
    _ = ap.add_argument("--cli", required=True, choices=sorted(COMMANDS))
    _ = ap.add_argument("--model", default="")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    asyncio.run(serve(str(args.url), str(args.cli), str(args.model)))
