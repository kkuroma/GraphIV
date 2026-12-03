"""
Serves a public GraphIV server's tools over stdio on the caller's machine, for a coding agent

The prompts the server returns are answered by the caller's own opencode or claude
"""

from __future__ import annotations

from src.mcp.local import main

if __name__ == "__main__":
    main()
