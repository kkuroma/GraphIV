"""
Runs on the caller's machine, serving a public server's tools over stdio and answering its prompts

A public server holds no model, so each prompt it returns runs through the caller's own coding CLI
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

from mcp import ClientSession, types
from mcp.client.streamable_http import streamablehttp_client
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from src.mcp.relay import prompts_in

LOG = logging.getLogger(__name__)

# each CLI answering one prompt headless with no tools, the prompt appended as the last argument
COMMANDS = {
    "opencode": [
        "opencode",
        "run",
        "--standalone",
        "--archived",
        "--format",
        "json",
        "--agent",
        "graphiv-relay",
    ],
    "claude": [
        "claude",
        "-p",
        "--output-format",
        "text",
        "--tools",
        "",
        "--strict-mcp-config",
        "--permission-mode",
        "dontAsk",
    ],
}
MODEL_FLAG = {"opencode": "-m", "claude": "--model"}
# opencode's background service ignores this, hence --standalone
AGENT = {"agent": {"graphiv-relay": {"mode": "primary", "permission": "deny"}}}
ENVIRONMENT = {
    "opencode": {
        "OPENCODE_CONFIG_CONTENT": json.dumps(AGENT),
        "OPENCODE_DISABLE_PROJECT_CONFIG": "1",
        "OPENCODE_DISABLE_CLAUDE_CODE": "1",
        "OPENCODE_DISABLE_CLAUDE_CODE_SKILLS": "1",
    },
}
# prompts answered at once
PARALLEL = 4


def opencode_text(out: str) -> str:
    """
    The reply text in opencode's json event stream

    Args:
        out: The stream, one event a line.

    Returns:
        The text parts joined.
    """
    parts = []
    for line in out.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("type") == "text":
            parts.append(str(event.get("part", {}).get("text", "")))
    return "".join(parts)


async def answer(cli: str, model: str, prompt: str, where: Path) -> str:
    """
    One prompt answered by the caller's CLI as a plain completion, in an empty directory

    Args:
        cli: opencode or claude.
        model: The model the CLI is told to use, or empty for its default.
        prompt: The prompt.
        where: The empty directory the CLI runs in.

    Returns:
        The reply, empty when the CLI failed.
    """
    command = list(COMMANDS[cli]) + ([MODEL_FLAG[cli], model] if model else [])
    process = await asyncio.create_subprocess_exec(
        *command,
        "--",
        prompt,
        cwd=where,
        env=os.environ | ENVIRONMENT.get(cli, {}),
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    out, err = await process.communicate()
    if process.returncode != 0:
        LOG.warning("%s exited %s: %s", cli, process.returncode, err.decode()[-500:])
        return ""
    if cli == "opencode":
        return opencode_text(out.decode())
    return out.decode()


async def answer_all(cli: str, model: str, asked: list[dict[str, Any]]) -> dict[str, str]:
    """
    Every prompt a reply asked for, answered PARALLEL at a time

    Args:
        cli: opencode or claude.
        model: The model, or empty.
        asked: The prompts, each with its key.

    Returns:
        Reply by prompt key.
    """
    gate = asyncio.Semaphore(PARALLEL)
    with tempfile.TemporaryDirectory(prefix="graphiv-") as blank:

        async def one(item: dict[str, Any]) -> tuple[str, str]:
            async with gate:
                return str(item["key"]), await answer(cli, model, str(item["prompt"]), Path(blank))

        return dict(await asyncio.gather(*(one(a) for a in asked)))


def text_of(result: types.CallToolResult) -> str:
    """
    The text of a tool result

    Args:
        result: The result.

    Returns:
        Its text blocks joined.
    """
    return "".join(c.text for c in result.content if isinstance(c, types.TextContent))


async def serve(url: str, cli: str, model: str) -> None:
    """
    Serves the public server's tools over stdio until the caller disconnects

    Args:
        url: The public server's MCP url.
        cli: opencode or claude.
        model: The model, or empty.
    """
    async with (
        streamablehttp_client(url) as (read, write, _),
        ClientSession(read, write) as remote,
    ):
        _ = await remote.initialize()
        tools = (await remote.list_tools()).tools
        server: Server[Any, Any] = Server("graphiv")

        @server.list_tools()
        async def listed() -> list[types.Tool]:
            return tools

        @server.call_tool()
        async def called(name: str, arguments: dict[str, Any]) -> types.CallToolResult:
            result = await remote.call_tool(name, arguments)
            asked = prompts_in(text_of(result))
            if asked is not None:
                LOG.info("%s asked %d prompts of %s", name, len(asked), cli)
                answers = await answer_all(cli, model, asked)
                result = await remote.call_tool(name, arguments, meta={"answers": answers})
            return result

        async with stdio_server() as (inbound, outbound):
            await server.run(inbound, outbound, server.create_initialization_options())
