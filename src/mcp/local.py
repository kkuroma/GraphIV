"""
Runs on the caller's machine, serving a public server's tools over stdio and answering its prompts

A public server holds no model, so each prompt it returns runs through the caller's own coding CLI
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import shutil
import sys
import tempfile
import tomllib
from pathlib import Path
from typing import Any

from mcp import ClientSession, types
from mcp.client.streamable_http import streamablehttp_client
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from src.mcp.relay import prompts_in

LOG = logging.getLogger(__name__)

# every codex feature that hands the model a tool, view_image and unified_exec included
CODEX_TOOLS = (
    "shell_tool",
    "unified_exec",
    "view_image",
    "apps",
    "plugins",
    "remote_plugin",
    "image_generation",
    "multi_agent",
    "computer_use",
    "browser_use",
    "in_app_browser",
    "goals",
    "tool_suggest",
    "skill_search",
    "skill_mcp_dependency_install",
    "sleep_tool",
    "hooks",
)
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
        "--no-session-persistence",
        "--output-format",
        "text",
        "--tools",
        "",
        "--strict-mcp-config",
        "--permission-mode",
        "dontAsk",
    ],
    "codex": [
        "codex",
        "exec",
        "--skip-git-repo-check",
        "--ephemeral",
        "--sandbox",
        "read-only",
        "-c",
        'web_search="disabled"',
        *(f"--disable={f}" for f in CODEX_TOOLS),
    ],
}
MODEL_FLAG = {"opencode": "-m", "claude": "--model", "codex": "-m"}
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
URL = "https://graphiv-mcp.kuroma.dev/mcp"
BLANK = Path(tempfile.gettempdir()) / "graphiv-relay"
SKILLS = Path(__file__).resolve().parent / "skills"


def codex_servers_off() -> list[str]:
    """
    Flags turning off every MCP server the caller's codex config names

    Codex has no flag skipping them all, and an empty mcp_servers override merges into them.

    Returns:
        One --config flag per server, or none when the config is missing or unreadable.
    """
    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    try:
        config = tomllib.loads((home / "config.toml").read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return []
    servers = config.get("mcp_servers") or {}
    return [f"--config=mcp_servers.{name}.enabled=false" for name in servers]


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
        cli: opencode, claude or codex.
        model: The model the CLI is told to use, or empty for its default.
        prompt: The prompt.
        where: The empty directory the CLI runs in.

    Returns:
        The reply, empty when the CLI failed.
    """
    command = list(COMMANDS[cli]) + ([MODEL_FLAG[cli], model] if model else [])
    if cli == "codex":
        command += codex_servers_off()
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
        cli: opencode, claude or codex.
        model: The model, or empty.
        asked: The prompts, each with its key.

    Returns:
        Reply by prompt key.
    """
    gate = asyncio.Semaphore(PARALLEL)
    BLANK.mkdir(exist_ok=True)

    async def one(item: dict[str, Any]) -> tuple[str, str]:
        async with gate:
            return str(item["key"]), await answer(cli, model, str(item["prompt"]), BLANK)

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
        cli: opencode, claude or codex.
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


def skill_dir(client: str) -> Path:
    """
    Where a coding agent reads its user skills, under the home it was told to use

    Args:
        client: claude, opencode or codex.

    Returns:
        The directory.
    """
    home = Path.home()
    if client == "claude":
        return Path(os.environ.get("CLAUDE_CONFIG_DIR") or home / ".claude") / "skills"
    if client == "opencode":
        return Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config") / "opencode" / "skills"
    return Path(os.environ.get("CODEX_HOME") or home / ".codex") / "skills"


def install_skills(client: str) -> list[Path]:
    """
    Copies the graphiv skills into a coding agent's skill directory, replacing older copies

    Args:
        client: claude, opencode or codex.

    Returns:
        The skill directories written.
    """
    into = skill_dir(client)
    written = []
    for skill in sorted(p for p in SKILLS.iterdir() if (p / "SKILL.md").is_file()):
        _ = shutil.copytree(skill, into / skill.name, dirs_exist_ok=True)
        written.append(into / skill.name)
    return written


def main() -> None:
    """
    Serves a public server's tools over stdio, or with `skills <client>` installs the skills
    """
    if sys.argv[1:2] == ["skills"]:
        ap = argparse.ArgumentParser(prog="graphiv-mcp skills")
        _ = ap.add_argument("client", choices=["claude", "codex", "opencode"])
        for path in install_skills(str(ap.parse_args(sys.argv[2:]).client)):
            print(path)
        return
    ap = argparse.ArgumentParser(prog="graphiv-mcp")
    _ = ap.add_argument("--url", default=URL)
    _ = ap.add_argument("--cli", required=True, choices=sorted(COMMANDS))
    _ = ap.add_argument("--model", default="")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    asyncio.run(serve(str(args.url), str(args.cli), str(args.model)))
