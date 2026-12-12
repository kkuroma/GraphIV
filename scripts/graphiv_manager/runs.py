"""
The Run Manager's reads and actions over each server's runs directory and its loopback listener

Ending a run goes through its server's listener, since an active run lives in that server's memory
A public run is on disk once its report passed, and in the public server's memory alone before
"""

from __future__ import annotations

import json
import shutil
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

from src.mcp.admin import HOST
from src.mcp.dashboard import page_of, read_one, read_runs
from src.mcp.runs import HIDDEN, STATE, is_id

KINDS = ("private", "public")
# seconds the manager waits on a server's listener before calling it down
TIMEOUT = 5
# a state.json read once per change, since a long run's state runs to megabytes
SEEN: dict[Path, tuple[float, dict[str, Any]]] = {}


def admin(port: int, path: str, post: bool = False) -> Any:
    """
    One request to a server's loopback listener

    Args:
        port: The listener's port, 0 when the config sets none.
        path: The route, like /runs.
        post: Whether the route changes something.

    Returns:
        The decoded reply.

    Raises:
        OSError: When no listener is set or it does not answer.
    """
    if not port:
        raise OSError("no listener port is set for this server")
    request = urllib.request.Request(
        f"http://{HOST}:{port}{path}", data=b"" if post else None, method="POST" if post else "GET"
    )
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        return json.load(response)


def state_of(folder: Path) -> dict[str, Any]:
    """
    A run's state.json, read again only when it changed

    Args:
        folder: The run's directory.

    Returns:
        The state, empty when the run has none.
    """
    path = folder / STATE
    try:
        stamp = path.stat().st_mtime
    except OSError:
        return {}
    held = SEEN.get(path)
    if held is None or held[0] != stamp:
        try:
            held = (stamp, json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            return {}
        SEEN[path] = held
    return held[1]


def row(folder: Path) -> dict[str, Any] | None:
    """
    One private run as the Run Manager lists it

    Args:
        folder: The run's directory, hidden or not.

    Returns:
        The row, or None for a directory that is not a run named by its id.
    """
    hidden = folder.name.endswith(HIDDEN)
    run = folder.name.removesuffix(HIDDEN)
    if not folder.is_dir() or not is_id(run):
        return None
    state = state_of(folder)
    saved: dict[str, Any] = {}
    meta = folder / "run.json"
    if meta.is_file():
        try:
            saved = json.loads(meta.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved = {}
    stamp = str(saved.get("saved", ""))
    at = datetime.fromisoformat(stamp).timestamp() if stamp else 0.0
    started = float(state.get("started", at))
    return {
        "id": run,
        "folder": folder.name,
        "hidden": hidden,
        "title": str(state.get("title") or saved.get("title", "")),
        "question": str(state.get("question") or saved.get("question", "")),
        "effort": str(state.get("effort", "")),
        "started": started,
        "last": float(state.get("last", at or started)),
        "calls": len(state.get("calls", [])),
        "done": bool(saved),
        "ended": bool(state.get("ended", False)),
        "saved": at,
        "passed": bool((saved.get("check") or {}).get("passed")),
    }


def listed(kind: str, root: Path, port: int) -> dict[str, Any]:
    """
    Every run of one server, newest first

    Args:
        kind: private or public.
        root: The runs directory, which only the private server writes.
        port: That server's listener port.

    Returns:
        The rows, and the error when the server's runs could not be read.
    """
    found = [row(f) for f in root.iterdir()] if root.is_dir() else []
    rows = [r for r in found if r is not None]
    error = ""
    if kind == "public":
        on_disk = {r["id"] for r in rows}
        try:
            rows += [r for r in admin(port, "/runs") if r["id"] not in on_disk]
        except (OSError, ValueError) as err:
            error = f"the public server's listener did not answer: {err}"
    return {"runs": sorted(rows, key=lambda r: r["started"], reverse=True), "error": error}


def folder_of(root: Path, run: str) -> Path | None:
    """
    A private run's directory, hidden or not, found by listing so no path escapes the root

    Args:
        root: The runs directory.
        run: The run's id.

    Returns:
        The directory, or None.
    """
    if not is_id(run) or not root.is_dir():
        return None
    return next((f for f in root.iterdir() if f.name in (run, run + HIDDEN)), None)


def act(kind: str, action: str, run: str, root: Path, port: int) -> str:
    """
    Ends, hides, shows again or deletes one run

    Args:
        kind: private or public.
        action: end, hide, unhide or delete; an unsaved public run can only be ended or deleted.
        run: The run's id.
        root: The runs directory.
        port: That server's listener port.

    Returns:
        Empty on success, else what went wrong.
    """
    folder = folder_of(root, run)
    if folder is None and kind == "public":
        if action not in ("end", "delete"):
            return f"a public run not saved yet cannot be {action}d"
        try:
            _ = admin(port, f"/runs/{run}/{'end' if action == 'end' else 'forget'}", post=True)
        except (OSError, ValueError) as err:
            return f"the public server's listener did not answer: {err}"
        return ""
    if folder is None:
        return "no such run"
    found = row(folder)
    active = found is not None and not found["done"] and not found["ended"]
    if action == "end" or (active and action in ("hide", "delete")):
        try:
            _ = admin(port, f"/runs/{run}/end", post=True)
        except (OSError, ValueError) as err:
            return f"the {kind} server's listener did not answer, so the run was left: {err}"
    elif kind == "public" and action in ("hide", "delete"):
        try:
            _ = admin(port, f"/runs/{run}/end", post=True)
        except (OSError, ValueError):
            pass
    if action == "hide" and not folder.name.endswith(HIDDEN):
        _ = folder.rename(root / (run + HIDDEN))
    elif action == "unhide" and folder.name.endswith(HIDDEN):
        _ = folder.rename(root / run)
    elif action == "delete":
        try:
            _ = admin(port, f"/runs/{run}/forget", post=True)
        except (OSError, ValueError):
            pass
        shutil.rmtree(folder)
    return ""


def page(kind: str, run: str, root: Path, port: int) -> dict[str, Any] | None:
    """
    One run as the research library draws it

    Args:
        kind: private or public.
        run: The run's id.
        root: The runs directory.
        port: That server's listener port.

    Returns:
        The run, or None when it cannot be found.
    """
    folder = folder_of(root, run)
    if folder is None and kind == "public":
        try:
            return admin(port, f"/runs/{run}")
        except (OSError, ValueError):
            return None
    if folder is None:
        return None
    if (folder / "run.json").is_file():
        found = read_one(root, folder.name, hidden=True)
        return None if found is None else found | {"slug": run}
    state = state_of(folder)
    return page_of(state) if state else None


def shelf(kind: str, root: Path, port: int) -> list[dict[str, Any]]:
    """
    The research library's list for one server, which its Library link opens

    Args:
        kind: private or public.
        root: The runs directory.
        port: That server's listener port.

    Returns:
        The saved runs as the library lists them, and for the public server every run it still
        holds in memory in the same shape.
    """
    saved = read_runs(root)
    if kind == "private":
        return saved
    try:
        held: list[dict[str, Any]] = admin(port, "/runs")
    except (OSError, ValueError):
        return saved
    on_disk = {r["slug"] for r in saved}
    return saved + [
        {
            "slug": r["id"],
            "title": r["title"],
            "question": r["question"] or r["title"],
            "tldr": "",
            "saved": datetime.fromtimestamp(r["last"]).isoformat(timespec="seconds"),
            "seconds": round(r["last"] - r["started"], 1),
            "passed": False,
            "unverified": 0,
            "papers": 0,
            "tables": 0,
            "lineages": 0,
        }
        for r in held
        if r["id"] not in on_disk
    ]
