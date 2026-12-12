"""
The read-only routes the dashboard runs on, which are the run directory and the static page

A run's facts come out of its own run.json, so listing the library reads no report
A hidden run's directory ends in .hidden, and a public run's page is reached by its link alone
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response

from src.core.fetch import pdf_file
from src.mcp.runs import HIDDEN, is_id, saved_at
from src.report.render import sources_md

LOG = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parents[1] / "webui"
TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
}
FILES = ("report.md", "run.json", "calls.jsonl")
# the report with its sources, built when asked for rather than saved
EXPORT = "export.md"
# the page's own files, its vendored scripts being the markdown renderer, Prism and the palettes
PAGE = (
    "style.css", "app.js", "report.css", "report.js", "icon.svg",
    "vendor/marked.min.js", "vendor/prism.js", "vendor/themes.js",
)  # fmt: skip


def read_runs(root: Path) -> list[dict[str, Any]]:
    """
    Every run on disk, newest first

    Args:
        root: The directory runs are written to.

    Returns:
        One row per run, carrying nothing the library does not show.
    """
    out: list[dict[str, Any]] = []
    if not root.is_dir():
        return out
    for found in root.iterdir():
        meta = found / "run.json"
        if found.name.endswith(HIDDEN) or not meta.is_file():
            continue
        try:
            parsed: dict[str, Any] = json.loads(meta.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        check = parsed.get("check") or {}
        out.append(
            {
                "slug": found.name,
                "title": str(parsed.get("title", "")),
                "question": str(parsed.get("question", found.name)),
                "tldr": str(parsed.get("tldr", "")),
                "saved": str(parsed.get("saved", "")),
                "seconds": parsed.get("seconds", 0),
                "passed": bool(check.get("passed")),
                "unverified": len({str(f.get("line", "")) for f in check.get("faults") or []}),
                "papers": len(parsed.get("papers") or {}),
                "tables": len(parsed.get("tables") or []),
                "lineages": len(parsed.get("lineages") or []),
                "categories": [str(c) for c in parsed.get("categories") or []],
            }
        )
    return sorted(out, key=lambda row: row["saved"], reverse=True)


def known(root: Path, slug: str, hidden: bool = False) -> bool:
    """
    Whether one name is a run on disk, checked rather than joined so no path escapes the root

    Args:
        root: The directory runs are written to.
        slug: The name to check.
        hidden: Whether a hidden run's name counts.

    Returns:
        True when a directory of that name is there.
    """
    if slug.endswith(HIDDEN) and not hidden:
        return False
    return root.is_dir() and slug in {d.name for d in root.iterdir() if d.is_dir()}


def page_of(state: dict[str, Any], report: str = "") -> dict[str, Any]:
    """
    A run not saved yet in the shape read_one gives, from the state its server keeps

    Args:
        state: The run's state, as state.json holds it.
        report: The last report that passed, empty when none did.

    Returns:
        The run as the library draws it, with no check and no citation graph.
    """
    return {
        "slug": str(state["session"]),
        "title": str(state.get("title", "")),
        "question": str(state.get("question") or state.get("title", "")),
        "tldr": "",
        "saved": "",
        "seconds": round(float(state.get("last", state["started"])) - float(state["started"]), 1),
        "check": {},
        "papers": state.get("papers", {}),
        "evidence": state.get("evidence", {}),
        "tables": list((state.get("tables") or {}).values()),
        "lineages": state.get("lineages", []),
        "searches": state.get("searches", []),
        "graph": {},
        "report": report,
        "calls": state.get("calls", []),
        "session": None,
        "object": state.get("draft"),
    }


def read_one(root: Path, slug: str, hidden: bool = False) -> dict[str, Any] | None:
    """
    One run: its facts, the report, every call, and the client's transcript when one is attached

    Args:
        root: The directory runs are written to.
        slug: The run's directory name.
        hidden: Whether a hidden run may be read.

    Returns:
        The run, or None when nothing carries that name.
    """
    if not known(root, slug, hidden):
        return None
    where = root / slug
    try:
        parsed: dict[str, Any] = json.loads((where / "run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    parsed["slug"] = slug
    report = where / "report.md"
    parsed["report"] = report.read_text(encoding="utf-8") if report.is_file() else ""
    calls = where / "calls.jsonl"
    parsed["calls"] = (
        [json.loads(x) for x in calls.read_text(encoding="utf-8").splitlines() if x.strip()]
        if calls.is_file()
        else []
    )
    session = where / "session.json"
    transcript = json.loads(session.read_text(encoding="utf-8")) if session.is_file() else None
    # a run saved before the server's state moved to state.json keeps that state here instead
    parsed["session"] = (
        transcript if isinstance(transcript, dict) and "events" in transcript else None
    )
    drafted = where / "report.json"
    parsed["object"] = (
        json.loads(drafted.read_text(encoding="utf-8")) if drafted.is_file() else None
    )
    return parsed


def until(folder: Path, days: int) -> float:
    """
    When a public run stops being served, its days after its save

    Args:
        folder: The run's directory.
        days: How long a public run is kept.

    Returns:
        The time in seconds.
    """
    return saved_at(folder) + days * 86400


def missing() -> Response:
    """
    The reply to a file no run has

    Returns:
        A 404.
    """
    return JSONResponse({"error": "no such file"}, status_code=404)


def file_of(folder_root: Path, slug: str, name: str, hidden: bool = False) -> Response:
    """
    One of a run's own files for the download menu, or its markdown export built from them

    Args:
        folder_root: The directory runs are written to.
        slug: The run's directory name.
        name: The file, one of FILES or export.md.
        hidden: Whether a hidden run's files may be read.

    Returns:
        The file, or a 404.
    """
    found = folder_root / slug / name
    if not known(folder_root, slug, hidden):
        return missing()
    if name == EXPORT:
        text = export_of(folder_root / slug)
        if text is None:
            return missing()
        named = {"Content-Disposition": f'attachment; filename="graphiv-{slug[:8]}.md"'}
        return Response(text, media_type="text/markdown; charset=utf-8", headers=named)
    if name not in FILES or not found.is_file():
        return missing()
    return FileResponse(found)


def export_of(folder: Path) -> str | None:
    """
    A saved run's report with a Sources section quoting the sentence behind each marker

    Args:
        folder: The run's directory.

    Returns:
        The markdown, or None when the run has no report.
    """
    try:
        report = (folder / "report.md").read_text(encoding="utf-8")
        meta: dict[str, Any] = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    sources = sources_md(report, meta.get("evidence") or {}, meta.get("papers") or {})
    return report.rstrip() + "\n\n" + sources + "\n" if sources else report


def mount(
    mcp: FastMCP,
    root: Path,
    pdfs: Path,
    fetch: bool = False,
    public: Path | None = None,
    days: int = 0,
) -> None:
    """
    Registers the dashboard on the http transport, which serves nothing that writes

    The library lists the private runs alone, and a public run is a page at /public/<id> only.

    Args:
        mcp: The server.
        root: The directory runs are written to.
        pdfs: The pdf storage, which the reading panel shows a paper out of.
        fetch: Whether a paper the database never had may be fetched from arXiv.
        public: The directory public runs are written to, None to serve none.
        days: How long a public run is served after its save, 0 for no limit.
    """
    shelves = {"": root} | ({"/public": public} if public is not None else {})

    def asset(name: str, kind: str) -> Callable[[Request], Awaitable[Response]]:
        """
        One of the page's own files

        Args:
            name: The file under the webui directory.
            kind: Its media type.

        Returns:
            The route.
        """

        async def served(request: Request) -> Response:
            _ = request
            return FileResponse(HERE / name, media_type=kind)

        return served

    def runs_of(where: Path) -> Callable[[Request], Awaitable[Response]]:
        """
        One run and its document, out of one directory

        Args:
            where: The directory.

        Returns:
            The route, which gives the run as json or a 404.
        """

        async def one(request: Request) -> Response:
            slug = str(request.path_params.get("slug", ""))
            found = read_one(where, slug) if live(where, slug) else None
            if found is None:
                return JSONResponse({"error": "no such run"}, status_code=404)
            if where == public and days:
                found["expires"] = until(where / slug, days)
            return JSONResponse(found)

        return one

    def files_of(where: Path) -> Callable[[Request], Awaitable[Response]]:
        """
        One of a run's own files out of one directory, for the download menu

        Args:
            where: The directory.

        Returns:
            The route, which gives the file or a 404.
        """

        async def download(request: Request) -> Response:
            slug = str(request.path_params.get("slug", ""))
            name = str(request.path_params.get("name", ""))
            return file_of(where, slug, name) if live(where, slug) else missing()

        return download

    async def paper(request: Request) -> Response:
        """
        One paper's pdf out of the local storage, which the reading panel shows inline

        A paper the database never had is fetched when this instance is allowed to, and is
        otherwise a 404 that the page turns back into an arXiv link.

        Args:
            request: The http request, whose path carries the arXiv id.

        Returns:
            The pdf, or a 404.
        """
        found = pdf_file(pdfs, str(request.path_params.get("arxiv_id", "")), fetch)
        if found is None:
            return JSONResponse({"error": "not in the local storage"}, status_code=404)
        return FileResponse(found, media_type="application/pdf")

    async def listing(request: Request) -> Response:
        """
        Every private run, for the library

        Args:
            request: The http request, which carries nothing this reads.

        Returns:
            The rows as json.
        """
        _ = request
        return JSONResponse(read_runs(root))

    def live(where: Path, slug: str) -> bool:
        """
        Whether a run is on disk and, for a public run, still inside its days

        Args:
            where: The directory.
            slug: The run's name.

        Returns:
            True when it may be served.
        """
        if not known(where, slug):
            return False
        return where != public or not days or until(where / slug, days) > time.time()

    async def published(request: Request) -> Response:
        """
        The page of one public run, which a link alone reaches

        Args:
            request: The http request, whose path carries the run's id.

        Returns:
            The page, or a 404 when no public run carries that id.
        """
        slug = str(request.path_params.get("slug", ""))
        if public is None or not is_id(slug) or not live(public, slug):
            return JSONResponse({"error": "no such run"}, status_code=404)
        return FileResponse(HERE / "index.html", media_type=TYPES[".html"])

    mcp.custom_route("/", methods=["GET"])(asset("index.html", TYPES[".html"]))
    mcp.custom_route("/api/runs", methods=["GET"])(listing)
    for prefix, where in shelves.items():
        for name in PAGE:
            path = f"{prefix}/{name}"
            mcp.custom_route(path, methods=["GET"])(asset(name, TYPES[Path(name).suffix]))
        mcp.custom_route(f"{prefix}/api/runs/{{slug}}", methods=["GET"])(runs_of(where))
        mcp.custom_route(f"{prefix}/files/{{slug}}/{{name}}", methods=["GET"])(files_of(where))
        mcp.custom_route(f"{prefix}/pdf/{{arxiv_id:path}}", methods=["GET", "HEAD"])(paper)
    if public is not None:
        mcp.custom_route("/public/{slug}", methods=["GET"])(published)
    LOG.info("dashboard mounted over %s", root)
