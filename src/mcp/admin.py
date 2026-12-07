"""
The loopback listener the manager handles runs on and the graph unit reloads the export on

It never binds past 127.0.0.1, since ending or forgetting a run takes no other check
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from anyio import to_thread
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from src.mcp import context, runs
from src.mcp.dashboard import page_of

HOST = "127.0.0.1"


def done(run: runs.Run) -> bool:
    """
    Whether a run saved a report that passed

    Args:
        run: The run.

    Returns:
        True once a report passed, in memory or on disk.
    """
    return bool(run.report) or (run.folder is not None and (run.folder / "run.json").is_file())


def brief(run: runs.Run) -> dict[str, Any]:
    """
    One run as the manager lists it

    Args:
        run: The run.

    Returns:
        Its id, title, effort, times, call count and whether it finished or was ended.
    """
    return {
        "id": run.session,
        "title": run.title,
        "question": run.question,
        "effort": run.effort,
        "started": run.started,
        "last": run.last,
        "calls": len(run.calls),
        "done": done(run),
        "ended": run.ended,
    }


def app(root: Path | None) -> Starlette:
    """
    The listener's routes over the runs this process holds

    Args:
        root: The runs directory, None on a server that writes nothing.

    Returns:
        The app.
    """

    def held(request: Request) -> runs.Run | None:
        """
        The run a path names, read back from disk when this process has not seen it yet

        Args:
            request: The request, whose path carries the run's id.

        Returns:
            The run, or None.
        """
        return runs.find(root, str(request.path_params.get("run", "")))

    async def listing(request: Request) -> Response:
        """
        Every run this process holds in memory

        Args:
            request: The request, which carries nothing this reads.

        Returns:
            One row per run, newest first.
        """
        _ = request
        rows = [brief(r) for r in list(runs.RUNS.values()) if r.session]
        return JSONResponse(sorted(rows, key=lambda r: r["started"], reverse=True))

    async def one(request: Request) -> Response:
        """
        One run as the library draws it

        Args:
            request: The request, whose path carries the run's id.

        Returns:
            The run, or a 404.
        """
        run = held(request)
        if run is None:
            return JSONResponse({"error": "no such run"}, status_code=404)
        drawn = page_of(run.state(), run.report)
        return JSONResponse(drawn | {"check": run.checked, "saved": run.saved, "ended": run.ended})

    async def end(request: Request) -> Response:
        """
        Ends a run, so its next call is refused

        Args:
            request: The request, whose path carries the run's id.

        Returns:
            The run's row, or a 404.
        """
        run = held(request)
        if run is None:
            return JSONResponse({"error": "no such run"}, status_code=404)
        run.end()
        return JSONResponse(brief(run))

    async def forget(request: Request) -> Response:
        """
        Ends a run and drops it from memory, which is all a delete is on a server writing nothing

        Args:
            request: The request, whose path carries the run's id.

        Returns:
            Whether a run was dropped.
        """
        run = held(request)
        if run is not None:
            run.end()
        with runs.GUARD:
            gone = runs.RUNS.pop(str(request.path_params.get("run", "")), None)
        return JSONResponse({"forgot": gone is not None})

    async def reload(request: Request) -> Response:
        """
        Swaps in the graph export on disk, leaving every running call on the old one

        Args:
            request: The request, which carries nothing this reads.

        Returns:
            How many papers the new export holds.
        """
        _ = request
        return JSONResponse({"papers": await to_thread.run_sync(context.reload_graph)})

    return Starlette(
        routes=[
            Route("/graph/reload", reload, methods=["POST"]),
            Route("/runs", listing, methods=["GET"]),
            Route("/runs/{run}", one, methods=["GET"]),
            Route("/runs/{run}/end", end, methods=["POST"]),
            Route("/runs/{run}/forget", forget, methods=["POST"]),
        ]
    )
