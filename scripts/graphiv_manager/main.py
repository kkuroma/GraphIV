"""
Serves the manager: one page that runs every preprocessing script, one job at a time

Stopping it sends the running job SIGINT and waits, so a stage rolls back rather than dying midway
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import uvicorn
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import PlainTextResponse, Response

from routes import routes
from schedule import Manager
from src.core.config import load_config

HERE = Path(__file__).resolve().parent
# how long a stop waits on a stage before uvicorn gives up, which covers a COPY rolling back
STOP_SECONDS = 600
# requests that change nothing, so any site may send them
SAFE = {"GET", "HEAD", "OPTIONS"}


class SameOrigin(BaseHTTPMiddleware):
    """
    Refuses a request that changes state when a browser says another site sent it

    A shell sends neither header, so only the manager's own page and the command line pass
    """

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        """
        Passes the request on unless it changes state and came from another site

        Args:
            request: The incoming request.
            call_next: The rest of the app.

        Returns:
            The app's response, or a 403.
        """
        site = request.headers.get("sec-fetch-site")
        origin = request.headers.get("origin")
        crossed = (site is not None and site not in {"same-origin", "none"}) or (
            origin is not None and urlsplit(origin).netloc != request.headers.get("host")
        )
        if request.method not in SAFE and crossed:
            return PlainTextResponse("cross-site request refused", status_code=403)
        return await call_next(request)


def main() -> None:
    """
    Reads the flags, builds the manager and serves it until stopped
    """
    ap = argparse.ArgumentParser()
    _ = ap.add_argument("--config_path", default=os.environ.get("GRAPHIV_CONFIG", "config.toml"))
    _ = ap.add_argument("--scripts", default=str(HERE.parent), help="the scripts directory")
    _ = ap.add_argument("--state", help="the directory this owns, [manager] STATE_PATH by default")
    _ = ap.add_argument("--host", help="[serve] HOST by default")
    _ = ap.add_argument("--port", type=int, help="[manager] PORT by default")
    args = ap.parse_args()
    config = Path(str(args.config_path)).resolve()
    said: dict[str, Any] = load_config(config)
    state = Path(str(args.state or said["manager"]["STATE_PATH"])).resolve()
    host = str(args.host or said["serve"]["HOST"])
    port = int(args.port or said["manager"]["PORT"])

    # the state directory is shared with the graphiv group, so what this writes stays group writable
    _ = os.umask(0o002)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    manager = Manager(
        scripts=Path(str(args.scripts)).resolve(),
        config=config,
        state=state,
        python=sys.executable,
    )

    @asynccontextmanager
    async def life(app: Starlette) -> AsyncGenerator[None]:
        _ = app
        await manager.start()
        yield
        await manager.stop()

    app = Starlette(routes=routes(manager), lifespan=life, middleware=[Middleware(SameOrigin)])
    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level="warning",
        timeout_graceful_shutdown=STOP_SECONDS,
    )


if __name__ == "__main__":
    main()
