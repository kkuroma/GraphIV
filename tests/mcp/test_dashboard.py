"""
The library's routes: private runs listed, a public run reached by its own path alone
"""

import json
import uuid
from datetime import datetime

from mcp.server.fastmcp import FastMCP
from starlette.testclient import TestClient

from src.mcp.dashboard import mount


def saved(root, title, when="2026-12-10T08:00:00", report="", evidence=None, papers=None):
    run = str(uuid.uuid4())
    (root / run).mkdir(parents=True)
    meta = {"title": title, "question": title, "saved": when}
    meta |= {"evidence": evidence or {}, "papers": papers or {}}
    (root / run / "run.json").write_text(json.dumps(meta))
    (root / run / "report.md").write_text(report)
    return run


def client(tmp_path, days=0):
    server = FastMCP("t")
    mount(server, tmp_path / "runs", tmp_path / "pdfs", public=tmp_path / "public", days=days)
    return TestClient(server.streamable_http_app())


def test_a_public_run_opens_by_its_link_and_is_never_listed(tmp_path):
    mine = saved(tmp_path / "runs", "private")
    theirs = saved(tmp_path / "public", "public")
    web = client(tmp_path)
    assert [r["slug"] for r in web.get("/api/runs").json()] == [mine]
    assert web.get(f"/public/{theirs}").status_code == 200
    assert web.get(f"/public/api/runs/{theirs}").json()["title"] == "public"
    assert web.get("/public/style.css").status_code == 200
    assert web.get(f"/public/{mine}").status_code == 404
    assert web.get("/public/api/runs").status_code in (404, 405)


def test_a_public_run_past_its_days_is_gone_and_a_fresh_one_says_until_when(tmp_path):
    old = saved(tmp_path / "public", "old", when="2020-01-01T00:00:00")
    new = saved(tmp_path / "public", "new", when=datetime.now().isoformat(timespec="seconds"))
    web = client(tmp_path, days=3)
    assert web.get(f"/public/{old}").status_code == 404
    assert web.get(f"/public/api/runs/{old}").status_code == 404
    assert web.get(f"/public/api/runs/{new}").json()["expires"] > datetime.now().timestamp()


def test_the_export_adds_each_marker_s_paper_and_quote(tmp_path):
    evidence = {"Gu1": {"arxiv_id": "2312.00752", "section": "1 Intro", "quote": "Mamba is fast."}}
    papers = {"2312.00752": {"title": "Mamba", "authors": "A. Gu, T. Dao", "date": "2023-12-01"}}
    run = saved(
        tmp_path / "runs", "q", report="SSMs scale [Gu1].", evidence=evidence, papers=papers
    )
    got = client(tmp_path).get(f"/files/{run}/export.md")
    assert got.headers["content-disposition"].startswith("attachment")
    assert got.text.startswith("SSMs scale [Gu1].\n\n## Sources")
    assert "- **[Gu1]** A. Gu, T. Dao, *Mamba* (2023), arXiv [2312.00752]" in got.text
    assert "  > Mamba is fast." in got.text
