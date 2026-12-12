"""
The tool wrapper's sessions and the minimums each effort counts, without opening the corpus
"""

import asyncio
from pathlib import Path

from src.mcp import runs, server


def test_a_call_without_a_session_runs_unrecorded(monkeypatch):
    monkeypatch.setattr(server, "attempt", lambda run, body, request: (body(run, None), True))
    reply = asyncio.run(server.logged("", "search_papers", {}, lambda r, c: f"tracked={r.tracked}"))
    assert reply == "tracked=False"


def test_a_save_without_a_session_is_refused():
    assert asyncio.run(server.save_report("")) == server.NO_SESSION


def test_the_minimums_count_down_and_clear():
    run = runs.Run(session="s", effort="quick")
    run.calls = [{"tool": "search_papers"}] * 3 + [{"tool": "read_paper"}]
    assert server.left(run) == {"search_papers": 1, "papers read": 6, "trace_lineages": 1}
    run.calls += [{"tool": "search_papers"}, {"tool": "trace_lineages"}]
    run.papers = {str(i): None for i in range(6)}  # type: ignore[dict-item]
    assert server.left(run) == {}
    assert server.left_line(run).startswith("save_report can save now")


def test_a_report_links_to_its_library_page_or_its_file(monkeypatch):
    folder = Path("/runs/s")
    assert server.link("https://lib", "s", folder) == "https://lib/#/run/s"
    assert server.link("", "s", folder) == "/runs/s/report.md (session s)"
    monkeypatch.setattr(server, "PUBLIC", True)
    assert server.link("https://lib", "s", folder) == "https://lib/public/s"


def test_the_calls_left_line_counts_one_in_the_singular():
    run = runs.Run(session="s", effort="quick")
    run.calls = [{"tool": "search_papers"}] * 3
    run.papers = {str(i): None for i in range(5)}  # type: ignore[dict-item]
    line = server.left_line(run)
    assert "call search_papers 1 more time," in line and "read 1 more paper," in line
