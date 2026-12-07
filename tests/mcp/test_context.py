"""
Reloading the graph export: new calls get the new export, a call holding the old context keeps it
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from src.mcp import context
from src.mcp.context import Context
from src.mcp.relay import Relay


def held(graph: object) -> Context:
    return Context(
        config={"dataset": {"GRAPH_PATH": "export.npz"}},
        dsn="",
        graph=graph,  # pyright: ignore[reportArgumentType]
        model=Relay({}),
        pipes={},
        weights={},
        seed_limit=0,
        html=Path(),
        pdfs=Path(),
        runs=Path(),
        pdftotext="",
        fetch=False,
        embedder=None,  # pyright: ignore[reportArgumentType]
    )


def test_a_reload_swaps_the_export_for_new_calls_only(monkeypatch: pytest.MonkeyPatch):
    old = held(SimpleNamespace(ids=["a"]))
    new = SimpleNamespace(ids=["a", "b"])
    monkeypatch.setitem(context.HELD, "context", old)
    monkeypatch.setattr(context, "load_graph_export", lambda path: new)
    monkeypatch.setattr(context, "pipelines", lambda config, graph: {"focused": graph})
    assert context.reload_graph() == 2
    assert context.load().graph is new
    assert context.load().pipes == {"focused": new}
    assert old.graph.ids == ["a"]
    assert context.load().model is old.model
