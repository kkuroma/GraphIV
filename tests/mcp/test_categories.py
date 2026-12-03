"""
Runs filed under the arXiv categories of the papers their reports cite
"""

import json
from pathlib import Path

import pytest

from src.mcp import categories


def test_a_category_needs_a_quarter_of_the_cited_papers():
    codes = ["cs.CL"] * 5 + ["cs.LG"] * 3 + ["stat.ML"] * 2
    assert categories.pick(codes) == ["Computation and Language", "Machine Learning"]


def test_a_retired_archive_counts_with_the_category_that_replaced_it():
    assert categories.pick(["cmp-lg", "cs.CL", "cs.CL", "cs.CL", "cs.LG"]) == [
        "Computation and Language"
    ]


def test_a_run_takes_three_categories_at_most():
    assert categories.pick(["cs.CL"] * 3 + ["cs.LG"] * 3 + ["cs.CV"] * 3 + ["cs.IR"] * 3) == [
        "Computation and Language",
        "Machine Learning",
        "Computer Vision and Pattern Recognition",
    ]


def test_only_markers_in_the_report_count():
    marks = {"Lee1": "2101.00001", "Kim2": "2101.00002", "Park3": "2101.00003"}
    text = "Dense retrieval [Lee1, Kim2] beats BM25 [Lee1]."
    assert categories.cited(text, marks) == {"2101.00001", "2101.00002"}


def test_a_saved_run_is_filed_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    folder = tmp_path / "run"
    folder.mkdir()
    evidence = {"Lee1": {"arxiv_id": "2101.00001"}, "Kim2": {"arxiv_id": "2101.00002"}}
    (folder / "run.json").write_text(json.dumps({"evidence": evidence}))
    (folder / "report.md").write_text("A [Lee1] and B [Kim2].")
    asked: list[set[str]] = []

    def primary(dsn: str, ids: set[str]) -> dict[str, str]:
        asked.append(ids)
        return {"2101.00001": "quant-ph", "2101.00002": "quant-ph"}

    monkeypatch.setattr(categories, "primary", primary)
    assert categories.file_all(tmp_path, "") == 1
    assert json.loads((folder / "run.json").read_text())["categories"] == ["Quantum Physics"]
    assert categories.file_all(tmp_path, "") == 0
    assert asked == [{"2101.00001", "2101.00002"}]
