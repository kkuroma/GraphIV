"""
Session runs: an issued id with its effort, a run read back after a restart, tables by shape, a fork
Ending, hiding, pruning and the renaming of directories named before runs were named by their id
"""

import json
from datetime import datetime, timedelta
from pathlib import Path

from src.mcp import runs
from src.mcp.runs import Evidence


def columns(options: list[str]) -> dict:
    return {
        "columns": [
            {"name": "kind", "kind": "choice", "description": "a", "options": options},
            {"name": "trained", "kind": "bool", "description": "b", "options": []},
        ]
    }


def test_a_run_survives_a_restart_with_its_effort_and_draft(tmp_path: Path):
    run = runs.start(tmp_path, "dense retrieval", "deep")
    label = run.keep(
        Evidence(arxiv_id="2101.00001", pid="p3", section="", text="t", quote="q"), "Lee"
    )
    run.draft = {"question": "q"}
    run.log("read_paper", {"q": 1}, "reply 2101.00001", 0.0)
    runs.RUNS.clear()
    back = runs.find(tmp_path, run.session)
    assert back is not None
    assert back.evidence[label].pid == "p3"
    assert back.served == {"2101.00001"}
    assert (back.effort, back.draft) == ("deep", {"question": "q"})


def test_a_revised_schema_adds_rows_to_the_same_table():
    run = runs.Run(session="s-1")
    first = run.add_row(columns(["dense", "sparse"]), {"arxiv_id": "1", "method": "a", "cells": {}})
    second = run.add_row(
        columns(["sparse", "graph"]), {"arxiv_id": "2", "method": "b", "cells": {}}
    )
    again = run.add_row(columns(["dense"]), {"arxiv_id": "1", "method": "a2", "cells": {}})
    assert first == second == again == "T1"
    table = run.table("t1")
    assert table is not None
    assert table["schema"]["columns"][0]["options"] == ["dense", "sparse", "graph"]
    assert [r["method"] for r in table["rows"]] == ["b", "a2"]


def test_an_unrecorded_run_shows_no_marker():
    assert runs.Run(session="", tracked=False).mark("Lee1") == ""
    assert runs.Run(session="s-1").mark("Lee1") == " [Lee1]"


def test_a_fork_changes_nothing_in_its_run(tmp_path: Path):
    run = runs.start(tmp_path, "dense retrieval", "deep")
    fork = run.fork()
    fork.keep(Evidence(arxiv_id="2101.00001", pid="p3", section="", text="t", quote="q"), "Lee")
    fork.add_row(columns(["dense"]), {"arxiv_id": "1", "method": "a", "cells": {}})
    assert (fork.session, fork.effort, fork.folder) == (run.session, "deep", None)
    assert run.evidence == {} and run.tables == {}
    assert fork.lock is not run.lock


def test_a_run_directory_is_named_by_its_id(tmp_path: Path):
    run = runs.start(tmp_path, "dense retrieval")
    assert runs.is_id(run.session)
    assert run.folder == tmp_path / run.session
    assert (tmp_path / run.session / runs.STATE).is_file()


def test_an_ended_run_stays_ended_and_writes_no_directory(tmp_path: Path):
    run = runs.start(tmp_path, "dense retrieval")
    run.end()
    runs.RUNS.clear()
    back = runs.find(tmp_path, run.session)
    assert back is not None and back.ended
    hidden = tmp_path / f"{run.session}{runs.HIDDEN}"
    _ = (tmp_path / run.session).rename(hidden)
    run.log("read_paper", {}, "reply", 0.0)
    assert not (tmp_path / run.session).exists()


def test_a_hidden_run_is_not_found(tmp_path: Path):
    run = runs.start(tmp_path, "dense retrieval")
    _ = (tmp_path / run.session).rename(tmp_path / f"{run.session}{runs.HIDDEN}")
    runs.RUNS.clear()
    assert runs.find(tmp_path, run.session) is None
    assert runs.find(tmp_path, "../x") is None


def test_an_old_directory_takes_a_fresh_id(tmp_path: Path):
    old = tmp_path / "2026-11-26-222236-polar-codes"
    old.mkdir()
    _ = (old / runs.STATE).write_text(json.dumps({"session": "s-1a2b3c4d", "started": 1.0}))
    (tmp_path / "2026-11-27-plain").mkdir()
    runs.adopt(tmp_path)
    names = sorted(d.name for d in tmp_path.iterdir())
    assert len(names) == 2 and all(runs.is_id(n) for n in names)
    states = [json.loads(s.read_text()) for s in tmp_path.glob(f"*/{runs.STATE}")]
    assert [s["session"] for s in states] == [
        p.parent.name for p in tmp_path.glob(f"*/{runs.STATE}")
    ]


def test_prune_deletes_runs_past_their_days_then_the_oldest_past_the_count(tmp_path):
    def saved(when):
        run = runs.start(tmp_path, "t")
        (tmp_path / run.session / "run.json").write_text(json.dumps({"saved": when}))
        return run

    old = saved("2020-01-01T00:00:00")
    now = datetime.now()
    kept = [saved((now - timedelta(hours=h)).isoformat(timespec="seconds")) for h in (1, 2, 3)]
    gone = runs.prune(tmp_path, 3, 2)
    assert set(gone) == {old.session, kept[2].session}
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(r.session for r in kept[:2])
    assert old.session not in runs.RUNS and old.ended
