"""
One export as a directory: what marks it finished, and which exports the retention keeps
"""

from pathlib import Path

import layout


def test_only_the_newest_exports_stay(tmp_path: Path) -> None:
    for name in ("graphiv-2026-11-16", "graphiv-2026-11-23", "graphiv-2026-11-30", "hf"):
        (tmp_path / name).mkdir()
    (tmp_path / "graphiv-2026-11-09.dump").write_bytes(b"")
    gone = layout.prune(tmp_path, 2)
    assert [p.name for p in gone] == ["graphiv-2026-11-16"]
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "graphiv-2026-11-09.dump",
        "graphiv-2026-11-23",
        "graphiv-2026-11-30",
        "hf",
    ]


def test_the_manifest_marks_an_export_finished(tmp_path: Path) -> None:
    release = tmp_path / "graphiv-2026-11-30"
    release.mkdir()
    layout.record(release, "data", {"rows": {"papers": 3}})
    assert layout.recorded(release) == {"data": {"rows": {"papers": 3}}}
    assert not layout.finished(release)
    layout.finish(release, {"date": layout.day(release)})
    assert layout.finished(release)
    layout.reopen(release)
    assert not layout.finished(release)


def test_the_newest_export_is_found_by_its_date(tmp_path: Path) -> None:
    for name in ("graphiv-2026-11-23", "graphiv-2026-11-30", "graphiv-2026-12-01.part"):
        (tmp_path / name).mkdir()
    assert layout.newest(tmp_path).name == "graphiv-2026-11-30"
    assert layout.repo(tmp_path / "graphiv-2026-11-30", "data").parts[-2:] == ("hf", "data")
