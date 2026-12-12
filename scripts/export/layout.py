"""
One export as a directory: graphiv-<date>/ under EXPORT_PATH, named by the newest paper it holds

It carries the dump, an hf/ mirror of the four Hugging Face repos, and manifest.json written last
Each stage records what it wrote under .stages/, which the card stage folds into the manifest
"""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

import psycopg

RELEASE = re.compile(r"^graphiv-\d{4}-\d{2}-\d{2}$")
HF = "hf"
# each Hugging Face repo's directory under hf/, by the [export] key holding its id
REPOS = {
    "data": "DATA_REPO",
    "citation_intent": "CITATION_REPO",
    "survey": "SURVEY_REPO",
    "benchmarks": "BENCHMARK_REPO",
}
STAGES = ".stages"
MANIFEST = "manifest.json"


def newest_paper(dsn: str) -> str:
    """
    The date of the newest paper an export carries, which names the export

    Args:
        dsn: libpq connection string.

    Returns:
        The date as YYYY-MM-DD.
    """
    with psycopg.connect(dsn) as conn:
        row = conn.execute("SELECT max(date)::text FROM papers WHERE stage >= 3").fetchone()
    if not row or not row[0]:
        raise SystemExit("[export] no paper has reached stage 3, so there is nothing to export")
    return str(row[0])


def current(cfg: dict[str, Any]) -> Path:
    """
    The export the database holds now, created when it does not exist yet

    Args:
        cfg: The config.

    Returns:
        Its directory.
    """
    root = Path(str(cfg["export"]["EXPORT_PATH"]))
    release = root / f"graphiv-{newest_paper(str(cfg['database']['PG_DEST']))}"
    release.mkdir(parents=True, exist_ok=True)
    return release


def newest(root: Path) -> Path:
    """
    The newest export under EXPORT_PATH, finished or not

    Args:
        root: EXPORT_PATH.

    Returns:
        Its directory.
    """
    found = sorted(p for p in root.iterdir() if p.is_dir() and RELEASE.match(p.name))
    if not found:
        raise SystemExit(f"[export] no graphiv-<date>/ under {root}, so run the export first")
    return found[-1]


def day(release: Path) -> str:
    """
    The date an export is named by

    Args:
        release: The export.

    Returns:
        The date as YYYY-MM-DD.
    """
    return release.name.removeprefix("graphiv-")


def repo(release: Path, name: str) -> Path:
    """
    One repo's mirror inside an export

    Args:
        release: The export.
        name: data, citation_intent, survey or benchmarks.

    Returns:
        Its directory, which may not exist yet.
    """
    return release / HF / name


def replace(part: Path, target: Path) -> None:
    """
    Puts a finished piece in place of whatever an earlier run left there

    Args:
        part: The piece, written under a .part name.
        target: Where it belongs.
    """
    if target.is_dir():
        shutil.rmtree(target)
    else:
        target.unlink(missing_ok=True)
    _ = part.replace(target)


def reopen(release: Path) -> None:
    """
    Marks an export unfinished, since a stage is about to rewrite one of its pieces

    Args:
        release: The export.
    """
    (release / MANIFEST).unlink(missing_ok=True)


def record(release: Path, stage: str, facts: dict[str, Any]) -> None:
    """
    Keeps what a stage wrote, for the manifest and the cards to read later

    Args:
        release: The export.
        stage: dump, data, benchmarks or cards.
        facts: Plain values that go into the manifest under that name.
    """
    folder = release / STAGES
    folder.mkdir(exist_ok=True)
    part = folder / f"{stage}.json.part"
    _ = part.write_text(json.dumps(facts, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(part, folder / f"{stage}.json")


def recorded(release: Path) -> dict[str, Any]:
    """
    Everything the stages recorded so far

    Args:
        release: The export.

    Returns:
        Each stage's facts by its name.
    """
    folder = release / STAGES
    if not folder.is_dir():
        return {}
    return {
        p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))
    }


def finish(release: Path, manifest: dict[str, Any]) -> None:
    """
    Writes the manifest, which is what marks an export complete

    Args:
        release: The export.
        manifest: Its contents.
    """
    part = release / f"{MANIFEST}.part"
    _ = part.write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(part, release / MANIFEST)


def finished(release: Path) -> bool:
    """
    Whether every stage up to the cards has landed

    Args:
        release: The export.

    Returns:
        True once the manifest exists.
    """
    return (release / MANIFEST).is_file()


def prune(root: Path, keep: int) -> list[Path]:
    """
    Deletes every export but the newest few, each with its dump, mirror and manifest

    Args:
        root: EXPORT_PATH.
        keep: How many exports stay.

    Returns:
        The exports deleted.
    """
    found = sorted(p for p in root.iterdir() if p.is_dir() and RELEASE.match(p.name))
    gone = found[: max(len(found) - keep, 0)]
    for release in gone:
        shutil.rmtree(release)
    return gone
