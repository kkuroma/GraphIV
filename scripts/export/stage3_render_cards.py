"""
Fill each Hugging Face card and draw its figures from the export's own files, then finish the export

A card is card/<repo>/: a README with {{name}} placeholders, generate_figures.py, and files/ as is
The manifest is written once every card landed, and only the newest [export] KEEP exports stay
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import shutil
import sys
from datetime import date
from pathlib import Path
from types import ModuleType
from typing import Any

import layout

from src.core.config import load_config

CARDS = Path(__file__).resolve().parent / "card"
PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")
# the stage each card reads, so a card is drawn only once its files have landed
NEEDS = {"data": "data", "citation_intent": "data", "survey": "data", "benchmarks": "benchmarks"}


def generator(card: Path) -> ModuleType:
    """
    One card's generate_figures.py, loaded beside the shared style and counts

    Args:
        card: The card's directory.

    Returns:
        The module.
    """
    if str(CARDS) not in sys.path:
        sys.path.insert(0, str(CARDS))
    spec = importlib.util.spec_from_file_location(f"card_{card.name}", card / "generate_figures.py")
    if spec is None or spec.loader is None:
        raise SystemExit(f"[cards] {card} has no generate_figures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fill(skeleton: str, values: dict[str, str], name: str) -> str:
    """
    The README with every placeholder replaced, refused when the two sides do not match

    Args:
        skeleton: The README as the repo keeps it.
        values: What generate_figures.py returned.
        name: The card, for the message.

    Returns:
        The filled README.
    """
    wanted = set(PLACEHOLDER.findall(skeleton))
    missing, unused = sorted(wanted - set(values)), sorted(set(values) - wanted)
    if missing or unused:
        raise SystemExit(f"[cards] {name}: no value for {missing}, no placeholder for {unused}")
    return PLACEHOLDER.sub(lambda m: values[m.group(1)], skeleton)


def render(release: Path, facts: dict[str, Any], name: str, out: Path) -> list[str]:
    """
    Draws one card's figures into a directory and writes its filled README and its own files there

    Args:
        release: The export.
        facts: What each stage recorded.
        name: The card.
        out: Where the card lands, the repo's mirror or any other directory.

    Returns:
        The files written, by name.
    """
    card = CARDS / name
    out.mkdir(parents=True, exist_ok=True)
    values = generator(card).generate(release, facts, out)
    skeleton = (card / "README.md").read_text(encoding="utf-8")
    _ = (out / "README.md").write_text(fill(skeleton, values, name), encoding="utf-8")
    for file in sorted((card / "files").glob("*")) if (card / "files").is_dir() else []:
        _ = shutil.copy2(file, out / file.name)
    return sorted(p.name for p in out.iterdir() if p.is_file() and p.suffix != ".parquet")


def main() -> None:
    """
    Render every card whose files have landed, write the manifest, then drop the oldest exports
    """
    ap = argparse.ArgumentParser()
    _ = ap.add_argument("--config_path", default="config.toml")
    _ = ap.add_argument("--release", default="", help="a graphiv-<date>/ other than the newest")
    args = ap.parse_args()

    cfg = load_config(str(args.config_path))
    root = Path(str(cfg["export"]["EXPORT_PATH"]))
    release = Path(args.release) if args.release else layout.newest(root)
    facts = layout.recorded(release)
    if "data" not in facts:
        sys.exit(f"[cards] {release.name} has no released tables, so run the Parquet stage first")
    cards: dict[str, list[str]] = {}
    for name in layout.REPOS:
        if NEEDS[name] not in facts:
            print(f"[cards] {name}: its {NEEDS[name]} stage has not run, so it is left out")
            continue
        print(f"[cards] {name}", flush=True)
        cards[name] = render(release, facts, name, layout.repo(release, name))
        print(f"[cards] {name}: {', '.join(cards[name])}", flush=True)
    manifest = {"date": layout.day(release), "written": date.today().isoformat(), **facts}
    layout.finish(release, {**manifest, "cards": cards})
    print(f"[cards] {release.name} is finished", flush=True)
    keep = int(cfg["export"]["KEEP"])
    for gone in layout.prune(root, keep):
        print(f"[cards] removed {gone.name}, as only the newest {keep} stay", flush=True)


if __name__ == "__main__":
    main()
