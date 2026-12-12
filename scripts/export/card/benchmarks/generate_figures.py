"""
Draws the benchmark card's four figures and fills its counts, from the export's own benchmarks

Each construction figure follows one worked case, whose references come from the released citations
"""

from __future__ import annotations

import statistics
from datetime import date
from pathlib import Path
from typing import Any

import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from matplotlib.patches import FancyBboxPatch
from style import (
    BLUE,
    INK,
    LEAD,
    LEFT,
    MUTED,
    OCHRE,
    OUTLINE,
    PANEL,
    PURPLE,
    RIGHT,
    Page,
    apply_theme,
    tint,
    write_runs,
)

FOLDERS = ("surveymatch", "frontiermatch", "consensusmatch")
SPLITS = ("train", "val", "test")
# the worked case each construction figure draws, one per benchmark, kept as later cutoffs only add
EXAMPLES = {
    "surveymatch": "2403.14734",
    "frontiermatch": "1907.04444_1912.12033",
    "consensusmatch": "2305.19860_2306.05817_2307.02046",
}

# the cutoffs the GraphIV paper reports each benchmark at
CUTOFFS = {
    "surveymatch": "R@100, R@200, R@500",
    "frontiermatch": "R@20, R@50, R@100",
    "consensusmatch": "R@20, R@50, R@100",
}
# each benchmark as (folder, color, its reviews, what a case asks)
PANELS = [
    ("surveymatch", LEAD, 1, "Given one review,\nfind what it cites"),
    ("frontiermatch", BLUE, 2, "Given where a topic stood,\nfind what came next"),
    ("consensusmatch", OCHRE, 3, "Find what every review\nof a topic agrees on"),
]
SPLIT_SHARES = ("train", "val", "test")
TITLES = {
    "surveymatch": "SurveyMatch",
    "frontiermatch": "FrontierMatch",
    "consensusmatch": "ConsensusMatch",
}


def panel(
    page: Page,
    x: float,
    top: float,
    width: float,
    high: float,
    spec: tuple[str, str, int, str],
    info: dict[str, Any],
) -> None:
    """
    One benchmark as a tall card: its name, its reviews, what it asks, then its numbers

    Args:
        page: The page.
        x: Left edge.
        top: Top edge.
        width: Width.
        high: Height.
        spec: (folder, color, reviews, what it asks).
        info: The benchmark's summary.
    """
    ax = page.ax
    folder, color, reviews, asks = spec
    ax.add_patch(
        FancyBboxPatch(
            (x, top),
            width,
            high,
            boxstyle="round,pad=0,rounding_size=0.12",
            facecolor=PANEL,
            edgecolor=tint(color, 0.6),
            linewidth=1.3,
        )
    )
    inner = x + 0.25
    ax.text(
        inner,
        top + 0.5,
        TITLES[folder],
        fontsize=16,
        fontweight="bold",
        color=color,
        family="monospace",
        va="baseline",
    )
    # one page glyph per review a case is built from
    for index in range(reviews):
        gx = inner + index * 0.32
        ax.add_patch(
            FancyBboxPatch(
                (gx, top + 0.78),
                0.24,
                0.32,
                boxstyle="round,pad=0,rounding_size=0.03",
                facecolor=tint(color, 0.18),
                edgecolor=color,
                linewidth=1.1,
            )
        )
        for line in range(3):
            ax.plot([gx + 0.05, gx + 0.19], [top + 0.88 + line * 0.07] * 2, color=color, lw=0.8)
    label = ax.text(
        inner + reviews * 0.32 + 0.05,
        top + 1.0,
        f"{reviews} review{'s' * (reviews > 1)} a case",
        fontsize=11,
        color=MUTED,
        va="baseline",
    )
    if reviews == 1:
        page.marked.append((label, 1))
    for index, line in enumerate(asks.split("\n")):
        ax.text(
            inner,
            top + 1.55 + index * 0.27,
            line,
            fontsize=13.5,
            fontweight="semibold",
            va="baseline",
        )
    total = sum(info["splits"].values())
    ax.text(inner, top + 2.65, f"{total:,}", fontsize=30, fontweight="bold", va="baseline")
    ax.text(inner, top + 2.92, "cases", fontsize=11.5, color=MUTED, va="baseline")
    # the split as one bar, each part labeled with its count
    bar_top, bar_w = top + 3.2, width - 0.5
    left = inner
    for index, split in enumerate(SPLIT_SHARES):
        n = info["splits"][split]
        part = bar_w * n / total
        ax.add_patch(
            FancyBboxPatch(
                (left, bar_top),
                part - 0.03,
                0.22,
                boxstyle="round,pad=0,rounding_size=0.04",
                facecolor=tint(color, 0.85 - 0.3 * index),
                edgecolor="none",
            )
        )
        name = ax.text(left, bar_top + 0.45, split, fontsize=10, color=MUTED, va="baseline")
        if reviews == 1 and index == 0:
            page.marked.append((name, 2))
        ax.text(left, bar_top + 0.66, f"{n:,}", fontsize=11, fontweight="semibold", va="baseline")
        left += part
    rows = [
        ("answer size", f"{info['answer_median']:g} papers, median"),
        ("scored by", CUTOFFS[folder]),
        ("years", f"{info['years'][0]} to {info['years'][1]}"),
        ("topics", f"{info['topics']} subfields, {info['leaves']:,} leaves"),
    ]
    ax.plot([inner, x + width - 0.25], [top + 4.15, top + 4.15], color=OUTLINE, lw=0.8)
    for index, (name, value) in enumerate(rows):
        y = top + 4.5 + index * 0.32
        ax.text(inner, y, name, fontsize=10.5, color=MUTED, va="baseline")
        ax.text(inner + 1.15, y, value, fontsize=11, color=INK, va="baseline")


ROW = 0.62


def x_of(day: str, start: date, stop: date, left: float, right: float) -> float:
    """
    Where a date sits on the timeline

    Args:
        day: An iso date.
        start: The timeline's first day.
        stop: Its last day.
        left: Its left edge.
        right: Its right edge.

    Returns:
        The x position in inches.
    """
    span = (stop - start).days or 1
    return left + (right - left) * (date.fromisoformat(day) - start).days / span


def timeline(
    page: Page, top: float, example: dict[str, Any], answer: set[str], color: str, labels: list[str]
) -> float:
    """
    Every reference of the case's reviews on one timeline, a row per review

    Args:
        page: The page.
        top: Top edge.
        example: The worked case with its references.
        answer: The references that are the answer.
        color: The benchmark's color.
        labels: Each review's short name, in anchor order.

    Returns:
        The bottom edge.
    """
    ax = page.ax
    refs = example["references"]
    days = [r["date"] for r in refs.values()] + example["dates"]
    start = date(int(min(days)[:4]), 1, 1)
    stop = date.fromisoformat(max(days))
    stop = date(stop.year + (stop.month > 6), 7 if stop.month <= 6 else 1, 1)
    label_w = 2.1
    left, right = LEFT + label_w, page.right - 0.2
    high = ROW * len(example["anchors"]) + 0.5
    ax.add_patch(
        FancyBboxPatch(
            (LEFT, top),
            page.right - LEFT,
            high,
            boxstyle="round,pad=0,rounding_size=0.1",
            facecolor=PANEL,
            edgecolor=OUTLINE,
            linewidth=1.0,
        )
    )
    for row, (anchor, label, day) in enumerate(
        zip(example["anchors"], labels, example["dates"], strict=True)
    ):
        y = top + 0.35 + row * ROW
        ax.text(LEFT + 0.2, y, label, fontsize=11, fontweight="semibold", va="center")
        ax.text(LEFT + 0.2, y + 0.2, day, fontsize=9.5, color=MUTED, va="center")
        ax.plot([left, right], [y, y], color=OUTLINE, lw=0.8, zorder=1)
        cited = [(t, r) for t, r in refs.items() if anchor in r["by"]]
        for target, ref in cited:
            x = x_of(ref["date"], start, stop, left, right)
            inside = target in answer
            ax.plot(
                x,
                y,
                "o",
                markersize=5.5 if inside else 4,
                color=color if inside else tint(MUTED, 0.35),
                markeredgewidth=0,
                zorder=3 if inside else 2,
            )
        x = x_of(day, start, stop, left, right)
        ax.plot(x, y, marker="s", markersize=9, color=INK, zorder=4)
    years = range(start.year, stop.year + 1)
    step = max(1, len(years) // 8)
    for year in years[::step]:
        x = x_of(f"{year}-01-01", start, stop, left, right)
        ax.text(x, top + high - 0.08, str(year), fontsize=9.5, color=MUTED, ha="center")
    x = x_of(example["date_max"], start, stop, left, right)
    ax.plot([x, x], [top + 0.12, top + high - 0.28], color=INK, lw=1.2, ls=(0, (3, 2)), zorder=2)
    ax.text(x, top + 0.1, "date_max", fontsize=9.5, color=INK, ha="center", fontweight="semibold")
    return top + high


def question(page: Page, top: float, example: dict[str, Any], answer: int, color: str) -> float:
    """
    The question the case asks and the size of its answer, under the timeline

    Args:
        page: The page.
        top: Top edge.
        example: The worked case.
        answer: How many papers the answer holds.
        color: The benchmark's color.

    Returns:
        The bottom edge.
    """
    ax = page.ax
    ax.text(LEFT, top, "query_text", fontsize=10.5, family="monospace", color=MUTED, va="baseline")
    lines = page.wrapped(example["query"], page.right - LEFT - 1.6, 12.5)
    for index, line in enumerate(lines):
        ax.text(LEFT + 1.6, top + index * 0.24, line, fontsize=12.5, va="baseline")
    y = top + len(lines) * 0.24 + 0.2
    ax.text(LEFT, y, "citations", fontsize=10.5, family="monospace", color=MUTED, va="baseline")
    ax.text(
        LEFT + 1.6,
        y,
        f"{answer} papers, the dots in color",
        fontsize=12.5,
        color=color,
        fontweight="semibold",
        va="baseline",
    )
    return y


def construction(
    page: Page,
    title: list[tuple[str, bool | str]],
    steps: list[tuple[str, str, str]],
    example: dict[str, Any],
    answer: set[str],
    color: str,
    labels: list[str],
    extra_note: bool = False,
) -> float:
    """
    A construction figure: the title, the steps a case is built by, then one real case

    Args:
        page: The page.
        title: The title's runs.
        steps: (name, detail, kind) per step, drawn left to right with arrows between.
        example: The worked case with its references.
        answer: The references that are the answer.
        color: The benchmark's color.
        labels: Each review's short name, in anchor order.
        extra_note: Whether the answer step carries the second footnote.

    Returns:
        Where the footnotes start.
    """
    page.title([title])
    gap = 0.45
    width = (page.right - LEFT - gap * (len(steps) - 1)) / len(steps)
    edges = []
    for index, (name, detail, kind) in enumerate(steps):
        note = 2 if index == len(steps) - 1 and extra_note else 0
        left = LEFT + index * (width + gap)
        edges.append(page.box(left, 1.5, width, 1.15, name, detail, kind, note))
    for a, b in zip(edges, edges[1:], strict=False):
        page.arrow((a[1] + 0.04, 2.075), (b[0] - 0.04, 2.075))
    page.panel_title(LEFT, 3.25, "One real case", note=1)
    bottom = timeline(page, 3.45, example, answer, color, labels)
    return question(page, bottom + 0.45, example, len(answer), color) + 0.55


def draw_overview(data: dict[str, Any], out: Path) -> None:
    """
    benchmarks.png: the card's title and one panel per benchmark

    Args:
        data: The settings and one summary per benchmark.
        out: Where the figure is written.
    """
    page = Page(8.75)
    page.title([[("GraphIV Benchmarks:", True), ("one question, many papers", False)]])
    subtitle: list[tuple[str, bool | str]] = [
        ("Three ways to score a retriever against what", False),
        ("arXiv's reviews", PURPLE),
        ("cite, version", False),
        (str(data["cutoff"]), LEAD),
    ]
    write_runs(page.fig, *page.at(LEFT, 1.6), subtitle, 15, "medium", INK)
    gap = 0.35
    width = (RIGHT - LEFT - 2 * gap) / 3
    for index, spec in enumerate(PANELS):
        panel(page, LEFT + index * (width + gap), 2.0, width, 5.75, spec, data[spec[0]])
    notes = [
        "A review is a paper GraphIV's survey labeler scores 0.95 or more.",
        "A seeded hash of the case's anchors under 69420, so a later version never moves a case.",
    ]
    page.save(out, 8.25, notes)


def draw_surveymatch(data: dict[str, Any], out: Path) -> None:
    """
    benchmarks-surveymatch.png: how a SurveyMatch case is built, on one real case

    Args:
        data: The settings and one summary per benchmark.
        out: Where the figure is written.
    """
    example = data["surveymatch"]["example"]
    s = data["settings"]
    page = Page(7.1)
    steps = [
        (
            "One review",
            f"review score {s['SURVEY_THRESHOLD']}+\n{s['SURVEYMATCH_FLOOR']}+ resolved references",
            "data",
        ),
        (
            "Gemma 4 writes the question",
            "from its title and abstract\nnaming no system or author",
            "model",
        ),
        ("The answer", "every reference it resolves\nto a paper in GraphIV", "step"),
    ]
    top = construction(
        page,
        [("SurveyMatch:", LEAD), ("given one review, find what it cites", False)],
        steps,
        example,
        set(example["citations"]),
        LEAD,
        ["the review"],
    )
    notes = [
        f"{example['titles'][0]} ({example['anchors'][0]}). A dot is one of its references at that"
        " paper's date, and date_max is the review's own date.",
    ]
    page.save(out, top, notes)


def draw_frontiermatch(data: dict[str, Any], out: Path) -> None:
    """
    benchmarks-frontiermatch.png: how a FrontierMatch case is built, on one real case

    Args:
        data: The settings and one summary per benchmark.
        out: Where the figure is written.
    """
    example = data["frontiermatch"]["example"]
    s = data["settings"]
    page = Page(7.95)
    steps = [
        (
            "Two reviews, one topic",
            f"same leaf, cosine {s['FRONTIER_COSINE']:.2f}+\nat most {s['GAP_DAYS']} days apart",
            "data",
        ),
        (
            "Gemma 4 writes the question",
            "from the earlier review\nnaming no system or author",
            "model",
        ),
        (
            "The answer",
            f"what the later one cites and\nthe earlier does not, {s['FRONTIER_MIN_KEY']}+ papers",
            "step",
        ),
    ]
    top = construction(
        page,
        [("FrontierMatch:", BLUE), ("given where a topic stood, find what came next", False)],
        steps,
        example,
        set(example["citations"]),
        BLUE,
        ["earlier review", "later review"],
        extra_note=True,
    )
    notes = [
        f"{example['titles'][0]} ({example['anchors'][0]}) and {example['titles'][1]}"
        f" ({example['anchors'][1]}). date_max is the later review's date.",
        f"An answer is published no earlier than {s['FRONTIER_WINDOW_DAYS']} days before the"
        " earlier review, so it is what the topic was doing between the two.",
    ]
    page.save(out, top, notes)


def draw_consensusmatch(data: dict[str, Any], out: Path) -> None:
    """
    benchmarks-consensusmatch.png: how a ConsensusMatch case is built, on one real case

    Args:
        data: The settings and one summary per benchmark.
        out: Where the figure is written.
    """
    example = data["consensusmatch"]["example"]
    s = data["settings"]
    page = Page(8.15)
    steps = [
        (
            "Three reviews, one topic",
            f"same leaf, cosine {s['CONSENSUS_COSINE']:.2f}+ each pair\n"
            f"within {s['GAP_DAYS']} days",
            "data",
        ),
        (
            "Gemma 4 writes the question",
            "from all three reviews\nnaming no system or author",
            "model",
        ),
        (
            "The answer",
            f"what all three cite, dated before\nthe first, {s['CONSENSUS_MIN_KEY']}+ papers",
            "step",
        ),
    ]
    top = construction(
        page,
        [("ConsensusMatch:", OCHRE), ("find what every review of a topic agrees on", False)],
        steps,
        example,
        set(example["citations"]),
        OCHRE,
        ["first review", "second review", "third review"],
    )
    notes = [
        "; ".join(f"{t} ({a})" for t, a in zip(example["titles"], example["anchors"], strict=True))
        + ". date_max is the first review's date.",
    ]
    page.save(out, top, notes)


def summarize(root: Path, folder: str) -> dict[str, Any]:
    """
    One benchmark's split sizes, answer sizes, years and topics, plus its worked case

    Args:
        root: The export's hf/benchmarks/.
        folder: The benchmark's directory.

    Returns:
        The summary.
    """
    rows = [r for s in SPLITS for r in pq.read_table(root / folder / f"{s}.parquet").to_pylist()]
    example = next((r for r in rows if r["case_id"] == EXAMPLES[folder]), rows[0])
    return {
        "splits": {s: sum(r["split"] == s for r in rows) for s in SPLITS},
        "answer_median": statistics.median(r["n_citations"] for r in rows),
        "years": [min(r["date_max"].year for r in rows), max(r["date_max"].year for r in rows)],
        "topics": len({r["split_group"] for r in rows}),
        "leaves": len({(r["topic_l0"], r["topic_l1"], r["topic_l2"]) for r in rows}),
        "headline_k": rows[0]["headline_k"],
        "example": {
            "case_id": example["case_id"],
            "query": example["query_text"],
            "anchors": example["anchors"],
            "titles": [" ".join(t.split()) for t in example["anchor_titles"]],
            "dates": [d.isoformat() for d in example["anchor_dates"]],
            "date_max": example["date_max"].isoformat(),
            "citations": example["citations"],
        },
    }


def references(release: Path, anchors: list[str]) -> dict[str, dict[str, Any]]:
    """
    Every released paper the anchors cite that is older than the anchor citing it

    Args:
        release: The export.
        anchors: The worked case's reviews.

    Returns:
        Each reference's date and which anchors cite it.
    """
    data = release / "hf" / "data"
    cited = ds.dataset(data / "citations", format="parquet").to_table(
        columns=["source_id", "target_id"], filter=pc.field("source_id").isin(anchors)
    )
    ids = sorted(set(cited["target_id"].to_pylist()) | set(anchors))
    dates = ds.dataset(data / "papers", format="parquet").to_table(
        columns=["arxiv_id", "date"], filter=pc.field("arxiv_id").isin(ids)
    )
    when = dict(zip(dates["arxiv_id"].to_pylist(), dates["date"].to_pylist(), strict=True))
    out: dict[str, dict[str, Any]] = {}
    seen: set[tuple[str, str]] = set()
    for source, target in zip(
        cited["source_id"].to_pylist(), cited["target_id"].to_pylist(), strict=True
    ):
        if (source, target) in seen or not when[target] < when[source]:
            continue
        seen.add((source, target))
        out.setdefault(target, {"date": when[target].isoformat(), "by": []})["by"].append(source)
    return out


def counts_table(facts: dict[str, Any]) -> str:
    """
    The card's table of cases per split and answer sizes

    Args:
        facts: What the benchmark stage recorded.

    Returns:
        The markdown table.
    """
    table = [
        "| Benchmark | Cases | Train | Val | Test | Answer, Median |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for metric, c in facts["counts"].items():
        cells = [sum(c.values()), *(c[s] for s in SPLITS), facts["median_answer"][metric]]
        name = TITLES.get(metric, metric)
        table.append(f"| {name} | " + " | ".join(f"{n:,}" for n in cells) + " |")
    return "\n".join(table)


def generate(release: Path, facts: dict[str, Any], out: Path) -> dict[str, str]:
    """
    Draws the four figures into the card's directory and returns what its placeholders read

    Args:
        release: The export.
        facts: What each stage recorded.
        out: The card's directory under hf/.

    Returns:
        Each placeholder's text.
    """
    recorded = facts["benchmarks"]
    data: dict[str, Any] = {"settings": recorded["settings"], "cutoff": recorded["cutoff"]}
    for folder in FOLDERS:
        data[folder] = summarize(release / "hf" / "benchmarks", folder)
        anchors = data[folder]["example"]["anchors"]
        data[folder]["example"]["references"] = references(release, anchors)
    apply_theme()
    draw_overview(data, out / "benchmarks.png")
    draw_surveymatch(data, out / "benchmarks-surveymatch.png")
    draw_frontiermatch(data, out / "benchmarks-frontiermatch.png")
    draw_consensusmatch(data, out / "benchmarks-consensusmatch.png")
    return {"cutoff": str(recorded["cutoff"]), "counts": counts_table(recorded)}
