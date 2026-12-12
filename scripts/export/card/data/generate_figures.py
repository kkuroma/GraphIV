"""
Draws the dataset card's three figures and fills its counts, all from the export's own Parquet

The tree figure opens the largest field and its largest subfield, since names change every refit
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import counts
import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Circle, FancyBboxPatch, Patch, Polygon, Rectangle
from style import (
    GREEN,
    INK,
    LEAD,
    LEFT,
    MUTED,
    OUTLINE,
    PANEL,
    PURPLE,
    RIGHT,
    STANCE_COLORS,
    STANCES,
    WIDE,
    Page,
    apply_theme,
    compact,
    intents,
    short,
    tick,
    tint,
    write_runs,
)

REPO = "git.kuroma.dev/kkuroma/graphiv"
HUB = "hf.co/datasets/kkuroma/GraphIV"

TITLE: list[list[tuple[str, bool | str]]] = [
    [("GraphIV:", True), ("the open, comprehensive knowledge graph of arXiv,", False)],
    [("rebuilt biweekly on a reproducible pipeline", False)],
]
SUBTITLE: list[tuple[str, bool | str]] = [
    ("Every", False),
    ("arXiv paper,", PURPLE),
    ("every", False),
    ("citation", LEAD),
    ("between them and its", False),
    ("intent,", LEAD),
    ("and every paper's place among", False),
    ("4,096 topics", GREEN),
]
# each released table's columns as (column, what it holds, its footnote or 0)
COLUMNS: dict[str, list[tuple[str, str, int]]] = {
    "citations": [
        ("source_id", "the citing paper", 0),
        ("target_id", "the cited paper", 0),
        ("section", "its section heading", 0),
        ("resolved_by", "how it was matched", 7),
        ("intent", "why it was cited", 8),
        ("intent_score", "the labeler's confidence", 0),
    ],
    "papers": [
        ("arxiv_id", "e.g. 1706.03762", 0),
        ("title", "as arXiv lists it", 0),
        ("abstract", "as arXiv lists it", 0),
        ("date", "first version's date", 0),
        ("primary_category", "e.g. cs.CL", 0),
        ("authors", "as listed", 0),
        ("surnames", "last names, a list", 0),
        ("latest_version", "e.g. v7", 0),
        ("doi", "when it has one", 0),
        ("journal_ref", "where it was published", 0),
        ("survey_probability", "how likely a review", 9),
        ("embedding", "768-d, title and abstract", 1),
    ],
    "topics": [
        ("arxiv_id", "the paper", 0),
        ("level_0, name_0", "field, 1 of 16", 0),
        ("level_1, name_1", "subfield, 1 of 256", 0),
        ("level_2, name_2", "topic, 1 of 4,096", 0),
    ],
}


def card_size(page: Page, columns: list[tuple[str, str, int]]) -> tuple[float, float]:
    """
    Where a card's descriptions start and how wide it has to be, from its measured columns

    Args:
        page: The page, whose renderer measures.
        columns: (column, what it holds, footnote) per column.

    Returns:
        The gutter and the width, in inches.
    """
    gutter = 0.2 + max(page.measure(c, 9.5, family="monospace") for c, _, _ in columns) + 0.2
    holds = max(page.measure(h, 10, color=MUTED) + (0.12 if n else 0) for _, h, n in columns)
    return gutter, gutter + holds + 0.2


def card(
    page: Page,
    x: float,
    top: float,
    width: float,
    name: str,
    rows: int,
    columns: list[tuple[str, str, int]],
    color: str,
    gutter: float,
) -> dict[str, float]:
    """
    One released table as a card: its name, its row count, then each column and what it holds

    Args:
        page: The page.
        x: Left edge.
        top: Top edge.
        width: Width.
        name: The table's name.
        rows: How many rows it has.
        columns: (column, what it holds, footnote) per column.
        color: The table's color.
        gutter: Where the descriptions start, in inches from the left edge.

    Returns:
        Each column's center line, for the joins.
    """
    ax = page.ax
    first, step = top + 1.13, 0.27
    high = 1.13 + step * (len(columns) - 1) + 0.27
    ax.add_patch(
        FancyBboxPatch(
            (x, top),
            width,
            high,
            boxstyle="round,pad=0,rounding_size=0.1",
            facecolor=PANEL,
            edgecolor=tint(color, 0.6),
            linewidth=1.3,
            zorder=2,
        )
    )
    ax.text(
        x + 0.2,
        top + 0.45,
        name,
        fontsize=15,
        fontweight="bold",
        color=color,
        va="baseline",
        family="monospace",
    )
    ax.text(
        x + width - 0.2,
        top + 0.45,
        f"{rows:,} rows",
        fontsize=10.5,
        color=MUTED,
        ha="right",
        va="baseline",
    )
    ax.plot([x + 0.2, x + width - 0.2], [top + 0.78, top + 0.78], color=OUTLINE, lw=0.8)
    lines = {}
    for index, (column, holds, note) in enumerate(columns):
        y = first + index * step
        lines[column] = y
        ax.text(x + 0.2, y, column, fontsize=9.5, color=INK, va="center", family="monospace")
        text = ax.text(x + gutter, y, holds, fontsize=10, color=MUTED, va="center")
        if note:
            page.marked.append((text, note))
    return lines


def join(ax: Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    """
    A join between two tables' key columns, a line with a dot at each end

    Args:
        ax: The page's overlay, in inches from the top left.
        start: One column's end, at a card's edge.
        end: The other's.
    """
    ax.plot([start[0], end[0]], [start[1], end[1]], color=MUTED, lw=1.2, zorder=3)
    for point in (start, end):
        ax.add_patch(Circle(point, 0.045, facecolor=MUTED, edgecolor="none", zorder=4))


def draw_dataset(data: dict[str, Any], out: Path) -> None:
    """
    dataset.png: the title, the headline numbers, where it lives, and the three released tables

    Args:
        data: The cached counts.
        out: Where the figure is written.
    """
    page = Page(14.65)
    ax = page.ax
    total, latest = int(data["papers"][0][0]), str(data["papers"][0][1])
    snapshot = int(data["snapshot"][0][0])
    citations = sum(int(n) for _, _, n in data["cites"])
    released = int(data["released"][0][0])
    extracted = int(data["extracted"][0][0])

    page.title(TITLE)
    write_runs(page.fig, *page.at(LEFT, 2.2), SUBTITLE, 16, "medium", INK)

    # the headline numbers, three tiles a row in one rounded panel
    grid_top, row_high, per_row = 2.6, 1.2, 3
    tiles = [
        (f"{total / 1e6:.2f}M", "arXiv papers (and growing)", 1),
        (f"{total / snapshot:.1%}", "of arXiv's snapshot", 2),
        (short(citations), "citations with intent", 3),
        (f"{4096:,}", "named topics", 4),
        ("2 weeks", "between rebuilds", 5),
        ("RTX 3090", "rebuilds all of it", 6),
    ]
    rows = len(tiles) // per_row
    ax.add_patch(
        FancyBboxPatch(
            (LEFT, grid_top),
            RIGHT - LEFT,
            row_high * rows,
            boxstyle="round,pad=0,rounding_size=0.12",
            facecolor=PANEL,
            edgecolor=OUTLINE,
            linewidth=1.0,
        )
    )
    width = (RIGHT - LEFT) / per_row
    for index, (value, name, note) in enumerate(tiles):
        row, col = divmod(index, per_row)
        top, middle = grid_top + row * row_high, LEFT + width * (col + 0.5)
        ax.text(middle, top + 0.7, value, fontsize=30, fontweight="bold", ha="center")
        label = ax.text(middle, top + 1.0, name, fontsize=12.5, color=MUTED, ha="center")
        page.marked.append((label, note))
        if col:
            x = LEFT + width * col
            ax.plot([x, x], [top + 0.22, top + row_high - 0.22], color=OUTLINE, lw=1.0)
    for row in range(1, rows):
        y = grid_top + row * row_high
        ax.plot([LEFT + 0.25, RIGHT - 0.25], [y, y], color=OUTLINE, lw=1.0)

    # where it lives, under which license, and how fresh it is
    x, line = page.at(LEFT, 0)[0], page.at(0, 5.5)[1]
    for index, (label, value) in enumerate(
        [
            ("Data", f"{HUB}, CC BY-NC 4.0"),
            ("Code", f"{REPO}, AGPLv3"),
            ("Papers up to", latest),
        ]
    ):
        if index:
            x += 0.42 / WIDE
        x = write_runs(page.fig, x, line, [(label, False)], 12, "medium", MUTED)
        x = write_runs(page.fig, x + 0.1 / WIDE, line, [(value, False)], 12, "semibold", INK)
    if x > RIGHT / WIDE:
        print(f"[dataset] the access line runs {x * WIDE - RIGHT:.2f} in past the margin")

    # the three tables, joined on the arXiv id
    ax.plot([LEFT, RIGHT], [5.95, 5.95], color=OUTLINE, lw=1.0)
    runs: list[tuple[str, bool | str]] = [
        ("What's released:", INK),
        ("three tables joined by arxiv_id", MUTED),
    ]
    write_runs(page.fig, *page.at(LEFT, 6.45), runs, 16, "bold")
    tables = [("citations", released, LEAD), ("papers", total, PURPLE), ("topics", total, GREEN)]
    sizes = [card_size(page, COLUMNS[name]) for name, _, _ in tables]
    gap = (RIGHT - LEFT - sum(w for _, w in sizes)) / 2
    x, edges, keys = LEFT, [], []
    for (name, count, color), (gutter, width) in zip(tables, sizes, strict=True):
        keys.append(card(page, x, 6.8, width, name, count, COLUMNS[name], color, gutter))
        edges.append((x, x + width))
        x += width + gap
    for column in ("source_id", "target_id"):
        join(ax, (edges[0][1], keys[0][column]), (edges[1][0], keys[1]["arxiv_id"]))
    join(ax, (edges[2][0], keys[2]["arxiv_id"]), (edges[1][1], keys[1]["arxiv_id"]))
    for (low, high), text in (
        ((edges[0][1], edges[1][0]), "n : 1"),
        ((edges[1][1], edges[2][0]), "1 : 1"),
    ):
        ax.text(
            (low + high) / 2,
            keys[1]["arxiv_id"] - 0.14,
            text,
            fontsize=9.5,
            color=MUTED,
            ha="center",
        )

    notes = [
        f"Every paper in arXiv's metadata snapshot up to {latest} that the pipeline fetched and"
        f" embedded, {total:,} in all, embedded with nomic-embed-text-v2-moe.",
        f"{total:,} of the {snapshot:,} papers in that snapshot. The other"
        f" {snapshot - total:,} are still in the pipeline's queue.",
        f"Citations whose cited paper is also in the release, {released:,} of the"
        f" {extracted:,} extracted from the full text. The citing sentence stays out, since it is"
        " the citing paper's own text.",
        "A three-level tree of 16 fields, 256 subfields and 4,096 topics, clustered from the"
        " embeddings and named by Gemma 4, with every released paper placed in it.",
        f"Rebuilt from arXiv's weekly metadata snapshot every two weeks, by the open pipeline at"
        f" {REPO}.",
        "Every stage, from fetching and embedding to clustering and labeling, runs on one"
        " machine with one RTX 3090.",
        "Matched from the reference entry by the first that works: an arXiv link, an arXiv id in"
        " its text, a DOI, a journal reference, then its title, exact or fuzzy.",
        "Labeled by GraphIV's citation labeler, a DistilBERT student of Gemma 4 26B that agrees"
        " with its teacher at 0.815 macro F1.",
        "Scored by GraphIV's survey labeler, a DistilBERT student of Gemma 4 26B, at 0.920"
        " average precision on held-out papers. A review scores 0.5 or more.",
    ]
    page.save(out, 11.8, notes)


FIRST_YEAR = 1991


def per_year(axis: Axes, counts: dict[int, int], color: str, inner: dict[int, int]) -> None:
    """
    A count per year as bars, with a share of each year drawn darker at the bar's foot

    Args:
        axis: The panel.
        counts: Year to count.
        color: The bars' color.
        inner: Year to the share drawn darker, or empty for plain bars in the full color.
    """
    xs = np.array(sorted(y for y in counts if y >= FIRST_YEAR))
    ys = np.array([counts[x] for x in xs], dtype=float)
    axis.bar(xs, ys, width=0.74, color=tint(color, 0.38) if inner else color, zorder=3)
    if inner:
        axis.bar(xs, [inner.get(int(x), 0) for x in xs], width=0.74, color=color, zorder=3)
    axis.grid(axis="y")
    axis.grid(axis="x", visible=False)
    axis.set_xlim(xs[0] - 0.8, xs[-1] + 0.8)
    axis.set_xticks(range(1995, int(xs[-1]) + 1, 5))
    peak = int(np.argmax(ys))
    axis.annotate(
        short(ys[peak]),
        (float(xs[peak]), float(ys[peak])),
        xytext=(0, 5),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=11,
        color=INK,
        fontweight="semibold",
    )
    step = 10 ** int(np.log10(ys.max()))
    step = step * 5 if ys.max() / step > 5 else step / 2 if ys.max() / step < 2 else step
    ticks = np.arange(0, ys.max() * 1.2, step)
    axis.set_yticks(ticks, ["0"] + [tick(t) for t in ticks[1:]])
    axis.set_ylim(0, ys.max() * 1.2)
    axis.tick_params(axis="y", labelcolor=MUTED, labelsize=11, pad=6)
    axis.tick_params(axis="x", labelsize=11)


def discussed(page: Page, x: float, top: float, width: float, rows: list[list[Any]]) -> None:
    """
    The ten papers most discussed, each a title over a bar split by how it is discussed

    Args:
        page: The page.
        x: Left edge.
        top: Top edge.
        width: Width.
        rows: (target, intent, distinct citing papers, title, date) for the ten papers.
    """
    ax = page.ax
    papers: dict[str, dict[str, Any]] = {}
    for target, intent, n, title, date in rows:
        entry = papers.setdefault(target, {"title": " ".join(str(title).split()), "year": date[:4]})
        entry[intent] = int(n)
    order = sorted(papers.values(), key=lambda e: -sum(e.get(s, 0) for s in STANCES))
    biggest = max(sum(e.get(s, 0) for s in STANCES) for e in order)
    span = width - 0.7
    for index, entry in enumerate(order):
        y = top + index * 0.42
        title = page.fit(entry["title"], width - 0.6, 11)
        ax.text(x, y + 0.15, title, fontsize=11, va="baseline")
        ax.text(x + width, y + 0.15, entry["year"], fontsize=10.5, color=MUTED, ha="right")
        left = x
        for stance in STANCES:
            length = span * entry.get(stance, 0) / biggest
            ax.add_patch(
                Rectangle(
                    (left, y + 0.22),
                    length,
                    0.13,
                    facecolor=STANCE_COLORS[stance],
                    edgecolor=PANEL,
                    linewidth=1.2,
                    zorder=3,
                )
            )
            left += length
        total = sum(entry.get(s, 0) for s in STANCES)
        ax.text(left + 0.08, y + 0.285, f"{total:,}", fontsize=10.5, va="center")


def draw_papers_citations(data: dict[str, Any], out: Path) -> None:
    """
    dataset-papers-citations.png: papers and citations per year, the intents, the most discussed

    Args:
        data: The cached counts.
        out: Where the figure is written.
    """
    page = Page(13.3)
    ax = page.ax
    latest = str(data["papers"][0][1])
    counts: dict[str, int] = {}
    cite_years: dict[int, int] = {}
    for year, intent, n in data["cites"]:
        counts[intent] = counts.get(intent, 0) + int(n)
        cite_years[int(year)] = cite_years.get(int(year), 0) + int(n)
    paper_years = {int(y): int(n) for y, n in data["years"]}
    reviews = {int(y): int(n) for y, n in data["reviews"]}
    early = sum(n for y, n in paper_years.items() if y < FIRST_YEAR)

    page.title([[("Papers and Citations", False)]])

    page.panel_title(LEFT, 1.8, "Papers per year", 1)
    papers_axis = page.place(1.15, 2.15, 4.75, 3.0)
    per_year(papers_axis, paper_years, PURPLE, reviews)
    legend = papers_axis.legend(
        handles=[
            Patch(facecolor=tint(PURPLE, 0.38), label="papers"),
            Patch(facecolor=PURPLE, label=f"literature reviews, {sum(reviews.values()):,}"),
        ],
        loc="upper left",
        fontsize=11,
        handlelength=1.0,
        handleheight=0.9,
        borderaxespad=0.6,
    )
    page.marked.append((legend.get_texts()[1], 2))

    page.panel_title(6.65, 1.8, "Citations per year", 3)
    per_year(page.place(7.3, 2.15, 4.7, 3.0), cite_years, LEAD, {})

    page.panel_title(LEFT, 6.35, "Citation intent breakdown", 4)
    intents(ax, LEFT, 6.65, 5.4, counts, sorted(counts, key=lambda k: -counts[k]))

    page.panel_title(6.65, 6.35, "Most discussed papers", 5)
    key: list[tuple[str, bool | str]] = []
    for stance in STANCES:
        key += [("·", MUTED)] if key else []
        key.append((stance, STANCE_COLORS[stance]))
    page.key(RIGHT, 6.35, key)
    discussed(page, 6.65, 6.65, RIGHT - 6.65, data["stance"])

    notes = [
        f"By the date of the first version. {latest[:4]} runs to {latest}, and the {early}"
        f" papers dated before {FIRST_YEAR} are not drawn.",
        "Scored by GraphIV's survey labeler, a DistilBERT student of Gemma 4 26B, at 0.920"
        " average precision on held-out papers. A review scores 0.5 or more.",
        "By the citing paper's year, over citations whose two ends are both in the release.",
        "Labeled by GraphIV's citation labeler, a DistilBERT student of Gemma 4 26B that agrees"
        " with its teacher at 0.815 macro F1.",
        "Discussed means extended, compared with or critiqued. Counted as distinct citing papers,"
        " so a paper that both extends and critiques a work counts once in each.",
    ]
    page.save(out, 11.6, notes)


# the field and subfield the tree opens, and the color of each level down that path
LEVEL_COLORS = (GREEN, PURPLE, LEAD)
TREE_HIGH = 7.2


def tree_column(
    page: Page,
    x: float,
    top: float,
    width: float,
    rows: list[tuple[str, int]],
    level: int,
    opens: float | None,
    opened: str | None,
) -> None:
    """
    One level of the tree as a column of tiles, each shaded to its paper count

    The opened tile takes the next level's color and fans out to the column that lists its children

    Args:
        page: The page.
        x: Left edge.
        top: Top edge.
        width: Width.
        rows: (name, papers) per tile, the largest first.
        level: The tree level, 0 for fields, which picks the color.
        opens: The next column's left edge, or None for the last level.
        opened: The tile that fans out to the next column, None for the last level.
    """
    ax = page.ax
    slot = TREE_HIGH / len(rows)
    biggest = max(n for _, n in rows)
    pad = 0.035
    wrap = opens is None
    for index, (name, n) in enumerate(rows):
        picked = name == opened
        color = LEVEL_COLORS[level + 1] if picked else LEVEL_COLORS[level]
        y0, high = top + index * slot + pad, slot - 2 * pad
        for share, fill in (
            (1.0, 0.17 if picked else 0.07),
            (n / biggest, 0.5 if picked else 0.22),
        ):
            ax.add_patch(
                FancyBboxPatch(
                    (x, y0),
                    width * share,
                    high,
                    boxstyle="round,pad=0,rounding_size=0.06",
                    facecolor=tint(color, fill),
                    edgecolor=color if picked and share == 1.0 else "none",
                    linewidth=1.3,
                    zorder=2,
                )
            )
        center = top + (index + 0.5) * slot
        lines = page.wrapped(name, width - 0.6, 10) if wrap else [name]
        if len(lines) > 2:
            print(f"[dataset] {name} wraps onto {len(lines)} lines")
        for row, line in enumerate(lines):
            ax.text(
                x + 0.12,
                center + (row - (len(lines) - 1) / 2) * 0.158,
                line,
                va="center",
                fontsize=10 if wrap else 10.5,
                fontweight="semibold" if picked else "regular",
                zorder=4,
            )
        ax.text(
            x + width - 0.1,
            center,
            compact(n),
            va="center",
            ha="right",
            fontsize=10.5,
            color=INK if picked else MUTED,
            fontweight="semibold" if picked else "regular",
            zorder=4,
        )
        if picked and opens is not None:
            corners = [(x + width, y0), (opens, top + pad), (opens, top + TREE_HIGH - pad)]
            ax.add_patch(
                Polygon(
                    [*corners, (x + width, y0 + high)],
                    facecolor=tint(color, 0.14),
                    edgecolor="none",
                    zorder=1,
                )
            )


def draw_topics(data: dict[str, Any], out: Path) -> None:
    """
    dataset-topics.png: the tree from its 16 fields down to one subfield's 16 topics

    Args:
        data: The cached counts.
        out: Where the figure is written.
    """
    page = Page(10.45)
    page.title([[("Topic Tree", False)]])
    page.marked.append((page.fig.texts[-1], 1))
    names = {(int(a), None if b is None else int(b)): str(n) for a, b, n in data["upper"]}
    fields: Counter[int] = Counter()
    subfields: Counter[tuple[int, int]] = Counter()
    for a, b, _, _, n in data["leaves"]:
        fields[int(a)] += int(n)
        subfields[(int(a), int(b))] += int(n)
    field = max(fields, key=lambda a: fields[a])
    sub = max((b for a, b in subfields if a == field), key=lambda b: subfields[(field, b)])
    chosen = (names[(field, None)], names[(field, sub)], None)
    levels = [
        [(names[(a, None)], n) for a, n in fields.items()],
        [(names[(a, b)], n) for (a, b), n in subfields.items() if a == field],
        [(str(t), int(n)) for a, b, _, t, n in data["leaves"] if (a, b) == (field, sub)],
    ]
    tree_top, gap = 2.0, 0.32
    # a tile holds its name, a space and its count, and the topics take what is left
    fixed = [
        max(
            page.measure(name, 10.5, fontweight="semibold") + page.measure(compact(n), 10.5)
            for name, n in rows
        )
        + 0.45
        for rows in levels[:2]
    ]
    widths = (*fixed, RIGHT - LEFT - sum(fixed) - 2 * gap)
    lefts = (LEFT, LEFT + widths[0] + gap, LEFT + widths[0] + widths[1] + 2 * gap)
    heads = ("16 fields", "16 subfields in each field", "16 topics in each subfield")
    for index, rows in enumerate(levels):
        rows.sort(key=lambda r: -r[1])
        last = index == len(levels) - 1
        tree_column(
            page,
            lefts[index],
            tree_top,
            widths[index],
            rows,
            index,
            None if last else lefts[index + 1],
            chosen[index],
        )
        page.ax.text(
            lefts[index],
            tree_top - 0.22,
            heads[index],
            fontsize=12,
            fontweight="semibold",
            color=LEVEL_COLORS[index],
            va="baseline",
        )
    notes = [
        "Clustered from the paper embeddings and named by Gemma 4, with every released paper"
        " placed in one topic. Each count is papers.",
    ]
    page.save(out, tree_top + TREE_HIGH + 0.6, notes)


def size(folder: Path) -> str:
    """
    What downloading one table costs, as the card's table states it

    Args:
        folder: The table's directory.

    Returns:
        The size in GB from one GB up, in MB below that.
    """
    total = sum(p.stat().st_size for p in folder.glob("*.parquet"))
    return f"{total / 1e9:.1f} GB" if total >= 1e9 else f"{total / 1e6:.0f} MB"


def generate(release: Path, facts: dict[str, Any], out: Path) -> dict[str, str]:
    """
    Draws the three figures into the card's directory and returns what its placeholders read

    Args:
        release: The export.
        facts: What each stage recorded.
        out: The card's directory under hf/.

    Returns:
        Each placeholder's text.
    """
    data = counts.load(release, facts["data"])
    apply_theme()
    draw_dataset(data, out / "dataset.png")
    draw_papers_citations(data, out / "dataset-papers-citations.png")
    draw_topics(data, out / "dataset-topics.png")
    rows = facts["data"]["rows"]
    tables = release / "hf" / "data"
    return {
        "tag": f"GraphIV-{release.name.removeprefix('graphiv-')}",
        "papers_rows": f"{rows['papers']:,}",
        "citations_rows": f"{rows['citations']:,}",
        "topics_rows": f"{rows['topics']:,}",
        "papers_size": size(tables / "papers"),
        "citations_size": size(tables / "citations"),
        "topics_size": size(tables / "topics"),
        "citations_kept": f"{rows['citations'] / 1e6:.1f}M",
        "citations_extracted": f"{int(data['extracted'][0][0]) / 1e6:.1f}M",
        "unparsable": f"{int(data['unparsable'][0][0]):,}",
    }
