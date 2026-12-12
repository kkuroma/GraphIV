"""
Draws the survey labeler card's two figures from its held-out scores and the export's reviews

scores.json holds the held-out scores and the outside services' types, fixed until a retrain
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import counts
import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import FancyBboxPatch
from style import (
    INK,
    LEAD,
    LEFT,
    MUTED,
    OUTLINE,
    PANEL,
    PURPLE,
    RIGHT,
    Page,
    apply_theme,
)

SCORES = Path(__file__).resolve().parent / "scores.json"
# the threshold the database's own counts and the manager's dashboard use
THRESHOLD = 0.5
GRID = np.linspace(0.0, 1.0, 201)
# how many of Gemma 4, Qwen 3.6 and GLM 4.7 called each of 376 papers a review
AGREEMENT = {0: 179, 1: 9, 2: 21, 3: 167}
# papers scored and seconds taken by stage4 on a delta, from the manager's measured rates
RATE = (48_895, 229)
SPEED = round(RATE[0] / RATE[1])

# the filters compared, as (name, the key their scores sit under)
FILTERS = (
    ("survey labeler", "model"),
    ("Semantic Scholar", "Semantic Scholar"),
    ("title filter", "title"),
    ("OpenAlex", "OpenAlex"),
)


def fields(page: Page, x: float, top: float, width: float, rows: list[Any], biggest: int) -> None:
    """
    Fields as rows, each its name, a bar of its reviews, and their share of the field's papers

    Args:
        page: The page.
        x: Left edge.
        top: Top edge.
        width: Width.
        rows: (field, reviews, papers) per field.
        biggest: The most reviews any field has, which every bar is scaled to.
    """
    gutter = max(page.measure(name, 11) for name, _, _ in rows) + 0.2
    span = width - gutter - 1.35
    for index, (name, reviews, papers) in enumerate(rows):
        y = top + index * 0.42
        page.ax.text(x, y + 0.2, name, fontsize=11, va="center")
        length = span * reviews / biggest
        page.ax.add_patch(
            FancyBboxPatch(
                (x + gutter, y + 0.11),
                length,
                0.18,
                boxstyle="round,pad=0,rounding_size=0.03",
                facecolor=PURPLE,
                edgecolor="none",
                zorder=3,
            )
        )
        page.ax.text(
            x + gutter + length + 0.08,
            y + 0.2,
            f"{reviews / 1e3:.1f}k  ·  {reviews / papers:.1%}",
            fontsize=10.5,
            va="center",
        )


def agreement(axis: Axes, data: dict[str, Any]) -> None:
    """
    Precision against recall on the held-out papers weighted to the corpus, with its band

    Args:
        axis: The panel.
        data: The cached scores.
    """
    mid, sd = np.array(data["curve"]), np.array(data["sd"])
    model = data["model"]
    axis.fill_between(GRID, mid - sd, np.minimum(mid + sd, 1.0), color=LEAD, alpha=0.18, lw=0)
    axis.plot(GRID, mid, color=LEAD, linewidth=2.2, zorder=3)
    axis.plot(model["recall"], model["precision"], "o", color=LEAD, markersize=9, zorder=4)
    axis.annotate(
        f"threshold {THRESHOLD}",
        (model["recall"], model["precision"]),
        xytext=(-10, -4),
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=11,
        color=LEAD,
        fontweight="semibold",
    )
    axis.set_xlim(0, 1.0)
    axis.set_ylim(0, 1.03)
    axis.set_xticks(np.arange(0, 1.01, 0.2))
    axis.set_yticks(np.arange(0, 1.01, 0.2))
    axis.tick_params(axis="y", labelcolor=MUTED, labelsize=11)
    axis.grid(axis="both")
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")


def filters(axis: Axes, data: dict[str, Any]) -> None:
    """
    Recall and precision of the labeler beside the title filter and two scholarly indexes

    Args:
        axis: The panel.
        data: The cached scores.
    """
    rows = np.arange(len(FILTERS))
    scores = [data[key] if key in data else data["sources"][key] for _, key in FILTERS]
    for metric, color, marker, offset in (
        ("recall", LEAD, "o", -0.16),
        ("precision", PURPLE, "s", 0.16),
    ):
        for y, entry in zip(rows, scores, strict=True):
            value = float(entry[metric])
            axis.plot(value, y + offset, marker, color=color, markersize=9, zorder=3)
            right = value < 0.8
            axis.annotate(
                f"{value:.3f}",
                (value, float(y + offset)),
                xytext=(9 if right else -9, 0),
                textcoords="offset points",
                ha="left" if right else "right",
                va="center",
                fontsize=11,
                color=color,
                fontweight="medium",
            )
    axis.set_yticks(rows, [name for name, _ in FILTERS])
    axis.set_ylim(len(FILTERS) - 0.45, -0.55)
    axis.set_xlim(-0.04, 1.06)
    axis.set_xticks(np.arange(0, 1.01, 0.2))
    axis.set_xlabel("Share, weighted to the corpus")


def draw_labeler(data: dict[str, Any], release: dict[str, Any], out: Path) -> None:
    """
    The reviews it found across arXiv, its agreement with the teacher, and the other filters

    Args:
        data: The cached scores.
        release: The dataset figures' cached counts.
        out: Where the figure is written.
    """
    page = Page(13.65)
    rows = sorted(release["review_fields"], key=lambda r: -int(r[1]))
    total = int(release["papers"][0][0])
    reviews = sum(int(r[1]) for r in rows)
    biggest = int(rows[0][1])

    page.title(
        [
            [("GraphIV's Survey Labeler:", True)],
            [("DistilBERT for Literature Review Detection", False)],
        ]
    )

    page.panel_title(LEFT, 2.35, "Literature reviews across arXiv", 1)
    page.key(RIGHT, 2.35, [(f"{total / 1e6:.2f}M papers at {SPEED} a second", MUTED)])
    half = len(rows) // 2
    fields(page, LEFT, 2.6, 5.5, rows[:half], biggest)
    fields(page, 6.65, 2.6, RIGHT - 6.65, rows[half:], biggest)

    top = 2.6 + half * 0.42 + 0.9
    page.panel_title(LEFT, top, "Agreement with the teacher", 2)
    page.key(6.0, top, [(f"average precision {data['areas']['weighted']:.3f}", LEAD)])
    agreement(page.place(1.35, top + 0.35, 4.65, 4.0), data)
    page.panel_title(6.65, top, "Comparison with existing filters", 3)
    page.key(RIGHT, top, [("recall", LEAD), ("·", MUTED), ("precision", PURPLE)])
    filters(page.place(8.3, top + 0.35, RIGHT - 8.3, 4.0), data)

    sources = data["sources"]
    notes = [
        f"The {reviews:,} papers in GraphIV's release scoring {THRESHOLD} or more, by the field of"
        " the topic tree they sit in. Each share is of that field's papers.",
        f"Precision against recall on the {data['held']:,} held-out papers, against the teacher's"
        " labels, each weighted by how many real papers its pile stands for. The band is one sd"
        f" over 1,000 resamples, and the dot is the {THRESHOLD} threshold.",
        "On the same weighted papers, against the teacher's labels. Semantic Scholar counts its"
        " Review publication type and OpenAlex its review work type, both fetched on"
        f" {sources['fetched']}, and a paper either leaves untyped counts as not flagged.",
    ]
    page.save(out, top + 5.45, notes)


# the held-out average precision three ways, as (label, the key under areas)
AREAS = (
    ("as drawn", "sampled"),
    ("weighted", "weighted"),
    ("at 100 to 1", "stress"),
)


def areas(page: Page, x: float, top: float, width: float, data: dict[str, Any]) -> None:
    """
    The held-out average precision as drawn, weighted to the corpus, and resampled at 100 to 1

    Args:
        page: The page.
        x: Left edge of the labels.
        top: Top edge.
        width: Width, labels included.
        data: The cached scores.
    """
    gutter = max(page.measure(name, 11) for name, _ in AREAS) + 0.15
    span = width - gutter - 0.55
    for index, (name, key) in enumerate(AREAS):
        y = top + index * 0.34
        value = float(data["areas"][key])
        page.ax.text(x, y + 0.13, name, fontsize=11, color=MUTED, va="center")
        page.ax.add_patch(
            FancyBboxPatch(
                (x + gutter, y + 0.04),
                span * value,
                0.18,
                boxstyle="round,pad=0,rounding_size=0.03",
                facecolor=LEAD if key == "weighted" else PURPLE,
                edgecolor="none",
                zorder=3,
            )
        )
        page.ax.text(
            x + gutter + span * value + 0.07,
            y + 0.13,
            f"{value:.3f}",
            fontsize=10.5,
            va="center",
            color=LEAD if key == "weighted" else INK,
        )


def draw_pipeline(data: dict[str, Any], total: int, reviews: int, out: Path) -> None:
    """
    The piles drawn and labeled by the teacher, then the student trained on them

    Args:
        data: The cached scores.
        total: How many papers the release carries.
        reviews: How many of them score as a review.
        out: Where the figure is written.
    """
    page = Page(12.95)
    ax = page.ax
    word, plain = data["piles"]["word"], data["piles"]["plain"]
    drawn = word[0] + plain[0]
    answered = sum(AGREEMENT.values())
    unanimous = (AGREEMENT[0] + AGREEMENT[3]) / answered

    page.title([[("GraphIV's Survey Labeling Pipeline", False)]])
    page.kinds(["data", "step", "model"])

    for top, bottom, name in (
        (1.5, 6.5, "Teacher: Gemma 4 26B"),
        (6.85, 10.35, "Student: DistilBERT"),
    ):
        ax.add_patch(
            FancyBboxPatch(
                (LEFT, top),
                RIGHT - LEFT,
                bottom - top,
                boxstyle="round,pad=0,rounding_size=0.12",
                facecolor=PANEL,
                edgecolor=OUTLINE,
                linewidth=1.0,
                zorder=1,
            )
        )
        ax.text(LEFT + 0.3, top + 0.5, name, fontsize=16, fontweight="bold", va="baseline")

    # A, two equal piles drawn by whether the title carries a review word
    page.stage(0.8, 2.65, "A", "Two piles", 1)
    row1, row2, high = 3.0, 4.55, 0.95
    snapshot = page.box(
        0.8, row1, 1.9, high, "arXiv snapshot", f"{(word[2] + plain[2]) / 1e6:.2f}M papers", "data"
    )
    regex = page.box(3.1, row1, 1.75, high, "Title regex", "11 review\nphrases", "step", 2)
    review = page.box(5.3, row1, 2.2, high, "Review titles", f"{word[0]:,} of\n{word[2]:,}", "data")
    other = page.box(5.3, row2, 2.2, high, "Other titles", f"{plain[0]:,} of\n{plain[2]:,}", "data")
    middle1, middle2 = row1 + high / 2, row2 + high / 2
    page.arrow((snapshot[1], middle1), (regex[0], middle1))
    page.arrow((regex[1], middle1), (review[0], middle1))
    page.arrow(((regex[0] + regex[1]) / 2, regex[3]), (other[0], middle2), bend=0.3)
    page.result(
        4.15, 6.0, f"{drawn:,} papers in two equal piles", "from populations 58 times apart"
    )

    ax.plot([7.85, 7.85], [2.35, 6.2], color=OUTLINE, lw=1.0)

    # B, the teacher's one question, and two other families asking it again
    page.stage(8.15, 2.65, "B", "Teacher labeling", 3)
    teacher = page.box(
        8.15, row1, 1.75, high, "Gemma 4 26B", "is it a literature\nreview?", "model"
    )
    check = page.box(10.1, row1, 1.6, high, "Qwen, GLM", "relabel 400", "model", 4)
    labels = page.box(
        8.85,
        row2,
        2.2,
        high,
        f"{drawn:,} labels",
        f"{word[1] / word[0]:.0%} and {plain[1] / plain[0]:.1%}\nreviews",
        "data",
    )
    page.arrow((review[1], middle1), (teacher[0], middle1))
    page.arrow((other[1], middle2 - 0.2), (teacher[0], middle1 + 0.3))
    page.arrow(((teacher[0] + teacher[1]) / 2, teacher[3]), (labels[0] + 0.45, labels[2]))
    page.arrow(((check[0] + check[1]) / 2, check[3]), (labels[1] - 0.45, labels[2]), dashed=True)
    page.result(
        9.925, 6.0, f"{unanimous:.0%} unanimous", f"on the {answered} papers all three answered"
    )

    # C, the student trained on those labels, then run over every paper
    page.stage(0.8, 7.95, "C", "Distillation", 5)
    row3 = 8.3
    split = page.box(
        0.8,
        row3,
        2.2,
        1.0,
        "Teacher labels",
        f"{data['trained']:,} train,\n{drawn - data['trained']:,} held out",
        "data",
    )
    student = page.box(
        3.45, row3, 2.3, 1.0, "DistilBERT", "title and abstract,\n256 tokens", "model"
    )
    ax.text(6.3, row3 - 0.12, "Held-out average precision", fontsize=11, color=MUTED)
    areas(page, 6.3, row3 + 0.05, 2.75, data)
    output = page.box(
        9.6, row3, 2.1, 1.0, f"{total / 1e6:.2f}M papers", "in GraphIV,\neach scored", "data"
    )
    middle3 = row3 + 0.5
    page.arrow((split[1], middle3), (student[0], middle3))
    page.arrow((student[1], middle3), (6.2, middle3))
    page.arrow((9.15, middle3), (output[0], middle3))
    page.result(3.275, 9.85, "2 epochs", "settings from an Optuna search")
    page.result(
        7.675, 9.85, f"{data['areas']['weighted']:.3f} average precision", "weighted to the corpus"
    )
    page.result(10.65, 9.85, f"{SPEED} papers a second", "on one RTX 3090", 6)

    notes = [
        f"Reviews are {reviews / total:.1%} of GraphIV, so a random sample holds too few to learn"
        " from. Every"
        " score weights a paper back by the size of the pile it was drawn from.",
        "survey, review, overview, tutorial, taxonom, state of the art, systematic, advances in,"
        " progress in, perspectives on and landscape, in any case.",
        "Gemma 4 26B reads the title and the abstract, cut at 2,500 characters, and answers"
        ' "Is this paper a literature review of a research area?" as a JSON boolean.',
        f"Qwen 3.6 35B and GLM 4.7 Flash relabeled 400 papers under the same prompt, and all three"
        f" answered {answered} of them.",
        "Cross-entropy with reviews weighted 2.89, and AdamW at learning rate 4.0e-5 with a linear"
        " warmup over 14.5% of the steps.",
        f"Measured end to end on one RTX 3090 over a {RATE[0]:,}-paper update, writing to the"
        " database included.",
    ]
    page.save(out, 10.95, notes)


def generate(release: Path, facts: dict[str, Any], out: Path) -> dict[str, str]:
    """
    Draws the two figures into the card's directory and returns what its placeholders read

    Args:
        release: The export.
        facts: What each stage recorded.
        out: The card's directory under hf/.

    Returns:
        Each placeholder's text.
    """
    data = json.loads(SCORES.read_text(encoding="utf-8"))
    release_counts = counts.load(release, facts["data"])
    total = int(release_counts["papers"][0][0])
    reviews = sum(int(n) for _, n, _ in release_counts["review_fields"])
    apply_theme()
    draw_labeler(data, release_counts, out / "survey-labeler.png")
    draw_pipeline(data, total, reviews, out / "survey-labeling-pipeline.png")
    return {
        "papers_millions": f"{total / 1e6:.2f}",
        "score_hours": f"{total / SPEED / 3600:.0f}",
    }
