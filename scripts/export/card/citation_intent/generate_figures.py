"""
Draws the citation labeler card's two figures from its training scores and the export's intents

scores.json holds the student's scores on its test split and the ground truth, fixed until a retrain
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import counts
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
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
    intents,
)

SCORES = Path(__file__).resolve().parent / "scores.json"
# the order stage2_train_student.py trained with, since a checkpoint stores indices and not names
INTENTS = ("uses", "extends", "compares", "motivates", "background", "critiques")
# the order the figures read, most common first
SHOWN = ("background", "uses", "compares", "critiques", "extends", "motivates")
# accuracy on the ground truth and unparsed replies per generation, from the stage0 log
GENERATIONS = [(0.817, 0), (0.929, 0), (0.968, 0), (0.988, 0), (0.993, 2), (0.955, 31)]
KEPT = 4
# the kept prompt rerun on the ground truth, in INTENTS order, from logs/teacher_matrix.png
TEACHER_TRUTH = [
    [167, 0, 0, 0, 0, 0],
    [1, 166, 0, 0, 0, 0],
    [0, 0, 162, 0, 0, 5],
    [0, 0, 0, 148, 2, 0],
    [0, 0, 0, 0, 167, 0],
    [0, 0, 2, 0, 2, 163],
]
# citations a second stage1 labeled the whole database at, as the paper states it
SPEED = 1_762
SAMPLE = 10_000


def scores(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Precision, recall and F1 per intent from a confusion matrix with the truth on its rows

    Args:
        matrix: Counts, the true label by row and the predicted one by column.

    Returns:
        Precision, recall and F1, one value per intent.
    """
    hit = np.diag(matrix).astype(float)
    precision = hit / np.maximum(matrix.sum(axis=0), 1)
    recall = hit / np.maximum(matrix.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    return precision, recall, f1


def teacher_truth() -> np.ndarray:
    """
    The teacher against the ground truth, reordered from INTENTS to SHOWN

    Returns:
        The matrix, the true intent by row.
    """
    order = [INTENTS.index(name) for name in SHOWN]
    return np.array(TEACHER_TRUTH)[np.ix_(order, order)]


def agreement(axis: Axes, matrix: np.ndarray) -> None:
    """
    The student against the teacher as a confusion matrix, each row summing to one

    Args:
        axis: The panel.
        matrix: Counts, the teacher's intent by row.
    """
    rows = np.arange(len(SHOWN))
    shares = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    ramp = LinearSegmentedColormap.from_list("lead", [PANEL, LEAD])
    axis.pcolormesh(
        np.arange(len(SHOWN) + 1) - 0.5,
        np.arange(len(SHOWN) + 1) - 0.5,
        shares,
        cmap=ramp,
        vmin=0,
        vmax=1,
        edgecolors=PANEL,
        linewidth=2,
    )
    for i in range(len(SHOWN)):
        for j in range(len(SHOWN)):
            if shares[i, j] >= 0.005:
                axis.text(
                    j,
                    i,
                    f"{shares[i, j]:.0%}",
                    ha="center",
                    va="center",
                    fontsize=11,
                    color="white" if shares[i, j] > 0.5 else INK,
                )
    axis.set_xticks(rows, list(SHOWN), rotation=35, ha="right", rotation_mode="anchor")
    axis.set_yticks(rows, list(SHOWN))
    for y, n in zip(rows, matrix.sum(axis=1), strict=True):
        axis.annotate(
            f"n = {n}",
            (0, float(y)),
            xycoords=axis.get_yaxis_transform(),
            xytext=(-10, -15),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=10,
            color=MUTED,
        )
    axis.set_xlim(-0.5, len(SHOWN) - 0.5)
    axis.set_ylim(len(SHOWN) - 0.5, -0.5)
    axis.grid(False)
    axis.tick_params(axis="both", length=0)
    axis.tick_params(axis="x", labelsize=11.5)
    axis.set_xlabel("Student's intent")


def performance(axis: Axes, student: np.ndarray, teacher: np.ndarray) -> None:
    """
    F1 per intent against human labels, the student beside its teacher, on the matrix's rows

    Args:
        axis: The panel.
        student: The student's counts on the ground truth, the true intent by row.
        teacher: The teacher's counts on the ground truth, in the same order.
    """
    rows = np.arange(len(SHOWN))
    handles = []
    for name, matrix, color, marker, offset in (
        ("teacher", teacher, PURPLE, "s", -0.16),
        ("student", student, LEAD, "o", 0.16),
    ):
        f1 = scores(matrix)[2]
        axis.plot(f1, rows + offset, marker, color=color, markersize=9, zorder=3)
        for y, value in zip(rows, f1, strict=True):
            axis.annotate(
                f"{value:.3f}",
                (float(value), float(y + offset)),
                xytext=(9, 0),
                textcoords="offset points",
                va="center",
                fontsize=11,
                color=color,
                fontweight="medium",
            )
        handles.append(
            Line2D(
                [],
                [],
                marker=marker,
                color=color,
                linestyle="none",
                markersize=9,
                label=f"{name}, macro F1 {f1.mean():.3f}",
            )
        )
    axis.legend(handles=handles, loc="upper left", fontsize=11, borderaxespad=0.5)
    axis.set_xlim(0.88, 1.035)
    axis.set_xticks([0.9, 0.95, 1.0], ["0.90", "0.95", "1.00"])
    axis.set_yticks(rows, [""] * len(SHOWN))
    axis.set_ylim(len(SHOWN) - 0.5, -0.5)
    axis.grid(axis="y", visible=False)
    axis.set_xlabel("F1 against human labels")


def draw_labeler(data: dict[str, Any], release: dict[str, Any], out: Path) -> None:
    """
    citation-labeler.png: what it labeled across arXiv, its agreement and its performance

    Args:
        data: The cached scores.
        release: The dataset figures' cached counts.
        out: Where the figure is written.
    """
    page = Page(13.05)
    counts: dict[str, int] = {}
    for _, intent, n in release["cites"]:
        counts[intent] = counts.get(intent, 0) + int(n)
    total = sum(counts.values())
    matrix = np.array(data["confusion"])
    macro = float(scores(matrix)[2].mean())

    page.title(
        [
            [("GraphIV's Citation Labeler:", True)],
            [("DistilBERT for Citation Intent Labeling", False)],
        ]
    )

    page.panel_title(LEFT, 2.35, "Citation intents across arXiv", 1)
    page.key(RIGHT, 2.35, [(f"{total / 1e6:.1f}M citations at {SPEED:,} a second", MUTED)])
    order = sorted(counts, key=lambda k: -counts[k])
    intents(page.ax, LEFT, 2.65, 5.5, counts, order[:3])
    intents(page.ax, 6.65, 2.65, RIGHT - 6.65, counts, order[3:])

    page.panel_title(LEFT, 5.45, "Agreement with the teacher", 2)
    page.key(6.2, 5.45, [(f"macro F1 {macro:.3f}", LEAD)])
    agreement(page.place(1.85, 5.8, 4.35, 4.35), matrix)
    page.panel_title(6.95, 5.45, "Student performance", 3)
    performance(page.place(6.95, 5.8, RIGHT - 6.95, 4.35), np.array(data["truth"]), teacher_truth())

    notes = [
        f"The {total:,} citations in GraphIV's release, each labeled from its sentence and"
        f" section heading, at {SPEED:,} a second end to end on one RTX 3090.",
        f"The {matrix.sum():,} held-out citations of the teacher's labels, at accuracy"
        f" {np.trace(matrix) / matrix.sum():.3f}. Rows are the teacher's intent, and each sums"
        " to 100%.",
        f"The {data['reference']:,} human-labeled citations of the ground truth, which the"
        " teacher's prompt was evolved on and the student never trained on.",
    ]
    page.save(out, 11.75, notes)


def curve(
    page: Page, x: float, top: float, width: float, high: float, points: list[float], kept: int
) -> Axes:
    """
    A small line of one score per round, with the first and the kept round labeled

    Args:
        page: The page.
        x: Left edge of the plot.
        top: Top edge of the plot.
        width: Width.
        high: Height.
        points: The score per round.
        kept: Which round was kept.

    Returns:
        The panel.
    """
    axis = page.place(x, top, width, high)
    rounds = np.arange(len(points))
    axis.plot(rounds, points, color=MUTED, linewidth=1.4, zorder=2)
    axis.plot(rounds, points, "o", color=PURPLE, markersize=5, zorder=3)
    axis.plot([kept], [points[kept]], "o", color=LEAD, markersize=8, zorder=4)
    # the first round sits low on a rising line, so its label goes to its right
    for index, text, color, offset, ha, va in (
        (0, f"{points[0]:.3f}", MUTED, (7, 0), "left", "center"),
        (kept, f"{points[kept]:.3f}", LEAD, (0, 7), "center", "bottom"),
    ):
        axis.annotate(
            text,
            (float(index), float(points[index])),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=10.5,
            color=color,
            fontweight="semibold",
        )
    low = min(points)
    axis.set_ylim(low - (1 - low) * 0.15, 1.0 + (1 - low) * 0.25)
    axis.set_xlim(-0.6, len(points) - 0.4)
    axis.set_xticks(rounds[:: 1 if len(points) < 8 else 2])
    axis.grid(axis="y")
    axis.grid(axis="x", visible=False)
    axis.tick_params(axis="both", labelsize=10)
    axis.tick_params(axis="y", labelcolor=MUTED, pad=4)
    return axis


def draw_pipeline(data: dict[str, Any], labeled: int, out: Path) -> None:
    """
    citation-labeling-pipeline.png: the teacher's prompt evolved and applied, then the student

    Args:
        data: The cached scores.
        labeled: How many citations the release carries.
        out: Where the figure is written.
    """
    page = Page(12.95)
    ax = page.ax
    sizes = data["sizes"]
    total = sum(sizes.values())
    gens = [a for a, _ in GENERATIONS]
    epochs = [f for _, _, f in data["curve"]]
    best = int(np.argmax(epochs))
    matrix = np.array(data["confusion"])
    truth = np.array(data["truth"])

    page.title([[("GraphIV's Citation Labeling Pipeline", False)]])
    page.kinds(["data", "model"])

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

    # A, the label, critique and redraft loop over the ground truth
    page.stage(0.8, 2.65, "A", "Automatic prompt engineering", 1)
    row1, row2, high = 3.0, 4.55, 0.95
    truth_box = page.box(
        0.8, row1, 2.05, high, "Ground truth", "985 human-labeled\ncitations", "data", 2
    )
    labeler = page.box(3.3, row1, 1.9, high, "Labeler", "labels all of them,\n25 a call", "model")
    judge = page.box(5.65, row1, 1.85, high, "Judge", "diagnoses\nthe mistakes", "model")
    drafter = page.box(5.65, row2, 1.85, high, "Drafter", "rewrites\nthe prompt", "model")
    prompt = page.box(3.3, row2, 1.9, high, "Prompt", "one per\ngeneration", "data")
    middle1, middle2 = row1 + high / 2, row2 + high / 2
    page.arrow((truth_box[1], middle1), (labeler[0], middle1))
    page.arrow((labeler[1], middle1), (judge[0], middle1))
    page.arrow(((judge[0] + judge[1]) / 2, judge[3]), ((drafter[0] + drafter[1]) / 2, drafter[2]))
    page.arrow((drafter[0], middle2), (prompt[1], middle2))
    page.arrow(
        ((prompt[0] + prompt[1]) / 2, prompt[2]), ((labeler[0] + labeler[1]) / 2, labeler[3])
    )
    chart = ax.text(0.8, row2 + 0.05, "Accuracy per generation", fontsize=11, color=MUTED)
    page.marked.append((chart, 3))
    curve(page, 1.25, row2 + 0.3, 1.6, 1.15, gens, KEPT)
    page.result(
        4.35, 6.0, f"{len(gens)} generations, generation {KEPT} kept", "label, critique, redraft"
    )

    ax.plot([7.85, 7.85], [2.35, 6.2], color=OUTLINE, lw=1.0)

    # B, the kept prompt applied to a sample of real citations
    page.stage(8.15, 2.65, "B", "Teacher labeling", 4)
    kept = page.box(8.15, row1, 1.65, high, "Prompt", f"generation {KEPT}", "data")
    sample = page.box(
        10.05, row1, 1.65, high, f"{SAMPLE:,}", "citations from\nthe database", "data"
    )
    teacher = page.box(8.9, row2, 2.05, high, "Gemma 4 26B", "25 citations a call", "model")
    page.arrow(((kept[0] + kept[1]) / 2, kept[3]), (teacher[0] + 0.45, teacher[2]))
    page.arrow(((sample[0] + sample[1]) / 2, sample[3]), (teacher[1] - 0.45, teacher[2]))
    page.result(9.925, 6.0, f"{total:,} of {SAMPLE:,} labeled", f"{SAMPLE - total} failed to parse")

    # C, the student trained on those labels, then run over every citation
    page.stage(0.8, 7.95, "C", "Distillation", 5)
    row3 = 8.3
    labels = page.box(
        0.8,
        row3,
        2.35,
        1.0,
        "Teacher labels",
        f"{sizes['train']:,} train, {sizes['val']:,}\nvalidation, {sizes['test']:,} test",
        "data",
    )
    student = page.box(
        3.6, row3, 2.35, 1.0, "DistilBERT", "section and sentence,\n256 tokens", "model"
    )
    ax.text(6.85, row3 - 0.12, "Validation macro F1 per epoch", fontsize=11, color=MUTED)
    curve(page, 6.85, row3 + 0.05, 2.25, 0.95, epochs, best)
    output = page.box(
        9.6, row3, 2.1, 1.0, f"{labeled / 1e6:.1f}M citations", "in GraphIV,\neach labeled", "data"
    )
    middle3 = row3 + 0.5
    page.arrow((labels[1], middle3), (student[0], middle3))
    page.arrow((student[1], middle3), (6.4, middle3))
    page.arrow((9.15, middle3), (output[0], middle3))
    page.result(
        3.375,
        9.85,
        f"macro F1 {float(scores(matrix)[2].mean()):.3f} against the teacher",
        f"{float(scores(truth)[2].mean()):.3f} against the ground truth",
    )
    page.result(7.975, 9.85, f"epoch {best} of {len(epochs)} kept", "by validation macro F1")
    page.result(10.65, 9.85, f"{SPEED:,} citations a second", "on one RTX 3090", 6)

    notes = [
        "The labeler, the judge and the drafter are one Gemma 4 26B at temperature 0, with"
        " reasoning off. The judge reads up to 60 mistakes along with the labeler's reasons.",
        f"{data['reference']:,} citations labeled by hand, 167 per intent and 150 for motivates.",
        f"Scored on the ground truth. Generation {KEPT} is kept, and scored"
        f" {np.trace(teacher_truth()) / teacher_truth().sum():.3f} when rerun.",
        f"{SAMPLE:,} resolved citations drawn at random from the database, with the citation marker"
        " replaced by [CITE]. A citation left unanswered is dropped rather than counted as"
        " background.",
        "Rare intents are oversampled at inverse frequency to the power 0.6, and the epoch with the"
        " best validation macro F1 is kept.",
        "Measured end to end on one RTX 3090 over every resolved citation in the database,"
        " writing to the database included.",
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
    labeled = sum(int(n) for _, _, n in release_counts["cites"])
    apply_theme()
    draw_labeler(data, release_counts, out / "citation-labeler.png")
    draw_pipeline(data, labeled, out / "citation-labeling-pipeline.png")
    return {
        "citations_millions": f"{labeled / 1e6:.0f}",
        "citations_labeled": f"{labeled / 1e6:.1f}M",
        "label_hours": f"{labeled / SPEED / 3600:.0f}",
    }
