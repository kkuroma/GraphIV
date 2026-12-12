"""
Counts an export's own Parquet for the cards, so every number describes the files beside it

What the release leaves out, such as the whole snapshot, comes from what its data stage recorded
Every count is read once per process, since three cards draw from the same ones
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

# a review is a paper the survey labeler scores this high, as the dashboard reads it
REVIEW = 0.5
STANCES = ("extends", "compares", "critiques")
NAMES = ["name_0", "name_1", "name_2"]
# rows a batch of citations is read in, so the 78M rows are never held whole
BATCH = 5_000_000


def table(release: Path, name: str, columns: list[str]) -> pa.Table:
    """
    Some columns of one released table

    Args:
        release: The export.
        name: papers, citations or topics.
        columns: The columns.

    Returns:
        The table.
    """
    return pq.read_table(release / "hf" / "data" / name, columns=columns)


@cache
def papers(release: Path) -> pa.Table:
    """
    Every released paper's id, year, date and review score

    Args:
        release: The export.

    Returns:
        The table.
    """
    found = table(release, "papers", ["arxiv_id", "date", "survey_probability"])
    return found.append_column(
        "year", pc.year(found["date"])  # pyright: ignore[reportAttributeAccessIssue]
    )


def rows(grouped: pa.Table, columns: list[str]) -> list[list[Any]]:
    """
    A table's rows as plain lists, in the column order given

    Args:
        grouped: The table.
        columns: Which columns, in order.

    Returns:
        One list per row.
    """
    return [list(r) for r in zip(*(grouped[c].to_pylist() for c in columns), strict=True)]


def cites(release: Path) -> pa.Table:
    """
    Labeled citations per citing year and intent, read in batches

    Args:
        release: The export.

    Returns:
        year, intent and n.
    """
    years = papers(release).select(["arxiv_id", "year"])
    parts = []
    source = ds.dataset(release / "hf" / "data" / "citations", format="parquet")
    labeled = pc.field("intent").is_valid()
    for batch in source.to_batches(
        columns=["source_id", "intent"], filter=labeled, batch_size=BATCH
    ):
        joined = pa.Table.from_batches([batch]).join(years, "source_id", "arxiv_id", "inner")
        parts.append(joined.group_by(["year", "intent"]).aggregate([("source_id", "count")]))
    summed = (
        pa.concat_tables(parts).group_by(["year", "intent"]).aggregate([("source_id_count", "sum")])
    )
    return summed.rename_columns(["year", "intent", "n"])


def stance(release: Path) -> list[list[Any]]:
    """
    The ten papers most argued with, each with its distinct citers per stance

    Args:
        release: The export.

    Returns:
        target, intent, n, title and date per row.
    """
    source = ds.dataset(release / "hf" / "data" / "citations", format="parquet")
    kept = source.to_table(
        columns=["target_id", "intent", "source_id"],
        filter=pc.field("intent").isin(list(STANCES)),
    )
    pairs = kept.group_by(["target_id", "intent", "source_id"]).aggregate([])
    counted = pairs.group_by(["target_id", "intent"]).aggregate([("source_id", "count")])
    totals = counted.group_by("target_id").aggregate([("source_id_count", "sum")])
    top = totals.sort_by([("source_id_count_sum", "descending")]).slice(0, 10)
    ids = top["target_id"].to_pylist()
    meta = ds.dataset(release / "hf" / "data" / "papers", format="parquet").to_table(
        columns=["arxiv_id", "title", "date"], filter=pc.field("arxiv_id").isin(ids)
    )
    named = {a: (t, d.isoformat()) for a, t, d in rows(meta, ["arxiv_id", "title", "date"])}
    chosen = counted.filter(pc.field("target_id").isin(ids))
    return [
        [target, intent, n, *named[target]]
        for target, intent, n in rows(chosen, ["target_id", "intent", "source_id_count"])
    ]


@cache
def corpus(release: Path, recorded: tuple[tuple[str, int], ...]) -> dict[str, Any]:
    """
    Every count the data, citation and survey cards draw, keyed as the figures read them

    Args:
        release: The export.
        recorded: The data stage's totals for what the release leaves out, as pairs.

    Returns:
        Each count's rows.
    """
    held = papers(release)
    totals = dict(recorded)
    by_year = held.group_by("year").aggregate([("arxiv_id", "count")]).sort_by("year")
    reviews = held.filter(pc.field("survey_probability") >= REVIEW)
    by_review = reviews.group_by("year").aggregate([("arxiv_id", "count")]).sort_by("year")
    topics = table(release, "topics", ["arxiv_id", "level_0", "level_1", "level_2"] + NAMES)
    leaves = topics.group_by(["level_0", "level_1", "level_2", "name_2"]).aggregate(
        [("arxiv_id", "count")]
    )
    fields = topics.group_by(["level_0", "name_0"]).aggregate([])
    subfields = topics.group_by(["level_0", "level_1", "name_1"]).aggregate([])
    scored = topics.select(["arxiv_id", "name_0"]).join(
        held.select(["arxiv_id", "survey_probability"]), "arxiv_id", join_type="inner"
    )
    flagged = pc.greater_equal(  # pyright: ignore[reportAttributeAccessIssue]
        scored["survey_probability"], REVIEW
    )
    scored = scored.append_column("review", pc.cast(flagged, pa.int64()))
    review_fields = scored.group_by("name_0").aggregate([("review", "sum"), ("arxiv_id", "count")])
    newest = pc.max(held["date"]).as_py()  # pyright: ignore[reportAttributeAccessIssue]
    return {
        "papers": [[held.num_rows, newest.isoformat()]],
        "snapshot": [[totals["snapshot"]]],
        "extracted": [[totals["extracted"]]],
        "unparsable": [[totals["unparsable"]]],
        "released": [
            [ds.dataset(release / "hf" / "data" / "citations", format="parquet").count_rows()]
        ],
        "years": rows(by_year, ["year", "arxiv_id_count"]),
        "reviews": rows(by_review, ["year", "arxiv_id_count"]),
        "cites": rows(cites(release), ["year", "intent", "n"]),
        "stance": stance(release),
        "leaves": rows(leaves, ["level_0", "level_1", "level_2", "name_2", "arxiv_id_count"]),
        "upper": [[a, None, n] for a, n in rows(fields, ["level_0", "name_0"])]
        + rows(subfields, ["level_0", "level_1", "name_1"]),
        "review_fields": rows(review_fields, ["name_0", "review_sum", "arxiv_id_count"]),
    }


def load(release: Path, recorded: dict[str, Any]) -> dict[str, Any]:
    """
    The counts for one export, computed on first use

    Args:
        release: The export.
        recorded: The data stage's recorded facts.

    Returns:
        Each count's rows.
    """
    keys = ("snapshot", "extracted", "unparsable")
    return corpus(release, tuple((k, int(recorded[k])) for k in keys))
