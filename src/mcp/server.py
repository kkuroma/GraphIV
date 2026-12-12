"""
The six tools and both transports, holding the database, the graph and the model for the process

The docstrings here are what the calling model reads, so they say what a tool is for and when
Every call passes the session_id start_session issued and is logged into that run
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal

import anyio
import uvicorn
from anyio import to_thread
from mcp.server.fastmcp import Context as Request
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

from src.core.config import load_config
from src.core.embed import HOLDS
from src.mcp import (
    admin,
    categories,
    citations,
    graph,
    lineages,
    read,
    recall,
    relay,
    runs,
    search,
)
from src.mcp.context import PUBLIC, Context, config_path, load
from src.mcp.dashboard import mount
from src.mcp.papers import Filter, read_records
from src.report.check import (
    ARXIV,
    EFFORTS,
    Held,
    blocks_of,
    check,
    cites_of,
    contract,
    fold,
    lined,
    name_of,
    place_tables,
    repair,
    summary,
)
from src.report.check import patch as patch_draft
from src.report.render import answer, relations_md, render

LOG = logging.getLogger(__name__)

mcp = FastMCP(
    "graphiv",
    instructions=(
        "Search and read about 3 million arXiv papers. For a single lookup, call any tool without "
        "a session_id. For a research report, call start_session, pass its session_id to every "
        "call, and follow the line each reply ends with. When save_report replies PASSED, your "
        "reply to the user is the answer under its line, copied as written."
    ),
)
DEEP = (
    " Deep effort: before save_report, this session needs a table from read_paper with a schema "
    "(a choice field for the strand of work and bool fields for kinds of evidence), a "
    "trace_lineages call whose citing sentences at least three findings cite, and a focused "
    "search checking each open area with one of its nearest hits read; the report places the "
    "table, its coverage, the citation graph and the open blocks."
)
# the calls each kind of question takes after start_session, which its reply names
PLANS = {
    "answer": (
        "read the papers that best answer it, four per read_paper call with one specific "
        "question each, follow a baseline or rival a read names with recall_paper, then "
        "save_report"
    ),
    "evolution": (
        "read the paper the question starts from if it names one, list_citations on it with "
        "direction cited_by and intents extends, critiques, compares, call trace_lineages with a "
        "short phrase for the field and that paper in past, read the papers on its chain and the "
        "ones argued with most, then save_report citing the citing sentences it returned"
    ),
    "methods": (
        "pick the papers doing the work, read them with read_paper and a schema (one choice "
        "field for the approach, bool fields for kinds of evidence, one float for a headline "
        "number), then save_report placing the table and its coverage"
    ),
    "open_areas": (
        "read the central papers asking what they leave unsolved, check each candidate with a "
        "focused search naming it and read its nearest hit, then save_report with an open block "
        "for each candidate no paper covers"
    ),
    "papers": (
        "search_papers with three or more wordings at limit 50, read four to six to confirm what "
        "they do, then save_report listing every relevant hit under further_reading"
    ),
    "person": (
        "search_papers with no query and the person in filter authors, group their papers, read "
        "the main ones, then save_report"
    ),
}


# an instance set read only writes nothing, so its runs live in memory alone
READONLY = os.environ.get("GRAPHIV_READONLY") == "1"
UNKNOWN = "Unknown session_id {session}. Call start_session for a new one."
ENDED = "Session {session} was ended. Call start_session for a new one."
# the fewest calls of each kind a session makes before save_report saves, by effort
MINIMUM = {
    "quick": {"search_papers": 4, "papers read": 6, "list_citations": 0, "trace_lineages": 1},
    "standard": {"search_papers": 8, "papers read": 12, "list_citations": 1, "trace_lineages": 1},
    "deep": {"search_papers": 16, "papers read": 24, "list_citations": 2, "trace_lineages": 1},
}
ALREADY = (
    "This report already passed and is saved, so nothing was changed. Your reply to the user is "
    "the answer under the line, copied as written, and no more tools are needed."
)
# what separates the notes for the caller from the answer it gives the user
ANSWER_LINE = "----- the answer for the user -----"
NO_SESSION = "save_report needs the session_id of the start_session whose calls the report cites."
# start_session's two searches of the question, and how far back the recent one reaches
OPENING = 30
RECENT_DAYS = 730
# the top of each opening search a deep report must have read
MUST_READ = 4


def root() -> Path | None:
    """
    Where runs are written, or None on a read-only instance

    Returns:
        The runs directory or None.
    """
    return None if READONLY or PUBLIC else load().runs


def attempt(
    run: runs.Run, body: Callable[[runs.Run, Context], str], request: Request | None
) -> tuple[str, bool]:
    """
    Runs one tool body while it holds the embedder, through the caller's answers on a public server

    A public call without answers runs on a fork of the run to gather its prompts and returns them,
    so the caller answers them and repeats the call with the answers in its request metadata.

    Args:
        run: The run the call belongs to.
        body: A callable taking the run and the context and returning the reply.
        request: The call of a tool that asks a model, or None for one that asks none.

    Returns:
        The reply, and whether it is a result rather than prompts left for the caller.
    """
    ctx = load()
    with HOLDS.held(ctx.embedder):
        if not PUBLIC or request is None:
            return body(run, ctx), True
        answers = relay.answers_in(request.request_context.meta)
        if not answers:
            model = relay.Relay({})
            _ = body(run.fork(), replace(ctx, model=model))
            if model.asked:
                return relay.request(model.asked), False
        return body(run, replace(ctx, model=relay.Relay(answers))), True


async def logged(
    session_id: str,
    tool: str,
    args: dict[str, Any],
    body: Callable[[runs.Run, Context], str],
    request: Request | None = None,
) -> str:
    """
    Runs one tool body off the event loop, recording it and counting what is left in a session

    A call without a session_id gets the same answer, unrecorded and with no markers.

    Args:
        session_id: The id start_session issued, or empty for a single call.
        tool: The tool name.
        args: What the caller passed.
        body: A callable taking the run and the context and returning the reply.
        request: The call of a tool that asks a model, whose metadata carries the caller's answers.

    Returns:
        The reply, or the prompts the caller has to answer.
    """
    LOG.info("call %s in %s", tool, session_id or "no session")
    if not session_id.strip():
        reply, _ = await to_thread.run_sync(
            attempt, runs.Run(session="", tracked=False), body, request
        )
        return reply
    found = runs.find(root(), session_id.strip())
    if found is None:
        return UNKNOWN.format(session=session_id)
    if found.ended:
        return ENDED.format(session=session_id)
    run = found
    began = time.time()
    reply, final = await to_thread.run_sync(attempt, run, body, request)
    if not final:
        return reply
    run.log(tool, args, reply, began)
    return reply + "\n\n" + left_line(run)


def left(run: runs.Run) -> dict[str, int]:
    """
    The calls of each kind a session still owes before save_report saves

    Args:
        run: The run.

    Returns:
        Count by kind, only the kinds still owed.
    """
    made = {
        tool: sum(1 for c in run.calls if c["tool"] == tool)
        for tool in ("search_papers", "list_citations", "trace_lineages")
    }
    made["papers read"] = len(run.papers)
    need = MINIMUM.get(run.effort, MINIMUM["quick"])
    return {k: n - made[k] for k, n in need.items() if made[k] < n}


def left_line(run: runs.Run) -> str:
    """
    The line every reply in a session ends with, saying what is left before saving

    Args:
        run: The run.

    Returns:
        The line.
    """
    owed = left(run)
    if not owed:
        return "save_report can save now. More calls are fine if the question needs them."
    asks = [
        (
            f"read {n} more paper{'s' * (n != 1)}"
            if k == "papers read"
            else f"call {k} {n} more time{'s' * (n != 1)}"
        )
        for k, n in owed.items()
    ]
    return f"Before save_report can save: {', '.join(asks)}."


def sources(run: runs.Run) -> dict[str, str]:
    """
    The folded full text behind each quote label, for papers whose text the server still holds

    Args:
        run: The run.

    Returns:
        Text by label.
    """
    opened = load().chunks
    whole: dict[str, str] = {}
    out = {}
    for label, held_quote in run.evidence.items():
        paper = opened.get(held_quote.arxiv_id)
        if paper is None:
            continue
        if held_quote.arxiv_id not in whole:
            parts = [paper.record.title, paper.record.abstract] + [c.text for c in paper.chunks]
            whole[held_quote.arxiv_id] = fold(" ".join(parts))
        out[label] = whole[held_quote.arxiv_id]
    return out


def held(filter: dict[str, Any] | None) -> Filter:
    """
    The caller's filter, empty when none was passed

    Args:
        filter: The filter object.

    Returns:
        The filter.
    """
    return Filter.model_validate(filter or {})


@mcp.tool()
async def start_session(
    title: str,
    question: str = "",
    effort: str = "quick",
    kind: Literal["answer", "evolution", "methods", "open_areas", "papers", "person"] = "answer",
) -> str:
    """
    Opens a study and returns its session_id and the calls its kind of question takes

    Call it once before the first search of a study, with a short title of your own for the study,
    the user's question word for word, the effort the user's message names, and the kind of
    question, and follow the calls the reply lists.
    At standard and deep effort the reply already holds two focused searches of that question, or
    around the paper it names by arXiv id, one over all years and one over the last two, so start
    from those.
    Every later call passes the id, and its markers are the ones save_report checks.
    Each effort sets the fewest searches, papers read, list_citations and trace_lineages calls
    before save_report saves, and every reply says what is left; more calls are always allowed.

    Args:
        title: A proper title for the study in a few words, never the user's question copied.
        question: The user's question, word for word.
        effort: quick, standard or deep; save_report holds a deep report to the deep steps.
        kind: answer for what a paper or field found; evolution for how an idea developed or who
        built on or disputed a paper; methods for how approaches compare; open_areas for what is
        unsolved; papers for a list of papers; person for one author's work.
    """
    if not title.strip():
        return "Pass a title."
    level = effort.strip().lower() if effort.strip().lower() in EFFORTS else "quick"
    plan = PLANS.get(kind, PLANS["answer"])
    began = time.time()
    run = await to_thread.run_sync(lambda: runs.start(root(), title, level))
    run.question = question.strip()
    started = f'Session {run.session} started at {level} effort. Pass session_id="{run.session}"'
    reply = f"{started} to every call of it.\nFor this kind of question ({kind}): {plan}."
    reply += DEEP if level == "deep" else ""
    if question.strip() and level != "quick":
        found = await to_thread.run_sync(lambda: opening(run, question))
        reply += f"\n\n{found}"
        run.log(
            "start_session",
            {"title": title, "question": question, "effort": level, "kind": kind},
            reply,
            began,
        )
    return f"{reply}\n\n{left_line(run)}"


def opening(run: runs.Run, question: str) -> str:
    """
    The question searched over all years and over the last two, around the paper it names if any

    The recent search finds the work an all-time ranking buries, since a new paper has few citers.
    A long question naming a paper embeds near unrelated papers, so the named paper's own vector
    anchors both searches whenever the corpus holds it.

    Args:
        run: The run, which keeps both searches for the report's checks.
        question: The user's question.

    Returns:
        Both result lists under their headings.
    """
    since = (date.today() - timedelta(days=RECENT_DAYS)).isoformat()
    named = next(iter(ARXIV.findall(question)), "")
    anchor = named if named and read_records(load().dsn, [named]) else ""
    text = "" if anchor else question
    before = len(run.searches)
    ctx = load()
    with HOLDS.held(ctx.embedder):
        every = search.search_papers(ctx, run, text, anchor, "focused", Filter(), OPENING)
        recent = search.search_papers(
            ctx, run, text, anchor, "focused", Filter(date_range=[since, None]), OPENING
        )
    tops = [[p["arxiv_id"] for p in one["papers"][:MUST_READ]] for one in run.searches[before:]]
    run.opening = list(dict.fromkeys(a for top in tops for a in top))
    must = (
        f"\nAt deep effort the report passes only once you have read these, the top {MUST_READ} of "
        f"each list: {', '.join(run.opening)}."
        if run.effort == "deep"
        else ""
    )
    how = f"searched around {anchor}, the paper it names" if anchor else "searched word for word"
    return (
        f"Your question {how}, focused mode, all years:\n{every}\n\n"
        f"The same, published since {since}:\n{recent}{must}"
    )


@mcp.tool()
async def recall_paper(  # noqa: D417
    request: Request,
    description: str,
    filter: dict[str, Any] | None = None,
    session_id: str = "",
) -> str:
    """
    Finds one paper from a vague description among about 3 million arXiv papers

    Use it for a paper you know exists but have no id for, by its method, its findings or authors.
    A paper whose arXiv id you already have goes straight to read_paper or list_citations.
    An arXiv id in the description is looked up directly, and its words are used when it is missing.
    It returns the one paper that matches, with its id, title, authors, date, topic and abstract.
    When none matches, it lists the closest candidates, so judge them rather than retry the words.

    Args:
        description: What you remember, like "CaMeL, a prompt injection defense with a privileged
        and a quarantined LLM".
        filter: Optional. {"exclude": [arxiv ids], "authors": [names as written on arXiv, any of
        them must be listed], "date_range": ["YYYY-MM-DD" or null, "YYYY-MM-DD" or null]}.
        session_id: The id start_session returned, or empty for a single call nothing records.
    """
    args = {"description": description, "filter": filter}
    return await logged(
        session_id,
        "recall_paper",
        args,
        lambda run, ctx: recall.recall_paper(ctx, description, held(filter)),
        request,
    )


@mcp.tool()
async def search_papers(  # noqa: D417
    query: str = "",
    arxiv_id: str = "",
    mode: Literal["focused", "survey", "frontier", "consensus"] = "focused",
    filter: dict[str, Any] | None = None,
    limit: int = 20,
    session_id: str = "",
) -> str:
    """
    Finds the papers answering a research question, or closest to a paper, among 3 million on arXiv

    One search covers one topic, so a question spanning two fields wants one search per field.
    With authors in the filter and no query, it lists those authors' papers, newest first.
    Pass `arxiv_id` instead of `query` to search around that paper.
    Modes:
    - focused: the papers that best match the query, for a specific or recent question; use it by
      default.
    - survey: what a field is built on, the work its reviews cite.
    - frontier: what a broad field is working on now.
    - consensus: what several reviews of a field all cite.

    Args:
        query: A phrase describing what the papers do, without words the whole area shares such as
        "language model".
        arxiv_id: A paper to search around, in place of the query.
        mode: focused, survey, frontier or consensus.
        filter: Optional. {"exclude": [arxiv ids], "authors": [names, any of them], "date_range":
        [start or null, end or null]}.
        limit: How many papers, at most 50.
        session_id: The id start_session returned, or empty for a single call nothing records.

    Returns:
        One entry per paper, best first: id, date, title, authors, topic, then the opening of its
        abstract.
    """
    args = {"query": query, "arxiv_id": arxiv_id, "mode": mode, "filter": filter, "limit": limit}
    return await logged(
        session_id,
        "search_papers",
        args,
        lambda run, ctx: search.search_papers(ctx, run, query, arxiv_id, mode, held(filter), limit),
    )


@mcp.tool()
async def read_paper(  # noqa: D417
    request: Request,
    arxiv_ids: list[str],
    question: str,
    schema: dict[str, Any] | str | None = None,
    session_id: str = "",
) -> str:
    """
    Reads papers' full text and answers a question about each with the paper's own sentences

    Papers are read one after another, each in a few seconds.
    Each sentence in the reply is the paper's text, under a marker like [Karpukhin7] when the call
    passes a session_id; cite it in your report by that marker, in your own words.
    Ask one specific question per call, such as "what data, what metric, what number against which
    baseline, what fails".

    To compare papers, pass a `schema`, and each paper is answered field by field instead:
    {"fields": [{"name": "uses_retrieval", "type": "bool", "ask": "Does it retrieve passages?"},
    {"name": "retriever", "type": "choice", "ask": "How are candidates found?", "options": ["dense",
    "sparse", "hybrid"]}, {"name": "ndcg10", "type": "float", "ask": "nDCG@10 on BEIR"},
    {"name": "backbone", "type": "text", "ask": "Which model is the backbone?"},
    {"name": "limits", "type": "sentences", "ask": "What do they say fails?"}]}
    A bool is true or false, a float a number as the paper writes it, a choice one of its options,
    a text a short phrase copied from the paper, and sentences up to six of the paper's sentences.
    Every answer cites the sentence it came from, and one the sentence does not support is dropped.
    A field the paper does not state comes back as not stated.
    At most 8 fields, names in snake_case, a choice with 2 to 12 options.
    The rows of every paper go to one table, named in the reply like T1; pass schema="T1" to read
    more papers into it without repeating the fields.

    Args:
        arxiv_ids: The papers to read.
        question: What you need from each.
        schema: Optional fields, or a table id like "T1" to reuse its fields, to answer each paper
        field by field instead of with sentences.
        session_id: The id start_session returned, or empty for a single call nothing records.
    """
    args = {"arxiv_ids": arxiv_ids, "question": question, "schema": schema}
    return await logged(
        session_id,
        "read_paper",
        args,
        lambda run, ctx: read.read_paper(ctx, run, arxiv_ids, question, schema),
        request,
    )


@mcp.tool()
async def list_citations(  # noqa: D417
    arxiv_id: str,
    direction: Literal["cited_by", "cites"] = "cited_by",
    intents: list[str] | None = None,
    limit: int = 30,
    session_id: str = "",
) -> str:
    """
    Lists the papers citing a paper, or the ones it cites, with each citation's intent and sentence

    Intents are critiques, extends, compares, uses, motivates and background, labeled by a
    classifier, so judge the sentence.
    Use cited_by with critiques, extends and compares to see who took a position on a paper, and
    what came after it.
    Use cites to see what a paper built on.

    Args:
        arxiv_id: The paper.
        direction: cited_by or cites.
        intents: Optional intents to keep.
        limit: How many papers, at most 100.
        session_id: The id start_session returned, or empty for a single call nothing records.
    """
    args = {"arxiv_id": arxiv_id, "direction": direction, "intents": intents, "limit": limit}
    return await logged(
        session_id,
        "list_citations",
        args,
        lambda run, ctx: citations.list_citations(
            ctx.dsn, run, arxiv_id, direction, intents or [], limit
        ),
    )


@mcp.tool()
async def trace_lineages(  # noqa: D417
    query: str = "",
    past: list[str] | None = None,
    present: list[str] | None = None,
    intents: list[str] | None = None,
    session_id: str = "",
) -> str:
    """
    Maps how a field developed: which papers extend, critique or compare against which

    Use it when the question asks how an idea or field evolved, or where it argues.
    It searches `query` in survey mode for the field's past and in focused mode over the last two
    years for its present, adds the papers this session read and the papers that argue with several
    of those, and keeps every citation among them that carries an intent.
    The reply gives the longest chain of work, the papers argued with most with what later papers
    say of each, and the newest positions taken; each citing sentence has a marker a report cites.
    The result is a citation graph with an id like P1, which a report places with a lineage block.
    Without this call, a saved report still draws the citations among the papers it cites.

    Args:
        query: A short phrase for the field, like "state space models as an alternative to
        attention for language modeling", never the whole question.
        past: Papers to add to the past, like the one the question names.
        present: Papers to add to the present.
        intents: Which of extends, critiques, compares an edge may carry; all three by default.
        session_id: The id start_session returned, or empty for a single call nothing records.
    """
    args = {"query": query, "past": past, "present": present, "intents": intents}
    return await logged(
        session_id,
        "trace_lineages",
        args,
        lambda run, ctx: lineages.trace_lineages(
            ctx, run, query, past or [], present or [], intents or []
        ),
    )


def names_of(run: runs.Run) -> dict[str, str]:
    """
    The short name of every paper the session read or placed in a poset

    Args:
        run: The run.

    Returns:
        Name by arxiv id, for the papers whose title carries one.
    """
    out = {a: name_of(r.title) for a, r in run.papers.items()}
    for poset in run.lineages:
        for p in poset.get("papers", []):
            out.setdefault(p["arxiv_id"], p.get("name", ""))
    return {a: n for a, n in out.items() if n}


def held_by(run: runs.Run, further: list[str]) -> Held:
    """
    What a run holds that its report may cite or place, by the ids a report uses

    Args:
        run: The run.
        further: The ids a report lists under further reading, whose titles are looked up.

    Returns:
        The holdings.
    """
    searches: dict[str, dict[str, Any]] = {}
    for one in run.searches:
        if one.get("query"):
            searches.setdefault(fold(one["query"]), one)
    found = read_records(load().dsn, further) if further else {}
    return Held(
        evidence={m: e.text for m, e in run.evidence.items()},
        sources=sources(run),
        read=set(run.papers),
        served=run.served,
        searches=searches,
        tables={run.table_ids()[k]: t for k, t in run.tables.items()},
        posets={p["id"]: p for p in run.lineages if "id" in p},
        titles={a: f"{r.title} ({r.date.year})" for a, r in found.items()},
        owners={m: e.arxiv_id for m, e in run.evidence.items()},
        names=names_of(run),
        known=fold(" ".join(f"{r.title} {r.abstract}" for r in run.papers.values())),
    )


async def save_report(  # noqa: D417
    session_id: str,
    report: dict[str, Any] | None = None,
    patch: dict[str, Any] | None = None,
) -> str:
    """
    Checks your report against what this session read, and saves it with everything it made

    Send the whole report once as `report`. When it fails, the reply lists each fault under the
    path of its field, and the server keeps your draft: send only those fields as `patch`, a map
    from path to new value, like {"sections.2.blocks.4": {"type": "finding", "text": "...",
    "cites": ["Lee3"]}}. A block path takes the whole block, null deletes it, and one past the
    last index appends.

    The report:
    {"question": the question,
     "tldr": {"text": the answer, like "Hybrids such as Jamba [Lieber4] and Samba [Ren9] ..."},
     "overview": [blocks framing the whole answer: the strands of work and how they relate],
     "sections": [{"heading": ..., "blocks": [blocks]}],
     "further_reading": [arxiv ids found but not read]}
    A block is one of:
    - {"type": "finding", "text": one claim in your own words, its markers inline}, every number
      in the text in a paragraph behind its markers;
    - {"type": "inference", "text": your own reasoning across findings, with no markers};
    - {"type": "open", "text": what is still open, "search": the exact words of a search_papers
      query this session ran to check it, one of whose nearest hits you read};
    - {"type": "table", "table": "T1"}, a table read_paper filled from a schema;
    - {"type": "coverage", "table": "T1", "rows": a choice field, "columns": [bool fields] or [one
      choice field]}, the table's papers counted per cell, each count with its markers;
    - {"type": "lineage", "poset": "P1", "papers": [the ids the section discusses]}, the citation
      graph trace_lineages returned drawn on those papers with the citing sentences among them.
    The server draws tables, coverage, citation graphs and the searches behind open blocks; tables
    and citation graphs you do not place are added at the end.
    The server fixes what it can itself: an untyped block, a repeated block, a section without a
    heading, further reading no tool returned, a paper the TL;DR names without its marker.
    Only a claim the session cannot back blocks the save; other faults come back as warnings.
    Once it passes, the reply holds the answer for the user: give it to them as your reply.
    A marker is one a reply gave, like [Karpukhin7], never an arXiv id, and goes in brackets in the
    text right after the claim or the paper name it supports; a paper named in the TL;DR carries
    one of its own markers. An optional "cites" list takes more markers for the end of the text.
    A finding citing a citing sentence states who extends, critiques or compares against whom.

    Args:
        session_id: The id start_session returned for this study.
        report: The whole report, on the first call or to replace the draft.
        patch: Only the fields a failed check named, by their paths.
    """
    if not session_id.strip():
        return NO_SESSION
    found_run = runs.find(root(), session_id.strip())
    if found_run is None:
        return UNKNOWN.format(session=session_id)
    if found_run.ended:
        return ENDED.format(session=session_id)
    run = found_run
    if run.answer:
        return f"{ALREADY}\n\n{ANSWER_LINE}\n\n{run.answer}"
    if left(run):
        run.draft = report if report is not None else run.draft
        return f"Not checked, and the draft is kept: the session is not done. {left_line(run)}"
    began = time.time()
    bad: list[str] = []
    if report is not None:
        draft = report
    elif patch is not None and run.draft is not None:
        draft, bad = patch_draft(run.draft, patch)
    elif patch is not None:
        return "No draft is held for this session yet. Send the whole report first."
    else:
        return "Pass report, or patch after a failed check."
    sent = draft

    def body() -> tuple[Any, ...]:
        further = sent.get("further_reading") if isinstance(sent, dict) else None
        holdings = held_by(
            run, [str(a).strip() for a in further or []] if isinstance(further, list) else []
        )
        fixed, notes = repair(sent, holdings)
        run.draft = fixed
        drawn = place_tables(fixed, holdings) if run.effort == "deep" else fixed
        verdict = check(drawn, holdings)
        for path in bad:
            verdict.add(
                path, "path not found", "set a field that exists, or one past the last index"
            )
        traced = any(c["tool"] == "trace_lineages" for c in run.calls)
        owed = run.opening + run.forward + run.argued
        unread = [a for a in dict.fromkeys(owed) if a not in run.papers]
        own = fixed.get("sections") if isinstance(fixed, dict) else None
        at = len(own) if isinstance(own, list) else None
        contract(drawn, holdings, run.effort, traced, verdict, unread, at)
        kept = lined(verdict, drawn)
        if not verdict.drawable:
            return verdict, kept, "", "", [], holdings, notes, drawn, set()
        markdown, tldr, unplaced = render(drawn, holdings)
        blocks = [b for _, b in blocks_of(drawn) if isinstance(b, dict)] + [drawn["tldr"]]
        labels = {c for b in blocks for c in cites_of(b)[0]}
        cited = {run.evidence[m].arxiv_id for m in labels if m in run.evidence}
        run.graph = graph.citation_graph(load(), run.served, set(run.papers), cited)
        # a report placing no citation graph gets the one among the papers it cites
        drawn_graph = run.graph and not any(b.get("type") == "lineage" for b in blocks)
        related = relations_md(run.graph, cited, holdings) if drawn_graph else ""
        markdown += f"\n{related}" if related else ""
        return verdict, kept, markdown, tldr, unplaced, holdings, notes, drawn, cited

    verdict, kept, markdown, tldr, unplaced, holdings, notes, drawn, cited = (
        await to_thread.run_sync(body)
    )
    if not verdict.passed or not markdown:
        reply = summary(verdict, run.draft, unplaced, holdings, notes)
        if markdown and not PUBLIC:
            folder = runs.write(load().runs, run, str(drawn["question"]), markdown, kept, tldr)
            _ = await to_thread.run_sync(categories.file_run, folder, load().dsn)
    else:
        settings = serving()
        into = settings.public_runs if PUBLIC else load().runs
        folder = runs.write(into, run, str(drawn["question"]), markdown, kept, tldr)
        if PUBLIC:
            run.persist()
            _ = runs.prune(settings.public_runs, settings.public_days, settings.public_most)
        else:
            _ = await to_thread.run_sync(categories.file_run, folder, load().dsn)
        where = link(settings.library, run.session, folder, settings.public_days)
        run.answer = answer(drawn, holdings, run.graph or {}, cited, where)
        reply = f"{passed(verdict, notes)}\n\n{ANSWER_LINE}\n\n{run.answer}"
    run.log("save_report", {"report": report, "patch": patch}, reply, began)
    if run.folder is not None:
        runs.dump_calls(run.folder, run)
    return reply


def link(library: str, session: str, folder: Path, days: int = 0) -> str:
    """
    Where the user opens a saved report: its page in the library, or its file when no library is set

    A public run's page is its own path, since the library lists only private runs, and says how
    long it is kept.

    Args:
        library: The library's address, empty when none is set.
        session: The run's id.
        folder: The run's directory.
        days: How long a public run is kept, 0 for no limit.

    Returns:
        The link or the path.
    """
    if not library:
        return f"{folder / 'report.md'} (session {session})"
    if not PUBLIC:
        return f"{library}/#/run/{session}"
    kept = f", kept for {days} days with a markdown export on the page" if days else ""
    return f"{library}/public/{session}{kept}"


def passed(verdict: Any, notes: list[str]) -> str:
    """
    The opening of a passing reply, which tells the caller to give the user the answer

    Args:
        verdict: The check's result.
        notes: What the server repaired itself.

    Returns:
        The lines.
    """
    lines = [
        f"PASSED and saved: {verdict.markers} markers, every one resolved. The research is done. "
        "Your final reply to the user is the whole answer under the line, copied as written, "
        'never a summary or "Done"; call no more tools, since the link is for the user to open.'
    ]
    if verdict.warnings:
        lines.append(
            "Warnings, saved as they are: "
            + "; ".join(f"{w['path']} {w['kind']}" for w in verdict.warnings)
            + "."
        )
    if notes:
        lines.append("Repaired by the server: " + "; ".join(notes) + ".")
    return "\n".join(lines)


# an instance set read only registers nothing that writes a file, which is save_report alone
if not READONLY:
    mcp.tool()(save_report)


@dataclass(frozen=True)
class Serving:
    """
    The transport half of the config, which needs neither the database nor the graph
    """

    host: str
    api_port: int
    public_port: int
    frontend_port: int
    admin_port: int
    allowed_hosts: list[str]
    runs: Path
    public_runs: Path
    public_days: int
    public_most: int
    library: str
    pdfs: Path
    fetch: bool


def serving() -> Serving:
    """
    The ports and paths, read without opening the corpus

    Returns:
        The settings.
    """
    config = load_config(str(config_path()))
    block = dict(config["serve"])
    return Serving(
        host=str(block["HOST"]),
        api_port=int(block["API_PORT"]),
        public_port=int(block["PUBLIC_PORT"]),
        frontend_port=int(block["FRONTEND_PORT"]),
        admin_port=int(block["PUBLIC_ADMIN_PORT" if PUBLIC else "ADMIN_PORT"]),
        allowed_hosts=[str(one) for one in block.get("ALLOWED_HOSTS", [])],
        runs=Path(str(block["RUNS_PATH"])),
        public_runs=Path(str(block.get("PUBLIC_RUNS_PATH") or block["RUNS_PATH"] + "-public")),
        public_days=int(block.get("PUBLIC_RUNS_DAYS", 0)),
        public_most=int(block.get("PUBLIC_RUNS_KEPT", 0)),
        library=str(block.get("LIBRARY_URL", "")).rstrip("/"),
        pdfs=Path(str(config["dataset"]["PDF_PATH"])),
        fetch=bool(block.get("FETCH", False)),
    )


def secure(server: FastMCP, settings: Serving) -> None:
    """
    Binds one server to its interface, and to the names it answers to

    Args:
        server: The server to configure.
        settings: The transport settings.
    """
    server.settings.host = settings.host
    if settings.allowed_hosts:
        server.settings.transport_security = TransportSecuritySettings(
            allowed_hosts=settings.allowed_hosts,
            allowed_origins=[f"https://{one}" for one in settings.allowed_hosts],
        )


def run(http: bool = False, role: str = "both", port: int = 0) -> None:
    """
    Serves the tools over stdio, or the tools and the webui over streamable http

    The frontend role serves a second server with no tools, which opens neither the database nor the
    graph.

    Args:
        http: Serve streamable http instead of stdio.
        role: api for the tools, frontend for the webui, both for one listener carrying each.
        port: The tools' port in place of API_PORT or PUBLIC_PORT, or 0 to keep it.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = serving()
    if not http:
        _ = load()
        mcp.run()
        return
    if role == "frontend":
        page = FastMCP("graphiv-webui")
        secure(page, settings)
        page.settings.port = settings.frontend_port
        mount(
            page,
            settings.runs,
            settings.pdfs,
            settings.fetch,
            settings.public_runs,
            settings.public_days,
        )
        page.run(transport="streamable-http")
        return
    secure(mcp, settings)
    mcp.settings.port = port or (settings.public_port if PUBLIC else settings.api_port)
    if not mcp.settings.port:
        raise SystemExit("[serve] PUBLIC_PORT is 0, so the public server has no port")
    if role != "api":
        mount(
            mcp,
            settings.runs,
            settings.pdfs,
            settings.fetch,
            settings.public_runs,
            settings.public_days,
        )
    _ = load()
    written = root()
    if PUBLIC:
        _ = runs.prune(settings.public_runs, settings.public_days, settings.public_most)
    if written is not None:
        runs.adopt(written)
        LOG.info("filed %d runs under their categories", categories.file_all(written, load().dsn))
    LOG.info(
        "serving %d tools on %s:%d",
        len(mcp._tool_manager.list_tools()),
        mcp.settings.host,
        mcp.settings.port,
    )
    if not settings.admin_port:
        mcp.run(transport="streamable-http")
        return
    LOG.info("listing runs for the manager on %s:%d", admin.HOST, settings.admin_port)
    listener = uvicorn.Server(
        uvicorn.Config(
            admin.app(written), host=admin.HOST, port=settings.admin_port, log_level="warning"
        )
    )

    async def both() -> None:
        """
        Serves the tools and the manager's listener until either stops
        """
        async with anyio.create_task_group() as group:
            group.start_soon(mcp.run_streamable_http_async)
            group.start_soon(listener.serve)

    anyio.run(both)
