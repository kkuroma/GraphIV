"""
The report object rendered as markdown, with a table, its coverage, a poset and a checked search
"""

from src.report.check import Held
from src.report.render import answer, citing, merged, relations_md, render, short, title_name

ROW = {
    "arxiv_id": "2503.18813",
    "method": "CaMeL",
    "cells": {
        "split": {"value": "yes", "quote": "q", "label": "Debenedetti3"},
        "trained": {"value": "true", "quote": "q", "label": "Debenedetti4"},
    },
}
TABLE = {
    "schema": {
        "columns": [
            {"name": "split", "kind": "choice", "description": "x", "options": ["yes", "no"]},
            {"name": "trained", "kind": "bool", "description": "x", "options": []},
        ]
    },
    "rows": [ROW],
}
POSET = {
    "id": "P1",
    "papers": [
        {"arxiv_id": "2302.12173", "title": "Indirect injection", "name": "", "date": "2023-02-23"},
        {
            "arxiv_id": "2503.18813",
            "title": "CaMeL: Defeating",
            "name": "CaMeL",
            "date": "2025-03-24",
        },
    ],
    "edges": [
        {
            "citer": "2503.18813",
            "cited": "2302.12173",
            "intent": "extends",
            "sentence": "s",
            "label": "Debenedetti5",
            "implied": False,
        }
    ],
    "focus": ["2302.12173", "2503.18813"],
}
HELD = Held(
    evidence={},
    sources={},
    read={"2503.18813"},
    served={"2503.18813", "2404.13208"},
    searches={
        "graph rerankers": {
            "query": "graph rerankers",
            "mode": "focused",
            "papers": [{"arxiv_id": "2404.13208", "title": "Instruction Hierarchy"}],
        }
    },
    tables={"T1": TABLE},
    posets={"P1": POSET, "P2": POSET},
    titles={"2404.13208": "The Instruction Hierarchy (2024)"},
    owners={"Debenedetti3": "2503.18813"},
    names={"2503.18813": "CaMeL"},
)
REPORT = {
    "question": "Does separating flows stop injection?",
    "tldr": {"text": "Yes, on AgentDojo", "cites": ["Debenedetti3"]},
    "overview": [{"type": "finding", "text": "CaMeL splits the flows.", "cites": ["Debenedetti3"]}],
    "sections": [
        {
            "heading": "Defenses",
            "blocks": [
                {"type": "table", "table": "T1"},
                {"type": "coverage", "table": "T1", "rows": "split", "columns": ["trained"]},
                {"type": "lineage", "poset": "P1"},
                {"type": "open", "text": "No graph reranker for code", "search": "Graph rerankers"},
            ],
        }
    ],
    "further_reading": ["2404.13208", "2503.18813"],
}


def test_every_part_is_drawn_and_the_unplaced_poset_goes_last():
    markdown, tldr, unplaced = render(REPORT, HELD)
    assert tldr == "Yes, on AgentDojo [Debenedetti3]."
    assert "CaMeL [Debenedetti3] splits the flows." in markdown
    assert "| CaMeL (2503.18813) | yes [Debenedetti3] | true [Debenedetti4] |" in markdown
    assert "| yes | 1 | 1 [Debenedetti4] |" in markdown
    assert "| no | 0 | 0 |" in markdown
    assert "**Citation graph P1**" in markdown and "p1 -->|extends| p0" in markdown
    assert "- CaMeL extends Indirect injection: s [Debenedetti5]" in markdown
    assert 'Checked by a focused search for "graph rerankers", which returned 1 papers' in markdown
    assert unplaced == ["Citation graph P2"]
    assert markdown.index("## Also from this study") < markdown.index("**Citation graph P2**")
    assert "- 2404.13208 The Instruction Hierarchy (2024)" in markdown
    assert "2503.18813" not in markdown.split("## Further reading")[1]


def test_inline_markers_stay_and_listed_ones_go_beside_names():
    block = {
        "type": "finding",
        "text": "Flows split [Debenedetti5] , and CaMeL wins .",
        "cites": ["Debenedetti3"],
    }
    report = {**REPORT, "overview": [block]}
    markdown, _, _ = render(report, HELD)
    assert "Flows split [Debenedetti5], and CaMeL [Debenedetti3] wins." in markdown


GRAPH = {
    "nodes": [
        {"arxiv_id": "2302.12173", "title": "Not what you signed up for", "date": "2023-02-23"},
        {"arxiv_id": "2503.18813", "title": "CaMeL: Defeating injections", "date": "2025-03-24"},
        {"arxiv_id": "2404.13208", "title": "The Instruction Hierarchy", "date": "2024-04-19"},
    ],
    "edges": [
        {"source": "2503.18813", "target": "2302.12173", "intent": "critiques", "sentence": "s1"},
        {"source": "2404.13208", "target": "2302.12173", "intent": "critiques", "sentence": "s2"},
        {"source": "2503.18813", "target": "2404.13208", "intent": "background", "sentence": "s3"},
    ],
}
CITED = {"2302.12173", "2503.18813", "2404.13208"}


def held_graph() -> Held:
    return Held(
        evidence={"Debenedetti3": "CaMeL splits the flows.", "Greshake1": "Injection works."},
        sources={},
        read=set(CITED),
        served=set(CITED),
        searches={},
        tables={},
        posets={},
        owners={"Debenedetti3": "2503.18813", "Greshake1": "2302.12173"},
        names={"2503.18813": "CaMeL"},
    )


def test_the_default_citation_graph_draws_positions_among_cited_papers():
    drawn = relations_md(GRAPH, CITED, held_graph())
    assert "## How the cited papers relate" in drawn
    assert 'p2["CaMeL (2025)"]' in drawn and "p2 -->|critiques| p0" in drawn
    assert "background" not in drawn
    assert relations_md(GRAPH, {"2503.18813", "2302.12173"}, held_graph()) == ""


def test_the_answer_restates_the_report_with_ids_for_markers_and_its_link():
    report = {
        "question": "q",
        "tldr": {"text": "CaMeL [Debenedetti3] stops what Greshake showed [Greshake1]."},
        "overview": [{"type": "finding", "text": "x", "cites": ["Debenedetti3"]}],
        "sections": [
            {
                "heading": "Defenses",
                "blocks": [
                    {"type": "inference", "text": "first"},
                    {"type": "finding", "text": "CaMeL isolates tools [Debenedetti3]."},
                ],
            },
            {"heading": "Reasoning", "blocks": [{"type": "inference", "text": "only"}]},
        ],
    }
    text = answer(report, held_graph(), GRAPH, CITED, "https://lib/#/run/x")
    assert text.startswith("CaMeL [2503.18813] stops what Greshake showed [2302.12173].")
    assert "- **Defenses**: CaMeL isolates tools [2503.18813]." in text
    assert "Reasoning" not in text
    assert "- Not what you signed up for (2023, 2302.12173)\n" in text
    assert '- CaMeL critiques Not what you signed up for: "s1"' in text
    assert text.endswith("Full report with the quote behind every claim: https://lib/#/run/x")


def test_side_by_side_ids_merge_and_a_citing_sentence_names_the_cited_paper():
    assert merged("x [2507.05201] [2507.05201, 2506.07044][2402.1]") == (
        "x [2507.05201, 2506.07044][2402.1]"
    )
    assert citing("SFT is common [24, 36, [CITE], 22], but fails [3].", "LLaVA-Med") == (
        "SFT is common LLaVA-Med, but fails."
    )


def test_a_title_without_a_colon_is_named_by_its_part_before_a_comma():
    node = {"title": "HuatuoGPT-Vision, Towards Injecting Medical Visual Knowledge at Scale"}
    assert title_name(node) == "HuatuoGPT-Vision"
    assert title_name({"title": "CaMeL: Defeating injections"}) == "CaMeL"


def test_a_title_is_cut_at_a_word_and_an_edge_without_a_sentence_has_no_quote():
    title = "Structural Scaffolds for Citation Intent Classification in Scientific Publications"
    assert short(title, 60) == "Structural Scaffolds for Citation Intent Classification..."
    graph = {**GRAPH, "edges": [{**GRAPH["edges"][0], "sentence": ""}]}
    text = answer(REPORT_PLAIN, held_graph(), graph, CITED, "https://lib/#/run/x")
    assert "- CaMeL critiques Not what you signed up for\n" in text
    assert '""' not in text


REPORT_PLAIN = {"question": "q", "tldr": {"text": "CaMeL [Debenedetti3]."}, "sections": []}
