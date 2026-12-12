# GraphIV-MCP Tools

GraphIV-MCP gives your agent six tools over the Model Context Protocol, built on BoundedField and GraphIV. I designed it as if a human were doing the literature review: search for the papers a field is built on, read the ones that matter, follow who extended, compared against, or critiqued whom, and cite only what was read.

Your agent owns the research loop and writes the report. The server holds the papers and the tuned recipes, answers one call at a time, and checks the report mechanically before saving it. Nothing on the server decides what to search next or when to stop.

![Deep research as multi-step semantic search against GraphIV, which retrieves through the citation graph, explains why papers cite each other, and saves a report only after every quote is checked](../../assets/figures/paper-teaser.png)

## The Tools

| Tool | Returns | Main Parameters |
| --- | --- | --- |
| `search_papers` | A list of papers for a question, ranked by one of the four [search modes](../retrieval/recipes.md#search-modes) | `query` or `arxiv_id`, `mode`, `filter`, `limit` |
| `recall_paper` | The one paper a description points at, such as a method name or what the paper did, or none | `description`, `filter` |
| `read_paper` | Claims answering a question about each paper, each backed by an exact quote from its full text | `arxiv_ids`, `question`, `schema` for a comparison table |
| `list_citations` | A paper's citers or references, each with its intent and citing sentence | `arxiv_id`, `direction`, `intents`, `limit` |
| `trace_lineages` | The citation graph of who extends, critiques, or compares against whom in a field | `query`, `past`, `present`, `intents` |
| `save_report` | A pass, or every fault in the report at once | `report`, or `patch` to fix the faults |

Every tool returns papers in one shape: id, date, title, authors, topic, and abstract. A `filter` of `{"exclude": [...], "authors": [...], "date_range": [start, end]}` narrows a search or a recall, and a search with authors and no query lists their papers, newest first. Every tool also takes a `session_id`, covered below.

## Sessions and Effort

You can call any tool without a session for a quick lookup, and nothing is recorded. For a full report, the agent calls `start_session` first with the question, the effort, and the kind of question (answer, evolution, methods, open areas, papers, or person). It passes the returned `session_id` to every later call, and every reply then ends with what is still needed before the report can save:

| Effort | Searches | Papers Read | `list_citations` | `trace_lineages` |
| --- | --- | --- | --- | --- |
| Quick | 4 | 6 | 0 | 1 |
| Standard | 8 | 12 | 1 | 1 |
| Deep | 16 | 24 | 2 | 1 |

These are minimums, so the agent can make more calls when the question needs them.

## Quote Labels

In a session, each quote carries a label of the first author's surname and a run-wide count, such as [Karpukhin7], and the report cites by that label. Bare numbers let the model hand labels out in order across papers, which put most of a long report's citations on the wrong paper. A surname makes that mistake visible to both the agent and the reader. Every citing sentence from `list_citations` and `trace_lineages` carries a label too, so a claim that one paper critiques another cites the sentence it rests on.

## The Mechanical Check

`save_report` takes the report as an object of findings, inferences, open areas, tables, coverage grids, and citation graphs, and checks it by matching strings only:

| Rule | A Miss |
| --- | --- |
| Every label resolves to a quote a reply gave | Blocks the save |
| Every number and quoted phrase in a finding appears in a paragraph behind its labels | Blocks the save |
| Every finding cites, and no inference does | Blocks the save |
| An open area names a search the session ran, and one of its three nearest papers was read | Blocks the save |
| Every name in a finding appears in a paper it cites, or in a paper the session read | A warning, saved with the report |
| At deep effort, the deep steps are done | A warning, saved with the report |

Before checking, the server repairs what needs no judgment, such as an untyped block or an empty section. A failed save lists every fault at once under the path of its field, and the agent resends only those fields as a patch. A passing save replies with the answer for the user (the TL;DR, each section's lead finding, the key papers, and each label turned into its arXiv id) and a link to the full report.

The check guarantees that every quote exists in its paper and every cited paper was read. It doesn't guarantee that a statement fully agrees with the sentence it cites.

## The Citation Graph

A ranking, however good, is still a static list, and research needs a story: where an idea comes from, who argues with it, and where it stands today. `trace_lineages` draws that story from the citation intents, using only the `extends`, `critiques`, and `compares` citations:

| Part | What It Holds |
| --- | --- |
| Past | A `survey` search of the agent's phrase, 50 papers, plus papers the agent names |
| Present | A `focused` search of the same phrase over the last 730 days, 50 papers |
| Reads | Every paper the session read |
| Added | Up to 30 outside papers citing 3 or more of the set with an intent, closest to the question first |
| Edges | Every labeled citation among those papers with one of the three intents, newer citing older, one per pair |

The reply gives the chain of papers that turns toward the question, the papers the field argues with most, the newest positions taken, and the added papers as leads to read, each citing sentence under a label. That way a report can write "Zoology critiques Hungry Hungry Hippos for insufficient data-dependent mixing" and cite Zoology's own sentence. `background` and `uses` are left out, since `uses` was about 40% of the edges on the questions I measured, mostly pointing at model reports and datasets.

## What a Run Writes

A session writes one directory under `RUNS_PATH`: `report.md`, `report.json` with the report object, `calls.jsonl` with every call, `state.json`, and `run.json` with the check, the papers read, and every quote under its label. The website opens a run on its report, papers, process, timeline, and check, and a label in the report opens the paragraph its quote came from. Every run's page exports the report as markdown, or as a PDF through the browser's print.

## Test Runs

I ran 21 test questions, three fields (non-ML computer science, machine learning, and physics) by seven question types, once at each effort, with Wordslop-Qwen3.6-27B on a single RTX 3090 and no paid API call. These runs used an earlier version of the tools, before the effort minimums. All 63 are public on [graphiv.kuroma.dev](https://graphiv.kuroma.dev) with their reports, calls, and the agent's reasoning:

| Effort | Passed | Minutes, Mean (Median) | Saves Until Passing | Papers Read |
| --- | --- | --- | --- | --- |
| Quick | 21/21 | 6.7 (4.4) | 3.3 | 8.7 |
| Standard | 21/21 | 12.7 (8.8) | 4.4 | 17.6 |
| Deep | 21/21 | 24.9 (18.7) | 4.8 | 24.8 |

61 of the 63 runs failed their first save, mostly on statements with no label and numbers missing from the paragraph their label points to, and fixed them before passing. Reading took about two thirds of every run, at 41 to 47 seconds per `read_paper` call, since the reader shares the GPU with the agent.

## Limitations

- The agent was tested on 21 questions, once per effort, with one model, and no human expert rated the reports.
- The check matches strings, so a report can quote a real sentence and still overstate it.
- A citation graph has no ground truth, and its sizes and cuts were set by reading the graphs of five questions.
- Every intent comes from GraphIV's DistilBERT labeler, so a mislabeled citation adds or drops an edge.
