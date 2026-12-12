# mcp

The tool server an outside agent researches with, and the routes the website reads saved runs from. The agent owns the loop and writes the report, while the server holds the corpus, answers one call at a time and checks what it is given. How to use the tools is in [`docs/mcp/tools.md`](../../docs/mcp/tools.md), and how to install or host them in [`docs/mcp/public.md`](../../docs/mcp/public.md) and [`docs/mcp/self-hosting.md`](../../docs/mcp/self-hosting.md).

```
server.py      start_session and the six tools, their docstrings as the agent reads them, both transports
context.py     the database, the graph, a pipeline per mode and the model, opened once
papers.py      the paper record every tool returns, and the filter every lookup takes
search.py      search_papers: BoundedField from a question or a paper
recall.py      recall_paper: one paper from a description, or none
read.py        read_paper: the sentences a question needs, or a schema's typed fields into a table
citations.py   list_citations, and the newer papers arguing with a table's papers
graph.py       the citation graph among a run's papers, which save_report stores for the website's timeline
lineages.py    trace_lineages: the citation graph of citations with an intent among a field's past and present
runs.py        the run under its uuid: its effort, every call, every quote under its label, its tables and draft
categories.py  the arXiv categories a saved run is filed under, from the papers its report cites
admin.py       the loopback listener the manager lists, reads and ends runs on
relay.py       the public server's model, which hands every prompt back to the caller
local.py       the caller's stdio server and its skills installer, the graphiv-mcp package's entry point
dashboard.py   the read-only routes the website fetches runs from, and its files
skills/        the agent's skills, one directory each, in the SKILL.md format
prompts/       every prompt the tools send to the model, one markdown file each
```

## Running It

```sh
uv run python scripts/mcp/serve-private.py --http --role api       # the tools, at port 6767
uv run python scripts/mcp/serve-private.py --http --role frontend  # the website over saved runs, at port 6969
uv run python scripts/mcp/serve-public.py                          # the tools with no model, writing only passed reports, at port 42069
uv run pytest tests/mcp -q
```

## Sessions

A run opens on `start_session`, which issues its id, fixes its effort and the kind of question, names the calls that kind takes, and searches the question word for word, over all years and the last two. A call without a session id is a single lookup that nothing records, and `save_report` alone needs one. Every call passing that id is logged into the run, whose state is written to `state.json` on every call, so a server restart loses nothing. Each effort sets the fewest calls of each kind before `save_report` saves, `MINIMUM` in `server.py`, and every reply in a run ends with the calls still owed.

`save_report` repairs what needs no judgment, checks the report object with `src/report/check.py`, and lists every fault at once under the path of its field, so a fix resends those fields as one patch. A passing save writes `report.md`, `report.json`, `run.json` and `calls.jsonl` under `RUNS_PATH`, and replies with the answer for the user and the report's link under `LIBRARY_URL`. A client may add `session.json`, its own transcript, which the website interleaves with the calls.

| Deep effort warns until a report has | So |
| --- | --- |
| A table from `read_paper` with a schema, and its coverage | The server places them when the report does not |
| A `trace_lineages` call, and three findings citing its sentences | The report says who extends, critiques or compares against whom |
| An open area checked by a search, one of whose three nearest hits was read | An absence is looked for before it is claimed |
| The top four hits of each opening search, and of the first list of newer papers arguing with the table, read | The writer reads past its own wording |

At deep effort a plain read of several papers is refused until a table exists, so the papers compared are read once.

## The Public Server

The public server runs the same tools with `relay.py` as its model, which hands every prompt back to the caller instead of answering it. `packages/graphiv-mcp` builds `local.py`, `relay.py` and the skills into a package depending on `mcp` alone, so a caller installs it with `uvx` and answers those prompts with their own `claude -p`, `codex exec` or `opencode run`. `codex exec` runs read-only with every tool feature disabled and each MCP server in the caller's codex config turned off by name, since an empty override merges.

A public run lives in memory until its report passes, then under `PUBLIC_RUNS_PATH`, served at `/public/<id>` and never listed, and is deleted after `PUBLIC_RUNS_DAYS` or once `PUBLIC_RUNS_KEPT` newer ones exist.
