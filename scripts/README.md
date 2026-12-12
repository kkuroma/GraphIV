# scripts

Everything you run. Each script does one job, and nothing imports it.

## Building the Database

The database is built by four task directories. Every stage reads its queue off a `stage` column, does one thing and advances the rows that succeeded, so any stage can be stopped and rerun.

```
papers_preprocess/    the papers table, from the Kaggle snapshot to embeddings and review scores
topic_tree_creation/  the topic tree and its labels, from the embeddings
citation_preprocess/  the citations table, parsed from the html and labeled by intent
citation_labeler/     trains the intent labeler the citation stage loads
```

Run `papers_preprocess` first. The topic tree and the citations only read papers at stage 3 and write their own tables, so those two can run in either order, or at the same time.

`citation_labeler/` sits off the main path. It writes no table, only the checkpoint that `citation_preprocess/stage1_label_citation.py` loads.

Each directory has its own README with its stages, and [`docs/mcp/self-hosting.md`](../docs/mcp/self-hosting.md) walks through the whole build in order.

## Flags

Plain argparse. Every script reads `config.toml` from the repo root, or another file with `--config_path`.

```sh
uv run python scripts/papers_preprocess/stage1_download_pdf.py --limit 1000
uv run python scripts/citation_preprocess/stage0_create_citation.py --workers 16
```

## Benchmarks

`export/stage2_export_benchmarks.py` mines and writes the published benchmarks. Tuning and scoring the recipes on them lives in `benchmarks/`, which writes `retrieval_recipes/`.

## Export

`export/` writes one `graphiv-<date>/` under `[export] EXPORT_PATH` per export: the full `pg_dump` that [`docs/mcp/self-hosting.md`](../docs/mcp/self-hosting.md#without-nixos) restores, and an `hf/` mirror of the four HuggingFace repos.

```sh
uv run python scripts/export/stage0_dump_database.py
uv run python scripts/export/stage1_export_parquet.py
uv run python scripts/export/stage2_export_benchmarks.py
uv run python scripts/export/stage3_render_cards.py
uv run python scripts/export/stage4_publish_hf.py --dry-run
```

## The Manager

`graphiv_manager/` is the page that keeps the database current. It fetches the weekly snapshot and runs every stage above in order, one job at a time.

```sh
uv run python scripts/graphiv_manager/main.py
```

## The Servers

```sh
uv run python scripts/mcp/serve-private.py                         # stdio
uv run python scripts/mcp/serve-private.py --http --role api       # the six tools, at port 6767
uv run python scripts/mcp/serve-private.py --http --role frontend  # the website and the library, with no tools at all, at port 6969
uv run python scripts/mcp/serve-public.py                          # the six tools with no model, writing only passed runs, at port 42069
uv run python scripts/mcp/serve-local.py --url <public url>/mcp --cli claude --model haiku
```

`serve-local.py` runs on the caller's machine as a stdio server, answering the public server's prompts with the caller's own claude, codex or opencode, as [`docs/mcp/public.md`](../docs/mcp/public.md) shows.

The agent runs the loop and writes the report, so nothing here answers a question on its own.
