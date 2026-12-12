# graphiv_manager

The page that keeps the database current. It fetches the arXiv snapshot Kaggle publishes each week and runs it through every stage, one job at a time. A step that exits nonzero halts its job, so the next stage never reads a queue that did not fill.

| Tab | Holds |
| --- | --- |
| Overview | The charts over the database |
| Database, Update | The weekly stages, drawn as the graph of what each waits for, run one by one or all |
| Database, Export | The dump, the Parquet, the benchmarks and the cards into one `graphiv-<date>/`, and the Publish button |
| Database, History | Every job and its log |
| GraphIV-MCP, Settings | Every config key and the override |
| GraphIV-MCP, Run Manager | Each server's active and completed runs, to view, end, hide or delete |

Training a labeler, relabeling every citation and tuning the recipes stay on the command line, since none of them follows a weekly update. Publishing to HuggingFace runs only from its own button, and its panel shows which account the token belongs to and which repos it can write. The export stages are described in [`scripts/export/`](../export/README.md).

```
main.py      the entrypoint, which stops a running job with SIGINT before it exits
schedule.py  the loop that picks the next job, and every number the page reads
jobs.py      a job as ordered steps, and how a stop escalates from SIGINT to SIGKILL
stages.py    every stage as a recipe: its script and what it reads, writes and fetches
stats.py     one query per dashboard chart, cached as json in the state directory
discover.py  finds every runnable script and its flags from the files themselves
probes.py    the health checks for the database, the endpoints, the GPU, the disks and the queues
snapshot.py  the snapshot in use, the resumable fetch of a new one, and the commit
routes.py    the json routes and the page
runs.py      the Run Manager tab: both servers' runs, and ending, hiding and deleting one
settings.py  the graphiv-mcp tab: every config key, its default, the override, and the checks on a save
webui/       the page, in the same four palettes as the dashboard
```

```sh
uv run python scripts/graphiv_manager/main.py              # [manager] PORT and STATE_PATH
uv run python scripts/graphiv_manager/main.py --port 3001  # a scratch copy beside the unit
uv run pytest tests/graphiv_manager -q
```

The state directory is `[manager] STATE_PATH`, created on first start. It holds `jobs/<id>/{job.json,log}`, `stats/<query>.json`, `rates.json` from finished stages, and one snapshot check per file. Two managers on one state directory would both run jobs, so a scratch copy needs a directory of its own. The stages connect as `PGUSER` when it is set, which is how the `graphiv-manager` unit writes tables its own user can only read.

The graphiv-mcp tab writes `config-override.toml`, which `GRAPHIV_CONFIG_OVERRIDE` names and which otherwise sits beside the config, and every reader merges it over `config.toml`. A save is refused when a check fails: each LLM endpoint has to list its model, `LLM_NAME` for the tools and `PREPROCESS_LLM_NAME` for the stages, and the embedding endpoint has to answer `/tokenize` and re-embed a stored paper at cosine 0.99 or more. Its sections come from the module's schema when `GRAPHIV_CONFIG_SCHEMA` names it, which `nix build .#config-schema` builds for a scratch copy, and from `config.toml` otherwise. The manager reads the config again on every use, so a save applies at the next job or probe without a restart. Each job runs on the first `[manager] THREADS` CPUs, so the stages leave the rest to the other services.

The Run Manager tab lists each server's active and completed runs. It reads private runs straight from `[serve] RUNS_PATH`, saved public runs from `[serve] PUBLIC_RUNS_PATH`, and public runs not saved yet from the public server's memory. A saved public run can be viewed, hidden or deleted, and hiding it takes its `/public/<id>` link down. Ending a run goes through the server's loopback listener on `ADMIN_PORT` or `PUBLIC_ADMIN_PORT`, and an active private run is ended before it is hidden or deleted. Hiding renames a run's directory to `<id>.hidden`, which the research library never lists. View opens the run in the research library's own page, served at `/library/<private|public>/`.
