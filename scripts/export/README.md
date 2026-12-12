# export

Turns the database into one export directory that can leave it, under `[export] EXPORT_PATH`, and publishes it. Every stage only reads the database, and we run them from the manager's Export tab, in order, as one job.

```
stage0_dump_database.py      graphiv-<date>.dump, the whole database as one pg_dump archive, sentences included
stage1_export_parquet.py     hf/data/, the three tables, and both classifiers under hf/citation_intent/ and hf/survey/
stage2_export_benchmarks.py  hf/benchmarks/, the three benchmarks split into train, val and test
stage3_render_cards.py       each hf/<repo>/README.md and its figures, then manifest.json and the retention
stage4_publish_hf.py         makes each HuggingFace repo match its hf/<repo>/, then tags it
layout.py                    the export directory, what each stage records, and which exports stay
case_miner.py                mines the benchmark cases out of the database, the same ones for the same seed and cutoff
query_writer.py              writes each case's question once, cached by its input
benchmark_files.py           the published schema and the split assigned per case
card/                        one directory per HuggingFace repo, the shared style and the release counts
```

```sh
uv run python scripts/export/stage0_dump_database.py
uv run python scripts/export/stage1_export_parquet.py
uv run python scripts/export/stage2_export_benchmarks.py --dry-run
uv run python scripts/export/stage3_render_cards.py
uv run python scripts/export/stage4_publish_hf.py --dry-run
```

## The export directory

`<date>` is the newest paper at stage 3, so the directory name, the benchmark cutoff and the hub tags are one date. A week with no new paper writes the same name, so its export replaces the last one instead of adding a copy.

```
graphiv-<date>/
  graphiv-<date>.dump   the backup that docs/mcp/self-hosting.md restores, never published
  hf/                   exactly what publish uploads, one directory per repo, laid out as its root
    data/               papers/, citations/, topics/, README.md and dataset*.png
    citation_intent/    the model, README.md, citation-label*.png, LICENSE and teacher_prompt.txt
    survey/             the model, README.md, survey-label*.png and LICENSE
    benchmarks/         surveymatch/, frontiermatch/, consensusmatch/, README.md and benchmarks*.png
  .stages/              what each stage wrote, as json, which the card stage folds into the manifest
  manifest.json         written last, so an export without one is unfinished and never published
```

Each stage writes its piece under a `.part` name and renames it only once all of it has landed, so a stopped run leaves nothing that looks finished. A stage that rewrites a piece removes `manifest.json` first, so the cards are drawn again before the next publish. A classifier's weights are a hard link to the previous export's file when the two sha256 match, since only a retrain changes them. Only the newest `[export] KEEP` exports stay, and the card stage deletes the older ones once its own export is finished. The dump stops once its disk falls under 10 GB free, since that disk may also hold the cluster's WAL.

A citation sentence is the citing paper's own text, and most arXiv licenses do not allow redistributing it, so the release carries none.

```
hf/data/
  papers/       metadata, abstract, review probability, and the embedding as 768 float16
  topics/       each paper's three tree levels and their labels
  citations/    resolved citations between exported papers, with intent and score, and no sentence
```

## The Cards

`card/<repo>/` holds the card as a skeleton: `README.md` with `{{name}}` placeholders, `generate_figures.py`, and `files/` copied as they are. `generate_figures.py` exposes `generate(release, facts, out)`, which draws its figures into `out` and returns one text per placeholder. The card stage refuses a card when a placeholder gets no value or a value has no placeholder.

| card | weekly numbers | fixed until a retrain |
| --- | --- | --- |
| `data` | rows, download sizes, the tag, the three figures | |
| `citation_intent` | the intents across the release | `scores.json`, the student on its test split and the ground truth |
| `survey` | the reviews across the release | `scores.json`, the held-out scores and the outside services' types |
| `benchmarks` | the cutoff, the counts per split, the four figures | |

Every weekly number is counted from the export's own Parquet by `card/counts.py`, so a card describes exactly the files beside it. What the release leaves out, such as every paper in the snapshot, is what the Parquet stage recorded from the database in the same transaction. `card/style.py` is the shared look, read from `themes/`, and it cuts its fonts into the temp directory on first use.

## The Benchmarks

The cutoff is the export's date, since a newer paper never adds a reference to a review already published. Every case that exists at the cutoff is mined, with no sample cap, and each case's question is written once and frozen in the file. The split is a hash of each case's sorted anchors under the seed 69420 hardcoded in `benchmark_files.py`, so appending cases never moves an existing one. The questions of new cases come from the router at `PREPROCESS_LLM_ENDPOINT`, so the benchmark stage needs it up.

`card/benchmarks/README.md` is the card and lists every column, and [`docs/benchmarks/`](../../docs/README.md#benchmarks) defines each benchmark.

## Publishing

The repos are `DATA_REPO`, `CITATION_REPO`, `SURVEY_REPO` and `BENCHMARK_REPO` in `[export]`, and the token is the file `[manager] HF_TOKEN_PATH` points at, or `HF_TOKEN` when that is empty. A fine-grained token with write access to the four repos is enough.

We compare every file with the hub before uploading anything, by sha256 for a file the hub keeps in LFS and by git blob id otherwise, so an unchanged release uploads nothing. A file on the hub that the mirror lacks is deleted, apart from `.gitattributes`. Each top directory goes up as its own commit and the root files as one more, since uploading the whole dataset at once hung twice near the end. Each repo is then tagged `GraphIV-<date>` and the benchmark repo `GraphIV-benchmarks-<date>`, and a tag that already exists stays where it is. `--dry-run` prints the same plan without uploading or tagging.
