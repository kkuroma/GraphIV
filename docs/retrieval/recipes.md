# BoundedField Recipes

A recipe is the whole pipeline for one search mode: the core size and every exponent, in one toml under [`retrieval_recipes/`](../../retrieval_recipes). Changing the score is an edit to a toml and no code. The pool sizes every mode shares live in the `[retrieve]` block of [`config.toml`](../../config.toml).

```toml
NAME = "survey"
CORE = 200 # papers the expanders and the walks start from

[weights]
COS = 1
REC = 0.951
ANC = 1.384
FRO = 0.182
ANC2 = 0.258
FRO2 = 0.023
ANC_DECAY = 0.029
FRO_DECAY = 0.017
COCITE = 1.89
COUPLE = 0.017
BM25 = 0.529
HUB = 0.223
```

## Search Modes

GraphIV ships four recipes, one per search mode:

| Mode | Answers | Tuned On |
| --- | --- | --- |
| `focused` | The papers that best match a specific question | PaSa's AutoScholarQuery |
| `survey` | What a field is built on | [SurveyMatch](../benchmarks/surveymatch.md) |
| `frontier` | What a broad field is working on now | [FrontierMatch](../benchmarks/frontiermatch.md) |
| `consensus` | What several reviews of a field all cite | [ConsensusMatch](../benchmarks/consensusmatch.md) |

## Tuning

As the log score is linear in the exponents, I trained them (except $w_{\text{cos}}$, fixed at 1) on each benchmark's train split with Adam on a smoothed recall, then with CMA-ES on the exact recall, and picked the core and the final point on validation. The code is [`benchmarks/`](../../benchmarks/README.md#a-tune).

| | `focused` | `survey` | `frontier` | `consensus` |
| --- | --- | --- | --- | --- |
| $k$ | 20 | 250 | 100 | 50 |
| $w_{\text{cos}}$ | 1.00 | 1.00 | 1.00 | 1.00 |
| $w_{\text{rec}}$ | 0.55 | 0.95 | 1.23 | 1.47 |
| $w_{\text{bm25}}$ | 0.93 | 0.53 | 0.21 | 0.61 |
| $w_{\text{anc}}$ | 0.52 | 1.38 | 0.25 | 2.64 |
| $w_{\text{fro}}$ | 0.01 | 0.18 | 0.33 | 0.02 |
| $w_{\text{anc2}}$ | 0.12 | 0.26 | 0.00 | 0.09 |
| $w_{\text{fro2}}$ | 0.01 | 0.02 | 0.15 | 0.01 |
| $w_{\text{cocite}}$ | 0.36 | 1.89 | 1.76 | 0.29 |
| $w_{\text{couple}}$ | 0.05 | 0.02 | 0.06 | 0.01 |
| $w_{\text{anc\_decay}}$ | 0.01 | 0.03 | 0.09 | 0.03 |
| $w_{\text{fro\_decay}}$ | 0.01 | 0.02 | 0.01 | 0.02 |
| $w_{\text{hub}}$ | 0.01 | 0.22 | 2.09 | 0.03 |

`survey` leans on what the core and its citers cite (`anc`, `cocite`), `frontier` on recent papers and away from old hubs (`rec`, `hub`), and `consensus` almost entirely on what the core cites (`anc`).

## Using It

You can run a recipe from Python, given the database and the graph export from [self-hosting](../mcp/self-hosting.md):

```python
from src.core.config import load_config
from src.core.embed import EmbeddingEndpoint, embed
from src.core.parse_graph_export import load_graph_export
from src.retrieve.recipe import build_pipeline, get_seed_limit, read_recipe

config = load_config("config.toml")
graph = load_graph_export(config["dataset"]["GRAPH_PATH"])
recipe = read_recipe("retrieval_recipes/survey.toml")
pipeline = build_pipeline(recipe, config["retrieve"], graph, config["database"]["PG_DEST"])
vector = embed(EmbeddingEndpoint.from_config(config), question)
pool = pipeline.build_pool(question, vector, get_seed_limit(config["retrieve"]), cap)
ranked = pipeline.score_pool(question, vector, pool, cap)
```

Every ranked paper carries its terms in `paper.signals`, which `search_papers` shows the agent as why each paper ranked. Passing a paper instead of a question swaps in that paper's stored embedding, so the paper sits at a cosine of 1 and the recipe is unchanged.
