# GraphIV Documentation

New here? Start with [**using the public server**](mcp/public.md). The full paper is [here](../paper/main.pdf).

## GraphIV-MCP

| Page | Covers |
| --- | --- |
| [Public Server](mcp/public.md) | Installing GraphIV in Claude Code, Codex, or opencode, asking questions, and uninstalling |
| [Tools](mcp/tools.md) | The six tools, sessions and effort, the mechanical check, the citation graph, and the test runs |
| [Self-Hosting](mcp/self-hosting.md) | Running the database, the tools, the website, and the manager on your own machine |

## Dataset

| Page | Covers |
| --- | --- |
| [Sources](dataset/sources.md) | Where GraphIV's raw data comes from |
| [Citations](dataset/citation.md) | Extracting and resolving citations, and labeling their intent |
| [Surveys](dataset/survey.md) | The survey labeler |
| [Papers](dataset/papers.md) | Embeddings and the topic tree |
| [Releases](dataset/release.md) | What gets released, where, and how versions are named |

## Benchmarks

| Page | Covers |
| --- | --- |
| [SurveyMatch](benchmarks/surveymatch.md) | What does a review cite? |
| [FrontierMatch](benchmarks/frontiermatch.md) | What did a review cite that an earlier review did not? |
| [ConsensusMatch](benchmarks/consensusmatch.md) | What do three reviews of the same topic all cite? |
| [External Benchmarks](benchmarks/external.md) | PaSa, SurGE, and ScholarCatalyst |

## Retrieval

| Page | Covers |
| --- | --- |
| [BoundedField](retrieval/boundedfield.md) | The pool, the citation walks, the bounded terms, and the score |
| [Recipes](retrieval/recipes.md) | The four search modes, their tuned exponents, and using a recipe from Python |
| [Results](retrieval/results.md) | Every baseline, the embedder comparison, ablations, and cost |
