# GraphIV: free, open, and reproducible deep research tool suite built on arXiv's citation graph

[![website](https://img.shields.io/badge/demo-graphiv.kuroma.dev-902020)](https://graphiv.kuroma.dev)
[![dataset](https://img.shields.io/badge/dataset-kkuroma%2FGraphIV-6048A0?logo=huggingface&logoColor=white)](https://huggingface.co/datasets/kkuroma/GraphIV)
[![benchmarks](https://img.shields.io/badge/dataset-GraphIV__benchmarks-6048A0?logo=huggingface&logoColor=white)](https://huggingface.co/datasets/kkuroma/GraphIV_benchmarks)
[![citation intent](https://img.shields.io/badge/model-citation%20intent-1F74A8?logo=huggingface&logoColor=white)](https://huggingface.co/kkuroma/GraphIV-citation-intent)
[![survey](https://img.shields.io/badge/model-survey-1F74A8?logo=huggingface&logoColor=white)](https://huggingface.co/kkuroma/GraphIV-survey)
[![license](https://img.shields.io/badge/license-AGPLv3-60504A)](LICENSE)

GraphIV ("graph" + arXiv) is a free and open source citation graph of almost all arXiv papers (3.2 million, updating) and 76.7 million resolved citations labeled by intent. This work presents the database, three scientific retrieval benchmarks derived from it, a citation-aware retriever called BoundedField, and a set of MCP tools that lets your CLI agent write cited literature reviews on top of all three.

![Deep research as multi-step semantic search against GraphIV, which retrieves through the citation graph, explains why papers cite each other, and saves a report only after every quote is checked](assets/figures/paper-teaser.png)

## Using GraphIV

You can use GraphIV with your favorite CLI agents as follows, completely free of charge. You'll need [uv](https://docs.astral.sh/uv/) installed. The first command adds the MCP server and the second copies the research skills into your agent.

```sh
# Claude Code
claude mcp add --scope user graphiv -- uvx --from "git+https://git.kuroma.dev/kkuroma/graphiv#subdirectory=packages/graphiv-mcp" graphiv-mcp --cli claude
uvx --from "git+https://git.kuroma.dev/kkuroma/graphiv#subdirectory=packages/graphiv-mcp" graphiv-mcp skills claude

# Codex
codex mcp add graphiv -- uvx --from "git+https://git.kuroma.dev/kkuroma/graphiv#subdirectory=packages/graphiv-mcp" graphiv-mcp --cli codex
uvx --from "git+https://git.kuroma.dev/kkuroma/graphiv#subdirectory=packages/graphiv-mcp" graphiv-mcp skills codex

# opencode, after adding the block below to your opencode.json
uvx --from "git+https://git.kuroma.dev/kkuroma/graphiv#subdirectory=packages/graphiv-mcp" graphiv-mcp skills opencode
```

```json
{ "mcp": { "graphiv": { "type": "local", "command": ["uvx", "--from", "git+https://git.kuroma.dev/kkuroma/graphiv#subdirectory=packages/graphiv-mcp", "graphiv-mcp", "--cli", "opencode"] } } }
```

Then ask your agent a research question, such as `/graphiv-research What are the current advancements in foundational medical image VLMs? Deep effort.` The public server holds no model, so the reading runs on your own agent's model, and a finished report stays online at [graphiv.kuroma.dev](https://graphiv.kuroma.dev) for 3 days. To update, clear the cached package with `uv cache clean graphiv-mcp`, rerun the skills command, and restart your agent. See [**public server documentation**](docs/mcp/public.md) for more details, including uninstalling.

For self-hosting GraphIV, see [**self-hosting documentation**](docs/mcp/self-hosting.md). I currently use Nix flakes to deploy it.

## Components

You can read the full paper [**here**](paper/main.pdf) and explore the full documentation tree [**here**](docs/README.md).

### Dataset

GraphIV was created with manageable incremental updates in mind. As an independent researcher with a single RTX 3090, I had to employ specific techniques to manage the dataset with my resource constraint. See [**dataset documentation**](docs/dataset/sources.md) for more details.

![GraphIV's corpus by year with its citation intents and topic tree, and the seven steps of labeling citation intent](assets/figures/paper-dataset.png)

The tables are on [**HuggingFace**](https://huggingface.co/datasets/kkuroma/GraphIV), free for non-commercial use, along with the two labelers that label every citation's intent and every paper's chance of being a literature review.

### Benchmarks

Built from arXiv's own citations are three benchmarks. These benchmarks all use real citation lists of survey papers with the following goals in mind:

| Benchmark | Underlying Question | # of Cases |
| --- | --- | --- |
| SurveyMatch | What does a review cite? | 6,109 |
| FrontierMatch | What did a review cite that an earlier review did not? | 518 |
| ConsensusMatch | What do three reviews of the same topic all cite? | 144 |

See [**benchmark documentation**](docs/benchmarks/surveymatch.md) for more details.

![The three benchmarks: each row is one review on a timeline, its references as dots, the answer in color, and the date cap the retriever is held to](assets/figures/paper-benchmarks.png)

### Literature Retrieval

Powering GraphIV is **BoundedField**, an LLM-free, citation-aware, and tunable retrieval algorithm that makes use of the citation graph to re-rank papers from traditional cosine retrieval. See [**retrieval documentation**](docs/retrieval/boundedfield.md) for more details.

BoundedField beat BM25, dense retrievers, a dedicated reranker, and two graph baselines (PPR and GAR) at 23 of 26 recall cutoffs. It's able to elevate a 475M-parameter embedder to outperform pure cosine similarity with a 27B-parameter embedder, all costing about 1 second of query time on CPU. See [**results**](docs/retrieval/results.md) for every baseline.

| Method | SurveyMatch R@200 | FrontierMatch R@50 | ConsensusMatch R@50 | AutoScholarQuery R@50 | SurGE R@200 |
| --- | --- | --- | --- | --- | --- |
| BM25 | 0.100 | 0.051 | 0.113 | 0.313 | 0.192 |
| Nomic cosine | 0.133 | 0.069 | 0.172 | 0.375 | 0.255 |
| PPR | 0.229 | 0.077 | 0.441 | 0.482 | 0.387 |
| **BoundedField** | **0.319** | **0.139** | **0.624** | **0.612** | **0.451** |

![Recall before and after BoundedField by embedder on all eight benchmarks, each refit on its embedder, with ScholarCatalyst's reported cosine recall as diamonds](assets/figures/paper-embedders.png)

### Using the MCP Server

GraphIV-MCP gives your agents six deep research tools:

| Tool | Function |
| --- | --- |
| `search_papers` | Finds the papers for a question with BoundedField |
| `recall_paper` | Finds the one paper you describe (e.g. "the paper that introduced LoRA") |
| `read_paper` | Reads a paper's full text and answers a question with exact quotes |
| `list_citations` | Lists who cites a paper, or what it cites, alongside reason |
| `trace_lineages` | Maps who extends, critiques, or compares against whom in a field |
| `save_report` | Performs mechanical checks that all quotes are cited from a read paper before saving |

You can either start a formal session with `start_session`, which opens a full report, at one of the three efforts (quick, standard, or deep) or simply call the tools standalone. See [graphiv.kuroma.dev](https://graphiv.kuroma.dev) for historical reports. See [**tools documentation**](docs/mcp/tools.md) for more details.

## Acknowledgments

Thank you to [arXiv](https://arxiv.org) for its open access. GraphIV is built on [arXiv's metadata snapshot on Kaggle](https://www.kaggle.com/datasets/Cornell-University/arxiv). I made use of [ar5iv](https://ar5iv.labs.arxiv.org) for historical HTML renders and Google Cloud Storage for PDFs. Thank you to Charin Polpanumas (CStorm125) for their assistance in generating the Qwen, Harrier and Nemotron embeddings.

| Model | Used For |
| --- | --- |
| [nomic-ai/nomic-embed-text-v2-moe](https://huggingface.co/nomic-ai/nomic-embed-text-v2-moe), served from [GGUF](https://huggingface.co/nomic-ai/nomic-embed-text-v2-moe-GGUF) | Primary Embedding |
| Wordslop-Qwen3.6-27B | Research Agent and the MCP Tools' Reader |
| [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) | Teacher model for both Labelers, the Topic Tree names, and the Benchmark questions |
| [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) and [zai-org/GLM-4.7-Flash](https://huggingface.co/zai-org/GLM-4.7-Flash) | Cross-checking the Survey Labeler's teacher labels |
| [distilbert/distilbert-base-uncased](https://huggingface.co/distilbert/distilbert-base-uncased) | Citation and Survey Labeler |

## License

| Component | License |
| --- | --- |
| Code in this repository | [AGPLv3](LICENSE) |
| Dataset and benchmarks | CC BY-NC 4.0. The columns from CC0 remain as such |
| Labelers | Apache 2.0 |

The code is AGPLv3 from the commit after `c484e9a`, and every commit up to and including `c484e9a` was released under GPLv3.

## Citation

```bibtex
@misc{graphiv2026,
  title={GraphIV: An Updated, Open Citation Intent Graph of arXiv for Citation-Aware Retrieval and Automated Research Agents},
  author={Thuwajit, KK},
  year={2026},
  howpublished={\url{https://git.kuroma.dev/kkuroma/graphiv}}
}
```
