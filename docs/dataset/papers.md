# GraphIV Papers

Every paper in GraphIV carries an embedding and a place in a topic tree, alongside its arXiv metadata and [survey probability](survey.md).

## Embeddings

By default, every title and abstract is embedded by [nomic-embed-text-v2-moe](https://huggingface.co/nomic-ai/nomic-embed-text-v2-moe) into 768 dimensions, cut at 512 tokens. On one RTX 3090, that's 185 papers a second, or about 5 hours for all of GraphIV. The code is [`stage3_embed_papers.py`](../../scripts/papers_preprocess/stage3_embed_papers.py).

The embedder is off the shelf by design, so you can swap it. The 2026-10-01 release was also embedded with seven other open embedders from 0.6B to 27B parameters:

| Embedder | Sizes |
| --- | --- |
| Qwen3-Embedding | 0.6B, 4B, 8B |
| Harrier-OSS-v1 | 0.6B, 27B |
| Nemotron-3-Embed | 1B, 8B |

[**Results**](../retrieval/results.md#over-off-the-shelf-embedders) compares them under BoundedField:

![Recall before and after BoundedField by embedder on all eight benchmarks, each refit on its embedder, with ScholarCatalyst's reported cosine recall as diamonds](../../assets/figures/paper-embedders.png)

## Topic Tree

![GraphIV's corpus by year with its citation intents and topic tree, and the seven steps of labeling citation intent](../../assets/figures/paper-dataset.png)

Each embedding is projected to 50 dimensions with UMAP, then clustered with $k$-means three times at $k = 16$:

| Level | Count | Column |
| --- | --- | --- |
| Field | 16 | `name_0` |
| Subfield | 256 | `name_1` |
| Topic | 4,096 | `name_2` |

Gemma 4 26B names each node from the ten children nearest its centroid, or the ten papers for a topic. The tree is refit on every rebuild, so a topic's id can change between releases. The code is in [`scripts/topic_tree_creation/`](../../scripts/topic_tree_creation/README.md).
