# External Benchmarks

Besides my own three, I scored BoundedField on the following existing benchmarks:

| Benchmark | Cases | Scored At |
| --- | --- | --- |
| PaSa's AutoScholarQuery | 29,886 train, 901 val, and 899 test queries | R@20, R@50, R@100 |
| PaSa's RealScholarQuery | 49 queries | R@20, R@50, R@100 |
| SurGE | 193 surveys, matched by title as SurGE carries no arXiv ids | R@100, R@200, R@500 |
| ScholarCatalyst | 207 core and 687 subfield queries, scored inside its own corpus | nDCG@20, R@5, R@20, R@100 |

PaSa's queries are kept when all their answers are in GraphIV. SurGE has no train split, so it runs the `survey` recipe, and the `focused` recipe is tuned on AutoScholarQuery. The baselines are described in [**results**](../retrieval/results.md#baselines).

## PaSa and SurGE

PaSa's reported runs search Google rather than GraphIV, and were copied from its paper rather than rerun.

| Method | AutoScholarQuery R@20 | R@50 | R@100 | RealScholarQuery R@20 | R@50 | R@100 | SurGE R@100 | R@200 | R@500 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BM25 | 0.238 | 0.313 | 0.376 | 0.169 | 0.255 | 0.317 | 0.150 | 0.192 | 0.258 |
| SPECTER2 | 0.120 | 0.177 | 0.220 | 0.101 | 0.152 | 0.226 | 0.184 | 0.245 | 0.338 |
| SciNCL | 0.118 | 0.174 | 0.225 | 0.104 | 0.181 | 0.253 | 0.180 | 0.239 | 0.337 |
| Nomic cosine | 0.278 | 0.375 | 0.439 | 0.270 | 0.377 | 0.477 | 0.199 | 0.255 | 0.347 |
| OpenScholar rerank | 0.298 | 0.387 | 0.452 | 0.241 | 0.383 | 0.488 | 0.174 | 0.233 | 0.341 |
| GAR (similarity) | 0.299 | 0.391 | 0.463 | 0.242 | 0.384 | 0.478 | 0.178 | 0.237 | 0.361 |
| GAR (citations) | 0.307 | 0.405 | 0.481 | 0.246 | 0.391 | 0.502 | 0.187 | 0.264 | 0.423 |
| PPR | 0.394 | 0.482 | 0.518 | 0.253 | 0.395 | 0.491 | 0.266 | 0.387 | 0.566 |
| BoundedField (Nomic) | 0.499 | 0.612 | 0.681 | 0.241 | 0.415 | 0.526 | 0.354 | 0.451 | 0.607 |
| BoundedField (Nemotron 8B) | **0.597** | **0.699** | **0.762** | **0.337** | **0.576** | **0.710** | **0.394** | **0.510** | **0.660** |
| *Reported by PaSa* | | | | | | | | | |
| Google | 0.157 | 0.189 | 0.202 | 0.183 | 0.234 | 0.254 | | | |
| Google Scholar | 0.061 | 0.097 | 0.113 | 0.151 | 0.215 | 0.281 | | | |
| Google with GPT-4o | 0.192 | 0.245 | 0.268 | 0.202 | 0.257 | 0.295 | | | |
| PaSa-7b | 0.530 | 0.633 | 0.695 | 0.580 | 0.656 | 0.693 | | | |
| PaSa-7b-ensemble | 0.533 | 0.639 | 0.710 | 0.599 | 0.688 | 0.728 | | | |

On AutoScholarQuery, BoundedField on Nomic came within 0.031 of PaSa-7b, an LLM agent trained with reinforcement learning, at every cutoff, and on Nemotron 8B it led PaSa-7b-ensemble with 0.597 against 0.533 at R@20. PaSa still did best on RealScholarQuery at R@20 and R@50.

## ScholarCatalyst

Scored inside the benchmark's own corpus. Each of my cells scores every answer, then in parentheses only the answers on arXiv, as GraphIV holds no other papers: 604 of the 661 core answers and 3,904 of the 4,184 subfield answers are on arXiv. The reported rows were copied from ScholarCatalyst's Table 3 and not rerun.

| Method | Core nDCG@20 | R@5 | R@20 | R@100 | Subfield nDCG@20 | R@5 | R@20 | R@100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BM25 | 0.170 (0.180) | 0.139 (0.150) | 0.234 (0.251) | 0.396 (0.428) | 0.213 (0.225) | 0.126 (0.139) | 0.268 (0.291) | 0.473 (0.513) |
| SPECTER2 | 0.095 (0.103) | 0.070 (0.081) | 0.147 (0.164) | 0.289 (0.316) | 0.139 (0.150) | 0.082 (0.093) | 0.175 (0.197) | 0.346 (0.382) |
| SciNCL | 0.135 (0.145) | 0.110 (0.119) | 0.197 (0.218) | 0.357 (0.388) | 0.162 (0.174) | 0.098 (0.113) | 0.195 (0.217) | 0.382 (0.417) |
| Nomic cosine | 0.204 (0.219) | 0.168 (0.183) | 0.295 (0.321) | 0.405 (0.443) | 0.247 (0.263) | 0.148 (0.166) | 0.300 (0.331) | 0.514 (0.557) |
| PPR | 0.189 (0.201) | 0.155 (0.168) | 0.305 (0.328) | 0.440 (0.483) | 0.250 (0.267) | 0.150 (0.167) | 0.331 (0.364) | 0.529 (0.575) |
| BoundedField (Nomic) | 0.220 (0.237) | 0.189 (0.208) | 0.309 (0.336) | 0.556 (0.605) | 0.306 (0.324) | 0.195 (0.213) | 0.375 (0.408) | 0.618 (0.665) |
| BoundedField (Nemotron 8B) | **0.304** (0.324) | **0.241** (0.264) | **0.440** (0.476) | **0.645** (0.702) | **0.391** (0.414) | **0.255** (0.279) | **0.465** (0.505) | **0.703** (0.761) |
| *Reported by ScholarCatalyst* | | | | | | | | |
| BM25 | 0.16 | 0.12 | 0.23 | 0.39 | 0.21 | 0.12 | 0.26 | 0.45 |
| LateOn 0.1B | 0.16 | 0.12 | 0.24 | 0.37 | 0.27 | 0.16 | 0.33 | 0.55 |
| SPECTER2 | 0.13 | 0.10 | 0.20 | 0.38 | 0.18 | 0.11 | 0.23 | 0.42 |
| OpenScholar | 0.16 | 0.13 | 0.23 | 0.40 | 0.19 | 0.12 | 0.24 | 0.46 |
| Qwen3-Emb-4B | 0.25 | 0.18 | 0.39 | 0.59 | 0.35 | 0.21 | 0.44 | 0.69 |
| Qwen3-Emb-8B | 0.26 | 0.21 | 0.37 | 0.58 | 0.41 | 0.25 | 0.51 | 0.73 |
| Gemini-Emb-2 | 0.27 | 0.21 | 0.38 | 0.62 | 0.38 | 0.24 | 0.46 | 0.70 |
| ReasonEmbed | 0.23 | 0.18 | 0.33 | 0.53 | 0.33 | 0.19 | 0.40 | 0.65 |
| Inf-Retriever-v1-Pro | 0.26 | 0.20 | 0.37 | 0.53 | 0.31 | 0.19 | 0.38 | 0.63 |
| GPT-4.1 + tool-calling agent | 0.25 | 0.19 | 0.37 | 0.60 | 0.37 | 0.24 | 0.43 | 0.70 |
| o3 + deep research agent | 0.24 | 0.21 | 0.33 | 0.59 | 0.33 | 0.22 | 0.38 | 0.69 |

On Nemotron 8B, BoundedField led every reported system on the core queries at all four metrics, with 0.440 at R@20 against 0.39 for Qwen3-Emb-4B and 0.37 and 0.33 for the GPT-4.1 and o3 agents. Qwen3-Emb-8B still did best on the subfield queries at nDCG@20, R@20, and R@100.

## Limitations

- The reported rows of PaSa and ScholarCatalyst were copied from their papers and not rerun.
- PaSa's reported systems search Google, a different corpus from GraphIV.
