# BoundedField Results

BoundedField beat BM25, dense retrievers, a dedicated reranker, and two graph baselines at 23 of 26 recall cutoffs, at about one second per query on a CPU. The experiments behind every number here are in [`benchmarks/`](../../benchmarks/README.md).

## Baselines

Every baseline saw what BoundedField saw: the titles and abstracts of the same frozen corpus, cut to papers dated on or before the case's cap, with the case's anchors removed, each returning its top 1,000 papers. Every method uses the Nomic embedding unless named, and BoundedField runs the recipe of each benchmark's mode: `survey` on SurveyMatch and SurGE, `frontier` and `consensus` on their own, and `focused` on PaSa and ScholarCatalyst.

| Baseline | Setting |
| --- | --- |
| BM25 | `bm25s` at its default parameters over title and abstract, English Snowball stemmer and stop words |
| SPECTER2 | `allenai/specter2_base` with the proximity adapter for papers and `adhoc_query` for questions |
| SciNCL | `malteos/scincl`, a question encoded as any other text |
| Nomic cosine | The database's HNSW index with `ef_search` at 1,000, the first pool BoundedField starts from |
| OpenScholar rerank | The OpenScholar reranker rescoring the top 1,000 of Nomic cosine |
| GAR | Graph-based adaptive reranking with the same reranker, neighbors by Nomic cosine (similarity) or by GraphIV's citations |
| PPR | Personalized PageRank over the same pool the `survey` recipe scores, its damping, teleport and direction picked per benchmark on train cases |

## Proposed Benchmarks

On the test splits of [SurveyMatch](../benchmarks/surveymatch.md), [FrontierMatch](../benchmarks/frontiermatch.md), and [ConsensusMatch](../benchmarks/consensusmatch.md):

| Method | SurveyMatch R@100 | R@200 | R@500 | FrontierMatch R@20 | R@50 | R@100 | ConsensusMatch R@20 | R@50 | R@100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BM25 | 0.066 | 0.100 | 0.162 | 0.027 | 0.051 | 0.080 | 0.058 | 0.113 | 0.167 |
| SPECTER2 | 0.037 | 0.057 | 0.097 | 0.018 | 0.038 | 0.056 | 0.037 | 0.073 | 0.120 |
| SciNCL | 0.059 | 0.093 | 0.158 | 0.023 | 0.047 | 0.077 | 0.082 | 0.148 | 0.233 |
| Nomic cosine | 0.087 | 0.133 | 0.212 | 0.032 | 0.069 | 0.107 | 0.096 | 0.172 | 0.257 |
| OpenScholar rerank | 0.083 | 0.130 | 0.217 | 0.028 | 0.055 | 0.093 | 0.070 | 0.151 | 0.220 |
| GAR (similarity) | 0.085 | 0.135 | 0.235 | 0.029 | 0.056 | 0.094 | 0.073 | 0.159 | 0.238 |
| GAR (citations) | 0.090 | 0.147 | 0.275 | 0.030 | 0.058 | 0.099 | 0.076 | 0.167 | 0.254 |
| PPR | 0.143 | 0.229 | 0.375 | 0.028 | 0.077 | 0.122 | 0.274 | 0.441 | 0.556 |
| BoundedField (Nomic) | 0.216 | 0.319 | 0.475 | 0.067 | 0.139 | 0.224 | 0.441 | 0.624 | 0.731 |
| BoundedField (Nemotron 8B) | **0.246** | **0.363** | **0.529** | **0.073** | **0.158** | **0.244** | **0.488** | **0.673** | **0.797** |

BoundedField on Nomic beat PPR, the strongest baseline, at every cutoff here. At R@100, that's 0.216 against 0.143 on SurveyMatch, 0.224 against 0.122 on FrontierMatch, and 0.731 against 0.556 on ConsensusMatch. Dense scientific retrievers trailed plain cosine, and the reranker and GAR gained at most 0.08 over it. The external benchmarks are in [**external benchmarks**](../benchmarks/external.md).

## Over Off-the-Shelf Embedders

![Recall before and after BoundedField by embedder on all eight benchmarks, each refit on its embedder, with ScholarCatalyst's reported cosine recall as diamonds](../../assets/figures/paper-embedders.png)

BoundedField raised recall over cosine search for 56 of the 64 pairs of embedder and benchmark. Under BoundedField, the 475M-parameter Nomic embedder outscored cosine search with every other embedder up to Harrier 27B, with 0.319 against 0.205 at R@200 on SurveyMatch. The two gains add up: scaling the embedder from Nomic to Harrier 27B raised cosine recall on SurveyMatch by 0.073, BoundedField over Nomic alone raised it by 0.187, and BoundedField still raised Harrier 27B's by 0.157.

The recipes also carry over between embedders. Fit on Nomic and applied unchanged, they still beat cosine in 50 of the 64 pairs, and all 14 losses were on RealScholarQuery and ScholarCatalyst, whose queries ask for specific papers a stronger embedder already ranks high. Italics mark a BoundedField cell below that embedder's cosine search:

| Embedder | SurveyMatch R@200 | FrontierMatch R@50 | ConsensusMatch R@50 | AutoSQ R@50 | RealSQ R@50 | SurGE R@200 | SC core R@20 | SC subfield R@20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| *Cosine search* | | | | | | | | |
| Nomic 0.5B | 0.132 | 0.068 | 0.170 | 0.379 | 0.377 | 0.253 | 0.293 | 0.298 |
| Qwen3 0.6B | 0.149 | 0.068 | 0.243 | 0.423 | 0.411 | 0.295 | 0.301 | 0.335 |
| Harrier 0.6B | 0.160 | 0.078 | 0.232 | 0.423 | 0.434 | 0.326 | 0.326 | 0.373 |
| Nemotron 1B | 0.141 | 0.069 | 0.185 | 0.455 | 0.453 | 0.271 | 0.314 | 0.365 |
| Qwen3 4B | 0.183 | 0.085 | 0.283 | 0.548 | 0.533 | 0.374 | 0.378 | 0.423 |
| Qwen3 8B | 0.194 | 0.094 | 0.308 | 0.569 | 0.509 | 0.399 | 0.356 | 0.464 |
| Nemotron 8B | 0.198 | 0.090 | 0.278 | 0.582 | 0.553 | 0.374 | 0.401 | 0.432 |
| Harrier 27B | 0.205 | 0.096 | 0.321 | 0.578 | 0.547 | 0.387 | 0.380 | 0.473 |
| *BoundedField, Nomic's recipes* | | | | | | | | |
| Nomic 0.5B | 0.319 | 0.140 | 0.622 | 0.613 | 0.412 | 0.450 | 0.308 | 0.375 |
| Qwen3 0.6B | 0.331 | 0.145 | 0.639 | 0.637 | *0.389* | 0.457 | 0.331 | 0.380 |
| Harrier 0.6B | 0.337 | 0.152 | 0.635 | 0.624 | *0.382* | 0.471 | *0.316* | 0.382 |
| Nemotron 1B | 0.329 | 0.144 | 0.641 | 0.627 | 0.457 | 0.452 | 0.350 | 0.414 |
| Qwen3 4B | 0.350 | 0.155 | 0.654 | 0.664 | *0.429* | 0.483 | *0.371* | *0.412* |
| Qwen3 8B | 0.352 | 0.156 | 0.670 | 0.674 | *0.423* | 0.490 | *0.337* | *0.410* |
| Nemotron 8B | 0.360 | 0.157 | 0.678 | 0.680 | *0.473* | 0.492 | *0.389* | 0.435 |
| Harrier 27B | 0.358 | 0.158 | 0.679 | 0.664 | *0.400* | 0.492 | *0.349* | *0.403* |
| *BoundedField, refit recipes* | | | | | | | | |
| Nomic 0.5B | 0.319 | 0.140 | 0.622 | 0.613 | 0.412 | 0.450 | 0.308 | 0.375 |
| Qwen3 0.6B | 0.331 | 0.141 | 0.619 | 0.646 | *0.371* | 0.457 | 0.315 | 0.368 |
| Harrier 0.6B | 0.337 | 0.149 | 0.629 | 0.638 | *0.386* | 0.484 | *0.313* | 0.387 |
| Nemotron 1B | 0.330 | 0.147 | 0.630 | 0.635 | 0.457 | 0.453 | 0.358 | 0.410 |
| Qwen3 4B | 0.351 | 0.153 | 0.640 | 0.674 | *0.533* | 0.496 | 0.407 | 0.447 |
| Qwen3 8B | 0.353 | 0.153 | 0.657 | 0.690 | *0.498* | 0.496 | 0.383 | *0.457* |
| Nemotron 8B | 0.363 | 0.158 | 0.673 | 0.699 | 0.576 | 0.510 | 0.440 | 0.465 |
| Harrier 27B | 0.362 | 0.153 | 0.675 | 0.696 | *0.499* | 0.505 | 0.396 | *0.471* |

AutoSQ, RealSQ, and SC stand for AutoScholarQuery, RealScholarQuery, and ScholarCatalyst.

## Ablations

Each tuned recipe was rerun on its own benchmark's test split with one term removed, every other exponent kept as tuned. The change in parentheses is the mean paired difference per case. The last four rows keep only `cos` and `anc`, score the expanded pool by cosine alone, apply the tuned exponents without the citation hop, and order the cosine pool by cosine with no scorer.

| Variant | SurveyMatch R@200 | FrontierMatch R@50 | ConsensusMatch R@50 |
| --- | --- | --- | --- |
| Tuned recipe | 0.319 | 0.139 | 0.624 |
| Without `rec` | 0.313 (-0.006) | 0.116 (-0.023) | 0.548 (-0.076) |
| Without `bm25` | 0.317 (-0.002) | 0.140 (+0.001) | 0.608 (-0.016) |
| Without `anc` | 0.295 (-0.024) | 0.140 (+0.001) | 0.100 (-0.524) |
| Without `fro` | 0.318 (-0.001) | 0.144 (+0.005) | 0.623 (-0.001) |
| Without `anc2` | 0.319 (-0.000) | 0.139 (+0.000) | 0.635 (+0.011) |
| Without `fro2` | 0.319 (-0.000) | 0.140 (+0.001) | 0.623 (-0.001) |
| Without `cocite` | 0.296 (-0.023) | 0.076 (-0.063) | 0.627 (+0.003) |
| Without `couple` | 0.319 (+0.000) | 0.139 (-0.000) | 0.624 (+0.000) |
| Without `anc_decay` | 0.319 (+0.000) | 0.141 (+0.001) | 0.625 (+0.001) |
| Without `fro_decay` | 0.319 (-0.000) | 0.139 (-0.000) | 0.625 (+0.002) |
| Without `hub` | 0.319 (-0.001) | 0.138 (-0.001) | 0.624 (+0.001) |
| `cos` and `anc` only | 0.283 (-0.036) | 0.070 (-0.069) | 0.517 (-0.107) |
| `cos` only, expanded pool | 0.132 (-0.187) | 0.069 (-0.071) | 0.171 (-0.453) |
| Tuned exponents, cosine pool | 0.276 (-0.043) | 0.136 (-0.003) | 0.551 (-0.072) |
| Cosine, no scorer | 0.133 (-0.186) | 0.069 (-0.070) | 0.172 (-0.451) |

`anc`, `cocite`, and the citation hop matter most, because what a review cites is largely what the papers closest to the question cite. That's found by walking the citation graph, not by semantic similarity. The exception is `hub`, FrontierMatch's largest exponent at 2.09, whose removal changes nothing, likely because `rec` already pushes down the old, heavily cited papers it penalizes.

## Cost

BoundedField took about one second per query against 0.67 seconds for PPR on the same pool and 0.41 for cosine search, on a Ryzen 7 7700X with no GPU in the scoring. The citation graph is a CSR export of flat arrays that loads once per process.
