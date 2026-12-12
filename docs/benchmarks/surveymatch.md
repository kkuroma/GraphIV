# SurveyMatch

SurveyMatch is the simplest of the three benchmarks. It simply asks: given a research question, what do reviewers of that question cite for their literature reviews?

![The three benchmarks: each row is one review on a timeline, its references as dots, the answer in color, and the date cap the retriever is held to](../../assets/figures/paper-benchmarks.png)

## Building a Case

All three benchmarks are built from GraphIV's reviews. A review is a paper the [survey labeler](../dataset/survey.md) scores at 0.95 or above (where its precision is 0.937) that also sits in a leaf of the topic tree. Its references are the papers it cites that resolve to GraphIV and came out before it.

A SurveyMatch case is one review with at least 100 references:

| Field | Value |
| --- | --- |
| Question | Written by Gemma 4 26B from the review's title and abstract, without naming any system, dataset, or author |
| Answer | The review's references |
| Date cap | The review's date |

## Cases

| Split | Cases |
| --- | --- |
| Train | 3,665 |
| Val | 1,215 |
| Test | 1,229 |
| **Total** | **6,109** |

The answer holds 150 papers at the median. The counts are from the 2026-10-22 release, and every release since mines every case that exists at its date, with no sample cap. A case's split is a hash of its sorted anchor ids under the seed 69420, so a newer release only adds cases and never moves an existing one.

## Scoring

Retrieve from GraphIV with every paper dated after `date_max` and the review itself removed, then report the share of the answer found in the top 100, 200, and 500.

```python
from datasets import load_dataset

test = load_dataset("kkuroma/GraphIV_benchmarks", "surveymatch", split="test")
```

On the test split, all on the Nomic embedding:

| Method | R@100 | R@200 | R@500 |
| --- | --- | --- | --- |
| BM25 | 0.066 | 0.100 | 0.162 |
| Nomic cosine | 0.087 | 0.133 | 0.212 |
| GAR (citations) | 0.090 | 0.147 | 0.275 |
| PPR | 0.143 | 0.229 | 0.375 |
| **BoundedField** | **0.216** | **0.319** | **0.475** |

The `survey` search mode is tuned on SurveyMatch's train split. The columns are on [**HuggingFace**](https://huggingface.co/datasets/kkuroma/GraphIV_benchmarks), and the code is [`stage2_export_benchmarks.py`](../../scripts/export/stage2_export_benchmarks.py).

## Limitations

- The answer is one author's selection. Two reviews of the same topic written within 3 months agree at a recall of 0.265, so a higher recall past a point means matching that author more than the field. FrontierMatch and ConsensusMatch were created to address this.
- Every answer is a paper a review already cited, so a paper too new to be cited can never be an answer.
- About 6% of the papers the survey labeler accepts at 0.95 are not reviews.
