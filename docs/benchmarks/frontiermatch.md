# FrontierMatch

FrontierMatch was designed to evaluate how well a retriever finds "rising" papers in a given field. It asks: given where an earlier review left a topic, what did a later review of the same topic pick up?

![The three benchmarks: each row is one review on a timeline, its references as dots, the answer in color, and the date cap the retriever is held to](../../assets/figures/paper-benchmarks.png)

## Building a Case

Reviews and their references are defined as in [SurveyMatch](surveymatch.md#building-a-case). A FrontierMatch case is two reviews in the same topic tree leaf, each with at least 25 references, the later one at most 190 days after the earlier one, at a cosine of at least 0.80 to each other:

| Field | Value |
| --- | --- |
| Question | Written by Gemma 4 26B from the earlier review alone |
| Answer | Papers the later review cites and the earlier one doesn't, from up to 730 days before the earlier review |
| Date cap | The later review's date |

A case is kept when its answer holds at least 10 papers.

## Cases

| Split | Cases |
| --- | --- |
| Train | 210 |
| Val | 101 |
| Test | 207 |
| **Total** | **518** |

The answer holds 32 papers at the median. The counts and splits work as in [SurveyMatch](surveymatch.md#cases), and `gap_days` and `cosine` give each case's gap and similarity between the two reviews.

## Scoring

Retrieve from GraphIV with every paper dated after `date_max` and both reviews removed, then report the share of the answer found in the top 20, 50, and 100.

```python
from datasets import load_dataset

test = load_dataset("kkuroma/GraphIV_benchmarks", "frontiermatch", split="test")
```

On the test split, all on the Nomic embedding:

| Method | R@20 | R@50 | R@100 |
| --- | --- | --- | --- |
| BM25 | 0.027 | 0.051 | 0.080 |
| Nomic cosine | 0.032 | 0.069 | 0.107 |
| GAR (citations) | 0.030 | 0.058 | 0.099 |
| PPR | 0.028 | 0.077 | 0.122 |
| **BoundedField** | **0.067** | **0.139** | **0.224** |

FrontierMatch is the hardest of the three, since its answers are recent papers that the rest of the field had little time to cite. The `frontier` search mode is tuned on its train split.

## Limitations

- Two reviews 190 days apart can differ for reasons other than the field moving, such as one author's taste.
- With 518 cases, the test split is small next to SurveyMatch's.
