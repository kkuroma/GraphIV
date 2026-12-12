# ConsensusMatch

ConsensusMatch asks what every review of a field agrees on: given a research question, which papers do three reviews of the same topic all cite?

![The three benchmarks: each row is one review on a timeline, its references as dots, the answer in color, and the date cap the retriever is held to](../../assets/figures/paper-benchmarks.png)

## Building a Case

Reviews and their references are defined as in [SurveyMatch](surveymatch.md#building-a-case). A ConsensusMatch case is three reviews in the same topic tree leaf, each with at least 25 references, all within 190 days, with every pair at a cosine of at least 0.75:

| Field | Value |
| --- | --- |
| Question | Written by Gemma 4 26B from the three reviews |
| Answer | Papers all three reviews cite, from on or before the first review's date |
| Date cap | The first review's date |

A case is kept when its answer holds at least 5 papers.

## Cases

| Split | Cases |
| --- | --- |
| Train | 58 |
| Val | 13 |
| Test | 73 |
| **Total** | **144** |

The answer holds 9 papers at the median. The counts and splits work as in [SurveyMatch](surveymatch.md#cases).

## Scoring

Retrieve from GraphIV with every paper dated after `date_max` and all three reviews removed, then report the share of the answer found in the top 20, 50, and 100.

```python
from datasets import load_dataset

test = load_dataset("kkuroma/GraphIV_benchmarks", "consensusmatch", split="test")
```

On the test split, all on the Nomic embedding:

| Method | R@20 | R@50 | R@100 |
| --- | --- | --- | --- |
| BM25 | 0.058 | 0.113 | 0.167 |
| Nomic cosine | 0.096 | 0.172 | 0.257 |
| GAR (citations) | 0.076 | 0.167 | 0.254 |
| PPR | 0.274 | 0.441 | 0.556 |
| **BoundedField** | **0.441** | **0.624** | **0.731** |

What three reviews all cite tends to be the field's foundations, which is why the citation-walking methods lead here by the widest margin. The `consensus` search mode is tuned on its train split.

## Limitations

- With 144 cases and 13 in validation, it is the smallest of the three.
- Agreement between three reviews favors old, heavily cited papers, so it says little about new work.
