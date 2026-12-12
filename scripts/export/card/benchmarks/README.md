---
license: cc-by-nc-4.0
pretty_name: GraphIV Benchmarks
language:
- en
size_categories:
- 1K<n<10K
task_categories:
- text-retrieval
tags:
- arxiv
- literature-review
- scientific-retrieval
- information-retrieval
configs:
- config_name: surveymatch
  data_files:
  - split: train
    path: surveymatch/train.parquet
  - split: validation
    path: surveymatch/val.parquet
  - split: test
    path: surveymatch/test.parquet
  default: true
- config_name: frontiermatch
  data_files:
  - split: train
    path: frontiermatch/train.parquet
  - split: validation
    path: frontiermatch/val.parquet
  - split: test
    path: frontiermatch/test.parquet
- config_name: consensusmatch
  data_files:
  - split: train
    path: consensusmatch/train.parquet
  - split: validation
    path: consensusmatch/val.parquet
  - split: test
    path: consensusmatch/test.parquet
---

# GraphIV Benchmarks

![The three benchmarks, their splits and their answers](benchmarks.png)

## Motivation

Existing literature search benchmarks like LitSearch often match a query to a list of a few papers. As many research questions can be answered using a cohort of papers that often complement each other, I find existing benchmarks lacking for automated research agents. As such, I built three benchmarks using real citations from arXiv's own papers. Every case was created from [GraphIV](https://huggingface.co/datasets/kkuroma/GraphIV), and every id in it is an arXiv id in that corpus.

A version number is specified by the date of the latest paper in GraphIV itself. This is `GraphIV-benchmarks-{{cutoff}}`.

## The Benchmarks

This repository presents three benchmarks. We first determine survey papers using [a fine-tuned DistilBERT model](https://huggingface.co/kkuroma/GraphIV-survey), and use these papers as anchor to derive each case's answer key. A case's research question was written by Gemma-4-26B without mentioning any system, dataset, or author.

### SurveyMatch

SurveyMatch is the simplest of the three benchmarks. It simply asks: given a research question, what do reviewers of that question cite for their literature reviews.

![How a SurveyMatch case is built](benchmarks-surveymatch.png)

### FrontierMatch

FrontierMatch was designed to evaluate how well a retriever finds "rising" papers in a given field. For each research question, two reviews of the same topic at most 190 days apart are retrieved, and papers cited by the later (and not former) of the two are labeled as "rising frontier" in the dataset.

![How a FrontierMatch case is built](benchmarks-frontiermatch.png)

### ConsensusMatch

ConsensusMatch asks what every review of a field agrees on. For each research question, three reviews of the same topic released within 190 days of each other are retrieved, and only the papers all three of them cite, published before the first of the three, are labeled as the answer. These answers are small, 9 papers at the median.

![How a ConsensusMatch case is built](benchmarks-consensusmatch.png)

### Splits

The split is a hash of each case's sorted anchor ids under the seed 69420, so a case keeps its split whatever else is mined, and anyone can recompute it from `anchors`.

{{counts}}

## Downloading and Scoring

```python
from datasets import load_dataset

test = load_dataset("kkuroma/GraphIV_benchmarks", "frontiermatch", split="test")
```

To score a case, retrieve from the GraphIV corpus with every paper dated after `date_max` and every paper in `anchors` removed, then report the share of `citations` found in the top $k$. The GraphIV paper reports SurveyMatch at R@100, R@200 and R@500, and FrontierMatch and ConsensusMatch at R@20, R@50 and R@100.

## Columns

| Column | Type | Holds |
| --- | --- | --- |
| `case_id` | string | The anchors joined by `_` |
| `split` | string | train, val or test |
| `query_text` | string | The question the case asks |
| `query_drafter` | string | The model that wrote it |
| `date_max` | date | The latest date a retrieved paper may carry: the review's date, the later review's for frontiermatch, the first review's for consensusmatch |
| `anchors` | list of string | The case's own reviews, which a retriever must never return |
| `anchor_titles` | list of string | |
| `anchor_dates` | list of date | |
| `anchor_survey_probability` | list of float | The survey labeler's score for each anchor |
| `citations` | list of string | The answer |
| `n_citations` | int | |
| `headline_k` | int | The cutoff the release was first scored at, which the paper replaces with the three cutoffs above |
| `topic_l0`, `topic_l1`, `topic_l2` | int | The case's field, subfield and topic in the topic tree |
| `topic_l0_name`, `topic_l1_name`, `topic_l2_name` | string | |
| `split_group` | string | The case's subfield, as `topic_l0.topic_l1` |
| `gap_days`, `cosine` | int, float | frontiermatch only, the gap and the similarity between the two reviews |

## Limitations

These benchmarks reward works that are already being noticed and cited and does not take in account of papers too new to be cited. They also treat an author's selection as ground truth. As reviews written on the same topic within 3 months agree at a recall of 0.265, a higher specific-case recall means matching that author's own selection than the field's. FrontierMatch and ConsensusMatch were thus created to address this point.

The code that constructed these benchmarks can be found at [git.kuroma.dev/kkuroma/graphiv](https://git.kuroma.dev/kkuroma/graphiv), licensed as AGPLv3.
