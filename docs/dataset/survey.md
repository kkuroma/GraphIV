# GraphIV Surveys

GraphIV scores every paper's chance of being a literature review. The reviews' reference lists are the answer keys of the benchmarks, and the `survey` search mode is tuned on them.

## Title Filter

Filtering titles for words like "survey" or "review" finds fewer than one review in five, since 81% of reviews carry none of those words in their title. I used a model that reads the title and abstract instead.

## Gemma Teacher

Reviews are only 4.4% of arXiv, so a random sample holds too few of them to learn from. As such, I drew two equal piles of papers, one with a review word in the title and one without, and had Gemma 4 26B answer one question for each:

```
Title: {title}

{abstract}

Is this paper a literature review of a research area?
```

| Pile | Papers | Labeled Reviews |
| --- | --- | --- |
| Review word in the title | 12,002 | 4,913 (40.9%) |
| No review word | 11,998 | 374 (3.1%) |

As a sanity check, Qwen 3.6 35B and GLM 4.7 Flash relabeled 400 of them under the same prompt, and all three agreed on 92%.

## DistilBERT Student

A DistilBERT model trained on the 24,000 labels (19,200 train, 4,800 held out) scores every paper at 214 papers a second. On the held-out papers, weighted back to how often reviews appear on arXiv:

| Filter | Recall | Precision |
| --- | --- | --- |
| Survey labeler at 0.5 | **0.876** | 0.783 |
| Semantic Scholar's `Review` type | 0.699 | 0.446 |
| Title filter | 0.185 | 0.409 |
| OpenAlex's `review` type | 0.021 | 0.966 |

GraphIV's `survey_probability` column is the labeler's output, and a paper counts as a review from 0.5. The model, its settings, and the full evaluation are on [**HuggingFace**](https://huggingface.co/kkuroma/GraphIV-survey). The code is [`stage4_label_survey.py`](../../scripts/papers_preprocess/stage4_label_survey.py).

## Limitations

- There are no human labels here at all. Score measures agreement with Gemma.
- It only reads the title and abstract. If a review doesn't explicitly mention being a review there, it will be missed.
- It was trained on English arXiv papers only.
