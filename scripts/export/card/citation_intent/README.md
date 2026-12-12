---
license: apache-2.0
language:
- en
library_name: transformers
pipeline_tag: text-classification
base_model: distilbert/distilbert-base-uncased
datasets:
- kkuroma/GraphIV
metrics:
- f1
- accuracy
tags:
- arxiv
- citation-intent
- knowledge-distillation
- scientometrics
---

# GraphIV's Citation Labeler

This repository contains the DistilBERT model that labels the intents for citations in [GraphIV](https://huggingface.co/datasets/kkuroma/GraphIV). As there were no existing datasets with this many intents and paper count, this repo also discusses how the labels were created while minimizing human effort. About 1000 hand-labeled citations were enough to label {{citations_labeled}}.

![Citation Intent Labeler](citation-labeler.png)

## Intended use

This labeler expects citations as a tuple of the heading of section it was in and the actual citation sentence. The actual citation is replaced with `[CITE]`. Other citations in the sentence remain as is, and an empty heading was replaced with `(unknown)` in training.

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

repo = "kkuroma/GraphIV-citation-intent"
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoModelForSequenceClassification.from_pretrained(repo).eval()

sections = ["2 Related Work", "4.2 Implementation Details", "1 Introduction"]
sentences = [
    "However, [CITE] fails on long documents, since its attention grows quadratically with length.",
    "We use AdamW [CITE] as the optimizer with a learning rate of 1e-4.",
    "Inspired by [CITE], we propose a retrieval model that reads the citation graph.",
]
batch = tokenizer(sections, sentences, truncation=True, max_length=256, padding=True, return_tensors="pt")
with torch.no_grad():
    probs = model(**batch).logits.softmax(-1)
score, index = probs.max(-1)
for i, p in zip(index.tolist(), score.tolist()):
    print(model.config.id2label[i], f"{p:.3f}")
```

```
critiques 0.995
uses 0.996
motivates 0.994
```

| Intent | Description |
|---|---|
| `background` | General context or related work |
| `uses` | Applies its method or data without obvious modification |
| `compares` | Compares the results between papers |
| `critiques` | Mentions a flaw, limitation, or disagreement |
| `extends` | Builds on, generalizes, or modifies the paper |
| `motivates` | Mentions being inspired by a paper |

GraphIV's `intent_score` column is the top softmax probability, as `score` above.

## Method

![The teacher's prompt evolved on the ground truth and applied to a sample, then distilled into DistilBERT](citation-labeling-pipeline.png)

GraphIV labels every citation between arXiv papers. With over {{citations_millions}} million of them, the labeler has to be lightweight enough to run over all of them on a single 3090. As such, I employed a 3 tier system: human labels, a Gemma teacher, and a DistilBERT student. I then labeled the full dataset using the student. The code is in [`scripts/citation_labeler`](https://git.kuroma.dev/kkuroma/graphiv/src/branch/main/scripts/citation_labeler).

### Part 1: Automatic prompt engineering

The ground truth is ~1000 citations labeled by hand. Gemma-4-26B labels all of them under the current prompt, 25 citations a call, at temperature 0 with reasoning off, alongside specifying the phrase that decided each label. The same model then inputs up to 60 of the mistakes as a judge, with the reasons the labeler gave, and determines which part of the prompt causes that confusion. Finally, a drafter rewrites the prompt from that diagnosis, keeping the six labels and the answer format. An answer that fails to parse counts as wrong.

| Generation | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Accuracy on the ground truth | 0.817 | 0.929 | 0.968 | 0.988 | **0.993** | 0.955 |
| Unparsed answers | 0 | 0 | 0 | 0 | 2 | 31 |

Only the prompt leading to the highest accuracy is kept, which can be found at [`teacher_prompt.txt`](teacher_prompt.txt) in this repo. It ranks the intents in a fixed order, so a sentence that both critiques and uses a work is labeled `critiques`.

### Part 2: Teacher-student distillation

The teacher from part 1 then labels 10,000 resolved citations drawn at random from GraphIV with that prompt. 29 failed to parse, leading to 9,971.

| Intent | Teacher labels |
|---|---|
| `background` | 6,834 |
| `uses` | 1,526 |
| `compares` | 642 |
| `critiques` | 452 |
| `extends` | 400 |
| `motivates` | 117 |

They are split 80/10/10 on seed 0 into 7,976 train, 997 validation and 998 test. Two thirds of them are `background`, so a sampler draws the rare intents more often while the loss stays unweighted, which keeps the balancing from being counted twice.

| Setting | Value |
|---|---|
| Base model | `distilbert/distilbert-base-uncased` |
| Input | Section heading and sentence as a pair, up to 256 tokens |
| Sampler | Inverse class frequency to the power 0.6 |
| Optimizer | AdamW, weight decay 0.01 |
| Learning rate | 2e-5 peak, one cycle, peaking at 10% of the steps |
| Batch | 64 |
| Precision | bf16 autocast, gradients clipped at 1.0 |
| Epochs | 12, keeping epoch 8 at validation macro F1 0.818 |

## Evaluation

Against the teacher, on the 998 held-out citations:

| Intent | n | Precision | Recall | F1 |
|---|---|---|---|---|
| `background` | 669 | 0.940 | 0.918 | 0.929 |
| `uses` | 162 | 0.810 | 0.870 | 0.839 |
| `compares` | 57 | 0.793 | 0.807 | 0.800 |
| `critiques` | 54 | 0.679 | 0.667 | 0.673 |
| `extends` | 46 | 0.765 | 0.848 | 0.804 |
| `motivates` | 10 | 0.889 | 0.800 | 0.842 |
| Macro | 998 | | | **0.815** |
| Accuracy | | | | 0.886 |

Against human labels, on the 985 citations of the ground truth, which the student never trained on:

| Intent | n | Student F1 | Teacher F1 |
|---|---|---|---|
| `background` | 167 | 0.965 | 0.988 |
| `uses` | 167 | 0.985 | 0.997 |
| `compares` | 167 | 1.000 | 0.979 |
| `critiques` | 167 | 0.972 | 0.973 |
| `extends` | 167 | 0.985 | 0.997 |
| `motivates` | 150 | 0.976 | 0.993 |
| Macro | 985 | **0.981** | 0.988 |
| Accuracy | | 0.981 | 0.988 |

The teacher's column is generation 4 rerun on the ground truth, hence the different accuracy from the figure.

On one RTX 3090, the labeler labels 1,762 citations a second end to end, writing to the database included, so every resolved citation in GraphIV takes about {{label_hours}} hours.

## Limitations

- The labels are mostly LLM-made only extending from the small ~1000 citations I labeled. Errors from the teacher propagate to the student.
- `critiques` is the weakest intent against the teacher, and a quarter of the teacher's critiques come out as `background`.
- `motivates` is rare, with 117 teacher labels and 10 test citations.
- The model only processes the citing sentence. An intent stated in neighboring sentences would be missed.

## License

Apache 2.0, extending from the parent model DistilBERT and teacher model Gemma 4.

## Citation

```bibtex
@misc{graphiv2026,
  title={GraphIV: An Updated, Open Citation Intent Graph of arXiv for Citation-Aware Retrieval and Automated Research Agents},
  author={Thuwajit, KK},
  year={2026},
  howpublished={\url{https://git.kuroma.dev/kkuroma/graphiv}}
}
```
