# GraphIV Citations

GraphIV made extensive use of citations present in arXiv's raw HTML texts.

![GraphIV's corpus by year with its citation intents and topic tree, and the seven steps of labeling citation intent](../../assets/figures/paper-dataset.png)

## Citation Resolution

Sentences with an inline `<a class="ltx_ref">` link to a bibliography entry (`<li class="ltx_bibitem">`) were extracted as citations, along with the heading of the section they sit in. Since arXiv doesn't label any citation pairs, the following strategies were tried in order to resolve each citation pair to arXiv papers, each citation counted under the first one that matched:

| Strategy | Resolved Citations |
| --- | --- |
| arXiv id in the link | 10,058,637 |
| arXiv id in the text | 21,831,361 |
| DOI | 4,108,520 |
| Journal reference | 13,397,614 |
| Exact title and year | 16,478,534 |
| Exact title, year disagrees | 2,366,811 |
| Fuzzy title | 8,491,441 |
| **Resolved** | **76,732,918** |
| Fuzzy match rejected | 18,253,288 |
| No match | 92,998,347 |
| **Parsed** | **187,984,553** |

The code is in [`scripts/citation_preprocess/`](../../scripts/citation_preprocess/README.md).

## Citation Intent Label

Due to the sheer count of distinct citation instances, I performed the following strategies to label all citations using a single RTX 3090 and manageable human effort.

### Human Label

I labeled [about 1000 samples](https://huggingface.co/kkuroma/GraphIV-citation-intent#evaluation) out of the 70+ million citations into the following categories:

| Intent | Description | Share |
| --- | --- | --- |
| `background` | General context or related work | 69.1% |
| `uses` | Applies its method or data without obvious modification | 15.8% |
| `compares` | Compares the results between papers | 7.1% |
| `critiques` | Mentions a flaw, limitation, or disagreement | 3.7% |
| `extends` | Builds on, generalizes, or modifies the paper | 3.4% |
| `motivates` | Mentions being inspired by a paper | 0.9% |

Existing schemes are coarser. SciCite stops at background, method, and result, while ACL-ARC and MultiCite fold critiques into comparison. I kept `critiques` on its own since, with `extends` and `compares`, it draws the citation graph `trace_lineages` builds.

### Gemma Teacher

Gemma 4 26B labels the human set under a prompt that rewrites itself. Each generation, it labels all ~1000 citations, a judge reads up to 60 of its mistakes and finds the part of the prompt causing them, and a drafter rewrites the prompt from that. The best prompt, from generation 4, labels 99.3% of the human set correctly and is [`teacher_prompt.txt`](https://huggingface.co/kkuroma/GraphIV-citation-intent/blob/main/teacher_prompt.txt). It then labeled 10,000 random citations for the student.

### DistilBERT Student

A DistilBERT model trained on those 10,000 labels (80/10/10 split) labels the full dataset at 1,762 citations a second, or about 12 hours for all of GraphIV:

| Student | Accuracy | Macro F1 |
| --- | --- | --- |
| Against the teacher, 998 test citations | 0.886 | 0.815 |
| Against the human labels, never trained on | 0.981 | 0.981 |
| The teacher against the human labels | 0.988 | 0.988 |

The model, its settings, and the per-intent scores are on [**HuggingFace**](https://huggingface.co/kkuroma/GraphIV-citation-intent). The code is in [`scripts/citation_labeler/`](../../scripts/citation_labeler/README.md).

## Limitations

- Only ~1000 citations carry a human label, so the teacher's errors carry into the student.
- `critiques` is the weakest intent, and a quarter of the teacher's critiques come out as `background`.
- The labeler only reads the citing sentence, so an intent stated in a neighboring sentence is missed.
- GraphIV only covers arXiv, so 59.2% of parsed citations point outside it or match nothing.
