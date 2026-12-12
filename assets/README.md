# Assets

The paper's four figures as PNG, for the root README and the docs, in the Akiba light palette of `themes/`. The HuggingFace cards draw their own figures on every export, from `scripts/export/card/`.

```
paper.py              renders the paper's four figures into figures/paper-<name>.png
figures/              paper-teaser.png, paper-dataset.png, paper-benchmarks.png, paper-embedders.png
```

To regenerate, after `paper/scripts` drew the PDFs (run at the root directory):

```sh
direnv exec . uv run python assets/paper.py
```

| Figure | Source |
| --- | --- |
| `figures/paper-teaser.png` | `paper/figures/teaser.tex`, compiled alone in the paper's class and cropped |
| `figures/paper-{dataset,benchmarks,embedders}.png` | `paper/figures/{dataset,benchmarks,embedders}.pdf`, which `paper/scripts` draws |
