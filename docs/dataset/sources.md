# GraphIV Sources

Each component of GraphIV's raw data came from the following sources:

| Component | Source | Usage |
| --- | --- | --- |
| Metadata | [Kaggle](https://www.kaggle.com/datasets/Cornell-University/arxiv) | Metadata seed, one row per paper, refreshed weekly |
| HTML | [arXiv](https://arxiv.org/html) or [ar5iv](https://ar5iv.labs.arxiv.org) | Primary full text render for processing, with ar5iv for papers from before arXiv rendered HTML itself |
| PDF | [Google Cloud Storage](https://storage.googleapis.com/arxiv-dataset/arxiv) | Fallback if HTML is not available |

Note: I didn't use arXiv's LaTeX sources as they are only available on AWS S3 with high egress fees. The other citation graphs fall short in other ways: Semantic Scholar's bulk datasets need an API key, OpenAlex's free snapshot is quarterly, and unarXive is frozen at 2022.

A full copy takes about 5.6 TB of PDF, 496 GB of HTML, and 90 GB of Postgres. Every URL and path is a key under `[source]` and `[dataset]` in [`config.toml`](../../config.toml).
