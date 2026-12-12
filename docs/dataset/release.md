# GraphIV Releases

Each rebuild of GraphIV is published to HuggingFace as four repos:

| Repo | Contents | License |
| --- | --- | --- |
| [kkuroma/GraphIV](https://huggingface.co/datasets/kkuroma/GraphIV) | The `papers`, `citations`, and `topics` tables as Parquet | CC BY-NC 4.0 |
| [kkuroma/GraphIV_benchmarks](https://huggingface.co/datasets/kkuroma/GraphIV_benchmarks) | SurveyMatch, FrontierMatch, and ConsensusMatch, split into train, val, and test | CC BY-NC 4.0 |
| [kkuroma/GraphIV-citation-intent](https://huggingface.co/kkuroma/GraphIV-citation-intent) | The citation intent labeler and its teacher prompt | Apache 2.0 |
| [kkuroma/GraphIV-survey](https://huggingface.co/kkuroma/GraphIV-survey) | The survey labeler | Apache 2.0 |

## Version Naming

Each release is tagged by the date of its newest paper:

| Repo | Tag |
| --- | --- |
| Dataset and both labelers | `GraphIV-<date>` |
| Benchmarks | `GraphIV-benchmarks-<date>` |

Pass the tag as `revision` to pin a version, such as `load_dataset("kkuroma/GraphIV", "papers", revision="GraphIV-<date>")`. A week with no new paper keeps the same tag, and a tag never moves once published. The labelers only change when retrained, so most of their tags point at the same weights.

## Licensing Headache

I had to leave out the citing sentences alongside anything that explicitly mentions them as arXiv licenses don't allow redistributing part of the full text. Should you need the sentences back, you'll need arXiv's own HTML. The export code is in [`scripts/export/`](../../scripts/export/README.md).
