# Calibrated mixed-corpus bakeoff: `calibrated-bakeoff-v1` (`media-index#10`)

Corpus: the v1 corpus unchanged (4770 items, frozen v1 corpus vectors). Calibration fitted and selected on the 400 v1 queries; evaluated once on fresh queries that share no text or relevant item with them (200 image, 128 page, 196 video, 28 text).

## Decision comparison (pre-registered)

OmniEVIE-4B (`kind-softmax`) minus Qwen3-VL-Embedding-2B (`kind-softmax`), paired bootstrap (10,000 resamples of evaluation queries within kind):

- Δ macro MRR: **+0.084 [+0.062, +0.107]**
- Δ macro R@10: +0.030 [+0.014, +0.048]
- Outcome: **omnievie-ahead**

Secondary comparisons (no decision weight), Δ macro MRR [95% CI]:

- OmniEVIE kind-softmax vs none: +0.187 [+0.174, +0.200]
- Qwen3-VL kind-softmax vs none: +0.052 [+0.039, +0.065]
- OmniEVIE kind-softmax vs Qwen3-VL none: +0.136 [+0.112, +0.161]
- OmniEVIE none vs Qwen3-VL none: -0.051 [-0.077, -0.025]

## Every configuration on the evaluation split

`none` is the production score (OmniEVIE: normalized gated MaxSim; Qwen3-VL: cosine). `raw-v1-scoring` is v1's unnormalized OmniEVIE sum. `query-zscore` is exploratory only. The within-kind column is each model's ceiling for any per-kind calibration.

| Model | Calibration | Macro MRR | Macro R@10 | Macro R@1 | image MRR | page MRR | video MRR | text MRR | Within-kind macro MRR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `omnievie-4b` | `none` | **0.670** | 0.736 | 0.620 | 0.970 | 0.856 | 0.023 | 0.831 | 0.867 |
| `omnievie-4b` | `kind-zscore` | **0.841** | 0.940 | 0.773 | 0.969 | 0.857 | 0.706 | 0.831 | 0.867 |
| `omnievie-4b` | `kind-softmax` (selected) | **0.857** | 0.956 | 0.788 | 0.960 | 0.847 | 0.791 | 0.831 | 0.867 |
| `omnievie-4b` | `query-zscore` | **0.607** | 0.794 | 0.493 | 0.892 | 0.627 | 0.544 | 0.367 | 0.867 |
| `omnievie-4b` | `raw-v1-scoring` | **0.725** | 0.831 | 0.655 | 0.970 | 0.856 | 0.245 | 0.831 | 0.867 |
| `qwen3-vl-2b` | `none` | **0.721** | 0.911 | 0.614 | 0.760 | 0.598 | 0.740 | 0.787 | 0.785 |
| `qwen3-vl-2b` | `kind-zscore` | **0.749** | 0.901 | 0.651 | 0.930 | 0.676 | 0.605 | 0.787 | 0.785 |
| `qwen3-vl-2b` | `kind-softmax` (selected) | **0.773** | 0.926 | 0.676 | 0.917 | 0.675 | 0.712 | 0.787 | 0.785 |
| `qwen3-vl-2b` | `query-zscore` | **0.408** | 0.462 | 0.332 | 0.468 | 0.440 | 0.200 | 0.525 | 0.785 |

## Top-10 slots by item kind (share per query kind)

| Model | Calibration | Query kind | image | page | video | text |
|---|---|---|---:|---:|---:|---:|
| `omnievie-4b` | `none` | image | 0.99 | 0.00 | 0.00 | 0.01 |
| `omnievie-4b` | `none` | page | 0.00 | 0.98 | 0.00 | 0.02 |
| `omnievie-4b` | `none` | video | 0.76 | 0.08 | 0.01 | 0.15 |
| `omnievie-4b` | `none` | text | 0.00 | 0.00 | 0.00 | 1.00 |
| `omnievie-4b` | `kind-softmax` | image | 0.50 | 0.00 | 0.49 | 0.00 |
| `omnievie-4b` | `kind-softmax` | page | 0.00 | 0.92 | 0.06 | 0.02 |
| `omnievie-4b` | `kind-softmax` | video | 0.16 | 0.02 | 0.78 | 0.03 |
| `omnievie-4b` | `kind-softmax` | text | 0.00 | 0.00 | 0.06 | 0.94 |
| `qwen3-vl-2b` | `none` | image | 0.31 | 0.00 | 0.69 | 0.00 |
| `qwen3-vl-2b` | `none` | page | 0.00 | 0.64 | 0.07 | 0.29 |
| `qwen3-vl-2b` | `none` | video | 0.03 | 0.01 | 0.96 | 0.01 |
| `qwen3-vl-2b` | `none` | text | 0.00 | 0.00 | 0.00 | 1.00 |
| `qwen3-vl-2b` | `kind-softmax` | image | 0.70 | 0.02 | 0.28 | 0.00 |
| `qwen3-vl-2b` | `kind-softmax` | page | 0.00 | 0.97 | 0.01 | 0.02 |
| `qwen3-vl-2b` | `kind-softmax` | video | 0.14 | 0.07 | 0.79 | 0.00 |
| `qwen3-vl-2b` | `kind-softmax` | text | 0.00 | 0.00 | 0.00 | 1.00 |

## Fit split: selection and v1 reproduction gate

- `omnievie-4b`: 5-fold CV macro MRR `none` 0.688, `kind-zscore` 0.852, `kind-softmax` 0.864; selected `kind-softmax`. Gate passed: per-kind MRR vs v1 image +0.0000, page +0.0000, video +0.0000, text +0.0000; mean top-10 overlap 1.000; identical first relevant rank 100.0% (revision `5a23e3fef7af4c5938bb181eb5c6fbc7bf17e7b2`).
- `qwen3-vl-2b`: 5-fold CV macro MRR `none` 0.781, `kind-zscore` 0.781, `kind-softmax` 0.821; selected `kind-softmax`. Gate passed: per-kind MRR vs v1 image +0.0000, page +0.0000, video +0.0000, text +0.0000; mean top-10 overlap 1.000; identical first relevant rank 100.0% (revision `9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda`).

Pre-registration, known limitations (reused corpus, 28 SciFact text claims over 23 abstracts, ViDoRe document clustering, fixed-calibrator CIs, v1 shared-instruction Qwen3-VL baseline) and the backend decision are recorded in [`evals/README.md`](../README.md).
