# OmniEVIE-4B known-film timestamp localization

One visual-only pass over 96 public MomentBench positives from five CC BY films.
The target film was supplied. Model-generated annotations await human review.
See the [protocol](../README.md#media-index14-video-timestamp-localization).

| Condition | R@1 at 0.50 | R@1 at 0.70 | Mean tIoU |
| --- | ---: | ---: | ---: |
| OmniEVIE-4B | 3/96 | 2/96 | 0.096 |
| Centered 7.5 s | 1/96 | 1/96 | 0.012 |
| Timing-grid oracle | 52/96 | 23/96 | 0.520 |

Missing predictions: 0. Errors: {}.
Timing grids were available for 96/96 queries.

| Condition | R@1 at 0.50 | R@1 at 0.70 | Mean tIoU |
| --- | ---: | ---: | ---: |
| big-buck-bunny | 1/12 | 1/12 | 0.135 |
| cosmos-laundromat | 1/9 | 0/9 | 0.143 |
| elephants-dream | 0/23 | 0/23 | 0.096 |
| sintel | 0/17 | 0/17 | 0.091 |
| tears-of-steel | 1/35 | 1/35 | 0.074 |
| Tier 1 | 1/57 | 1/57 | 0.072 |
| Tier 2 | 1/25 | 1/25 | 0.142 |
| Tier 4 | 1/14 | 0/14 | 0.113 |

See per-query spans, provenance, and hashes in the [JSON report](video_localization_v1.json).

## Run provenance

The 2026-12-17 run used one RTX 5090 and the preregistered BF16 OmniEVIE-4B
configuration with the Torch Gated DeltaNet reference path. PyTorch reported
9,830.5 MiB peak CUDA allocation. Admission kept both evaluation locks and
required 16 GiB of free VRAM. The local launcher was corrected to identify two
quiet desktop graphics contexts over three NVIDIA process samples. It admitted
30,427 MiB of free VRAM and no separate compute workload. The run reports
accuracy on the fixed cohort.

The checkout was based on `b7359beef665c56cb42b1d786fe3687314aac749`. The
preregistered SHA-256 values were:

| File | SHA-256 |
| --- | --- |
| `evals/video_localization.py` | `e97e99cf71d69d4cc4ef78f6faeaf5fa7c81c5a207a8600cf1d323bd73fb868f` |
| `evals/run_bakeoff.py` | `01462737b9a869b057711a1d2e8034931a8ccfa330cb883877caec6050a833f7` |
| `evals/README.md` | `6295a67e8ef0250a8da9cbd39f3e47359da31e01ca660470d3e73db68d27131d` |

An independent CPU recount used all 96 saved predictions and the 511 timing
groups from the 62 prepared windows. It reproduced both recall counts, mean
temporal IoU, the centered baseline, and the timing-grid oracle.
