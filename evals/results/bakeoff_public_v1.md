# Live GPU retrieval bakeoff: `public-bakeoff-v1` (`media-index#2`)

4770 items in one mixed corpus (1000 image, 2470 page, 300 video, 1000 text), 400 text queries (100 image, 100 page, 100 video, 100 text). Each query is ranked against every item of every kind.

## Retrieval (primary metric: macro MRR over kinds)

| Model | Macro MRR | Macro R@10 | Macro R@1 | image MRR / R@10 | page MRR / R@10 | video MRR / R@10 | text MRR / R@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen3-VL-Embedding-2B` | **0.781** | 0.932 | 0.693 | 0.821 / 0.95 | 0.700 / 0.87 | 0.773 / 0.97 | 0.831 / 0.94 |
| `tencent/WeMM-Embedding-4B` | **0.766** | 0.883 | 0.698 | 0.917 / 0.97 | 0.807 / 0.91 | 0.822 / 0.95 | 0.516 / 0.70 |
| `tencent/OmniEVIE-4B` | **0.742** | 0.863 | 0.672 | 0.962 / 1.00 | 0.879 / 0.97 | 0.251 / 0.52 | 0.874 / 0.96 |
| `ATH-MaaS/Ovis-Omni-Embedding-3B` | **0.165** | 0.235 | 0.128 | 0.220 / 0.30 | 0.151 / 0.21 | 0.192 / 0.31 | 0.098 / 0.12 |

Paired bootstrap (10,000 resamples within kind) of model minus OmniEVIE-4B:

| Model | Δ macro MRR [95% CI] | Δ macro R@10 [95% CI] |
|---|---:|---:|
| `tencent/WeMM-Embedding-4B` | +0.024 [-0.009, +0.057] | +0.020 [-0.017, +0.057] |
| `ATH-MaaS/Ovis-Omni-Embedding-3B` | -0.577 [-0.615, -0.538] | -0.628 [-0.673, -0.580] |
| `Qwen/Qwen3-VL-Embedding-2B` | +0.040 [+0.006, +0.072] | +0.070 [+0.037, +0.103] |

## Indexing throughput and VRAM (one run, see caveats)

| Model | Load s | Resident VRAM MiB | image files/s (peak MiB) | page files/s (peak MiB) | video files/s (peak MiB) | text files/s (peak MiB) | Encode errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| `tencent/OmniEVIE-4B` | 23 | 8765 | 32.56 (9228) | 0.90 (17938) | 0.82 (9108) | 19.70 (10478) | 0 |
| `tencent/WeMM-Embedding-4B` | 38 | 9966 | 36.18 (10673) | 1.70 (19138) | 1.16 (10350) | 25.35 (12792) | 0 |
| `ATH-MaaS/Ovis-Omni-Embedding-3B` | 43 | 9101 | 37.04 (10350) | 1.83 (11591) | 1.03 (9625) | 42.96 (14176) | 0 |
| `Qwen/Qwen3-VL-Embedding-2B` | 27 | 4059 | 28.34 (4422) | 7.11 (6377) | 1.22 (4185) | 85.94 (4667) | 0 |

## Post-hoc, exploratory (not part of the pre-registered rule)

Within-kind: each query ranked only against items of its own kind, as with a kind-filtered search (OmniEVIE's reference usage scopes its index by modality). General query: OmniEVIE video candidates scored with the general query instead of the video-target query.

| Model | Ranking | Macro MRR | image MRR | page MRR | video MRR | text MRR |
|---|---|---:|---:|---:|---:|---:|
| `tencent/OmniEVIE-4B` | within kind | 0.890 | 0.962 | 0.879 | 0.844 | 0.875 |
| `tencent/OmniEVIE-4B` | mixed, general query for video | 0.784 | 0.962 | 0.879 | 0.419 | 0.874 |
| `tencent/WeMM-Embedding-4B` | within kind | 0.785 | 0.939 | 0.837 | 0.848 | 0.516 |
| `ATH-MaaS/Ovis-Omni-Embedding-3B` | within kind | 0.266 | 0.225 | 0.321 | 0.420 | 0.098 |
| `Qwen/Qwen3-VL-Embedding-2B` | within kind | 0.828 | 0.925 | 0.784 | 0.773 | 0.831 |

## OmniEVIE-4B page-box localization (oracle target page)

- 99 ViDoRe V3 page queries with annotated answer boxes
- No `top_box` at the official 5% cluster-area cap: **81%** of queries (median smallest matched-cluster box: 32% of page)
- Mean IoU of `top_box` vs annotated box: **0.019**
- Predicted box centre inside the annotated box: **8.08%**
- Median heat-map lift (share of match heat inside the box / box share of page; 1.0 = chance): **1.42**

## Runtime

- GPU: `NVIDIA GeForce RTX 5090, 620.73.04, 32607 MiB` (SM 12.0)
- torch `2.10.0+cu130` (CUDA 13.0), transformers `5.17.0`, sentence-transformers `6.3.0`, flash-attn `2.8.3`, flash-linear-attention `0.6.1`, triton `3.6.0`, omnievie `1.0.0`, accelerate `1.16.0`, faster-whisper `1.2.1`
- Host load average at report time: (12.74658203125, 13.3427734375, 12.48583984375)
