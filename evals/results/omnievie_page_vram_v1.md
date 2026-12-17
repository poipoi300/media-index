# OmniEVIE-4B Mixed-Size Page Indexing VRAM Evaluation (`media-index#15`)

- **Pre-registered gate verdict:** **PASS** (threshold: `< 16,384 MiB` / `16.00 GiB` across allocated, reserved, and NVML VRAM)
- **Dataset:** offline `public-bakeoff-v1` ViDoRe V3 pages (`2,470` mixed-size pages across `7` distinct dimensions); original `public-bakeoff-v1` run caches and `bakeoff_public_v1.{json,md}` are preserved untouched.

## 1. Clean-Process VRAM & Throughput Runs

| Condition | Pages | `peak_vram_mib` | Token budget | Max batch | Peak allocated | Peak reserved | Peak NVML process | Pages/s | Errors | Resumed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `full-12g` | 2470/2470 | 12288 | 3200 | 1 | 9920.1 MiB (9.69 GiB) | 10784.0 MiB (10.53 GiB) | 11432.0 MiB (11.16 GiB) | 1.404 | 0 | 0 |
| `mixed-16g` | 160/160 | 16384 | 8320 | 3 | 11185.8 MiB (10.92 GiB) | 13472.0 MiB (13.16 GiB) | 14120.0 MiB (13.79 GiB) | 1.514 | 0 | 0 |
| `mixed-legacy-16k` | 160/160 | 32768 | 16384 | 6 | 13595.0 MiB (13.28 GiB) | 18636.0 MiB (18.20 GiB) | 19284.0 MiB (18.83 GiB) | 1.516 | 0 | 0 |

### Stage Timing Breakdown (`full-12g`, limiter evidence)

- Wall time: **1758.6 s** (1.404 pages/s across 2470 pages, `chunk_size=16`) (shared-host figure: 3 foreign compute PIDs up to 6418 MiB overlapped during the 29 min pass; per-process VRAM is isolated and clean throughput comes from `abba-mixed`)
- PIL decode: `69.7 s` (4.0% of wall time)
- GPU forward (`model._run`): `1143.8 s` (65.0% of wall time)
- CPU ST-HAC pooling (`pooling.image`): `446.4 s` (25.4% of wall time)
- Processor + host overhead (`wall - stages`): `98.7 s` (5.6% of wall time)
- Mean device GPU utilization: `64.52%`

### Actual Shape & Token Statistics (`full-12g`)

| Page size (WxH) | Count | `image_grid_thw` | Actual visual tokens | Est. tokens (`ceil/32`) | Seq len | Limit @ 12 GiB |
|---|---:|---|---:|---:|---:|---:|
| `1700x2200` | 1360 | `[1, 138, 106]` | 3657 | 3726 | 3664 | 1 |
| `1654x2339` | 967 | `[1, 146, 104]` | 3796 | 3848 | 3803 | 1 |
| `2339x1654` | 54 | `[1, 104, 146]` | 3796 | 3848 | 3803 | 1 |
| `1387x1970` | 50 | `[1, 124, 86]` | 2666 | 2728 | 2673 | 1 |
| `1386x1970` | 33 | `[1, 124, 86]` | 2666 | 2728 | 2673 | 1 |
| `1386x1969` | 5 | `[1, 124, 86]` | 2666 | 2728 | 2673 | 1 |
| `1653x2339` | 1 | `[1, 146, 104]` | 3796 | 3848 | 3803 | 1 |

### Output Parity vs Frozen `public-bakeoff-v1` Page Centroids

- Checked `2470/2470` pages, structural invariant errors: `0`
- Reconstructed 64D mean cosine: mean **0.99885**, median `0.99899`, p01 `0.99703`, min `0.99435`
- Reconstructed 64D mean max abs diff: median `0.01455`, max `0.03729`
- Symmetric centroid self-MaxSim: mean **0.98459**, median `0.98557`, p01 `0.95549`, min `0.89889`

## 2. Paired ABBA Mixed-Page Throughput & Photo Non-Regression

- Workload: `32` mixed-size pages (`{'1700x2200': 16, '1654x2339': 6, '1386x1969': 2, '1386x1970': 8}`), `6` timed runs/side (3 balanced ABBA blocks) after `2` warmups, `chunk_size=16`.
- `vram_budgeted` (`12288 MiB`, `bs=1`): median **1.774 pages/s** (range `1.662`-`1.785`), CPU/wall `1.18`, GPU util `70.51%`
- `legacy_16k` (`32768 MiB`, `bs=4/6`): median **1.757 pages/s** (range `1.715`-`1.771`), CPU/wall `1.16`, GPU util `70.83%`
- Ratio (`vram_budgeted / legacy_16k`): **1.010x**, exact two-sided Mann-Whitney U `p = 0.2403` -> **no measurable difference** (min effect `10%`).
- Output max mean-vector diff: `0.023541`, errors: `0`, foreign GPU PIDs: `{'2929': {'comm': 't3code', 'peak_mib': 252}}`.
- 64-photo non-regression: `vram_budgeted` max batch size **`8`** (`39.92` photos/s) vs `legacy_16k` max batch size `8` (`41.95` photos/s).

## 3. Pre-Registered Gate Checks

- `full_12g_zero_errors`: **PASS**
- `full_12g_complete_2470`: **PASS**
- `full_12g_unbroken_run`: **PASS**
- `full_12g_alloc_under_16gib`: **PASS**
- `full_12g_reserved_under_16gib`: **PASS**
- `full_12g_nvml_under_16gib`: **PASS**
- `full_12g_all_under_declared_12gib`: **PASS**
- `full_12g_structural_invariants`: **PASS**
- `full_12g_parity_mean_cos_ge_0995`: **PASS**
- `full_12g_parity_p01_cos_ge_099`: **PASS**
- `mixed_16g_zero_errors`: **PASS**
- `mixed_16g_complete`: **PASS**
- `mixed_16g_all_under_16gib`: **PASS**
- `mixed_16g_exercises_multi_page_batches`: **PASS**
- `abba_zero_errors`: **PASS**
- `abba_no_foreign_gpu_contamination`: **PASS**
- `photo_bs8_preserved`: **PASS**

## 4. Runtime & Provenance

- GPU: `NVIDIA GeForce RTX 5090, 620.85.02, 32607 MiB` (SM `12.0`)
- Python `3.12.16`, torch `2.10.0+cu130` (CUDA `13.0`), `gdn_kernel=torch`
- Packages: transformers `5.17.0`, sentence-transformers `6.3.0`, flash-attn `2.8.3`, flash-linear-attention `0.6.1`, triton `3.6.0`, omnievie `1.0.0`, accelerate `1.16.0`, faster-whisper `1.2.1`
- Commit: `06ffe76aa5c407836b2d5dfcb498404f2bd72100`
