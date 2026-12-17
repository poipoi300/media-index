# OmniEVIE-4B Page-Box Localization Diagnostic (`media-index#11`)

Evaluates `tencent/OmniEVIE-4B` (`omnievie 1.0.0`) on the 99 boxed ViDoRe V3 pages from `public-bakeoff-v1` (50 CS, 49 HR; 96 unique pages; `q-page-083` has no annotated box in ViDoRe) and on OmniEVIE's official documented demo pages. Legacy `bakeoff_public_v1.{json,md}` results are preserved untouched.

## Root Cause Summary

1. **No call-site bug in `media-index`.** Direct `omnievie.localize.localize_image` matches `evals/run_bakeoff.py` on all 99 queries (`0` direct-vs-rounded diffs, `0` diffs vs committed `bakeoff_public_v1.json`; exact reproduction of 80.8% no-box, 0.019 IoU, 8.1% center hit, 1.42 unfiltered heat lift).
2. **Primary cause — spatially scattered ST-HAC clusters inflate axis-aligned bounding boxes past the 5% cap.** Unconstrained Ward clustering (`position_weight = 0.10`) splits each matched cluster into a median of **25** disconnected components (median fill ratio `0.014`), turning clusters covering `<1%` of page patches into bounding rectangles with median smallest area **32.0%**. Enforcing 4-neighbor spatial contiguity (`conn4`, still `K=128`, `cap=5%`) or extracting the largest 4-connected component (`lcc`) cuts no-box from **80.8% -> 0.0%** (-80.8 pp [-87.9, -72.7]) and lifts center hit from **8.1% -> 38.4%** (`conn4`) / **42.4%** (`lcc`, heat lift 2.60, +34.3 pp [+23.2, +45.5]). Mean IoU remains very low (0.022 / 0.011) because single-token boxes are tiny (0.6% / 0.2% vs 9.9% median GT area), and even these non-official variants miss the `>= 50%` center-hit usability bar. Replacing `sinusoidal_2d` with `monotone_2d` alone does not fix scatter at `4096` because `position_weight` (0.10 to 0.30) is dominated by semantic similarity across repeated text on dense pages.
3. **Compounding cause — `omnievie 1.0.0` overrides the checkpoint's 1024-token pixel cap with 4096 tokens (~29:1 vs ~8:1 ST-HAC compression).** `processor_config.json` ships `max_pixels = 1,048,576` (1,024 tokens, matching Fig 7's 23x42 = 966-patch slide), but `OmniEVIEProcessor` defaults to `max_image_tokens = 4096`. Switching to `1024` tokens cuts ViDoRe no-box by **-30.3 pp [-40.4, -21.2]** (80.8% -> 50.5%, median smallest cluster 32.0% -> 5.1%). Keeping `4096` tokens while matching 1024's ~8:1 compression (`budget = 480`) cuts no-box by **-65.7 pp [-74.7, -56.6]** (to 15.2%, center hit 30.3%), proving the degradation at `4096` is driven by 29:1 ST-HAC compression rather than degraded visual tokens.
4. **Outcome for `#2` and upstream demo.** Even at `1024` tokens, every official-API configuration fails the pre-registered usability gate and trails the trivial page-center baseline (17.2% vs 26.3%). On the public FDA Quick Start slide (`corpus_id=2206`), `4096` returns `top_box = None`; `1024` reproduces the `23x42` grid and target line rows (`y = 0.1304..0.2174`), returning `[0.4048, 0.1304, 0.5, 0.2174]` vs README's `[0.1429, 0.1304, 0.4524, 0.2174]` (`IoU = 0.133`, identical in BF16 and FP32), while `1024` reproduces both Fig 8(a) highlights (DK row and `contracts` title) on the cached Denmark table page.

## 1. Upstream Demo Reproduction

- **Quick Start / Fig 7 slide provenance:** `vidore/vidore_v3_pharmaceuticals@3abd4aa8a944` `corpus_id=2206` (`Update_Biosimilar_Program_in_the_US.pdf`, page `5`, size `[2667, 1500]`, dataset `cc-by-4.0`, FDA public domain).
- **Pre-registered tolerance:** `grid_hw == [23, 42]`, `top_box != None`, `contrib > 0`, `heat_sum > 0`, `max_abs_diff <= 0.05`, `IoU >= 0.6` vs official `[0.1429, 0.1304, 0.4524, 0.2174]`.

| Run | Grid (h x w) | `top_box` | IoU vs official | Max abs diff | Min cluster area | Pass |
|---|---:|---|---:|---:|---:|---|
| `tokens_1024_quickstart_gated` | `23x42` | `[0.4048, 0.1304, 0.5, 0.2174]` | 0.133 | 0.2619 | 0.8% | FAIL |
| `tokens_1024_quickstart_uniform` | `23x42` | `[0.4048, 0.1304, 0.5, 0.2174]` | 0.133 | 0.2619 | 0.8% | FAIL |
| `tokens_1024_fig7_gated` | `23x42` | `[0.4048, 0.1304, 0.5, 0.2174]` | — | — | 0.8% | — |
| `tokens_1024_fig7_uniform` | `23x42` | `[0.4048, 0.1304, 0.5, 0.2174]` | — | — | 0.8% | — |
| `tokens_4096_quickstart_gated` | `47x83` | `None` | 0.000 | — | 7.9% | FAIL |
| `tokens_4096_quickstart_uniform` | `47x83` | `None` | 0.000 | — | 7.9% | FAIL |
| `tokens_4096_fig7_gated` | `47x83` | `None` | — | — | 7.9% | — |
| `tokens_4096_fig7_uniform` | `47x83` | `None` | — | — | 7.9% | — |
| `tokens_1024_quickstart_gated_fp32` | `23x42` | `[0.4048, 0.1304, 0.5, 0.2174]` | 0.133 | 0.2619 | 0.6% | FAIL |

Fig 8(a) cached Denmark table page (`vidore_v3_hr-414.png`, query 225; ViDoRe GT boxes: DK row `[0.1324, 0.3963, 0.6536, 0.4263]`, title/header `[0.1119, 0.0864, 0.8622, 0.2168]`):

- `tokens_1024_gated`: grid `38x26`, `top_box=[0.0, 0.3947, 0.6923, 0.4474]`, `num_hits_5pct=8`, min cluster area `0.2%` (top <=5% hits: `' '` -> `[0.0, 0.3947, 0.6923, 0.4474]`, `2` -> `[0.0, 0.3947, 0.6923, 0.4474]`, `contracts` -> `[0.3846, 0.0789, 0.4231, 0.1316]`, `Denmark` -> `[0.0, 0.3947, 0.6923, 0.4474]`).
- `tokens_4096_gated`: grid `73x52`, `top_box=[0.3846, 0.0822, 0.4231, 0.1233]`, `num_hits_5pct=1`, min cluster area `0.2%` (top <=5% hits: `contracts` -> `[0.3846, 0.0822, 0.4231, 0.1233]`).

## 2. ViDoRe V3 Localization (99 Boxed Pages)

### Primary Comparison & Causal Ablations (Fixed `max_area_ratio = 0.05`)

| Condition | No-box | Zero-contrib | Center hit | Mean IoU | Med pred area | Unfilt lift | Filt lift (uncond / cond, n) | Peak in GT | Med min-cluster area | Med fill ratio | Med comps |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `tokens_4096_legacy_rounded` | 80.8% | 3.0% | 8.1% | 0.019 | 3.2% | 1.42 | 1.42 / 1.42 (n=99) | 5.1% | 32.0% | 0.014 | 25.00 |
| `tokens_4096_official_005` | 80.8% | 3.0% | 8.1% | 0.019 | 3.2% | 1.42 | 0.00 / 2.71 (n=16) | 7.1% | 32.0% | 0.014 | 25.00 |
| `tokens_1024_official_005` | 50.5% | 7.1% | 17.2% | 0.047 | 2.4% | 1.58 | 0.00 / 0.86 (n=42) | 12.1% | 5.1% | 0.025 | 8.00 |
| `tokens_4096_k480_005` | 15.2% | 2.0% | 30.3% | 0.029 | 1.0% | 1.42 | 0.38 / 1.28 (n=82) | 30.3% | 0.4% | 0.010 | 7.00 |
| `tokens_4096_w0_005` | 78.8% | 2.0% | 9.1% | 0.019 | 3.2% | 1.45 | 0.00 / 2.05 (n=19) | 8.1% | 30.5% | 0.015 | 26.00 |
| `tokens_4096_w30_005` | 71.7% | 4.0% | 9.1% | 0.012 | 2.1% | 1.53 | 0.00 / 0.00 (n=24) | 9.1% | 23.0% | 0.016 | 24.00 |
| `tokens_4096_monotone2d_w10_005` | 81.8% | 3.0% | 8.1% | 0.019 | 3.2% | 1.37 | 0.00 / 4.69 (n=15) | 7.1% | 35.1% | 0.014 | 26.50 |
| `tokens_4096_monotone2d_w30_005` | 80.8% | 3.0% | 10.1% | 0.020 | 2.0% | 1.49 | 0.00 / 4.60 (n=16) | 8.1% | 19.7% | 0.020 | 24.00 |
| `tokens_4096_conn4_w10_005` | 0.0% | 0.0% | 38.4% | 0.022 | 0.6% | 1.95 | 2.03 / 2.03 (n=99) | 38.4% | 0.2% | 0.607 | 1.00 |
| `tokens_4096_lcc_005` | 0.0% | 0.0% | 42.4% | 0.011 | 0.2% | 2.60 | 2.60 / 2.60 (n=99) | 50.5% | 0.1% | 0.833 | 1.00 |
| `tokens_1024_w0_005` | 50.5% | 5.1% | 19.2% | 0.044 | 2.1% | 1.45 | 0.00 / 0.68 (n=44) | 14.1% | 5.1% | 0.025 | 8.00 |
| `tokens_1024_w30_005` | 24.2% | 3.0% | 29.3% | 0.056 | 2.1% | 1.35 | 0.00 / 1.25 (n=72) | 22.2% | 2.3% | 0.028 | 7.00 |
| `tokens_1024_monotone2d_w10_005` | 51.5% | 6.1% | 18.2% | 0.040 | 2.0% | 1.54 | 0.00 / 0.41 (n=42) | 11.1% | 5.1% | 0.025 | 8.00 |
| `tokens_1024_monotone2d_w30_005` | 39.4% | 7.1% | 23.2% | 0.049 | 2.7% | 1.47 | 0.00 / 1.45 (n=53) | 19.2% | 3.6% | 0.037 | 7.50 |
| `tokens_1024_conn4_w10_005` | 0.0% | 0.0% | 31.3% | 0.018 | 0.3% | 1.45 | 1.42 / 1.42 (n=99) | 31.3% | 0.2% | 0.742 | 1.00 |
| `tokens_1024_lcc_005` | 0.0% | 0.0% | 40.4% | 0.011 | 0.3% | 1.65 | 1.65 / 1.65 (n=99) | 37.4% | 0.1% | 1.000 | 1.00 |
| `tokens_4096_unclustered_005` | 0.0% | 0.0% | 39.4% | 0.001 | 0.0% | 1.89 | 1.89 / 1.89 (n=99) | 36.4% | 0.0% | 1.000 | 1.00 |
| `tokens_1024_unclustered_005` | 0.0% | 0.0% | 35.4% | 0.002 | 0.1% | 1.88 | 1.88 / 1.88 (n=99) | 41.4% | 0.1% | 1.000 | 1.00 |

_Note:_ `tokens_4096_legacy_rounded` mirrors `evals/run_bakeoff.py`'s single unfiltered heat map (`max_area_ratio=None`, `n=99`) so its `Filt lift` column equals `Unfilt lift`. `tokens_*_lcc_005` rows report effective largest-4-connected-component geometry.

### Mechanical Area-Cap Sweep & Query/Selection Ablations

| Condition | Cap | No-box | Center hit | Mean IoU | Med pred area | Multi-box center | Multi-box max IoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| `tokens_4096_area_010` | 0.10 | 66.7% | 13.1% | 0.032 | 4.1% | 18.2% | 0.056 |
| `tokens_4096_area_025` | 0.25 | 57.6% | 15.2% | 0.054 | 8.0% | 21.2% | 0.081 |
| `tokens_4096_area_none` | None | 0.0% | 28.3% | 0.190 | 88.5% | 42.4% | 0.233 |
| `tokens_1024_area_010` | 0.10 | 30.3% | 25.3% | 0.082 | 4.6% | 35.4% | 0.104 |
| `tokens_1024_area_025` | 0.25 | 15.2% | 29.3% | 0.120 | 10.0% | 38.4% | 0.148 |
| `tokens_1024_area_none` | None | 0.0% | 35.4% | 0.186 | 62.2% | 46.5% | 0.231 |
| `tokens_4096_uniform_weights_005` | 0.05 | 80.8% | 8.1% | 0.019 | 3.2% | 10.1% | 0.027 |
| `tokens_4096_with_aug_005` | 0.05 | 77.8% | 8.1% | 0.019 | 3.1% | 10.1% | 0.027 |
| `tokens_4096_pos_contrib_005` | 0.05 | 83.8% | 8.1% | 0.019 | 3.2% | 10.1% | 0.027 |
| `tokens_4096_max_heat_cluster_005` | 0.05 | 80.8% | 8.1% | 0.019 | 3.0% | 10.1% | 0.027 |
| `tokens_1024_uniform_weights_005` | 0.05 | 50.5% | 17.2% | 0.048 | 2.4% | 26.3% | 0.065 |
| `tokens_1024_with_aug_005` | 0.05 | 46.5% | 18.2% | 0.046 | 2.4% | 27.3% | 0.063 |
| `tokens_1024_pos_contrib_005` | 0.05 | 57.6% | 15.2% | 0.038 | 2.3% | 23.2% | 0.054 |
| `tokens_1024_max_heat_cluster_005` | 0.05 | 50.5% | 17.2% | 0.046 | 2.4% | 25.3% | 0.062 |

### Paired Bootstrap Comparisons (10,000 Resamples Stratified by CS/HR, Seed 0)

| Comparison | Δ No-box [95% CI] | Δ Center hit [95% CI] | Δ Mean IoU [95% CI] | Δ Unfilt median lift [95% CI] |
|---|---|---|---|---|
| `1024_minus_4096_official_005` | -30.3 pp [-40.4, -21.2] | +9.1 pp [+3.0, +16.2] | +0.027 [+0.003, +0.053] | +0.16 [-0.17, +0.33] |
| `4096_k480_minus_4096_k128` | -65.7 pp [-74.7, -56.6] | +22.2 pp [+14.1, +31.3] | +0.009 [-0.009, +0.028] | +0.01 [-0.20, +0.40] |
| `4096_conn4_minus_4096_official` | -80.8 pp [-87.9, -72.7] | +30.3 pp [+20.2, +40.4] | +0.003 [-0.017, +0.020] | +0.54 [+0.26, +1.03] |
| `1024_conn4_minus_1024_official` | -50.5 pp [-60.6, -40.4] | +14.1 pp [+3.0, +25.3] | -0.029 [-0.053, -0.006] | -0.13 [-0.36, +0.32] |
| `4096_monotone2d_w30_minus_4096_official` | +0.0 pp [-7.1, +7.1] | +2.0 pp [-3.0, +8.1] | +0.000 [-0.019, +0.018] | +0.07 [-0.10, +0.25] |
| `4096_lcc_minus_4096_official` | -80.8 pp [-87.9, -72.7] | +34.3 pp [+23.2, +45.5] | -0.008 [-0.026, +0.007] | +1.18 [+0.74, +1.62] |
| `1024_lcc_minus_1024_official` | -50.5 pp [-60.6, -40.4] | +23.2 pp [+12.1, +34.3] | -0.035 [-0.060, -0.014] | +0.07 [-0.21, +0.62] |

### Trivial Baselines & Mathematical Ceilings

- Page-center point `(0.5, 0.5)`: **26.3%** single-box center hit (40.4% multi-box); centered 5% box mean IoU **0.058**.
- Full-page box `(0, 0, 1, 1)`: mean IoU **0.174** (= mean GT area).
- Uniform random point expected hit rate: **17.4%**; chance heat lift: **1.00**.
- GT box area distribution: min `0.2%`, median `9.9%`, max `77.8%`; **75.8%** of GT boxes exceed 5% of page.
- Continuous theoretical IoU ceiling at `area <= 5%`: mean **0.537**, median **0.503**.
- Random valid (`<= 5%`) ST-HAC cluster: at 4096 tokens median `15.0` valid clusters/page (no-box 0.0%, center hit 20.9%); at 1024 tokens median `37.0` valid clusters/page (no-box 0.0%, center hit 23.3%).

### Pre-Registered Usability Gate & Exploratory 96-Page Retrieval Check

- `tokens_4096_official_005`: **FAIL** (center - page_center = -18.2 pp [-28.3, -8.1]; no-box<=20%=FAIL, center>=50%=FAIL, beats-center-95%CI=FAIL, med-area<=10%=PASS, unfilt-lift>=2.0=FAIL).
- `tokens_1024_official_005`: **FAIL** (center - page_center = -9.1 pp [-20.2, +2.0]; no-box<=20%=FAIL, center>=50%=FAIL, beats-center-95%CI=FAIL, med-area<=10%=PASS, unfilt-lift>=2.0=FAIL).
- `tokens_1024_area_010`: **FAIL** (center - page_center = -1.0 pp [-13.1, +11.1]; no-box<=20%=FAIL, center>=50%=FAIL, beats-center-95%CI=FAIL, med-area<=10%=PASS, unfilt-lift>=2.0=FAIL).
- Exploratory 96-page mini-pool retrieval (`K=128`, any `relevant_id`): `4096` MRR **0.940** (R@1 0.899) vs `1024` MRR **0.946** (R@1 0.909).

## 3. Local Upstream Discrepancy Notes (Not Posted Upstream)

Captured locally for reference (no upstream issue posted):

- **Default `max_image_tokens = 4096` breaks even the Quick Start slide.** `tencent/OmniEVIE-4B` `processor_config.json` sets `max_pixels = 1,048,576` (1,024 tokens), which produces the `23x42 = 966`-patch grid cited in README/Fig 7 for the FDA slide (`vidore/vidore_v3_pharmaceuticals` `corpus_id=2206`). However, `omnievie.processing.OmniEVIEProcessor` overrides `max_pixels` to `4096 * 1024 = 4,194,304`, yielding `47x83 = 3901` tokens and `top_box = None` (0 hits <= 5%, smallest matched cluster 7.9%).
- **Horizontal cluster split on the FDA slide at `max_image_tokens = 1024`.** At `1024` tokens, pinned `omnievie 1.0.0` (`Tencent/OmniEVIE@af99816`) reproduces the `23x42` grid and target line rows, returning `[0.4048, 0.1304, 0.5, 0.2174]` in both BF16+flash_attn and FP32+SDPA (gated or uniform), vs README's `[0.1429, 0.1304, 0.4524, 0.2174]` (`IoU = 0.133`). Tencent's exact `photos/fda_slide.png` bytes are not shipped in the repo, and in BF16 the higher-scoring `Strategic`/`Policy` cluster pulls in a bottom-row outlier patch (`y1 = 23`), pushing its AABB past 5%.
- **Non-contiguous Ward clusters + AABB area filter + zero-contrib `top_box`.** `omnievie.localize.localize_image` computes an axis-aligned bounding rectangle over all patches of a Ward cluster (`position_weight = 0.10`), so a single distant patch discards valid clusters under `max_area_ratio = 0.05`. In addition, initializing `best_contrib = -1.0` allows `c == 0.0` tokens (`sim <= 0.38`) to become `top_box` even when `heat_map.sum() == 0` (3.0% of ViDoRe queries at 4096; 7.1% at 1024).

## 4. Runtime & Provenance

- GPU: `NVIDIA GeForce RTX 5090, 620.85.02, 32607 MiB` (SM `12.0`)
- Python `3.12.16`, torch `2.10.0+cu130` (CUDA `13.0`), gdn_kernel `torch`
- Packages: `transformers 5.17.0`, `flash-attn 2.8.3`, `omnievie 1.0.0`, `scikit-learn 1.9.1`, `scipy 1.18.1`, `numpy 2.5.4`
- Git commit: `0cf708811360d064c2aeaea11ea1406ab9475e08`
