# Held-out GPU ASR default evaluation (media-index #35)

**Keep `small` as the GPU ASR default.**

Generated 2026-12-17T05:52:12.199640+00:00 on the saved RTX 5090 runs.

The `asr-heldout-v1` manifest has SHA-256 `de086ee35cb822dc57a74f703d23655e93cd5ab27e68a68e07ea706463d66357`. The Whisper English normalizer file has SHA-256 `bf1c507dc8724ca9cf9903640dacfb69dae2f00edee4f21ceba106a7392f26dd`.

Peak sampled foreign GPU memory during the quality runs was 7,489 MiB. Timing used the dedicated ABBA block.

## Pre-registered gate summary

| Gate | Result | Summary |
|---|:---:|---|
| 1. Completeness & integrity | INCONCLUSIVE | 0 incomplete runs and zero overlap with `#3`/`#17`. Original audio and decoder byte fingerprints are missing. |
| 2. Quality (Whisper WER) | PASS | A `ΔWER` -3.97 [-4.65, -3.34] pp. B1 `ΔWER` -1.11 [-1.54, -0.68] pp |
| 3. Reliability, loops & timestamps | PASS | Turbo timestamp checks A PASS, B2 PASS. B1 max violation rate 0.0000% |
| 4. VRAM budget (16 GiB slot) | FAIL | calibrated `2560` MiB (<= 3584). 3-model peak `16070` MiB (<= 14336) |
| 5. Throughput (ABBA RTF) | INCONCLUSIVE | turbo `0.01123` vs small `0.01041` (1.08x, p = 0.0649) |

## Stratum A - LibriSpeech `test-other` (600 utterances, 33 speakers, 3 seeds)

| Model (CUDA fp16) | Whisper WER % mean [min, max] | `#3` WER % | Quote-aware WER % | Loops/seed | Short appends/seed | Sampled/seed | Non-EN/seed | Timestamps OK | Standalone peak VRAM MiB |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| `small` | **7.87** [7.74, 8.06] | 8.71 | 8.62 | 2 / 3 / 1 | 13 / 13 / 14 | 4 / 4 / 4 | 11 / 11 / 11 | yes | 1472 |
| `large-v3-turbo` | **3.90** [3.86, 3.97] | 4.86 | 4.65 | 0 / 1 / 0 | 4 / 3 / 4 | 1 / 1 / 1 | 0 / 0 / 0 | yes | 2720 |

- Speaker-clustered `ΔWER` (`turbo - small`, 33 speakers) was **-3.97 [-4.65, -3.34] pp**. Utterance-level (secondary) -3.97 [-4.78, -3.26] pp.

## Stratum B1 - Earnings-21 long-form (15 full calls, 9 sectors, 3 seeds)

| Model (CUDA fp16) | Corpus WER % mean [min, max] | Macro WER % | Loop episodes/seed | Loop calls/seed | Runaway/seed | `#17` loop calls/seed | Short appends/seed | TS viol. rate | VAD kept | Standalone peak VRAM MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `small` | **19.16** [19.15, 19.17] | 17.71 | 19 / 19 / 19 | 12 / 12 / 12 | 0 / 0 / 0 | 15 / 15 / 15 | 0 / 0 / 0 | 0.0000% | 85.8% | 1472 |
| `large-v3-turbo` | **18.05** [18.04, 18.06] | 16.67 | 16 / 15 / 15 | 12 / 12 / 11 | 0 / 0 / 0 | 15 / 15 / 15 | 0 / 0 / 0 | 0.0000% | 85.8% | 2752 |

- Recording-level corpus-weighted `ΔWER` (`turbo - small`) was **-1.11 [-1.54, -0.68] pp**. Equal-weight macro change was -1.04 [-1.39, -0.70] pp. Calls with lower turbo WER **13/15**.

| Call ID | Sector | Duration (min) | Ref words | `small` WER % | `turbo` WER % | `ΔWER` pp |
|---|---|---:|---:|---:|---:|---:|
| `earnings21:4344338` | Conglomerate | 45.4 | 6946 | 9.30 | 8.41 | -0.89 |
| `earnings21:4359971` | Industrial Goods | 62.7 | 9604 | 15.86 | 15.98 | +0.12 |
| `earnings21:4360717` | Consumer Goods | 75.2 | 11915 | 18.30 | 15.69 | -2.61 |
| `earnings21:4364366` | Basic Materials | 58.4 | 8261 | 14.27 | 13.05 | -1.22 |
| `earnings21:4366522` | Healthcare | 30.3 | 4126 | 7.17 | 6.50 | -0.68 |
| `earnings21:4375653` | Healthcare | 57.9 | 9502 | 46.46 | 45.35 | -1.12 |
| `earnings21:4384964` | Utilities | 67.0 | 9886 | 56.93 | 55.33 | -1.60 |
| `earnings21:4385072` | Technology | 42.7 | 6503 | 11.47 | 10.32 | -1.15 |
| `earnings21:4385388` | Consumer Goods | 72.4 | 11384 | 7.62 | 6.56 | -1.05 |
| `earnings21:4386541` | Services | 18.3 | 2726 | 6.71 | 6.31 | -0.40 |
| `earnings21:4387332` | Services | 21.8 | 4038 | 9.83 | 8.49 | -1.34 |
| `earnings21:4387383` | Financial | 36.0 | 3673 | 16.37 | 15.53 | -0.84 |
| `earnings21:4394084` | Technology | 29.3 | 3636 | 27.83 | 26.08 | -1.75 |
| `earnings21:4397800` | Conglomerate | 46.2 | 7974 | 8.62 | 8.78 | +0.16 |
| `earnings21:4397829` | Conglomerate | 74.5 | 11394 | 8.88 | 7.66 | -1.22 |

## Stratum B2 - Production 30 s overlapping windows + 16 silence probes (3 seeds)

| Model (CUDA fp16) | Real windows | Loop windows/seed | Silence-probe hallucinations/seed | Real silent hall./elig. | Speech-active empty/seed | Non-EN/seed | Timestamps OK | Standalone peak VRAM MiB |
|---|---:|---:|---:|---:|---:|---:|:---:|---:|
| `small` | 582 | 21 / 19 / 22 | 0 / 0 / 0 | 0/0 | 0 / 0 / 0 | 0 / 0 / 0 | yes | 1536 |
| `large-v3-turbo` | 582 | 18 / 20 / 18 | 0 / 0 / 0 | 0/0 | 0 / 0 / 0 | 0 / 0 / 0 | yes | 2752 |

## VRAM budget calibration & co-resident check

| Model | PyTorch CUDA ctx MiB | Peak w/ torch ctx MiB | In-process delta MiB | Calibrated budget (+15%, ceil 256) MiB | Post-unload MiB | VRAM drop MiB |
|---|---:|---:|---:|---:|---:|---:|
| `small` | 628 | 1376 | 748 | **1024** | 628 | 748 |
| `large-v3-turbo` | 628 | 2784 | 2156 | **2560** | 628 | 2156 |

- **Realistic 3-model co-resident peak** (`Qwen3-VL-2B` batch-8 + `ParaSpeechCLAP` `caption_batch(8)` + `large-v3-turbo` 30 s windows): **16070 MiB** (after Qwen3-VL: 5354 MiB, +CLAP: 13916 MiB, +turbo: 16006 MiB, after ASR unload and PyTorch cache flush: 7056 MiB).

## ABBA RTF throughput, limiter profile & warmed E2E share

- **ABBA verdict (6 runs/side, exact permutation Mann-Whitney U):** **Timing difference unverified** for `large-v3-turbo` vs `small` (turbo median **0.01123** [range 0.01076-0.01195] vs small median **0.01041** [range 0.01016-0.01153], ratio `1.079x`, two-sided `p = 0.0649`, contamination flagged: `no`).
- **Warmed E2E (`small`, 16 windows / 480.0 s):** total `6.0829 s` (estimated decode `0.2141 s`, ASR `4.7553 s` [**78.17%**], features `0.0786 s`, ParaSpeechCLAP `0.937 s`, Qwen3-VL-2B `0.0979 s`).
- **Warmed E2E (`large-v3-turbo`, 16 windows / 480.0 s):** total `6.2015 s` (estimated decode `0.2094 s`, ASR `4.8921 s` [**78.89%**], features `0.0774 s`, ParaSpeechCLAP `0.9389 s`, Qwen3-VL-2B `0.0837 s`).
- **Unreported stage ablation (`small`, 600.0 s):** raw `0.00916` (CPU/wall `1.79x`) -> +VAD `0.01050` -> +word_timestamps `0.01064` (`225.1 words/s`).
- **Unreported stage ablation (`large-v3-turbo`, 600.0 s):** raw `0.00940` (CPU/wall `1.72x`) -> +VAD `0.01050` -> +word_timestamps `0.01039` (`229.1 words/s`).
- Display GPU compute was observed in 12/12 runs. Peak sampled foreign memory was 256 MiB. Complete mid-run process identity coverage is missing. Xid change: `0`.
- The ablation measures VAD and word-timestamp effects. The saved profile lacks the GPU activity samples needed to resolve the GPU-side limiter.

## CPU `int8` sanity check (un-gated, 15 Stratum A utterances, 4 threads)

| Model (CPU int8) | Load s | Wall s | Audio s | RTF | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|
| `small` | 2.428 | 12.324 | 71.71 | 0.1719 | 667.2 |
| `large-v3-turbo` | 7.475 | 50.971 | 71.71 | 0.7108 | 1684.1 |

## Provenance, licensing & known limitations

- LibriSpeech `test-other` is from Panayotov et al. (ICASSP 2015), CC BY 4.0. [OpenSLR SLR12](https://www.openslr.org/12)
- Earnings-21 is from Del Rio et al. (Interspeech 2021), CC BY-SA 4.0, from the [Distil-Whisper Parquet mirror](https://huggingface.co/datasets/distil-whisper/earnings21). The report contains aggregate call and window metrics. [Rev.ai dataset](https://github.com/revdotcom/speech-datasets/tree/main/earnings21)
- **Model weights:** `Systran/faster-whisper-small` and `mobiuslabsgmbh/faster-whisper-large-v3-turbo` (MIT, CTranslate2 conversion of `openai/whisper-large-v3-turbo`), plus `openai/whisper-large-v3-turbo` `normalizer.json` (MIT).
- Both datasets were held out from `#3` and `#17` configuration selection. Whisper pretraining overlap is unknown. B1 stresses full-recording multi-window decoding. B2 measures the overlapping 30 s windows used by `media-index` in production.
