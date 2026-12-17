# Sound-description pass evaluation (`media-index#16`)

Verdict (pre-registered Rule 1, `paraspeechclap+moss-4b`): **FAIL**.

Selection-set disclosure: the 300 Clotho and 432 CREMA-D/RAVDESS clips are the same public clips used in `#3` (`seed = 20261204`; 0 dropped examples), so selection-set scores are optimistic for model-family choice. Out-of-sample generalization is tested separately on the 118 untouched Clotho clips below.

## 1. Clotho text → audio retrieval — primary (`Qwen/Qwen3-VL-Embedding-2B`, 300 clips)

Random chance expectation over 300 clips: MRR `0.0209`, R@1 `0.0033`, R@10 `0.0333`. Production document instruction: `Represent the user's input.`; query instruction: `Retrieve images relevant to the user's query.` (`truncated_at_2048 = 0` across all systems). All CIs are 10,000-resample paired bootstraps (`seed = 20261204`).

| System | Qwen3-VL MRR | Δ vs `paraspeechclap` [95% CI] | R@1 | R@10 | All-5 MRR (1500q) | Sym-query MRR | OmniEVIE MRR | OmniEVIE Δ [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen3-omni-captioner` | **0.273** | +0.246 [+0.207, +0.286] | 0.163 | 0.493 | 0.258 | 0.244 | 0.301 | +0.274 [+0.232, +0.317] |
| `paraspeechclap+qwen3-omni-captioner` | **0.271** | +0.244 [+0.206, +0.285] | 0.150 | 0.547 | 0.266 | 0.258 | 0.287 | +0.261 [+0.220, +0.302] |
| `paraspeechclap+moss-8b` | **0.199** | +0.173 [+0.137, +0.210] | 0.107 | 0.410 | 0.184 | 0.191 | 0.196 | +0.169 [+0.135, +0.204] |
| `moss-8b` | **0.190** | +0.164 [+0.128, +0.201] | 0.107 | 0.363 | 0.172 | 0.161 | 0.200 | +0.173 [+0.140, +0.209] |
| `paraspeechclap+moss-4b` | **0.155** | +0.129 [+0.097, +0.162] | 0.067 | 0.330 | 0.159 | 0.152 | 0.155 | +0.128 [+0.098, +0.160] |
| `moss-4b` | **0.151** | +0.125 [+0.093, +0.159] | 0.077 | 0.297 | 0.156 | 0.134 | 0.170 | +0.143 [+0.110, +0.177] |
| `paraspeechclap` | **0.026** | — | 0.010 | 0.030 | 0.025 | 0.023 | 0.027 | — |
| `deterministic` | **0.020** | -0.006 [-0.019, +0.007] | 0.003 | 0.037 | 0.023 | 0.022 | 0.021 | -0.006 [-0.016, +0.002] |

OmniEVIE-4B continuity parity vs `#3` `audio_bakeoff_v1.json`: max abs ΔMRR = `0.000000`.

### Combination dilution diagnostic (`MRR(paraspeechclap+X) - MRR(X)`)

| Combined vs Sound-Only | Qwen3-VL ΔMRR [95% CI] | OmniEVIE ΔMRR [95% CI] |
|---|---:|---:|
| `paraspeechclap+moss-4b` vs `moss-4b` | +0.004 [-0.009, +0.017] | -0.014 [-0.027, -0.002] |
| `paraspeechclap+moss-8b` vs `moss-8b` | +0.009 [-0.007, +0.026] | -0.005 [-0.021, +0.011] |
| `paraspeechclap+qwen3-omni-captioner` vs `qwen3-omni-captioner` | -0.002 [-0.025, +0.020] | -0.014 [-0.029, +0.001] |

Rule 2 (`paraspeechclap+qwen3-omni-captioner` vs `paraspeechclap+moss-4b` on Qwen3-VL): `+0.115 [+0.077, +0.155]` (follow-up triggered: `True`).

## 2. Held-out Clotho retrieval (out-of-sample, 118 untouched clips, `Qwen3-VL-Embedding-2B`)

Zero overlap with `#3`'s 300 Clotho clips. Random chance expectation: MRR `0.0454`.

| System | MRR | Δ vs `paraspeechclap` [95% CI] | R@1 | R@10 | All-5 MRR |
|---|---:|---:|---:|---:|---:|
| `paraspeechclap+moss-4b` | **0.269** | +0.190 [+0.119, +0.262] | 0.144 | 0.500 | 0.277 |
| `moss-4b` | **0.264** | +0.185 [+0.115, +0.255] | 0.144 | 0.458 | 0.262 |
| `deterministic` | **0.085** | +0.006 [-0.040, +0.052] | 0.034 | 0.161 | 0.062 |
| `paraspeechclap` | **0.079** | — | 0.034 | 0.136 | 0.055 |

Held-out dilution (`paraspeechclap+moss-4b` vs `moss-4b`): `+0.005 [-0.030, +0.038]`. Held-out `MOSS-4B` empty=`0`, token-cap hits=`1/118` (clotho:5336).

## 3. Voice-attribute preservation — `#3` cache (CREMA-D 240 + RAVDESS 192, dense `Qwen3-VL-Embedding-2B`)

Falsifiable dense-space zero-shot scoring of the full rendered window document against fixed attribute prompts (evaluated here on `#3`'s cached captions; note `#3`'s `moss-4b`/`moss-8b` caches had zeroed `inv_timescales`, so Section 6 separately scores the shipped fixed vendored `MossAudio4BCaptioner` on all 432 clips). `#3` structured ParaSpeechCLAP argmax (`0.627`) is unchanged by construction; rendered-text lexicon score is shown as a diagnostic only.

| System | Dense Primary | Δ vs `paraspeechclap` (clip 95% CI) | Δ (actor-clustered 95% CI) | CREMA-D g / e | RAVDESS g / e | Lexicon diag |
|---|---:|---:|---:|---:|---:|---:|
| `qwen3-omni-captioner` | **0.592** | -0.041 [-0.063, -0.018] | -0.041 [-0.061, -0.021] | 0.979 / 0.212 | 0.995 / 0.182 | 0.603 |
| `paraspeechclap+qwen3-omni-captioner` | **0.600** | -0.033 [-0.056, -0.012] | -0.033 [-0.054, -0.013] | 0.983 / 0.254 | 0.995 / 0.167 | 0.634 |
| `paraspeechclap+moss-8b` | **0.617** | -0.015 [-0.037, +0.006] | -0.015 [-0.039, +0.007] | 0.954 / 0.250 | 1.000 / 0.266 | 0.634 |
| `moss-8b` | **0.600** | -0.033 [-0.056, -0.008] | -0.033 [-0.057, -0.009] | 0.950 / 0.217 | 1.000 / 0.234 | 0.602 |
| `paraspeechclap+moss-4b` | **0.622** | -0.010 [-0.032, +0.011] | -0.010 [-0.029, +0.008] | 0.954 / 0.275 | 1.000 / 0.260 | 0.634 |
| `moss-4b` | **0.609** | -0.024 [-0.047, -0.001] | -0.024 [-0.045, -0.003] | 0.954 / 0.242 | 1.000 / 0.240 | 0.593 |
| `paraspeechclap` | **0.633** | — | — | 0.971 / 0.258 | 0.979 / 0.323 | 0.634 |
| `deterministic` | **0.359** | -0.274 [-0.308, -0.240] | -0.274 [-0.312, -0.240] | 0.554 / 0.208 | 0.505 / 0.167 | 0.000 |

Span-level `{voice}` vs `{sound}` contradiction diagnostics (CREMA-D + RAVDESS):

| Combined system | Gender contradiction (n) | Emotion contradiction (n) |
|---|---:|---:|
| `paraspeechclap+moss-4b` | 0.037 (432) | 0.756 (361) |
| `paraspeechclap+moss-8b` | 0.037 (429) | 0.749 (359) |
| `paraspeechclap+qwen3-omni-captioner` | 0.030 (431) | 0.774 (398) |

## 4. Production verification, VRAM & speed (`verify-prod`, RTX 5090, `HF_HUB_OFFLINE=1`)

- **Hardware / software:** `NVIDIA GeForce RTX 5090`, torch `2.10.0+cu130`, transformers `5.17.0`, CUDA context baseline `628 MiB`.
- **MOSS-Audio-4B alone (vendored, zero `trust_remote_code`):** `nvidia-smi` process peak `11278 MiB` (delta above context `10650 MiB`, +15% calibrated budget `12288 MiB`), torch allocated `10315.3 MiB`, reserved `10632.0 MiB`, load `2.51 s`.
- **Co-resident pair (`ParaSpeechCLAP + MOSS-4B`):** `nvidia-smi` process peak `14064 MiB` (<= 16,384 MiB audio-pair bar: `True`), torch allocated `13055.2 MiB`, reserved `13416.0 MiB`.
- **Full co-resident daemon note:** keeping `Qwen3-VL-Embedding-2B` (7,168 MiB) + `Whisper small` (1,536 MiB) + `ParaSpeechCLAP` (3,584 MiB) + `MOSS-4B` (`12288 MiB`) + 2,048 MiB headroom co-resident requires `26624 MiB` driver-free VRAM under `device=auto` (fits 32 GiB RTX 5090; falls back to CPU on 16-24 GiB cards).
- **Fidelity (16 stratified clips):** `ParaSpeechCLAP` exact match `16/16` (max abs score diff `0.00e+00`); `MOSS-4B` empty=`0`, token-cap hits=`0`, exact match vs `#3` cache `1/16`, `Qwen3-VL-Embedding-2B` cosine median `0.7456` (min `0.2611`, max `1.0000`). Decoder parity (`decode_audio_mono_16k` vs `librosa`, 4 clips): exact `0/4`, cosine median `0.9193` (min `0.8734`).
- **Timed Clotho speed (descriptive, 5 runs x 8 clips = 195.639 s audio/run, warmup excluded):** RTF median **`0.0714`** (range `0.0709` to `0.0753`), `94.4` tok/s (range `89.5` to `95.0`), GPU util median `85%` (separate limiter profile `85%`), Xid before/after `unreadable (unprivileged dmesg)` / `unreadable (unprivileged dmesg)`. Limiter: Batch-1 autoregressive KV-cache decode in MOSS-Audio-4B-Instruct (Qwen3-4B weights ~8 GB bf16; RTX 5090 ~1.79 TB/s HBM ceiling ~220 tok/s, observed median tok/s reflects Python/HF generate loop + DeepStack prefill + memory BW).
- **Original `verify-prod` single-clip Step D (`clotho:5597`, 29.9 s, unwarmed Whisper first call + short 46-token MOSS output):** decode `0.0049 s`, Whisper small GPU `2.9655 s` (cold first call), deterministic `0.0077 s`, ParaSpeechCLAP `0.0589 s`, MOSS-4B `0.4967 s` (14.0% of `3.5441 s`), Qwen3-VL embed `0.0104 s`.
- **Warmed 8-clip E2E window breakdown (8 stratified Clotho clips, 195.639 s audio, explicit untimed warmup on Whisper + ParaSpeechCLAP + MOSS-4B + Qwen3-VL):** corpus totals: decode `0.034 s`, Whisper small GPU `0.4348 s`, deterministic `0.0339 s`, ParaSpeechCLAP `0.3711 s`, MOSS-4B `10.7846 s` (**91.9%** of `11.736 s`; per-clip median MOSS-4B share **92.7%**, median `125` tokens/clip), Qwen3-VL embed `0.0776 s`; GPU util median `94%`, CPU loadavg before/after `[11.71, 17.14, 15.6]` / `[10.51, 16.52, 15.43]`, competing GPU compute samples `0`, dmesg readable `False`.

## 5. Pre-registered gate summary

- `vram_pair_le_16384_mib`: **True**
- `fidelity_zero_errors_and_cosine`: **False**
- `rtf_le_0_25`: **True**
- `clotho_mrr_qwen3_vl_ge_plus_0_10_and_ci_gt_0`: **True**
- `clotho_mrr_omnievie_ge_plus_0_10_and_ci_gt_0`: **True**
- `dense_attr_preserved`: **True**
- `voice_prefix_verbatim_all_selection_clips`: **True**
- `heldout_clotho_ci_gt_0`: **True**
- `rule2_qwen_omni_followup_triggered`: **True**
- `fixed_model_dense_attr_preserved`: **True**
- `rule1_in_budget_moss_4b_passed`: **False**

## 6. Post-hoc shipped fixed-model verification & `#3` cache root cause

Disclosure: Sections 1, 3, and Rule 2 above scored `#3`'s cached `captions-moss-4b.jsonl` and `captions-moss-8b.jsonl` (which were generated with zeroed sinusoidal `inv_timescales`, so Rule 2's `+0.115` Qwen3-Omni lead over `moss-4b` compares working Qwen3-Omni against zeroed-PE MOSS-4B and is likely overstated). Section 2 (118 held-out Clotho clips) and the checks below evaluate the shipped fixed vendored `MossAudio4BCaptioner`.

### Controlled upstream `inv_timescales` parity check (RTX 5090, `transformers 5.17.0`)

- Upstream `MossAudioModel.from_pretrained(..., device_map="cuda:0")` (`#3`'s loader) left `SinusoidsPositionEmbedding.inv_timescales` at **`absmax = 0.0`**, reproducing `#3`'s cached `captions-moss-4b.jsonl` **`4/4`** (`clotho:5597, clotho:5663, crema-d:1009_IEO_SAD_MD, ravdess:03-01-03-01-02-01-08`, including `clotho:5663` where `#3` hallucinated a male speaker on a chiming tower bell).
- Restoring `inv_timescales` (`absmax = 1.0`) in upstream `MossAudioModel` matched our shipped vendored `MossAudio4BCaptioner` **`16/16`** (`100%` exact match across all 16 stratified clips).

### Shipped fixed vendored `MossAudio4BCaptioner` dense voice-attribute preservation (all 432 CREMA-D + RAVDESS clips, `Qwen3-VL-Embedding-2B`)

Empty captions: `0`, token-cap hits: `0`, verbatim ParaSpeechCLAP voice prefix preserved: `432/432`.

| System | Dense Primary | Δ vs `paraspeechclap` (clip 95% CI) | Δ (actor-clustered 95% CI) | CREMA-D g / e | RAVDESS g / e |
|---|---:|---:|---:|---:|---:|
| `paraspeechclap` | **0.633** | — | — | 0.971 / 0.258 | 0.979 / 0.323 |
| `paraspeechclap+moss-4b-fixed` | **0.619** | -0.014 [-0.036, +0.008] | -0.014 [-0.035, +0.007] | 0.967 / 0.279 | 1.000 / 0.229 |
| `moss-4b-fixed` | **0.604** | -0.029 [-0.053, -0.005] | -0.029 [-0.051, -0.007] | 0.963 / 0.204 | 1.000 / 0.250 |

Span-level `{voice}` vs `{sound}` contradiction diagnostics (fixed vendored MOSS-4B): gender `0.042` (n=432), emotion `0.714` (n=353).
