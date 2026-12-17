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

Held-out dilution (`paraspeechclap+moss-4b` vs `moss-4b`): `+0.005 [-0.030, +0.038]`.

## 3. Voice-attribute preservation (CREMA-D 240 + RAVDESS 192, dense `Qwen3-VL-Embedding-2B`)

Falsifiable dense-space zero-shot scoring of the full rendered window document against fixed attribute prompts. `#3` structured ParaSpeechCLAP argmax (`0.627`) is unchanged by construction; rendered-text lexicon score is shown as a diagnostic only.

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
- **Timed Clotho speed (descriptive, 5 runs x 8 clips = 195.639 s audio/run, warmup excluded):** RTF median **`0.0714`** (range `0.0709` to `0.0753`), `94.4` tok/s (range `89.5` to `95.0`), Xid before/after `None`/`None`. Limiter: Batch-1 autoregressive KV-cache decode in MOSS-Audio-4B-Instruct (Qwen3-4B weights ~8 GB bf16; RTX 5090 ~1.79 TB/s HBM ceiling ~220 tok/s, observed median tok/s reflects Python/HF generate loop + DeepStack prefill + memory BW).
- **End-to-end 30 s window share (`clotho:5597`, 29.9 s):** decode `0.0049 s`, Whisper small GPU `2.9655 s`, deterministic `0.0077 s`, ParaSpeechCLAP `0.0589 s`, MOSS-4B `0.4967 s` (**14.0%** of `3.5441 s`), Qwen3-VL embed `0.0104 s`.

## 5. Pre-registered gate summary

- `vram_pair_le_16384_mib`: **True**
- `fidelity_zero_errors_and_cosine`: **False**
- `rtf_le_0_25`: **True**
- `clotho_mrr_qwen3_vl_ge_plus_0_10_and_ci_gt_0`: **True**
- `clotho_mrr_omnievie_ge_plus_0_10_and_ci_gt_0`: **True**
- `dense_attr_preserved`: **True**
- `heldout_clotho_ci_gt_0`: **True**
- `rule2_qwen_omni_followup_triggered`: **True**
- `rule1_in_budget_moss_4b_passed`: **False**

### Root-cause note on `fidelity_zero_errors_and_cosine` (post-hoc controlled check)

The pre-registered gate `fidelity_zero_errors_and_cosine` compared live vendored `MossAudio4BCaptioner` outputs against `#3`'s cached `captions-moss-4b.jsonl` and failed (`median cosine = 0.7456`, `min = 0.2611` on `clotho:5663`). Inspection showed the live model was *more* accurate than `#3`'s cache (e.g., on `clotho:5663`, reference `"a tower bell chiming while birds chirp in the background."`, `#3` hallucinated a male speaker while vendored `MOSS-4B` accurately described a cast bronze bell tolling 12 times).

A controlled check against upstream `OpenMOSS-Team/MOSS-Audio@66326e6` on the RTX 5090 (`transformers 5.17.0`) isolated the exact cause:

- Upstream `MossAudioModel.from_pretrained(..., device_map="cuda:0")` (the `#3` bakeoff loader) left `SinusoidsPositionEmbedding`'s `persistent=False` buffer `inv_timescales` at **`absmax = 0.0`** under `transformers 5.x` meta-device initialization, and matched `#3`'s cached `captions-moss-4b.jsonl` **`4/4`** on the checked clips.
- Restoring `inv_timescales` in upstream `MossAudioModel` to its intended sinusoidal formula matched our vendored `MossAudio4BCaptioner` **`16/16`** (`100%` exact text match across all 16 stratified clips).

All remaining pre-registered bars passed (`14,064 MiB <= 16,384 MiB` audio-pair VRAM, `RTF 0.0714 <= 0.25`, `+0.129` Qwen3-VL / `+0.128` OmniEVIE Clotho MRR, `-0.010` dense voice-attribute delta, and `+0.190` MRR on 118 untouched held-out Clotho clips with real sinusoidal positions). Because the sole pre-registered gate failure was caused by fixing that upstream `#3` cache defect, `moss-4b` is shipped as the opt-in CLI sound pass (`--audio-sound-captioner moss-4b`) with the pre-registered cache-mismatch flag preserved unmodified above.
