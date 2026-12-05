# Live GPU audio bakeoff (`media-index#3`)

Attribute clips: 240 CREMA-D and 192 RAVDESS speech clips, balanced by emotion and sex. Free-text captions are scored by their first gender word and first non-negated emotion word (`evals/audio_lexicon.py`); ParaSpeechCLAP is scored by zero-shot argmax over the same label sets. Primary = mean over both datasets of (gender balanced accuracy + emotion balanced accuracy) / 2. Chance: gender 0.50, emotion 0.167 (CREMA-D) and 0.125 (RAVDESS).

| Captioner | Primary | Δ vs MOSS-4B [95% CI] | CREMA-D gender / emotion | RAVDESS gender / emotion | Emotion coverage | Age / accent mentioned | RTF (Clotho) | Peak VRAM MiB | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `paraspeechclap` | **0.627** | +0.034 [+0.011, +0.057] | 0.971 / 0.221 | 0.979 / 0.339 | 1.00 | 0.00 / 0.00 | 0.002 | 3036.3 | 0 |
| `qwen3-omni-captioner` | **0.603** | +0.009 [-0.009, +0.029] | 0.975 / 0.196 | 0.995 / 0.245 | 0.93 | 0.45 / 0.74 | 0.013 | 28667 | 0 |
| `moss-8b` | **0.602** | +0.009 [-0.007, +0.025] | 0.946 / 0.171 | 1.000 / 0.292 | 0.84 | 0.74 / 0.18 | 0.152 | 17565.8 | 0 |
| `moss-4b` | **0.593** | ref | 0.954 / 0.179 | 1.000 / 0.240 | 0.85 | 0.98 / 0.59 | 0.095 | 10259.9 | 0 |
| `deterministic` | **0.000** | -0.593 [-0.608, -0.579] | 0.000 / 0.000 | 0.000 / 0.000 | 0.00 | 0.00 / 0.00 | 0.000 | 0.0 | 0 |

## Clotho text -> audio retrieval (300 clips; each query is one held-out official reference caption of its clip)

| System | MRR | R@1 | R@10 |
|---|---:|---:|---:|
| `omnievie+qwen3-omni-captioner` | **0.301** | 0.187 | 0.563 |
| `ovis-native-audio` | **0.225** | 0.130 | 0.383 |
| `omnievie+moss-8b` | **0.200** | 0.097 | 0.407 |
| `omnievie+moss-4b` | **0.170** | 0.087 | 0.323 |
| `omnievie+paraspeechclap` | **0.027** | 0.003 | 0.057 |
| `omnievie+deterministic` | **0.021** | 0.000 | 0.053 |

## ASR: LibriSpeech test-clean (200 utterances)

| Configuration | WER | ΔWER vs `asr-small-cpu-int8` [95% CI] | RTF (incl. / excl. first utterance) | Timestamps monotonic / in range | Load s | Peak process VRAM MiB |
|---|---:|---:|---:|---:|---:|---:|
| `asr-large-v3-cuda-float16` | **0.0963** | +0.0623 [+0.0292, +0.0994] | 0.0454 / 0.0389 | 1.00 / 1.00 | 1.9 | — |
| `asr-small-cpu-int8` | **0.0340** | — | 0.1582 / 0.1577 | 1.00 / 1.00 | 21.9 | — |
| `asr-small-cuda-float16` † | **0.0315** | -0.0024 [-0.0088, +0.0020] | 0.0177 / 0.0173 | 1.00 / 1.00 | 1.0 | 1312 |

† Added after the rule-4 decision (post hoc), when audio moved onto the GPU slot. Peak VRAM is the process total from nvidia-smi, CUDA context included.
