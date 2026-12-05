# Live GPU audio bakeoff (`media-index#3`)

Attribute clips: 240 CREMA-D and 192 RAVDESS speech clips, balanced by emotion and sex. Free-text captions are scored by their first gender word and first non-negated emotion word (`evals/audio_lexicon.py`); ParaSpeechCLAP is scored by zero-shot argmax over the same label sets. Primary = mean over both datasets of (gender balanced accuracy + emotion balanced accuracy) / 2. Chance: gender 0.50, emotion 0.167 (CREMA-D) and 0.125 (RAVDESS).

| Captioner | Primary | Δ vs MOSS-4B [95% CI] | CREMA-D gender / emotion | RAVDESS gender / emotion | Emotion coverage | Age / accent mentioned | RTF (Clotho) | Peak VRAM MiB | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `paraspeechclap` | **0.627** | +0.034 [+0.002, +0.064] | 0.971 / 0.221 | 0.979 / 0.339 | 1.00 | 0.00 / 0.00 | 0.002 | 3036.3 | 0 |
| `qwen3-omni-captioner` | **0.603** | +0.010 [-0.009, +0.030] | 0.975 / 0.196 | 0.995 / 0.245 | 0.93 | 0.45 / 0.74 | 0.013 | 28667 | 0 |
| `moss-8b` | **0.602** | +0.007 [-0.008, +0.023] | 0.946 / 0.171 | 1.000 / 0.292 | 0.84 | 0.74 / 0.18 | 0.152 | 17565.8 | 0 |
| `moss-4b` | **0.593** | ref | 0.954 / 0.179 | 1.000 / 0.240 | 0.85 | 0.98 / 0.59 | 0.095 | 10259.9 | 0 |
| `deterministic` | **0.000** | -0.590 [-0.611, -0.569] | 0.000 / 0.000 | 0.000 / 0.000 | 0.00 | 0.00 / 0.00 | 0.000 | 0.0 | 0 |

## Clotho text -> audio retrieval (300 clips, one held-out reference caption per clip)

| System | MRR | R@1 | R@10 |
|---|---:|---:|---:|
| `omnievie+qwen3-omni-captioner` | **0.305** | 0.183 | 0.573 |
| `omnievie+moss-8b` | **0.202** | 0.100 | 0.420 |
| `omnievie+moss-4b` | **0.187** | 0.093 | 0.350 |
| `ovis-native-audio` | **0.138** | 0.077 | 0.237 |
| `omnievie+deterministic` | **0.027** | 0.003 | 0.053 |
| `omnievie+paraspeechclap` | **0.024** | 0.007 | 0.043 |

## ASR: LibriSpeech test-clean (200 utterances)

| Configuration | WER | RTF | Timestamps monotonic / in range | Load s |
|---|---:|---:|---:|---:|
| `asr-large-v3-cuda-float16` | **0.0963** | 0.0454 | 1.00 / 1.00 | 1.9 |
| `asr-small-cpu-int8` | **0.0340** | 0.1582 | 1.00 / 1.00 | 21.9 |
