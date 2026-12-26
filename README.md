# media-index

A local index of what is inside your files, so other programs can search them
by description and lay them out by meaning.

You pick the folders. The indexer reads pictures, embeds them in one shared
vector space, and keeps the vectors in a single SQLite file. Other programs ask
it questions over a Unix socket (`$XDG_RUNTIME_DIR/media-index.sock`). None of
them needs to run anything in the background.

## Protocol & Architecture

- Socket protocol contract: [docs/socket-protocol-v1.md](docs/socket-protocol-v1.md)
- Default embedding backend: `Qwen/Qwen3-VL-Embedding-2B` (images, document pages,
  native video segments and text in one space; `peak_vram_mib = 7168 MiB`). It won the
  `poipoi300/media-index#2` bakeoff on macro MRR and passes the layout PCA gate; see
  [evals/results/bakeoff_public_v1.md](evals/results/bakeoff_public_v1.md) and
  [evals/results/pca_gate_v1.md](evals/results/pca_gate_v1.md). Text queries use a retrieval
  instruction that raised macro MRR from 0.780 to 0.828; see
  [evals/results/query_instruction_v1.md](evals/results/query_instruction_v1.md).
  `google/siglip2-so400m-patch14-384` (`3840 MiB`) and `google/siglip2-base-patch16-224`
  (`2048 MiB`) remain available via `--model` for a lighter image-only layout; their
  evaluation is in [evals/results/image_layout_eval_v1.md](evals/results/image_layout_eval_v1.md).
- `--model tencent/OmniEVIE-4B` (`12288 MiB`) indexes into OmniEVIE-4B's multi-vector space
  (at most 128 x 64D int8 vectors per image, page or video segment). Search ranks with its
  gated MaxSim; the 64D mean vector is the layout vector. Text axes (`score_texts`,
  `score_texts_paths`) score each file by the same gated MaxSim over its stored multi-vectors
  (`scoring_mode` `maxsim`); `score_texts_paths` encodes an image outside the index once and
  caches its multi-vectors by content; `score_paths` still scores the mean vector by cosine
  (`cosine_mu_avg`). It runs only on CUDA: `auto` never falls back to
  the CPU (indexing holds under a yield lease; short VRAM gives the retryable
  `insufficient_vram`), layout fits still may, and it needs the `omnievie` extra with a
  flash-attn wheel matching your torch build (see [evals/README.md](evals/README.md) "GPU
  environment"). Image indexing decodes, preprocesses and pools photos in 4 worker processes,
  so the thread driving the GPU does not share Python's interpreter lock with that work. The
  workers add about 3.5–5.6 s to the first window after each model load and stay up until the
  model unloads. Each holds about 0.9 GiB of RAM, and images pass through `/dev/shm`. Video
  segments go to the model up to 8 per call: one thread preprocesses the next segment and
  `pool_workers` threads pool the previous ones during each forward pass. That made the
  multi-vector stage 21% faster than one segment at a time, measured on a loaded 32-thread
  host ([evals/results/omnievie_video_overlap_v1.md](evals/results/omnievie_video_overlap_v1.md)).
- Vision-only layout encoders, also via `--model`: `facebook/dinov2-with-registers-large`
  (`2304 MiB`) and the gated DINOv3 checkpoints (`facebook/dinov3-vitb16-pretrain-lvd1689m`,
  `facebook/dinov3-vitl16-pretrain-lvd1689m`, `facebook/dinov3-vith16plus-pretrain-lvd1689m`,
  `facebook/dinov3-convnext-large-pretrain-lvd1689m`; request access on Hugging Face and run
  `hf auth login` or set `HF_TOKEN`) group images by appearance, and
  `SmilingWolf/wd-eva02-large-tagger-v3` (`3072 MiB`, needs the `tagger` extra) is tuned for
  anime-style art. They have no text tower, so text queries fail with `unsupported_modality`.
- Default audio models (`poipoi300/media-index#3`, `poipoi300/media-index#16`): the
  ParaSpeechCLAP voice captioner when torch and transformers are installed (the `gpu` extra),
  and Whisper `small` transcripts when faster-whisper imports (the `audio` extra). An opt-in
  additive sound-description pass (`--audio-sound-captioner moss-4b` /
  `MEDIA_INDEX_AUDIO_SOUND_CAPTIONER=moss-4b`, vendored `OpenMOSS-Team/MOSS-Audio-4B-Instruct`)
  adds non-speech sound and music descriptions next to the voice tags. They run on the device
  the GPU slot grants; admission reserves VRAM for whichever models a slot still has to load,
  and eviction or a yield lease unloads them with the embedding model. See
  [evals/results/audio_bakeoff_v1.md](evals/results/audio_bakeoff_v1.md) and
  [evals/results/audio_sound_pass_v1.md](evals/results/audio_sound_pass_v1.md).
- Planned clients:
  - **[Strata](https://github.com/lgse/strata)**: a "Contents" mode in Ctrl+K.
  - **[Mixed Media Spatial Renderer](https://github.com/poipoi300/Mixed-Media-Spatial-Renderer)**:
    an `embedding_api` server for PCA, selectable PCs, text axes, and search.
  - **[poi-nodes](https://github.com/poipoi300/poi-nodes)**: on-demand image
    embedding (`embed_images`) and single-GPU VRAM yield leases (`gpu_evict_if_idle`).

## Setup & Run

Python 3.12.11+, 3.13.4+ or 3.14+, managed with [uv](https://docs.astral.sh/uv/). Earlier patch
releases lack `os.path.ALLOW_MISSING`, which indexing needs to resolve folders without passing
symlink loops through.

```sh
# With PyTorch + Transformers layout encoder
uv sync --extra gpu --group dev
uv run media-index daemon
uv run media-index index /path/to/images --steps 1 --batch-size 32
uv run media-index status

# Override model, VRAM budget, or force CPU-only / deterministic stub backend
uv run media-index daemon --model google/siglip2-so400m-patch14-384 --peak-vram-mib 3840
uv run media-index daemon --cpu-only
uv run media-index daemon --backend stub

# Whisper transcripts (the audio extra); voice captions come with the gpu extra; opt out per model
uv sync --extra audio --group dev
uv run media-index daemon --asr none --audio-captioner deterministic

# Optional additive non-speech sound & music descriptions next to voice tags (~12 GiB extra VRAM)
uv run media-index daemon --audio-sound-captioner moss-4b
```

The same options read `MEDIA_INDEX_BACKEND`, `MEDIA_INDEX_MODEL`, `MEDIA_INDEX_ASR`,
`MEDIA_INDEX_AUDIO_CAPTIONER` and `MEDIA_INDEX_AUDIO_SOUND_CAPTIONER`. Bakeoff results and the
decision rules behind them are in [evals/README.md](evals/README.md).

Upgrading an index built before transparency compositing marks legacy image rows once and
evicts cached ad-hoc/v2 image embeddings (recomputed on next request). The next `index_folders`
run for each layout checks those legacy images and re-embeds only the ones with transparent
pixels, leaving opaque image vectors untouched.

### Offline Qwen3-Omni sound descriptions

Use `enrich-audio` after indexing a folder with ParaSpeechCLAP when you want a second
sound-description pass. On Linux it uses the separate vLLM Python environment described in
[evals/README.md](evals/README.md#gpu-environment-rtx-5090-sm-120) and requires 30.0 GiB (30,720 MiB) of
driver-reported free VRAM before launch. Cache the
`cyankiwi/Qwen3-Omni-30B-A3B-Captioner-AWQ-4bit` checkpoint and the original embedding model
before running, or pass the captioner snapshot with `--qwen3-omni-model /path/to/local/snapshot`.
On hosts with multiple GPUs, set `CUDA_VISIBLE_DEVICES` to the device's GPU UUID. The interpreter
defaults to `~/.cache/media-index/venvs/vllm-audio/bin/python` and can be selected with
`--qwen3-omni-python` or `MEDIA_INDEX_QWEN3_OMNI_PYTHON`.

```sh
# Use the same database and embedding model in both commands.
media-index --db ./media.sqlite index ./clips --audio-captioner paraspeechclap
media-index --db ./media.sqlite enrich-audio ./clips
```

The command uses cached model files, appends each description after the stored voice tags in
the corresponding audio window, and re-embeds the updated documents on CPU by default after
the vLLM process exits. Use `--max-files 1` for a one-file trial or `--device gpu` to request GPU
re-embedding. Ctrl-C and SIGTERM stop the worker and clean up staged audio. Each invocation
pins the local checkpoint for both captioning and incremental freshness. Put replacement local
checkpoints in new snapshot directories. A normal indexing pass can regenerate the base audio
documents and supersede enrichment. Changing a file's audio documents also
invalidates vectors from its older audio pipeline in other layout spaces.

The earlier Rule 2 retrieval lead of +0.115 MRR used MOSS reference captions generated with
zeroed positional encodings. The corrected MOSS-4B held-out result uses a different split,
so the corrected head-to-head retrieval gap remains unmeasured. The historical Qwen3-Omni
combination also scored 0.600 on dense voice attributes versus 0.633 for ParaSpeechCLAP alone.
Preserving the exact voice tags keeps them in the indexed text, while the combined embedding
can still change dense voice-attribute retrieval. See the [sound-pass evaluation](evals/results/audio_sound_pass_v1.md).

## Verification

GitHub Actions runs Ruff, mypy, and the CPU test suite on pushes to `main` and pull requests ([.github/workflows/ci.yml](.github/workflows/ci.yml)).

```sh
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests

# Optional live CUDA/CPU winning-model integration test (in a CUDA torch+transformers venv):
MEDIA_INDEX_RUN_LIVE_GPU_TESTS=1 PYTHONPATH=src python -m pytest tests/test_transformers_backend.py -q

# Real-weight RTX 5090 tests (OmniEVIE batching, Qwen3-VL and ParaSpeechCLAP against the
# bakeoff runs); see evals/README.md for the GPU environment
MEDIA_INDEX_GPU_TESTS=1 HF_HUB_OFFLINE=1 PYTHONPATH=src python -m pytest -q \
  tests/test_omnievie_gpu.py tests/test_qwen3_vl_gpu.py tests/test_audio_captioner_gpu.py

# Isolated Qwen3-Omni smoke test with a reserved GPU and locally cached weights.
MEDIA_INDEX_QWEN3_OMNI_GPU_TESTS=1 uv run pytest -q -s tests/test_qwen3_omni.py -k live_rtx_5090
```
