# media-index

A local index of what is inside your files, so other programs can search them
by description and lay them out by meaning.

You pick the folders. The indexer reads pictures, embeds them in one shared
vector space, and keeps the vectors in a single SQLite file. Other programs ask
it questions over a Unix socket (`$XDG_RUNTIME_DIR/media-index.sock`). None of
them needs to run anything in the background.

## Protocol & Architecture

- Socket protocol contract: [docs/socket-protocol-v1.md](docs/socket-protocol-v1.md)
- Default image-layout backend: `google/siglip2-so400m-patch14-384` (`1152D`,
  matched `bfloat16` GPU/CPU, calibrated `peak_vram_mib = 3840 MiB`, verified
  `device: "cpu" | "gpu" | "auto"` path with GPU/CPU min cosine `>= 0.999`
  across 10 classes; provisional validation winner under the `+2.00 pp` rule
  pending a larger paired confirmation in `poipoi300/media-index#2`;
  `google/siglip2-base-patch16-224` is available via `--model` for lighter
  `2048 MiB` VRAM and `20.5 ms` warm CPU batch-1 fallback).
  See [evals/results/image_layout_eval_v1.md](evals/results/image_layout_eval_v1.md)
  for the full RTX 5090 PCA clustering and latency evaluation.
- Planned clients:
  - **[Strata](https://github.com/lgse/strata)**: a "Contents" mode in Ctrl+K.
  - **[Mixed Media Spatial Renderer](https://github.com/poipoi300/Mixed-Media-Spatial-Renderer)**:
    an `embedding_api` server for PCA, selectable PCs, text axes, and search.
  - **[poi-nodes](https://github.com/poipoi300/poi-nodes)**: on-demand image
    embedding (`embed_images`) and single-GPU VRAM yield leases (`gpu_evict_if_idle`).

## Setup & Run

Python 3.12+, managed with [uv](https://docs.astral.sh/uv/):

```sh
# With PyTorch + Transformers layout encoder
uv sync --extra gpu --group dev
uv run media-index daemon
uv run media-index index /path/to/images --steps 1 --batch-size 32
uv run media-index status

# Override model, VRAM budget, or force CPU-only / deterministic stub backend
uv run media-index daemon --model google/siglip2-base-patch16-224 --peak-vram-mib 2048
uv run media-index daemon --cpu-only
uv run media-index daemon --backend stub
```

## Verification

```sh
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests

# Optional live CUDA/CPU winning-model integration test (in a CUDA torch+transformers venv):
MEDIA_INDEX_RUN_LIVE_GPU_TESTS=1 PYTHONPATH=src python -m pytest tests/test_transformers_backend.py -q
```
