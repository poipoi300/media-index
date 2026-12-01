# media-index

A local index of what is inside your files, so other programs can search them
by description and lay them out by meaning.

You pick the folders. The indexer reads pictures, embeds them in one shared
vector space, and keeps the vectors in a single SQLite file. Other programs ask
it questions over a Unix socket (`$XDG_RUNTIME_DIR/media-index.sock`). None of
them needs to run anything in the background.

## Protocol & Architecture

- Socket protocol contract: [docs/socket-protocol-v1.md](docs/socket-protocol-v1.md)
- Planned clients:
  - **[Strata](https://github.com/lgse/strata)**: a "Contents" mode in Ctrl+K.
  - **[Mixed Media Spatial Renderer](https://github.com/poipoi300/Mixed-Media-Spatial-Renderer)**:
    an `embedding_api` server for PCA, selectable PCs, text axes, and search.
  - **[poi-nodes](https://github.com/poipoi300/poi-nodes)**: on-demand image
    embedding (`embed_images`) and single-GPU VRAM yield leases (`gpu_evict_if_idle`).

## Setup & Run

Python 3.12+, managed with [uv](https://docs.astral.sh/uv/):

```sh
uv sync --group dev
uv run media-index daemon
uv run media-index index /path/to/images --steps 1 --batch-size 32
uv run media-index status
```

## Verification

```sh
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests
```
