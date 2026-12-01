"""Command-line interface for media-index."""

from __future__ import annotations

import argparse
import asyncio
import json
import signal
import sys
from pathlib import Path

from media_index.backend import StubImageBackend
from media_index.client import MediaIndexClient
from media_index.gpu_manager import GpuResourceManager
from media_index.indexer import MediaIndexer
from media_index.server import MediaIndexServer, default_db_path, default_socket_path
from media_index.store import MediaIndexStore


def _build_runtime(db_path: Path) -> tuple[MediaIndexStore, MediaIndexer]:
    store = MediaIndexStore(db_path)
    # Default stub is strictly CPU-only until the production GPU encoder lands
    # (see poipoi300/media-index#6).
    backend = StubImageBackend(simulate_gpu=False)
    gpu = GpuResourceManager(
        peak_vram_mib=backend.peak_vram_mib,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: backend.gpu_resident,
        supports_gpu=backend.supports_gpu,
    )
    indexer = MediaIndexer(store=store, backend=backend, gpu=gpu)
    return store, indexer


async def _run_daemon(socket_path: Path, db_path: Path) -> None:
    store, indexer = _build_runtime(db_path)
    server = MediaIndexServer(indexer, socket_path)
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop_event.set)
    await server.start()
    try:
        await stop_event.wait()
    finally:
        await server.stop()
        store.close()


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``media-index`` CLI."""
    parser = argparse.ArgumentParser(prog="media-index")
    parser.add_argument("--socket", type=Path, default=default_socket_path())
    parser.add_argument("--db", type=Path, default=default_db_path())

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("daemon", help="Run the Unix socket daemon")
    sub.add_parser("status", help="Query daemon status")

    idx_p = sub.add_parser("index", help="Index image folders in foreground")
    idx_p.add_argument("roots", nargs="+", help="Folder paths to index")
    idx_p.add_argument("--steps", type=int, default=None)
    idx_p.add_argument("--batch-size", type=int, default=32)

    emb_p = sub.add_parser("embed-images", help="Embed ad-hoc image paths via daemon")
    emb_p.add_argument("paths", nargs="+")
    emb_p.add_argument("--pool", choices=("mean", "max"), default="mean")
    emb_p.add_argument("--device", choices=("auto", "cpu", "gpu"), default="auto")

    args = parser.parse_args(argv)
    if args.command == "daemon":
        asyncio.run(_run_daemon(args.socket, args.db))
        return 0

    if args.command == "index":
        store, indexer = _build_runtime(args.db)
        try:
            res = asyncio.run(
                indexer.index_folders(args.roots, steps=args.steps, batch_size=args.batch_size)
            )
            print(json.dumps(res, indent=2))
        finally:
            store.close()
        return 0

    client = MediaIndexClient(args.socket)
    if args.command == "status":
        print(json.dumps(client.status(), indent=2))
        return 0

    if args.command == "embed-images":
        res = client.embed_images(args.paths, pool=args.pool, persist=False, device=args.device)
        print(json.dumps(res, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
