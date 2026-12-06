"""Indexing progress a client can show: what is left to index, and how far each run has got."""

from __future__ import annotations

import asyncio
import os
import threading
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest

from media_index import indexer as indexer_module
from media_index.backend import StubImageBackend
from media_index.gpu_manager import GpuResourceManager
from media_index.indexer import MediaIndexer
from media_index.store import MediaIndexStore


def _indexer(store: MediaIndexStore) -> MediaIndexer:
    backend = StubImageBackend(dim=32)
    gpu = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: False,
        supports_gpu=False,
    )
    return MediaIndexer(store=store, backend=backend, gpu=gpu)


def _notes(root: Path, words: list[int]) -> list[Path]:
    """Markdown notes of ``words`` words each, so each has its own size."""
    root.mkdir()
    paths = []
    for i, count in enumerate(words):
        path = root / f"note{i}.md"
        path.write_text(f"# Note {i}\n\n" + "lorem " * count, encoding="utf-8")
        paths.append(path)
    return paths


def _sizes(paths: list[Path]) -> list[int]:
    return [path.stat().st_size for path in paths]


async def test_estimate_counts_bytes_and_the_files_still_to_index(tmp_path: Path) -> None:
    root = tmp_path / "notes"
    paths = _notes(root, [10, 200, 3000])
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer = _indexer(store)
        total = sum(_sizes(paths))
        fresh = await indexer.estimate([str(root)])
        assert (fresh["total_files"], fresh["total_bytes"]) == (3, total)
        assert (fresh["pending_files"], fresh["pending_bytes"]) == (3, total)

        await indexer.index_folders([str(root)])
        done = await indexer.estimate([str(root)])
        assert (done["total_files"], done["total_bytes"]) == (3, total)
        assert (done["pending_files"], done["pending_bytes"]) == (0, 0)

        # A changed file is pending again, at its new size.
        paths[1].write_text("# Note 1\n\n" + "ipsum " * 500, encoding="utf-8")
        stat = paths[1].stat()
        os.utime(paths[1], ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        changed = await indexer.estimate([str(root)])
        assert (changed["pending_files"], changed["pending_bytes"]) == (1, stat.st_size)
        assert changed["total_bytes"] == sum(_sizes(paths))
    finally:
        store.close()


async def test_status_reports_each_runs_progress_in_files_and_bytes(tmp_path: Path) -> None:
    root = tmp_path / "notes"
    paths = _notes(root, [10, 200, 3000])
    sizes = _sizes(paths)
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer = _indexer(store)
        seen: list[list[dict[str, Any]]] = []

        async def between_files() -> None:
            seen.append((await indexer.status())["indexing"]["runs"])

        indexer.set_control_barrier(between_files)
        await indexer.index_folders([str(root)], batch_size=1)

        # Before each of the three files: one running run over this folder's pending work.
        assert len(seen) == 3 and all(len(runs) == 1 for runs in seen)
        runs = [runs[0] for runs in seen]
        assert {(run["state"], tuple(run["roots"])) for run in runs} == {
            ("running", (str(root.resolve()),))
        }
        assert {(run["total_files"], run["total_bytes"]) for run in runs} == {(3, sum(sizes))}
        assert [run["done_files"] for run in runs] == [0, 1, 2]
        steps = [b["done_bytes"] - a["done_bytes"] for a, b in pairwise(runs)]
        assert runs[0]["done_bytes"] == 0 and all(step in sizes for step in steps)
        # Finished runs leave the list.
        assert (await indexer.status())["indexing"]["runs"] == []

        # A later run counts only what changed since.
        paths[2].write_text("# Note 2\n\n" + "dolor " * 40, encoding="utf-8")
        stat = paths[2].stat()
        os.utime(paths[2], ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        seen.clear()
        await indexer.index_folders([str(root)])
        assert [(run["total_files"], run["total_bytes"]) for [run] in seen] == [(1, stat.st_size)]
    finally:
        store.close()


@pytest.mark.parametrize(
    ("walk", "run"),
    [
        ("_discover_with_stats", lambda indexer, root: indexer.estimate([root])),
        ("_discover_files_anchored", lambda indexer, root: indexer.index_folders([root])),
    ],
    ids=["estimate", "index_folders"],
)
async def test_folder_walks_leave_the_event_loop_free(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    walk: str,
    run: Callable[[MediaIndexer, str], Any],
) -> None:
    root = tmp_path / "notes"
    _notes(root, [10])
    walked = threading.Event()
    release = threading.Event()
    released: list[bool] = []
    real = getattr(indexer_module, walk)

    def held_walk(*args: Any, **kwargs: Any) -> Any:
        walked.set()
        # Only the event loop, if free, can release the walk before this times out.
        released.append(release.wait(5))
        return real(*args, **kwargs)

    monkeypatch.setattr(indexer_module, walk, held_walk)
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        task = asyncio.ensure_future(run(_indexer(store), str(root)))
        await asyncio.sleep(0.2)
        assert walked.is_set()
        release.set()
        await task
        assert released == [True]
    finally:
        release.set()
        store.close()
