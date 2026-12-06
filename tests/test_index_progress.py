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
from media_index.protocol import ProtocolError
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


class _HeldWalk:
    """Holds the indexer's walks: each walks, then waits for ``release`` before returning, so a
    test can act between a walk and what its request does with it. ``then`` runs between too."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, first_only: bool = False) -> None:
        self.walked = threading.Event()
        self.release = threading.Event()
        self.then: Callable[[], None] = lambda: None
        self.calls = 0
        real = indexer_module._discover_files_anchored

        def held(*args: Any, **kwargs: Any) -> Any:
            self.calls += 1
            found = real(*args, **kwargs)
            if first_only and self.calls > 1:
                return found
            self.walked.set()
            self.release.wait(5)
            self.then()
            return found

        monkeypatch.setattr(indexer_module, "_discover_files_anchored", held)

    async def walking(self) -> None:
        for _ in range(100):
            if self.walked.is_set():
                return
            await asyncio.sleep(0.01)
        raise AssertionError("the walk never started")


async def test_an_older_walk_never_prunes_what_a_newer_request_indexed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "notes"
    _notes(root, [10])
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer = _indexer(store)
        held = _HeldWalk(monkeypatch, first_only=True)
        older = asyncio.ensure_future(indexer.index_folders([str(root)]))
        await held.walking()
        # A file the older walk missed, indexed by a newer request meanwhile.
        late = root / "late.md"
        late.write_text("# Late\n\nlorem ipsum", encoding="utf-8")
        await indexer.index_folders([str(root)])
        assert store.get_file_meta(
            str(late.resolve()), indexer.backend.layout_space_id(indexer.default_pool)
        )
        held.release.set()
        await older
        layout = indexer.backend.layout_space_id(indexer.default_pool)
        assert store.get_file_meta(str(late.resolve()), layout) is not None
    finally:
        held.release.set()
        store.close()


async def test_a_request_is_listed_while_it_walks_and_its_cancel_waits_for_the_walk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "notes"
    _notes(root, [10])
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer = _indexer(store)
        held = _HeldWalk(monkeypatch)
        task = asyncio.ensure_future(indexer.index_folders([str(root)]))
        await held.walking()
        runs = (await indexer.status())["indexing"]["runs"]
        assert [(run["roots"], run["scanning"], run["total_files"]) for run in runs] == [
            ([str(root.resolve())], True, 0)
        ]
        # A cancelled request still waits for its walk, which reads through its descriptor.
        task.cancel()
        await asyncio.sleep(0.1)
        assert not task.done()
        held.release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert (await indexer.status())["indexing"]["runs"] == []
    finally:
        held.release.set()
        store.close()


async def test_progress_counts_each_file_at_the_size_its_walk_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "notes"
    paths = _notes(root, [10, 20])
    found = _sizes(paths)
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer = _indexer(store)
        held = _HeldWalk(monkeypatch)
        held.release.set()
        # Both files grow after the walk measured them.
        held.then = lambda: [p.write_text(p.read_text() + "dolor " * 500) for p in paths] and None
        seen: list[dict[str, Any]] = []

        async def between_files() -> None:
            seen.extend((await indexer.status())["indexing"]["runs"])

        indexer.set_control_barrier(between_files)
        await indexer.index_folders([str(root)], batch_size=1)
        assert [(run["done_files"], run["total_bytes"]) for run in seen] == [
            (0, sum(found)),
            (1, sum(found)),
        ]
        assert seen[1]["done_bytes"] in found
    finally:
        store.close()


async def test_a_pause_taken_during_a_walk_stands_with_nothing_to_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "notes"
    _notes(root, [10])
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer = _indexer(store)
        await indexer.index_folders([str(root)])
        held = _HeldWalk(monkeypatch)
        task = asyncio.ensure_future(indexer.index_folders([str(root)]))
        await held.walking()
        indexer.pause()
        held.release.set()
        await task
        assert (await indexer.status())["indexing"]["state"] == "paused"
    finally:
        held.release.set()
        store.close()


async def test_indexing_keeps_a_folders_exclusions_and_a_subfolder_inherits_them(
    tmp_path: Path,
) -> None:
    parent = tmp_path / "parent"
    child = parent / "child"
    (child / "skip").mkdir(parents=True)
    (parent / "private").mkdir()
    for path in (child / "kept.md", child / "skip" / "hidden.md", parent / "private" / "secret.md"):
        path.write_text("# Note\n\nlorem ipsum", encoding="utf-8")
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer = _indexer(store)
        layout = indexer.backend.layout_space_id(indexer.default_pool)
        indexer.add_root(str(parent), excludes=["child/skip", "private"])

        def indexed(path: Path) -> bool:
            return store.get_file_meta(str(path.resolve()), layout) is not None

        # Re-indexing a registered folder without exclusions keeps its own.
        await indexer.index_folders([str(parent)])
        cfg = store.get_folder_config(str(parent.resolve()))
        assert cfg is not None and cfg.excludes == ("child/skip", "private")
        assert indexed(child / "kept.md")
        assert not indexed(child / "skip" / "hidden.md")
        assert not indexed(parent / "private" / "secret.md")

        # A folder inside it inherits them; one inside an exclusion is not indexed at all.
        assert (await indexer.estimate([str(child)]))["total_files"] == 1
        await indexer.index_folders([str(child)])
        assert not indexed(child / "skip" / "hidden.md")
        assert (await indexer.estimate([str(parent / "private")]))["total_files"] == 0
        await indexer.index_folders([str(parent / "private")])
        assert not indexed(parent / "private" / "secret.md")
        assert store.get_folder_config(str((parent / "private").resolve())) is None
    finally:
        store.close()


async def test_a_folder_being_indexed_or_queued_cannot_be_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "notes"
    _notes(root, [10])
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer = _indexer(store)
        held = _HeldWalk(monkeypatch)
        task = asyncio.ensure_future(indexer.index_folders([str(root)]))
        await held.walking()
        with pytest.raises(ProtocolError) as busy:
            indexer.remove_root(str(root))
        assert busy.value.code == "busy"
        held.release.set()
        await task

        # Paused, a request waits in the queue, which status lists; its folder stays too.
        indexer.pause()
        assert (await indexer.index_folders([str(root)]))["state"] == "paused"
        assert (await indexer.status())["indexing"]["queued"] == [[str(root.resolve())]]
        with pytest.raises(ProtocolError):
            indexer.remove_root(str(root))
        await indexer.resume()
        assert (await indexer.status())["indexing"]["queued"] == []
        assert indexer.remove_root(str(root))["removed_folders"] == 1
    finally:
        held.release.set()
        store.close()
