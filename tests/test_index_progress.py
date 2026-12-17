"""Indexing progress a client can show: what is left to index, and how far each run has got."""

from __future__ import annotations

import asyncio
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from media_index import cli
from media_index import indexer as indexer_module
from media_index.backend import StubImageBackend, open_directory_fd
from media_index.client import MediaIndexClient
from media_index.gpu_manager import GpuResourceManager
from media_index.indexer import MediaIndexer
from media_index.protocol import ProtocolError
from media_index.store import MediaIndexStore


class _PlentyOfVram:
    def driver_vram_free_bytes(self) -> int:
        return 64 * 1024**3


def _indexer(store: MediaIndexStore, *, gpu: bool = False, gpu_only: bool = False) -> MediaIndexer:
    backend = StubImageBackend(dim=32, peak_vram_mib=1024 if gpu else 0, simulate_gpu=gpu)
    manager = GpuResourceManager(
        peak_vram_mib=backend.peak_vram_mib,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: backend.gpu_resident,
        supports_gpu=gpu,
        supports_cpu=not gpu_only,
        vram_probe=_PlentyOfVram(),
    )
    return MediaIndexer(store=store, backend=backend, gpu=manager)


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
        #: Whether a walk went on without ``release``, after waiting for it too long.
        self.timed_out = False
        #: Each walk's folder name and exclusions, in the order the walks started.
        self.walks: list[tuple[str, tuple[str, ...]]] = []
        real = indexer_module._discover_files_anchored

        def held(*args: Any, **kwargs: Any) -> Any:
            self.calls += 1
            self.walks.append((Path(args[0]).name, tuple(kwargs["excludes"])))
            found = real(*args, **kwargs)
            if first_only and self.calls > 1:
                return found
            self.walked.set()
            if not self.release.wait(5):
                self.timed_out = True
            self.then()
            return found

        monkeypatch.setattr(indexer_module, "_discover_files_anchored", held)

    async def walking(self) -> None:
        for _ in range(100):
            if self.walked.is_set():
                return
            await asyncio.sleep(0.01)
        raise AssertionError("the walk never started")


async def _listed(indexer: MediaIndexer, runs: int) -> None:
    """Wait until ``status`` lists ``runs`` runs."""
    for _ in range(100):
        if len((await indexer.status())["indexing"]["runs"]) == runs:
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"never {runs} runs listed")


async def _until(cond: Callable[[], bool]) -> None:
    for _ in range(500):
        if cond():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("never happened")


def _subfolders(root: Path, *names: str) -> dict[str, Path]:
    """A note in each of ``names`` under ``root``, by subfolder name."""
    notes = {}
    for name in names:
        (root / name).mkdir()
        notes[name] = root / name / "x.md"
        notes[name].write_text("# Sub\n\nlorem ipsum", encoding="utf-8")
    return notes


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

        def grow() -> None:
            # Both files grow after the walk measured them.
            for path in paths:
                path.write_text(path.read_text() + "dolor " * 500)

        held.then = grow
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
    for path in (child / "kept.md", child / "skip" / "hidden.md", parent / "private" / "note.md"):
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
        assert not indexed(parent / "private" / "note.md")

        # A folder inside it inherits them; one inside an exclusion is not indexed at all.
        assert (await indexer.estimate([str(child)]))["total_files"] == 1
        await indexer.index_folders([str(child)])
        assert not indexed(child / "skip" / "hidden.md")
        assert (await indexer.estimate([str(parent / "private")]))["total_files"] == 0
        await indexer.index_folders([str(parent / "private")])
        assert not indexed(parent / "private" / "note.md")
        assert store.get_folder_config(str((parent / "private").resolve())) is None
    finally:
        store.close()


async def test_a_subfolder_inherits_an_exclusion_through_a_symlink_loop(tmp_path: Path) -> None:
    parent = tmp_path / "parent"
    child = parent / "child"
    (child / "skip").mkdir(parents=True)
    (parent / "private").mkdir()
    for path in (child / "kept.md", child / "skip" / "hidden.md", parent / "private" / "note.md"):
        path.write_text("# Note\n\nlorem ipsum", encoding="utf-8")
    # An exclusion's parent links to itself, so it resolves no further.
    (parent / "loop").symlink_to("loop")
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer = _indexer(store)
        layout = indexer.backend.layout_space_id(indexer.default_pool)
        indexer.add_root(str(parent), excludes=["loop/inner", "child/skip", "private"])

        def indexed(path: Path) -> bool:
            return store.get_file_meta(str(path.resolve()), layout) is not None

        assert (await indexer.estimate([str(child)]))["total_files"] == 1
        res = await indexer.index_folders([str(child)])
        assert res["indexed"] == 1
        assert indexed(child / "kept.md")
        assert not indexed(child / "skip" / "hidden.md")
        # A folder another exclusion covers is still not indexed at all.
        assert (await indexer.estimate([str(parent / "private")]))["total_files"] == 0
        await indexer.index_folders([str(parent / "private")])
        assert not indexed(parent / "private" / "note.md")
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


@pytest.mark.parametrize("via_resume", [False, True], ids=["direct", "resume"])
@pytest.mark.parametrize(
    ("older", "newer"), [(["sub"], []), ([], ["sub"])], ids=["unexcluded", "excluded"]
)
async def test_overlapping_requests_run_one_after_the_other(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    older: list[str],
    newer: list[str],
    via_resume: bool,
) -> None:
    root = tmp_path / "notes"
    _notes(root, [10])
    (root / "sub").mkdir()
    hidden = root / "sub" / "x.md"
    hidden.write_text("# Sub\n\nlorem ipsum", encoding="utf-8")
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer = _indexer(store)
        layout = indexer.backend.layout_space_id(indexer.default_pool)
        await indexer.index_folders([str(root)], excludes=newer)
        held = _HeldWalk(monkeypatch, first_only=True)
        first = asyncio.ensure_future(indexer.index_folders([str(root)], excludes=older))
        await held.walking()
        if via_resume:
            indexer.pause()
            queued = await indexer.index_folders([str(root)], excludes=newer)
            assert queued["state"] == "paused"
            second = asyncio.ensure_future(indexer.resume())
        else:
            second = asyncio.ensure_future(indexer.index_folders([str(root)], excludes=newer))
        await asyncio.sleep(0.1)
        # The newer request is listed, but waits for the older one before it reads the folder.
        assert not second.done()
        runs = (await indexer.status())["indexing"]["runs"]
        assert [run["scanning"] for run in runs] == [True, True]
        held.release.set()
        await first
        await second
        # The folder ends as the newer request left it.
        assert (store.get_file_meta(str(hidden.resolve()), layout) is not None) == (not newer)
        cfg = store.get_folder_config(str(root.resolve()))
        assert cfg is not None and cfg.excludes == tuple(newer)
    finally:
        held.release.set()
        store.close()


async def test_a_request_waiting_for_an_overlapping_one_can_be_cancelled_or_paused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "notes"
    _notes(root, [10])
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer = _indexer(store)
        await indexer.index_folders([str(root)])
        held = _HeldWalk(monkeypatch)
        first = asyncio.ensure_future(indexer.index_folders([str(root)]))
        await held.walking()
        cancelled = asyncio.ensure_future(indexer.index_folders([str(root)]))
        waiting = asyncio.ensure_future(indexer.index_folders([str(root)]))
        await asyncio.sleep(0.05)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        assert len((await indexer.status())["indexing"]["runs"]) == 2
        with pytest.raises(ProtocolError):
            indexer.remove_root(str(root))
        indexer.pause()
        held.release.set()
        await first
        # Its turn comes while paused: it queues without walking.
        assert (await waiting)["state"] == "paused"
        assert held.calls == 1
        status = (await indexer.status())["indexing"]
        assert (status["runs"], status["queued"]) == ([], [[str(root.resolve())]])
        await indexer.resume()
        assert held.calls == 2
        assert (await indexer.status())["indexing"]["state"] == "idle"
    finally:
        held.release.set()
        store.close()


async def test_pruning_reads_a_folders_index_a_page_at_a_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(indexer_module, "_PRUNE_BATCH", 2)
    root = tmp_path / "notes"
    paths = _notes(root, [1] * 6)
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer = _indexer(store)
        await indexer.index_folders([str(root)])
        for path in paths:
            path.unlink()
        # Index rows read between two turns of the event loop.
        read: list[int] = [0]

        def counting_row(cursor: sqlite3.Cursor, row: tuple[Any, ...]) -> sqlite3.Row:
            if [d[0] for d in cursor.description] == ["rowid", "path"]:
                read[-1] += 1
            return sqlite3.Row(cursor, row)

        store._conn.row_factory = counting_row
        stop = False

        async def turns() -> None:
            while not stop:
                read.append(0)
                await asyncio.sleep(0)

        ticker = asyncio.ensure_future(turns())
        res = await indexer.index_folders([str(root)])
        stop = True
        await ticker
        assert res["pruned"] == 6
        assert max(read) <= 2
    finally:
        store.close()


async def test_a_queued_folder_that_becomes_a_symlink_loop_breaks_nothing(tmp_path: Path) -> None:
    real = tmp_path / "real"
    _notes(real, [10])
    link = tmp_path / "link"
    link.symlink_to(real)
    other = tmp_path / "other"
    other.mkdir()
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer = _indexer(store)
        indexer.add_root(str(other))
        indexer.pause()
        await indexer.index_folders([str(link)])
        link.unlink()
        link.symlink_to(link)
        # The queue holds the folder the request named when it came in.
        assert (await indexer.status())["indexing"]["queued"] == [[str(real.resolve())]]
        assert indexer.remove_root(str(other))["removed_folders"] == 1
        assert (await indexer.resume())["indexed"] == 1
        # A request naming the loop fails before it takes any part in the indexing state.
        with pytest.raises(ProtocolError) as bad:
            await indexer.index_folders([str(link)])
        assert bad.value.code == "invalid_request"
        await indexer.index_folders([str(real)])
        status = (await indexer.status())["indexing"]
        assert (status["state"], status["runs"], status["queued"]) == ("idle", [], [])
    finally:
        store.close()


async def test_a_folder_named_twice_is_walked_once(tmp_path: Path) -> None:
    root = tmp_path / "notes"
    _notes(root, [10, 20])
    twice = [str(root), str(root / ".." / "notes")]
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer = _indexer(store)
        assert (await indexer.estimate(twice))["total_files"] == 2
        seen: list[dict[str, Any]] = []

        async def between_files() -> None:
            seen.extend((await indexer.status())["indexing"]["runs"])

        indexer.set_control_barrier(between_files)
        res = await indexer.index_folders(twice, batch_size=1)
        assert res["indexed"] == 2
        assert [run["done_files"] for run in seen] == [0, 1]
    finally:
        store.close()


def test_the_client_and_cli_leave_out_exclusions_they_were_not_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = MediaIndexClient(tmp_path / "unused.sock")
    sent: list[dict[str, Any]] = []

    def request(payload: dict[str, Any]) -> dict[str, Any]:
        sent.append(payload)
        return {}

    monkeypatch.setattr(client, "request", request)
    client.index_folders(["/a"])
    client.index_folders(["/a"], excludes=[])
    assert "excludes" not in sent[0]
    assert sent[1]["excludes"] == []

    given: list[Any] = []

    class _Indexer:
        async def index_folders(self, roots: list[str], **kwargs: Any) -> dict[str, Any]:
            given.append(kwargs["excludes"])
            return {}

    store = MediaIndexStore(tmp_path / "index.db")
    monkeypatch.setattr(cli, "_build_runtime", lambda *a, **k: (store, _Indexer()))
    monkeypatch.setattr(cli, "_resolve_asr", lambda _v: None)
    monkeypatch.setattr(cli, "_resolve_captioner", lambda _v: None)
    cli.main(["--db", str(tmp_path / "index.db"), "index", str(tmp_path)])
    cli.main(["--db", str(tmp_path / "index.db"), "index", str(tmp_path), "--exclude", "x"])
    assert given == [None, ["x"]]


async def test_estimate_walks_the_folder_it_chose_exclusions_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = tmp_path / "parent"
    allowed = parent / "allowed"
    private = parent / "private"
    for folder in (allowed, private):
        folder.mkdir(parents=True)
        (folder / "note.md").write_text("# Note\n\nlorem ipsum", encoding="utf-8")
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer = _indexer(store)
        indexer.add_root(str(parent), excludes=["private"])
        chosen = indexer._effective_excludes

        def then_swap(root: Path, excludes: Any) -> Any:
            # The folder becomes a link to its excluded sibling once its exclusions are chosen.
            result = chosen(root, excludes)
            shutil.rmtree(allowed)
            allowed.symlink_to(private)
            return result

        monkeypatch.setattr(indexer, "_effective_excludes", then_swap)
        assert (await indexer.estimate([str(allowed)]))["total_files"] == 0
    finally:
        store.close()


async def test_resuming_during_a_walk_reports_the_running_scan(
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
        indexer.pause()
        await indexer.resume()
        status = (await indexer.status())["indexing"]
        assert (status["state"], len(status["runs"])) == ("running", 1)
        held.release.set()
        await task
        assert (await indexer.status())["indexing"]["state"] == "idle"
    finally:
        held.release.set()
        store.close()


async def test_requests_for_a_folder_run_in_the_order_they_came_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "notes"
    _notes(root, [10])
    sub = _subfolders(root, "a", "b")
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer = _indexer(store)
        layout = indexer.backend.layout_space_id(indexer.default_pool)
        await indexer.index_folders([str(root)], excludes=[])
        held = _HeldWalk(monkeypatch, first_only=True)
        first = asyncio.ensure_future(indexer.index_folders([str(root)], excludes=[]))
        await held.walking()
        older = asyncio.ensure_future(indexer.index_folders([str(root)], excludes=["a"]))
        await _listed(indexer, 2)
        indexer.pause()
        assert (await indexer.index_folders([str(root)], excludes=["b"]))["state"] == "paused"
        held.release.set()
        await first
        # Its turn came while paused: it queues ahead of the newer request.
        assert (await older)["state"] == "paused"
        await indexer.resume()
        assert held.walks == [("notes", ()), ("notes", ("a",)), ("notes", ("b",))]
        # The folder ends as the newest request left it.
        cfg = store.get_folder_config(str(root.resolve()))
        assert cfg is not None and cfg.excludes == ("b",)
        assert store.get_file_meta(str(sub["a"].resolve()), layout) is not None
        assert store.get_file_meta(str(sub["b"].resolve()), layout) is None
    finally:
        held.release.set()
        store.close()


async def test_an_older_request_for_more_folders_runs_before_a_newer_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    _notes(a, [10])
    _notes(b, [10])
    hidden = _subfolders(b, "sub")["sub"]
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer = _indexer(store)
        layout = indexer.backend.layout_space_id(indexer.default_pool)
        held = _HeldWalk(monkeypatch, first_only=True)
        first = asyncio.ensure_future(indexer.index_folders([str(a)]))
        await held.walking()
        older = asyncio.ensure_future(indexer.index_folders([str(a), str(b)], excludes=[]))
        await _listed(indexer, 2)
        indexer.pause()
        assert (await indexer.index_folders([str(b)], excludes=["sub"]))["state"] == "paused"
        held.release.set()
        await first
        assert (await older)["state"] == "paused"
        await indexer.resume()
        assert [walk for walk in held.walks if walk[0] == "b"] == [("b", ()), ("b", ("sub",))]
        cfg = store.get_folder_config(str(b.resolve()))
        assert cfg is not None and cfg.excludes == ("sub",)
        assert store.get_file_meta(str(hidden.resolve()), layout) is None
    finally:
        held.release.set()
        store.close()


async def test_a_request_made_while_resume_runs_the_queue_waits_for_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    _notes(a, [10])
    _notes(b, [10])
    hidden = _subfolders(b, "sub")["sub"]
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer = _indexer(store)
        layout = indexer.backend.layout_space_id(indexer.default_pool)
        indexer.pause()
        await indexer.index_folders([str(a)])
        await indexer.index_folders([str(b)], excludes=[])
        held = _HeldWalk(monkeypatch, first_only=True)
        drain = asyncio.ensure_future(indexer.resume())
        await held.walking()
        newer = asyncio.ensure_future(indexer.index_folders([str(b)], excludes=["sub"]))
        await _listed(indexer, 2)
        status = (await indexer.status())["indexing"]
        assert status["queued"] == [[str(b.resolve())]]
        assert [run["scanning"] for run in status["runs"]] == [True, True]
        held.release.set()
        await drain
        await newer
        assert held.walks == [("a", ()), ("b", ()), ("b", ("sub",))]
        cfg = store.get_folder_config(str(b.resolve()))
        assert cfg is not None and cfg.excludes == ("sub",)
        assert store.get_file_meta(str(hidden.resolve()), layout) is None
    finally:
        held.release.set()
        store.close()


def _store_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, journal: str) -> MediaIndexStore:
    """A store on ``index.db`` keeping SQLite's ``journal`` (``wal`` or the rollback ``delete``)."""
    if journal == "delete":
        # Where WAL is unavailable, the store keeps the rollback journal.
        monkeypatch.setattr(MediaIndexStore, "_enable_wal_with_retry", lambda self: None)
    store = MediaIndexStore(tmp_path / "index.db")
    assert store._conn.execute("PRAGMA journal_mode").fetchone()[0] == journal
    return store


@pytest.mark.parametrize("written", ["mid-walk", "after-first-page"])
@pytest.mark.parametrize("journal", ["wal", "delete"])
async def test_a_prune_never_forgets_a_row_written_after_its_walk_began(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, journal: str, written: str
) -> None:
    monkeypatch.setattr(indexer_module, "_PRUNE_BATCH", 1)
    root = tmp_path / "notes"
    _notes(root, [10, 20])
    store = _store_in(tmp_path, monkeypatch, journal)
    held: _HeldWalk | None = None
    try:
        indexer = _indexer(store)
        layout = indexer.backend.layout_space_id(indexer.default_pool)
        await indexer.index_folders([str(root)])
        late = root / "late.png"

        async def embed_then_delete() -> None:
            # A persisting embed indexes a file the walk missed, gone again before the prune
            # looks it up: only its row's stamp, later than the walk's start, keeps the row.
            Image.new("RGB", (16, 16), color=(200, 10, 10)).save(late)
            await indexer.embed_images([str(late)], persist=True)
            assert store.get_file_meta(str(late.resolve()), layout) is not None
            late.unlink()

        if written == "mid-walk":
            held = _HeldWalk(monkeypatch)
            task = asyncio.ensure_future(indexer.index_folders([str(root)]))
            await held.walking()
            await embed_then_delete()
            held.release.set()
        else:
            stopped = asyncio.Event()
            go_on = asyncio.Event()
            real_sleep = asyncio.sleep

            async def sleep(delay: float, result: Any = None) -> Any:
                # The request's first turn comes after its first prune page.
                if asyncio.current_task() is task and not stopped.is_set():
                    stopped.set()
                    await go_on.wait()
                return await real_sleep(delay, result)

            monkeypatch.setattr(asyncio, "sleep", sleep)
            task = asyncio.ensure_future(indexer.index_folders([str(root)]))
            await stopped.wait()
            await embed_then_delete()
            go_on.set()
        assert (await task)["pruned"] == 0
        assert held is None or not held.timed_out
        assert store.get_file_meta(str(late.resolve()), layout) is not None
    finally:
        if held is not None:
            held.release.set()
        store.close()


@pytest.mark.parametrize("row", ["file", "failure"])
@pytest.mark.parametrize("journal", ["wal", "delete"])
@pytest.mark.parametrize("stopped", ["before-its-lock", "holding-its-lock"])
async def test_a_prune_keeps_a_row_another_connection_was_writing_as_its_walk_began(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stopped: str, journal: str, row: str
) -> None:
    root = tmp_path / "notes"
    note = _notes(root, [10, 20])[0]
    away = tmp_path / "away.md"
    # Where WAL is unavailable, every store keeps the rollback journal.
    store = _store_in(tmp_path, monkeypatch, journal)
    # Another process's store, on a connection of its own.
    other = MediaIndexStore(tmp_path / "index.db")
    # Its write stops as its transaction begins, before it takes the write lock, or as it
    # commits, holding the lock. Statements are traced as they start, before they lock.
    stop_at = "BEGIN" if stopped == "before-its-lock" else "COMMIT"
    stopped_writing = threading.Event()
    go_on = threading.Event()
    gate_timed_out: list[bool] = []

    def stop(statement: str) -> None:
        if statement.startswith(stop_at) and not stopped_writing.is_set():
            stopped_writing.set()
            if not go_on.wait(10):
                gate_timed_out.append(True)

    writer: asyncio.Future[None] | None = None
    held: _HeldWalk | None = None
    try:
        for conn in (store._conn, other._conn):
            assert conn.execute("PRAGMA journal_mode").fetchone()[0] == journal
        indexer = _indexer(store)
        layout = indexer.backend.layout_space_id(indexer.default_pool)
        await indexer.index_folders([str(root)])
        path, root_str = str(note.resolve()), str(root.resolve())
        st = note.stat()
        note.rename(away)

        def write() -> None:
            if row == "file":
                other.upsert_indexed_file(
                    path=path,
                    root_path=root_str,
                    size=st.st_size,
                    mtime_ns=st.st_mtime_ns,
                    digest="rewritten",
                    kind="document",
                    width=None,
                    height=None,
                    layout_space_id=layout,
                    vector=np.zeros(indexer.backend.dim, dtype=np.float32),
                )
            else:
                other.record_file_failure(
                    path=path,
                    root_path=root_str,
                    size=st.st_size,
                    mtime_ns=st.st_mtime_ns,
                    layout_space_id=layout,
                    error="unreadable",
                )

        # Its write starts before the request does.
        other._conn.set_trace_callback(stop)
        writer = asyncio.ensure_future(asyncio.to_thread(write))
        assert await asyncio.to_thread(stopped_writing.wait, 10)
        if stopped == "before-its-lock":
            held = _HeldWalk(monkeypatch)
            task = asyncio.ensure_future(indexer.index_folders([str(root)]))
            await held.walking()
            # The walk missed the file, still away as the prune looks it up again, and the
            # other writer commits its row now: only the row's stamp keeps it.
            go_on.set()
            await writer
            held.release.set()
            await task
            assert not held.timed_out
        else:

            def replace_folder_then_go_on(statement: str) -> None:
                # As the request's first transaction begins, the folder is replaced by one
                # holding the file, and the other writer commits.
                if statement.startswith("BEGIN") and not go_on.is_set():
                    root.rename(tmp_path / "old")
                    root.mkdir()
                    away.rename(note)
                    go_on.set()

            store._conn.set_trace_callback(replace_folder_then_go_on)
            await indexer.index_folders([str(root)])
            assert go_on.is_set()
            await writer
        assert not gate_timed_out
        if row == "file":
            assert store.get_file_meta(path, layout) is not None
        else:
            assert store.get_file_failure(path, layout) is not None
    finally:
        go_on.set()
        if writer is not None:
            await asyncio.gather(writer, return_exceptions=True)
        if held is not None:
            held.release.set()
        other.close()
        store.close()


@pytest.mark.parametrize("journal", ["wal", "delete"])
async def test_a_prune_keeps_a_row_another_connection_committed_as_its_folder_was_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, journal: str
) -> None:
    root = tmp_path / "notes"
    note = _notes(root, [10, 20])[0]
    store = _store_in(tmp_path, monkeypatch, journal)
    # Another process's store, on a connection of its own.
    other = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer = _indexer(store)
        layout = indexer.backend.layout_space_id(indexer.default_pool)
        await indexer.index_folders([str(root)])
        path, root_str = str(note.resolve()), str(root.resolve())
        st = note.stat()
        note.unlink()
        committed: list[bool] = []

        def open_as_another_commits(folder: Path) -> int:
            # As the request opens the folder it walks, the other connection commits a row for a
            # file the walk misses and the prune finds gone. The cutoff is taken before the
            # folder is opened, so the row is stamped after it, and only that keeps the row.
            if not committed:
                committed.append(True)
                other.upsert_indexed_file(
                    path=path,
                    root_path=root_str,
                    size=st.st_size,
                    mtime_ns=st.st_mtime_ns,
                    digest="rewritten",
                    kind="document",
                    width=None,
                    height=None,
                    layout_space_id=layout,
                    vector=np.zeros(indexer.backend.dim, dtype=np.float32),
                )
            return open_directory_fd(folder)

        monkeypatch.setattr(indexer_module, "open_directory_fd", open_as_another_commits)
        res = await indexer.index_folders([str(root)])
        assert committed and res["pruned"] == 0
        assert store.get_file_meta(path, layout) is not None
    finally:
        other.close()
        store.close()


def _record_failure(store: MediaIndexStore, layout: str, root: Path, path: Path) -> None:
    """Record that ``path``, under ``root``, failed to index, as of its current stamp."""
    st = path.stat()
    store.record_file_failure(
        path=str(path.resolve()),
        root_path=str(root.resolve()),
        size=st.st_size,
        mtime_ns=st.st_mtime_ns,
        layout_space_id=layout,
        error="unreadable",
    )


async def _missed_by_the_walk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    journal: str,
    row: str,
    meanwhile: Callable[[Path, Path, Path], None],
) -> tuple[bool, int]:
    """Index a folder, then index it again while a file indexed in it (``row`` ``file``), or
    one whose indexing failed (``failure``), is away, so the walk misses it.
    ``meanwhile(root, file, away)`` runs once the walk is over, before the prune. Whether the
    file's row is still there after, and how many files the second run pruned."""
    root = tmp_path / "notes"
    _notes(root, [10, 20])
    deep = root / "a" / "b"
    deep.mkdir(parents=True)
    (deep / "beside.md").write_text("# Beside\n", encoding="utf-8")
    target = deep / "deep.md"
    target.write_text("# Deep\n", encoding="utf-8")
    away = tmp_path / "away.md"
    store = _store_in(tmp_path, monkeypatch, journal)
    held = _HeldWalk(monkeypatch)
    held.release.set()
    try:
        indexer = _indexer(store)
        layout = indexer.backend.layout_space_id(indexer.default_pool)
        await indexer.index_folders([str(root)])
        if row == "failure":
            target = deep / "unreadable.md"
            target.write_text("# Unreadable\n", encoding="utf-8")
            _record_failure(store, layout, root, target)
        path = str(target.resolve())
        target.rename(away)
        held.then = lambda: meanwhile(root, target, away)
        res = await indexer.index_folders([str(root)])
        assert held.calls == 2 and not held.timed_out
        if row == "file":
            return store.get_file_meta(path, layout) is not None, res["pruned"]
        return store.get_file_failure(path, layout) is not None, res["pruned"]
    finally:
        store.close()


@pytest.mark.parametrize("row", ["file", "failure"])
@pytest.mark.parametrize("journal", ["wal", "delete"])
async def test_a_prune_keeps_the_rows_of_a_file_recreated_while_its_folder_was_walked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, journal: str, row: str
) -> None:
    def recreate(root: Path, target: Path, away: Path) -> None:
        # Deleted as the walk read its folder, the file is back as the prune starts.
        away.rename(target)

    kept = await _missed_by_the_walk(tmp_path, monkeypatch, journal, row, recreate)
    assert kept == (True, 0)


@pytest.mark.parametrize("row", ["file", "failure"])
@pytest.mark.parametrize("journal", ["wal", "delete"])
async def test_a_prune_keeps_the_rows_of_a_folder_replaced_while_it_was_walked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, journal: str, row: str
) -> None:
    def replace_folder(root: Path, target: Path, away: Path) -> None:
        # The walk read the old folder, which lacks the file; the folder swapped in at its path
        # as the walk ended holds it.
        root.rename(root.with_name("old"))
        target.parent.mkdir(parents=True)
        away.rename(target)

    kept = await _missed_by_the_walk(tmp_path, monkeypatch, journal, row, replace_folder)
    assert kept == (True, 0)


@pytest.mark.parametrize("change", ["deleted", "excluded-folder", "code-off"])
@pytest.mark.parametrize("journal", ["wal", "delete"])
async def test_a_prune_forgets_the_rows_of_files_gone_or_no_longer_walked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, journal: str, change: str
) -> None:
    root = tmp_path / "notes"
    _notes(root, [10])
    sub = root / "sub"
    sub.mkdir()
    suffix = ".py" if change == "code-off" else ".md"
    indexed = sub / f"indexed{suffix}"
    indexed.write_text("x = 1\n" if change == "code-off" else "# Indexed\n", encoding="utf-8")
    store = _store_in(tmp_path, monkeypatch, journal)
    try:
        indexer = _indexer(store)
        layout = indexer.backend.layout_space_id(indexer.default_pool)
        await indexer.index_folders([str(root)], excludes=[], include_code=True)
        failed = sub / f"failed{suffix}"
        failed.write_text("x = 2\n" if change == "code-off" else "# Failed\n", encoding="utf-8")
        _record_failure(store, layout, root, failed)
        indexed_path, failed_path = str(indexed.resolve()), str(failed.resolve())
        assert store.get_file_meta(indexed_path, layout) is not None
        excludes: list[str] = []
        include_code = True
        if change == "deleted":
            indexed.unlink()
            failed.unlink()
        elif change == "excluded-folder":
            excludes = ["sub"]
        else:
            include_code = False
        res = await indexer.index_folders([str(root)], excludes=excludes, include_code=include_code)
        assert res["pruned"] == 1
        assert store.get_file_meta(indexed_path, layout) is None
        assert store.get_file_failure(failed_path, layout) is None
    finally:
        store.close()


@pytest.mark.skipif(os.geteuid() == 0, reason="a folder without permissions still opens for root")
@pytest.mark.parametrize("include_code", [False, True])
def test_a_prune_looks_a_file_up_again_by_the_rules_of_the_walk(
    tmp_path: Path, include_code: bool
) -> None:
    root = tmp_path / "root"
    (root / "deep" / "er").mkdir(parents=True)
    for rel in [
        "a.md",
        "deep/er/b.md",
        "tool.py",
        ".hidden.md",
        "excluded/c.md",
        ".dotted/d.md",
        "node_modules/e.md",
        "locked/f.md",
        "unreadable.md",
        "notes.unknown",
    ]:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("# Note\n", encoding="utf-8")
    (root / "link.md").symlink_to(root / "a.md")
    (root / "linked").symlink_to(root / "deep", target_is_directory=True)
    (root / "folder.md").mkdir()
    os.mkfifo(root / "fifo.md")
    outside = tmp_path / "outside.md"
    outside.write_text("# Outside\n", encoding="utf-8")
    resolved = root.resolve()
    paths = [
        str(p)
        for p in [
            *(resolved / rel for rel in ["a.md", "deep/er/b.md", "tool.py", ".hidden.md"]),
            *(resolved / rel for rel in ["excluded/c.md", ".dotted/d.md", "node_modules/e.md"]),
            *(resolved / rel for rel in ["unreadable.md", "notes.unknown", "gone.md"]),
            *(resolved / rel for rel in ["link.md", "linked/er/b.md", "folder.md", "fifo.md"]),
        ]
    ]
    # Paths the walk never names a file by: the folder, one outside it, and others spelled oddly.
    paths += [str(resolved), str(outside), f"{resolved}/deep/../a.md", f"{resolved}/./a.md"]
    (root / "unreadable.md").chmod(0)
    locked_file = str(resolved / "locked" / "f.md")
    (root / "locked").chmod(0)
    root_fd = os.open(resolved, os.O_RDONLY | os.O_DIRECTORY)
    try:
        found, _, complete = indexer_module._walk_anchored(
            resolved, root_fd, ["excluded"], include_code=include_code
        )
        missing = indexer_module._still_missing(
            resolved, root_fd, ["excluded"], [*paths, locked_file], include_code=include_code
        )
    finally:
        os.close(root_fd)
        (root / "locked").chmod(0o700)
    walked = {str(abs_path) for abs_path, *_ in found}
    assert {str(resolved / "a.md"), str(resolved / "unreadable.md")} <= walked
    assert (str(resolved / "tool.py") in walked) == include_code
    # Each file the walk finds is found again, and each it passes over is missing. A file the
    # walk could not look at counts as found: such a walk is incomplete and prunes nothing.
    assert not complete
    assert missing is not None
    assert set(paths) - set(missing) == walked
    assert locked_file not in missing


@pytest.mark.parametrize("journal", ["wal", "delete"])
async def test_a_prune_stops_once_the_folder_it_walked_is_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, journal: str
) -> None:
    monkeypatch.setattr(indexer_module, "_PRUNE_BATCH", 1)
    root = tmp_path / "notes"
    paths = _notes(root, [10, 20, 30])
    store = _store_in(tmp_path, monkeypatch, journal)
    try:
        indexer = _indexer(store)
        layout = indexer.backend.layout_space_id(indexer.default_pool)
        await indexer.index_folders([str(root)])
        failed = root / "failed.md"
        failed.write_text("# Failed\n", encoding="utf-8")
        _record_failure(store, layout, root, failed)
        resolved = [str(path.resolve()) for path in [*paths, failed]]
        for path in [*paths, failed]:
            path.unlink()
        real_sleep = asyncio.sleep
        replaced: list[bool] = []

        async def sleep(delay: float, result: Any = None) -> Any:
            # The request's first turn comes after its first prune page: the folder is
            # replaced there, before the next page is looked up.
            if asyncio.current_task() is task and not replaced:
                root.rename(tmp_path / "old")
                root.mkdir()
                replaced.append(True)
            return await real_sleep(delay, result)

        monkeypatch.setattr(asyncio, "sleep", sleep)
        task = asyncio.ensure_future(indexer.index_folders([str(root)]))
        assert (await task)["pruned"] == 1
        assert replaced
        assert [store.get_file_meta(path, layout) is not None for path in resolved[:3]] == [
            False,
            True,
            True,
        ]
        assert store.get_file_failure(resolved[3], layout) is not None
    finally:
        store.close()


async def test_an_exclusion_that_became_a_symlink_loop_still_lets_a_walk_prune(
    tmp_path: Path,
) -> None:
    root = tmp_path / "notes"
    paths = _notes(root, [10, 20])
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer = _indexer(store)
        layout = indexer.backend.layout_space_id(indexer.default_pool)
        await indexer.index_folders([str(root)], excludes=["loop/inner"])
        paths[0].unlink()
        # The excluded folder's parent is now a link to itself: it resolves no further.
        (root / "loop").symlink_to("loop")
        res = await indexer.index_folders([str(root)], excludes=["loop/inner"])
        assert res["pruned"] == 1
        assert store.get_file_meta(str(paths[0].resolve()), layout) is None
    finally:
        store.close()


async def test_a_walk_and_the_indexing_after_it_leave_a_checkpoint_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "notes"
    paths = _notes(root, [10, 20, 30])
    store = MediaIndexStore(tmp_path / "index.db")
    checker = sqlite3.connect(tmp_path / "index.db", timeout=0)
    held = _HeldWalk(monkeypatch)
    try:
        indexer = _indexer(store)
        held.release.set()
        await indexer.index_folders([str(root)])
        held.release.clear()
        held.walked.clear()
        for path in paths:
            stat = path.stat()
            os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        # PRAGMA wal_checkpoint(TRUNCATE) answers (busy, log frames, checkpointed frames).
        busy: list[int] = []

        async def checkpoint() -> None:
            busy.append(checker.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0])

        indexer.set_control_barrier(checkpoint)
        task = asyncio.ensure_future(indexer.index_folders([str(root)], batch_size=1))
        await held.walking()
        await checkpoint()
        held.release.set()
        assert (await task)["indexed"] == 3
        assert busy == [0, 0, 0, 0]
    finally:
        held.release.set()
        checker.close()
        store.close()


def _resolve_as_python_3_14(self: Path, strict: bool = False) -> Path:
    """``Path.resolve`` as Python 3.14 does it: a symlink loop resolves as far as it can."""
    return type(self)(os.path.realpath(self, strict=strict))


@pytest.mark.parametrize(
    "bad", ["loop", "through-loop", "nul", "unknown-user", "nul-user", "unencodable-user"]
)
async def test_a_folder_that_cannot_be_resolved_is_refused_before_any_run_or_queue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    monkeypatch.setattr(Path, "resolve", _resolve_as_python_3_14)
    loop = tmp_path / "loop"
    loop.symlink_to(loop)
    (tmp_path / "normal").mkdir()
    folder = {
        "loop": str(loop),
        "through-loop": f"{loop}/../normal",
        "nul": f"{tmp_path}/a\0b",
        # Left as is by expanduser, it would name a folder under the daemon's working directory.
        "unknown-user": "~no-such-media-index-user/notes",
        "nul-user": "~a\0b/notes",
        "unencodable-user": "~\ud800/notes",
    }[bad]
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer = _indexer(store)
        for paused in (False, True):
            if paused:
                indexer.pause()
            for request in (indexer.estimate, indexer.index_folders):
                with pytest.raises(ProtocolError) as refused:
                    await request([folder])
                assert refused.value.code == "invalid_request"
            status = (await indexer.status())["indexing"]
            assert (status["runs"], status["queued"]) == ([], [])
    finally:
        store.close()


def test_on_a_python_that_cannot_resolve_roots_strictly_only_resolving_them_fails() -> None:
    # Hide ALLOW_MISSING behind an os.path stand-in: deleting it from posixpath itself breaks
    # realpath on Python 3.13+, which reads that module global during the numpy import.
    code = """
import os
import sys
import types
old_python_path = types.ModuleType("posixpath")
old_python_path.__dict__.update(
    {name: value for name, value in vars(os.path).items() if name != "ALLOW_MISSING"}
)
os.path = sys.modules["os.path"] = old_python_path
from media_index.client import MediaIndexClient
from media_index.indexer import _resolve_roots
try:
    _resolve_roots(["/"])
except RuntimeError as exc:
    print(exc)
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert "Python 3.12.11" in proc.stdout


async def test_a_missing_folder_is_still_accepted(tmp_path: Path) -> None:
    missing = tmp_path / "missing" / "notes"
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer = _indexer(store)
        assert (await indexer.estimate([str(missing)]))["total_files"] == 0
        res = await indexer.index_folders([str(missing)])
        assert (res["state"], res["indexed"]) == ("idle", 0)
        indexer.pause()
        assert (await indexer.index_folders([str(missing)]))["state"] == "paused"
        assert (await indexer.status())["indexing"]["queued"] == [[str(missing)]]
    finally:
        store.close()


async def test_estimate_reports_the_folders_it_resolved(tmp_path: Path) -> None:
    root = tmp_path / "notes"
    _notes(root, [10])
    alias = tmp_path / "alias"
    alias.symlink_to(root)
    missing = tmp_path / "missing"
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer = _indexer(store)
        res = await indexer.estimate([str(alias), str(root), str(missing)])
        assert res["roots"] == [str(root.resolve()), str(missing)]
        assert res["total_files"] == 1
    finally:
        store.close()


async def test_a_request_that_fails_lets_the_next_one_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "notes"
    _notes(root, [10])
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer = _indexer(store)
        held = _HeldWalk(monkeypatch, first_only=True)

        def fail() -> None:
            raise OSError("the disk went away")

        held.then = fail
        failing = asyncio.ensure_future(indexer.index_folders([str(root)]))
        await held.walking()
        waiting = asyncio.ensure_future(indexer.index_folders([str(root)]))
        await _listed(indexer, 2)
        held.release.set()
        with pytest.raises(OSError):
            await failing
        assert (await waiting)["indexed"] == 1
        assert held.calls == 2
    finally:
        held.release.set()
        store.close()


async def test_a_resume_that_fails_leaves_the_rest_queued_and_paused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    _notes(a, [10])
    _notes(b, [10])
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer = _indexer(store)
        indexer.pause()
        await indexer.index_folders([str(a)])
        await indexer.index_folders([str(b)])
        real = store.upsert_folder
        broken = True

        def upsert_folder(root_path: str, **kwargs: Any) -> None:
            if broken and root_path == str(a.resolve()):
                raise sqlite3.OperationalError("disk I/O error")
            real(root_path, **kwargs)

        monkeypatch.setattr(store, "upsert_folder", upsert_folder)
        with pytest.raises(sqlite3.OperationalError):
            await indexer.resume()
        status = (await indexer.status())["indexing"]
        assert (status["state"], status["queued"]) == ("paused", [[str(b.resolve())]])
        # A newer request queues behind what is left instead of waiting for a resume.
        newer = await asyncio.wait_for(indexer.index_folders([str(a)]), 5)
        assert newer["state"] == "paused"
        broken = False
        assert (await indexer.resume())["indexed"] == 2
        status = (await indexer.status())["indexing"]
        assert (status["state"], status["runs"], status["queued"]) == ("idle", [], [])
    finally:
        store.close()


async def test_a_request_that_fails_before_its_walk_lets_the_next_one_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "notes"
    _notes(root, [10])
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer = _indexer(store)
        real = indexer.backend.layout_space_id
        calls = 0

        def layout_space_id(pool: Any) -> str:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("no layout metadata")
            return real(pool)

        monkeypatch.setattr(indexer.backend, "layout_space_id", layout_space_id)
        with pytest.raises(RuntimeError):
            await indexer.index_folders([str(root)])
        assert (await asyncio.wait_for(indexer.index_folders([str(root)]), 5))["indexed"] == 1
        status = (await indexer.status())["indexing"]
        assert (status["state"], status["runs"], status["queued"]) == ("idle", [], [])
    finally:
        store.close()


async def test_a_paused_request_for_a_pool_the_backend_lacks_is_refused_not_queued(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "notes"
    _notes(root, [10])
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer = _indexer(store)
        real = indexer.backend.layout_space_id

        def mean_only(pool: Any = "mean") -> str:
            if pool != "mean":
                raise ProtocolError("invalid_pool", f"Only pool='mean' (got {pool!r})")
            return real(pool)

        monkeypatch.setattr(indexer.backend, "layout_space_id", mean_only)
        indexer.pause()
        with pytest.raises(ProtocolError) as refused:
            await indexer.index_folders([str(root)], pool="max")
        assert refused.value.code == "invalid_pool"
        assert (await indexer.status())["indexing"]["queued"] == []
        assert (await indexer.index_folders([str(root)]))["state"] == "paused"
        res = await indexer.resume()
        assert (res["state"], res["indexed"]) == ("idle", 1)
        status = (await indexer.status())["indexing"]
        assert (status["state"], status["queued"]) == ("idle", [])
    finally:
        store.close()


async def test_resume_replies_with_a_pause_taken_during_its_last_walk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "empty"
    _notes(root, [])
    store = MediaIndexStore(tmp_path / "index.db")
    held = _HeldWalk(monkeypatch)
    try:
        indexer = _indexer(store)
        indexer.pause()
        await indexer.index_folders([str(root)])
        drain = asyncio.ensure_future(indexer.resume())
        await held.walking()
        indexer.pause()
        held.release.set()
        res = await drain
        assert res["state"] == (await indexer.status())["indexing"]["state"] == "paused"
    finally:
        held.release.set()
        store.close()


def _lease_checks(indexer: MediaIndexer, monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Each answer the indexer gets when it checks for a GPU yield lease, in order."""
    checks: list[bool] = []
    real = indexer.gpu.has_active_yield_block

    async def has_active_yield_block() -> bool:
        checks.append(await real())
        return checks[-1]

    monkeypatch.setattr(indexer.gpu, "has_active_yield_block", has_active_yield_block)
    return checks


@pytest.mark.parametrize("later", ["cpu", "auto"])
async def test_a_gpu_request_holds_through_a_lease_then_the_next_one_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, later: str
) -> None:
    monkeypatch.setattr(indexer_module, "_LEASE_RECHECK_S", 0.01)
    a, b = tmp_path / "a", tmp_path / "b"
    _notes(a, [10])
    _notes(b, [10])
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer = _indexer(store, gpu=True)
        checks = _lease_checks(indexer, monkeypatch)
        lease = await indexer.gpu.evict_if_idle(client="test", wait_s=0)
        first = asyncio.ensure_future(indexer.index_folders([str(a)], device="gpu"))
        second = asyncio.ensure_future(indexer.index_folders([str(b)], device=later))  # type: ignore[arg-type]
        # It holds in place, checking the lease again and again, listed ahead of the newer one.
        await _until(lambda: checks.count(True) >= 3)
        status = (await indexer.status())["indexing"]
        assert (status["state"], len(status["runs"]), status["queued"]) == ("running", 2, [])
        assert not first.done() and not second.done()
        await indexer.gpu.release_lease(lease["lease_id"])
        assert ((await first)["state"], (await first)["indexed"]) == ("idle", 1)
        assert ((await second)["state"], (await second)["indexed"]) == ("idle", 1)
        assert (await indexer.status())["indexing"]["state"] == "idle"
    finally:
        store.close()


async def test_under_a_lease_auto_holds_on_a_gpu_only_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(indexer_module, "_LEASE_RECHECK_S", 0.01)
    root = tmp_path / "notes"
    _notes(root, [10])
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer = _indexer(store, gpu=True, gpu_only=True)
        checks = _lease_checks(indexer, monkeypatch)
        lease = await indexer.gpu.evict_if_idle(client="test", wait_s=0)
        run = asyncio.ensure_future(indexer.index_folders([str(root)], device="auto"))
        # It cannot fall back to the CPU, so it holds as a gpu run does.
        await _until(lambda: checks.count(True) >= 3)
        assert not run.done()
        await indexer.gpu.release_lease(lease["lease_id"])
        res = await run
        assert (res["state"], res["indexed"], res["errors"]) == ("idle", 1, {})
    finally:
        store.close()


async def test_under_a_lease_auto_runs_on_the_cpu_and_a_paused_gpu_hold_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(indexer_module, "_LEASE_RECHECK_S", 0.01)
    root, other = tmp_path / "notes", tmp_path / "other"
    _notes(root, [10])
    _notes(other, [10])
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer = _indexer(store, gpu=True)
        checks = _lease_checks(indexer, monkeypatch)
        lease = await indexer.gpu.evict_if_idle(client="test", wait_s=0)
        res = await indexer.index_folders([str(other)], device="auto")
        assert (res["state"], res["indexed"]) == ("idle", 1)
        assert (await indexer.status())["indexing"]["state"] == "idle"
        held = len(checks)
        first = asyncio.ensure_future(indexer.index_folders([str(root)], device="gpu"))
        # Paused while it holds for the lease, it pauses as any run does.
        await _until(lambda: checks[held:].count(True) >= 2)
        indexer.pause()
        assert (await first)["state"] == "paused"
        status = (await indexer.status())["indexing"]
        assert (status["state"], status["queued"]) == ("paused", [[str(root.resolve())]])
        held = len(checks)
        resumed = asyncio.ensure_future(indexer.resume())
        await _until(lambda: checks[held:].count(True) >= 2)
        assert not resumed.done()
        await indexer.gpu.release_lease(lease["lease_id"])
        res = await resumed
        assert (res["state"], res["indexed"]) == ("idle", 1)
    finally:
        store.close()


async def test_a_pause_while_a_lease_holds_a_chunk_counts_only_the_files_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(indexer_module, "_LEASE_RECHECK_S", 0.01)
    root = tmp_path / "notes"
    _notes(root, [10, 20])
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer = _indexer(store, gpu=True)
        checks = _lease_checks(indexer, monkeypatch)
        leases: list[str] = []

        async def between_files() -> None:
            # A lease arrives once the chunk's first file is done, before its second.
            [run] = (await indexer.status())["indexing"]["runs"]
            if run["done_files"] == 1 and not leases:
                leases.append(
                    (await indexer.gpu.evict_if_idle(client="test", wait_s=0))["lease_id"]
                )

        indexer.set_control_barrier(between_files)
        task = asyncio.ensure_future(indexer.index_folders([str(root)], device="gpu", batch_size=2))
        await _until(lambda: checks.count(True) >= 2)
        [run] = (await indexer.status())["indexing"]["runs"]
        assert run["done_files"] == 1
        indexer.pause()
        res = await task
        assert (res["state"], res["indexed"], res["remaining"]) == ("paused", 1, 1)
        await indexer.gpu.release_lease(leases[0])
        assert (await indexer.resume())["indexed"] == 1
    finally:
        store.close()
