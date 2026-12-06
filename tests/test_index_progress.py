"""Indexing progress a client can show: what is left to index, and how far each run has got."""

from __future__ import annotations

import asyncio
import os
import shutil
import sqlite3
import threading
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from media_index import cli
from media_index import indexer as indexer_module
from media_index.backend import StubImageBackend
from media_index.client import MediaIndexClient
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


async def _listed(indexer: MediaIndexer, runs: int) -> None:
    """Wait until ``status`` lists ``runs`` runs."""
    for _ in range(100):
        if len((await indexer.status())["indexing"]["runs"]) == runs:
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"never {runs} runs listed")


def _subfolders(root: Path, *names: str) -> dict[str, Path]:
    """A note in each of ``names`` under ``root``, by subfolder name."""
    notes = {}
    for name in names:
        (root / name).mkdir()
        notes[name] = root / name / "x.md"
        notes[name].write_text("# Sub\n\nlorem ipsum", encoding="utf-8")
    return notes


async def test_a_walk_never_prunes_what_a_persisting_embed_indexed_meanwhile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "notes"
    _notes(root, [10])
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer = _indexer(store)
        layout = indexer.backend.layout_space_id(indexer.default_pool)
        held = _HeldWalk(monkeypatch)
        walk = asyncio.ensure_future(indexer.index_folders([str(root)]))
        await held.walking()
        # A file the walk missed, persisted by an embed request meanwhile.
        late = root / "late.png"
        Image.new("RGB", (16, 16), color=(200, 10, 10)).save(late)
        await indexer.embed_images([str(late)], persist=True)
        assert store.get_file_meta(str(late.resolve()), layout) is not None
        held.release.set()
        await walk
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
            if {d[0] for d in cursor.description} & {"indexed_at", "failed_at"}:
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


@pytest.mark.parametrize("wal", [True, False], ids=["wal", "without-wal"])
async def test_a_prune_never_sees_a_row_written_after_its_walk_began(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wal: bool
) -> None:
    monkeypatch.setattr(indexer_module, "_PRUNE_BATCH", 1)
    root = tmp_path / "notes"
    _notes(root, [10, 20])
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        assert store.wal
        # Without WAL, the snapshot is read whole up front instead of held open.
        store.wal = wal
        indexer = _indexer(store)
        layout = indexer.backend.layout_space_id(indexer.default_pool)
        await indexer.index_folders([str(root)])
        # Stop the request on its first turn after it read one indexed row of the folder.
        read_one = False

        def noting_row(cursor: sqlite3.Cursor, row: tuple[Any, ...]) -> sqlite3.Row:
            nonlocal read_one
            names = {d[0] for d in cursor.description}
            read_one |= "indexed_at" in names and names <= {"rowid", "path", "indexed_at"}
            return sqlite3.Row(cursor, row)

        store._conn.row_factory = noting_row
        stopped = asyncio.Event()
        go_on = asyncio.Event()
        real_sleep = asyncio.sleep

        async def sleep(delay: float, result: Any = None) -> Any:
            if asyncio.current_task() is task and read_one and not stopped.is_set():
                stopped.set()
                await go_on.wait()
            return await real_sleep(delay, result)

        monkeypatch.setattr(asyncio, "sleep", sleep)
        task = asyncio.ensure_future(indexer.index_folders([str(root)]))
        await stopped.wait()
        # The folder is replaced, and a persisting embed indexes a file in the new one.
        root.rename(tmp_path / "old")
        root.mkdir()
        late = root / "late.png"
        Image.new("RGB", (16, 16), color=(200, 10, 10)).save(late)
        await indexer.embed_images([str(late)], persist=True)
        assert store.get_file_meta(str(late.resolve()), layout) is not None
        go_on.set()
        await task
        assert store.get_file_meta(str(late.resolve()), layout) is not None
    finally:
        store.close()


def _resolve_as_python_3_14(self: Path, strict: bool = False) -> Path:
    """``Path.resolve`` as Python 3.14 does it: a symlink loop resolves as far as it can."""
    return type(self)(os.path.realpath(self, strict=strict))


@pytest.mark.parametrize("allow_missing", [True, False], ids=["allow-missing", "older-python"])
@pytest.mark.parametrize("bad", ["loop", "nul"])
async def test_a_folder_that_cannot_be_resolved_is_refused_before_any_run_or_queue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: str, allow_missing: bool
) -> None:
    monkeypatch.setattr(Path, "resolve", _resolve_as_python_3_14)
    if not allow_missing:
        monkeypatch.setattr(indexer_module, "_ALLOW_MISSING", None)
    loop = tmp_path / "loop"
    loop.symlink_to(loop)
    folder = str(loop) if bad == "loop" else f"{tmp_path}/a\0b"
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


@pytest.mark.parametrize("allow_missing", [True, False], ids=["allow-missing", "older-python"])
async def test_a_missing_folder_is_still_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, allow_missing: bool
) -> None:
    if not allow_missing:
        monkeypatch.setattr(indexer_module, "_ALLOW_MISSING", None)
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
