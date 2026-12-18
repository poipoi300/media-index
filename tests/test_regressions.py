"""Targeted regression tests for R1, R3, R10, R11, R12, R15, R16, R19, R20."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import sqlite3
import sys
import tempfile
import threading
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from media_index import indexer as indexer_module
from media_index.backend import StubImageBackend, open_directory_fd, read_regular_file_bytes
from media_index.client import AsyncMediaIndexClient, MediaIndexClientError
from media_index.documents import ExtractedUnit
from media_index.gpu_manager import GpuResourceManager
from media_index.indexer import MediaIndexer
from media_index.protocol import DeviceRequest, DeviceUsed, PoolMode, ProtocolError
from media_index.server import MediaIndexServer
from media_index.store import MediaIndexStore


def _write_png(path: Path, rgb: tuple[int, int, int], size: tuple[int, int] = (16, 16)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=rgb).save(path)


async def test_mid_batch_pause_commits_nothing_after_pause_and_resume_finishes(
    tmp_path: Path,
) -> None:
    """R1: pause during a multi-image batch stops before committing and resume finishes it."""
    root = tmp_path / "imgs"
    _write_png(root / "a.png", (200, 10, 10))
    _write_png(root / "b.png", (10, 200, 10))
    _write_png(root / "c.png", (10, 10, 200))

    in_encode = threading.Event()
    proceed = threading.Event()

    class BlockingBackend(StubImageBackend):
        def __init__(self) -> None:
            super().__init__(dim=16, simulate_gpu=False)
            self.first = True

        def encode_image_bytes(
            self,
            items: Sequence[tuple[str, bytes]],
            *,
            pool: PoolMode = "mean",
            device: DeviceUsed = "cpu",
        ) -> tuple[dict[str, np.ndarray], dict[str, str]]:
            if self.first:
                self.first = False
                in_encode.set()
                proceed.wait(timeout=2.0)
            return super().encode_image_bytes(items, pool=pool, device=device)

    store = MediaIndexStore(tmp_path / "index.db")
    backend = BlockingBackend()
    gpu = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: False,
        supports_gpu=False,
    )
    indexer = MediaIndexer(store=store, backend=backend, gpu=gpu)

    run_task = asyncio.create_task(indexer.index_folders([str(root)], batch_size=2))
    while not in_encode.is_set():
        await asyncio.sleep(0.005)
    indexer.pause()
    proceed.set()
    paused_res = await run_task
    assert paused_res["state"] == "paused"
    assert paused_res["indexed"] == 0
    assert paused_res["remaining"] == 3

    resumed = await indexer.resume()
    assert resumed["resumed"] is True
    assert resumed["indexed"] == 3
    assert resumed["remaining"] == 0
    store.close()


async def test_older_overlapping_encode_cannot_overwrite_newer_layout_vector(
    tmp_path: Path,
) -> None:
    """R3: superseded encode does not clobber newer metadata or delete newer layout vectors."""
    root = tmp_path / "imgs"
    img = root / "sample.png"
    _write_png(img, (250, 10, 10), size=(16, 16))
    os.utime(img, ns=(1_000_000_000_000, 1_000_000_000_000))

    slow_entered = threading.Event()
    slow_release = threading.Event()

    class RacyBackend(StubImageBackend):
        def __init__(self) -> None:
            super().__init__(dim=16, simulate_gpu=False)

        def encode_image_bytes(
            self,
            items: Sequence[tuple[str, bytes]],
            *,
            pool: PoolMode = "mean",
            device: DeviceUsed = "cpu",
        ) -> tuple[dict[str, np.ndarray], dict[str, str]]:
            if pool == "mean":
                slow_entered.set()
                if not slow_release.wait(timeout=5.0):
                    raise AssertionError("the older encode was never released")
            return super().encode_image_bytes(items, pool=pool, device=device)

    store = MediaIndexStore(tmp_path / "index.db")
    backend = RacyBackend()
    gpu = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: False,
        supports_gpu=False,
    )
    indexer = MediaIndexer(store=store, backend=backend, gpu=gpu)

    old_mean_task = asyncio.create_task(indexer.index_folders([str(root)], pool="mean"))
    while not slow_entered.is_set():
        await asyncio.sleep(0.005)

    # Replace image with newer version and persist it in max while old mean encode is in flight.
    _write_png(img, (10, 10, 250), size=(24, 24))
    os.utime(img, ns=(2_000_000_000_000, 2_000_000_000_000))
    await indexer.embed_images([str(img)], pool="max", persist=True)
    max_before = indexer.vectors(roots=[str(root)], pool="max")["vectors"]
    assert str(img.resolve()) in max_before

    # Release the older mean encode: it must NOT delete the newer max vector.
    slow_release.set()
    await old_mean_task
    max_after = indexer.vectors(roots=[str(root)], pool="max")["vectors"]
    assert str(img.resolve()) in max_after
    assert np.allclose(max_before[str(img.resolve())], max_after[str(img.resolve())])
    store.close()


async def test_unicode_exact_search_symlink_guard_nested_persist_and_validation(
    tmp_path: Path,
) -> None:
    """Covers R11, R12, R15, R16, R19, R20."""
    root = tmp_path / "library"
    nested = root / "nested" / "sub"
    ete = nested / "Été.png"
    _write_png(ete, (200, 100, 50))
    _write_png(nested / "Été_extra_1.png", (200, 100, 50))
    _write_png(nested / "Été_extra_2.png", (200, 100, 50))

    # R12: symlink rejected at open time without following it.
    outside = tmp_path / "outside.png"
    _write_png(outside, (10, 20, 30))
    link = nested / "link.png"
    link.symlink_to(outside)
    with pytest.raises(OSError):
        read_regular_file_bytes(link, contained_under=root)

    store = MediaIndexStore(tmp_path / "index.db")
    backend = StubImageBackend(dim=16, simulate_gpu=False)
    gpu = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: False,
        supports_gpu=False,
    )
    indexer = MediaIndexer(store=store, backend=backend, gpu=gpu)

    await indexer.index_folders([str(root)])

    # R15: Unicode case-insensitive exact match beats prefix siblings at limit=1.
    srch = await indexer.search(query="été.png", roots=[str(root)], limit=1)
    assert srch["hits"][0]["path"] == str(ete.resolve())
    assert srch["hits"][0]["score"] == 1.0

    # R19: embed_images(persist=True) on already-indexed nested file keeps registered root.
    await indexer.embed_images([str(ete)], persist=True)
    ete.unlink()
    rescan = await indexer.index_folders([str(root)])
    assert rescan["pruned"] == 1
    assert str(ete.resolve()) not in indexer.vectors(roots=[str(root)])["vectors"]

    # R20: explicit device="gpu" on CPU-only daemon rejects even on an ephemeral cache hit.
    other = nested / "Été_extra_1.png"
    await indexer.embed_images([str(other)], device="cpu")
    with pytest.raises(ProtocolError) as exc_gpu:
        await indexer.embed_images([str(other)], device="gpu")
    assert exc_gpu.value.code == "gpu_unavailable"

    # R11 + R16: serve_forever cancels cleanly with idle client; explicit null & huge int rejected.
    sock_base = os.environ.get("XDG_RUNTIME_DIR") or "/tmp"
    with tempfile.TemporaryDirectory(dir=sock_base, prefix="mi-") as sock_dir:
        sock_path = Path(sock_dir) / "s.sock"
        server = MediaIndexServer(indexer, sock_path)
        serve_task = asyncio.create_task(server.serve_forever())
        while not sock_path.exists():
            await asyncio.sleep(0.01)

        aclient = AsyncMediaIndexClient(sock_path)
        with pytest.raises(MediaIndexClientError) as err_null:
            await aclient.request({"cmd": "embed_images", "paths": [], "persist": None})
        assert err_null.value.code == "invalid_request"

        with pytest.raises(MediaIndexClientError) as err_overflow:
            await aclient.request({"cmd": "gpu_evict_if_idle", "client": "x", "wait_s": 10**400})
        assert err_overflow.value.code == "invalid_request"

        # Hold an idle persistent client open, then cancel serve_forever().
        reader, writer = await asyncio.open_unix_connection(str(sock_path))
        writer.write((json.dumps({"cmd": "status"}) + "\n").encode("utf-8"))
        await writer.drain()
        assert json.loads(await reader.readline())["ok"] is True

        serve_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(serve_task, timeout=2.0)
        writer.close()
        await writer.wait_closed()
        store.close()


async def test_socket_pause_between_commits_in_single_batch_and_resume_finishes(
    tmp_path: Path,
) -> None:
    """R1: fresh Unix socket pause queued after commit #1 stops a 3-file batch before #2."""
    root = tmp_path / "imgs"
    _write_png(root / "a.png", (200, 10, 10))
    _write_png(root / "b.png", (10, 200, 10))
    _write_png(root / "c.png", (10, 10, 200))

    store = MediaIndexStore(tmp_path / "index.db")
    backend = StubImageBackend(dim=16, simulate_gpu=False)
    gpu = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: False,
        supports_gpu=False,
    )
    indexer = MediaIndexer(store=store, backend=backend, gpu=gpu)

    sock_base = os.environ.get("XDG_RUNTIME_DIR") or "/tmp"
    with tempfile.TemporaryDirectory(dir=sock_base, prefix="mi-") as sock_dir:
        sock_path = Path(sock_dir) / "s.sock"
        server = MediaIndexServer(indexer, sock_path)
        await server.start()
        try:
            aclient = AsyncMediaIndexClient(sock_path)
            pause_task: asyncio.Task[dict[str, object]] | None = None
            orig_upsert = store.upsert_indexed_file
            commits = 0

            def _hooked_upsert(*args: object, **kwargs: object) -> bool:
                nonlocal commits, pause_task
                ok = orig_upsert(*args, **kwargs)  # type: ignore[arg-type]
                commits += 1
                if commits == 1:
                    # Fresh client connection opened right after commit #1.
                    pause_task = asyncio.create_task(aclient.request({"cmd": "pause"}))
                return ok

            store.upsert_indexed_file = _hooked_upsert  # type: ignore[method-assign]
            paused = await aclient.request(
                {"cmd": "index_folders", "roots": [str(root)], "batch_size": 3}
            )
            assert pause_task is not None
            pause_reply = await pause_task
            assert pause_reply["state"] == "paused"
            assert paused["state"] == "paused"
            assert paused["indexed"] == 1
            assert paused["remaining"] == 2

            resumed = await aclient.request({"cmd": "resume"})
            assert resumed["resumed"] is True
            assert resumed["state"] == "idle"
            assert resumed["indexed"] == 2
            assert resumed["remaining"] == 0
            vecs = await aclient.request({"cmd": "vectors", "roots": [str(root)]})
            assert len(vecs["vectors"]) == 3
        finally:
            await server.stop()
            store.close()


async def test_superseded_writes_rejected_for_persist_and_same_size_mtime_replace(
    tmp_path: Path,
) -> None:
    """R3: older encodes rejected in both embed_images(persist=True) and same-size/mtime replace."""
    root = tmp_path / "imgs"
    img = root / "same.png"
    _write_png(img, (255, 0, 0), size=(16, 16))
    v1_bytes = img.read_bytes()

    # Build a second valid PNG with the exact same byte length (pad trailing bytes after IEND?
    # Better: pick two colors and pad PNG tEXt or exact length via BMP, which is exact-size!).
    bmp = root / "fixed.bmp"
    Image.new("RGB", (16, 16), color=(255, 0, 0)).save(bmp, format="BMP")
    orig_stat = bmp.stat()

    slow_entered = threading.Event()
    slow_release = threading.Event()

    class BlockingMeanBackend(StubImageBackend):
        def __init__(self) -> None:
            super().__init__(dim=16, simulate_gpu=False)

        def encode_image_bytes(
            self,
            items: Sequence[tuple[str, bytes]],
            *,
            pool: PoolMode = "mean",
            device: DeviceUsed = "cpu",
        ) -> tuple[dict[str, np.ndarray], dict[str, str]]:
            if pool == "mean":
                slow_entered.set()
                slow_release.wait(timeout=2.0)
            return super().encode_image_bytes(items, pool=pool, device=device)

    store = MediaIndexStore(tmp_path / "index.db")
    backend = BlockingMeanBackend()
    gpu = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: False,
        supports_gpu=False,
    )
    indexer = MediaIndexer(store=store, backend=backend, gpu=gpu)

    # Case A: embed_images(persist=True) superseded by ordinary replacement + max encode.
    t1 = asyncio.create_task(indexer.embed_images([str(img)], pool="mean", persist=True))
    while not slow_entered.is_set():
        await asyncio.sleep(0.005)
    _write_png(img, (0, 0, 255), size=(24, 24))
    assert img.read_bytes() != v1_bytes
    await indexer.embed_images([str(img)], pool="max", persist=True)
    max_before_a = indexer.vectors(roots=[str(root)], pool="max")["vectors"]
    assert str(img.resolve()) in max_before_a
    slow_release.set()
    await t1
    max_after_a = indexer.vectors(roots=[str(root)], pool="max")["vectors"]
    assert str(img.resolve()) in max_after_a
    assert np.allclose(max_before_a[str(img.resolve())], max_after_a[str(img.resolve())])

    # Case B: index_folders superseded by same-size, same-mtime replacement + max encode.
    slow_entered.clear()
    slow_release.clear()
    # Clean img so only bmp is pending for mean.
    img.unlink()
    t2 = asyncio.create_task(indexer.index_folders([str(root)], pool="mean"))
    while not slow_entered.is_set():
        await asyncio.sleep(0.005)
    Image.new("RGB", (16, 16), color=(0, 255, 0)).save(bmp, format="BMP")
    os.utime(bmp, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns))
    assert bmp.stat().st_size == orig_stat.st_size
    assert bmp.stat().st_mtime_ns == orig_stat.st_mtime_ns
    await indexer.embed_images([str(bmp)], pool="max", persist=True)
    max_before_b = indexer.vectors(roots=[str(root)], pool="max")["vectors"]
    assert str(bmp.resolve()) in max_before_b
    slow_release.set()
    await t2
    max_after_b = indexer.vectors(roots=[str(root)], pool="max")["vectors"]
    assert str(bmp.resolve()) in max_after_b
    assert np.allclose(max_before_b[str(bmp.resolve())], max_after_b[str(bmp.resolve())])
    store.close()


async def test_server_lifecycle_cancel_during_start_and_stop_wakes_serve_forever(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R11: cancel during start() cleans socket; external stop() completes serve_forever()."""
    store = MediaIndexStore(tmp_path / "index.db")
    backend = StubImageBackend(dim=16, simulate_gpu=False)
    gpu = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: False,
        supports_gpu=False,
    )
    indexer = MediaIndexer(store=store, backend=backend, gpu=gpu)

    sock_base = os.environ.get("XDG_RUNTIME_DIR") or "/tmp"
    with tempfile.TemporaryDirectory(dir=sock_base, prefix="mi-") as sock_dir:
        sock_path = Path(sock_dir) / "cancel.sock"
        server = MediaIndexServer(indexer, sock_path)
        loop = asyncio.get_running_loop()

        async def _cancelled_start(*_args: object, **_kwargs: object) -> object:
            raise asyncio.CancelledError

        monkeypatch.setattr(loop, "create_unix_server", _cancelled_start)
        with pytest.raises(asyncio.CancelledError):
            await server.start()
        assert not sock_path.exists()

    monkeypatch.undo()

    with tempfile.TemporaryDirectory(dir=sock_base, prefix="mi-") as sock_dir:
        sock_path = Path(sock_dir) / "stop.sock"
        server2 = MediaIndexServer(indexer, sock_path)
        serve_task = asyncio.create_task(server2.serve_forever())
        while not sock_path.exists():
            await asyncio.sleep(0.01)
        await server2.stop()
        await asyncio.wait_for(serve_task, timeout=2.0)
        assert not sock_path.exists()
    store.close()


def test_root_fd_stays_anchored_across_concurrent_root_swap(tmp_path: Path) -> None:
    """R12: reads anchored to root_fd ignore a subsequent swap of the root pathname."""
    real_root = tmp_path / "root"
    other_root = tmp_path / "other"
    _write_png(real_root / "pic.png", (255, 0, 0))
    _write_png(other_root / "pic.png", (0, 0, 255))
    expected_bytes = (real_root / "pic.png").read_bytes()

    root_fd = open_directory_fd(real_root)
    try:
        moved = tmp_path / "moved_root"
        real_root.rename(moved)
        real_root.symlink_to(other_root)
        raw, _, _, _ = read_regular_file_bytes(
            real_root / "pic.png",
            root_fd=root_fd,
            relative_path=Path("pic.png"),
        )
        assert raw == expected_bytes
    finally:
        os.close(root_fd)


async def test_legacy_database_without_casefold_columns_migrates_and_ranks_unicode(
    tmp_path: Path,
) -> None:
    """R15: pre-migration DB without filename_cf/stem_cf opens cleanly and backfills."""
    db_path = tmp_path / "legacy.db"
    root = tmp_path / "lib"
    img_path = root / "Straße.png"
    other_path = root / "Straße_extra.png"

    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE folders (
            root_path TEXT PRIMARY KEY,
            excludes_json TEXT NOT NULL DEFAULT '[]',
            added_at REAL NOT NULL
        );
        CREATE TABLE files (
            path TEXT PRIMARY KEY,
            root_path TEXT NOT NULL,
            size INTEGER NOT NULL,
            mtime_ns INTEGER NOT NULL,
            file_sha256 TEXT NOT NULL,
            kind TEXT NOT NULL,
            width INTEGER,
            height INTEGER,
            indexed_at REAL NOT NULL
        );
        CREATE TABLE file_vectors (
            path TEXT NOT NULL,
            layout_space_id TEXT NOT NULL,
            source_size INTEGER NOT NULL,
            source_mtime_ns INTEGER NOT NULL,
            source_sha256 TEXT NOT NULL,
            dim INTEGER NOT NULL,
            vector_blob BLOB NOT NULL,
            updated_at REAL NOT NULL,
            PRIMARY KEY (path, layout_space_id)
        );
        CREATE VIRTUAL TABLE fts_files USING fts5(
            path UNINDEXED,
            filename,
            stem,
            tokenize = 'unicode61'
        );
        """
    )
    vec_blob = np.ones(16, dtype=np.float32).tobytes()
    for p in (img_path, other_path):
        conn.execute(
            "INSERT INTO files VALUES (?, ?, 10, 1, 'abc', 'image', 16, 16, 1.0)",
            (str(p), str(root)),
        )
        conn.execute(
            "INSERT INTO file_vectors VALUES (?, ?, 10, 1, 'abc', 16, ?, 1.0)",
            (str(p), "stub-hash-v1:single:v1:mean", vec_blob),
        )
        conn.execute(
            "INSERT INTO fts_files VALUES (?, ?, ?)",
            (str(p), p.name, p.stem),
        )
    conn.commit()
    conn.close()

    store = MediaIndexStore(db_path)
    backend = StubImageBackend(dim=16, simulate_gpu=False)
    gpu = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: False,
        supports_gpu=False,
    )
    indexer = MediaIndexer(store=store, backend=backend, gpu=gpu)
    res = await indexer.search(query="STRASSE.PNG", roots=[str(root)], limit=1)
    assert res["hits"][0]["path"] == str(img_path)
    assert res["hits"][0]["score"] == 1.0
    store.close()


async def test_renamed_root_directory_old_job_cannot_overwrite_new_root_vectors(
    tmp_path: Path,
) -> None:
    """R3: old job holding renamed root_fd rejects write instead of evicting new root's vectors."""
    root = tmp_path / "dir"
    _write_png(root / "pic.png", (255, 0, 0), size=(16, 16))

    entered = threading.Event()
    release = threading.Event()

    class SlowMeanBackend(StubImageBackend):
        def __init__(self) -> None:
            super().__init__(dim=16, simulate_gpu=False)

        def encode_image_bytes(
            self,
            items: Sequence[tuple[str, bytes]],
            *,
            pool: PoolMode = "mean",
            device: DeviceUsed = "cpu",
        ) -> tuple[dict[str, np.ndarray], dict[str, str]]:
            if pool == "mean":
                entered.set()
                if not release.wait(timeout=5.0):
                    raise AssertionError("the old encode was never released")
            return super().encode_image_bytes(items, pool=pool, device=device)

    store = MediaIndexStore(tmp_path / "index.db")
    backend = SlowMeanBackend()
    gpu = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: False,
        supports_gpu=False,
    )
    indexer = MediaIndexer(store=store, backend=backend, gpu=gpu)

    old_task = asyncio.create_task(indexer.index_folders([str(root)], pool="mean"))
    while not entered.is_set():
        await asyncio.sleep(0.005)

    # Rename the original directory and create a new directory at the same pathname.
    moved = tmp_path / "dir_old"
    root.rename(moved)
    _write_png(root / "pic.png", (0, 255, 0), size=(24, 24))
    await indexer.embed_images([str(root / "pic.png")], pool="max", persist=True)
    max_before = indexer.vectors(roots=[str(root)], pool="max")["vectors"]
    assert str((root / "pic.png").resolve()) in max_before

    release.set()
    await old_task
    max_after = indexer.vectors(roots=[str(root)], pool="max")["vectors"]
    assert str((root / "pic.png").resolve()) in max_after
    assert np.allclose(
        max_before[str((root / "pic.png").resolve())],
        max_after[str((root / "pic.png").resolve())],
    )
    store.close()


async def test_overlapping_paused_jobs_for_distinct_roots_both_resume(tmp_path: Path) -> None:
    """R21: a job paused mid-run and the request waiting behind it are both kept for resume."""
    root_a = tmp_path / "root_a"
    root_b = tmp_path / "root_b"
    _write_png(root_a / "a1.png", (200, 10, 10))
    _write_png(root_a / "a2.png", (200, 50, 10))
    _write_png(root_b / "b1.png", (10, 10, 200))
    _write_png(root_b / "b2.png", (10, 50, 200))

    a2_entered = threading.Event()
    a2_release = threading.Event()

    class SyncedBackend(StubImageBackend):
        def __init__(self) -> None:
            super().__init__(dim=16, simulate_gpu=False)

        def encode_image_bytes(
            self,
            items: Sequence[tuple[str, bytes]],
            *,
            pool: PoolMode = "mean",
            device: DeviceUsed = "cpu",
        ) -> tuple[dict[str, np.ndarray], dict[str, str]]:
            if any(Path(k).name == "a2.png" for k, _ in items):
                a2_entered.set()
                if not a2_release.wait(timeout=5.0):
                    raise AssertionError("a2's encode was never released")
            return super().encode_image_bytes(items, pool=pool, device=device)

    store = MediaIndexStore(tmp_path / "index.db")
    backend = SyncedBackend()
    gpu = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: False,
        supports_gpu=False,
    )
    indexer = MediaIndexer(store=store, backend=backend, gpu=gpu)

    sock_base = os.environ.get("XDG_RUNTIME_DIR") or "/tmp"
    with tempfile.TemporaryDirectory(dir=sock_base, prefix="mi-") as sock_dir:
        sock_path = Path(sock_dir) / "overlap.sock"
        server = MediaIndexServer(indexer, sock_path)
        await server.start()
        try:
            aclient = AsyncMediaIndexClient(sock_path)
            t_a = asyncio.create_task(
                aclient.request({"cmd": "index_folders", "roots": [str(root_a)], "batch_size": 1})
            )
            t_b = asyncio.create_task(
                aclient.request({"cmd": "index_folders", "roots": [str(root_b)], "batch_size": 1})
            )
            while not a2_entered.is_set():
                await asyncio.sleep(0.005)
            # One request runs at a time: b waits for a, listed as a scanning run.
            status = await aclient.request({"cmd": "status"})
            assert [run["scanning"] for run in status["indexing"]["runs"]] == [False, True]
            pause_reply = await aclient.request({"cmd": "pause"})
            assert pause_reply["state"] == "paused"
            a2_release.set()

            res_a, res_b = await asyncio.gather(t_a, t_b)
            assert (res_a["state"], res_a["indexed"], res_a["remaining"]) == ("paused", 1, 1)
            # b's turn came while paused: it was queued without walking.
            assert (res_b["state"], res_b["indexed"]) == ("paused", 0)
            status = await aclient.request({"cmd": "status"})
            assert status["indexing"]["queued"] == [[str(root_a)], [str(root_b)]]

            resumed = await aclient.request({"cmd": "resume"})
            assert resumed["resumed"] is True
            assert resumed["state"] == "idle"
            assert resumed["indexed"] == 3
            assert (
                len((await aclient.request({"cmd": "vectors", "roots": [str(root_a)]}))["vectors"])
                == 2
            )
            assert (
                len((await aclient.request({"cmd": "vectors", "roots": [str(root_b)]}))["vectors"])
                == 2
            )
        finally:
            await server.stop()
            store.close()


async def test_real_start_cancellation_after_selector_registration_cleans_up(
    tmp_path: Path,
) -> None:
    """R11: cancelling start() after listener registration removes both socket and selector fd."""
    store = MediaIndexStore(tmp_path / "index.db")
    backend = StubImageBackend(dim=16, simulate_gpu=False)
    gpu = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: False,
        supports_gpu=False,
    )
    indexer = MediaIndexer(store=store, backend=backend, gpu=gpu)
    loop = asyncio.get_running_loop()

    sock_base = os.environ.get("XDG_RUNTIME_DIR") or "/tmp"
    with tempfile.TemporaryDirectory(dir=sock_base, prefix="mi-") as sock_dir:
        sock_path = Path(sock_dir) / "real-cancel.sock"
        server = MediaIndexServer(indexer, sock_path)
        before_fds = set(loop._selector.get_map().keys())  # type: ignore[attr-defined]

        start_task = asyncio.create_task(server.start())
        # Step one turn: start_unix_server(start_serving=False) completes and
        # start_serving() registers the listener fd then yields at await sleep(0).
        await asyncio.sleep(0)
        start_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await start_task

        after_fds = set(loop._selector.get_map().keys())  # type: ignore[attr-defined]
        assert not sock_path.exists()
        assert after_fds == before_fds
    store.close()


def test_open_directory_fd_rejects_symlink_without_reresolving(tmp_path: Path) -> None:
    """R12: open_directory_fd walks already-resolved components with O_NOFOLLOW."""
    target = tmp_path / "real_target"
    target.mkdir()
    link = tmp_path / "symlink_root"
    link.symlink_to(target)
    with pytest.raises(OSError):
        open_directory_fd(link)


def test_concurrent_legacy_database_opens_serialize_migration(tmp_path: Path) -> None:
    """R15: concurrent opens of a legacy DB without casefold columns never hit duplicate column."""
    db_path = tmp_path / "concurrent_legacy.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE folders (
            root_path TEXT PRIMARY KEY,
            excludes_json TEXT NOT NULL DEFAULT '[]',
            added_at REAL NOT NULL
        );
        CREATE TABLE files (
            path TEXT PRIMARY KEY,
            root_path TEXT NOT NULL,
            size INTEGER NOT NULL,
            mtime_ns INTEGER NOT NULL,
            file_sha256 TEXT NOT NULL,
            kind TEXT NOT NULL,
            width INTEGER,
            height INTEGER,
            indexed_at REAL NOT NULL
        );
        INSERT INTO files VALUES ('/tmp/lib/Été.png', '/tmp/lib', 10, 1, 'a', 'image', 16, 16, 1.0);
        """
    )
    conn.commit()
    conn.close()

    barrier = threading.Barrier(2)
    errors: list[BaseException] = []
    stores: list[MediaIndexStore] = []
    lock = threading.Lock()

    def _open() -> None:
        try:
            barrier.wait(timeout=2.0)
            st = MediaIndexStore(db_path)
            with lock:
                stores.append(st)
        except BaseException as exc:
            with lock:
                errors.append(exc)

    threads = [threading.Thread(target=_open) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
    for st in stores:
        st.close()
    assert errors == []
    assert len(stores) == 2


async def test_established_socket_pause_after_commit_1_stops_before_commit_2(
    tmp_path: Path,
) -> None:
    """R1: pause over an already-established idle connection stops a 3-file batch at 1."""
    root = tmp_path / "imgs"
    _write_png(root / "a.png", (200, 10, 10))
    _write_png(root / "b.png", (10, 200, 10))
    _write_png(root / "c.png", (10, 10, 200))

    store = MediaIndexStore(tmp_path / "index.db")
    backend = StubImageBackend(dim=16, simulate_gpu=False)
    gpu = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: False,
        supports_gpu=False,
    )
    indexer = MediaIndexer(store=store, backend=backend, gpu=gpu)

    sock_base = os.environ.get("XDG_RUNTIME_DIR") or "/tmp"
    with tempfile.TemporaryDirectory(dir=sock_base, prefix="mi-") as sock_dir:
        sock_path = Path(sock_dir) / "est.sock"
        server = MediaIndexServer(indexer, sock_path)
        await server.start()
        try:
            # Establish a persistent connection and complete one request so it is no longer
            # in `_newly_accepted` and relies strictly on established-socket tracking.
            est_reader, est_writer = await asyncio.open_unix_connection(str(sock_path))
            est_writer.write((json.dumps({"cmd": "status"}) + "\n").encode("utf-8"))
            await est_writer.drain()
            assert json.loads(await est_reader.readline())["ok"] is True

            aclient = AsyncMediaIndexClient(sock_path)
            orig_upsert = store.upsert_indexed_file
            commits = 0

            def _hooked_upsert(*args: object, **kwargs: object) -> bool:
                nonlocal commits
                ok = orig_upsert(*args, **kwargs)  # type: ignore[arg-type]
                commits += 1
                if commits == 1:
                    est_writer.write((json.dumps({"cmd": "pause"}) + "\n").encode("utf-8"))
                return ok

            store.upsert_indexed_file = _hooked_upsert  # type: ignore[method-assign]
            paused = await aclient.request(
                {"cmd": "index_folders", "roots": [str(root)], "batch_size": 3}
            )
            pause_reply = json.loads(await est_reader.readline())
            assert pause_reply["ok"] is True
            assert pause_reply["state"] == "paused"
            assert paused["state"] == "paused"
            assert paused["indexed"] == 1
            assert paused["remaining"] == 2

            est_writer.close()
            await est_writer.wait_closed()

            resumed = await aclient.request({"cmd": "resume"})
            assert resumed["resumed"] is True
            assert resumed["indexed"] == 2
            assert resumed["remaining"] == 0
        finally:
            await server.stop()
            store.close()


def test_cross_connection_begin_immediate_serializes_validation_and_write(tmp_path: Path) -> None:
    """R3: BEGIN IMMEDIATE serializes snapshot validation with DB writes across connections."""
    db_path = tmp_path / "shared.db"
    root = tmp_path / "dir"
    _write_png(root / "pic.png", (255, 0, 0), size=(16, 16))
    img_path = (root / "pic.png").resolve()

    store1 = MediaIndexStore(db_path)
    store2 = MediaIndexStore(db_path)
    v1 = np.ones(16, dtype=np.float32)
    v2 = np.full(16, 2.0, dtype=np.float32)

    entered_tx = threading.Event()
    release_tx = threading.Event()
    writer2_finished = threading.Event()

    def _validate_hold() -> bool:
        entered_tx.set()
        # Hold while connection 2 attempts to commit; SQLite BEGIN IMMEDIATE must block
        # connection 2 until this transaction commits/rolls back.
        release_tx.wait(timeout=2.0)
        return True

    def _writer1() -> None:
        store1.upsert_indexed_file(
            path=str(img_path),
            root_path=str(root.resolve()),
            size=10,
            mtime_ns=1,
            digest="old",
            kind="image",
            width=16,
            height=16,
            layout_space_id="m:s:v1:mean",
            vector=v1,
            validate_before_write=_validate_hold,
        )

    def _writer2() -> None:
        store2.upsert_indexed_file(
            path=str(img_path),
            root_path=str(root.resolve()),
            size=20,
            mtime_ns=2,
            digest="new",
            kind="image",
            width=24,
            height=24,
            layout_space_id="m:s:v1:max",
            vector=v2,
            validate_before_write=lambda: True,
        )
        writer2_finished.set()

    t1 = threading.Thread(target=_writer1)
    t1.start()
    assert entered_tx.wait(timeout=2.0)

    t2 = threading.Thread(target=_writer2)
    t2.start()
    # Connection 2 MUST still be blocked waiting on BEGIN IMMEDIATE while connection 1 validates.
    assert not writer2_finished.wait(timeout=0.1)

    release_tx.set()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)
    assert writer2_finished.is_set()
    # Connection 2 ran strictly after connection 1 and its newer max vector is intact.
    max_rows = store2.load_vectors(layout_space_id="m:s:v1:max", roots=[str(root)])
    max_vecs = {row.path: row.vector for row in max_rows}
    assert str(img_path) in max_vecs
    assert np.allclose(max_vecs[str(img_path)], v2)
    store1.close()
    store2.close()


async def test_repaused_resumed_job_stays_at_front_ahead_of_new_submissions(
    tmp_path: Path,
) -> None:
    """R21: pausing resumed A and submitting A then D preserves resume order A, B, C, D."""
    roots = {name: tmp_path / f"r_{name}" for name in ("A", "B", "C", "D")}
    for name, r in roots.items():
        _write_png(r / f"{name.lower()}1.png", (100, 100, 100))
        _write_png(r / f"{name.lower()}2.png", (150, 150, 150))

    store = MediaIndexStore(tmp_path / "index.db")
    backend = StubImageBackend(dim=16, simulate_gpu=False)
    gpu = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: False,
        supports_gpu=False,
    )
    indexer = MediaIndexer(store=store, backend=backend, gpu=gpu)

    # Queue A, B, C while paused.
    indexer.pause()
    for name in ("A", "B", "C"):
        res = await indexer.index_folders([str(roots[name])], batch_size=2)
        assert res["state"] == "paused"

    # Resume -> pause right after A's first commit, then submit A and D while paused.
    orig_upsert = store.upsert_indexed_file
    a_commits = 0
    order_after: list[str] = []
    recording = False

    def _hooked_upsert(*args: object, **kwargs: object) -> bool:
        nonlocal a_commits
        ok = orig_upsert(*args, **kwargs)  # type: ignore[arg-type]
        root_name = Path(str(kwargs.get("root_path", ""))).name
        if recording:
            if not order_after or order_after[-1] != root_name:
                order_after.append(root_name)
        elif root_name == "r_A":
            a_commits += 1
            if a_commits == 1:
                indexer.pause()
        return ok

    store.upsert_indexed_file = _hooked_upsert  # type: ignore[method-assign]
    paused_again = await indexer.resume()
    assert paused_again["state"] == "paused"
    await indexer.index_folders([str(roots["A"])], batch_size=2)
    await indexer.index_folders([str(roots["D"])], batch_size=2)

    recording = True
    done = await indexer.resume()
    assert done["state"] == "idle"
    assert order_after == ["r_A", "r_B", "r_C", "r_D"]
    store.close()


def _run_four_way_legacy_open_trial(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE folders (
            root_path TEXT PRIMARY KEY,
            excludes_json TEXT NOT NULL DEFAULT '[]',
            added_at REAL NOT NULL
        );
        CREATE TABLE files (
            path TEXT PRIMARY KEY,
            root_path TEXT NOT NULL,
            size INTEGER NOT NULL,
            mtime_ns INTEGER NOT NULL,
            file_sha256 TEXT NOT NULL,
            kind TEXT NOT NULL,
            width INTEGER,
            height INTEGER,
            indexed_at REAL NOT NULL
        );
        """
    )
    conn.commit()
    conn.close()

    barrier = threading.Barrier(4)
    errors: list[BaseException] = []
    stores: list[MediaIndexStore] = []
    lock = threading.Lock()

    def _open() -> None:
        try:
            barrier.wait(timeout=2.0)
            st = MediaIndexStore(db_path)
            with lock:
                stores.append(st)
        except BaseException as exc:
            with lock:
                errors.append(exc)

    threads = [threading.Thread(target=_open) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
    for st in stores:
        st.close()
    assert errors == [], f"Failed opening {db_path.name}: {errors}"
    assert len(stores) == 4


def test_four_way_concurrent_legacy_database_opens_succeed_under_contention(
    tmp_path: Path,
) -> None:
    """R15: repeated 4-way simultaneous opens of fresh legacy DBs never fail on WAL lock."""
    for trial in range(25):
        _run_four_way_legacy_open_trial(tmp_path / f"wal_race_{trial}.db")


@pytest.mark.asyncio
async def test_steps_one_indexing_advances_past_35_corrupt_files_and_retries_on_replace(
    tmp_path: Path,
) -> None:
    """Issue #7: permanently failing files are recorded so steps=1 advances and retries on edit."""
    root = tmp_path / "mixed"
    root.mkdir()
    bad_paths: list[Path] = []
    for i in range(35):
        p = root / f"a_bad_{i:02d}.png"
        p.write_bytes(b"not a valid png image")
        bad_paths.append(p)
    good_paths: list[Path] = []
    for i in range(5):
        p = root / f"z_good_{i:02d}.png"
        _write_png(p, (20 + i * 40, 100, 180))
        good_paths.append(p)

    store = MediaIndexStore(tmp_path / "index.db")
    backend = StubImageBackend()
    gpu = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: False,
        supports_gpu=False,
    )
    indexer = MediaIndexer(store=store, backend=backend, gpu=gpu)

    # First steps=1 call hits the first 32 bad files and records their failures.
    step1 = await indexer.index_folders([str(root)], steps=1, batch_size=32)
    assert step1["indexed"] == 0
    assert step1["failed"] == 32
    assert step1["failed_files"] == 32
    assert step1["remaining"] == 8

    # Second steps=1 call skips the 32 previously failed files and processes the
    # remaining 3 bad files + all 5 valid images.
    step2 = await indexer.index_folders([str(root)], steps=1, batch_size=32)
    assert step2["skipped"] == 32
    assert step2["indexed"] == 5
    assert step2["failed"] == 3
    assert step2["failed_files"] == 35
    assert step2["remaining"] == 0

    st = await indexer.status()
    assert st["indexing"]["indexed_files"] == 5
    assert st["indexing"]["failed_files"] == 35
    assert len(st["indexing"]["failed_paths"]) == 35

    # Third call skips everything (both 5 indexed and 35 failed unchanged snapshots).
    step3 = await indexer.index_folders([str(root)], steps=1, batch_size=32)
    assert step3["indexed"] == 0
    assert step3["failed"] == 0
    assert step3["skipped"] == 40
    assert step3["remaining"] == 0

    # Replacing a previously failed file with a valid image retries and indexes it.
    repaired = bad_paths[0]
    _write_png(repaired, (240, 60, 40))
    step4 = await indexer.index_folders([str(root)], steps=1, batch_size=32)
    assert step4["indexed"] == 1
    assert step4["failed"] == 0
    assert step4["failed_files"] == 34

    # Deleting a failed file prunes its failure entry cleanly.
    bad_paths[1].unlink()
    step5 = await indexer.index_folders([str(root)], steps=1, batch_size=32)
    assert step5["failed_files"] == 33
    st_final = await indexer.status()
    assert st_final["indexing"]["indexed_files"] == 6
    assert st_final["indexing"]["failed_files"] == 33
    assert str(repaired.resolve()) not in st_final["indexing"]["failed_paths"]
    assert str(bad_paths[1].resolve()) not in st_final["indexing"]["failed_paths"]
    store.close()


async def test_pipelined_image_indexing_overlaps_ocr_honors_steps_and_pause(
    tmp_path: Path,
) -> None:
    """Multi-batch image indexing runs OCR concurrently with encoding while honoring steps/pause."""
    import time

    from media_index.documents import DocumentExtractionOptions

    root = tmp_path / "gallery"
    root.mkdir()
    valid_paths: list[Path] = []
    for i in range(9):
        p = root / f"img_{i:02d}.png"
        _write_png(p, ((i * 27) % 255, 80, (255 - i * 25) % 255), size=(64, 64))
        valid_paths.append(p)
    corrupt = root / "img_99_corrupt.png"
    corrupt.write_bytes(b"not-a-png")

    active_ocr = 0
    max_concurrent_ocr = 0
    ocr_lock = threading.Lock()
    ocr_overlap_reached = threading.Event()

    def slow_parallel_ocr(raw_bytes: bytes, _lang: str) -> tuple[str, None]:
        nonlocal active_ocr, max_concurrent_ocr
        with ocr_lock:
            active_ocr += 1
            if active_ocr > max_concurrent_ocr:
                max_concurrent_ocr = active_ocr
            if active_ocr >= 2:
                ocr_overlap_reached.set()
        try:
            # Wait briefly so sibling OCR workers overlap deterministically.
            ocr_overlap_reached.wait(timeout=0.3)
            time.sleep(0.01)
            return f"OCR_{len(raw_bytes)}", None
        finally:
            with ocr_lock:
                active_ocr -= 1

    store = MediaIndexStore(tmp_path / "index.db")
    backend = StubImageBackend(dim=16, simulate_gpu=False)
    gpu = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: False,
        supports_gpu=False,
    )
    indexer = MediaIndexer(
        store=store,
        backend=backend,
        gpu=gpu,
        document_options=DocumentExtractionOptions(ocr_fn=slow_parallel_ocr),
    )

    try:
        # 1) steps=2 with batch_size=3 indexes 6 files (2 windows) across parallel OCR threads.
        res1 = await indexer.index_folders([str(root)], steps=2, batch_size=3)
        assert res1["state"] == "idle"
        assert res1["indexed"] == 6
        assert res1["remaining"] == 4
        assert max_concurrent_ocr >= 2

        # Every indexed image persisted its OCR unit text.
        layout_id = backend.layout_space_id("mean")
        unit_rows = store.load_unit_vectors(layout_space_id=layout_id, roots=[str(root.resolve())])
        units_by_path = {row.path: row for row in unit_rows}
        assert len(units_by_path) == 6
        for path in valid_paths[:6]:
            assert units_by_path[str(path.resolve())].text.startswith("OCR_")

        # 2) Pausing via _control_barrier after 1 more file stops cleanly without losing remaining.
        paused_once = False

        async def pause_after_one() -> None:
            nonlocal paused_once
            runs = (await indexer.status())["indexing"]["runs"]
            if runs and runs[0]["done_files"] == 1 and not paused_once:
                paused_once = True
                indexer.pause()

        indexer.set_control_barrier(pause_after_one)
        res2 = await indexer.index_folders([str(root)], batch_size=2)
        assert res2["state"] == "paused"
        assert res2["indexed"] == 1
        assert res2["remaining"] == 3

        # 3) Resuming finishes the final 2 valid images + 1 corrupt image failure cleanly.
        indexer.set_control_barrier(None)
        res3 = await indexer.resume()
        assert res3["resumed"] is True
        assert res3["indexed"] == 2
        assert res3["failed"] == 1
        assert res3["remaining"] == 0
        assert store.get_file_failure(str(corrupt.resolve()), layout_id) is not None

        # 4) get_known_file_stamps keeps indexed and failed stamps separate per path.
        indexed_stamps, failed_stamps = store.get_known_file_stamps(layout_id)
        assert len(indexed_stamps) == 9
        assert str(corrupt.resolve()) in failed_stamps
        assert str(corrupt.resolve()) not in indexed_stamps
    finally:
        store.close()


def _cpu_indexer(store: MediaIndexStore, backend: StubImageBackend) -> MediaIndexer:
    gpu = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: False,
        supports_gpu=False,
    )
    return MediaIndexer(store=store, backend=backend, gpu=gpu)


@pytest.mark.usefixtures("no_pdf_backends")
async def test_pdf_without_backends_indexes_from_its_filename(tmp_path: Path) -> None:
    """With no PDF backend a PDF is indexed by filename, not recorded as an IndexError."""
    root = tmp_path / "media"
    root.mkdir()
    pdf = root / "quarterly_report.pdf"
    Image.new("RGB", (120, 80), color=(240, 240, 240)).save(pdf, format="PDF")

    store = MediaIndexStore(tmp_path / "index.db")
    backend = StubImageBackend(dim=16, simulate_gpu=False)
    indexer = _cpu_indexer(store, backend)
    try:
        res = await indexer.index_folders([str(root)])
        assert (res["indexed"], res["failed"]) == (1, 0)

        layout_id = backend.layout_space_id("mean")
        assert store.get_file_failure(str(pdf.resolve()), layout_id) is None
        rows = store.load_unit_vectors(layout_space_id=layout_id, roots=[str(root.resolve())])
        assert [(r.unit_id, r.kind, r.page, r.text) for r in rows] == [
            (f"{pdf.resolve()}#unit=0", "pdf", None, "")
        ]
        name_vec = indexer._encode_documents([pdf.name], pool="mean", device="cpu")[0]
        assert rows[0].vector is not None
        np.testing.assert_allclose(rows[0].vector, name_vec, rtol=1e-6, atol=1e-6)
    finally:
        store.close()


async def test_document_build_rejects_empty_extraction_by_filename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Extractors return a filename placeholder; an empty list fails clearly, not IndexError."""
    store = MediaIndexStore(tmp_path / "index.db")
    indexer = _cpu_indexer(store, StubImageBackend(dim=16, simulate_gpu=False))
    encoded: list[list[str]] = []

    def no_units(*_args: object, **_kwargs: object) -> list[ExtractedUnit]:
        return []

    def spy_encode(texts: list[str], **_kwargs: object) -> np.ndarray:
        encoded.append(texts)
        return np.zeros((len(texts), 16), dtype=np.float32)

    monkeypatch.setattr(indexer_module, "extract_document_units", no_units)
    monkeypatch.setattr(indexer, "_encode_documents", spy_encode)
    try:
        with pytest.raises(ValueError, match=r"no units for notes\.txt"):
            await indexer._build_non_image_units(
                path=tmp_path / "notes.txt",
                root_str=str(tmp_path),
                kind="document",
                raw_bytes=b"",
                use_pool="mean",
                device_used="cpu",
                deepseek_ocr=False,
            )
    finally:
        store.close()
    assert encoded == []


@pytest.mark.usefixtures("pdf_backend")
async def test_unreadable_pdf_is_recorded_as_a_failure_under_either_backend(
    tmp_path: Path,
) -> None:
    """A corrupt PDF is a recorded failure, never a filename placeholder, under both backends."""
    root = tmp_path / "media"
    root.mkdir()
    pdf = root / "broken.pdf"
    pdf.write_bytes(b"not a pdf at all" * 8)

    store = MediaIndexStore(tmp_path / "index.db")
    backend = StubImageBackend(dim=16, simulate_gpu=False)
    indexer = _cpu_indexer(store, backend)
    try:
        res = await indexer.index_folders([str(root)])
        assert (res["indexed"], res["failed"]) == (0, 1)

        layout_id = backend.layout_space_id("mean")
        assert store.get_file_failure(str(pdf.resolve()), layout_id) is not None
        assert store.load_unit_vectors(layout_space_id=layout_id, roots=[str(root.resolve())]) == []
    finally:
        store.close()


@pytest.mark.parametrize("backend", [True, False])
def test_pdf_backend_state_keys_pdf_freshness_and_extraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: bool
) -> None:
    """Filename-only PDFs are re-extracted once a backend is installed, never reused."""
    store = MediaIndexStore(tmp_path / "index.db")
    indexer = _cpu_indexer(store, StubImageBackend(dim=16, simulate_gpu=False))
    pdf = tmp_path / "scan.pdf"
    try:
        monkeypatch.setattr(indexer_module, "pdf_backend_available", lambda: True)
        keys_with_backend = (indexer._pipeline_sig("pdf"), indexer._extraction_key("pdf", pdf))
        monkeypatch.setattr(indexer_module, "pdf_backend_available", lambda: backend)
        keys = (indexer._pipeline_sig("pdf"), indexer._extraction_key("pdf", pdf))
        # A failure recorded before this fix carries the backend-present signature "".
        old_failure = {str(pdf): (10, 20, "")}
        retried = indexer._needs_indexing(
            str(pdf), "pdf", 10, 20, "layout", known_stamps=({}, old_failure)
        )
    finally:
        store.close()

    assert keys_with_backend[0] == ""
    if backend:
        assert keys == keys_with_backend
        assert not retried
    else:
        assert keys[0] != "" and keys[1] != keys_with_backend[1]
        assert retried


async def test_zero_tmp_usage_incremental_vectors_cursor_and_by_kind_eta(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Indexing PDF/audio/video creates 0 /tmp files; vectors(since=) and by_kind/ETA work."""
    snap_tmp = tmp_path / "empty_tmp"
    snap_tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(snap_tmp))

    root = tmp_path / "media"
    root.mkdir()
    img1 = root / "a_img1.png"
    img2 = root / "a_img2.png"
    _write_png(img1, (200, 40, 40), size=(32, 32))
    _write_png(img2, (40, 200, 40), size=(32, 32))
    doc = root / "notes.md"
    doc.write_text("# Architecture\n\nZero-copy pinned FDs.", encoding="utf-8")

    # Minimal valid PDF via Pillow so pdftotext/pdfinfo/pdftoppm stdin paths are exercised.
    monkeypatch.setitem(sys.modules, "pypdfium2", None)
    pdf = root / "scan.pdf"
    Image.new("RGB", (120, 80), color=(240, 240, 240)).save(pdf, format="PDF")

    # Real WAV audio file.
    wav = root / "tone.wav"
    import wave as _wave

    with _wave.open(str(wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        t = np.arange(3200, dtype=np.float32) / 16000.0
        pcm = (np.sin(2.0 * np.pi * 440.0 * t) * 16000.0).astype("<i2")
        wf.writeframes(pcm.tobytes())

    # Real MP4 video via ffmpeg (only if available).
    mp4 = root / "clip.mp4"
    has_video = False
    import shutil
    import subprocess

    if shutil.which("ffmpeg"):
        proc = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=blue:s=96x64:d=1",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=1",
                "-c:v",
                "mpeg4",
                "-c:a",
                "aac",
                "-shortest",
                str(mp4),
            ],
            capture_output=True,
            check=False,
            timeout=20.0,
        )
        has_video = proc.returncode == 0

    store = MediaIndexStore(tmp_path / "index.db")
    backend = StubImageBackend(dim=16, simulate_gpu=False)
    gpu = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: False,
        supports_gpu=False,
    )
    fake_now = [100.0]
    from media_index.audio import AsrResult, AudioPipelineOptions

    class _NoopAsr:
        def transcribe(
            self, samples_16k: np.ndarray, sample_rate: int = 16000, *, device: DeviceUsed = "cpu"
        ) -> AsrResult:
            return AsrResult(text="", words=(), language="en")

    class _NoopCaptioner:
        def caption(
            self,
            samples: np.ndarray,
            sample_rate: int,
            features: object = None,
            *,
            device: DeviceUsed = "cpu",
        ) -> str:
            _ = (samples, sample_rate, features, device)
            return ""

    indexer = MediaIndexer(
        store=store,
        backend=backend,
        gpu=gpu,
        audio_options=AudioPipelineOptions(asr=_NoopAsr(), captioner=_NoopCaptioner()),
    )
    indexer.clock = lambda: fake_now[0]
    try:
        # 1) estimate() reports per-kind byte totals.
        est = await indexer.estimate([str(root)])
        assert est["pending_counts"]["image"] == 2
        assert est["pending_counts"]["document"] == 1
        assert est["pending_counts"]["pdf"] == 1
        assert est["pending_counts"]["audio"] == 1
        assert est["pending_bytes_by_kind"]["image"] == img1.stat().st_size + img2.stat().st_size
        if has_video:
            assert est["pending_counts"]["video"] == 1

        # 2) Observe by_kind and eta_seconds while indexing runs.
        observed_runs: list[dict[str, object]] = []

        async def _observe() -> None:
            fake_now[0] += 0.5
            runs = (await indexer.status())["indexing"]["runs"]
            if runs:
                observed_runs.append(runs[0])

        indexer.set_control_barrier(_observe)
        res = await indexer.index_folders([str(root)], batch_size=2)
        expected_total = 6 if has_video else 5
        assert res["indexed"] == expected_total
        assert res["failed"] == 0
        # Zero files written into tempfile.tempdir across image/doc/pdf/audio/video!
        assert list(snap_tmp.iterdir()) == []
        assert observed_runs
        assert any("by_kind" in r and "image" in r["by_kind"] for r in observed_runs)  # type: ignore[operator]
        assert any(r.get("eta_seconds") is not None for r in observed_runs)

        # 3) Incremental vectors(since=cursor) works for both JSON and binary payloads.
        v_all = indexer.vectors(roots=[str(root)])
        assert len(v_all["vectors"]) == expected_total
        cursor1 = float(v_all["cursor"])
        assert cursor1 > 0.0

        v_empty = indexer.vectors(roots=[str(root)], since=cursor1)
        assert v_empty["vectors"] == {}
        assert float(v_empty["cursor"]) == cursor1

        vb_empty = indexer.vectors_binary(roots=[str(root)], since=cursor1)
        assert vb_empty.payload["items"] == []
        assert float(vb_empty.payload["cursor"]) == cursor1

        # Add one new image and verify only the delta returns with since=cursor1.
        img3 = root / "z_new.png"
        _write_png(img3, (40, 40, 220), size=(32, 32))
        indexer.set_control_barrier(None)
        res2 = await indexer.index_folders([str(root)], batch_size=2)
        assert res2["indexed"] == 1

        v_delta = indexer.vectors(roots=[str(root)], since=cursor1)
        assert list(v_delta["vectors"].keys()) == [str(img3.resolve())]
        assert float(v_delta["cursor"]) > cursor1

        vb_delta = indexer.vectors_binary(roots=[str(root)], since=cursor1)
        assert [it["path"] for it in vb_delta.payload["items"]] == [str(img3.resolve())]
        assert float(vb_delta.payload["cursor"]) > cursor1
    finally:
        store.close()


async def test_image_dataloader_yields_on_gpu_lease_and_finishes_all_batches(
    tmp_path: Path,
) -> None:
    """DataLoader checks gpu.should_yield_gpu() between batches and finishes every image."""
    root = tmp_path / "imgs"
    root.mkdir()
    for i in range(6):
        _write_png(root / f"img_{i:02d}.png", (30 * i, 120, 200 - 20 * i), size=(24, 24))

    class _FakeProbe:
        def driver_vram_free_bytes(self) -> int:
            return 16 * 1024 * 1024 * 1024

    store = MediaIndexStore(tmp_path / "index.db")
    backend = StubImageBackend(dim=16, simulate_gpu=True)
    gpu = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: backend.gpu_resident,
        supports_gpu=True,
        vram_probe=_FakeProbe(),
    )
    indexer = MediaIndexer(store=store, backend=backend, gpu=gpu)

    devices_seen: list[str] = []
    lease_holder: list[str] = []
    batch1_started = threading.Event()
    evict_waiting = threading.Event()
    orig_encode = backend.encode_image_bytes

    def _encode_with_yield(
        items: Sequence[tuple[str, bytes]],
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "cpu",
    ) -> tuple[dict[str, np.ndarray], dict[str, str]]:
        devices_seen.append(device)
        if len(devices_seen) == 1:
            batch1_started.set()
            # Hold batch 1 briefly until evict_if_idle registers as a waiter.
            assert evict_waiting.wait(timeout=5.0)
        return orig_encode(items, pool=pool, device=device)

    backend.encode_image_bytes = _encode_with_yield  # type: ignore[method-assign]

    async def _request_evict() -> None:
        while not batch1_started.is_set():
            await asyncio.sleep(0.005)
        evict_task = asyncio.create_task(gpu.evict_if_idle(client="comfyui", wait_s=5.0))
        while not gpu.should_yield_gpu():
            await asyncio.sleep(0.005)
        evict_waiting.set()
        evict_res = await evict_task
        assert evict_res.get("lease_id"), evict_res
        lease_holder.append(str(evict_res["lease_id"]))

    try:
        evictor = asyncio.create_task(_request_evict())
        res = await indexer.index_folders([str(root)], batch_size=2, device="auto")
        await evictor
        assert res["state"] == "idle"
        assert res["indexed"] == 6
        assert res["failed"] == 0
        assert res["remaining"] == 0
        assert lease_holder, "yield lease should have been acquired mid-run"
        assert devices_seen[0] == "gpu"
        assert "cpu" in devices_seen[1:]
    finally:
        for lid in lease_holder:
            await gpu.release_lease(lid)
        store.close()


class _LeaseBeforeImageSlotGpu(GpuResourceManager):
    """Takes a real yield lease right before the image slot numbered ``lease_at`` is claimed:
    after the run's own lease check passed, so the real slot refuses with ``gpu_yield_blocked``.
    ``slots`` records each slot request: the device granted, or the refusal's code."""

    def __init__(self, *, lease_at: int, **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.lease_at = lease_at
        self.lease_ids: list[str] = []
        self.slots: list[str] = []

    @contextlib.asynccontextmanager
    async def inference_slot(
        self, requested: DeviceRequest, *, with_audio: bool = False, embedding: bool = True
    ) -> AsyncIterator[DeviceUsed]:
        if not self.lease_ids and len(self.slots) == self.lease_at:
            lease = await self.evict_if_idle(client="test", wait_s=0)
            assert lease.get("lease_id"), lease
            self.lease_ids.append(str(lease["lease_id"]))
        granted = False
        try:
            async with super().inference_slot(
                requested, with_audio=with_audio, embedding=embedding
            ) as chosen:
                granted = True
                self.slots.append(chosen)
                yield chosen
        except ProtocolError as exc:
            if not granted:
                self.slots.append(exc.code)
            raise


@pytest.mark.parametrize(
    ("batch_size", "lease_at"),
    [
        (2, 0),  # The image DataLoader's slot.
        (1, 0),  # The window path's first slot.
        (1, 2),  # The window path, once two images are already done.
    ],
)
async def test_gpu_run_holds_when_a_lease_lands_just_before_an_image_batch_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, batch_size: int, lease_at: int
) -> None:
    """Issue #21: a ``gpu`` run whose image batch slot is refused by a just-taken lease holds
    until the lease ends, then encodes each unfinished image once, with no error in its reply
    and no recorded failure."""
    monkeypatch.setattr(indexer_module, "_LEASE_RECHECK_S", 0.01)
    root = tmp_path / "imgs"
    images = [root / f"img_{i}.png" for i in range(4)]
    for i, img in enumerate(images):
        _write_png(img, (40 * i, 90, 200 - 30 * i))

    class _FakeProbe:
        def driver_vram_free_bytes(self) -> int:
            return 16 * 1024**3

    store = MediaIndexStore(tmp_path / "index.db")
    backend = StubImageBackend(dim=16, simulate_gpu=True)
    encoded: list[str] = []
    real_encode = backend.encode_image_bytes

    def encode_image_bytes(
        items: Sequence[tuple[str, bytes]],
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "cpu",
    ) -> tuple[dict[str, np.ndarray], dict[str, str]]:
        encoded.extend(key for key, _ in items)
        return real_encode(items, pool=pool, device=device)

    backend.encode_image_bytes = encode_image_bytes  # type: ignore[method-assign]
    gpu = _LeaseBeforeImageSlotGpu(
        lease_at=lease_at,
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: backend.gpu_resident,
        supports_gpu=True,
        vram_probe=_FakeProbe(),
    )
    checks: list[bool] = []
    real_check = gpu.has_active_yield_block

    async def has_active_yield_block() -> bool:
        checks.append(await real_check())
        return checks[-1]

    monkeypatch.setattr(gpu, "has_active_yield_block", has_active_yield_block)
    indexer = MediaIndexer(store=store, backend=backend, gpu=gpu)
    layout = backend.layout_space_id("mean")

    def _no_failures() -> bool:
        return all(store.get_file_failure(str(p.resolve()), layout) is None for p in images)

    task = asyncio.ensure_future(
        indexer.index_folders([str(root)], device="gpu", batch_size=batch_size)
    )
    try:
        # The run's own check saw no lease, then the slot was refused, and the run now holds,
        # checking the lease again and again.
        async with asyncio.timeout(10):
            while checks.count(True) < 3:
                assert not task.done(), task.result()
                await asyncio.sleep(0.005)
        assert checks[0] is False
        assert gpu.slots == ["gpu"] * lease_at + ["gpu_yield_blocked"]
        [run] = (await indexer.status())["indexing"]["runs"]
        assert (run["done_files"], len(encoded)) == (lease_at, lease_at)
        assert not task.done()
        assert _no_failures()

        await gpu.release_lease(gpu.lease_ids[0])
        res = await asyncio.wait_for(task, timeout=10)
        assert (res["state"], res["indexed"], res["failed"], res["remaining"]) == (
            "idle",
            len(images),
            0,
            0,
        ), res
        assert not res["errors"], res
        # Each image was encoded once: the finished ones were not redone.
        assert len(set(encoded)) == len(encoded) == len(images)
        assert set(gpu.slots[lease_at + 1 :]) == {"gpu"}
        assert _no_failures()
    finally:
        # On an early failure, end the run before its store closes under it.
        task.cancel()
        with contextlib.suppress(BaseException):
            await task
        for lid in gpu.lease_ids:
            await gpu.release_lease(lid)
        store.close()


def test_pyav_video_extract_single_keyframe_distinct_frames_and_rotation(tmp_path: Path) -> None:
    """Blocker 1: PyAV decodes forward past keyframe to target ts and applies display_matrix."""
    import hashlib
    import shutil
    import subprocess

    from media_index.audio import extract_video_segments

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg required to synthesize test clips")

    # 1) Moving 4 s clip forced to a single keyframe at t=0 (-g 250).
    moving = tmp_path / "single_kf.mp4"
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=160x120:d=4:r=10",
            "-c:v",
            "libx264",
            "-g",
            "250",
            "-keyint_min",
            "250",
            "-sc_threshold",
            "0",
            str(moving),
        ],
        capture_output=True,
        check=False,
        timeout=30.0,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
    segs = extract_video_segments(moving, segment_sec=60.0, frames_per_segment=4, include_jpeg=True)
    assert len(segs) == 1
    assert len(segs[0].pil_frames) == 4
    hashes = {hashlib.sha256(img.tobytes()).hexdigest() for img in segs[0].pil_frames}
    assert len(hashes) == 4, "single-keyframe moving clip must yield 4 distinct frames"

    # 2) Container-rotated 90° clip (320x240 raw -> 240x320 display).
    base = tmp_path / "base320x240.mp4"
    rot90 = tmp_path / "rot90.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=320x240:d=1:r=10",
            "-c:v",
            "libx264",
            str(base),
        ],
        check=True,
        timeout=30.0,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-display_rotation",
            "90",
            "-i",
            str(base),
            "-c",
            "copy",
            str(rot90),
        ],
        check=True,
        timeout=30.0,
    )
    rot_segs = extract_video_segments(rot90, segment_sec=60.0, frames_per_segment=2)
    assert len(rot_segs) == 1
    assert rot_segs[0].pil_frames[0].size == (240, 320)


async def test_bad_video_value_error_records_failure_without_aborting_run(tmp_path: Path) -> None:
    """Blocker 2: non-OSError during video CPU preparation is isolated per file."""
    import shutil
    import subprocess

    from media_index.audio import AsrResult, AudioPipelineOptions

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg required")

    root = tmp_path / "vids"
    root.mkdir()
    for name in ("bad_vid.mp4", "good_vid.mp4"):
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=green:s=96x64:d=1",
                "-c:v",
                "mpeg4",
                str(root / name),
            ],
            check=True,
            timeout=20.0,
        )

    class _VideoPrepFailBackend(StubImageBackend):
        supports_native_video = True

        def __init__(self) -> None:
            super().__init__(dim=16, simulate_gpu=False)
            self._calls = 0

        def prepare_video_frames(
            self, frames: Sequence[Image.Image], *, duration_sec: float
        ) -> dict[str, object]:
            _ = (frames, duration_sec)
            self._calls += 1
            if self._calls == 1:
                raise ValueError("aspect ratio exceeds limit")
            return {"ok": True}

        def encode_prepared_video_frames(
            self, prepared: dict[str, object], *, device: DeviceUsed = "cpu"
        ) -> np.ndarray:
            _ = (prepared, device)
            vec = np.ones(16, dtype=np.float32)
            return vec / float(np.linalg.norm(vec))

        def encode_video_frames(
            self, frames: Sequence[Image.Image], *, duration_sec: float, device: DeviceUsed = "cpu"
        ) -> np.ndarray:
            return self.encode_prepared_video_frames(
                self.prepare_video_frames(frames, duration_sec=duration_sec), device=device
            )

    class _NoopAsr:
        def transcribe(
            self, samples_16k: np.ndarray, sample_rate: int = 16000, *, device: DeviceUsed = "cpu"
        ) -> AsrResult:
            _ = (samples_16k, sample_rate, device)
            return AsrResult(text="", words=(), language="en")

    class _NoopCap:
        def caption(
            self,
            samples: np.ndarray,
            sample_rate: int,
            features: object = None,
            *,
            device: DeviceUsed = "cpu",
        ) -> str:
            _ = (samples, sample_rate, features, device)
            return ""

    store = MediaIndexStore(tmp_path / "index.db")
    backend = _VideoPrepFailBackend()
    gpu = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: False,
        supports_gpu=False,
    )
    indexer = MediaIndexer(
        store=store,
        backend=backend,
        gpu=gpu,
        audio_options=AudioPipelineOptions(asr=_NoopAsr(), captioner=_NoopCap()),
    )
    try:
        run1 = await indexer.index_folders([str(root)], batch_size=2)
        assert run1["indexed"] == 1
        assert run1["failed"] == 1
        assert run1["failed_files"] == 1
        # Second run skips both the indexed video and the permanently failed video cleanly.
        run2 = await indexer.index_folders([str(root)], batch_size=2)
        assert run2["indexed"] == 0
        assert run2["failed"] == 0
        assert run2["skipped"] == 2
    finally:
        store.close()


async def test_gpu_slot_releases_during_slow_ocr_and_auto_upgrades_back_to_gpu(
    tmp_path: Path,
) -> None:
    """Blockers 3 & 5: eviction succeeds during slow OCR; auto re-upgrades from CPU to GPU."""
    from media_index.documents import DocumentExtractionOptions

    root = tmp_path / "imgs"
    root.mkdir()
    for i in range(10):
        _write_png(root / f"img_{i:02d}.png", (20 * i, 80, 220 - 15 * i), size=(24, 24))

    class _FakeProbe:
        def driver_vram_free_bytes(self) -> int:
            return 16 * 1024 * 1024 * 1024

    ocr_release = threading.Event()
    ocr_entered = threading.Event()
    batch1_started = threading.Event()
    batch1_release = threading.Event()
    cpu_seen = threading.Event()
    cpu_release = threading.Event()

    def _slow_ocr(
        raw_bytes: bytes, languages: str = "eng"
    ) -> tuple[str, tuple[float, float, float, float] | None]:
        _ = (raw_bytes, languages)
        ocr_entered.set()
        ocr_release.wait(timeout=5.0)
        return "text", None

    store = MediaIndexStore(tmp_path / "index.db")
    backend = StubImageBackend(dim=16, simulate_gpu=True)
    gpu = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: backend.gpu_resident,
        supports_gpu=True,
        vram_probe=_FakeProbe(),
    )
    indexer = MediaIndexer(
        store=store,
        backend=backend,
        gpu=gpu,
        document_options=DocumentExtractionOptions(ocr_fn=_slow_ocr),
    )

    devices_seen: list[str] = []
    orig_encode = backend.encode_image_bytes

    def _track_encode(
        items: Sequence[tuple[str, bytes]],
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "cpu",
    ) -> tuple[dict[str, np.ndarray], dict[str, str]]:
        devices_seen.append(device)
        if len(devices_seen) == 1:
            batch1_started.set()
            assert batch1_release.wait(timeout=5.0)
        elif device == "cpu" and not cpu_seen.is_set():
            cpu_seen.set()
            assert cpu_release.wait(timeout=5.0)
        return orig_encode(items, pool=pool, device=device)

    backend.encode_image_bytes = _track_encode  # type: ignore[method-assign]

    try:
        # 1) Blocker 3: evict_if_idle succeeds immediately while OCR is STILL blocked!
        idx_task = asyncio.create_task(
            indexer.index_folders([str(root)], batch_size=2, device="auto")
        )
        while not (batch1_started.is_set() and ocr_entered.is_set()):
            assert not idx_task.done(), idx_task.exception()
            await asyncio.sleep(0.005)
        evict_task = asyncio.create_task(gpu.evict_if_idle(client="comfyui", wait_s=1.0))
        while not gpu.should_yield_gpu():
            await asyncio.sleep(0.005)
        # Release GPU batch 1 while OCR is STILL blocked: GPU slot must release immediately!
        batch1_release.set()
        evict_res = await evict_task
        assert evict_res.get("lease_id"), f"GPU slot stayed held during slow OCR: {evict_res}"
        assert not ocr_release.is_set()

        # 2) Blocker 5: release OCR -> next batch runs on CPU under the lease; release lease
        #    -> remaining batches in the same run upgrade back to GPU automatically!
        ocr_release.set()
        while not cpu_seen.is_set():
            assert not idx_task.done(), idx_task.exception()
            await asyncio.sleep(0.005)
        await gpu.release_lease(str(evict_res["lease_id"]))
        cpu_release.set()
        res = await idx_task
        assert res["indexed"] == 10
        assert res["failed"] == 0
        assert devices_seen[0] == "gpu"
        cpu_idx = devices_seen.index("cpu")
        assert "gpu" in devices_seen[cpu_idx + 1 :], f"never upgraded back to GPU: {devices_seen}"
    finally:
        batch1_release.set()
        ocr_release.set()
        cpu_release.set()
        store.close()


async def test_vectors_generation_bumps_on_prune_and_clock_stays_monotonic_across_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Should 6 & 7: prune bumps generation; clock step-back across reopen stays > cursor."""
    import time

    db_path = tmp_path / "index.db"
    root = tmp_path / "imgs"
    root.mkdir()
    img1 = root / "one.png"
    img2 = root / "two.png"
    _write_png(img1, (200, 10, 10), size=(16, 16))
    _write_png(img2, (10, 200, 10), size=(16, 16))

    backend = StubImageBackend(dim=16, simulate_gpu=False)
    store1 = MediaIndexStore(db_path)
    gpu1 = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: False,
        supports_gpu=False,
    )
    indexer1 = MediaIndexer(store=store1, backend=backend, gpu=gpu1)
    await indexer1.index_folders([str(root)], batch_size=2)
    v1 = indexer1.vectors(roots=[str(root)])
    gen1 = int(v1["generation"])
    cursor1 = float(v1["cursor"])
    store1.close()

    # Delete img2, step wall clock backward by 1 hour, reopen store, add img3, re-index.
    img2.unlink()
    img3 = root / "three.png"
    _write_png(img3, (10, 10, 200), size=(16, 16))
    monkeypatch.setattr(time, "time", lambda: cursor1 - 3600.0)

    store2 = MediaIndexStore(db_path)
    gpu2 = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: False,
        supports_gpu=False,
    )
    indexer2 = MediaIndexer(store=store2, backend=backend, gpu=gpu2)
    try:
        res2 = await indexer2.index_folders([str(root)], batch_size=2)
        assert res2["pruned"] == 1
        assert res2["indexed"] == 1
        v_delta = indexer2.vectors(roots=[str(root)], since=cursor1)
        assert int(v_delta["generation"]) > gen1
        assert float(v_delta["cursor"]) > cursor1
        assert list(v_delta["vectors"].keys()) == [str(img3.resolve())]
    finally:
        store2.close()


async def test_indexer_unloads_gpu_models_when_queue_empties(tmp_path: Path) -> None:
    """When an indexing run finishes with no queued jobs, GPU models unload automatically."""
    db_path = tmp_path / "index.db"
    root = tmp_path / "imgs"
    root.mkdir()
    _write_png(root / "a.png", (10, 20, 30), size=(16, 16))
    _write_png(root / "b.png", (40, 50, 60), size=(16, 16))

    backend = StubImageBackend(dim=16, simulate_gpu=True)
    unload_calls = {"count": 0}
    orig_unload = backend.unload_gpu

    def tracked_unload() -> None:
        unload_calls["count"] += 1
        orig_unload()

    class _EnoughVram:
        def driver_vram_free_bytes(self) -> int:
            return 24 * 1024 * 1024 * 1024

    store = MediaIndexStore(db_path)
    gpu = GpuResourceManager(
        peak_vram_mib=256,
        unload_callback=tracked_unload,
        is_gpu_resident=lambda: backend.gpu_resident,
        supports_gpu=True,
        vram_probe=_EnoughVram(),
        idle_unload_s=0.2,
        post_index_unload_s=0.03,
    )
    indexer = MediaIndexer(store=store, backend=backend, gpu=gpu)
    try:
        res = await indexer.index_folders([str(root)], batch_size=2, device="gpu")
        assert res["indexed"] == 2
        assert backend.gpu_resident is True
        await asyncio.sleep(0.08)
        assert backend.gpu_resident is False
        assert unload_calls["count"] == 1
    finally:
        gpu.cancel_idle_unload()
        store.close()


async def test_video_prefetch_crosses_window_boundary_even_when_active_video_exceeds_byte_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Large active video must not stall CPU prefetch of upcoming videos across windows."""
    import hashlib
    import threading
    from typing import Any

    import numpy as np

    import media_index.indexer as idx_mod

    db_path = tmp_path / "index.db"
    root = tmp_path / "vids"
    root.mkdir()
    payload = b"fake-mp4-data"
    real_digest = hashlib.sha256(payload).hexdigest()
    vids = [root / f"clip_{i}.mp4" for i in range(4)]
    for v in vids:
        v.write_bytes(payload)

    started_decode: list[str] = []
    decode_lock = threading.Lock()
    gpu_entered_first = threading.Event()
    allow_first_gpu_finish = threading.Event()
    saw_ahead_during_first_gpu = {"ok": False}

    def fake_prepare_video_item_cpu(file_path: Path, **_kwargs: Any) -> idx_mod._PreparedVideoMedia:
        with decode_lock:
            started_decode.append(file_path.name)
            if gpu_entered_first.is_set() and len(started_decode) >= 3:
                saw_ahead_during_first_gpu["ok"] = True
        st = file_path.stat()
        return idx_mod._PreparedVideoMedia(
            digest=real_digest,
            size=st.st_size,
            mtime_ns=st.st_mtime_ns,
            stat_sig=None,
            unchanged_during_decode=True,
            segments=[],
            prepared_segments=[],
            audio_samples=np.zeros(0, dtype=np.float32),
            sample_rate=16000,
            # Exceed byte cap on every single video to verify active video + min lookahead overlap.
            nbytes=idx_mod._MAX_VIDEO_PREFETCH_BYTES + 1024,
        )

    monkeypatch.setattr(idx_mod, "_prepare_video_item_cpu", fake_prepare_video_item_cpu)

    backend = StubImageBackend(dim=16, simulate_gpu=False)
    store = MediaIndexStore(db_path)
    gpu = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: False,
        supports_gpu=False,
    )
    indexer = MediaIndexer(store=store, backend=backend, gpu=gpu)

    orig_build = indexer._build_non_image_units

    async def tracked_build(**kwargs: Any) -> Any:
        if kwargs["path"].name == "clip_0.mp4":
            gpu_entered_first.set()
            # Give background CPU prefetch threads a moment to decode clip_1 and clip_2
            # across the batch_size=2 window boundary while clip_0 is encoding.
            for _ in range(40):
                with decode_lock:
                    if len(started_decode) >= 3:
                        saw_ahead_during_first_gpu["ok"] = True
                        break
                await asyncio.sleep(0.01)
            allow_first_gpu_finish.set()
        return await orig_build(**kwargs)

    monkeypatch.setattr(indexer, "_build_non_image_units", tracked_build)
    try:
        # batch_size=2 puts clip_0 & clip_1 in window 1 and clip_2 & clip_3 in window 2.
        res = await indexer.index_folders([str(root)], batch_size=2, device="cpu")
        assert res["indexed"] == 4
        assert saw_ahead_during_first_gpu["ok"], f"only decoded {started_decode} during clip_0"
    finally:
        allow_first_gpu_finish.set()
        store.close()
