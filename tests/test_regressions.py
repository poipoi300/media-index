"""Targeted regression tests for R1, R3, R10, R11, R12, R15, R16, R19, R20."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import tempfile
import threading
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from media_index.backend import StubImageBackend, open_directory_fd, read_regular_file_bytes
from media_index.client import AsyncMediaIndexClient, MediaIndexClientError
from media_index.gpu_manager import GpuResourceManager
from media_index.indexer import MediaIndexer
from media_index.protocol import DeviceUsed, PoolMode, ProtocolError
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
