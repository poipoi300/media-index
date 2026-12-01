"""End-to-end socket protocol, image indexer, and ephemeral embed_images tests."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from media_index.backend import StubImageBackend
from media_index.client import AsyncMediaIndexClient, MediaIndexClient, MediaIndexClientError
from media_index.gpu_manager import GpuResourceManager
from media_index.indexer import MediaIndexer
from media_index.protocol import PROTOCOL_VERSION, DeviceUsed, PoolMode
from media_index.server import MediaIndexServer
from media_index.store import MediaIndexStore


class CountingStubBackend(StubImageBackend):
    """Wraps StubImageBackend to count encode_image_bytes invocations."""

    def __init__(self, *, simulate_gpu: bool = True) -> None:
        super().__init__(
            dim=32,
            model_id="stub-count-v1",
            peak_vram_mib=256,
            simulate_gpu=simulate_gpu,
        )
        self.encode_image_calls = 0

    def encode_image_bytes(
        self,
        items: Sequence[tuple[str, bytes]],
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "cpu",
    ) -> tuple[dict[str, np.ndarray], dict[str, str]]:
        self.encode_image_calls += len(items)
        return super().encode_image_bytes(items, pool=pool, device=device)


class StaticVramProbe:
    def __init__(self, free_mib: int) -> None:
        self.free_mib = free_mib

    def driver_vram_free_bytes(self) -> int:
        return self.free_mib * 1024 * 1024


def _write_solid_png(
    path: Path, rgb: tuple[int, int, int], size: tuple[int, int] = (16, 16)
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=rgb).save(path)


async def test_socket_protocol_indexing_and_ephemeral_embed(tmp_path: Path) -> None:
    root = tmp_path / "photos_100%"
    outside = tmp_path / "photosX100%"
    _write_solid_png(root / "red_sunset.png", (240, 30, 30))
    _write_solid_png(root / "blue_ocean.png", (20, 40, 235))
    _write_solid_png(root / "green_forest.png", (25, 220, 40))
    _write_solid_png(outside / "decoy.png", (120, 120, 120))
    # Symlink escaping root must be ignored.
    (root / "escape.png").symlink_to(outside / "decoy.png")
    # Hidden, cache, and sensitive files must be skipped.
    _write_solid_png(root / ".hidden" / "nope.png", (100, 100, 100))
    _write_solid_png(root / "__pycache__" / "nope2.png", (100, 100, 100))
    _write_solid_png(root / "my_secret.png", (100, 100, 100))
    (root / ".env").write_text("API_KEY=123", encoding="utf-8")

    adhoc_dir = tmp_path / "comfy_cache"
    adhoc_a = adhoc_dir / "gen_001.png"
    adhoc_copy = adhoc_dir / "completely_different_name.png"
    _write_solid_png(adhoc_a, (235, 35, 35))
    adhoc_copy.write_bytes(adhoc_a.read_bytes())

    store = MediaIndexStore(tmp_path / "index.db")
    backend = CountingStubBackend(simulate_gpu=True)
    gpu = GpuResourceManager(
        peak_vram_mib=backend.peak_vram_mib,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: backend.gpu_resident,
        supports_gpu=backend.supports_gpu,
        vram_probe=StaticVramProbe(free_mib=16000),
    )
    indexer = MediaIndexer(store=store, backend=backend, gpu=gpu)
    sock_base = os.environ.get("XDG_RUNTIME_DIR") or "/tmp"
    with tempfile.TemporaryDirectory(dir=sock_base, prefix="mi-") as sock_dir:
        sock_path = Path(sock_dir) / "s.sock"
        server = MediaIndexServer(indexer, sock_path)
        await server.start()
        try:
            await _exercise_socket(
                sock_path, root, outside, adhoc_dir, adhoc_a, adhoc_copy, backend
            )
        finally:
            await server.stop()
            store.close()


async def _exercise_socket(
    sock_path: Path,
    root: Path,
    outside: Path,
    adhoc_dir: Path,
    adhoc_a: Path,
    adhoc_copy: Path,
    backend: CountingStubBackend,
) -> None:
    aclient = AsyncMediaIndexClient(sock_path)
    sclient = MediaIndexClient(sock_path)

    # Estimate skips hidden/cache/sensitive files AND symlinks.
    est = await aclient.request({"cmd": "estimate", "roots": [str(root)]})
    assert est["protocol_version"] == PROTOCOL_VERSION
    assert est["total_files"] == 3

    # Step indexing + pause + resume actually resumes the paused job (R1).
    step1 = await aclient.request(
        {"cmd": "index_folders", "roots": [str(root)], "steps": 1, "batch_size": 2}
    )
    assert step1["indexed"] == 2
    assert step1["remaining"] == 1

    await aclient.request({"cmd": "pause"})
    paused = await aclient.request({"cmd": "index_folders", "roots": [str(root)]})
    assert paused["state"] == "paused"
    assert paused["indexed"] == 0

    resumed = await aclient.request({"cmd": "resume"})
    assert resumed["resumed"] is True
    assert resumed["indexed"] == 1
    assert resumed["remaining"] == 0

    # Index outside dir too so we verify LIKE wildcard characters (_ and %) never bleed roots (R14).
    await aclient.request({"cmd": "index_folders", "roots": [str(outside)]})
    vecs = await aclient.request({"cmd": "vectors", "roots": [str(root)], "pool": "mean"})
    assert len(vecs["vectors"]) == 3
    assert all(str(root) in p for p in vecs["vectors"])
    expected_space = vecs["layout_space_id"]

    # Incremental pass skips all 3 unchanged files.
    calls_before = backend.encode_image_calls
    inc = await aclient.request({"cmd": "index_folders", "roots": [str(root)]})
    assert inc["indexed"] == 0
    assert inc["skipped"] == 3
    assert backend.encode_image_calls == calls_before

    # Vectors are derived purely from image bytes: fresh encode of renamed copy matches cached (R4).
    fresh_copy_vec, _ = backend.encode_image_bytes(
        [(str(adhoc_copy), adhoc_copy.read_bytes())], pool="mean", device="cpu"
    )
    backend.encode_image_calls = calls_before

    emb1 = await asyncio.to_thread(
        sclient.embed_images,
        [str(adhoc_a), str(adhoc_dir / "missing.png")],
        pool="mean",
        persist=False,
    )
    assert emb1["layout_space_id"] == expected_space
    assert emb1["dim"] == backend.dim
    assert str(adhoc_a) in emb1["vectors"]
    assert str(adhoc_dir / "missing.png") in emb1["errors"]
    assert backend.encode_image_calls == calls_before + 1

    emb2 = await aclient.request(
        {"cmd": "embed_images", "paths": [str(adhoc_copy)], "pool": "mean", "persist": False}
    )
    assert backend.encode_image_calls == calls_before + 1
    assert np.allclose(emb1["vectors"][str(adhoc_a)], emb2["vectors"][str(adhoc_copy)])
    assert np.allclose(emb2["vectors"][str(adhoc_copy)], fresh_copy_vec[str(adhoc_copy)])

    # Permanent index count did not include adhoc images (3 in root + 1 in outside = 4).
    st = await aclient.request({"cmd": "status"})
    assert st["indexing"]["indexed_files"] == 4

    # persist=True on an ephemeral cache hit MUST still write permanently (R6).
    emb_persist = await aclient.request(
        {"cmd": "embed_images", "paths": [str(adhoc_a)], "pool": "mean", "persist": True}
    )
    assert backend.encode_image_calls == calls_before + 1
    assert str(adhoc_a) in emb_persist["vectors"]
    vecs_adhoc = await aclient.request({"cmd": "vectors", "roots": [str(adhoc_dir)]})
    assert str(adhoc_a.resolve()) in vecs_adhoc["vectors"]

    # score_texts & score_texts_paths include dim + layout_space_id + model_id (R2).
    stp = await aclient.request(
        {
            "cmd": "score_texts_paths",
            "paths": [str(adhoc_copy)],
            "texts": ["red", "blue"],
            "pool": "mean",
        }
    )
    assert stp["layout_space_id"] == expected_space
    assert stp["dim"] == backend.dim
    s_red, s_blue = stp["scores"][str(adhoc_copy)]
    assert 0.0 <= s_blue < s_red <= 1.0

    st_roots = await aclient.request(
        {"cmd": "score_texts", "roots": [str(root)], "texts": ["red", "blue"]}
    )
    assert st_roots["dim"] == backend.dim
    assert len(st_roots["scores"]) == 3

    # Cross-pool invalidation: modifying a file invalidates older vectors in other pools (R3).
    await aclient.request({"cmd": "index_folders", "roots": [str(root)], "pool": "max"})
    max_before = await aclient.request({"cmd": "vectors", "roots": [str(root)], "pool": "max"})
    red_key = str((root / "red_sunset.png").resolve())
    old_max_vec = max_before["vectors"][red_key]

    _write_solid_png(root / "red_sunset.png", (15, 25, 240), size=(24, 24))
    next_ns = (root / "red_sunset.png").stat().st_mtime_ns + 1_000_000_000
    os.utime(root / "red_sunset.png", ns=(next_ns, next_ns))
    await aclient.request({"cmd": "index_folders", "roots": [str(root)], "pool": "mean"})
    max_rescan = await aclient.request(
        {"cmd": "index_folders", "roots": [str(root)], "pool": "max"}
    )
    assert max_rescan["indexed"] == 1
    max_after = await aclient.request({"cmd": "vectors", "roots": [str(root)], "pool": "max"})
    assert not np.allclose(old_max_vec, max_after["vectors"][red_key])

    # Missing/unreadable root does NOT prune existing records (R13).
    missing_root = str(root / "does_not_exist")
    await aclient.request({"cmd": "index_folders", "roots": [missing_root]})
    vecs_still_there = await aclient.request({"cmd": "vectors", "roots": [str(root)]})
    assert len(vecs_still_there["vectors"]) == 3

    # Exact filename ranks #1 even with limit=1 and prefix siblings (R15).
    _write_solid_png(root / "blue_ocean_01.png", (20, 40, 235))
    _write_solid_png(root / "blue_ocean_02.png", (20, 40, 235))
    await aclient.request({"cmd": "index_folders", "roots": [str(root)]})
    srch = await aclient.request(
        {"cmd": "search", "query": "blue_ocean", "roots": [str(root)], "limit": 1}
    )
    assert srch["hits"][0]["path"].endswith("blue_ocean.png")
    assert srch["hits"][0]["score"] == 1.0

    # Strict validation rejects non-bool active_job and NaN timings (R16).
    with pytest.raises(MediaIndexClientError) as err_bool:
        await aclient.request({"cmd": "gpu_evict_if_idle", "client": "x", "active_job": "false"})
    assert err_bool.value.code == "invalid_request"

    with pytest.raises(MediaIndexClientError) as err_cmd:
        await aclient.request({"cmd": "nonexistent_cmd"})
    assert err_cmd.value.code == "unknown_command"


async def test_socket_safety_and_shutdown_with_idle_client(tmp_path: Path) -> None:
    store = MediaIndexStore(tmp_path / "index.db")
    backend = CountingStubBackend(simulate_gpu=False)
    gpu = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: False,
        supports_gpu=False,
    )
    indexer = MediaIndexer(store=store, backend=backend, gpu=gpu)

    # Refuses to overwrite a regular file at --socket (R10).
    regular_file = tmp_path / "not_a_socket.txt"
    regular_file.write_text("important", encoding="utf-8")
    with pytest.raises(RuntimeError, match="non-socket"):
        await MediaIndexServer(indexer, regular_file).start()
    assert regular_file.read_text(encoding="utf-8") == "important"

    # Rejects live daemon socket AND shuts down cleanly with idle persistent client (R10/R11).
    sock_base = os.environ.get("XDG_RUNTIME_DIR") or "/tmp"
    with tempfile.TemporaryDirectory(dir=sock_base, prefix="mi-") as sock_dir:
        sock_path = Path(sock_dir) / "s.sock"
        server = MediaIndexServer(indexer, sock_path)
        await server.start()
        try:
            with pytest.raises(RuntimeError, match="already listening"):
                await MediaIndexServer(indexer, sock_path).start()

            # Open an idle persistent client and ensure stop() finishes promptly without hanging.
            reader, writer = await asyncio.open_unix_connection(str(sock_path))
            writer.write((json.dumps({"cmd": "status"}) + "\n").encode("utf-8"))
            await writer.drain()
            line = await reader.readline()
            assert json.loads(line)["ok"] is True

            await asyncio.wait_for(server.stop(), timeout=2.0)
            writer.close()
            await writer.wait_closed()
        finally:
            await server.stop()
            store.close()
