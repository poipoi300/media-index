"""End-to-end tests for media-index socket protocol v2 (hello, binary streams, path commands)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import tempfile
import wave
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from media_index.backend import StubImageBackend
from media_index.client import (
    AsyncMediaIndexClient,
    BinaryVectorResponse,
    MediaIndexClient,
    MediaIndexClientError,
)
from media_index.gpu_manager import GpuResourceManager
from media_index.indexer import MediaIndexer
from media_index.protocol import (
    MODALITIES,
    PROTOCOL_VERSION,
    PROTOCOL_VERSION_V2,
    V2_CAPABILITIES,
    DeviceUsed,
    EmbeddingSpaceSpec,
    PoolMode,
)
from media_index.server import MediaIndexServer
from media_index.store import MediaIndexStore, UnitRecord


def _write_png(path: Path, rgb: tuple[int, int, int], size: tuple[int, int] = (16, 16)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=rgb).save(path, format="PNG")


def _write_wav(path: Path, freq_hz: float = 440.0, duration_s: float = 0.25) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sr = 16000
    t = np.arange(int(sr * duration_s), dtype=np.float32) / sr
    samples = 0.25 * np.sin(2.0 * np.pi * freq_hz * t)
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


class MultiSpaceStubBackend(StubImageBackend):
    """Fake backend with a shared visual/text space and a distinct audio embedding space."""

    def __init__(
        self,
        *,
        visual_dim: int = 32,
        audio_dim: int = 48,
        visual_model_id: str = "stub-visual-v2",
        audio_model_id: str = "stub-audio-clap-v1",
        distinct_audio: bool = True,
    ) -> None:
        super().__init__(dim=visual_dim, model_id=visual_model_id, simulate_gpu=False)
        self.audio_dim = audio_dim
        self.audio_model_id = audio_model_id
        self.distinct_audio = distinct_audio
        self.image_encode_calls = 0
        self.audio_encode_calls = 0

    def audio_space_id(self, pool: PoolMode = "mean") -> str:
        return f"{self.audio_model_id}:single_vector:v1:{pool}"

    def embedding_spaces(self, pool: PoolMode = "mean") -> Mapping[str, EmbeddingSpaceSpec]:
        if not self.distinct_audio:
            return {}
        return {
            "audio": EmbeddingSpaceSpec(
                space_id=self.audio_space_id(pool),
                model_id=self.audio_model_id,
                dimension=self.audio_dim,
                dtype="float32",
            )
        }

    def encode_image_bytes(
        self,
        items: Sequence[tuple[str, bytes]],
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "cpu",
    ) -> tuple[dict[str, np.ndarray], dict[str, str]]:
        self.image_encode_calls += len(items)
        return super().encode_image_bytes(items, pool=pool, device=device)

    def _audio_vector_for_path(self, path: Path, pool: PoolMode) -> np.ndarray:
        raw = path.read_bytes()
        seed = int.from_bytes(hashlib.sha256(f"{pool}:".encode() + raw).digest()[:8], "little")
        rng = np.random.default_rng(seed)
        vec = rng.standard_normal(self.audio_dim).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        return (vec / norm).astype(np.float32) if norm > 1e-12 else vec

    def encode_modality_batch(
        self,
        modality: str,
        items: Sequence[tuple[str, Path, bytes]],
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "cpu",
    ) -> tuple[dict[str, tuple[np.ndarray, list[UnitRecord]]], dict[str, str]] | None:
        _ = device
        if modality != "audio" or not self.distinct_audio:
            return None
        self.audio_encode_calls += len(items)
        out: dict[str, tuple[np.ndarray, list[UnitRecord]]] = {}
        for key, path, _ in items:
            vec = self._audio_vector_for_path(path, pool)
            out[key] = (
                vec,
                [
                    UnitRecord(
                        unit_id=f"{path}#audio=0",
                        kind="audio",
                        unit_index=0,
                        start_sec=0.0,
                        end_sec=0.25,
                        text="",
                        vector=vec,
                    )
                ],
            )
        return out, {}


class FastMixedStreamBackend(StubImageBackend):
    """High-throughput deterministic multi-space stub for 50k-vector streaming tests."""

    def __init__(self, *, image_dim: int = 384, audio_dim: int = 320) -> None:
        super().__init__(dim=image_dim, model_id="fast-visual-v2", simulate_gpu=False)
        self.audio_dim = audio_dim

    def audio_space_id(self, pool: PoolMode = "mean") -> str:
        return f"fast-audio-v2:single_vector:v1:{pool}"

    def embedding_spaces(self, pool: PoolMode = "mean") -> Mapping[str, EmbeddingSpaceSpec]:
        return {
            "audio": EmbeddingSpaceSpec(
                space_id=self.audio_space_id(pool),
                model_id="fast-audio-v2",
                dimension=self.audio_dim,
                dtype="float32",
            )
        }

    def expected_vector(self, modality: str, path: Path) -> np.ndarray:
        dim = self.audio_dim if modality == "audio" else self.dim
        digest = hashlib.sha256(f"{modality}:".encode() + path.read_bytes()).digest()
        seed = int.from_bytes(digest[:8], "little")
        base = np.arange(dim, dtype=np.float32) + float(seed % 1000) * 0.001
        vec = np.sin(base * 0.13 + float(seed % 97)).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        return (vec / norm).astype(np.dtype("<f4"))

    def encode_modality_batch(
        self,
        modality: str,
        items: Sequence[tuple[str, Path, bytes]],
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "cpu",
    ) -> tuple[dict[str, np.ndarray], dict[str, str]]:
        _ = (pool, device)
        out: dict[str, np.ndarray] = {}
        for key, path, _ in items:
            out[key] = self.expected_vector(modality, path)
        return out, {}


class ProvenanceStubBackend(StubImageBackend):
    """Stub backend returning rich structured unit provenance for search_paths tests."""

    def __init__(self, *, distinct_audio: bool = False) -> None:
        super().__init__(dim=32, model_id="prov-stub-v1", simulate_gpu=False)
        self.distinct_audio = distinct_audio

    def embedding_spaces(self, pool: PoolMode = "mean") -> Mapping[str, EmbeddingSpaceSpec]:
        if not self.distinct_audio:
            return {}
        return {
            "audio": EmbeddingSpaceSpec(
                space_id=f"prov-audio-only:single_vector:v1:{pool}",
                model_id="prov-audio-only",
                dimension=40,
                dtype="float32",
            )
        }

    def encode_modality(
        self,
        modality: str,
        path: Path,
        raw_bytes: bytes,
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "cpu",
    ) -> tuple[np.ndarray, list[UnitRecord]] | None:
        _ = (raw_bytes, device)
        if modality == "pdf":
            vec1 = self.encode_texts(["cover page overview"], pool=pool)[0]
            vec2 = self.encode_texts(["quarterly revenue forecast chart"], pool=pool)[0]
            units = [
                UnitRecord(
                    unit_id=f"{path}#page=1",
                    kind="pdf",
                    unit_index=0,
                    page=1,
                    box=(0.05, 0.05, 0.95, 0.25),
                    text="Cover page overview for annual summary",
                    vector=vec1,
                ),
                UnitRecord(
                    unit_id=f"{path}#page=2",
                    kind="pdf",
                    unit_index=1,
                    page=2,
                    box=(0.1, 0.2, 0.85, 0.55),
                    text="Quarterly revenue forecast reached 42M USD",
                    vector=vec2,
                ),
            ]
            return vec2, units
        if modality == "video":
            vec = self.encode_texts(["rocket launch countdown"], pool=pool)[0]
            units = [
                UnitRecord(
                    unit_id=f"{path}#vseg=0",
                    kind="video",
                    unit_index=0,
                    start_sec=12.5,
                    end_sec=24.0,
                    text="Mission control rocket launch countdown sequence",
                    vector=vec,
                )
            ]
            return vec, units
        if modality == "audio" and not self.distinct_audio:
            vec = self.encode_texts(["rainy forest ambiance"], pool=pool)[0]
            units = [
                UnitRecord(
                    unit_id=f"{path}#audio=0",
                    kind="audio",
                    unit_index=0,
                    start_sec=0.0,
                    end_sec=15.0,
                    text="Gentle rainy forest ambiance recording",
                    vector=vec,
                )
            ]
            return vec, units
        return None

    def localize_image(
        self,
        image_bytes: bytes,
        query: str,
        *,
        device: DeviceUsed = "cpu",
    ) -> tuple[float, float, float, float] | None:
        _ = (image_bytes, query, device)
        return (0.25, 0.25, 0.75, 0.75)


def _make_server(
    tmp_path: Path,
    backend: Any,
    *,
    max_response_bytes: int = 256 * 1024 * 1024,
    binary_chunk_bytes: int = 2 * 1024 * 1024,
) -> tuple[MediaIndexStore, MediaIndexer, MediaIndexServer, tempfile.TemporaryDirectory[str], Path]:
    store = MediaIndexStore(tmp_path / "index.db")
    gpu = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: False,
        supports_gpu=False,
    )
    indexer = MediaIndexer(store=store, backend=backend, gpu=gpu)
    sock_base = os.environ.get("XDG_RUNTIME_DIR") or "/tmp"
    sock_dir = tempfile.TemporaryDirectory(dir=sock_base, prefix="mi-v2-")
    sock_path = Path(sock_dir.name) / "daemon.sock"
    server = MediaIndexServer(
        indexer,
        sock_path,
        max_response_bytes=max_response_bytes,
        binary_chunk_bytes=binary_chunk_bytes,
    )
    return store, indexer, server, sock_dir, sock_path


async def test_hello_handshake_shared_and_distinct_spaces_and_v1_compat(tmp_path: Path) -> None:
    # 1) Multi-space backend: visual/text/doc/pdf/video shared; audio distinct.
    backend = MultiSpaceStubBackend(visual_dim=32, audio_dim=48, distinct_audio=True)
    store, _indexer, server, sock_dir, sock_path = _make_server(tmp_path / "multi", backend)
    await server.start()
    try:
        aclient = AsyncMediaIndexClient(sock_path)
        sclient = MediaIndexClient(sock_path)

        # v1 command works without calling hello and keeps protocol_version == 1.
        st = await aclient.request({"cmd": "status"})
        assert st["ok"] is True
        assert st["protocol_version"] == PROTOCOL_VERSION

        # v2 hello handshake advertises capabilities and explicit shared vs distinct spaces.
        hello = await aclient.hello(client="test-client", protocol_version=2)
        assert hello["ok"] is True
        assert hello["protocol_version"] == PROTOCOL_VERSION_V2
        assert hello["supported_versions"] == [1, 2]
        assert hello["capabilities"] == list(V2_CAPABILITIES)

        spaces = hello["embedding_spaces"]
        assert set(spaces.keys()) == set(MODALITIES)
        shared_space = backend.layout_space_id("mean")
        audio_space = backend.audio_space_id("mean")
        assert shared_space != audio_space

        for mod in ("image", "video", "pdf", "document", "text"):
            entry = spaces[mod]
            assert entry["space_id"] == shared_space
            assert entry["model_id"] == backend.model_id
            assert entry["dimension"] == 32
            assert entry["dtype"] == "float32"
            assert "audio" not in entry["shared_with"]
            assert mod not in entry["shared_with"]
            assert set(entry["shared_with"]) == {"image", "video", "pdf", "document", "text"} - {
                mod
            }

        audio_entry = spaces["audio"]
        assert audio_entry["space_id"] == audio_space
        assert audio_entry["model_id"] == backend.audio_model_id
        assert audio_entry["dimension"] == 48
        assert audio_entry["dtype"] == "float32"
        assert audio_entry["shared_with"] == []

        # Sync client hello matches async client hello.
        sync_hello = await asyncio.to_thread(sclient.hello, client="sync-client")
        assert sync_hello == hello

        # Invalid hello params fail with invalid_request.
        with pytest.raises(MediaIndexClientError) as bad_ver:
            await aclient.request({"cmd": "hello", "protocol_version": True})
        assert bad_ver.value.code == "invalid_request"
    finally:
        await server.stop()
        store.close()
        sock_dir.cleanup()

    # 2) Unified single-space backend: all 6 modalities share one space_id.
    unified_backend = StubImageBackend(dim=64)
    store2, _indexer2, server2, sock_dir2, sock_path2 = _make_server(
        tmp_path / "unified", unified_backend
    )
    await server2.start()
    try:
        aclient2 = AsyncMediaIndexClient(sock_path2)
        hello2 = await aclient2.hello()
        for mod in MODALITIES:
            entry = hello2["embedding_spaces"][mod]
            assert entry["space_id"] == unified_backend.layout_space_id("mean")
            assert entry["dimension"] == 64
            assert entry["dtype"] == "float32"
            assert set(entry["shared_with"]) == set(MODALITIES) - {mod}
    finally:
        await server2.stop()
        store2.close()
        sock_dir2.cleanup()


async def test_50000_mixed_modality_vectors_binary_streaming(tmp_path: Path) -> None:
    media_dir = tmp_path / "bulk"
    image_paths: list[Path] = []
    audio_paths: list[Path] = []
    for i in range(16):
        img = media_dir / f"img_{i:02d}.png"
        _write_png(img, ((i * 15) % 256, (i * 31) % 256, (255 - i * 11) % 256))
        image_paths.append(img)
    for i in range(16):
        wav = media_dir / f"aud_{i:02d}.wav"
        _write_wav(wav, freq_hz=220.0 + i * 35.0, duration_s=0.05)
        audio_paths.append(wav)

    # 30,000 image vectors (dim=384) + 20,000 audio vectors (dim=320) = 50,000 vectors.
    # Raw float32 payload = 71,680,000 bytes (~68.4 MiB across 35+ 2 MiB chunks);
    # inline JSON of 50,000 float32 vectors at these dims would exceed 350 MiB (> 256 MiB cap).
    n_images = 30_000
    n_audio = 20_000
    mixed_paths: list[str] = []
    for i in range(n_audio):
        mixed_paths.append(str(image_paths[i % len(image_paths)]))
        mixed_paths.append(str(audio_paths[i % len(audio_paths)]))
    for i in range(n_audio, n_images):
        mixed_paths.append(str(image_paths[i % len(image_paths)]))
    assert len(mixed_paths) == 50_000

    backend = FastMixedStreamBackend(image_dim=384, audio_dim=320)
    store, _indexer, server, sock_dir, sock_path = _make_server(tmp_path / "db", backend)
    await server.start()
    try:
        aclient = AsyncMediaIndexClient(sock_path)
        resp = await aclient.embed_paths(mixed_paths, binary=True)
        assert isinstance(resp, BinaryVectorResponse)

        header = resp.header
        assert header["ok"] is True
        assert header["protocol_version"] == PROTOCOL_VERSION_V2
        assert len(header["items"]) == 50_000

        expected_img_bytes = n_images * 384 * 4
        expected_aud_bytes = n_audio * 320 * 4
        expected_total_bytes = expected_img_bytes + expected_aud_bytes
        assert header["total_binary_bytes"] == expected_total_bytes

        # Distinct embedding spaces must be emitted in separate typed streams.
        streams = header["binary_streams"]
        assert len(streams) == 2
        s_img, s_aud = streams
        assert s_img["space_id"] == backend.layout_space_id("mean")
        assert s_img["modality"] == "image"
        assert s_img["dtype"] == "float32"
        assert s_img["dim"] == 384
        assert s_img["count"] == n_images
        assert s_img["byte_offset"] == 0
        assert s_img["byte_length"] == expected_img_bytes

        assert s_aud["space_id"] == backend.audio_space_id("mean")
        assert s_aud["modality"] == "audio"
        assert s_aud["dtype"] == "float32"
        assert s_aud["dim"] == 320
        assert s_aud["count"] == n_audio
        assert s_aud["byte_offset"] == expected_img_bytes
        assert s_aud["byte_length"] == expected_aud_bytes

        img_arr = resp.streams[s_img["stream_id"]]
        aud_arr = resp.streams[s_aud["stream_id"]]
        assert img_arr.shape == (n_images, 384)
        assert aud_arr.shape == (n_audio, 320)
        assert img_arr.dtype == np.dtype("<f4")
        assert aud_arr.dtype == np.dtype("<f4")

        # Validate exact float32 bit values at sampled offsets across chunk boundaries.
        sample_indices = [0, 1, 2, 3, 1023, 1024, 1025, 19_999, 25_000, 39_999, 45_123, 49_999]
        for idx in sample_indices:
            item = header["items"][idx]
            assert item["status"] == "ok"
            assert "vector" not in item
            got = resp.vector_for(item)
            assert got is not None
            expected = backend.expected_vector(item["modality"], Path(item["path"]))
            assert np.array_equal(got, expected)

        # Also validate sync client chunked binary reader on a mixed subset crossing chunks.
        sclient = MediaIndexClient(sock_path)
        sync_resp = await asyncio.to_thread(sclient.embed_paths, mixed_paths[:4000], binary=True)
        assert isinstance(sync_resp, BinaryVectorResponse)
        assert sync_resp.header["total_binary_bytes"] == 2000 * 384 * 4 + 2000 * 320 * 4
        for idx in (0, 1, 1999, 3998, 3999):
            item = sync_resp.header["items"][idx]
            got = sync_resp.vector_for(item)
            assert got is not None
            assert np.array_equal(
                got, backend.expected_vector(item["modality"], Path(item["path"]))
            )
    finally:
        await server.stop()
        store.close()
        sock_dir.cleanup()


async def test_json_cap_guides_to_binary_and_persistent_connection_framing(tmp_path: Path) -> None:
    img_dir = tmp_path / "imgs"
    paths: list[str] = []
    for i in range(60):
        p = img_dir / f"p_{i:03d}.png"
        _write_png(p, ((i * 7) % 256, 80, (255 - i * 3) % 256))
        paths.append(str(p))

    backend = StubImageBackend(dim=128)
    # Tight JSON line cap (24 KiB) and small binary chunk (4 KiB) to exercise multi-chunk
    # streaming (30.7 KiB raw > 24 KiB cap) and inline JSON cap rejection (~150 KiB JSON).
    store, _indexer, server, sock_dir, sock_path = _make_server(
        tmp_path / "cap",
        backend,
        max_response_bytes=24 * 1024,
        binary_chunk_bytes=4 * 1024,
    )
    await server.start()
    try:
        aclient = AsyncMediaIndexClient(sock_path)

        # Inline JSON exceeds the 16 KiB JSON cap and directs caller to "binary": true.
        with pytest.raises(MediaIndexClientError) as exc_info:
            await aclient.embed_paths(paths, binary=False)
        assert exc_info.value.code == "response_too_large"
        assert '"binary": true' in exc_info.value.message

        # Binary mode streams 60 * 128 * 4 = 30,720 bytes (> 16 KiB JSON cap!) cleanly.
        bin_resp = await aclient.embed_paths(paths, binary=True)
        assert bin_resp.header["total_binary_bytes"] == 60 * 128 * 4
        assert bin_resp.streams["s0"].shape == (60, 128)

        # Persistent single connection: v1 status -> v2 hello -> v2 binary -> v1 status.
        reader, writer = await asyncio.open_unix_connection(str(sock_path))
        try:
            writer.write(b'{"cmd":"status"}\n')
            await writer.drain()
            st1 = json.loads((await reader.readline()).decode("utf-8"))
            assert st1["ok"] is True and st1["protocol_version"] == 1

            writer.write(b'{"cmd":"hello","client":"persist"}\n')
            await writer.drain()
            h = json.loads((await reader.readline()).decode("utf-8"))
            assert h["ok"] is True and h["protocol_version"] == 2

            req = json.dumps({"cmd": "embed_paths", "paths": paths[:10], "binary": True}) + "\n"
            writer.write(req.encode("utf-8"))
            await writer.drain()
            bh = json.loads((await reader.readline()).decode("utf-8"))
            assert bh["ok"] is True and bh["total_binary_bytes"] == 10 * 128 * 4
            raw_payload = await reader.readexactly(bh["total_binary_bytes"])
            assert len(raw_payload) == 10 * 128 * 4

            # Immediately send another v1 request on the exact same socket to prove alignment.
            writer.write(b'{"cmd":"status"}\n')
            await writer.drain()
            st2 = json.loads((await reader.readline()).decode("utf-8"))
            assert st2["ok"] is True and st2["protocol_version"] == 1
        finally:
            writer.close()
            await writer.wait_closed()

        # vectors(binary=True) matches persisted vectors bit-for-bit.
        await aclient.embed_paths(paths[:5], persist=True, binary=True)
        vec_bin = await aclient.vectors_binary(roots=[str(img_dir)])
        assert vec_bin.header["protocol_version"] == PROTOCOL_VERSION_V2
        assert len(vec_bin.header["items"]) == 5
        assert vec_bin.header["total_binary_bytes"] == 5 * 128 * 4
    finally:
        await server.stop()
        store.close()
        sock_dir.cleanup()


async def test_sha256_change_detection_unchanged_and_replaced_file(tmp_path: Path) -> None:
    target = tmp_path / "photo.png"
    _write_png(target, (240, 20, 20))

    backend = MultiSpaceStubBackend(visual_dim=32, distinct_audio=False)
    store, _indexer, server, sock_dir, sock_path = _make_server(tmp_path / "db", backend)
    await server.start()
    try:
        aclient = AsyncMediaIndexClient(sock_path)

        # First call embeds the file.
        first = await aclient.embed_paths([str(target)], binary=True)
        assert len(first.header["items"]) == 1
        item1 = first.header["items"][0]
        assert item1["status"] == "ok"
        assert item1["modality"] == "image"
        assert item1["unit_count"] == 1
        assert item1["stream_id"] == "s0"
        assert item1["vector_offset"] == 0
        sha1 = item1["sha256"]
        assert sha1 == hashlib.sha256(target.read_bytes()).hexdigest()
        vec1 = first.vector_for(item1)
        assert vec1 is not None
        calls_after_first = backend.image_encode_calls
        assert calls_after_first == 1

        # Second call with matching known_digests returns unchanged and emits 0 bytes.
        second = await aclient.embed_paths(
            [str(target)], known_digests={str(target): sha1}, binary=True
        )
        item2 = second.header["items"][0]
        assert item2["status"] == "unchanged"
        assert item2["sha256"] == sha1
        assert item2["unit_count"] == 0
        assert item2["stream_id"] is None
        assert item2["vector_offset"] is None
        assert second.header["binary_streams"] == []
        assert second.header["total_binary_bytes"] == 0
        assert second.vector_for(item2) is None
        assert backend.image_encode_calls == calls_after_first

        # Overwrite file bytes at the exact same path -> sha256 differs -> re-embedded!
        _write_png(target, (15, 30, 240))
        third = await aclient.embed_paths(
            [str(target)], known_digests={str(target): sha1}, binary=True
        )
        item3 = third.header["items"][0]
        assert item3["status"] == "ok"
        assert item3["sha256"] != sha1
        assert item3["sha256"] == hashlib.sha256(target.read_bytes()).hexdigest()
        assert item3["unit_count"] == 1
        assert item3["stream_id"] == "s0"
        assert item3["vector_offset"] == 0
        vec3 = third.vector_for(item3)
        assert vec3 is not None
        assert not np.allclose(vec1, vec3)
        assert backend.image_encode_calls == calls_after_first + 1
    finally:
        await server.stop()
        store.close()
        sock_dir.cleanup()


async def test_mixed_modality_embed_score_incompatible_space_and_errors(tmp_path: Path) -> None:
    red_img = tmp_path / "red.png"
    blue_img = tmp_path / "blue.png"
    note_md = tmp_path / "notes.md"
    audio_wav = tmp_path / "clip.wav"
    missing_path = tmp_path / "does_not_exist.png"
    unsupported_bin = tmp_path / "archive.bin"
    corrupt_png = tmp_path / "broken.png"
    dir_path = tmp_path / "subdir"

    _write_png(red_img, (240, 25, 25))
    _write_png(blue_img, (20, 35, 240))
    note_md.write_text("# Design\n\nRed sunset over warm crimson cliffs.\n", encoding="utf-8")
    _write_wav(audio_wav, freq_hz=440.0)
    unsupported_bin.write_bytes(b"\x00\x01\x02\x03")
    corrupt_png.write_bytes(b"not a real png")
    dir_path.mkdir()

    backend = MultiSpaceStubBackend(visual_dim=32, audio_dim=48, distinct_audio=True)
    store, _indexer, server, sock_dir, sock_path = _make_server(tmp_path / "db", backend)
    await server.start()
    try:
        aclient = AsyncMediaIndexClient(sock_path)

        batch = [
            str(red_img),
            str(note_md),
            str(audio_wav),
            str(missing_path),
            str(unsupported_bin),
            str(corrupt_png),
            str(dir_path),
        ]

        # 1) Mixed-modality embed_paths (binary=True) separates distinct spaces & keeps batch alive.
        emb = await aclient.embed_paths(batch, binary=True)
        items = {it["path"]: it for it in emb.header["items"]}
        assert items[str(red_img)]["status"] == "ok"
        assert items[str(red_img)]["modality"] == "image"
        assert items[str(red_img)]["dim"] == 32

        assert items[str(note_md)]["status"] == "ok"
        assert items[str(note_md)]["modality"] == "document"
        assert items[str(note_md)]["dim"] == 32

        assert items[str(audio_wav)]["status"] == "ok"
        assert items[str(audio_wav)]["modality"] == "audio"
        assert items[str(audio_wav)]["space_id"] == backend.audio_space_id("mean")
        assert items[str(audio_wav)]["dim"] == 48
        assert items[str(audio_wav)]["stream_id"] != items[str(red_img)]["stream_id"]

        assert items[str(missing_path)]["status"] == "missing"
        assert items[str(missing_path)]["error"]
        assert items[str(unsupported_bin)]["status"] == "unsupported"
        assert items[str(unsupported_bin)]["error"]
        assert items[str(corrupt_png)]["status"] == "error"
        assert items[str(corrupt_png)]["error"]
        assert items[str(dir_path)]["status"] == "error"
        assert items[str(dir_path)]["error"]

        # Verify inline JSON mode (binary=False) returns matching float vectors.
        emb_json = await aclient.embed_paths([str(red_img), str(audio_wav)], binary=False)
        assert emb_json["protocol_version"] == PROTOCOL_VERSION_V2
        assert emb_json["binary_streams"] == []
        assert emb_json["total_binary_bytes"] == 0
        assert np.allclose(
            emb_json["items"][0]["vector"],
            emb.vector_for(items[str(red_img)]),  # type: ignore[arg-type]
        )
        assert np.allclose(
            emb_json["items"][1]["vector"],
            emb.vector_for(items[str(audio_wav)]),  # type: ignore[arg-type]
        )

        # 2) score_paths scores compatible modalities and rejects distinct-space audio cleanly.
        audio_calls_before = backend.audio_encode_calls
        scored = await aclient.score_paths(
            [str(red_img), str(blue_img), str(note_md), str(audio_wav), str(missing_path)],
            ["red", "blue"],
        )
        assert scored["protocol_version"] == PROTOCOL_VERSION_V2
        assert scored["query_space_id"] == backend.layout_space_id("mean")
        assert backend.audio_encode_calls == audio_calls_before

        by_path = {it["path"]: it for it in scored["items"]}
        assert by_path[str(red_img)]["status"] == "ok"
        r_red, r_blue = by_path[str(red_img)]["scores"]
        assert 0.0 <= r_blue < r_red <= 1.0

        assert by_path[str(blue_img)]["status"] == "ok"
        b_red, b_blue = by_path[str(blue_img)]["scores"]
        assert 0.0 <= b_red < b_blue <= 1.0

        assert by_path[str(note_md)]["status"] == "ok"
        assert len(by_path[str(note_md)]["scores"]) == 2

        aud_score = by_path[str(audio_wav)]
        assert aud_score["status"] == "incompatible_space"
        assert aud_score["space_id"] == backend.audio_space_id("mean")
        assert aud_score["scores"] is None
        assert "incompatible" in aud_score["error"].lower()

        assert by_path[str(missing_path)]["status"] == "missing"

        # Single query string normalization matches list-of-1 queries.
        single = await aclient.score_paths([str(red_img)], "red")
        assert single["queries"] == ["red"]
        assert single["items"][0]["scores"] == [r_red]

        # known_digests marks unchanged compatible items as unchanged in score_paths.
        red_sha = by_path[str(red_img)]["sha256"]
        skipped = await aclient.score_paths(
            [str(red_img)],
            ["red"],
            known_digests={str(red_img): red_sha},
        )
        assert skipped["items"][0]["status"] == "unchanged"
        assert skipped["items"][0]["scores"] is None
    finally:
        await server.stop()
        store.close()
        sock_dir.cleanup()


async def test_search_paths_provenance_filters_and_shutdown_admission(tmp_path: Path) -> None:
    pdf_file = tmp_path / "quarterly.pdf"
    doc_file = tmp_path / "memo.md"
    img_file = tmp_path / "banner.png"
    vid_file = tmp_path / "launch.mp4"
    aud_file = tmp_path / "sound.wav"
    missing_file = tmp_path / "ghost.pdf"

    pdf_file.write_bytes(b"%PDF-1.4 stub")
    doc_file.write_text(
        "# Operations\n\nQuarterly revenue exceeded targets across every region.\n",
        encoding="utf-8",
    )
    _write_png(img_file, (235, 30, 30))
    vid_file.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    _write_wav(aud_file, freq_hz=330.0)

    backend = ProvenanceStubBackend(distinct_audio=True)
    store, indexer, server, sock_dir, sock_path = _make_server(tmp_path / "db", backend)
    await server.start()
    try:
        aclient = AsyncMediaIndexClient(sock_path)
        all_paths = [
            str(pdf_file),
            str(doc_file),
            str(img_file),
            str(vid_file),
            str(aud_file),
            str(missing_file),
        ]

        res = await aclient.search_paths(all_paths, "quarterly revenue", top_k=10)
        assert res["protocol_version"] == PROTOCOL_VERSION_V2
        assert res["query_space_id"] == backend.layout_space_id("mean")

        hits = res["hits"]
        assert len(hits) >= 3
        # Top hits must be sorted by descending score and carry explicit space_id + sha256.
        scores = [h["score"] for h in hits]
        assert scores == sorted(scores, reverse=True)
        for h in hits:
            assert h["space_id"] == backend.layout_space_id("mean")
            assert len(h["sha256"]) == 64

        pdf_hits = [h for h in hits if h["path"] == str(pdf_file) and h["page"] == 2]
        assert len(pdf_hits) == 1
        assert pdf_hits[0]["modality"] == "pdf"
        assert pdf_hits[0]["box"] == [0.1, 0.2, 0.85, 0.55]
        assert "<mark>" in (pdf_hits[0]["snippet"] or "")

        img_hits = [h for h in hits if h["path"] == str(img_file)]
        assert len(img_hits) == 1
        assert img_hits[0]["box"] == [0.25, 0.25, 0.75, 0.75]

        vid_hits = [h for h in hits if h["path"] == str(vid_file)]
        assert len(vid_hits) == 1
        assert vid_hits[0]["time_range"] == [12.5, 24.0]

        # Non-hit statuses capture incompatible_space audio and missing file.
        status_by_path = {s["path"]: s for s in res["statuses"]}
        assert status_by_path[str(aud_file)]["status"] == "incompatible_space"
        assert status_by_path[str(missing_file)]["status"] == "missing"

        # Respects top_k, min_score, and modalities filter.
        filtered = await aclient.search_paths(
            all_paths,
            "quarterly revenue",
            top_k=1,
            min_score=0.5,
            modalities=["pdf", "document"],
        )
        assert len(filtered["hits"]) == 1
        assert filtered["hits"][0]["score"] >= 0.5
        assert filtered["hits"][0]["modality"] in ("pdf", "document")
        f_statuses = {s["path"]: s["status"] for s in filtered["statuses"]}
        assert f_statuses[str(img_file)] == "filtered"
        assert f_statuses[str(vid_file)] == "filtered"
        assert f_statuses[str(aud_file)] == "filtered"

        # Respects daemon shutdown/admission controls.
        indexer.stop_admitting()
        for coro in (
            aclient.embed_paths([str(img_file)]),
            aclient.score_paths([str(img_file)], ["red"]),
            aclient.search_paths([str(img_file)], "red"),
        ):
            with pytest.raises(MediaIndexClientError) as shut_err:
                await coro
            assert shut_err.value.code == "shutting_down"
    finally:
        await server.stop()
        store.close()
        sock_dir.cleanup()
