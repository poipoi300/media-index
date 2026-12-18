"""End-to-end tests for media-index socket protocol v2 (hello, binary streams, path commands)."""

from __future__ import annotations

import asyncio
import contextlib
import errno
import gc
import hashlib
import json
import os
import stat
import tempfile
import wave
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

import media_index.indexer as indexer_mod
from media_index.audio import extract_audio_units as real_extract_audio_units
from media_index.backend import (
    StubImageBackend,
    hash_regular_file_sha256,
    open_directory_fd,
    open_regular_file_fd,
)
from media_index.client import (
    AsyncMediaIndexClient,
    BinaryVectorResponse,
    MediaIndexClient,
    MediaIndexClientError,
    _prepare_binary_buffers,
)
from media_index.documents import (
    DocumentExtractionOptions,
    chunk_text_with_offsets,
)
from media_index.documents import (
    extract_image_ocr_unit as real_extract_image_ocr_unit,
)
from media_index.gpu_manager import GpuResourceManager
from media_index.indexer import MediaIndexer
from media_index.protocol import (
    MODALITIES,
    PROTOCOL_VERSION,
    PROTOCOL_VERSION_V2,
    V2_CAPABILITIES,
    BinaryResponse,
    DeviceUsed,
    EmbeddingSpaceSpec,
    PoolMode,
    ProtocolError,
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
    default_pool: PoolMode = "mean",
    document_options: DocumentExtractionOptions | None = None,
    store: MediaIndexStore | None = None,
) -> tuple[MediaIndexStore, MediaIndexer, MediaIndexServer, tempfile.TemporaryDirectory[str], Path]:
    use_store = store if store is not None else MediaIndexStore(tmp_path / "index.db")
    gpu = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: False,
        supports_gpu=False,
    )
    indexer = MediaIndexer(
        store=use_store,
        backend=backend,
        gpu=gpu,
        default_pool=default_pool,
        document_options=document_options,
    )
    sock_base = os.environ.get("XDG_RUNTIME_DIR") or "/tmp"
    sock_dir = tempfile.TemporaryDirectory(dir=sock_base, prefix="mi-v2-")
    sock_path = Path(sock_dir.name) / "daemon.sock"
    server = MediaIndexServer(
        indexer,
        sock_path,
        max_response_bytes=max_response_bytes,
        binary_chunk_bytes=binary_chunk_bytes,
    )
    return use_store, indexer, server, sock_dir, sock_path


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

        # vectors(binary=True) matches permanently indexed v1 vectors bit-for-bit, while
        # v2 embed_paths(persist=True) stays isolated in v2 variant tables.
        await aclient.embed_paths(paths[:5], persist=True, binary=True)
        empty_v1 = await aclient.vectors_binary(roots=[str(img_dir)])
        assert empty_v1.header["items"] == []

        await aclient.request({"cmd": "embed_images", "paths": paths[:5], "persist": True})
        vec_bin = await aclient.vectors_binary(roots=[str(img_dir)])
        assert vec_bin.header["protocol_version"] == PROTOCOL_VERSION_V2
        assert len(vec_bin.header["items"]) == 5
        assert vec_bin.header["total_binary_bytes"] == 5 * 128 * 4
        for item in vec_bin.header["items"]:
            idx = paths.index(item["path"])
            v_bin = vec_bin.vector_for(item)
            assert v_bin is not None
            assert np.array_equal(v_bin, bin_resp.streams["s0"][idx])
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


async def test_known_digests_list_aligned_with_paths(tmp_path: Path) -> None:
    # A list entry applies to the path at the same index, so 50k digests need not repeat
    # every path; null means "no digest known" and duplicates are judged one by one.
    kept = tmp_path / "kept.png"
    replaced = tmp_path / "replaced.png"
    fresh = tmp_path / "fresh.png"
    _write_png(kept, (200, 10, 10))
    _write_png(replaced, (10, 200, 10))
    _write_png(fresh, (10, 10, 200))
    kept_sha = hashlib.sha256(kept.read_bytes()).hexdigest()
    old_replaced_sha = hashlib.sha256(replaced.read_bytes()).hexdigest()
    _write_png(replaced, (10, 120, 10))

    backend = MultiSpaceStubBackend(visual_dim=32, distinct_audio=False)
    store, _indexer, server, sock_dir, sock_path = _make_server(tmp_path / "db", backend)
    await server.start()
    try:
        aclient = AsyncMediaIndexClient(sock_path)
        paths = [str(kept), str(replaced), str(fresh), str(kept)]
        digests = [kept_sha, old_replaced_sha, None, "0" * 64]
        resp = await aclient.embed_paths(paths, known_digests=digests, binary=True)
        assert [i["status"] for i in resp.header["items"]] == ["unchanged", "ok", "ok", "ok"]
        assert resp.header["items"][1]["sha256"] != old_replaced_sha
        assert resp.header["total_binary_bytes"] == 3 * 32 * 4

        sclient = MediaIndexClient(sock_path)
        sync_resp = await asyncio.to_thread(
            sclient.embed_paths, paths, known_digests=tuple(digests), binary=False
        )
        assert [i["status"] for i in sync_resp["items"]] == ["unchanged", "ok", "ok", "ok"]

        scored = await aclient.score_paths(paths, ["red"], known_digests=digests)
        assert [i["status"] for i in scored["items"]] == ["unchanged", "ok", "ok", "ok"]

        for bad in ([kept_sha], [kept_sha, None, None, None, None], [kept_sha, 7, None, None]):
            with pytest.raises(MediaIndexClientError) as exc_info:
                await aclient.request({"cmd": "embed_paths", "paths": paths, "known_digests": bad})
            assert exc_info.value.code == "invalid_request"

        for bad_type in (kept_sha, {kept_sha}, memoryview(b"abc")):
            with pytest.raises(TypeError, match="known_digests"):
                await aclient.embed_paths([str(kept)], known_digests=bad_type)  # type: ignore[arg-type]
    finally:
        await server.stop()
        store.close()
        sock_dir.cleanup()


async def test_oversized_request_reports_frame_too_large_not_broken_pipe(tmp_path: Path) -> None:
    # The daemon answers an over-cap request line with frame_too_large and hangs up while the
    # client is still sending, which reaches the caller as a broken pipe or a reset. Clients
    # refuse such a request themselves with the same code and a hint.
    from media_index.server import MAX_REQUEST_BYTES

    backend = StubImageBackend(dim=16)
    store, _indexer, server, sock_dir, sock_path = _make_server(tmp_path / "db", backend)
    await server.start()
    try:
        long_paths = ["/" + "p" * 200] * 100_000  # ~20 MB of JSON, past the 16 MiB cap
        sclient = MediaIndexClient(sock_path)
        with pytest.raises(MediaIndexClientError) as sync_inline_exc:
            await asyncio.to_thread(lambda: sclient.embed_paths(long_paths, binary=False))
        assert sync_inline_exc.value.code == "frame_too_large"
        assert "Split large" in sync_inline_exc.value.message

        with pytest.raises(MediaIndexClientError) as sync_map_exc:
            await asyncio.to_thread(
                lambda: sclient.embed_paths(
                    long_paths[:40_000],
                    known_digests={f"/{'p' * 200}/{i}": "0" * 64 for i in range(40_000)},
                    binary=True,
                )
            )
        assert sync_map_exc.value.code == "frame_too_large"
        assert "known_digests as a list" in sync_map_exc.value.message

        aclient = AsyncMediaIndexClient(sock_path)
        with pytest.raises(MediaIndexClientError) as async_inline_exc:
            await aclient.embed_paths(long_paths, binary=False)
        assert async_inline_exc.value.code == "frame_too_large"

        with pytest.raises(MediaIndexClientError) as async_bin_exc:
            await aclient.embed_paths(long_paths, binary=True)
        assert async_bin_exc.value.code == "frame_too_large"

        # Exercise the daemon's own MAX_REQUEST_BYTES wire boundary directly over the socket:
        # exact MAX_REQUEST_BYTES line is accepted; MAX_REQUEST_BYTES + 1 returns frame_too_large.
        prefix = b'{"cmd":"status","pad":"'
        suffix = b'"}\n'
        exact_pad = MAX_REQUEST_BYTES - len(prefix) - len(suffix)
        reader, writer = await asyncio.open_unix_connection(str(sock_path))
        try:
            writer.write(prefix + b"x" * exact_pad + suffix)
            await writer.drain()
            exact_reply = json.loads(await reader.readline())
            assert exact_reply["ok"] is True
        finally:
            writer.close()
            await writer.wait_closed()

        reader, writer = await asyncio.open_unix_connection(str(sock_path))
        try:
            writer.write(prefix + b"x" * (exact_pad + 1) + suffix)
            with contextlib.suppress(ConnectionError):
                await writer.drain()
            over_reply = json.loads(await reader.readline())
            assert over_reply["ok"] is False
            assert over_reply["error"]["code"] == "frame_too_large"
        finally:
            writer.close()
            with contextlib.suppress(ConnectionError):
                await writer.wait_closed()

        # The daemon keeps serving afterwards.
        assert (await aclient.request({"cmd": "status"}))["ok"] is True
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


async def test_r1_stop_returns_promptly_when_peer_stalls_mid_binary_stream(
    tmp_path: Path,
) -> None:
    """R1: a peer holding a large binary response unread cannot block server.stop()."""
    img = tmp_path / "sample.png"
    _write_png(img, (120, 40, 200))
    # 2000 * 1024 * 4 = 8 MiB payload across small 4 KiB chunks exceeds Unix socket buffers.
    backend = FastMixedStreamBackend(image_dim=1024, audio_dim=32)
    store, _indexer, server, sock_dir, sock_path = _make_server(
        tmp_path / "db",
        backend,
        binary_chunk_bytes=4096,
    )
    await server.start()
    reader, writer = await asyncio.open_unix_connection(str(sock_path))
    try:
        req = json.dumps({"cmd": "embed_paths", "paths": [str(img)] * 2000, "binary": True}) + "\n"
        writer.write(req.encode("utf-8"))
        await writer.drain()
        # Let the server fill the kernel socket buffer and block inside writer.drain().
        await asyncio.sleep(0.15)
        await asyncio.wait_for(server.stop(), timeout=2.0)
    finally:
        writer.close()
        await writer.wait_closed()
        await server.stop()
        store.close()
        sock_dir.cleanup()
        _ = reader


async def test_r2_audio_replacement_between_hash_and_decode_never_mismatches_sha256(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2: replacing audio between initial hash and decode never binds mismatched vector/sha256."""
    wav_a = tmp_path / "clip_a.wav"
    wav_b = tmp_path / "clip_b.wav"
    _write_wav(wav_a, freq_hz=220.0, duration_s=0.1)
    wav_b.write_bytes(wav_a.read_bytes())
    orig_bytes = wav_a.read_bytes()
    orig_sha = hashlib.sha256(orig_bytes).hexdigest()

    replacement_wav = tmp_path / "replacement_src.wav"
    _write_wav(replacement_wav, freq_hz=880.0, duration_s=0.15)
    repl_bytes = replacement_wav.read_bytes()
    repl_sha = hashlib.sha256(repl_bytes).hexdigest()
    assert repl_sha != orig_sha

    backend = MultiSpaceStubBackend(visual_dim=32, audio_dim=48, distinct_audio=True)
    expected_orig_vec = backend._audio_vector_for_path(wav_b, "mean")
    expected_repl_vec = backend._audio_vector_for_path(replacement_wav, "mean")
    assert not np.allclose(expected_orig_vec, expected_repl_vec)

    store, _indexer, server, sock_dir, sock_path = _make_server(tmp_path / "db", backend)
    await server.start()
    try:
        # Simulate wav_a being replaced immediately after _inspect_and_hash_paths finishes
        # while wav_b (in the same initial dedup group) keeps the original content.
        real_inspect = indexer_mod._inspect_and_hash_paths
        swapped = False

        def _inspect_then_swap(
            paths: Sequence[str],
            *,
            modalities_filter: frozenset[str] | None = None,
            compute_hash: bool = True,
        ) -> list[Any]:
            nonlocal swapped
            checks = real_inspect(
                paths, modalities_filter=modalities_filter, compute_hash=compute_hash
            )
            if not swapped:
                swapped = True
                wav_a.write_bytes(repl_bytes)
            return checks

        monkeypatch.setattr(indexer_mod, "_inspect_and_hash_paths", _inspect_then_swap)

        aclient = AsyncMediaIndexClient(sock_path)
        resp = await aclient.embed_paths([str(wav_a), str(wav_b)], binary=True)
        item_a, item_b = resp.header["items"]

        # wav_a was replaced before snapshot -> must report repl_sha + repl_vec.
        assert item_a["status"] == "ok"
        assert item_a["sha256"] == repl_sha
        vec_a = resp.vector_for(item_a)
        assert vec_a is not None
        assert np.allclose(vec_a, expected_repl_vec)

        # wav_b kept original bytes -> must NOT receive wav_a's replacement vector!
        assert item_b["status"] == "ok"
        assert item_b["sha256"] == orig_sha
        vec_b = resp.vector_for(item_b)
        assert vec_b is not None
        assert np.allclose(vec_b, expected_orig_vec)
    finally:
        await server.stop()
        store.close()
        sock_dir.cleanup()

    # Also verify search_paths provenance never attaches replacement vector/unit to original sha256.
    wav_s = tmp_path / "search_audio.wav"
    _write_wav(wav_s, freq_hz=330.0, duration_s=0.1)
    search_repl = tmp_path / "search_repl.wav"
    _write_wav(search_repl, freq_hz=660.0, duration_s=0.12)
    search_repl_bytes = search_repl.read_bytes()
    search_repl_sha = hashlib.sha256(search_repl_bytes).hexdigest()

    prov_backend = ProvenanceStubBackend(distinct_audio=False)
    store2, _indexer2, server2, sock_dir2, sock_path2 = _make_server(
        tmp_path / "db_search", prov_backend
    )
    await server2.start()
    try:
        real_inspect2 = indexer_mod._inspect_and_hash_paths
        swapped2 = False

        def _inspect_then_swap2(
            paths: Sequence[str],
            *,
            modalities_filter: frozenset[str] | None = None,
            compute_hash: bool = True,
        ) -> list[Any]:
            nonlocal swapped2
            checks = real_inspect2(
                paths, modalities_filter=modalities_filter, compute_hash=compute_hash
            )
            if not swapped2:
                swapped2 = True
                wav_s.write_bytes(search_repl_bytes)
            return checks

        monkeypatch.setattr(indexer_mod, "_inspect_and_hash_paths", _inspect_then_swap2)
        aclient2 = AsyncMediaIndexClient(sock_path2)
        sres = await aclient2.search_paths([str(wav_s)], "rainy forest ambiance")
        assert len(sres["hits"]) == 1
        assert sres["hits"][0]["sha256"] == search_repl_sha
    finally:
        await server2.stop()
        store2.close()
        sock_dir2.cleanup()


async def test_r3_identical_html_and_txt_bytes_do_not_share_cache_or_dedup(
    tmp_path: Path,
) -> None:
    """R3: byte-identical .html and .txt files use distinct dedup and ephemeral cache keys."""
    payload = b"<html><body><h1>Quarterly Revenue</h1><p>Forecast details</p></body></html>"
    html_file = tmp_path / "note.html"
    txt_file = tmp_path / "note.txt"
    html_file.write_bytes(payload)
    txt_file.write_bytes(payload)

    backend = StubImageBackend(dim=32)
    store, _indexer, server, sock_dir, sock_path = _make_server(tmp_path / "db", backend)
    await server.start()
    try:
        aclient = AsyncMediaIndexClient(sock_path)

        # 1) Within-request deduplication must keep .html and .txt separate.
        combined = await aclient.embed_paths([str(html_file), str(txt_file)], binary=True)
        it_html, it_txt = combined.header["items"]
        assert it_html["status"] == "ok" and it_txt["status"] == "ok"
        assert it_html["sha256"] == it_txt["sha256"]
        vec_html = combined.vector_for(it_html)
        vec_txt = combined.vector_for(it_txt)
        assert vec_html is not None and vec_txt is not None
        assert not np.allclose(vec_html, vec_txt)

        # 2) Separate sequential calls must not cross-hit ephemeral cache between .html and .txt.
        store2, _indexer2, server2, sock_dir2, sock_path2 = _make_server(
            tmp_path / "db2", StubImageBackend(dim=32)
        )
        await server2.start()
        try:
            aclient2 = AsyncMediaIndexClient(sock_path2)
            r_html = await aclient2.embed_paths([str(html_file)], binary=True)
            r_txt = await aclient2.embed_paths([str(txt_file)], binary=True)
            v1 = r_html.vector_for(r_html.header["items"][0])
            v2 = r_txt.vector_for(r_txt.header["items"][0])
            assert v1 is not None and v2 is not None
            assert np.allclose(v1, vec_html)
            assert np.allclose(v2, vec_txt)
            assert not np.allclose(v1, v2)
        finally:
            await server2.stop()
            store2.close()
            sock_dir2.cleanup()
    finally:
        await server.stop()
        store.close()
        sock_dir.cleanup()


async def test_r4_custom_encoder_returning_none_does_not_mislabel_distinct_space(
    tmp_path: Path,
) -> None:
    """R4: returning None from a custom encoder for a distinct space fails cleanly."""
    img = tmp_path / "pic.png"
    _write_png(img, (200, 50, 50))
    custom_space = "custom-img-space:single_vector:v1:mean"

    class _NoneSingleEncoderBackend(StubImageBackend):
        def __init__(self) -> None:
            super().__init__(dim=32, model_id="default-stub", simulate_gpu=False)

        def embedding_spaces(self, pool: PoolMode = "mean") -> Mapping[str, EmbeddingSpaceSpec]:
            _ = pool
            return {
                "image": EmbeddingSpaceSpec(
                    space_id=custom_space,
                    model_id="custom-img-model",
                    dimension=32,  # Same dimension as default space!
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
            _ = (modality, path, raw_bytes, pool, device)
            return None

    class _NoneBatchEncoderBackend(_NoneSingleEncoderBackend):
        def encode_modality_batch(
            self,
            modality: str,
            items: Sequence[tuple[str, Path, bytes]],
            *,
            pool: PoolMode = "mean",
            device: DeviceUsed = "cpu",
        ) -> tuple[dict[str, np.ndarray], dict[str, str]] | None:
            _ = (modality, items, pool, device)
            return None

    for idx_case, backend in enumerate((_NoneSingleEncoderBackend(), _NoneBatchEncoderBackend())):
        store, _indexer, server, sock_dir, sock_path = _make_server(
            tmp_path / f"db_{idx_case}", backend
        )
        await server.start()
        try:
            aclient = AsyncMediaIndexClient(sock_path)
            resp = await aclient.embed_paths([str(img)], persist=True, binary=True)
            item = resp.header["items"][0]
            assert item["status"] == "error"
            assert item["space_id"] == custom_space
            assert resp.header["total_binary_bytes"] == 0
            assert store.load_vectors(layout_space_id=custom_space) == []
        finally:
            await server.stop()
            store.close()
            sock_dir.cleanup()


async def test_r5_unhashable_cmd_returns_invalid_request_and_keeps_connection(
    tmp_path: Path,
) -> None:
    """R5: array/object cmd returns v1 invalid_request envelope without dropping the socket."""
    backend = StubImageBackend(dim=16)
    store, _indexer, server, sock_dir, sock_path = _make_server(tmp_path / "db", backend)
    await server.start()
    try:
        reader, writer = await asyncio.open_unix_connection(str(sock_path))
        try:
            for bad_line in (b'{"cmd":["status"]}\n', b'{"cmd":{"name":"status"}}\n'):
                writer.write(bad_line)
                await writer.drain()
                raw = await reader.readline()
                assert raw, "Persistent connection dropped with EOF on unhashable cmd"
                resp = json.loads(raw.decode("utf-8"))
                assert resp["protocol_version"] == PROTOCOL_VERSION
                assert resp["ok"] is False
                assert resp["error"]["code"] == "invalid_request"

            writer.write(b'{"cmd":"status"}\n')
            await writer.drain()
            ok_raw = await reader.readline()
            ok_resp = json.loads(ok_raw.decode("utf-8"))
            assert ok_resp["ok"] is True
            assert ok_resp["protocol_version"] == PROTOCOL_VERSION
        finally:
            writer.close()
            await writer.wait_closed()
    finally:
        await server.stop()
        store.close()
        sock_dir.cleanup()


def test_r6_hash_regular_file_sha256_rejects_absolute_relative_and_ancestor_symlink(
    tmp_path: Path,
) -> None:
    """R6: hash_regular_file_sha256 rejects absolute relative_path and ancestor symlinks."""
    real_dir = tmp_path / "real"
    other_dir = tmp_path / "other"
    real_dir.mkdir()
    other_dir.mkdir()
    secret = real_dir / "secret.txt"
    secret.write_bytes(b"top secret bytes")
    other_file = other_dir / "legit.txt"
    other_file.write_bytes(b"legit bytes")
    sym_dir = tmp_path / "sym_ancestor"
    sym_dir.symlink_to(real_dir)

    root_fd = open_directory_fd(other_dir.resolve())
    try:
        # Anchored mode must reject absolute relative_path (must not bypass root_fd).
        with pytest.raises(OSError):
            hash_regular_file_sha256(secret, root_fd=root_fd, relative_path=secret.resolve())
        # Anchored mode must reject traversal segments.
        with pytest.raises(OSError):
            hash_regular_file_sha256(
                secret, root_fd=root_fd, relative_path=Path("../real/secret.txt")
            )
        # Valid anchored relative path succeeds.
        digest, size, _ = hash_regular_file_sha256(
            other_file, root_fd=root_fd, relative_path=Path("legit.txt")
        )
        assert digest == hashlib.sha256(b"legit bytes").hexdigest()
        assert size == len(b"legit bytes")
    finally:
        os.close(root_fd)

    # Unanchored mode must reject symlinked ancestor directory.
    with pytest.raises(OSError):
        hash_regular_file_sha256(sym_dir / "secret.txt")

    # Resolved unanchored regular file succeeds.
    digest2, size2, _ = hash_regular_file_sha256(secret.resolve())
    assert digest2 == hashlib.sha256(b"top secret bytes").hexdigest()
    assert size2 == len(b"top secret bytes")


async def test_r7_v1_persisted_file_without_units_does_not_satisfy_v2_persistent_cache(
    tmp_path: Path,
) -> None:
    """R7: v1 embed_images(persist=True) (0 units) must not satisfy v2 permanent cache hit."""
    img = tmp_path / "photo.png"
    _write_png(img, (40, 180, 90))
    backend = StubImageBackend(dim=32)
    store, indexer, server, sock_dir, sock_path = _make_server(tmp_path / "db", backend)
    await server.start()
    try:
        aclient = AsyncMediaIndexClient(sock_path)
        v1 = await aclient.request({"cmd": "embed_images", "paths": [str(img)], "persist": True})
        assert v1["ok"] is True

        resolved = img.resolve()
        sha = hashlib.sha256(img.read_bytes()).hexdigest()
        space_id = backend.layout_space_id("mean")
        # v1 embed_images wrote file_vectors with 0 units.
        assert (
            store.load_units_for_file(
                path=str(resolved), layout_space_id=space_id, expected_sha256=sha
            )
            is None
        )

        # v2 embed_paths(persist=True) must not accept the 0-unit v1 row; it populates v2
        # variant storage with 1 unit while leaving v1 tables untouched.
        v2 = await aclient.embed_paths([str(img)], persist=True, binary=True)
        item = v2.header["items"][0]
        assert item["status"] == "ok"
        assert item["unit_count"] == 1
        assert (
            store.load_units_for_file(
                path=str(resolved), layout_space_id=space_id, expected_sha256=sha
            )
            is None
        )
        variant_key = indexer._v2_variant_extraction_key(
            indexer._extraction_key("image", resolved, file_size=img.stat().st_size),
            pool="mean",
        )
        loaded = store.load_v2_variant_units(
            sha256=sha,
            layout_space_id=space_id,
            extraction_key=variant_key,
            path=str(resolved),
        )
        assert loaded is not None
        assert len(loaded[1]) == 1
    finally:
        await server.stop()
        store.close()
        sock_dir.cleanup()


async def test_r8_idle_persistent_connection_drops_binary_response_reference(
    tmp_path: Path,
) -> None:
    """R8: an idle persistent connection releases BinaryResponse + vector refs immediately."""
    img = tmp_path / "frame.png"
    _write_png(img, (10, 200, 240))
    backend = StubImageBackend(dim=64)
    store, _indexer, server, sock_dir, sock_path = _make_server(tmp_path / "db", backend)

    refs: list[weakref.ref[Any]] = []
    orig_dispatch_frame = server._dispatch_frame

    async def _capturing_dispatch(raw_line: bytes) -> dict[str, Any] | BinaryResponse:
        res = await orig_dispatch_frame(raw_line)
        if isinstance(res, BinaryResponse):
            refs.append(weakref.ref(res))
            refs.append(weakref.ref(res.streams[0].vectors[0]))
        return res

    server._dispatch_frame = _capturing_dispatch  # type: ignore[method-assign]
    await server.start()
    try:
        reader, writer = await asyncio.open_unix_connection(str(sock_path))
        try:
            req = json.dumps({"cmd": "embed_paths", "paths": [str(img)], "binary": True}) + "\n"
            writer.write(req.encode("utf-8"))
            await writer.drain()
            header = json.loads((await reader.readline()).decode("utf-8"))
            assert header["ok"] is True
            raw = await reader.readexactly(header["total_binary_bytes"])
            assert len(raw) == 64 * 4

            # Connection stays open and idle; server must have dropped the BinaryResponse ref.
            await asyncio.sleep(0.05)
            gc.collect()
            assert len(refs) == 2
            assert refs[0]() is None
            assert refs[1]() is None

            # Confirm the persistent connection is still alive for subsequent requests.
            writer.write(b'{"cmd":"status"}\n')
            await writer.drain()
            st = json.loads((await reader.readline()).decode("utf-8"))
            assert st["ok"] is True
        finally:
            writer.close()
            await writer.wait_closed()
    finally:
        await server.stop()
        store.close()
        sock_dir.cleanup()


async def test_r9_inline_json_cap_bounds_before_full_float_list_or_json_serialization(
    tmp_path: Path,
) -> None:
    """R9: inline JSON cap rejects early even when raw float32 bytes are below max_json_bytes."""
    paths: list[str] = []
    for i in range(40):
        p = tmp_path / f"img_{i:02d}.png"
        _write_png(p, ((i * 11) % 256, 100, (255 - i * 5) % 256))
        paths.append(str(p))

    backend = StubImageBackend(dim=128)
    # Raw float32 size = 40 * 128 * 4 = 20,480 bytes (< 24 KiB),
    # while inline JSON expands to ~100 KiB (> 24 KiB).
    cap = 24 * 1024
    store, indexer, server, sock_dir, sock_path = _make_server(
        tmp_path / "db", backend, max_response_bytes=cap
    )
    await server.start()
    try:
        # 1) indexer.embed_paths itself must raise response_too_large before returning a giant dict.
        with pytest.raises(ProtocolError) as direct_err:
            await indexer.embed_paths(paths, binary=False, max_json_bytes=cap)
        assert direct_err.value.code == "response_too_large"
        assert '"binary": true' in direct_err.value.message

        # 2) Server never receives an oversized ok dict to serialize in _send_json.
        seen_ok_payloads = 0
        orig_send_json = server._send_json

        async def _spy_send_json(writer: asyncio.StreamWriter, payload: dict[str, Any]) -> None:
            nonlocal seen_ok_payloads
            if payload.get("ok") is True:
                seen_ok_payloads += 1
            await orig_send_json(writer, payload)

        server._send_json = _spy_send_json  # type: ignore[method-assign]
        aclient = AsyncMediaIndexClient(sock_path)
        with pytest.raises(MediaIndexClientError) as wire_err:
            await aclient.embed_paths(paths, binary=False)
        assert wire_err.value.code == "response_too_large"
        assert '"binary": true' in wire_err.value.message
        assert seen_ok_payloads == 0
    finally:
        await server.stop()
        store.close()
        sock_dir.cleanup()


async def test_r10_search_paths_persist_does_not_cache_query_specific_image_box(
    tmp_path: Path,
) -> None:
    """R10: search_paths(persist=True) persists query-independent box and localizes per query."""
    img = tmp_path / "scene.png"
    _write_png(img, (210, 60, 60))

    class _QueryDependentLocalizerBackend(StubImageBackend):
        def __init__(self) -> None:
            super().__init__(dim=32, model_id="loc-stub", simulate_gpu=False)

        def localize_image(
            self,
            image_bytes: bytes,
            query: str,
            *,
            device: DeviceUsed = "cpu",
        ) -> tuple[float, float, float, float] | None:
            _ = (image_bytes, device)
            if "left" in query.lower():
                return (0.0, 0.0, 0.4, 1.0)
            if "right" in query.lower():
                return (0.6, 0.0, 1.0, 1.0)
            return None

    backend = _QueryDependentLocalizerBackend()
    store, indexer, server, sock_dir, sock_path = _make_server(tmp_path / "db", backend)
    await server.start()
    try:
        aclient = AsyncMediaIndexClient(sock_path)
        left_res = await aclient.search_paths([str(img)], "left object", persist=True)
        assert len(left_res["hits"]) == 1
        assert left_res["hits"][0]["box"] == [0.0, 0.0, 0.4, 1.0]

        # Persisted v2 variant unit in SQLite must NOT freeze the first query's dynamic box
        # and must not mutate v1's units table.
        resolved = img.resolve()
        sha = hashlib.sha256(img.read_bytes()).hexdigest()
        space_id = backend.layout_space_id("mean")
        assert (
            store.load_units_for_file(
                path=str(resolved), layout_space_id=space_id, expected_sha256=sha
            )
            is None
        )
        variant_key = indexer._v2_variant_extraction_key(
            indexer._extraction_key("image", resolved, file_size=img.stat().st_size),
            pool="mean",
        )
        loaded = store.load_v2_variant_units(
            sha256=sha,
            layout_space_id=space_id,
            extraction_key=variant_key,
            path=str(resolved),
        )
        assert loaded is not None and len(loaded[1]) == 1
        assert loaded[1][0].box is None

        # A subsequent different query must receive its own dynamically computed box.
        right_res = await aclient.search_paths([str(img)], "right object", persist=True)
        assert len(right_res["hits"]) == 1
        assert right_res["hits"][0]["box"] == [0.6, 0.0, 1.0, 1.0]
    finally:
        await server.stop()
        store.close()
        sock_dir.cleanup()


async def test_r11_daemon_default_pool_max_consistent_across_hello_and_v2_path_commands(
    tmp_path: Path,
) -> None:
    """R11: with daemon default_pool='max', omitted pool uses 'max' across hello and v2 commands."""
    img = tmp_path / "red.png"
    _write_png(img, (240, 20, 20))
    backend = StubImageBackend(dim=32)
    store, _indexer, server, sock_dir, sock_path = _make_server(
        tmp_path / "db", backend, default_pool="max"
    )
    await server.start()
    try:
        aclient = AsyncMediaIndexClient(sock_path)
        max_space = backend.layout_space_id("max")

        hello = await aclient.hello()
        assert hello["embedding_spaces"]["image"]["space_id"] == max_space
        assert hello["embedding_spaces"]["text"]["space_id"] == max_space

        emb = await aclient.embed_paths([str(img)], binary=True)
        assert emb.header["items"][0]["space_id"] == max_space
        assert emb.header["binary_streams"][0]["space_id"] == max_space

        scored = await aclient.score_paths([str(img)], ["red"])
        assert scored["query_space_id"] == max_space
        assert scored["items"][0]["space_id"] == max_space

        searched = await aclient.search_paths([str(img)], "red")
        assert searched["query_space_id"] == max_space
        assert searched["hits"][0]["space_id"] == max_space
    finally:
        await server.stop()
        store.close()
        sock_dir.cleanup()


async def test_r12_corrupt_wav_returns_error_in_v2_while_preserving_v1_fallback(
    tmp_path: Path,
) -> None:
    """R12: corrupt WAV fails with status='error' in v2 while v1 index_folders keeps fallback."""
    folder = tmp_path / "media"
    folder.mkdir()
    corrupt_wav = folder / "broken.wav"
    corrupt_wav.write_bytes(b"RIFF_NOT_A_VALID_WAV_STREAM")

    backend = StubImageBackend(dim=32)
    store, _indexer, server, sock_dir, sock_path = _make_server(tmp_path / "db", backend)
    await server.start()
    try:
        aclient = AsyncMediaIndexClient(sock_path)

        emb = await aclient.embed_paths([str(corrupt_wav)], binary=True)
        item = emb.header["items"][0]
        assert item["status"] == "error"
        assert item["error"]
        assert emb.header["total_binary_bytes"] == 0

        searched = await aclient.search_paths([str(corrupt_wav)], "broken")
        assert searched["hits"] == []
        assert len(searched["statuses"]) == 1
        assert searched["statuses"][0]["status"] == "error"

        # Existing v1 index_folders fallback still indexes the folder without aborting.
        v1 = await aclient.request({"cmd": "index_folders", "roots": [str(folder)]})
        assert v1["ok"] is True
        assert v1["indexed"] == 1
    finally:
        await server.stop()
        store.close()
        sock_dir.cleanup()


async def test_r13_search_paths_top_k_clamping_and_min_score_range_validation(
    tmp_path: Path,
) -> None:
    """R13: search_paths clamps top_k=0 to 1 and enforces documented [0.0, 1.0] min_score."""
    img1 = tmp_path / "a.png"
    img2 = tmp_path / "b.png"
    _write_png(img1, (240, 10, 10))
    _write_png(img2, (200, 20, 20))

    backend = StubImageBackend(dim=32)
    store, _indexer, server, sock_dir, sock_path = _make_server(tmp_path / "db", backend)
    await server.start()
    try:
        aclient = AsyncMediaIndexClient(sock_path)
        clamped = await aclient.search_paths([str(img1), str(img2)], "red", top_k=0)
        assert clamped["ok"] is True
        assert len(clamped["hits"]) == 1

        # Boundary min_score values [0.0, 1.0] are accepted.
        lo = await aclient.search_paths([str(img1)], "red", min_score=0.0)
        hi = await aclient.search_paths([str(img1)], "red", min_score=1.0)
        assert lo["ok"] is True and hi["ok"] is True

        for bad_req in (
            {"cmd": "search_paths", "paths": [str(img1)], "query": "red", "top_k": -1},
            {"cmd": "search_paths", "paths": [str(img1)], "query": "red", "min_score": -0.01},
            {"cmd": "search_paths", "paths": [str(img1)], "query": "red", "min_score": 1.01},
        ):
            with pytest.raises(MediaIndexClientError) as exc_info:
                await aclient.request(bad_req)
            assert exc_info.value.code == "invalid_request"
    finally:
        await server.stop()
        store.close()
        sock_dir.cleanup()


def test_r14_client_prepare_binary_buffers_validates_descriptors_before_allocating(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R14: _prepare_binary_buffers checks endianness, offsets, unique stream_ids pre-alloc."""
    valid_desc = {
        "stream_id": "s0",
        "space_id": "stub:v1:mean",
        "modality": "image",
        "dtype": "float32",
        "endianness": "little",
        "dim": 4,
        "count": 2,
        "byte_offset": 0,
        "byte_length": 32,
    }
    bufs, total = _prepare_binary_buffers(
        {"binary_streams": [valid_desc], "total_binary_bytes": 32}
    )
    assert total == 32
    assert len(bufs) == 1 and bufs[0][0] == "s0" and bufs[0][1].shape == (2, 4)

    # Ensure invalid headers fail BEFORE np.empty allocates any buffer!
    def _forbid_alloc(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("np.empty must not be called for invalid binary descriptors")

    monkeypatch.setattr(np, "empty", _forbid_alloc)

    invalid_headers: list[dict[str, Any]] = [
        # Wrong or missing endianness / byte_order.
        {"binary_streams": [{**valid_desc, "endianness": "big"}], "total_binary_bytes": 32},
        {
            "binary_streams": [{k: v for k, v in valid_desc.items() if k != "endianness"}],
            "total_binary_bytes": 32,
        },
        {"binary_streams": [{**valid_desc, "byte_order": "big"}], "total_binary_bytes": 32},
        # Missing or wrong byte_offset / byte_length.
        {
            "binary_streams": [{k: v for k, v in valid_desc.items() if k != "byte_offset"}],
            "total_binary_bytes": 32,
        },
        {"binary_streams": [{**valid_desc, "byte_offset": False}], "total_binary_bytes": 32},
        {"binary_streams": [{**valid_desc, "byte_length": 16}], "total_binary_bytes": 16},
        # Duplicate stream_id across two streams.
        {
            "binary_streams": [valid_desc, {**valid_desc, "byte_offset": 32}],
            "total_binary_bytes": 64,
        },
        # Empty stream_id.
        {"binary_streams": [{**valid_desc, "stream_id": ""}], "total_binary_bytes": 32},
        # Total mismatch after valid descriptor.
        {"binary_streams": [valid_desc], "total_binary_bytes": 64},
    ]
    for bad in invalid_headers:
        with pytest.raises(MediaIndexClientError) as exc_info:
            _prepare_binary_buffers(bad)
        assert exc_info.value.code == "invalid_response"


async def test_r2_large_media_above_256mib_uses_zero_copy_fd_and_never_poisons_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2: large media uses zero-copy /proc/self/fd (0 /tmp writes) and never poisons cache."""
    wav = tmp_path / "large_clip.wav"
    _write_wav(wav, freq_hz=260.0, duration_s=0.15)
    orig_bytes = wav.read_bytes()
    orig_sha = hashlib.sha256(orig_bytes).hexdigest()

    repl_wav = tmp_path / "repl_clip.wav"
    _write_wav(repl_wav, freq_hz=880.0, duration_s=0.2)
    repl_bytes = repl_wav.read_bytes()
    repl_sha = hashlib.sha256(repl_bytes).hexdigest()
    assert repl_sha != orig_sha

    snap_tmp = tmp_path / "snap_tmp"
    snap_tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(snap_tmp))

    real_fstat = os.fstat

    class _LargeStatProxy:
        def __init__(self, real_st: os.stat_result) -> None:
            self._real = real_st
            self.st_size = 300 * 1024 * 1024

        def __getattr__(self, name: str) -> Any:
            return getattr(self._real, name)

    def _fake_fstat(fd: int) -> Any:
        st = real_fstat(fd)
        if stat.S_ISREG(st.st_mode):
            return _LargeStatProxy(st)
        return st

    monkeypatch.setattr(os, "fstat", _fake_fstat)

    observed_decode_paths: list[Path] = []
    mutation_mode = "atomic_replace"
    mutated_once = False

    class _OverwriteDuringDecodeBackend(MultiSpaceStubBackend):
        def __init__(self) -> None:
            super().__init__(visual_dim=32, audio_dim=48, distinct_audio=True)

        def encode_modality_batch(
            self,
            modality: str,
            items: Sequence[tuple[str, Path, bytes]],
            *,
            pool: PoolMode = "mean",
            device: DeviceUsed = "cpu",
        ) -> tuple[dict[str, tuple[np.ndarray, list[UnitRecord]]], dict[str, str]] | None:
            nonlocal mutated_once
            if modality != "audio":
                return None
            if not mutated_once:
                mutated_once = True
                if mutation_mode == "atomic_replace":
                    staged = tmp_path / "staged_repl.wav"
                    staged.write_bytes(repl_bytes)
                    os.replace(staged, wav)
                else:
                    wav.write_bytes(repl_bytes)
            for _, decode_path, _ in items:
                observed_decode_paths.append(decode_path)
            return super().encode_modality_batch(modality, items, pool=pool, device=device)

    backend = _OverwriteDuringDecodeBackend()
    expected_orig_vec = backend._audio_vector_for_path(wav, "mean")
    expected_repl_vec = backend._audio_vector_for_path(repl_wav, "mean")
    assert not np.allclose(expected_orig_vec, expected_repl_vec)

    store, _indexer, server, sock_dir, sock_path = _make_server(tmp_path / "db", backend)
    await server.start()
    try:
        aclient = AsyncMediaIndexClient(sock_path)
        # 1) Atomic rename/replace mid-decode: pinned /proc/self/fd reads the original inode.
        resp = await aclient.embed_paths([str(wav)], binary=True)
        item = resp.header["items"][0]
        assert item["status"] == "ok"
        assert item["sha256"] == orig_sha
        vec = resp.vector_for(item)
        assert vec is not None
        assert np.allclose(vec, expected_orig_vec)
        assert not np.allclose(vec, expected_repl_vec)
        assert len(observed_decode_paths) == 1
        assert str(observed_decode_paths[0]).startswith("/proc/self/fd/")
        assert list(snap_tmp.iterdir()) == []

        # 2) In-place overwrite mid-decode on a fresh uncached file: fstat ctime/mtime/size
        #    catches it -> retries cleanly and never caches repl_vec under wav2's original sha.
        wav2 = tmp_path / "large_clip_inplace.wav"
        _write_wav(wav2, freq_hz=330.0, duration_s=0.18)
        wav2_orig_sha = hashlib.sha256(wav2.read_bytes()).hexdigest()
        assert wav2_orig_sha not in (orig_sha, repl_sha)
        mutation_mode = "in_place"
        mutated_once = False
        wav = wav2  # target for in-place write in _OverwriteDuringDecodeBackend
        resp2 = await aclient.embed_paths([str(wav2)], binary=True)
        item2 = resp2.header["items"][0]
        assert item2["status"] == "ok"
        assert item2["sha256"] == repl_sha
        vec2 = resp2.vector_for(item2)
        assert vec2 is not None
        assert np.allclose(vec2, expected_repl_vec)
        assert list(snap_tmp.iterdir()) == []
    finally:
        await server.stop()
        store.close()
        sock_dir.cleanup()


async def test_r3_empty_and_whitespace_files_and_doc_chunk_settings_invalidate_cache(
    tmp_path: Path,
) -> None:
    """R3: filename-fallback files get distinct vectors; chunk changes invalidate perm cache."""
    empty_a = tmp_path / "alpha_empty.txt"
    empty_b = tmp_path / "beta_empty.txt"
    ws_a = tmp_path / "gamma_blank.txt"
    ws_b = tmp_path / "delta_blank.txt"
    empty_a.write_bytes(b"")
    empty_b.write_bytes(b"")
    ws_a.write_text("   \n\t  ", encoding="utf-8")
    ws_b.write_text("   \n\t  ", encoding="utf-8")

    backend = StubImageBackend(dim=32)
    expected = {
        p.name: backend.encode_texts([p.name], pool="mean")[0]
        for p in (empty_a, empty_b, ws_a, ws_b)
    }
    assert not np.allclose(expected[empty_a.name], expected[empty_b.name])
    assert not np.allclose(expected[ws_a.name], expected[ws_b.name])

    # (a) Within one batch AND across sequential ephemeral-cached calls, distinct basenames diverge.
    store, _indexer, server, sock_dir, sock_path = _make_server(tmp_path / "db_batch", backend)
    await server.start()
    try:
        aclient = AsyncMediaIndexClient(sock_path)
        batch = await aclient.embed_paths(
            [str(empty_a), str(empty_b), str(ws_a), str(ws_b)], binary=True
        )
        items = batch.header["items"]
        for it, src in zip(items, (empty_a, empty_b, ws_a, ws_b), strict=True):
            assert it["status"] == "ok"
            vec = batch.vector_for(it)
            assert vec is not None
            assert np.allclose(vec, expected[src.name])
    finally:
        await server.stop()
        store.close()
        sock_dir.cleanup()

    store_seq, _idx_seq, server_seq, sock_dir_seq, sock_path_seq = _make_server(
        tmp_path / "db_seq", StubImageBackend(dim=32)
    )
    await server_seq.start()
    try:
        aclient_seq = AsyncMediaIndexClient(sock_path_seq)
        for src in (empty_a, empty_b, ws_a, ws_b):
            res = await aclient_seq.embed_paths([str(src)], binary=True)
            it = res.header["items"][0]
            assert it["status"] == "ok"
            vec = res.vector_for(it)
            assert vec is not None
            assert np.allclose(vec, expected[src.name])
    finally:
        await server_seq.stop()
        store_seq.close()
        sock_dir_seq.cleanup()

    # (b) Changing document chunk size invalidates permanent cache reuse and updates unit_count.
    long_doc = tmp_path / "report.txt"
    paragraphs = [
        f"Section {i}: detailed telemetry notes about orbital trajectory burn {i}."
        for i in range(18)
    ]
    long_text = "\n\n".join(paragraphs)
    long_doc.write_text(long_text, encoding="utf-8")
    expected_small_chunks = len(chunk_text_with_offsets(long_text, max_chars=120, overlap_chars=0))
    assert expected_small_chunks >= 8

    shared_store = MediaIndexStore(tmp_path / "db_chunk" / "index.db")
    try:
        _, _idx1, srv1, sd1, sp1 = _make_server(
            tmp_path / "s1",
            StubImageBackend(dim=32),
            document_options=DocumentExtractionOptions(max_chunk_chars=2000, chunk_overlap_chars=0),
            store=shared_store,
        )
        await srv1.start()
        try:
            c1 = AsyncMediaIndexClient(sp1)
            r1 = await c1.embed_paths([str(long_doc)], persist=True, binary=True)
            assert r1.header["items"][0]["status"] == "ok"
            assert r1.header["items"][0]["unit_count"] == 1
        finally:
            await srv1.stop()
            sd1.cleanup()

        _, _idx2, srv2, sd2, sp2 = _make_server(
            tmp_path / "s2",
            StubImageBackend(dim=32),
            document_options=DocumentExtractionOptions(max_chunk_chars=120, chunk_overlap_chars=0),
            store=shared_store,
        )
        await srv2.start()
        try:
            c2 = AsyncMediaIndexClient(sp2)
            r2 = await c2.embed_paths([str(long_doc)], persist=False, binary=True)
            assert r2.header["items"][0]["status"] == "ok"
            assert r2.header["items"][0]["unit_count"] == expected_small_chunks

            s2 = await c2.search_paths([str(long_doc)], "orbital trajectory", top_k=20)
            assert len(s2["hits"]) == expected_small_chunks
        finally:
            await srv2.stop()
            sd2.cleanup()
    finally:
        shared_store.close()


async def test_r15_literal_backslash_in_unix_filename_succeeds(tmp_path: Path) -> None:
    """R15: literal backslash in Unix filenames is allowed while traversal/NUL are rejected."""
    folder = tmp_path / "media"
    folder.mkdir()
    bs_img = folder / "left\\right.png"
    _write_png(bs_img, (40, 200, 80))

    root_fd = open_directory_fd(folder.resolve())
    try:
        fd = open_regular_file_fd(
            bs_img.resolve(), root_fd=root_fd, relative_path=Path("left\\right.png")
        )
        os.close(fd)
        for bad_rel in (Path("/etc/passwd"), Path("../escape.png"), Path(".")):
            with pytest.raises(OSError):
                open_regular_file_fd(bs_img.resolve(), root_fd=root_fd, relative_path=bad_rel)
        with pytest.raises(OSError):
            open_regular_file_fd(
                bs_img.resolve(), root_fd=root_fd, relative_path=Path("bad\x00.png")
            )
    finally:
        os.close(root_fd)

    backend = StubImageBackend(dim=32)
    store, _indexer, server, sock_dir, sock_path = _make_server(tmp_path / "db", backend)
    await server.start()
    try:
        aclient = AsyncMediaIndexClient(sock_path)
        v1 = await aclient.request({"cmd": "index_folders", "roots": [str(folder)]})
        assert v1["ok"] is True
        assert v1["indexed"] == 1
        assert v1["failed"] == 0

        v2 = await aclient.embed_paths([str(bs_img)], binary=True)
        assert v2.header["items"][0]["status"] == "ok"
    finally:
        await server.stop()
        store.close()
        sock_dir.cleanup()


async def test_r12_v1_cached_corrupt_wav_fallback_rejected_by_v2(tmp_path: Path) -> None:
    """R12: corrupt WAV indexed by v1 fallback must not be reused as ok by v2 strict decode."""
    folder = tmp_path / "audio_mix"
    folder.mkdir()
    corrupt_wav = folder / "broken.wav"
    corrupt_wav.write_bytes(b"RIFF_CORRUPT_NOT_A_WAV")
    good_wav = folder / "good.wav"
    _write_wav(good_wav, freq_hz=440.0, duration_s=0.2)

    backend = StubImageBackend(dim=32)
    store, _indexer, server, sock_dir, sock_path = _make_server(tmp_path / "db", backend)
    await server.start()
    try:
        aclient = AsyncMediaIndexClient(sock_path)
        # v1 indexes both: good.wav decoded normally, broken.wav stored as filename fallback.
        v1 = await aclient.request({"cmd": "index_folders", "roots": [str(folder)]})
        assert v1["ok"] is True
        assert v1["indexed"] == 2

        # v2 embed_paths must reject cached v1 fallback for broken.wav while reusing good.wav.
        emb = await aclient.embed_paths([str(corrupt_wav), str(good_wav)], binary=True)
        it_bad, it_good = emb.header["items"]
        assert it_bad["status"] == "error"
        assert it_bad["error"]
        assert it_good["status"] == "ok"

        sid = backend.layout_space_id("mean")
        direct = await aclient.embed_paths([str(corrupt_wav)], layout_space_id=sid)
        mixed = await aclient.embed_paths([str(corrupt_wav)], space_weights={sid: 1.0})
        assert direct["items"][0]["status"] == mixed["items"][0]["status"] == "error"
        # v2 score_paths and search_paths must also reject the v1 filename fallback.
        scored = await aclient.score_paths([str(corrupt_wav)], ["broken"])
        assert scored["items"][0]["status"] == "error"

        searched = await aclient.search_paths([str(corrupt_wav)], "broken")
        assert searched["hits"] == []
        assert len(searched["statuses"]) == 1
        assert searched["statuses"][0]["status"] == "error"
    finally:
        await server.stop()
        store.close()
        sock_dir.cleanup()


async def test_r16_search_paths_localizer_exception_does_not_abort_sibling_hits(
    tmp_path: Path,
) -> None:
    """R16: per-image localize_image exception sets box=None without dropping sibling hits."""
    boom_img = tmp_path / "boom.png"
    good_img = tmp_path / "good.png"
    _write_png(boom_img, (230, 15, 15))
    _write_png(good_img, (240, 25, 25))
    boom_bytes = boom_img.read_bytes()

    class _FlakyLocalizerBackend(StubImageBackend):
        def __init__(self) -> None:
            super().__init__(dim=32, model_id="flaky-loc-v1", simulate_gpu=False)

        def localize_image(
            self,
            image_bytes: bytes,
            query: str,
            *,
            device: DeviceUsed = "cpu",
        ) -> tuple[float, float, float, float] | None:
            _ = (query, device)
            if image_bytes == boom_bytes:
                raise RuntimeError("localizer failed on image")
            return (0.1, 0.2, 0.8, 0.9)

    backend = _FlakyLocalizerBackend()
    store, _indexer, server, sock_dir, sock_path = _make_server(tmp_path / "db", backend)
    await server.start()
    try:
        aclient = AsyncMediaIndexClient(sock_path)
        res = await aclient.search_paths([str(boom_img), str(good_img)], "red", top_k=10)
        assert res["ok"] is True
        by_path = {h["path"]: h for h in res["hits"]}
        assert set(by_path.keys()) == {str(boom_img), str(good_img)}
        assert by_path[str(boom_img)]["box"] is None
        assert by_path[str(good_img)]["box"] == [0.1, 0.2, 0.8, 0.9]
    finally:
        await server.stop()
        store.close()
        sock_dir.cleanup()


async def test_r17_surrogateescape_non_utf8_paths_work_inline_and_binary(
    tmp_path: Path,
) -> None:
    """R17: non-UTF-8 surrogate-escaped symlinks/filenames work in both binary=False and True."""
    target_png = tmp_path / "utf8_target.png"
    _write_png(target_png, (220, 40, 40))

    raw_dir = os.fsencode(tmp_path)
    bad_symlink_bytes = raw_dir + b"/link_\xff_nonutf8.png"
    os.symlink(os.fsencode(target_png), bad_symlink_bytes)
    bad_symlink = os.fsdecode(bad_symlink_bytes)

    bad_file_bytes = raw_dir + b"/file_\xfe_nonutf8.png"
    with open(bad_file_bytes, "wb") as fh:
        fh.write(target_png.read_bytes())
    bad_file = os.fsdecode(bad_file_bytes)

    backend = StubImageBackend(dim=32)
    store, _indexer, server, sock_dir, sock_path = _make_server(tmp_path / "db", backend)
    await server.start()
    try:
        aclient = AsyncMediaIndexClient(sock_path)
        paths = [bad_symlink, bad_file]

        inline_resp = await aclient.embed_paths(paths, binary=False)
        assert inline_resp["ok"] is True
        assert [it["status"] for it in inline_resp["items"]] == ["ok", "ok"]

        bin_resp = await aclient.embed_paths(paths, binary=True)
        assert bin_resp.header["ok"] is True
        assert [it["status"] for it in bin_resp.header["items"]] == ["ok", "ok"]

        for inline_item, bin_item in zip(
            inline_resp["items"], bin_resp.header["items"], strict=True
        ):
            assert inline_item["sha256"] == bin_item["sha256"]
            bin_vec = bin_resp.vector_for(bin_item)
            assert bin_vec is not None
            assert np.allclose(inline_item["vector"], bin_vec)
    finally:
        await server.stop()
        store.close()
        sock_dir.cleanup()


async def test_r18_search_paths_uses_encode_modality_batch_for_compatible_space(
    tmp_path: Path,
) -> None:
    """R18: search_paths honors encode_modality_batch when audio shares text's embedding space."""
    wav = tmp_path / "waves.wav"
    _write_wav(wav, freq_hz=300.0, duration_s=0.2)

    class _SharedSpaceBatchAudioBackend(StubImageBackend):
        def __init__(self) -> None:
            super().__init__(dim=32, model_id="shared-batch-v1", simulate_gpu=False)
            self.batch_calls = 0

        def encode_modality_batch(
            self,
            modality: str,
            items: Sequence[tuple[str, Path, bytes]],
            *,
            pool: PoolMode = "mean",
            device: DeviceUsed = "cpu",
        ) -> tuple[dict[str, tuple[np.ndarray, list[UnitRecord]]], dict[str, str]] | None:
            _ = device
            if modality != "audio":
                return None
            self.batch_calls += 1
            vec = self.encode_texts(["ocean waves crashing on shore"], pool=pool)[0]
            out: dict[str, tuple[np.ndarray, list[UnitRecord]]] = {}
            for key, decode_path, _ in items:
                out[key] = (
                    vec,
                    [
                        UnitRecord(
                            unit_id=f"{decode_path}#audio=0",
                            kind="audio",
                            unit_index=0,
                            start_sec=1.0,
                            end_sec=5.0,
                            text="Ocean waves crashing on a rocky shore",
                            vector=vec,
                        )
                    ],
                )
            return out, {}

    backend = _SharedSpaceBatchAudioBackend()
    assert not hasattr(backend, "encode_modality")
    store, _indexer, server, sock_dir, sock_path = _make_server(tmp_path / "db", backend)
    await server.start()
    try:
        aclient = AsyncMediaIndexClient(sock_path)
        emb = await aclient.embed_paths([str(wav)], binary=True)
        assert emb.header["items"][0]["status"] == "ok"
        assert emb.header["items"][0]["space_id"] == backend.layout_space_id("mean")
        assert backend.batch_calls == 1

        searched = await aclient.search_paths([str(wav)], "ocean waves", top_k=5)
        assert searched["ok"] is True
        assert backend.batch_calls == 2
        assert len(searched["hits"]) == 1
        hit = searched["hits"][0]
        assert hit["path"] == str(wav)
        assert hit["modality"] == "audio"
        assert hit["space_id"] == backend.layout_space_id("mean")
        assert hit["time_range"] == [1.0, 5.0]
        assert "<mark>" in (hit["snippet"] or "")
    finally:
        await server.stop()
        store.close()
        sock_dir.cleanup()


async def test_r21_embed_images_other_pool_preserves_existing_pool_file_vectors(
    tmp_path: Path,
) -> None:
    """R21: v1 embed_images(pool='max', persist=True) must not wipe 'mean' file_vectors."""
    folder = tmp_path / "ocr_root"
    folder.mkdir()
    img = folder / "poster.png"
    _write_png(img, (180, 90, 40))

    backend = StubImageBackend(dim=32)
    store, _indexer, server, sock_dir, sock_path = _make_server(tmp_path / "db", backend)
    await server.start()
    try:
        aclient = AsyncMediaIndexClient(sock_path)
        added = await aclient.request(
            {"cmd": "add_root", "root": str(folder), "deepseek_ocr": True}
        )
        assert added["ok"] is True

        v1_idx = await aclient.request(
            {"cmd": "index_folders", "roots": [str(folder)], "pool": "mean"}
        )
        assert v1_idx["ok"] is True
        assert v1_idx["indexed"] == 1

        resolved_str = str(img.resolve())
        mean_before = await aclient.request({"cmd": "vectors", "pool": "mean"})
        assert resolved_str in mean_before["vectors"]

        max_emb = await aclient.request(
            {"cmd": "embed_images", "paths": [str(img)], "pool": "max", "persist": True}
        )
        assert max_emb["ok"] is True

        mean_after = await aclient.request({"cmd": "vectors", "pool": "mean"})
        max_after = await aclient.request({"cmd": "vectors", "pool": "max"})
        assert resolved_str in mean_after["vectors"]
        assert resolved_str in max_after["vectors"]

        sha = hashlib.sha256(img.read_bytes()).hexdigest()
        mean_units = store.load_units_for_file(
            path=resolved_str,
            layout_space_id=backend.layout_space_id("mean"),
            expected_sha256=sha,
        )
        assert mean_units is not None and len(mean_units) == 1
    finally:
        await server.stop()
        store.close()
        sock_dir.cleanup()


async def test_r19_v1_audio_index_uses_zero_copy_fd_and_never_poisons_under_mid_decode_edit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R19: v1 index_folders pins audio by FD (0 /tmp writes) and blocks in-place poisoning."""
    folder = tmp_path / "audio_root"
    folder.mkdir()
    clip = folder / "clip.wav"
    _write_wav(clip, freq_hz=220.0, duration_s=0.2)
    orig_bytes = clip.read_bytes()
    orig_st = clip.stat()
    orig_sha = hashlib.sha256(orig_bytes).hexdigest()

    repl_wav = tmp_path / "repl.wav"
    _write_wav(repl_wav, freq_hz=1200.0, duration_s=0.4)
    repl_bytes = repl_wav.read_bytes()
    repl_sha = hashlib.sha256(repl_bytes).hexdigest()
    assert repl_sha != orig_sha

    snap_tmp = tmp_path / "snap_tmp"
    snap_tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(snap_tmp))

    observed_paths: list[Path] = []
    inject_in_place_race = True

    def _racy_extract_audio(path: Path, *args: Any, **kwargs: Any) -> Any:
        observed_paths.append(path)
        if inject_in_place_race:
            # Simulate live in-place overwrite mid-decode, then restore before commit.
            clip.write_bytes(repl_bytes)
            try:
                return real_extract_audio_units(path, *args, **kwargs)
            finally:
                clip.write_bytes(orig_bytes)
                os.utime(clip, ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))
        return real_extract_audio_units(path, *args, **kwargs)

    backend = StubImageBackend(dim=32)
    ref_store, _ref_idx, ref_srv, ref_sd, ref_sp = _make_server(tmp_path / "ref_db", backend)
    await ref_srv.start()
    try:
        ref_client = AsyncMediaIndexClient(ref_sp)
        ref_orig = await ref_client.embed_paths([str(clip)], binary=True)
        ref_repl = await ref_client.embed_paths([str(repl_wav)], binary=True)
        orig_vec = ref_orig.vector_for(ref_orig.header["items"][0])
        repl_vec = ref_repl.vector_for(ref_repl.header["items"][0])
        assert orig_vec is not None and repl_vec is not None
        assert not np.allclose(orig_vec, repl_vec)
    finally:
        await ref_srv.stop()
        ref_store.close()
        ref_sd.cleanup()

    monkeypatch.setattr(indexer_mod, "extract_audio_units", _racy_extract_audio)
    store, _indexer, server, sock_dir, sock_path = _make_server(
        tmp_path / "db", StubImageBackend(dim=32)
    )
    await server.start()
    try:
        aclient = AsyncMediaIndexClient(sock_path)
        # Run 1: in-place overwrite mid-decode is caught by fstat -> NOT committed (no poisoning).
        v1 = await aclient.request({"cmd": "index_folders", "roots": [str(folder)]})
        assert v1["ok"] is True
        assert v1["indexed"] == 0
        assert v1["failed"] == 0
        assert len(observed_paths) == 1
        assert str(observed_paths[0]).startswith("/proc/self/fd/")
        assert list(snap_tmp.iterdir()) == []

        # Run 2: clean decode indexes orig_vec cleanly, zero /tmp files.
        inject_in_place_race = False
        v1_clean = await aclient.request({"cmd": "index_folders", "roots": [str(folder)]})
        assert v1_clean["ok"] is True
        assert v1_clean["indexed"] == 1
        assert list(snap_tmp.iterdir()) == []

        v2 = await aclient.embed_paths([str(clip)], binary=True)
        item = v2.header["items"][0]
        assert item["status"] == "ok"
        assert item["sha256"] == orig_sha
        v2_vec = v2.vector_for(item)
        assert v2_vec is not None
        assert np.allclose(v2_vec, orig_vec)
        assert not np.allclose(v2_vec, repl_vec)
    finally:
        await server.stop()
        store.close()
        sock_dir.cleanup()


async def test_r20_custom_path_reading_encoders_receive_pinned_fds_without_tmp_copies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R20: custom path-reading encoders receive pinned /proc/self/fd paths with 0 /tmp copies."""
    img = tmp_path / "scene.png"
    _write_png(img, (240, 20, 20))
    orig_img_bytes = img.read_bytes()
    orig_img_sha = hashlib.sha256(orig_img_bytes).hexdigest()

    repl_img = tmp_path / "repl.png"
    _write_png(repl_img, (20, 20, 240))
    repl_img_bytes = repl_img.read_bytes()

    doc = tmp_path / "story.txt"
    doc.write_text("original alpine meadow", encoding="utf-8")
    orig_doc_bytes = doc.read_bytes()
    orig_doc_sha = hashlib.sha256(orig_doc_bytes).hexdigest()
    repl_doc_bytes = b"replacement submarine trench"

    snap_tmp = tmp_path / "snap_tmp"
    snap_tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(snap_tmp))

    live_targets = {"image": (img, repl_img_bytes), "document": (doc, repl_doc_bytes)}

    class _PathReadingBatchBackend(StubImageBackend):
        def __init__(self) -> None:
            super().__init__(dim=32, model_id="path-reader-batch-v1", simulate_gpu=False)
            self.observed: list[tuple[str, Path]] = []

        def encode_modality_batch(
            self,
            modality: str,
            items: Sequence[tuple[str, Path, bytes]],
            *,
            pool: PoolMode = "mean",
            device: DeviceUsed = "cpu",
        ) -> tuple[dict[str, tuple[np.ndarray, list[UnitRecord]]], dict[str, str]] | None:
            _ = device
            if modality not in ("image", "document"):
                return None
            out: dict[str, tuple[np.ndarray, list[UnitRecord]]] = {}
            for key, decode_path, _ignored_raw in items:
                live_target, repl_b = live_targets[modality]
                staged = tmp_path / f"staged_{modality}.tmp"
                staged.write_bytes(repl_b)
                os.replace(staged, live_target)
                self.observed.append((modality, decode_path))
                disk_bytes = decode_path.read_bytes()
                if modality == "image":
                    vecs, _ = self.encode_image_bytes([(key, disk_bytes)], pool=pool)
                    vec = vecs[key]
                    text = ""
                else:
                    text = disk_bytes.decode("utf-8", errors="replace")
                    vec = self.encode_texts([text], pool=pool)[0]
                out[key] = (
                    vec,
                    [
                        UnitRecord(
                            unit_id=f"{decode_path}#{modality}=0",
                            kind=modality,
                            unit_index=0,
                            text=text,
                            vector=vec,
                        )
                    ],
                )
            return out, {}

    backend = _PathReadingBatchBackend()
    expected_img_vec = backend.encode_image_bytes([("k", orig_img_bytes)], pool="mean")[0]["k"]
    repl_img_vec = backend.encode_image_bytes([("k", repl_img_bytes)], pool="mean")[0]["k"]
    expected_doc_vec = backend.encode_texts(["original alpine meadow"], pool="mean")[0]
    repl_doc_vec = backend.encode_texts(["replacement submarine trench"], pool="mean")[0]
    assert not np.allclose(expected_img_vec, repl_img_vec)
    assert not np.allclose(expected_doc_vec, repl_doc_vec)

    store, _indexer, server, sock_dir, sock_path = _make_server(tmp_path / "db", backend)
    await server.start()
    try:
        aclient = AsyncMediaIndexClient(sock_path)
        emb = await aclient.embed_paths([str(img), str(doc)], binary=True)
        it_img, it_doc = emb.header["items"]
        assert it_img["status"] == "ok" and it_img["sha256"] == orig_img_sha
        assert it_doc["status"] == "ok" and it_doc["sha256"] == orig_doc_sha
        img_vec = emb.vector_for(it_img)
        doc_vec = emb.vector_for(it_doc)
        assert img_vec is not None and np.allclose(img_vec, expected_img_vec)
        assert doc_vec is not None and np.allclose(doc_vec, expected_doc_vec)

        # Restore original files and test search_paths as well.
        img.write_bytes(orig_img_bytes)
        doc.write_bytes(orig_doc_bytes)
        searched = await aclient.search_paths(
            [str(img), str(doc)], "original alpine meadow", top_k=5
        )
        assert searched["ok"] is True
        by_path = {h["path"]: h for h in searched["hits"]}
        assert set(by_path.keys()) == {str(img), str(doc)}
        assert by_path[str(img)]["sha256"] == orig_img_sha
        assert by_path[str(doc)]["sha256"] == orig_doc_sha
        assert "alpine" in (by_path[str(doc)]["snippet"] or "").lower()

        # Every custom encoder call received a pinned /proc/self/fd descriptor and 0 /tmp files.
        assert len(backend.observed) == 4
        live_resolved = {img.resolve(), doc.resolve()}
        for _mod, snap_path in backend.observed:
            assert snap_path not in live_resolved
            assert str(snap_path).startswith("/proc/self/fd/")
        assert list(snap_tmp.iterdir()) == []
    finally:
        await server.stop()
        store.close()
        sock_dir.cleanup()

    # Also verify single-item encode_modality receives a pinned FD with zero /tmp writes.
    doc.write_bytes(orig_doc_bytes)

    class _PathReadingSingleBackend(StubImageBackend):
        def __init__(self) -> None:
            super().__init__(dim=32, model_id="path-reader-single-v1", simulate_gpu=False)
            self.observed_path: Path | None = None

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
            if modality != "document":
                return None
            staged = tmp_path / "staged_single.tmp"
            staged.write_bytes(repl_doc_bytes)
            os.replace(staged, doc)
            self.observed_path = path
            text = path.read_text(encoding="utf-8")
            vec = self.encode_texts([text], pool=pool)[0]
            return vec, [
                UnitRecord(
                    unit_id=f"{path}#document=0",
                    kind="document",
                    unit_index=0,
                    text=text,
                    vector=vec,
                )
            ]

    s_backend = _PathReadingSingleBackend()
    s_store, _s_idx, s_srv, s_sd, s_sp = _make_server(tmp_path / "db_single", s_backend)
    await s_srv.start()
    try:
        s_client = AsyncMediaIndexClient(s_sp)
        s_emb = await s_client.embed_paths([str(doc)], binary=True)
        s_item = s_emb.header["items"][0]
        assert s_item["status"] == "ok" and s_item["sha256"] == orig_doc_sha
        s_vec = s_emb.vector_for(s_item)
        assert s_vec is not None
        assert np.allclose(s_vec, s_backend.encode_texts(["original alpine meadow"])[0])
        assert s_backend.observed_path is not None
        assert s_backend.observed_path != doc.resolve()
        assert str(s_backend.observed_path).startswith("/proc/self/fd/")
        assert list(snap_tmp.iterdir()) == []
    finally:
        await s_srv.stop()
        s_store.close()
        s_sd.cleanup()


async def test_r17_empty_txt_with_non_utf8_surrogate_basename_succeeds(tmp_path: Path) -> None:
    """R17: empty .txt with surrogate-escaped non-UTF-8 byte in basename encodes cleanly."""
    raw_dir = os.fsencode(tmp_path)
    bad_txt_bytes = raw_dir + b"/bad\xff.txt"
    with open(bad_txt_bytes, "wb"):
        pass
    bad_txt = os.fsdecode(bad_txt_bytes)
    empty_sha = hashlib.sha256(b"").hexdigest()

    backend = StubImageBackend(dim=32)
    store, _indexer, server, sock_dir, sock_path = _make_server(tmp_path / "db", backend)
    await server.start()
    try:
        aclient = AsyncMediaIndexClient(sock_path)
        inline_resp = await aclient.embed_paths([bad_txt], binary=False)
        assert inline_resp["ok"] is True
        it_inline = inline_resp["items"][0]
        assert it_inline["status"] == "ok"
        assert it_inline["path"] == bad_txt
        assert it_inline["sha256"] == empty_sha

        bin_resp = await aclient.embed_paths([bad_txt], binary=True)
        assert bin_resp.header["ok"] is True
        it_bin = bin_resp.header["items"][0]
        assert it_bin["status"] == "ok"
        assert it_bin["path"] == bad_txt
        assert it_bin["sha256"] == empty_sha
        bin_vec = bin_resp.vector_for(it_bin)
        assert bin_vec is not None
        assert np.allclose(it_inline["vector"], bin_vec)

        searched = await aclient.search_paths([bad_txt], "bad", top_k=5)
        assert searched["ok"] is True
        assert len(searched["hits"]) == 1
        assert searched["hits"][0]["path"] == bad_txt
    finally:
        await server.stop()
        store.close()
        sock_dir.cleanup()


async def test_r18_v1_default_vector_does_not_bypass_custom_batch_encoder_sharing_default_space(
    tmp_path: Path,
) -> None:
    """R18: v1 default audio row must not bypass a custom encode_modality_batch sharing space_id."""
    folder = tmp_path / "audio_shared"
    folder.mkdir()
    wav = folder / "melody.wav"
    _write_wav(wav, freq_hz=440.0, duration_s=0.2)

    class _CustomBatchSharedSpaceBackend(StubImageBackend):
        def __init__(self) -> None:
            super().__init__(dim=32, model_id="shared-default-v1", simulate_gpu=False)
            self.batch_calls = 0

        def encode_modality_batch(
            self,
            modality: str,
            items: Sequence[tuple[str, Path, bytes]],
            *,
            pool: PoolMode = "mean",
            device: DeviceUsed = "cpu",
        ) -> tuple[dict[str, tuple[np.ndarray, list[UnitRecord]]], dict[str, str]] | None:
            _ = device
            if modality != "audio":
                return None
            self.batch_calls += 1
            vec = self.encode_texts(["custom batch sentinel embedding"], pool=pool)[0]
            out: dict[str, tuple[np.ndarray, list[UnitRecord]]] = {}
            for key, decode_path, _ in items:
                out[key] = (
                    vec,
                    [
                        UnitRecord(
                            unit_id=f"{decode_path}#audio=0",
                            kind="audio",
                            unit_index=0,
                            start_sec=0.5,
                            end_sec=2.5,
                            text="Custom batch sentinel audio description",
                            vector=vec,
                        )
                    ],
                )
            return out, {}

    shared_store = MediaIndexStore(tmp_path / "shared_db" / "index.db")
    try:
        # 1) V1 indexes the WAV using the default pipeline under model_id='shared-default-v1'.
        v1_backend = StubImageBackend(dim=32, model_id="shared-default-v1", simulate_gpu=False)
        _, _idx1, srv1, sd1, sp1 = _make_server(tmp_path / "s1", v1_backend, store=shared_store)
        await srv1.start()
        try:
            c1 = AsyncMediaIndexClient(sp1)
            idx_resp = await c1.request({"cmd": "index_folders", "roots": [str(folder)]})
            assert idx_resp["ok"] is True
            assert idx_resp["indexed"] == 1
            v1_vecs = await c1.request({"cmd": "vectors"})
            v1_default_vec = np.asarray(v1_vecs["vectors"][str(wav.resolve())], dtype=np.float32)
        finally:
            await srv1.stop()
            sd1.cleanup()

        # 2) V2 runs with custom encode_modality_batch sharing the EXACT same default space_id.
        custom_backend = _CustomBatchSharedSpaceBackend()
        assert custom_backend.layout_space_id("mean") == v1_backend.layout_space_id("mean")
        expected_custom_vec = custom_backend.encode_texts(
            ["custom batch sentinel embedding"], pool="mean"
        )[0]
        assert not np.allclose(v1_default_vec, expected_custom_vec)

        _, _idx2, srv2, sd2, sp2 = _make_server(tmp_path / "s2", custom_backend, store=shared_store)
        await srv2.start()
        try:
            c2 = AsyncMediaIndexClient(sp2)
            emb = await c2.embed_paths([str(wav)], binary=True)
            item = emb.header["items"][0]
            assert item["status"] == "ok"
            assert custom_backend.batch_calls == 1
            vec = emb.vector_for(item)
            assert vec is not None
            assert np.allclose(vec, expected_custom_vec)
            assert not np.allclose(vec, v1_default_vec)

            searched = await c2.search_paths([str(wav)], "custom batch sentinel", top_k=5)
            assert searched["ok"] is True
            assert custom_backend.batch_calls == 2
            assert len(searched["hits"]) == 1
            assert searched["hits"][0]["time_range"] == [0.5, 2.5]
        finally:
            await srv2.stop()
            sd2.cleanup()
    finally:
        shared_store.close()


async def test_r22_single_image_ocr_exception_does_not_abort_search_paths_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R22: per-image OCR exception reports status='error' without aborting healthy siblings."""
    boom_img = tmp_path / "boom.png"
    good_img = tmp_path / "good.png"
    _write_png(boom_img, (235, 10, 10))
    _write_png(good_img, (220, 30, 30))
    boom_bytes = boom_img.read_bytes()

    def _flaky_ocr(raw_bytes: bytes, *args: Any, **kwargs: Any) -> Any:
        if raw_bytes == boom_bytes:
            raise RuntimeError("ocr backend crashed on image")
        return real_extract_image_ocr_unit(raw_bytes, *args, **kwargs)

    monkeypatch.setattr(indexer_mod, "extract_image_ocr_unit", _flaky_ocr)

    backend = StubImageBackend(dim=32)
    store, _indexer, server, sock_dir, sock_path = _make_server(tmp_path / "db", backend)
    await server.start()
    try:
        aclient = AsyncMediaIndexClient(sock_path)
        res = await aclient.search_paths([str(boom_img), str(good_img)], "red", top_k=10)
        assert res["ok"] is True
        hit_paths = [h["path"] for h in res["hits"]]
        assert hit_paths == [str(good_img)]
        assert len(res["statuses"]) == 1
        assert res["statuses"][0]["path"] == str(boom_img)
        assert res["statuses"][0]["status"] == "error"
        assert "ocr backend crashed on image" in res["statuses"][0]["error"]
    finally:
        await server.stop()
        store.close()
        sock_dir.cleanup()


async def test_r23_four_unchanged_corrupt_wav_copies_all_report_decode_error(
    tmp_path: Path,
) -> None:
    """R23: four identical corrupt WAV copies all report the decode error, not file-changed."""
    copies: list[Path] = []
    for i in range(4):
        p = tmp_path / f"corrupt_{i}.wav"
        p.write_bytes(b"RIFF_IDENTICAL_CORRUPT_WAV_PAYLOAD")
        copies.append(p)
    copy_strs = [str(p) for p in copies]

    backend = StubImageBackend(dim=32)
    store, _indexer, server, sock_dir, sock_path = _make_server(tmp_path / "db", backend)
    await server.start()
    try:
        aclient = AsyncMediaIndexClient(sock_path)
        emb = await aclient.embed_paths(copy_strs, binary=True)
        assert emb.header["ok"] is True
        assert emb.header["total_binary_bytes"] == 0
        assert len(emb.header["items"]) == 4
        for item in emb.header["items"]:
            assert item["status"] == "error"
            assert "Failed to decode audio file" in item["error"]
            assert "File changed during encoding" not in item["error"]

        searched = await aclient.search_paths(copy_strs, "corrupt", top_k=10)
        assert searched["ok"] is True
        assert searched["hits"] == []
        assert len(searched["statuses"]) == 4
        for st in searched["statuses"]:
            assert st["status"] == "error"
            assert "Failed to decode audio file" in st["error"]
            assert "File changed during encoding" not in st["error"]
    finally:
        await server.stop()
        store.close()
        sock_dir.cleanup()


async def test_r24_v2_max_persist_does_not_overwrite_v1_mean_unit_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R24: v2 max persist=True must never overwrite v1 mean unit metadata or scores."""
    folder = tmp_path / "audio_r24"
    folder.mkdir()
    wav = folder / "signal.wav"
    _write_wav(wav, freq_hz=440.0, duration_s=0.25)

    active_variant: dict[str, Any] = {
        "start_sec": 0.0,
        "end_sec": 0.25,
        "text": "alpha morning birdsong meadow",
    }
    extract_calls = 0

    def _variant_extract_audio(path: Path, *args: Any, **kwargs: Any) -> Any:
        nonlocal extract_calls
        extract_calls += 1
        units = real_extract_audio_units(path, *args, **kwargs)
        assert units
        return [
            replace(
                units[0],
                start_sec=float(active_variant["start_sec"]),
                end_sec=float(active_variant["end_sec"]),
                transcript=str(active_variant["text"]),
                caption="",
                document=str(active_variant["text"]),
            )
        ]

    monkeypatch.setattr(indexer_mod, "extract_audio_units", _variant_extract_audio)

    backend = StubImageBackend(dim=32)
    store, _indexer, server, sock_dir, sock_path = _make_server(tmp_path / "db", backend)
    await server.start()
    try:
        aclient = AsyncMediaIndexClient(sock_path)

        # 1) Index audio with v1 mean -> snippet A, time_range [0.0, 0.25].
        idx_res = await aclient.request(
            {"cmd": "index_folders", "roots": [str(folder)], "pool": "mean"}
        )
        assert idx_res["ok"] is True
        assert idx_res["indexed"] == 1
        assert extract_calls == 1

        v1_before = await aclient.request(
            {
                "cmd": "search",
                "query": "alpha morning",
                "pool": "mean",
                "mode": "semantic",
                "roots": [str(folder)],
            }
        )
        assert v1_before["ok"] is True
        assert len(v1_before["hits"]) == 1
        hit_before = v1_before["hits"][0]
        assert hit_before["time_range"] == [0.0, 0.25]
        assert "alpha morning birdsong meadow" in hit_before["snippet"]
        score_before = hit_before["score"]

        # 2) Run v2 search_paths(persist=True) with pool='max' producing snippet B & [0.1, 0.2].
        active_variant.update(
            {
                "start_sec": 0.1,
                "end_sec": 0.2,
                "text": "beta midnight thunderstorm echo",
            }
        )
        v2_max = await aclient.search_paths(
            [str(wav)],
            "beta midnight",
            pool="max",
            persist=True,
            top_k=5,
        )
        assert v2_max["ok"] is True
        assert extract_calls == 2
        assert len(v2_max["hits"]) == 1
        assert v2_max["hits"][0]["time_range"] == [0.1, 0.2]
        assert "beta" in v2_max["hits"][0]["snippet"].lower()

        # 3) Repeat v2 max search -> hits v2 persisted variant cache without re-extracting.
        v2_max_cached = await aclient.search_paths(
            [str(wav)],
            "beta midnight",
            pool="max",
            persist=False,
            top_k=5,
        )
        assert v2_max_cached["ok"] is True
        assert extract_calls == 2
        assert len(v2_max_cached["hits"]) == 1
        assert v2_max_cached["hits"][0]["time_range"] == [0.1, 0.2]
        assert "beta" in v2_max_cached["hits"][0]["snippet"].lower()

        # 4) v1 mean search STILL returns snippet A + [0.0, 0.25] with its exact original score.
        v1_after = await aclient.request(
            {
                "cmd": "search",
                "query": "alpha morning",
                "pool": "mean",
                "mode": "semantic",
                "roots": [str(folder)],
            }
        )
        assert v1_after["ok"] is True
        assert len(v1_after["hits"]) == 1
        hit_after = v1_after["hits"][0]
        assert hit_after["time_range"] == [0.0, 0.25]
        assert "alpha morning birdsong meadow" in hit_after["snippet"]
        assert hit_after["score"] == score_before

        # v1 FTS must also remain untouched (no snippet B leaked into v1 fts_units).
        v1_fts_beta = await aclient.request(
            {
                "cmd": "search",
                "query": "beta midnight",
                "pool": "mean",
                "mode": "fts",
                "roots": [str(folder)],
            }
        )
        assert v1_fts_beta["ok"] is True
        assert v1_fts_beta["hits"] == []
    finally:
        await server.stop()
        store.close()
        sock_dir.cleanup()


async def test_r25_v2_custom_encoder_default_space_does_not_replace_v1_file_vector(
    tmp_path: Path,
) -> None:
    """R25: v2 custom encoder sharing default space_id never replaces v1 file_vectors."""
    folder = tmp_path / "audio_r25"
    folder.mkdir()
    wav_one = folder / "one.wav"
    wav_two = folder / "two.wav"
    _write_wav(wav_one, freq_hz=440.0, duration_s=0.2)
    _write_wav(wav_two, freq_hz=880.0, duration_s=0.2)

    class _CustomSharedSpaceBackend(StubImageBackend):
        def __init__(self) -> None:
            super().__init__(dim=32, model_id="shared-default-r25", simulate_gpu=False)
            self.batch_calls = 0

        def encode_modality_batch(
            self,
            modality: str,
            items: Sequence[tuple[str, Path, bytes]],
            *,
            pool: PoolMode = "mean",
            device: DeviceUsed = "cpu",
        ) -> tuple[dict[str, tuple[np.ndarray, list[UnitRecord]]], dict[str, str]] | None:
            _ = device
            if modality != "audio":
                return None
            self.batch_calls += 1
            vec = self.encode_texts(["custom r25 sentinel vector"], pool=pool)[0]
            out: dict[str, tuple[np.ndarray, list[UnitRecord]]] = {}
            for key, decode_path, _ in items:
                out[key] = (
                    vec,
                    [
                        UnitRecord(
                            unit_id=f"{decode_path}#audio=0",
                            kind="audio",
                            unit_index=0,
                            start_sec=0.1,
                            end_sec=0.2,
                            text="custom r25 unit",
                            vector=vec,
                        )
                    ],
                )
            return out, {}

    shared_store = MediaIndexStore(tmp_path / "shared_db" / "index.db")
    try:
        v1_backend = StubImageBackend(dim=32, model_id="shared-default-r25", simulate_gpu=False)
        custom_backend = _CustomSharedSpaceBackend()
        assert custom_backend.layout_space_id("mean") == v1_backend.layout_space_id("mean")
        expected_custom_vec = custom_backend.encode_texts(
            ["custom r25 sentinel vector"], pool="mean"
        )[0]

        # 1) Index wav_one with v1 default encoder.
        _, _idx1, srv1, sd1, sp1 = _make_server(tmp_path / "s1", v1_backend, store=shared_store)
        await srv1.start()
        try:
            c1 = AsyncMediaIndexClient(sp1)
            # Only wav_one exists initially so we can test both v1-then-v2 and v2-then-v1.
            wav_two_bytes = wav_two.read_bytes()
            wav_two.unlink()
            idx_one = await c1.request(
                {"cmd": "index_folders", "roots": [str(folder)], "pool": "mean"}
            )
            assert idx_one["ok"] is True
            assert idx_one["indexed"] == 1
            v1_vecs_before = await c1.request({"cmd": "vectors", "pool": "mean"})
            v1_one_vec = np.asarray(
                v1_vecs_before["vectors"][str(wav_one.resolve())], dtype=np.float32
            )
            assert not np.allclose(v1_one_vec, expected_custom_vec)
        finally:
            await srv1.stop()
            sd1.cleanup()

        # 2) Run v2 embed_paths(persist=True) with custom encoder on wav_one AND new wav_two.
        wav_two.write_bytes(wav_two_bytes)
        _, _idx2, srv2, sd2, sp2 = _make_server(tmp_path / "s2", custom_backend, store=shared_store)
        await srv2.start()
        try:
            c2 = AsyncMediaIndexClient(sp2)
            emb = await c2.embed_paths(
                [str(wav_one), str(wav_two)], persist=True, pool="mean", binary=True
            )
            assert custom_backend.batch_calls == 1
            for item in emb.header["items"]:
                assert item["status"] == "ok"
                vec = emb.vector_for(item)
                assert vec is not None
                assert np.allclose(vec, expected_custom_vec)

            # Second v2 call hits the persisted v2 variant cache without re-encoding.
            emb_cached = await c2.embed_paths(
                [str(wav_one), str(wav_two)], persist=False, pool="mean", binary=True
            )
            assert custom_backend.batch_calls == 1
            for item in emb_cached.header["items"]:
                assert item["status"] == "ok"
                vec = emb_cached.vector_for(item)
                assert vec is not None
                assert np.allclose(vec, expected_custom_vec)
        finally:
            await srv2.stop()
            sd2.cleanup()

        # 3) Back on v1 default backend: wav_one STILL has its original v1 vector, wav_two is
        # NOT falsely present in v1 vectors, and v1 index_folders indexes wav_two cleanly!
        _, _idx3, srv3, sd3, sp3 = _make_server(tmp_path / "s3", v1_backend, store=shared_store)
        await srv3.start()
        try:
            c3 = AsyncMediaIndexClient(sp3)
            v1_vecs_mid = await c3.request({"cmd": "vectors", "pool": "mean"})
            assert str(wav_one.resolve()) in v1_vecs_mid["vectors"]
            assert str(wav_two.resolve()) not in v1_vecs_mid["vectors"]
            assert np.allclose(
                np.asarray(v1_vecs_mid["vectors"][str(wav_one.resolve())], dtype=np.float32),
                v1_one_vec,
            )

            idx_two = await c3.request(
                {"cmd": "index_folders", "roots": [str(folder)], "pool": "mean"}
            )
            assert idx_two["ok"] is True
            assert idx_two["skipped"] == 1
            assert idx_two["indexed"] == 1

            v1_vecs_after = await c3.request({"cmd": "vectors", "pool": "mean"})
            assert np.allclose(
                np.asarray(v1_vecs_after["vectors"][str(wav_one.resolve())], dtype=np.float32),
                v1_one_vec,
            )
            v1_two_vec = np.asarray(
                v1_vecs_after["vectors"][str(wav_two.resolve())], dtype=np.float32
            )
            assert not np.allclose(v1_two_vec, expected_custom_vec)
        finally:
            await srv3.stop()
            sd3.cleanup()
    finally:
        shared_store.close()


async def test_r26_zero_tmp_writes_and_emfile_not_cached_as_source_file_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R26: media indexing writes zero /tmp files and does not cache transient EMFILE failures."""
    folder = tmp_path / "audio_r26"
    folder.mkdir()
    wav = folder / "valid.wav"
    _write_wav(wav, freq_hz=440.0, duration_s=0.2)

    snap_tmp = tmp_path / "snap_tmp"
    snap_tmp.mkdir()

    real_open_regular = open_regular_file_fd
    inject_emfile = True

    def _faulty_open_regular(*args: Any, **kwargs: Any) -> int:
        if inject_emfile:
            raise OSError(errno.EMFILE, "Too many open files")
        return real_open_regular(*args, **kwargs)

    backend = StubImageBackend(dim=32)
    store, _indexer, server, sock_dir, sock_path = _make_server(tmp_path / "db", backend)
    monkeypatch.setattr(tempfile, "tempdir", str(snap_tmp))
    monkeypatch.setattr(indexer_mod, "open_regular_file_fd", _faulty_open_regular)
    await server.start()
    try:
        aclient = AsyncMediaIndexClient(sock_path)
        resolved_str = str(wav.resolve())

        # Run 1: transient EMFILE fails run 1 without caching file_failures and writes 0 /tmp.
        run1 = await aclient.request({"cmd": "index_folders", "roots": [str(folder)]})
        assert run1["ok"] is True
        assert run1["indexed"] == 0
        assert run1["failed"] == 1
        assert run1["failed_files"] == 0
        assert resolved_str in run1["errors"]
        assert "Too many open files" in run1["errors"][resolved_str]
        assert store.get_file_failure(resolved_str, backend.layout_space_id("mean")) is None
        assert list(snap_tmp.iterdir()) == []

        # Run 2: descriptors recover -> valid WAV is indexed with ZERO /tmp files written.
        inject_emfile = False
        run2 = await aclient.request({"cmd": "index_folders", "roots": [str(folder)]})
        assert run2["ok"] is True
        assert run2["indexed"] == 1
        assert run2["skipped"] == 0
        assert run2["failed"] == 0
        assert run2["failed_files"] == 0
        assert list(snap_tmp.iterdir()) == []

        vecs = await aclient.request({"cmd": "vectors"})
        assert vecs["ok"] is True
        assert resolved_str in vecs["vectors"]
        assert len(vecs["vectors"][resolved_str]) == 32
    finally:
        await server.stop()
        store.close()
        sock_dir.cleanup()


async def test_r27_v1_whitespace_text_not_promoted_to_shared_v2_cache(
    tmp_path: Path,
) -> None:
    """R27: persisting a v1-indexed whitespace text file preserves filename provenance."""
    folder = tmp_path / "docs_r27"
    folder.mkdir()
    birds = folder / "birds.txt"
    birds.write_text("   \n\t  ", encoding="utf-8")

    unindexed_dir = tmp_path / "other_r27"
    unindexed_dir.mkdir()
    earthquakes = unindexed_dir / "earthquakes.txt"
    earthquakes.write_text("   \n\t  ", encoding="utf-8")

    backend = StubImageBackend(dim=32)
    for use_need_units in (False, True):
        db_dir = tmp_path / f"db_{int(use_need_units)}"
        store, _indexer, server, sock_dir, sock_path = _make_server(db_dir, backend)
        await server.start()
        try:
            aclient = AsyncMediaIndexClient(sock_path)
            idx = await aclient.request({"cmd": "index_folders", "roots": [str(folder)]})
            assert idx["ok"] is True
            assert idx["indexed"] == 1

            if use_need_units:
                scored = await aclient.request(
                    {
                        "cmd": "score_paths",
                        "query": "birds",
                        "paths": [str(birds)],
                        "persist": True,
                    }
                )
                assert scored["ok"] is True
            else:
                emb1 = await aclient.request(
                    {"cmd": "embed_paths", "paths": [str(birds)], "persist": True}
                )
                assert emb1["ok"] is True

            emb_birds = await aclient.request(
                {"cmd": "embed_paths", "paths": [str(birds)], "persist": False}
            )
            emb_quakes = await aclient.request(
                {"cmd": "embed_paths", "paths": [str(earthquakes)], "persist": True}
            )
            assert emb_birds["ok"] is True
            assert emb_quakes["ok"] is True
            birds_vec = np.asarray(emb_birds["items"][0]["vector"], dtype=np.float32)
            quakes_vec = np.asarray(emb_quakes["items"][0]["vector"], dtype=np.float32)
            assert not np.allclose(birds_vec, quakes_vec)
            expected_quakes = np.asarray(
                backend.encode_texts(["earthquakes.txt"])[0], dtype=np.float32
            )
            expected_quakes = expected_quakes / np.linalg.norm(expected_quakes)
            assert np.allclose(quakes_vec, expected_quakes, atol=1e-5)
        finally:
            await server.stop()
            store.close()
            sock_dir.cleanup()


def test_r28_v2_variant_reads_use_single_sql_snapshot(tmp_path: Path) -> None:
    """R28: get_v2_variant_vector and load_v2_variant_units each execute one SQL statement."""
    db_path = tmp_path / "r28.sqlite"
    writer = MediaIndexStore(db_path)
    reader = MediaIndexStore(db_path)
    try:
        sha = "a" * 64
        space = "stub:default:mean"
        ext = "text|v1|pool=mean"
        v1_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        v2_vec = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        writer.upsert_v2_variant(
            sha256=sha,
            layout_space_id=space,
            extraction_key=ext,
            vector=v1_vec,
            units=[
                UnitRecord(unit_id="p#u0", kind="text", unit_index=0, text="one", vector=v1_vec)
            ],
            source_path="/tmp/p.txt",
            model_id="stub",
            representation="single",
            decode_fallback=False,
        )

        queries: list[str] = []
        reader._conn.set_trace_callback(queries.append)

        got_vec = reader.get_v2_variant_vector(
            sha256=sha, layout_space_id=space, extraction_key=ext
        )
        assert got_vec is not None
        assert np.allclose(got_vec[0], v1_vec)
        assert got_vec[1] == 1
        assert len(queries) == 1, f"expected 1 SQL statement, saw {queries}"

        queries.clear()
        got_units = reader.load_v2_variant_units(
            sha256=sha, layout_space_id=space, extraction_key=ext, path="/tmp/p.txt"
        )
        assert got_units is not None
        assert np.allclose(got_units[0], v1_vec)
        assert len(got_units[1]) == 1
        assert got_units[1][0].vector is not None
        assert np.allclose(got_units[1][0].vector, v1_vec)
        assert len(queries) == 1, f"expected 1 SQL statement, saw {queries}"

        writer.upsert_v2_variant(
            sha256=sha,
            layout_space_id=space,
            extraction_key=ext,
            vector=v2_vec,
            units=[
                UnitRecord(unit_id="p#u0", kind="text", unit_index=0, text="a", vector=v2_vec),
                UnitRecord(unit_id="p#u1", kind="text", unit_index=1, text="b", vector=v2_vec),
            ],
            source_path="/tmp/p.txt",
            model_id="stub",
            representation="single",
            decode_fallback=False,
        )
        got_vec2 = reader.get_v2_variant_vector(
            sha256=sha, layout_space_id=space, extraction_key=ext
        )
        assert got_vec2 is not None
        assert np.allclose(got_vec2[0], v2_vec)
        assert got_vec2[1] == 2
        got_units2 = reader.load_v2_variant_units(
            sha256=sha, layout_space_id=space, extraction_key=ext, path="/tmp/p.txt"
        )
        assert got_units2 is not None
        assert np.allclose(got_units2[0], v2_vec)
        assert len(got_units2[1]) == 2
    finally:
        reader.close()
        writer.close()


async def test_semantic_scores_ignore_filename_and_fts(tmp_path: Path) -> None:
    backend = StubImageBackend(dim=32, simulate_gpu=False)
    store, indexer, server, sock_dir, _ = _make_server(tmp_path, backend)
    try:
        root = tmp_path / "images"
        paths = [str(root / name) for name in ("match.png", "unrelated.png")]
        for path in paths:
            _write_png(Path(path), (31, 92, 45))
        await indexer.index_folders([str(root)], device="cpu")
        expected = (await indexer.score_paths(paths, ["match"]))["items"][0]["scores"][0]
        for cmd in ("search", "search_paths"):
            result = await server.dispatch_raw(
                json.dumps(
                    {"cmd": cmd, "mode": "semantic", "paths": paths, "query": "match"}
                ).encode()
            )
            assert {hit["path"] for hit in result["hits"]} == set(paths)
            assert all(
                hit["score"] == pytest.approx(expected, abs=1e-6) for hit in result["hits"]
            ), result
    finally:
        store.close()
        sock_dir.cleanup()


async def test_catalog_layout_socket(tmp_path: Path) -> None:
    backend = StubImageBackend(dim=16, simulate_gpu=False)
    store, indexer, server, sock_dir, sock = _make_server(tmp_path, backend)
    await server.start()
    try:
        client = AsyncMediaIndexClient(sock)
        sync = MediaIndexClient(sock)
        root = tmp_path / "catalog"
        paths = [str(root / f"{i}.png") for i in range(4)]
        for i, path in enumerate(paths):
            _write_png(Path(path), (90 * i % 255, 10, 60))
        await indexer.index_folders([str(root)], device="cpu")
        active = backend.layout_space_id("mean")
        other = "wd-eva02:vision:v1:mean"

        def put(path: str, vector: np.ndarray) -> None:
            file = Path(path)
            store.upsert_indexed_file(
                path=path,
                root_path=str(root),
                size=file.stat().st_size,
                mtime_ns=file.stat().st_mtime_ns,
                digest=hashlib.sha256(file.read_bytes()).hexdigest(),
                kind="image",
                width=16,
                height=16,
                layout_space_id=other,
                vector=vector,
            )

        for i, path in enumerate(paths[:3]):
            put(path, np.eye(3)[i])
        spaces = await client.list_spaces(roots=[str(root)])
        assert spaces["protocol_version"] == 2
        assert spaces["spaces"] == [
            {"space_id": active, "dim": 16, "count": 4, "supports_text": True},
            {"space_id": other, "dim": 3, "count": 3, "supports_text": False},
        ]
        assert not (await asyncio.to_thread(sync.list_spaces, [str(tmp_path / "catalog2")]))[
            "spaces"
        ]
        assert list(store.get_vectors_for_space(other, paths=paths[1:])) == paths[1:3]
        weights = {other: 3.0, active: 1.0}
        mixed = await client.vectors(space_weights=weights)
        assert mixed["dim"] == 19 and list(mixed["vectors"]) == paths[:3]
        assert mixed["layout_space_id"] == f"mix:0.2500*{active}+0.7500*{other}"
        # A mix of spaces has no single model, and `other` holds no stored model record.
        assert mixed["model_id"] is None
        assert (await client.vectors(layout_space_id=other))["model_id"] is None
        np.testing.assert_allclose(mixed["vectors"][paths[0]][-3:], [np.sqrt(0.75), 0, 0])
        binary = await asyncio.to_thread(sync.vectors_binary, space_weights=weights)
        assert binary.header["model_id"] is None
        for item in binary.header["items"]:
            vec = binary.vector_for(item)
            assert vec is not None
            np.testing.assert_allclose(vec, mixed["vectors"][item["path"]])
        selected = await client.embed_paths(paths, layout_space_id=other)
        assert selected["items"][0]["vector"] == [1.0, 0.0, 0.0]
        assert selected["items"][3]["status"] == "incompatible_space"
        result = await client.embed_paths(paths, space_weights=weights, binary=True)
        first = result.header["items"][0]
        assert first["space_id"] == mixed["layout_space_id"]
        vec = result.vector_for(first)
        assert vec is not None
        np.testing.assert_allclose(vec, mixed["vectors"][paths[0]])
        subset = await client.project_manifold(paths[1:3], method="pca_3d", space_weights=weights)
        assert subset["paths"] == paths[1:3]
        layout = await client.project_manifold(method="pca_3d", space_weights=weights)
        assert not layout["cache_hit"] and layout["device_used"] == "cpu"
        assert layout["paths"] == paths[:3] and np.shape(layout["coords"]) == (3, 3)
        hit = await asyncio.to_thread(
            sync.project_manifold,
            paths[::-1],
            method="pca_3d",
            space_weights={active: 1.0, other: 3.0},
        )
        assert hit == {**layout, "cache_hit": True}
        forced = await client.project_manifold(
            method="pca_3d", space_weights=weights, force_refit=True
        )
        assert not forced["cache_hit"]
        put(paths[0], np.array([0.0, 1.0, 0.0]))
        assert not (await client.project_manifold(method="pca_3d", space_weights=weights))[
            "cache_hit"
        ]
        delta = await client.vectors(space_weights=weights, since=mixed["cursor"])
        assert list(delta["vectors"]) == paths[:1]
        for solver in ("ridge", "centroid"):
            axis = await client.exemplar_axis(
                paths[:1], paths[1:2], space_weights=weights, solver=solver
            )
            assert len(axis["direction"]) == 19 and axis["scores"][0] > axis["scores"][1]
        default = await asyncio.to_thread(sync.exemplar_axis, paths[:1], paths[1:2])
        assert default["space_weights"] == {active: 1.0}
        _write_png(Path(paths[0]), (1, 1, 1))
        stale = await client.embed_paths(paths[:1], space_weights=weights)
        assert stale["items"][0]["status"] == "incompatible_space"
    finally:
        await server.stop()
        store.close()
        sock_dir.cleanup()


_FOREIGN_MODEL_ID = "registry:5000/org/model"
_FOREIGN_SPACE = f"{_FOREIGN_MODEL_ID}:single_vector:v1:mean"


def _store_foreign_space_image(store: MediaIndexStore, image: Path) -> None:
    """Index ``image`` only in a stored space whose id is not its model id."""
    _write_png(image, (40, 80, 120))
    store.upsert_indexed_file(
        path=str(image),
        root_path=str(image.parent),
        size=image.stat().st_size,
        mtime_ns=image.stat().st_mtime_ns,
        digest=hashlib.sha256(image.read_bytes()).hexdigest(),
        kind="image",
        width=16,
        height=16,
        layout_space_id=_FOREIGN_SPACE,
        vector=np.array([1.0, 0.0, 0.0]),
        units=[UnitRecord(unit_id="a#0", kind="image", unit_index=0)],
        model_id=_FOREIGN_MODEL_ID,
        representation="single_vector",
    )


def test_selected_space_reports_its_stored_model_id(tmp_path: Path) -> None:
    backend = StubImageBackend(dim=16, simulate_gpu=False)
    store, indexer, _, sock_dir, _ = _make_server(tmp_path, backend)
    try:
        _store_foreign_space_image(store, tmp_path / "catalog" / "a.png")
        assert indexer.vectors(layout_space_id=_FOREIGN_SPACE)["model_id"] == _FOREIGN_MODEL_ID
        assert indexer.vectors(space_weights={_FOREIGN_SPACE: 1.0})["model_id"] is None
        active = backend.layout_space_id("mean")
        assert indexer.vectors(layout_space_id=active)["model_id"] == backend.model_id
    finally:
        store.close()
        sock_dir.cleanup()


async def test_embedding_selected_space_carries_its_model_id(tmp_path: Path) -> None:
    """The spec built for a selected space names its model, not the space id."""
    backend = StubImageBackend(dim=16, simulate_gpu=False)
    store, indexer, _, sock_dir, _ = _make_server(tmp_path, backend)
    try:
        image = tmp_path / "catalog" / "a.png"
        _store_foreign_space_image(store, image)
        checks = list(enumerate(indexer_mod._inspect_and_hash_paths([str(image)])))
        specs = indexer.embedding_space_specs("mean")

        async def model_ids(
            layout_space_id: str | None = None, weights: dict[str, float] | None = None
        ) -> set[str]:
            _, errors, _, selected = await indexer._embed_selected(
                checks, specs, "mean", "cpu", False, layout_space_id, weights
            )
            assert not errors
            return {spec.model_id for spec in selected.values()}

        assert await model_ids(_FOREIGN_SPACE) == {_FOREIGN_MODEL_ID}
        # The active space has no stored record yet; its spec still names the backend model.
        assert await model_ids(backend.layout_space_id("mean")) == {backend.model_id}
        # A weighted mix has no single model.
        assert await model_ids(weights={_FOREIGN_SPACE: 1.0}) == {""}
    finally:
        store.close()
        sock_dir.cleanup()


async def test_space_persisted_without_unit_records_reports_its_model_id(tmp_path: Path) -> None:
    old = StubImageBackend(dim=16, model_id=_FOREIGN_MODEL_ID, simulate_gpu=False)
    store, indexer, _, sock_dir, _ = _make_server(tmp_path, old)
    later_dir: tempfile.TemporaryDirectory[str] | None = None
    try:
        image = tmp_path / "catalog" / "a.png"
        _write_png(image, (40, 80, 120))
        await indexer.embed_images([str(image)], persist=True)
        space = old.layout_space_id("mean")
        assert not store.load_unit_vectors(layout_space_id=space)
        new = StubImageBackend(dim=16, model_id="new", simulate_gpu=False)
        _, later, _, later_dir, _ = _make_server(tmp_path / "later", new, store=store)
        assert later.vectors(layout_space_id=space)["model_id"] == old.model_id
    finally:
        store.close()
        sock_dir.cleanup()
        if later_dir is not None:
            later_dir.cleanup()


def test_file_vectors_model_id_migration_backfills_spaces_their_unit_records_name(
    tmp_path: Path,
) -> None:
    import sqlite3

    db_path = tmp_path / "legacy.db"
    store = MediaIndexStore(db_path)
    one, unknown, hybrid, split = (
        "m:1:single_vector:v1:mean",
        "m2:single_vector:v1:mean",
        "s:single_vector:v1:mean",
        "t:single_vector:v1:mean",
    )

    def put(name: str, space: str, model_id: str, *, units: bool) -> None:
        path = str(tmp_path / name)
        store.upsert_indexed_file(
            path=path,
            root_path=str(tmp_path),
            size=1,
            mtime_ns=1,
            digest=f"sha-{name}",
            kind="image",
            width=4,
            height=4,
            layout_space_id=space,
            vector=np.ones(4, dtype=np.float32),
            units=[UnitRecord(unit_id=f"{path}#0", kind="image", unit_index=0)] if units else (),
            model_id=model_id,
        )

    put("with_units.png", one, "m:1", units=True)
    put("embed_only.png", one, "m:1", units=False)  # its space's unit records name the model
    put("orphan.png", unknown, "m2", units=False)  # no unit records anywhere in its space
    # Before hybrids had spaces of their own, one wrote into its layout backend's space.
    put("hybrid.png", hybrid, "r+s", units=True)
    put("t.png", split, "t", units=True)
    put("rt.png", split, "r+t", units=True)  # the space's records disagree
    store.close()
    with contextlib.closing(sqlite3.connect(db_path)) as conn, conn:
        # The schema before file_vectors held a model id.
        conn.execute("DROP INDEX idx_vectors_space_model")
        conn.execute("ALTER TABLE file_vectors DROP COLUMN model_id")
        before = conn.execute("SELECT path, updated_at FROM file_vectors").fetchall()

    def stored() -> dict[str, str | None]:
        with contextlib.closing(sqlite3.connect(db_path)) as conn:
            rows = conn.execute("SELECT path, model_id FROM file_vectors").fetchall()
        return {Path(path).name: model_id for path, model_id in rows}

    expected = {
        "with_units.png": "m:1",
        "embed_only.png": "m:1",
        "orphan.png": None,
        "hybrid.png": None,
        "t.png": None,
        "rt.png": None,
    }
    for _ in range(2):  # the second open finds the column and changes nothing
        upgraded = MediaIndexStore(db_path)
        try:
            assert upgraded.layout_space_model_id(one) == "m:1"
            assert upgraded.layout_space_model_id(unknown) is None
            assert upgraded.layout_space_model_id(hybrid) is None
            assert upgraded.layout_space_model_id(split) is None
        finally:
            upgraded.close()
        assert stored() == expected
    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        # Backfilling provenance leaves the vectors as they were, so clients refetch nothing.
        assert conn.execute("SELECT path, updated_at FROM file_vectors").fetchall() == before
    store = MediaIndexStore(db_path)
    try:
        put("rt.png", split, "t", units=False)
        assert store.layout_space_model_id(split) == "t"  # rows that record none are left out
        put("t.png", split, "u", units=False)
        assert store.layout_space_model_id(split) is None  # its rows name different models
    finally:
        store.close()


async def test_query_and_document_prompts(tmp_path: Path) -> None:
    prompts: list[str | None] = []

    class PromptBackend(StubImageBackend):
        def encode_texts(
            self,
            texts: Sequence[str],
            *,
            pool: PoolMode = "mean",
            device: DeviceUsed = "cpu",
            instruction: str | None = None,
        ) -> np.ndarray:
            prompts.append(instruction)
            return super().encode_texts(texts, pool=pool, device=device)

    store, _, server, sock_dir, sock = _make_server(tmp_path, PromptBackend(simulate_gpu=False))
    await server.start()
    try:
        client = AsyncMediaIndexClient(sock)
        document = tmp_path / "note.txt"
        document.write_text("sample")
        await client.embed_paths([str(document)])
        assert prompts == ["Represent the user's input."]
        await client.embed_text(["q"], instruction="custom")
        image = tmp_path / "a.png"
        _write_png(image, (10, 20, 30))
        scored = await client.score_paths([str(image)], "q", instruction="retrieve")
        v = (await client.embed_paths([str(image)]))["items"][0]["vector"]
        q = (await client.embed_text(["q"]))["vectors"][0]
        expected = (np.dot(v, q) + 1) / 2
        assert scored["items"][0]["scores"][0] == pytest.approx(expected, abs=1e-6)
        assert prompts[-3:] == ["custom", "retrieve", None]
    finally:
        await server.stop()
        store.close()
        sock_dir.cleanup()


async def test_layout_validation(tmp_path: Path) -> None:
    store, _, server, sock_dir, _ = _make_server(tmp_path, StubImageBackend(simulate_gpu=False))
    try:
        for payload in [
            {"cmd": "project_manifold", "method": []},
            {"cmd": "project_manifold", "params": {"perplexity": False}},
            {"cmd": "project_manifold", "space_weights": {"x": 0}},
            {"cmd": "vectors", "layout_space_id": "x", "space_weights": {"x": 1}},
            {"cmd": "exemplar_axis", "positive_paths": [], "negative_paths": ["q"]},
            {"cmd": "list_spaces", "roots": 42},
            {"cmd": "score_paths", "paths": [], "queries": [], "instruction": 43},
        ]:
            res = await server.dispatch_raw(json.dumps(payload).encode())
            assert res["protocol_version"] == 2 and res["error"]["code"] == "invalid_request", res
    finally:
        store.close()
        sock_dir.cleanup()


async def test_projection_respects_gpu_lease_and_refit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Probe:
        def driver_vram_free_bytes(self) -> int:
            return 10 << 30

    store, indexer, _, sock_dir, _ = _make_server(tmp_path, StubImageBackend(simulate_gpu=True))
    gpu = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=lambda: None,
        is_gpu_resident=lambda: False,
        vram_probe=Probe(),
    )
    indexer.gpu = gpu

    def fit(
        x: np.ndarray, method: str, params: dict[str, Any], device: DeviceUsed, *, device_index: int
    ) -> tuple[np.ndarray, float, DeviceUsed]:
        assert method == "tsne_3d" and params["perplexity"] == 30
        return np.zeros((len(x), 3)), 1.0, device

    monkeypatch.setattr(indexer_mod, "project_manifold", fit)
    try:
        root = tmp_path / "data"
        for i in range(3):
            _write_png(root / f"{i}.png", (10, i, 1))
        await indexer.index_folders([str(root)], device="cpu")
        assert (await indexer.project_manifold())["device_used"] == "gpu"
        await gpu.evict_if_idle(client="test", wait_s=1, ttl_s=30)
        with pytest.raises(ProtocolError) as error:
            await indexer.project_manifold(device="gpu")
        assert error.value.code == "gpu_yield_blocked"
        refitted = await indexer.project_manifold(force_refit=True)
        assert refitted["device_used"] == "cpu"
        assert (await indexer.project_manifold()) == {**refitted, "cache_hit": True}
    finally:
        store.close()
        sock_dir.cleanup()


async def test_gpu_only_backend_still_fits_layouts_on_the_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fit(
        x: np.ndarray, method: str, params: dict[str, Any], device: DeviceUsed, *, device_index: int
    ) -> tuple[np.ndarray, float, DeviceUsed]:
        return np.zeros((len(x), 3)), 1.0, device

    monkeypatch.setattr(indexer_mod, "project_manifold", fit)

    class Probe:
        def driver_vram_free_bytes(self) -> int:
            return 10 << 30

    store, indexer, _, sock_dir, _ = _make_server(tmp_path, StubImageBackend(simulate_gpu=True))
    gpu = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=lambda: None,
        is_gpu_resident=lambda: False,
        supports_cpu=False,
        vram_probe=Probe(),
    )
    indexer.gpu = gpu
    try:
        root = tmp_path / "data"
        for i in range(3):
            _write_png(root / f"{i}.png", (10, i, 1))
        await indexer.index_folders([str(root)])
        # A layout fit never runs the embedding model, so PCA stays on the CPU and t-SNE may
        # fall back to it under a lease.
        assert (await indexer.project_manifold(method="pca_3d"))["device_used"] == "cpu"
        await gpu.evict_if_idle(client="test", wait_s=1, ttl_s=30)
        assert (await indexer.project_manifold(force_refit=True))["device_used"] == "cpu"
        # Indexing on the CPU is refused before anything is queued or recorded as failed.
        with pytest.raises(ProtocolError) as error:
            await indexer.index_folders([str(root)], device="cpu")
        assert error.value.code == "invalid_request"
        assert store.list_file_failures() == {}
    finally:
        store.close()
        sock_dir.cleanup()


async def test_selected_embedding_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    backend = StubImageBackend(dim=16)
    store, indexer, _, sock_dir, _ = _make_server(tmp_path, backend)
    try:
        p = tmp_path / "image.png"
        _write_png(p, (100, 0, 0))
        old = hashlib.sha256(p.read_bytes()).hexdigest()
        store.upsert_indexed_file(
            path=str(p),
            root_path=str(tmp_path),
            size=p.stat().st_size,
            mtime_ns=p.stat().st_mtime_ns,
            digest=old,
            kind="image",
            width=16,
            height=16,
            layout_space_id="other",
            vector=np.array([0.0, 1.0]),
        )
        inspect = indexer_mod._inspect_and_hash_paths

        def swap(paths: list[str]) -> list[indexer_mod._PathCheck]:
            checks = inspect(paths)
            _write_png(p, (0, 100, 0))
            return checks

        monkeypatch.setattr(indexer_mod, "_inspect_and_hash_paths", swap)
        weights = {"other": 1.0, backend.layout_space_id("mean"): 1.0}
        reply = await indexer.embed_paths([str(p)], space_weights=weights)
        assert isinstance(reply, dict)
        assert reply["items"][0]["status"] == "incompatible_space"
    finally:
        store.close()
        sock_dir.cleanup()


async def test_selected_document_preserves_unit_count(tmp_path: Path) -> None:
    backend = StubImageBackend(dim=16)
    store, indexer, _, sock_dir, _ = _make_server(tmp_path, backend)
    try:
        root = tmp_path / "docs"
        root.mkdir()
        p = root / "note.txt"
        p.write_text("alpha beta gamma delta. " * 600)
        await indexer.index_folders([str(root)], device="cpu")
        plain = await indexer.embed_paths([str(p)])
        selected = await indexer.embed_paths(
            [str(p)], layout_space_id=backend.layout_space_id("mean")
        )
        assert isinstance(plain, dict) and isinstance(selected, dict)
        assert selected["items"][0]["unit_count"] == plain["items"][0]["unit_count"] > 1
        # Reopen a database with the pre-layout schema before another space rewrites units.
        store.close()
        import sqlite3

        with sqlite3.connect(tmp_path / "index.db") as legacy:
            legacy.execute("DROP TABLE manifold_layouts")
            legacy.execute("ALTER TABLE file_vectors DROP COLUMN unit_count")
        legacy.close()
        store = MediaIndexStore(tmp_path / "index.db")
        _, second, _, other_dir, _ = _make_server(
            tmp_path,
            StubImageBackend(dim=16, model_id="other"),
            document_options=DocumentExtractionOptions(
                max_chunk_chars=50000, chunk_overlap_chars=0
            ),
            store=store,
        )
        other_dir.cleanup()
        await second.index_folders([str(root)], device="cpu")
        original = await second.embed_paths(
            [str(p)], layout_space_id=backend.layout_space_id("mean")
        )
        assert isinstance(original, dict)
        assert original["items"][0]["unit_count"] == plain["items"][0]["unit_count"]
    finally:
        store.close()
        sock_dir.cleanup()


async def test_manifold_2d_and_modality_alignment_rpc(tmp_path: Path) -> None:
    backend = StubImageBackend(dim=16)
    store, _, server, sock_dir, sock_path = _make_server(tmp_path, backend)
    space_id = backend.layout_space_id("mean")
    rng = np.random.default_rng(7)
    root = tmp_path / "mixed"
    root.mkdir()
    img_paths: list[str] = []
    vid_paths: list[str] = []
    for i in range(40):
        p = root / f"img_{i:02d}.png"
        p.write_bytes(b"img")
        v = rng.normal(scale=0.1, size=16).astype(np.float32)
        v[0] += 1.0
        v[2] += 0.4 if i % 2 == 0 else -0.4
        v /= np.linalg.norm(v)
        store.upsert_indexed_file(
            path=str(p),
            root_path=str(root),
            size=3,
            mtime_ns=1,
            digest=f"img{i}",
            kind="image",
            width=16,
            height=16,
            layout_space_id=space_id,
            vector=v,
        )
        img_paths.append(str(p))
    for i in range(16):
        p = root / f"vid_{i:02d}.mp4"
        p.write_bytes(b"vid")
        v = rng.normal(scale=0.05, size=16).astype(np.float32)
        v[1] += 1.0
        v[2] += 0.2 if i % 2 == 0 else -0.2
        v /= np.linalg.norm(v)
        store.upsert_indexed_file(
            path=str(p),
            root_path=str(root),
            size=3,
            mtime_ns=1,
            digest=f"vid{i}",
            kind="video",
            width=16,
            height=16,
            layout_space_id=space_id,
            vector=v,
        )
        vid_paths.append(str(p))

    await server.start()
    try:
        client = AsyncMediaIndexClient(sock_path)
        hello = await client.hello()
        assert "manifold_2d" in hello["capabilities"]
        assert "modality_alignment" in hello["capabilities"]

        # 2D manifold fits, caches, and retrieves exact (N, 2) coordinates.
        first = await client.project_manifold(
            roots=[str(root)], method="pca_2d", align_modalities=True
        )
        assert first["cache_hit"] is False
        assert len(first["coords"]) == 56 and all(len(c) == 2 for c in first["coords"])
        cached = await client.project_manifold(
            roots=[str(root)], method="pca_2d", align_modalities=True
        )
        assert cached["cache_hit"] is True
        assert cached["coords"] == first["coords"]

        # Unaligned request uses a separate cache key and separates videos along PC1.
        raw = await client.project_manifold(
            roots=[str(root)], method="pca_2d", align_modalities=False
        )
        assert raw["cache_hit"] is False
        assert raw["coords"] != first["coords"]
        vid_set = set(vid_paths)
        raw_coords = np.array(raw["coords"])
        aln_coords = np.array(first["coords"])
        is_vid = np.array([p in vid_set for p in raw["paths"]])
        raw_sep = abs(raw_coords[is_vid, 0].mean() - raw_coords[~is_vid, 0].mean())
        aln_sep = abs(aln_coords[is_vid, 0].mean() - aln_coords[~is_vid, 0].mean())
        assert aln_sep < raw_sep * 0.5

        # Single-kind catalogs share the cache key across align_modalities True/False.
        imgs_first = await client.project_manifold(
            paths=img_paths, method="pca_2d", align_modalities=False
        )
        assert imgs_first["cache_hit"] is False
        imgs_second = await client.project_manifold(
            paths=img_paths, method="pca_2d", align_modalities=True
        )
        assert imgs_second["cache_hit"] is True
        assert imgs_second["coords"] == imgs_first["coords"]

        # exemplar_axis defaults to unaligned so direction matches stored vectors exactly,
        # and supports opting into align_modalities=True.
        ex_default = await client.exemplar_axis(vid_paths[:2], img_paths[:2], roots=[str(root)])
        ex_aligned = await client.exemplar_axis(
            vid_paths[:2], img_paths[:2], roots=[str(root)], align_modalities=True
        )
        assert ex_default["direction"] != ex_aligned["direction"]
        vecs = {
            r.path: r.vector
            for r in store.load_vectors(layout_space_id=space_id, roots=[str(root)])
        }
        w = np.asarray(ex_default["direction"], dtype=np.float64)
        mu = float(ex_default["mean_projection"])
        sc = float(ex_default["scale_p98"])
        for path, score in zip(ex_default["paths"], ex_default["scores"], strict=True):
            recomputed = float(np.clip((float(vecs[path] @ w) - mu) / sc * 12.0, -12.0, 12.0))
            assert abs(recomputed - float(score)) < 1e-4

        # Non-boolean align_modalities is rejected.
        for bad_cmd in (
            {"cmd": "project_manifold", "roots": [str(root)], "align_modalities": "yes"},
            {
                "cmd": "exemplar_axis",
                "positive_paths": vid_paths[:1],
                "negative_paths": img_paths[:1],
                "roots": [str(root)],
                "align_modalities": 1,
            },
        ):
            with pytest.raises(Exception, match="align_modalities"):
                await client.request(bad_cmd)
    finally:
        await server.stop()
        store.close()
        sock_dir.cleanup()


async def test_video_file_vector_pools_visual_segments_without_vaudio_pollution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from media_index import indexer as indexer_mod
    from media_index.audio import (
        AudioWindowUnit,
        DeterministicAudioFeatures,
        VideoVisualSegment,
    )

    class _VisualVsAudioStub(StubImageBackend):
        def encode_image_bytes(
            self,
            items: Sequence[tuple[str, bytes]],
            *,
            pool: PoolMode = "mean",
            device: DeviceUsed = "cpu",
        ) -> tuple[dict[str, np.ndarray], dict[str, str]]:
            _ = (pool, device)
            v = np.zeros(self.dim, dtype=np.float32)
            v[0] = 1.0
            return {k: v.copy() for k, _ in items}, {}

        def encode_texts(
            self,
            texts: Sequence[str],
            *,
            pool: PoolMode = "mean",
            device: DeviceUsed = "cpu",
            instruction: str | None = None,
        ) -> np.ndarray:
            _ = (pool, device, instruction)
            mat = np.zeros((len(texts), self.dim), dtype=np.float32)
            mat[:, 1] = 1.0
            return mat

    backend = _VisualVsAudioStub(dim=16)
    store, indexer, _, sock_dir, _ = _make_server(tmp_path, backend)
    try:
        root = tmp_path / "vids"
        root.mkdir()
        vid = root / "clip.mp4"
        vid.write_bytes(b"fake-video-bytes")
        audio_only = root / "audio_only.mp4"
        audio_only.write_bytes(b"fake-audio-only-video")

        def _fake_extract(
            target: object, **_kw: object
        ) -> tuple[list[VideoVisualSegment], np.ndarray, int]:
            # Anchored reads may pass /proc/self/fd/<fd>, so identify by size.
            if Path(str(target)).stat().st_size == len(b"fake-audio-only-video"):
                return ([], np.ones(16000, dtype=np.float32), 16000)
            return (
                [
                    VideoVisualSegment(
                        unit_index=0,
                        start_sec=0.0,
                        end_sec=4.0,
                        frame_images=(b"frame0",),
                        pil_frames=(),
                    )
                ],
                np.ones(16000, dtype=np.float32),
                16000,
            )

        monkeypatch.setattr(indexer_mod, "extract_video_media_cpu", _fake_extract)
        monkeypatch.setattr(
            indexer_mod,
            "process_audio_samples",
            lambda *_a, **_kw: [
                AudioWindowUnit(
                    unit_index=0,
                    start_sec=0.0,
                    end_sec=4.0,
                    transcript="",
                    language=None,
                    features=DeterministicAudioFeatures(
                        duration_sec=4.0,
                        speech_seconds=0.0,
                        speech_ratio=0.0,
                        pauses_sec=(),
                        speaking_rate_wpm=None,
                        rms_dbfs=-120.0,
                        peak_dbfs=-120.0,
                        loudness_swing_db=0.0,
                        loudness_label="silent",
                        swing_label="steady",
                        spectral_centroid_hz=0.0,
                        zero_crossing_rate=0.0,
                        estimated_speakers=0,
                        speaker_turns=0,
                    ),
                    caption="silent room hum",
                    document="Loudness silent. silent room hum",
                )
            ],
        )

        res = await indexer.index_folders([str(root)], device="cpu")
        assert res["indexed"] == 2
        space_id = backend.layout_space_id("mean")
        vec_by_path = {
            r.path: r.vector
            for r in store.load_vectors(layout_space_id=space_id, roots=[str(root)])
        }
        # File vector matches the visual segment [1, 0, ...] rather than audio [0, 1, ...].
        assert float(vec_by_path[str(vid)][0]) > 0.99
        assert abs(float(vec_by_path[str(vid)][1])) < 1e-5
        # Audio-only video falls back to pooling #vaudio [0, 1, ...].
        assert float(vec_by_path[str(audio_only)][1]) > 0.99
        # Audio unit is still stored for audio/transcript search.
        unit_rows = store.load_unit_vectors(layout_space_id=space_id)
        unit_ids = {u.unit_id for u in unit_rows}
        assert any(uid == f"{vid}#vseg=0" for uid in unit_ids)
        assert any(uid == f"{vid}#vaudio=0" for uid in unit_ids)
    finally:
        store.close()
        sock_dir.cleanup()


def test_legacy_video_file_vectors_migrate_to_visual_only_on_open(tmp_path: Path) -> None:
    import sqlite3

    db_path = tmp_path / "upgrade.db"
    store = MediaIndexStore(db_path)
    space_id = "stub-visual-v1:single_vector:v1:mean"
    vid_path = str(tmp_path / "trip#vseg=fake" / "clip.mp4")
    v_visual = np.zeros(16, dtype=np.float32)
    v_visual[0] = 1.0
    v_audio = np.zeros(16, dtype=np.float32)
    v_audio[1] = 1.0
    v_legacy = (v_visual + v_audio) / np.sqrt(2.0)

    units = [
        UnitRecord(
            unit_id=f"{vid_path}#vseg=0",
            kind="video",
            unit_index=0,
            start_sec=0.0,
            end_sec=4.0,
            text="",
            vector=v_visual,
        ),
        UnitRecord(
            unit_id=f"{vid_path}#vaudio=0",
            kind="video",
            unit_index=1,
            start_sec=0.0,
            end_sec=4.0,
            text="audio caption",
            vector=v_audio,
        ),
    ]
    store.upsert_indexed_file(
        path=vid_path,
        root_path=str(tmp_path),
        size=100,
        mtime_ns=1,
        digest="sha-clip",
        kind="video",
        width=64,
        height=64,
        layout_space_id=space_id,
        vector=v_legacy,
        units=units,
    )
    store.upsert_v2_variant(
        sha256="sha-clip",
        layout_space_id=space_id,
        extraction_key="v2:mean",
        vector=v_legacy,
        units=units,
        source_path=vid_path,
    )
    ephemeral_video_key = f"{space_id}|mod=video|ext=v1"
    ephemeral_image_key = f"{space_id}|mod=image|ext=v1"
    store.put_ephemeral_vector(
        digest="sha-ephemeral-vid",
        layout_space_id=ephemeral_video_key,
        vector=v_legacy,
        unit_count=2,
    )
    store.put_ephemeral_vector(
        digest="sha-ephemeral-img",
        layout_space_id=ephemeral_image_key,
        vector=v_visual,
        unit_count=1,
    )
    before_rows = store.load_vectors(layout_space_id=space_id)
    before_ts = before_rows[0].updated_at
    before_gen = store.vector_generation()
    store.close()

    # Clear migration marker to simulate opening an existing pre-upgrade DB.
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM store_meta WHERE key = 'video_visual_file_vectors_v1'")
    conn.close()

    upgraded = MediaIndexStore(db_path)
    try:
        after_rows = upgraded.load_vectors(layout_space_id=space_id)
        assert len(after_rows) == 1
        assert float(after_rows[0].vector[0]) > 0.99
        assert abs(float(after_rows[0].vector[1])) < 1e-5
        assert after_rows[0].updated_at > before_ts
        assert upgraded.vector_generation() > before_gen

        variant = upgraded.load_v2_variant_units(
            sha256="sha-clip", layout_space_id=space_id, extraction_key="v2:mean", path=vid_path
        )
        assert variant is not None
        assert float(variant[0][0]) > 0.99
        assert abs(float(variant[0][1])) < 1e-5

        # Stale ephemeral video cache rows are evicted; image cache rows stay intact.
        assert not upgraded.get_ephemeral_vectors(["sha-ephemeral-vid"], ephemeral_video_key)
        assert "sha-ephemeral-img" in upgraded.get_ephemeral_vectors(
            ["sha-ephemeral-img"], ephemeral_image_key
        )

        # Audio unit stays intact for search.
        unit_ids = {u.unit_id for u in upgraded.load_unit_vectors(layout_space_id=space_id)}
        assert f"{vid_path}#vseg=0" in unit_ids
        assert f"{vid_path}#vaudio=0" in unit_ids
    finally:
        upgraded.close()
