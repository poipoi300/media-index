"""End-to-end multimodal tests covering #1 (core/socket), #4 (docs/OCR), and #3 (audio/video)."""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import tempfile
import wave
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from media_index.audio import (
    AsrResult,
    AudioPipelineOptions,
    DeterministicAudioFeatures,
    WordTimestamp,
)
from media_index.backend import StubImageBackend
from media_index.client import AsyncMediaIndexClient
from media_index.gpu_manager import GpuResourceManager
from media_index.indexer import MediaIndexer
from media_index.protocol import DeviceRequest, DeviceUsed, PoolMode, ProtocolError
from media_index.server import MediaIndexServer
from media_index.store import MediaIndexStore


class TrackingStubBackend(StubImageBackend):
    """Stub backend counting text/image encode calls to verify FTS-only mode and resume skips."""

    def __init__(self) -> None:
        super().__init__(dim=64, simulate_gpu=False)
        self.text_encode_calls = 0
        self.image_encode_calls = 0

    def encode_texts(
        self,
        texts: Sequence[str],
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "cpu",
        instruction: str | None = None,
    ) -> np.ndarray:
        self.text_encode_calls += 1
        return super().encode_texts(texts, pool=pool, device=device, instruction=instruction)

    def encode_image_bytes(
        self,
        items: Sequence[tuple[str, bytes]],
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "cpu",
    ) -> tuple[dict[str, np.ndarray], dict[str, str]]:
        self.image_encode_calls += len(items)
        return super().encode_image_bytes(items, pool=pool, device=device)


def _crisp_font(size: int = 40) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/noto/NotoSans-Regular.ttf",
    ):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default(size=size)


def _text_img(lines: list[str]) -> Image.Image:
    img = Image.new("RGB", (1100, 360), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = _crisp_font(40)
    y = 40
    for line in lines:
        draw.text((40, y), line, fill=(0, 0, 0), font=font)
        y += 72
    return img


def _write_wav(path: Path, samples: np.ndarray, sr: int = 16000) -> None:
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


class _DemoAsr:
    def transcribe(
        self, samples_16k: np.ndarray, sample_rate: int = 16000, *, device: str = "cpu"
    ) -> AsrResult:
        _ = (samples_16k, sample_rate)
        return AsrResult(
            text="quantum lattice calibration complete",
            language="en",
            words=(
                WordTimestamp("quantum", 0.1, 0.5, speaker="S1"),
                WordTimestamp("lattice", 0.55, 0.95, speaker="S1"),
                # 2.1 s pause before S2 answers
                WordTimestamp("calibration", 3.05, 3.55, speaker="S2"),
                WordTimestamp("complete", 3.6, 4.0, speaker="S2"),
            ),
        )


class _DemoCaptioner:
    def caption(
        self,
        samples_16k: np.ndarray,
        sample_rate: int,
        features: DeterministicAudioFeatures,
        *,
        device: str = "cpu",
    ) -> str:
        _ = (samples_16k, sample_rate, features)
        return "Calm speaker with rain in the background."


@pytest.mark.asyncio
async def test_mixed_folder_e2e_kill_resume_ocr_audio_video_and_hybrid_search(
    tmp_path: Path,
) -> None:
    if (
        shutil.which("tesseract") is None
        or shutil.which("pdftoppm") is None
        or shutil.which("ffmpeg") is None
        or shutil.which("ffprobe") is None
    ):
        pytest.skip("tesseract/pdftoppm/ffmpeg required for full multimodal E2E")

    root = tmp_path / "vault"
    root.mkdir()

    # 1) Screenshot PNG with exact error code (OCR path)
    screenshot_path = root / "crash_screen.png"
    _text_img(["FATAL ERROR CODE: KESTREL9042", "System restart needed"]).save(
        screenshot_path, format="PNG"
    )

    # 2) Image-only scanned 2-page PDF (pdftoppm + tesseract OCR path)
    scanned_pdf = root / "invoice_scan.pdf"
    p1 = _text_img(["COVER SHEET ARCHIVE", "BATCH 2026"])
    p2 = _text_img(["INVOICE REFERENCE: SCANNED4820", "AMOUNT DUE 420 USD"])
    p1.save(scanned_pdf, format="PDF", resolution=150.0, save_all=True, append_images=[p2])

    # 3) Born-digital Markdown note
    note_path = root / "design_notes.md"
    note_path.write_text(
        "# Architecture\n\nExact contract token PROTOCOL_ALPHA_77 lives in this note.\n",
        encoding="utf-8",
    )

    # 4) Code file (must be skipped unless opt-in include_code=True)
    code_path = root / "helper.py"
    code_path.write_text("SECRET_CODE_FN = 'OPTIN_CODE_8841'\n", encoding="utf-8")

    # 5) WAV audio recording with 2.1 s pause and loudness swing
    sr = 16000
    t1 = np.arange(sr, dtype=np.float32) / sr
    seg1 = 0.06 * np.sin(2.0 * np.pi * 260.0 * t1)
    gap = np.zeros(int(2.1 * sr), dtype=np.float32)
    seg2 = 0.65 * np.sin(2.0 * np.pi * 1400.0 * t1)
    wav_path = root / "voice_memo.wav"
    _write_wav(wav_path, np.concatenate([seg1, gap, seg2]).astype(np.float32), sr=sr)

    # 6) Real MP4 video with visual + soundtrack
    mp4_path = root / "demo_clip.mp4"
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=160x120:d=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=520:duration=2",
            "-c:v",
            "mpeg4",
            "-c:a",
            "aac",
            "-shortest",
            str(mp4_path),
        ],
        capture_output=True,
        check=False,
        timeout=30.0,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")

    db_path = tmp_path / "index.db"
    audio_opts = AudioPipelineOptions(asr=_DemoAsr(), captioner=_DemoCaptioner())
    sock_base = os.environ.get("XDG_RUNTIME_DIR") or "/tmp"

    # --- Phase 1: Start daemon, estimate, index 1 batch of 2, then simulate crash/kill ---
    with tempfile.TemporaryDirectory(dir=sock_base, prefix="mi-e2e-") as sock_dir:
        sock_path = Path(sock_dir) / "daemon.sock"
        store1 = MediaIndexStore(db_path)
        backend1 = TrackingStubBackend()
        gpu1 = GpuResourceManager(
            peak_vram_mib=0,
            unload_callback=backend1.unload_gpu,
            is_gpu_resident=lambda: False,
            supports_gpu=False,
        )
        indexer1 = MediaIndexer(store=store1, backend=backend1, gpu=gpu1, audio_options=audio_opts)
        server1 = MediaIndexServer(indexer1, sock_path)
        await server1.start()
        try:
            client = AsyncMediaIndexClient(sock_path)
            est = await client.request({"cmd": "estimate", "roots": [str(root)]})
            assert est["total_files"] == 5  # helper.py skipped by default
            assert est["counts"] == {
                "image": 1,
                "pdf": 1,
                "document": 1,
                "audio": 1,
                "video": 1,
            }
            assert est["estimated_seconds"] > 0.0

            step1 = await client.request(
                {"cmd": "index_folders", "roots": [str(root)], "steps": 1, "batch_size": 2}
            )
            assert step1["indexed"] == 2
            assert step1["remaining"] == 3
        finally:
            # Simulate daemon kill/restart after first committed batch.
            await server1.stop()
            store1.close()

        # --- Phase 2: Fresh daemon on same SQLite DB resumes without losing committed files ---
        store2 = MediaIndexStore(db_path)
        backend2 = TrackingStubBackend()
        gpu2 = GpuResourceManager(
            peak_vram_mib=0,
            unload_callback=backend2.unload_gpu,
            is_gpu_resident=lambda: False,
            supports_gpu=False,
        )
        indexer2 = MediaIndexer(store=store2, backend=backend2, gpu=gpu2, audio_options=audio_opts)
        server2 = MediaIndexServer(indexer2, sock_path)
        await server2.start()
        try:
            client = AsyncMediaIndexClient(sock_path)
            resumed = await client.request({"cmd": "index_folders", "roots": [str(root)]})
            assert resumed["skipped"] == 2
            assert resumed["indexed"] == 3
            assert resumed["remaining"] == 0

            st = await client.request({"cmd": "status"})
            assert st["indexing"]["indexed_files"] == 5
            assert st["indexing"]["indexed_units"] >= 6
            assert st["indexing"]["counts_by_kind"] == {
                "audio": 1,
                "document": 1,
                "image": 1,
                "pdf": 1,
                "video": 1,
            }

            # --- #4 Done-when: exact code inside screenshot & scanned PDF via FTS5 + hybrid ---
            encode_calls_before = backend2.text_encode_calls
            fts_screen = await client.request(
                {"cmd": "search", "query": "KESTREL9042", "mode": "fts"}
            )
            # mode="fts" MUST NOT invoke text encoder (instant live typing for Strata).
            assert backend2.text_encode_calls == encode_calls_before
            assert fts_screen["hits"][0]["path"] == str(screenshot_path)
            assert "<mark>" in fts_screen["hits"][0]["snippet"]
            assert fts_screen["hits"][0]["box"] is not None

            hybrid_pdf = await client.request(
                {"cmd": "search", "query": "SCANNED4820", "mode": "hybrid"}
            )
            top_pdf = hybrid_pdf["hits"][0]
            assert top_pdf["path"] == str(scanned_pdf)
            assert top_pdf["kind"] == "pdf"
            assert top_pdf["page"] == 2
            assert top_pdf["box"] is not None
            assert "<mark>" in top_pdf["snippet"]
            assert 0.0 <= top_pdf["score"] <= 1.0

            note_hit = await client.request({"cmd": "search", "query": "PROTOCOL_ALPHA_77"})
            assert note_hit["hits"][0]["path"] == str(note_path)
            assert "<mark>PROTOCOL_ALPHA_77</mark>" in note_hit["hits"][0]["snippet"]

            # --- #3 Done-when: spoken phrase (FTS5) + delivery/sound qualities ---
            spoken = await client.request(
                {"cmd": "search", "query": "quantum lattice", "kinds": ["audio"]}
            )
            assert spoken["hits"][0]["path"] == str(wav_path)
            assert spoken["hits"][0]["time_range"] is not None
            assert spoken["hits"][0]["time_range"][0] == 0.0
            assert "<mark>" in spoken["hits"][0]["snippet"]

            delivery = await client.request(
                {"cmd": "search", "query": "long pauses rain", "kinds": ["audio"]}
            )
            assert delivery["hits"][0]["path"] == str(wav_path)
            assert delivery["hits"][0]["time_range"] is not None
            assert "<mark>" in delivery["hits"][0]["snippet"]

            video_spoken = await client.request(
                {"cmd": "search", "query": "quantum lattice", "kinds": ["video"]}
            )
            assert video_spoken["hits"][0]["path"] == str(mp4_path)
            assert video_spoken["hits"][0]["time_range"] is not None

            # --- #1 Done-when: vectors & score_texts work end-to-end ---
            vecs = await client.request({"cmd": "vectors", "roots": [str(root)]})
            assert len(vecs["vectors"]) == 5
            scored = await client.request(
                {"cmd": "score_texts", "roots": [str(root)], "texts": ["red", "blue"]}
            )
            assert len(scored["scores"]) == 5
            for vals in scored["scores"].values():
                assert len(vals) == 2
                assert all(0.0 <= s <= 1.0 for s in vals)

            # --- Opt-in code folder indexing + remove_root cleanup ---
            await client.request({"cmd": "add_root", "root": str(root), "include_code": True})
            with_code = await client.request({"cmd": "index_folders", "roots": [str(root)]})
            assert with_code["indexed"] == 1
            code_hit = await client.request({"cmd": "search", "query": "OPTIN_CODE_8841"})
            assert code_hit["hits"][0]["path"] == str(code_path)
            assert code_hit["hits"][0]["kind"] == "code"

            removed = await client.request({"cmd": "remove_root", "root": str(root)})
            assert removed["removed_folders"] == 1
            assert removed["removed_files"] == 6
            after_rm = await client.request({"cmd": "search", "query": "KESTREL9042"})
            assert after_rm["hits"] == []
        finally:
            await server2.stop()
            store2.close()


class _RecordingAsr:
    """ASR stub that records each window it transcribes."""

    model_size = "stub"
    device = "cpu"
    compute_type = "int8"

    def __init__(self) -> None:
        self.calls = 0

    def transcribe(
        self, samples_16k: np.ndarray, sample_rate: int = 16000, *, device: str = "cpu"
    ) -> AsrResult:
        self.calls += 1
        return AsrResult(text="hello there", language="en", words=())


@pytest.mark.asyncio
async def test_enabling_asr_redescribes_unchanged_audio(tmp_path: Path) -> None:
    root = tmp_path / "media"
    root.mkdir()
    t = np.arange(16000 * 2) / 16000
    _write_wav(root / "note.wav", (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32))
    store = MediaIndexStore(tmp_path / "index.db")
    backend = StubImageBackend(dim=32)

    def _indexer(options: AudioPipelineOptions) -> MediaIndexer:
        gpu = GpuResourceManager(
            peak_vram_mib=0,
            unload_callback=backend.unload_gpu,
            is_gpu_resident=lambda: False,
            supports_gpu=False,
        )
        return MediaIndexer(store=store, backend=backend, gpu=gpu, audio_options=options)

    try:
        assert (await _indexer(AudioPipelineOptions()).index_folders([str(root)]))["indexed"] == 1
        unchanged = await _indexer(AudioPipelineOptions()).index_folders([str(root)])
        assert unchanged["indexed"] == 0
        asr = _RecordingAsr()
        res = await _indexer(AudioPipelineOptions(asr=asr)).index_folders([str(root)])
        assert res["indexed"] == 1 and asr.calls >= 1
        hits = await _indexer(AudioPipelineOptions(asr=asr)).search(query="hello", mode="fts")
        assert hits["hits"] and hits["hits"][0]["path"] == str(root / "note.wav")
    finally:
        store.close()


def test_legacy_database_gains_pipeline_signature_columns(tmp_path: Path) -> None:
    import sqlite3

    db = tmp_path / "legacy.db"
    with sqlite3.connect(db) as conn:
        conn.execute(
            "CREATE TABLE file_failures (path TEXT NOT NULL, root_path TEXT NOT NULL, "
            "layout_space_id TEXT NOT NULL, source_size INTEGER NOT NULL, "
            "source_mtime_ns INTEGER NOT NULL, error TEXT NOT NULL, failed_at REAL NOT NULL, "
            "PRIMARY KEY (path, layout_space_id))"
        )
        conn.execute("INSERT INTO file_failures VALUES ('/a.wav', '/', 'L', 1, 2, 'boom', 0)")
    store = MediaIndexStore(db)
    try:
        failed = store.get_file_failure("/a.wav", "L")
        assert failed is not None and failed.pipeline_sig == ""
        store.record_file_failure(
            path="/a.wav",
            root_path="/",
            size=1,
            mtime_ns=2,
            layout_space_id="L",
            error="boom",
            pipeline_sig="audio-v1;asr=none",
        )
        again = store.get_file_failure("/a.wav", "L")
        assert again is not None and again.pipeline_sig == "audio-v1;asr=none"
    finally:
        store.close()


@pytest.mark.asyncio
async def test_audio_change_under_one_layout_restales_the_others(tmp_path: Path) -> None:
    """Units and FTS rows are shared by path, so re-describing a file under one layout makes
    the other layouts' records stale too."""
    root = tmp_path / "media"
    root.mkdir()
    t = np.arange(16000 * 2) / 16000
    _write_wav(root / "note.wav", (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32))
    store = MediaIndexStore(tmp_path / "index.db")
    a, b = StubImageBackend(dim=32, model_id="layout-a"), StubImageBackend(dim=32, model_id="b")

    def _indexer(backend: StubImageBackend, options: AudioPipelineOptions) -> MediaIndexer:
        gpu = GpuResourceManager(
            peak_vram_mib=0,
            unload_callback=backend.unload_gpu,
            is_gpu_resident=lambda: False,
            supports_gpu=False,
        )
        return MediaIndexer(store=store, backend=backend, gpu=gpu, audio_options=options)

    asr = AudioPipelineOptions(asr=_RecordingAsr())
    try:
        assert (await _indexer(a, asr).index_folders([str(root)]))["indexed"] == 1
        plain = AudioPipelineOptions()
        assert (await _indexer(b, plain).index_folders([str(root)]))["indexed"] == 1
        # Layout A's vectors described the transcript that B's pass replaced: gone, not stale.
        layout_a = a.layout_space_id("mean")
        assert store.get_file_meta(str(root / "note.wav"), layout_a) is None
        assert not store.load_unit_vectors(layout_space_id=layout_a)
        assert not (await _indexer(a, asr).search(query="note", mode="semantic"))["hits"]
        assert (await _indexer(a, asr).index_folders([str(root)]))["indexed"] == 1
        hits = await _indexer(a, asr).search(query="hello", mode="fts")
        assert hits["hits"] and hits["hits"][0]["path"] == str(root / "note.wav")
    finally:
        store.close()


class _SlotProbeCaptioner:
    """Records how many GPU inference slots are held while it captions."""

    def __init__(self, gpu: GpuResourceManager) -> None:
        self.gpu = gpu
        self.held: list[tuple[str, int]] = []

    def caption(
        self,
        samples_16k: np.ndarray,
        sample_rate: int,
        features: DeterministicAudioFeatures,
        *,
        device: str = "cpu",
    ) -> str:
        self.held.append((device, self.gpu._active_gpu_rpcs))
        return "a calm voice"


class _PlentyOfVram:
    def driver_vram_free_bytes(self) -> int:
        return 64 * 1024**3


@pytest.mark.asyncio
@pytest.mark.parametrize(("requested", "expected"), [("gpu", ("gpu", 1)), ("cpu", ("cpu", 0))])
async def test_audio_description_runs_on_the_slot_granted_device(
    tmp_path: Path, requested: str, expected: tuple[str, int]
) -> None:
    root = tmp_path / "media"
    root.mkdir()
    t = np.arange(16000 * 2) / 16000
    _write_wav(root / "note.wav", (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32))
    store = MediaIndexStore(tmp_path / "index.db")
    backend = StubImageBackend(dim=32, peak_vram_mib=1024, simulate_gpu=True)
    gpu = GpuResourceManager(
        peak_vram_mib=backend.peak_vram_mib,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: backend.gpu_resident,
        supports_gpu=True,
        vram_probe=_PlentyOfVram(),
    )
    cap = _SlotProbeCaptioner(gpu)
    indexer = MediaIndexer(
        store=store, backend=backend, gpu=gpu, audio_options=AudioPipelineOptions(captioner=cap)
    )
    try:
        result = await indexer.index_folders([str(root)], device=requested)  # type: ignore[arg-type]
        assert result["indexed"] == 1
        assert cap.held and set(cap.held) == {expected}
    finally:
        store.close()


class _LeaseArrivesGpu(GpuResourceManager):
    """The first GPU slot request finds a yield lease, as if one arrived during CPU work."""

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.blocked_once = False

    @contextlib.asynccontextmanager
    async def inference_slot(
        self, requested: DeviceRequest, *, with_audio: bool = False, embedding: bool = True
    ) -> AsyncIterator[DeviceUsed]:
        if not self.blocked_once:
            self.blocked_once = True
            raise ProtocolError("gpu_yield_blocked", "GPU is reserved by an active lease")
        async with super().inference_slot(
            requested, with_audio=with_audio, embedding=embedding
        ) as chosen:
            yield chosen


@pytest.mark.asyncio
async def test_lease_during_cpu_audio_work_retries_instead_of_failing(tmp_path: Path) -> None:
    root = tmp_path / "media"
    root.mkdir()
    t = np.arange(16000 * 2) / 16000
    _write_wav(root / "note.wav", (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32))
    store = MediaIndexStore(tmp_path / "index.db")
    backend = StubImageBackend(dim=32, peak_vram_mib=1024, simulate_gpu=True)
    gpu = _LeaseArrivesGpu(
        peak_vram_mib=backend.peak_vram_mib,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: backend.gpu_resident,
        supports_gpu=True,
        vram_probe=_PlentyOfVram(),
    )
    indexer = MediaIndexer(store=store, backend=backend, gpu=gpu)
    try:
        # The request holds while the lease lasts, then retries the file.
        res = await indexer.index_folders([str(root)], device="gpu")
        assert (res["state"], res["indexed"], res["errors"]) == ("idle", 1, {}), res
        assert (
            store.get_file_failure(str(root / "note.wav"), backend.layout_space_id("mean")) is None
        )
    finally:
        store.close()


class _NoVram:
    def driver_vram_free_bytes(self) -> int:
        return 0


@pytest.mark.asyncio
async def test_vram_denial_is_not_recorded_as_a_file_failure(tmp_path: Path) -> None:
    root = tmp_path / "media"
    root.mkdir()
    t = np.arange(16000 * 2) / 16000
    _write_wav(root / "note.wav", (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32))
    store = MediaIndexStore(tmp_path / "index.db")
    backend = StubImageBackend(dim=32, peak_vram_mib=1024, simulate_gpu=True)
    gpu = GpuResourceManager(
        peak_vram_mib=backend.peak_vram_mib,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: backend.gpu_resident,
        supports_gpu=True,
        vram_probe=_NoVram(),
    )
    indexer = MediaIndexer(store=store, backend=backend, gpu=gpu)
    try:
        denied = await indexer.index_folders([str(root)], device="gpu")
        assert denied["indexed"] == 0 and "insufficient" in str(denied["errors"]).lower()
        assert (await indexer.index_folders([str(root)], device="cpu"))["indexed"] == 1
    finally:
        store.close()


class _GpuOomCaptioner:
    def caption(
        self,
        samples_16k: np.ndarray,
        sample_rate: int,
        features: DeterministicAudioFeatures,
        *,
        device: str = "cpu",
    ) -> str:
        if device == "gpu":
            raise RuntimeError("CUDA failed with error out of memory")
        return "a calm voice"


@pytest.mark.asyncio
async def test_gpu_out_of_memory_is_not_recorded_as_a_file_failure(tmp_path: Path) -> None:
    root = tmp_path / "media"
    root.mkdir()
    t = np.arange(16000 * 2) / 16000
    _write_wav(root / "note.wav", (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32))
    store = MediaIndexStore(tmp_path / "index.db")
    backend = StubImageBackend(dim=32, peak_vram_mib=1024, simulate_gpu=True)
    gpu = GpuResourceManager(
        peak_vram_mib=backend.peak_vram_mib,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: backend.gpu_resident,
        supports_gpu=True,
        vram_probe=_PlentyOfVram(),
    )
    indexer = MediaIndexer(
        store=store,
        backend=backend,
        gpu=gpu,
        audio_options=AudioPipelineOptions(captioner=_GpuOomCaptioner()),
    )
    try:
        oom = await indexer.index_folders([str(root)], device="gpu")
        assert oom["indexed"] == 0 and "out of memory" in str(oom["errors"])
        assert (await indexer.index_folders([str(root)], device="cpu"))["indexed"] == 1
    finally:
        store.close()
