"""Tests for persisted per-pipeline/device throughput rates, cold priors, and cold-load ETA."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from media_index.audio import AsrResult, AudioPipelineOptions, DeterministicAcousticCaptioner
from media_index.backend import StubImageBackend
from media_index.client import AsyncMediaIndexClient, MediaIndexClientError
from media_index.documents import DocumentExtractionOptions
from media_index.gpu_manager import GpuResourceManager
from media_index.indexer import MediaIndexer
from media_index.protocol import DeviceUsed
from media_index.server import MediaIndexServer
from media_index.store import MediaIndexStore, ThroughputRate


class _FixedVramProbe:
    def __init__(self, free_mib: int | None) -> None:
        self._free_mib = free_mib

    def driver_vram_free_bytes(self) -> int | None:
        return None if self._free_mib is None else self._free_mib * 1024 * 1024


class _StubGpuAsr:
    """Minimal GpuAudioModel + AsrBackend stub for cold-load and pipeline-key tests."""

    def __init__(self, *, peak_vram_mib: int = 1536, gpu_resident: bool = False) -> None:
        self.model_size = "small"
        self.peak_vram_mib = peak_vram_mib
        self.gpu_resident = gpu_resident
        self.cpu_resident = False

    def unload_gpu(self) -> None:
        self.gpu_resident = False

    def transcribe(
        self, samples_16k: np.ndarray, sample_rate: int = 16000, *, device: DeviceUsed = "cpu"
    ) -> AsrResult:
        _ = (samples_16k, sample_rate)
        if device == "gpu":
            self.gpu_resident = True
        else:
            self.cpu_resident = True
        return AsrResult(text="hello", language="en", words=())


class _StubGpuCaptioner:
    """Minimal GpuAudioModel + AudioCaptioner stub for cold-load and pipeline-key tests."""

    def __init__(self, *, peak_vram_mib: int = 3584, gpu_resident: bool = False) -> None:
        self.peak_vram_mib = peak_vram_mib
        self.gpu_resident = gpu_resident
        self.cpu_resident = False

    def unload_gpu(self) -> None:
        self.gpu_resident = False

    def caption(
        self,
        samples_16k: np.ndarray,
        sample_rate: int = 16000,
        features: Any = None,
        *,
        device: DeviceUsed = "cpu",
    ) -> str:
        _ = (samples_16k, sample_rate, features)
        if device == "gpu":
            self.gpu_resident = True
        else:
            self.cpu_resident = True
        return "calm voice"


class _StubDeepSeekStage:
    """Minimal DeepSeekOcrStage stub for testing active DeepSeek OCR calibration."""

    def __init__(self, on_call: Any = None) -> None:
        self._on_call = on_call
        self.calls = 0

    def extract_markdown(self, image_bytes: bytes, *, page: int | None = None) -> str:
        _ = (image_bytes, page)
        self.calls += 1
        if callable(self._on_call):
            self._on_call()
        return "deepseek extracted text"


def _write_png(path: Path, color: tuple[int, int, int] = (80, 140, 200)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), color).save(path, format="PNG")


def _make_indexer(
    store: MediaIndexStore,
    *,
    model_id: str = "stub-visual-v1",
    simulate_gpu: bool = False,
    peak_vram_mib: int = 0,
    free_vram_mib: int | None = 24576,
    document_options: DocumentExtractionOptions | None = None,
    audio_options: AudioPipelineOptions | None = None,
) -> tuple[MediaIndexer, StubImageBackend, GpuResourceManager]:
    backend = StubImageBackend(
        dim=16,
        model_id=model_id,
        peak_vram_mib=peak_vram_mib,
        simulate_gpu=simulate_gpu,
    )
    gpu = GpuResourceManager(
        peak_vram_mib=peak_vram_mib,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: backend.gpu_resident,
        supports_gpu=simulate_gpu,
        vram_probe=_FixedVramProbe(free_vram_mib if simulate_gpu else None),
    )
    indexer = MediaIndexer(
        store=store,
        backend=backend,
        gpu=gpu,
        document_options=document_options,
        audio_options=audio_options,
    )
    return indexer, backend, gpu


async def test_persisted_throughput_rates_survive_restart_and_calibrate_estimate(
    tmp_path: Path,
) -> None:
    """Observed EWMA rates persist in SQLite and calibrate estimate() after a daemon restart."""
    db_path = tmp_path / "index.db"
    root = tmp_path / "imgs"
    for i in range(4):
        _write_png(root / f"img_{i}.png", (i * 40, 100, 180))

    store1 = MediaIndexStore(db_path)
    try:
        indexer1, _, _ = _make_indexer(store1)
        fake_now = [100.0]

        async def _tick() -> None:
            fake_now[0] += 0.25

        indexer1.clock = lambda: fake_now[0]
        indexer1.set_control_barrier(_tick)
        res = await indexer1.index_folders([str(root)], batch_size=2)
        assert res["indexed"] == 4

        rates = store1.load_throughput_rates()
        assert len(rates) == 1
        saved = next(iter(rates.values()))
        assert saved.kind == "image"
        assert saved.device == "cpu"
        assert saved.files_per_sec is not None and saved.files_per_sec > 0.0
        assert saved.sample_files == 4
    finally:
        store1.close()

    # Add 6 new images and start a fresh store + indexer (simulating daemon restart).
    for i in range(4, 10):
        _write_png(root / f"img_{i}.png", (i * 20, 120, 90))

    store2 = MediaIndexStore(db_path)
    try:
        indexer2, _, _ = _make_indexer(store2)
        est = await indexer2.estimate([str(root)])
        assert est["pending_files"] == 6
        assert est["estimated_device"] == "cpu"
        assert est["cold_load_seconds"] == 0.0
        expected_seconds = round(6 / saved.files_per_sec, 2)
        assert est["estimated_seconds"] == pytest.approx(expected_seconds, abs=0.05)
    finally:
        store2.close()


async def test_persisted_rates_are_isolated_by_pipeline_key_and_device(tmp_path: Path) -> None:
    """Changing model_id, device, OCR, or audio pipeline must not reuse stale rates."""
    db_path = tmp_path / "index.db"
    root = tmp_path / "media"
    _write_png(root / "photo.png")

    store = MediaIndexStore(db_path)
    try:
        idx_cpu, _, _ = _make_indexer(
            store, model_id="model-a", simulate_gpu=True, peak_vram_mib=4096
        )
        # Seed an extreme rate ONLY for (model-a + ocr=1, cpu, image).
        cpu_key = idx_cpu._rate_pipeline_key("image")
        store.upsert_throughput_rates(
            [
                ThroughputRate(
                    pipeline_key=cpu_key,
                    device="cpu",
                    kind="image",
                    bytes_per_sec=1000.0,
                    files_per_sec=0.01,  # 100s per image
                    sample_files=10,
                    sample_bytes=10000,
                )
            ]
        )

        # Reload with same config on CPU -> uses the 100s/image persisted rate.
        idx_same, _, _ = _make_indexer(
            store, model_id="model-a", simulate_gpu=True, peak_vram_mib=4096
        )
        est_cpu = await idx_same.estimate([str(root)], device="cpu")
        assert est_cpu["estimated_seconds"] == pytest.approx(
            100.0 + est_cpu["cold_load_seconds"], abs=0.1
        )

        # Same model on GPU -> must NOT reuse the CPU rate.
        est_gpu = await idx_same.estimate([str(root)], device="gpu")
        assert est_gpu["estimated_device"] == "gpu"
        assert est_gpu["estimated_seconds"] < 10.0

        # Different model on CPU -> must NOT reuse model-a's rate.
        idx_other_model, _, _ = _make_indexer(
            store, model_id="model-b", simulate_gpu=True, peak_vram_mib=4096
        )
        est_other = await idx_other_model.estimate([str(root)], device="cpu")
        assert est_other["estimated_seconds"] < 10.0

        # Same model with OCR disabled on CPU -> distinct pipeline key.
        idx_no_ocr, _, _ = _make_indexer(
            store,
            model_id="model-a",
            simulate_gpu=True,
            peak_vram_mib=4096,
            document_options=DocumentExtractionOptions(enable_ocr=False),
        )
        est_no_ocr = await idx_no_ocr.estimate([str(root)], device="cpu")
        assert est_no_ocr["estimated_seconds"] < 10.0
    finally:
        store.close()


async def test_cold_start_priors_scale_with_size_device_and_pipeline(tmp_path: Path) -> None:
    """Cold-start estimates scale with file bytes, GPU vs CPU, audio stages, and OCR mode."""
    small_dir = tmp_path / "small"
    big_dir = tmp_path / "big"
    small_dir.mkdir()
    big_dir.mkdir()

    (small_dir / "doc.pdf").write_bytes(b"%PDF-1.4\n" + b"a" * 50_000)
    (big_dir / "doc.pdf").write_bytes(b"%PDF-1.4\n" + b"a" * 5_000_000)

    (small_dir / "clip.wav").write_bytes(b"RIFF" + b"\x00" * 50_000)
    (big_dir / "clip.wav").write_bytes(b"RIFF" + b"\x00" * 5_000_000)

    store = MediaIndexStore(tmp_path / "index.db")
    try:
        idx_neural, _, _ = _make_indexer(
            store,
            model_id="Qwen/Qwen3-VL-Embedding-2B",
            simulate_gpu=True,
            peak_vram_mib=7168,
            audio_options=AudioPipelineOptions(
                asr=_StubGpuAsr(gpu_resident=True),
                captioner=_StubGpuCaptioner(gpu_resident=True),
            ),
        )
        # Mark embedding backend resident to compare pure work priors cleanly.
        idx_neural.backend._gpu_resident = True  # type: ignore[attr-defined]

        est_small_gpu = await idx_neural.estimate([str(small_dir)], device="gpu")
        est_big_gpu = await idx_neural.estimate([str(big_dir)], device="gpu")
        assert est_big_gpu["estimated_seconds"] > est_small_gpu["estimated_seconds"] * 10.0

        # CPU prior must be meaningfully slower than GPU prior for the same files.
        est_big_cpu = await idx_neural.estimate([str(big_dir)], device="cpu")
        assert est_big_cpu["estimated_seconds"] > est_big_gpu["estimated_seconds"] * 3.0

        # Deterministic audio (no ASR, deterministic captioner) must be faster than ASR+CLAP.
        idx_det, _, _ = _make_indexer(
            store,
            model_id="Qwen/Qwen3-VL-Embedding-2B",
            simulate_gpu=True,
            peak_vram_mib=7168,
            audio_options=AudioPipelineOptions(
                asr=None, captioner=DeterministicAcousticCaptioner()
            ),
        )
        idx_det.backend._gpu_resident = True  # type: ignore[attr-defined]
        audio_only = tmp_path / "audio_only"
        audio_only.mkdir()
        (audio_only / "long.wav").write_bytes(b"RIFF" + b"\x00" * 10_000_000)

        est_audio_neural = await idx_neural.estimate([str(audio_only)], device="gpu")
        est_audio_det = await idx_det.estimate([str(audio_only)], device="gpu")
        assert est_audio_neural["estimated_seconds"] > est_audio_det["estimated_seconds"] * 3.0

        # Folder-level deepseek_ocr increases PDF/image prior when deepseek_stage is installed.
        idx_ds_capable, _, _ = _make_indexer(
            store,
            model_id="Qwen/Qwen3-VL-Embedding-2B",
            simulate_gpu=True,
            peak_vram_mib=7168,
            document_options=DocumentExtractionOptions(deepseek_stage=_StubDeepSeekStage()),
        )
        idx_ds_capable.backend._gpu_resident = True  # type: ignore[attr-defined]
        pdf_only = tmp_path / "pdf_only"
        pdf_only.mkdir()
        (pdf_only / "scan.pdf").write_bytes(b"%PDF-1.4\n" + b"b" * 2_000_000)
        est_pdf_fast = await idx_ds_capable.estimate([str(pdf_only)], device="gpu")
        idx_ds_capable.add_root(str(pdf_only), deepseek_ocr=True)
        est_pdf_ds = await idx_ds_capable.estimate([str(pdf_only)], device="gpu")
        assert est_pdf_ds["estimated_seconds"] > est_pdf_fast["estimated_seconds"] * 2.0
    finally:
        store.close()


async def test_cold_load_overhead_tracks_residency_and_pending_modalities(tmp_path: Path) -> None:
    """Cold load counts only unloaded models needed by pending kinds, and 0 if none pending."""
    img_dir = tmp_path / "imgs"
    audio_dir = tmp_path / "audio"
    _write_png(img_dir / "a.png")
    audio_dir.mkdir()
    (audio_dir / "clip.wav").write_bytes(b"RIFF" + b"\x00" * 10_000)

    asr = _StubGpuAsr(peak_vram_mib=1536, gpu_resident=False)
    cap = _StubGpuCaptioner(peak_vram_mib=3584, gpu_resident=False)
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer, backend, _ = _make_indexer(
            store,
            model_id="Qwen/Qwen3-VL-Embedding-2B",
            simulate_gpu=True,
            peak_vram_mib=7168,
            audio_options=AudioPipelineOptions(asr=asr, captioner=cap),
        )

        # Image-only folder: only embedding backend cold load (8.0s), NOT audio models.
        est_img_cold = await indexer.estimate([str(img_dir)], device="gpu")
        assert est_img_cold["cold_load_seconds"] == pytest.approx(8.0)

        # Audio folder: embedding backend (8.0s) + ASR (1.5s) + CLAP (2.5s) = 12.0s.
        est_aud_cold = await indexer.estimate([str(audio_dir)], device="gpu")
        assert est_aud_cold["cold_load_seconds"] == pytest.approx(12.0)

        # Once all models are resident, cold_load_seconds drops to 0.0.
        backend._gpu_resident = True
        asr.gpu_resident = True
        cap.gpu_resident = True
        est_aud_warm = await indexer.estimate([str(audio_dir)], device="gpu")
        assert est_aud_warm["cold_load_seconds"] == 0.0
        assert est_aud_warm["estimated_seconds"] < est_aud_cold["estimated_seconds"] - 11.0

        # Empty/already-indexed folder: even when unloaded, pending_files == 0 -> 0.0s.
        backend._gpu_resident = False
        asr.gpu_resident = False
        cap.gpu_resident = False
        await indexer.index_folders([str(img_dir)], device="gpu")
        backend.unload_gpu()
        est_done = await indexer.estimate([str(img_dir)], device="gpu")
        assert est_done["pending_files"] == 0
        assert est_done["cold_load_seconds"] == 0.0
        assert est_done["estimated_seconds"] == 0.0
    finally:
        store.close()


async def test_cold_load_batch_does_not_contaminate_persisted_throughput(tmp_path: Path) -> None:
    """A cold-load first batch must not poison persisted throughput; warm batch 2 calibrates it."""
    db_path = tmp_path / "index.db"
    root = tmp_path / "imgs"
    for i in range(4):
        _write_png(root / f"img_{i}.png", (i * 50, 80, 120))

    store = MediaIndexStore(db_path)
    try:
        indexer, backend, _ = _make_indexer(
            store,
            model_id="Qwen/Qwen3-VL-Embedding-2B",
            simulate_gpu=True,
            peak_vram_mib=7168,
            document_options=DocumentExtractionOptions(deepseek_stage=_StubDeepSeekStage()),
        )
        fake_now = [100.0]
        orig_encode = backend.encode_image_bytes

        def _timed_encode(items: Any, *, pool: Any = "mean", device: DeviceUsed = "cpu") -> Any:
            # First call simulates a 20 s cold model load; second call takes 0.5 s for 2 images.
            if device == "gpu" and not backend.gpu_resident:
                fake_now[0] += 20.0
            else:
                fake_now[0] += 0.5
            return orig_encode(items, pool=pool, device=device)

        backend.encode_image_bytes = _timed_encode  # type: ignore[method-assign]
        indexer.clock = lambda: fake_now[0]

        res = await indexer.index_folders([str(root)], batch_size=2, device="gpu")
        assert res["indexed"] == 4

        rates = store.load_throughput_rates()
        key = (indexer._rate_pipeline_key("image"), "gpu", "image")
        assert key in rates
        saved = rates[key]
        # Warm batch 2 processed 2 images in 0.5 s = 4.0 img/s (NOT ~0.1 img/s from the 20 s load).
        assert saved.files_per_sec is not None
        assert saved.files_per_sec == pytest.approx(4.0, rel=0.05)
        assert saved.sample_files == 2
    finally:
        store.close()


async def test_mid_run_device_switch_separates_gpu_and_cpu_rates(tmp_path: Path) -> None:
    """When a run switches from GPU to CPU mid-run, each device records its own rate cleanly."""
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer, _, _ = _make_indexer(
            store,
            model_id="model-switch",
            simulate_gpu=True,
            peak_vram_mib=4096,
        )
        from media_index.indexer import _IndexJob, _Request

        req = _Request(
            id=1,
            job=_IndexJob(
                roots=(tmp_path,),
                excludes=None,
                steps=None,
                batch_size=2,
                pool="mean",
                device="auto",
            ),
            key=("test",),
        )
        req.found(
            [
                ("/a.png", 1000, "image"),
                ("/b.png", 1000, "image"),
                ("/c.png", 1000, "image"),
                ("/d.png", 1000, "image"),
            ],
            now=10.0,
        )
        # First 2 images run fast on GPU: 2 files in 0.5 s -> 4.0 img/s.
        req.advance_batch(
            ("/a.png", "/b.png"),
            now=10.5,
            device_used="gpu",
            on_rate_sample=indexer._record_rate_sample,
        )
        # Next 2 images fall back to CPU: 2 files in 2.0 s -> 1.0 img/s.
        req.advance_batch(
            ("/c.png", "/d.png"),
            now=12.5,
            device_used="cpu",
            on_rate_sample=indexer._record_rate_sample,
        )
        indexer._persist_dirty_rates(force=True)

        rates = store.load_throughput_rates()
        p_key = indexer._rate_pipeline_key("image")
        assert rates[(p_key, "gpu", "image")].files_per_sec == pytest.approx(4.0, rel=0.01)
        assert rates[(p_key, "cpu", "image")].files_per_sec == pytest.approx(1.0, rel=0.01)
    finally:
        store.close()


async def test_estimate_rpc_accepts_device_and_rejects_gpu_on_cpu_only(tmp_path: Path) -> None:
    """Socket RPC estimate supports optional device and rejects gpu on CPU-only daemons."""
    root = tmp_path / "notes"
    root.mkdir()
    (root / "a.md").write_text("# Hello\nworld\n", encoding="utf-8")

    store = MediaIndexStore(tmp_path / "index.db")
    indexer, _, _ = _make_indexer(store, simulate_gpu=False)
    sock = tmp_path / "mi.sock"
    server = MediaIndexServer(indexer, sock)
    await server.start()
    try:
        client = AsyncMediaIndexClient(sock)
        est = await client.request({"cmd": "estimate", "roots": [str(root)], "device": "cpu"})
        assert est["estimated_device"] == "cpu"
        assert est["cold_load_seconds"] == 0.0
        assert est["estimated_seconds"] > 0.0

        with pytest.raises(MediaIndexClientError) as exc_info:
            await client.request({"cmd": "estimate", "roots": [str(root)], "device": "gpu"})
        assert exc_info.value.code == "gpu_unavailable"
    finally:
        await server.stop()
        store.close()


async def test_live_status_eta_uses_persisted_rates_for_remaining_kinds(tmp_path: Path) -> None:
    """An active run's status eta_seconds uses persisted rates for kinds not yet finished."""
    root = tmp_path / "mix"
    _write_png(root / "a.png")
    (root / "b.pdf").write_bytes(b"%PDF-1.4\n" + b"x" * 100_000)

    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer, _, _ = _make_indexer(store)
        pdf_key = indexer._rate_pipeline_key("pdf")
        # 100_000 bytes at 10_000 B/s => 10.0 s remaining for the PDF.
        store.upsert_throughput_rates(
            [
                ThroughputRate(
                    pipeline_key=pdf_key,
                    device="cpu",
                    kind="pdf",
                    bytes_per_sec=10_000.0,
                    files_per_sec=0.5,
                    sample_files=5,
                    sample_bytes=500_000,
                )
            ]
        )
        indexer._throughput_rates = store.load_throughput_rates()

        seen_etas: list[float] = []
        observed_before_pdf = asyncio.Event()

        async def _barrier() -> None:
            runs = (await indexer.status())["indexing"]["runs"]
            if runs:
                by_kind = runs[0].get("by_kind", {})
                if "pdf" in by_kind and by_kind["pdf"]["done_files"] == 0:
                    eta = runs[0].get("eta_seconds")
                    if eta is not None:
                        seen_etas.append(float(eta))
                        observed_before_pdf.set()

        indexer.set_control_barrier(_barrier)
        await indexer.index_folders([str(root)], batch_size=1)
        assert observed_before_pdf.is_set()
        assert any(eta >= 10.0 for eta in seen_etas)
    finally:
        store.close()


async def test_cold_device_switch_flushes_unflushed_gpu_window_without_polluting_cpu(
    tmp_path: Path,
) -> None:
    """R1: A 250 ms GPU window followed by a cold CPU batch persists under GPU, never CPU."""
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer, _, _ = _make_indexer(
            store, model_id="model-r1", simulate_gpu=True, peak_vram_mib=4096
        )
        from media_index.indexer import _IndexJob, _Request

        req = _Request(
            id=1,
            job=_IndexJob(
                roots=(tmp_path,),
                excludes=None,
                steps=None,
                batch_size=1,
                pool="mean",
                device="auto",
            ),
            key=("r1",),
        )
        req.found([("/a.png", 1000, "image"), ("/b.png", 1000, "image")], now=10.0)
        # 250 ms GPU window (< 400 ms mid-run threshold, stays buffered in ks.window_*).
        req.advance(
            "/a.png",
            now=10.25,
            device_used="gpu",
            on_rate_sample=indexer._record_rate_sample,
        )
        # Next batch runs cold on CPU (skip_rate_sample=True).
        req.advance(
            "/b.png",
            now=14.25,
            device_used="cpu",
            on_rate_sample=indexer._record_rate_sample,
            skip_rate_sample=True,
        )
        req.finalize_rates(on_rate_sample=indexer._record_rate_sample)
        indexer._persist_dirty_rates(force=True)

        rates = store.load_throughput_rates()
        p_key = indexer._rate_pipeline_key("image")
        assert (p_key, "gpu", "image") in rates
        assert rates[(p_key, "gpu", "image")].files_per_sec == pytest.approx(4.0, rel=0.01)
        assert (p_key, "cpu", "image") not in rates
    finally:
        store.close()


async def test_dataloader_failed_cold_batch_and_slow_cold_commit_do_not_leak(
    tmp_path: Path,
) -> None:
    """R2: Failed cold batches and delayed cold commits must not leak time into warm batches."""
    # Case A: All images in the 20 s cold batch fail to encode; warm batch 2 takes 0.5 s.
    root_a = tmp_path / "case_a"
    for i in range(4):
        _write_png(root_a / f"img_{i}.png", (i * 40, 90, 150))

    store_a = MediaIndexStore(tmp_path / "a.db")
    try:
        indexer_a, backend_a, _ = _make_indexer(
            store_a,
            model_id="Qwen/Qwen3-VL-Embedding-2B",
            simulate_gpu=True,
            peak_vram_mib=7168,
        )
        fake_now_a = [100.0]
        orig_encode_a = backend_a.encode_image_bytes

        def _encode_fail_cold(items: Any, *, pool: Any = "mean", device: DeviceUsed = "cpu") -> Any:
            if device == "gpu" and not backend_a.gpu_resident:
                fake_now_a[0] += 20.0
                backend_a._gpu_resident = True
                return {}, {path: "synthetic cold failure" for path, _ in items}
            fake_now_a[0] += 0.5
            return orig_encode_a(items, pool=pool, device=device)

        backend_a.encode_image_bytes = _encode_fail_cold  # type: ignore[method-assign]
        indexer_a.clock = lambda: fake_now_a[0]

        res_a = await indexer_a.index_folders([str(root_a)], batch_size=2, device="gpu")
        assert res_a["indexed"] == 2
        assert res_a["failed"] == 2
        rates_a = store_a.load_throughput_rates()
        key_a = (indexer_a._rate_pipeline_key("image"), "gpu", "image")
        assert rates_a[key_a].files_per_sec == pytest.approx(4.0, rel=0.05)
    finally:
        store_a.close()

    # Case B: Cold batch 1's commit is delayed by 30 s; warm batch 2 takes 0.5 s.
    root_b = tmp_path / "case_b"
    for i in range(4):
        _write_png(root_b / f"img_{i}.png", (i * 50, 120, 70))

    store_b = MediaIndexStore(tmp_path / "b.db")
    try:
        indexer_b, backend_b, _ = _make_indexer(
            store_b,
            model_id="Qwen/Qwen3-VL-Embedding-2B",
            simulate_gpu=True,
            peak_vram_mib=7168,
        )
        import threading as _threading

        fake_now_b = [200.0]
        orig_encode_b = backend_b.encode_image_bytes
        batch2_encoded = asyncio.Event()
        loop_b = asyncio.get_running_loop()
        main_tid = _threading.get_ident()
        encode_finished = [0]

        def _encode_slow_cold(items: Any, *, pool: Any = "mean", device: DeviceUsed = "cpu") -> Any:
            if device == "gpu" and not backend_b.gpu_resident:
                fake_now_b[0] += 20.0
            else:
                fake_now_b[0] += 0.5
            out = orig_encode_b(items, pool=pool, device=device)
            encode_finished[0] += 1
            return out

        def _clock_b() -> float:
            val = fake_now_b[0]
            if (
                _threading.get_ident() != main_tid
                and encode_finished[0] >= 2
                and not batch2_encoded.is_set()
            ):
                loop_b.call_soon_threadsafe(batch2_encoded.set)
            return val

        barrier_calls = [0]

        async def _slow_cold_commit() -> None:
            barrier_calls[0] += 1
            if barrier_calls[0] == 1:
                # Wait until warm batch 2 has finished GPU encoding and recorded gpu_elapsed_s
                # before advancing the synthetic clock by 30 s for batch 1's slow commit.
                await batch2_encoded.wait()
                fake_now_b[0] += 30.0

        backend_b.encode_image_bytes = _encode_slow_cold  # type: ignore[method-assign]
        indexer_b.clock = _clock_b
        indexer_b.set_control_barrier(_slow_cold_commit)

        res_b = await indexer_b.index_folders([str(root_b)], batch_size=2, device="gpu")
        assert res_b["indexed"] == 4
        rates_b = store_b.load_throughput_rates()
        key_b = (indexer_b._rate_pipeline_key("image"), "gpu", "image")
        assert rates_b[key_b].files_per_sec == pytest.approx(4.0, rel=0.05)
    finally:
        store_b.close()


async def test_folder_deepseek_ocr_is_isolated_in_estimate_calibration_and_status(
    tmp_path: Path,
) -> None:
    """R3: Folder-level deepseek_ocr uses its own calibration key and never taints ordinary OCR."""
    ordinary_dir = tmp_path / "ordinary"
    ds_dir = tmp_path / "deepseek"
    _write_png(ordinary_dir / "a.png")
    _write_png(ds_dir / "b.png")

    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer, backend, _ = _make_indexer(
            store,
            model_id="Qwen/Qwen3-VL-Embedding-2B",
            simulate_gpu=True,
            peak_vram_mib=7168,
            document_options=DocumentExtractionOptions(deepseek_stage=_StubDeepSeekStage()),
        )
        backend._gpu_resident = True
        indexer.add_root(str(ordinary_dir), deepseek_ocr=False)
        indexer.add_root(str(ds_dir), deepseek_ocr=True)

        # Without seeded rates: mixed pair must charge ordinary prior + DeepSeek prior,
        # NOT DeepSeek prior for both images.
        est_ord = await indexer.estimate([str(ordinary_dir)], device="gpu")
        est_ds = await indexer.estimate([str(ds_dir)], device="gpu")
        est_mix = await indexer.estimate([str(ordinary_dir), str(ds_dir)], device="gpu")
        assert est_ds["estimated_seconds"] > est_ord["estimated_seconds"] * 4.0
        assert est_mix["estimated_seconds"] == pytest.approx(
            est_ord["estimated_seconds"] + est_ds["estimated_seconds"], abs=0.02
        )

        # Seed ordinary rate (10 img/s => 0.10 s/img): must apply ONLY to ordinary_dir.
        ord_key = indexer._rate_pipeline_key("image", deepseek_ocr=False)
        ds_key = indexer._rate_pipeline_key("image", deepseek_ocr=True)
        assert ord_key != ds_key
        store.upsert_throughput_rates(
            [
                ThroughputRate(
                    pipeline_key=ord_key,
                    device="gpu",
                    kind="image",
                    bytes_per_sec=100_000.0,
                    files_per_sec=10.0,
                    sample_files=10,
                    sample_bytes=100_000,
                )
            ]
        )
        indexer._throughput_rates = store.load_throughput_rates()

        est_ord_seeded = await indexer.estimate([str(ordinary_dir)], device="gpu")
        est_ds_seeded = await indexer.estimate([str(ds_dir)], device="gpu")
        assert est_ord_seeded["estimated_seconds"] == pytest.approx(0.10, abs=0.02)
        assert est_ds_seeded["estimated_seconds"] == pytest.approx(
            est_ds["estimated_seconds"], abs=0.02
        )

        # Indexing both folders records separate calibration keys for ordinary vs DeepSeek.
        fake_now = [100.0]

        async def _tick() -> None:
            fake_now[0] += 0.5

        indexer.clock = lambda: fake_now[0]
        indexer.set_control_barrier(_tick)
        await indexer.index_folders([str(ordinary_dir), str(ds_dir)], batch_size=2, device="gpu")
        saved = store.load_throughput_rates()
        assert (ord_key, "gpu", "image") in saved
        assert (ds_key, "gpu", "image") in saved
    finally:
        store.close()


async def test_live_status_eta_matches_zero_vram_cpu_admission_and_ignores_mismatched_local_rate(
    tmp_path: Path,
) -> None:
    """R4: At 0 free VRAM, status ETA matches CPU admission and ignores stale GPU local rates."""
    root = tmp_path / "docs"
    root.mkdir()
    (root / "big.txt").write_text("hello world " * 400_000, encoding="utf-8")

    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer, _, _ = _make_indexer(
            store,
            model_id="Qwen/Qwen3-VL-Embedding-2B",
            simulate_gpu=True,
            peak_vram_mib=7168,
            free_vram_mib=0,
        )
        est = await indexer.estimate([str(root)], device="auto")
        assert est["estimated_device"] == "cpu"

        from media_index.indexer import _IndexJob, _Request

        req = _Request(
            id=1,
            job=_IndexJob(
                roots=(root,),
                excludes=None,
                steps=None,
                batch_size=1,
                pool="mean",
                device="auto",
            ),
            key=("r4",),
            state="running",
        )
        doc_size = (root / "big.txt").stat().st_size
        req.found([(str(root / "big.txt"), doc_size, "document")], now=10.0)
        # Attach a stale GPU local rate to verify status ignores it when admission predicts CPU.
        ks = req.by_slice[("document", False)]
        ks.last_device = "gpu"
        ks.files_per_sec = 50.0
        indexer._requests[1] = req

        st = await indexer.status()
        run = st["indexing"]["runs"][0]
        assert run["eta_seconds"] == pytest.approx(est["estimated_seconds"], abs=0.2)
    finally:
        store.close()


async def test_cold_load_counts_each_selected_device_for_audio_cpu_fallback_and_mixed_work(
    tmp_path: Path,
) -> None:
    """R5: Cold load sums unloaded models per selected device for CPU audio fallback & mixed."""
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    (audio_dir / "clip.wav").write_bytes(b"RIFF" + b"\x00" * 10_000)
    mix_dir = tmp_path / "mix"
    _write_png(mix_dir / "img.png")
    (mix_dir / "clip.wav").write_bytes(b"RIFF" + b"\x00" * 10_000)

    asr = _StubGpuAsr(peak_vram_mib=1536, gpu_resident=False)
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        backend = StubImageBackend(
            dim=16, model_id="siglip-test", peak_vram_mib=3072, simulate_gpu=True
        )

        def _unloaded(with_audio: bool) -> int:
            need = 0 if backend.gpu_resident else backend.peak_vram_mib
            if with_audio and not asr.gpu_resident:
                need += asr.peak_vram_mib
            return need

        # 5500 MiB free: fits embedding+headroom (3072+2048=5120) on GPU,
        # but NOT embedding+ASR+headroom (3072+1536+2048=6656) -> audio falls back to CPU.
        gpu = GpuResourceManager(
            peak_vram_mib=3072 + 1536,
            unload_callback=backend.unload_gpu,
            is_gpu_resident=lambda: backend.gpu_resident or asr.gpu_resident,
            supports_gpu=True,
            vram_probe=_FixedVramProbe(5500),
            unloaded_vram_mib=_unloaded,
        )
        indexer = MediaIndexer(
            store=store,
            backend=backend,
            gpu=gpu,
            audio_options=AudioPipelineOptions(asr=asr, captioner=DeterministicAcousticCaptioner()),
        )

        # Audio-only: runs on CPU -> CPU embedding (4.0s) + CPU ASR (4.0s) = 8.0s.
        est_aud = await indexer.estimate([str(audio_dir)], device="auto")
        assert est_aud["estimated_device"] == "cpu"
        assert est_aud["cold_load_seconds"] == pytest.approx(8.0)

        # Mixed image (GPU) + audio (CPU): GPU embed (3.0s) + CPU embed (4.0s) + CPU ASR (4.0s).
        est_mix = await indexer.estimate([str(mix_dir)], device="auto")
        assert est_mix["estimated_device"] == "gpu"
        assert est_mix["cold_load_seconds"] == pytest.approx(11.0)
    finally:
        store.close()


async def test_predict_devices_probes_once_off_event_loop_and_skips_when_empty(
    tmp_path: Path,
) -> None:
    """R6: VRAM probe runs off the event loop, at most once per estimate, and 0x when empty."""
    import time as _time

    class _SlowCountingProbe:
        def __init__(self) -> None:
            self.calls = 0

        def driver_vram_free_bytes(self) -> int:
            self.calls += 1
            _time.sleep(0.08)
            return 24576 * 1024 * 1024

    mix_dir = tmp_path / "mix"
    _write_png(mix_dir / "img.png")
    (mix_dir / "clip.wav").write_bytes(b"RIFF" + b"\x00" * 10_000)
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()

    probe = _SlowCountingProbe()
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        backend = StubImageBackend(dim=16, peak_vram_mib=4096, simulate_gpu=True)
        gpu = GpuResourceManager(
            peak_vram_mib=4096,
            unload_callback=backend.unload_gpu,
            is_gpu_resident=lambda: backend.gpu_resident,
            supports_gpu=True,
            vram_probe=probe,
        )
        indexer = MediaIndexer(store=store, backend=backend, gpu=gpu)

        # Empty folder: 0 pending files -> zero VRAM probe calls.
        est_empty = await indexer.estimate([str(empty_dir)], device="auto")
        assert est_empty["pending_files"] == 0
        assert probe.calls == 0

        # Mixed image + audio folder: only 1 off-loop probe, and concurrent coroutines keep ticking.
        ticks = [0]

        async def _heartbeat() -> None:
            for _ in range(4):
                await asyncio.sleep(0.01)
                ticks[0] += 1

        hb = asyncio.create_task(_heartbeat())
        est_mix = await indexer.estimate([str(mix_dir)], device="auto")
        await hb
        assert est_mix["pending_files"] == 2
        assert probe.calls == 1
        assert ticks[0] == 4
    finally:
        store.close()


async def test_slow_valid_video_sample_is_not_clamped_to_10s(tmp_path: Path) -> None:
    """R7: A legitimate 40 s first warm video persists 0.025 files/s, not a 10 s clamped rate."""
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer, _, _ = _make_indexer(store, model_id="model-r7")
        from media_index.indexer import _IndexJob, _Request

        req = _Request(
            id=1,
            job=_IndexJob(
                roots=(tmp_path,),
                excludes=None,
                steps=None,
                batch_size=1,
                pool="mean",
                device="cpu",
            ),
            key=("r7",),
        )
        req.found([("/clip.mp4", 40_000_000, "video")], now=100.0)
        req.advance(
            "/clip.mp4",
            now=140.0,
            device_used="cpu",
            on_rate_sample=indexer._record_rate_sample,
        )
        indexer._persist_dirty_rates(force=True)

        rates = store.load_throughput_rates()
        key = (indexer._rate_pipeline_key("video"), "cpu", "video")
        assert rates[key].files_per_sec == pytest.approx(1.0 / 40.0, rel=0.01)
        assert rates[key].bytes_per_sec == pytest.approx(1_000_000.0, rel=0.01)
    finally:
        store.close()


async def test_concurrent_indexers_merge_throughput_observations_without_loss(
    tmp_path: Path,
) -> None:
    """R8: Two concurrent indexers on the same DB merge sample counts and rates atomically."""
    db_path = tmp_path / "shared.db"
    store1 = MediaIndexStore(db_path)
    store2 = MediaIndexStore(db_path)
    try:
        idx1, _, _ = _make_indexer(store1, model_id="model-r8")
        idx2, _, _ = _make_indexer(store2, model_id="model-r8")

        idx1._record_rate_sample("image", False, "cpu", 10_000.0, 2.0, 10, 50_000)
        idx2._record_rate_sample("image", False, "cpu", 40_000.0, 8.0, 20, 100_000)

        idx1._persist_dirty_rates(force=True)
        idx2._persist_dirty_rates(force=True)

        rates = store1.load_throughput_rates()
        key = (idx1._rate_pipeline_key("image"), "cpu", "image")
        merged = rates[key]
        assert merged.sample_files == 30
        assert merged.sample_bytes == 150_000
        # Blended between writer 1 (2.0) and writer 2 (8.0), not overwriting with 8.0.
        assert merged.files_per_sec is not None
        assert 2.0 < merged.files_per_sec < 8.0
    finally:
        store1.close()
        store2.close()


async def test_hybrid_multimodal_backend_detects_cold_layout_when_retrieval_warm(
    tmp_path: Path,
) -> None:
    """R9: Warm retrieval_backend + cold layout_backend is still treated as cold."""
    from media_index.multimodal_backends import HybridLayoutRetrievalBackend

    retrieval = StubImageBackend(dim=16, model_id="ret-4b", peak_vram_mib=10240, simulate_gpu=True)
    layout = StubImageBackend(dim=16, model_id="lay-2b", peak_vram_mib=3072, simulate_gpu=True)
    retrieval._gpu_resident = True  # retrieval warm, layout still cold

    hybrid = HybridLayoutRetrievalBackend(retrieval_backend=retrieval, layout_backend=layout)
    root = tmp_path / "imgs"
    _write_png(root / "a.png")

    store = MediaIndexStore(tmp_path / "index.db")
    try:
        gpu = GpuResourceManager(
            peak_vram_mib=hybrid.peak_vram_mib,
            unload_callback=hybrid.unload_gpu,
            is_gpu_resident=lambda: hybrid.gpu_resident,
            supports_gpu=True,
            vram_probe=_FixedVramProbe(24576),
        )
        indexer = MediaIndexer(store=store, backend=hybrid, gpu=gpu)
        assert indexer._is_model_cold_for_batch("gpu", with_audio=False) is True
        est = await indexer.estimate([str(root)], device="gpu")
        # Layout (3072 MiB) is cold -> 3.0 s GPU load; retrieval (10240 MiB) is warm -> 0.0 s.
        assert est["cold_load_seconds"] == pytest.approx(3.0)

        layout._gpu_resident = True
        assert indexer._is_model_cold_for_batch("gpu", with_audio=False) is False
        est_warm = await indexer.estimate([str(root)], device="gpu")
        assert est_warm["cold_load_seconds"] == 0.0
    finally:
        store.close()


async def test_mixed_ocr_batch_separates_ordinary_and_deepseek_calibrations(
    tmp_path: Path,
) -> None:
    """R10: One batch mixing ordinary OCR (1 s) and DeepSeek OCR (10 s) calibrates each cleanly."""
    ordinary_dir = tmp_path / "ordinary"
    ds_dir = tmp_path / "deepseek"
    _write_png(ordinary_dir / "ord.png", (10, 20, 30))
    _write_png(ds_dir / "ds.png", (40, 50, 60))

    fake_now = [100.0]

    def _ocr_fn(image_bytes: bytes, langs: str) -> tuple[str, None]:
        _ = (image_bytes, langs)
        fake_now[0] += 1.0
        return ("sufficient ordinary text to avoid low-char escalation", None)

    ds_stage = _StubDeepSeekStage(on_call=lambda: fake_now.__setitem__(0, fake_now[0] + 9.0))

    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer, _, _ = _make_indexer(
            store,
            document_options=DocumentExtractionOptions(ocr_fn=_ocr_fn, deepseek_stage=ds_stage),
        )
        indexer.clock = lambda: fake_now[0]
        indexer.add_root(str(ordinary_dir), deepseek_ocr=False)
        indexer.add_root(str(ds_dir), deepseek_ocr=True)

        res = await indexer.index_folders([str(ordinary_dir), str(ds_dir)], batch_size=2)
        assert res["indexed"] == 2
        assert ds_stage.calls == 1

        rates = store.load_throughput_rates()
        ord_key = indexer._rate_pipeline_key("image", deepseek_ocr=False)
        ds_key = indexer._rate_pipeline_key("image", deepseek_ocr=True)
        assert rates[(ord_key, "cpu", "image")].files_per_sec == pytest.approx(1.0, rel=0.05)
        assert rates[(ds_key, "cpu", "image")].files_per_sec == pytest.approx(0.1, rel=0.05)
    finally:
        store.close()


async def test_overlapping_roots_match_discovery_execution_and_rate_attribution(
    tmp_path: Path,
) -> None:
    """R11 & R19: [parent, child] and [child, parent] both use child's settings and rate slice."""
    parent = tmp_path / "parent"
    child = parent / "child"
    _write_png(child / "img.png")

    fake_now = [50.0]

    def _ocr_fn(image_bytes: bytes, langs: str) -> tuple[str, None]:
        _ = (image_bytes, langs)
        fake_now[0] += 1.0
        return ("enough text so deepseek only runs when enabled", None)

    ds_stage = _StubDeepSeekStage(on_call=lambda: fake_now.__setitem__(0, fake_now[0] + 9.0))
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer, _, _ = _make_indexer(
            store,
            document_options=DocumentExtractionOptions(ocr_fn=_ocr_fn, deepseek_stage=ds_stage),
        )
        indexer.clock = lambda: fake_now[0]
        indexer.add_root(str(parent), deepseek_ocr=False)
        indexer.add_root(str(child), deepseek_ocr=True)

        # Estimate and index must agree regardless of [parent, child] vs [child, parent] order.
        est_pc = await indexer.estimate([str(parent), str(child)], device="cpu")
        est_cp = await indexer.estimate([str(child), str(parent)], device="cpu")
        assert est_pc["pending_files"] == 1
        assert est_pc["estimated_seconds"] == est_cp["estimated_seconds"]

        res = await indexer.index_folders([str(parent), str(child)], batch_size=1)
        assert res["indexed"] == 1
        assert ds_stage.calls == 1

        rates = store.load_throughput_rates()
        ord_key = indexer._rate_pipeline_key("image", deepseek_ocr=False)
        ds_key = indexer._rate_pipeline_key("image", deepseek_ocr=True)
        assert (ds_key, "cpu", "image") in rates
        assert (ord_key, "cpu", "image") not in rates
    finally:
        store.close()


async def test_unused_cold_models_do_not_suppress_samples_or_add_unreachable_cold_load(
    tmp_path: Path,
) -> None:
    """R12: Unreachable retrieval or unloaded unused ASR never suppresses steady-state samples."""
    import shutil
    import subprocess

    from media_index.multimodal_backends import HybridLayoutRetrievalBackend

    # Part 1: Hybrid backend whose retrieval_backend has no encode_images_multi_vector.
    retrieval = StubImageBackend(dim=16, model_id="ret-text", peak_vram_mib=3072, simulate_gpu=True)
    layout = StubImageBackend(dim=16, model_id="lay-img", peak_vram_mib=3072, simulate_gpu=True)
    layout._gpu_resident = True  # layout warm, retrieval cold and unreachable for images
    hybrid = HybridLayoutRetrievalBackend(retrieval_backend=retrieval, layout_backend=layout)

    img_dir = tmp_path / "imgs"
    for i in range(3):
        _write_png(img_dir / f"img_{i}.png", (i * 40, 80, 120))

    store1 = MediaIndexStore(tmp_path / "hybrid.db")
    try:
        gpu1 = GpuResourceManager(
            peak_vram_mib=hybrid.peak_vram_mib,
            unload_callback=hybrid.unload_gpu,
            is_gpu_resident=lambda: hybrid.gpu_resident,
            supports_gpu=True,
            vram_probe=_FixedVramProbe(24576),
        )
        indexer1 = MediaIndexer(store=store1, backend=hybrid, gpu=gpu1)
        est = await indexer1.estimate([str(img_dir)], device="gpu")
        assert est["cold_load_seconds"] == 0.0

        fake_now = [100.0]

        async def _tick() -> None:
            fake_now[0] += 0.5

        indexer1.clock = lambda: fake_now[0]
        indexer1.set_control_barrier(_tick)
        res1 = await indexer1.index_folders([str(img_dir)], batch_size=2, device="gpu")
        assert res1["indexed"] == 3
        rates1 = store1.load_throughput_rates()
        assert (indexer1._rate_pipeline_key("image"), "gpu", "image") in rates1
    finally:
        store1.close()

    # Part 2: Silent MP4 with unloaded ASR configured still persists video throughput.
    if shutil.which("ffmpeg") is None:
        return
    vid_dir = tmp_path / "vids"
    vid_dir.mkdir()
    mp4 = vid_dir / "silent.mp4"
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=64x64:d=1:r=5",
            "-an",
            "-c:v",
            "libx264",
            str(mp4),
        ],
        capture_output=True,
        check=False,
        timeout=20.0,
    )
    if proc.returncode != 0:
        return

    asr = _StubGpuAsr(peak_vram_mib=1536, gpu_resident=False)
    store2 = MediaIndexStore(tmp_path / "vid.db")
    try:
        indexer2, backend2, _ = _make_indexer(
            store2,
            model_id="vid-model",
            simulate_gpu=True,
            peak_vram_mib=3072,
            audio_options=AudioPipelineOptions(asr=asr, captioner=DeterministicAcousticCaptioner()),
        )
        backend2._gpu_resident = True
        fake_now2 = [200.0]

        async def _tick2() -> None:
            fake_now2[0] += 0.5

        indexer2.clock = lambda: fake_now2[0]
        indexer2.set_control_barrier(_tick2)
        res2 = await indexer2.index_folders([str(vid_dir)], batch_size=1, device="gpu")
        assert res2["indexed"] == 1
        assert asr.gpu_resident is False
        rates2 = store2.load_throughput_rates()
        assert (indexer2._rate_pipeline_key("video"), "gpu", "video") in rates2
    finally:
        store2.close()


async def test_dataloader_all_read_error_window_does_not_leak_into_next_batch(
    tmp_path: Path,
) -> None:
    """R13: A 100 s all-read-error DataLoader window must advance the anchor and not taint warm."""
    root = tmp_path / "imgs"
    paths = [root / f"img_{i}.png" for i in range(4)]
    for i, p in enumerate(paths):
        _write_png(p, (i * 50, 90, 140))

    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer, backend, _ = _make_indexer(
            store, model_id="model-r13", simulate_gpu=True, peak_vram_mib=3072
        )
        backend._gpu_resident = True
        fake_now = [100.0]
        orig_encode = backend.encode_image_bytes

        def _timed_encode(items: Any, *, pool: Any = "mean", device: DeviceUsed = "cpu") -> Any:
            fake_now[0] += 0.5
            return orig_encode(items, pool=pool, device=device)

        backend.encode_image_bytes = _timed_encode  # type: ignore[method-assign]
        indexer.clock = lambda: fake_now[0]

        from media_index import indexer as indexer_mod

        orig_read = indexer_mod._read_and_prepare_window
        # Fail the first window by content, not call order: the IO pool reads windows
        # concurrently, so a later window's read can start first and its clock jump would land
        # inside the good batch's measured interval.
        first_name = paths[0].name

        def _fail_first_window(*args: Any, **kwargs: Any) -> Any:
            chunk = args[0]
            if any(Path(item[1]).name == first_name for item in chunk):
                fake_now[0] += 100.0
                return indexer_mod._ReadWindow(
                    read_images=[],
                    read_others=[],
                    read_errors=[
                        (item[0], str(item[1]), item[3], item[4], item[5], "missing", True)
                        for item in chunk
                    ],
                )
            return orig_read(*args, **kwargs)

        orig_attr = indexer_mod._read_and_prepare_window
        indexer_mod._read_and_prepare_window = _fail_first_window
        try:
            res = await indexer.index_folders([str(root)], batch_size=2, device="gpu")
        finally:
            indexer_mod._read_and_prepare_window = orig_attr

        assert res["indexed"] == 2
        rates = store.load_throughput_rates()
        key = (indexer._rate_pipeline_key("image"), "gpu", "image")
        assert rates[key].files_per_sec == pytest.approx(4.0, rel=0.05)
    finally:
        store.close()


async def test_predict_devices_conservative_when_model_loads_during_vram_probe() -> None:
    """R14: Pre-load free VRAM (5 GiB) must not pair with post-load residency (2 GiB need)."""
    resident = [False]

    class _RaceProbe:
        def driver_vram_free_bytes(self) -> int:
            # Capture pre-load 5 GiB free, then simulate 4 GiB model finishing load concurrently.
            free = 5 * 1024 * 1024 * 1024
            resident[0] = True
            return free

    gpu = GpuResourceManager(
        peak_vram_mib=4096,
        unload_callback=lambda: None,
        is_gpu_resident=lambda: resident[0],
        supports_gpu=True,
        vram_probe=_RaceProbe(),
        headroom_mib=2048,
    )
    embed_dev, audio_dev = await gpu.predict_devices("auto", need_embed=True, need_audio=False)
    assert (embed_dev, audio_dev) == ("cpu", "cpu")


async def test_status_probes_vram_once_off_event_loop_for_both_eta_and_telemetry(
    tmp_path: Path,
) -> None:
    """R15: status() calls VRAM probe once, off the event loop, matching ETA and gpu telemetry."""
    import threading as _threading

    main_tid = _threading.get_ident()
    probe_threads: list[str] = []

    class _TrackingProbe:
        def driver_vram_free_bytes(self) -> int:
            probe_threads.append("event-loop" if _threading.get_ident() == main_tid else "worker")
            return 0  # 0 free VRAM -> CPU admission

    root = tmp_path / "docs"
    root.mkdir()
    (root / "big.txt").write_text("hello world " * 400_000, encoding="utf-8")

    store = MediaIndexStore(tmp_path / "index.db")
    try:
        backend = StubImageBackend(
            dim=16, model_id="Qwen/Qwen3-VL-Embedding-2B", peak_vram_mib=7168, simulate_gpu=True
        )
        gpu = GpuResourceManager(
            peak_vram_mib=7168,
            unload_callback=backend.unload_gpu,
            is_gpu_resident=lambda: backend.gpu_resident,
            supports_gpu=True,
            vram_probe=_TrackingProbe(),
        )
        indexer = MediaIndexer(store=store, backend=backend, gpu=gpu)

        from media_index.indexer import _IndexJob, _Request

        req = _Request(
            id=1,
            job=_IndexJob(
                roots=(root,),
                excludes=None,
                steps=None,
                batch_size=1,
                pool="mean",
                device="auto",
            ),
            key=("r15",),
            state="running",
        )
        req.found([(str(root / "big.txt"), (root / "big.txt").stat().st_size, "document")], now=1.0)
        indexer._requests[1] = req

        st = await indexer.status()
        assert probe_threads == ["worker"]
        assert st["gpu"]["driver_vram_free_bytes"] == 0
        # CPU cold prior + CPU cold load for ~4.8 MB document is ~106 s (GPU would be ~27 s).
        assert st["indexing"]["runs"][0]["eta_seconds"] > 80.0
    finally:
        store.close()


async def test_sqlite_ewma_merge_is_invariant_to_flush_grouping(tmp_path: Path) -> None:
    """R16: Observations [100, 1, 1] produce the exact same persisted EWMA regardless of flushes."""
    db_grouped = tmp_path / "grouped.db"
    db_each = tmp_path / "each.db"

    store_g = MediaIndexStore(db_grouped)
    store_e = MediaIndexStore(db_each)
    try:
        idx_g, _, _ = _make_indexer(store_g, model_id="model-r16")
        idx_e, _, _ = _make_indexer(store_e, model_id="model-r16")

        # Grouped: flush after [100], then flush [1, 1] together.
        idx_g._record_rate_sample("image", False, "cpu", 1000.0, 100.0, 1, 10)
        idx_g._persist_dirty_rates(force=True)
        idx_g._record_rate_sample("image", False, "cpu", 10.0, 1.0, 1, 10)
        idx_g._record_rate_sample("image", False, "cpu", 10.0, 1.0, 1, 10)
        idx_g._persist_dirty_rates(force=True)

        # Separate: flush after every single observation.
        for fps in (100.0, 1.0, 1.0):
            idx_e._record_rate_sample("image", False, "cpu", fps * 10.0, fps, 1, 10)
            idx_e._persist_dirty_rates(force=True)

        key = (idx_g._rate_pipeline_key("image"), "cpu", "image")
        rate_g = store_g.load_throughput_rates()[key]
        rate_e = store_e.load_throughput_rates()[key]
        expected_fps = 0.7 * (0.7 * 100.0 + 0.3 * 1.0) + 0.3 * 1.0  # 49.51
        assert rate_g.sample_files == 3
        assert rate_e.sample_files == 3
        assert rate_g.files_per_sec == pytest.approx(expected_fps, rel=1e-9)
        assert rate_e.files_per_sec == pytest.approx(expected_fps, rel=1e-9)
    finally:
        store_g.close()
        store_e.close()


async def test_folder_deepseek_flag_ignored_without_deepseek_stage(tmp_path: Path) -> None:
    """R17: Without deepseek_stage installed, folder deepseek_ocr does not alter prior or key."""
    folder = tmp_path / "imgs"
    _write_png(folder / "a.png")

    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer, _, _ = _make_indexer(store, model_id="model-r17")
        assert indexer._rate_pipeline_key("image", deepseek_ocr=False) == (
            indexer._rate_pipeline_key("image", deepseek_ocr=True)
        )
        est_before = await indexer.estimate([str(folder)], device="cpu")
        indexer.add_root(str(folder), deepseek_ocr=True)
        est_after = await indexer.estimate([str(folder)], device="cpu")
        assert est_after["estimated_seconds"] == est_before["estimated_seconds"]
    finally:
        store.close()


async def test_deepseek_low_text_fallback_and_pdf_opt_in_with_ocr_disabled_use_distinct_keys(
    tmp_path: Path,
) -> None:
    """R18: Image low-text fallback gets deepseek=auto; PDF forced opt-in gets deepseek=1 even
    when enable_ocr=False, never polluting ordinary OCR keys."""
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        idx_plain, _, _ = _make_indexer(store, model_id="model-r18")
        idx_auto, _, _ = _make_indexer(
            store,
            model_id="model-r18",
            document_options=DocumentExtractionOptions(
                enable_ocr=True, deepseek_stage=_StubDeepSeekStage()
            ),
        )
        idx_pdf_no_ocr, _, _ = _make_indexer(
            store,
            model_id="model-r18",
            document_options=DocumentExtractionOptions(
                enable_ocr=False, deepseek_stage=_StubDeepSeekStage()
            ),
        )

        # Low-text fallback key (deepseek=auto) is distinct from both plain OCR and forced DeepSeek.
        plain_img_key = idx_plain._rate_pipeline_key("image", deepseek_ocr=False)
        auto_img_key = idx_auto._rate_pipeline_key("image", deepseek_ocr=False)
        forced_img_key = idx_auto._rate_pipeline_key("image", deepseek_ocr=True)
        assert plain_img_key != auto_img_key
        assert auto_img_key != forced_img_key
        assert "deepseek=auto" in auto_img_key
        assert "deepseek=1" in forced_img_key

        # PDF with enable_ocr=False still executes forced DeepSeek opt-in -> deepseek=1 key.
        pdf_plain_key = idx_pdf_no_ocr._rate_pipeline_key("pdf", deepseek_ocr=False)
        pdf_forced_key = idx_pdf_no_ocr._rate_pipeline_key("pdf", deepseek_ocr=True)
        assert pdf_plain_key != pdf_forced_key
        assert "deepseek=1" in pdf_forced_key
    finally:
        store.close()


async def test_status_evaluates_both_embed_and_audio_budgets_when_run_switches_mid_probe(
    tmp_path: Path,
) -> None:
    """R20: A new audio run starting while status() probes VRAM gets audio's CPU admission."""
    img_dir = tmp_path / "imgs"
    aud_dir = tmp_path / "aud"
    _write_png(img_dir / "a.png")
    aud_dir.mkdir()
    wav = aud_dir / "clip.wav"
    wav.write_bytes(b"RIFF" + b"\x00" * 500_000)

    asr = _StubGpuAsr(peak_vram_mib=1536, gpu_resident=False)
    store = MediaIndexStore(tmp_path / "index.db")
    try:
        backend = StubImageBackend(
            dim=16, model_id="siglip-r20", peak_vram_mib=3072, simulate_gpu=True
        )

        def _unloaded(with_audio: bool) -> int:
            need = 0 if backend.gpu_resident else backend.peak_vram_mib
            if with_audio and not asr.gpu_resident:
                need += asr.peak_vram_mib
            return need

        # 5500 MiB free: fits image (3072+2048=5120) on GPU, but audio (6656) falls back to CPU.
        from media_index.indexer import _IndexJob, _Request

        img_req = _Request(
            id=1,
            job=_IndexJob(
                roots=(img_dir,),
                excludes=None,
                steps=None,
                batch_size=1,
                pool="mean",
                device="auto",
            ),
            key=("img",),
            state="running",
        )
        img_req.found(
            [(str(img_dir / "a.png"), (img_dir / "a.png").stat().st_size, "image")], now=1.0
        )
        aud_req = _Request(
            id=2,
            job=_IndexJob(
                roots=(aud_dir,),
                excludes=None,
                steps=None,
                batch_size=1,
                pool="mean",
                device="auto",
            ),
            key=("aud",),
            state="running",
        )
        aud_req.found([(str(wav), wav.stat().st_size, "audio")], now=1.0)

        indexer_ref: list[MediaIndexer] = []

        class _SwitchingProbe:
            def driver_vram_free_bytes(self) -> int:
                # While status() probes VRAM for img_req, img_req ends and aud_req starts!
                if indexer_ref:
                    idx = indexer_ref[0]
                    idx._requests.pop(1, None)
                    idx._requests[2] = aud_req
                return 5500 * 1024 * 1024

        gpu = GpuResourceManager(
            peak_vram_mib=3072 + 1536,
            unload_callback=backend.unload_gpu,
            is_gpu_resident=lambda: backend.gpu_resident or asr.gpu_resident,
            supports_gpu=True,
            vram_probe=_SwitchingProbe(),
            unloaded_vram_mib=_unloaded,
        )
        indexer = MediaIndexer(
            store=store,
            backend=backend,
            gpu=gpu,
            audio_options=AudioPipelineOptions(asr=asr, captioner=DeterministicAcousticCaptioner()),
        )
        indexer_ref.append(indexer)
        indexer._requests[1] = img_req

        est_aud = await indexer.estimate([str(aud_dir)], device="auto")
        assert est_aud["estimated_device"] == "cpu"

        st = await indexer.status()
        assert len(st["indexing"]["runs"]) == 1
        assert st["indexing"]["runs"][0]["request"] == 2
        assert st["indexing"]["runs"][0]["eta_seconds"] == pytest.approx(
            est_aud["estimated_seconds"], abs=0.2
        )
    finally:
        store.close()


async def test_corrupt_audio_decode_fallback_does_not_calibrate_audio_rate(tmp_path: Path) -> None:
    """R23: Filename-only decode_fallback audio skips rate recording and advances the anchor."""
    root = tmp_path / "audio"
    root.mkdir()
    corrupt = root / "corrupt.wav"
    corrupt.write_bytes(b"not a valid wav header" * 10_000)

    store = MediaIndexStore(tmp_path / "index.db")
    try:
        indexer, _, _ = _make_indexer(store, model_id="model-r23")
        fake_now = [100.0]

        async def _tick() -> None:
            fake_now[0] += 0.5

        indexer.clock = lambda: fake_now[0]
        indexer.set_control_barrier(_tick)

        res = await indexer.index_folders([str(root)], batch_size=1)
        assert res["indexed"] == 1
        rates = store.load_throughput_rates()
        assert (indexer._rate_pipeline_key("audio"), "cpu", "audio") not in rates
    finally:
        store.close()
