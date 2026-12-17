"""Tests for TransformersLayoutBackend, GPU/CPU agreement, VRAM budgets, CLI, and eval harness."""

from __future__ import annotations

import importlib.util
import io
import math
import os
import sys
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from media_index.backend import (
    DEFAULT_LAYOUT_MODEL_ID,
    StubImageBackend,
    TransformersLayoutBackend,
    create_backend,
)
from media_index.cli import _build_runtime, main
from media_index.gpu_manager import GpuResourceManager
from media_index.indexer import MediaIndexer
from media_index.protocol import ProtocolError
from media_index.store import MediaIndexStore
from media_index.transformers_backend import (
    KNOWN_LAYOUT_MODELS,
    QWEN3_VL_MAX_PIXELS,
    smart_resize_qwen3_vl,
)


def _make_png_bytes(rgb: tuple[int, int, int], size: tuple[int, int] = (32, 32)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=rgb).save(buf, format="PNG")
    return buf.getvalue()


def _load_eval_module() -> Any:
    eval_path = Path(__file__).resolve().parent.parent / "evals" / "image_layout_eval.py"
    spec = importlib.util.spec_from_file_location("image_layout_eval", eval_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _mock_eval_torch(monkeypatch: pytest.MonkeyPatch, mod: Any, fake_torch: object) -> None:
    real_torch = sys.modules.get("torch")
    mann_whitney_p: Callable[[Sequence[float], Sequence[float]], float | None] = mod._mann_whitney_p

    def mann_whitney_without_fake_torch(a: Sequence[float], b: Sequence[float]) -> float | None:
        # SciPy checks sys.modules for torch during both import and calculation.
        with monkeypatch.context() as stats_patch:
            if real_torch is None:
                stats_patch.delitem(sys.modules, "torch")
            else:
                stats_patch.setitem(sys.modules, "torch", real_torch)
            return mann_whitney_p(a, b)

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(mod, "_mann_whitney_p", mann_whitney_without_fake_torch)


class _FakeTensor:
    """Minimal NumPy-backed tensor implementing the subset used by TransformersLayoutBackend."""

    def __init__(self, data: np.ndarray, *, device: str = "cpu", dtype: str = "float32") -> None:
        self._data = np.asarray(data, dtype=np.float32)
        self.device = device
        self.dtype = dtype

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(x) for x in self._data.shape)

    def to(self, device: Any = None, dtype: Any = None) -> _FakeTensor:
        new_dev = str(device) if device is not None else self.device
        new_dtype = str(dtype) if dtype is not None else self.dtype
        return _FakeTensor(self._data.copy(), device=new_dev, dtype=new_dtype)

    def detach(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._data.astype(np.float32, copy=True)

    def flip(self, dims: list[int]) -> _FakeTensor:
        return _FakeTensor(
            np.flip(self._data, axis=tuple(dims)).copy(),
            device=self.device,
            dtype=self.dtype,
        )

    def argmax(self, dim: int) -> _FakeTensor:
        return _FakeTensor(
            np.argmax(self._data, axis=dim).astype(np.float32),
            device=self.device,
            dtype="int64",
        )

    def __sub__(self, other: Any) -> _FakeTensor:
        rhs = other._data if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._data - rhs, device=self.device, dtype=self.dtype)

    def __rsub__(self, other: Any) -> _FakeTensor:
        return _FakeTensor(other - self._data, device=self.device, dtype=self.dtype)

    def __getitem__(self, idx: Any) -> _FakeTensor:
        if isinstance(idx, tuple) and len(idx) == 2:
            r = idx[0]._data.astype(np.int64)
            c = idx[1]._data.astype(np.int64)
            return _FakeTensor(self._data[r, c], device=self.device, dtype=self.dtype)
        return _FakeTensor(self._data[idx], device=self.device, dtype=self.dtype)


class _FakeCudaModule:
    def __init__(self, *, available: bool = True) -> None:
        self._available = available
        self.empty_cache_calls = 0
        self.sync_calls = 0

    def is_available(self) -> bool:
        return self._available

    def device_count(self) -> int:
        return 1 if self._available else 0

    def synchronize(self, _device: int = 0) -> None:
        self.sync_calls += 1

    def empty_cache(self) -> None:
        self.empty_cache_calls += 1


class _NoOpContext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_args: object) -> None:
        return None


def _make_fake_torch(*, cuda_available: bool = True) -> SimpleNamespace:
    cuda = _FakeCudaModule(available=cuda_available)
    return SimpleNamespace(
        float32="float32",
        bfloat16="bfloat16",
        float16="float16",
        bool="bool",
        cuda=cuda,
        device=lambda name: str(name),
        inference_mode=lambda: _NoOpContext(),
        arange=lambda n, device="cpu": _FakeTensor(np.arange(n, dtype=np.float32), device=device),
    )


class _FakeSiglipModel:
    """Deterministic SigLIP-shaped model producing matching CPU/GPU vectors."""

    def __init__(self, dim: int, device: str) -> None:
        self.dim = dim
        self.device = device
        self.image_calls = 0
        self.text_calls = 0

    def eval(self) -> _FakeSiglipModel:
        return self

    def _project_pixels(self, pixel_values: _FakeTensor) -> np.ndarray:
        arr = pixel_values._data  # (B, 6): left-half RGB + right-half RGB
        out = np.zeros((arr.shape[0], self.dim), dtype=np.float32)
        out[:, 0:6] = arr
        out[:, 6:9] = arr[:, 0:3] * arr[:, 3:6] + 0.1
        if self.device.startswith("cuda"):
            out += 1e-6
        return out

    def get_image_features(self, *, pixel_values: _FakeTensor) -> SimpleNamespace:
        self.image_calls += 1
        return SimpleNamespace(
            pooler_output=_FakeTensor(self._project_pixels(pixel_values), device=self.device)
        )

    def _project_text(self, input_ids: _FakeTensor) -> np.ndarray:
        ids = input_ids._data  # (B, 3) synthetic RGB cue per text
        out = np.zeros((ids.shape[0], self.dim), dtype=np.float32)
        out[:, 0:3] = ids
        out[:, 3:6] = ids
        out[:, 6:9] = ids * 0.5 + 0.1
        if self.device.startswith("cuda"):
            out += 1e-6
        return out

    def get_text_features(
        self, *, input_ids: _FakeTensor, attention_mask: _FakeTensor | None = None
    ) -> SimpleNamespace:
        del attention_mask
        self.text_calls += 1
        return SimpleNamespace(
            pooler_output=_FakeTensor(self._project_text(input_ids), device=self.device)
        )


class _FakeSiglipProcessor:
    """Fake processor that raises ``Already borrowed`` if entered concurrently."""

    def __init__(self, *, hold_ms: float = 0.0) -> None:
        self._busy_lock = threading.Lock()
        self._hold_ms = hold_ms

    def __call__(
        self,
        *,
        images: list[Image.Image] | None = None,
        text: list[str] | None = None,
        **_kwargs: Any,
    ) -> dict[str, _FakeTensor]:
        if not self._busy_lock.acquire(blocking=False):
            raise RuntimeError("Already borrowed")
        try:
            if self._hold_ms > 0:
                time.sleep(self._hold_ms / 1000.0)
            if images is not None:
                feats: list[np.ndarray] = []
                for img in images:
                    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
                    mid = max(1, arr.shape[1] // 2)
                    left = arr[:, :mid, :].mean(axis=(0, 1))
                    right = arr[:, mid:, :].mean(axis=(0, 1))
                    feats.append(np.concatenate([left, right], axis=0))
                return {"pixel_values": _FakeTensor(np.stack(feats, axis=0))}
            assert text is not None
            rows: list[list[float]] = []
            for item in text:
                low = item.lower()
                rows.append(
                    [
                        1.0 if "red" in low else 0.1,
                        1.0 if "green" in low else 0.1,
                        1.0 if "blue" in low else 0.1,
                    ]
                )
            return {
                "input_ids": _FakeTensor(np.asarray(rows, dtype=np.float32)),
                "attention_mask": _FakeTensor(np.ones((len(rows), 2), dtype=np.float32)),
            }
        finally:
            self._busy_lock.release()


class _StaticVramProbe:
    def __init__(self, free_mib: int) -> None:
        self.free_mib = free_mib

    def driver_vram_free_bytes(self) -> int:
        return self.free_mib * 1024 * 1024


def test_create_backend_stub_and_missing_torch_error(monkeypatch: pytest.MonkeyPatch) -> None:
    stub = create_backend("stub")
    assert isinstance(stub, StubImageBackend)
    assert stub.supports_gpu is False
    assert stub.peak_vram_mib == 0

    def _missing() -> tuple[Any, Any]:
        raise RuntimeError(
            "torch and transformers are required for TransformersLayoutBackend. "
            "Install optional dependencies with 'uv sync --extra gpu' or pass "
            "'--backend stub' for deterministic RGB-patch testing."
        )

    monkeypatch.setattr(
        "media_index.transformers_backend._require_torch_and_transformers", _missing
    )
    with pytest.raises(RuntimeError, match="uv sync --extra gpu"):
        create_backend("transformers")


def test_cli_validation_and_clean_error_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    photos = tmp_path / "photos"
    photos.mkdir()
    (photos / "red.png").write_bytes(_make_png_bytes((240, 20, 20)))
    db_path = tmp_path / "index.db"

    rc = main(["--db", str(db_path), "index", str(photos), "--backend", "stub"])
    assert rc == 0
    captured = capsys.readouterr().out
    assert '"indexed": 1' in captured
    assert '"model_id": "stub-visual-v1"' in captured

    store, indexer = _build_runtime(db_path, backend_kind="stub")
    try:
        assert indexer.backend.supports_gpu is False
        assert len(indexer.vectors(roots=[str(photos)])["vectors"]) == 1
    finally:
        store.close()

    # Unknown MEDIA_INDEX_BACKEND and negative VRAM budgets are rejected via parser.error (exit 2).
    monkeypatch.setenv("MEDIA_INDEX_BACKEND", "stubb")
    with pytest.raises(SystemExit) as exc_bad_env:
        main(["--db", str(db_path), "index", str(photos)])
    assert exc_bad_env.value.code == 2
    monkeypatch.delenv("MEDIA_INDEX_BACKEND", raising=False)

    with pytest.raises(SystemExit) as exc_neg_cli:
        main(
            [
                "--db",
                str(db_path),
                "index",
                str(photos),
                "--backend",
                "stub",
                "--peak-vram-mib",
                "-5",
            ]
        )
    assert exc_neg_cli.value.code == 2

    monkeypatch.setenv("MEDIA_INDEX_PEAK_VRAM_MIB", "-10")
    with pytest.raises(SystemExit) as exc_neg_env:
        main(["--db", str(db_path), "index", str(photos), "--backend", "stub"])
    assert exc_neg_env.value.code == 2
    monkeypatch.delenv("MEDIA_INDEX_PEAK_VRAM_MIB", raising=False)

    # Missing torch/transformers prints a one-line stderr error and returns 2 (no traceback).
    def _missing() -> tuple[Any, Any]:
        raise RuntimeError("torch and transformers are required; install uv sync --extra gpu")

    monkeypatch.setattr(
        "media_index.transformers_backend._require_torch_and_transformers", _missing
    )
    rc_missing = main(["--db", str(db_path), "index", str(photos), "--backend", "transformers"])
    assert rc_missing == 2
    err_out = capsys.readouterr().err
    assert "uv sync --extra gpu" in err_out
    assert "Traceback" not in err_out


async def test_transformers_backend_gpu_cpu_agreement_unload_and_vram_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_torch = _make_fake_torch(cuda_available=True)
    monkeypatch.setattr(
        "media_index.transformers_backend._require_torch_and_transformers",
        lambda: (fake_torch, SimpleNamespace()),
    )

    backend = TransformersLayoutBackend(
        model_id=DEFAULT_LAYOUT_MODEL_ID,
        family="siglip",
        dim=16,
        peak_vram_mib=2816,
        batch_size=2,
        model_factory=lambda dev, _dt: _FakeSiglipModel(16, str(dev)),
        processor_factory=lambda: _FakeSiglipProcessor(hold_ms=5.0),
    )
    assert backend.supports_gpu is True
    assert backend.peak_vram_mib == 2816
    assert backend.gpu_resident is False

    red_bytes = _make_png_bytes((240, 20, 20))
    blue_bytes = _make_png_bytes((20, 30, 235))
    items = [("red", red_bytes), ("corrupt", b"not-an-image"), ("blue", blue_bytes)]

    gpu_vecs, gpu_errs = backend.encode_image_bytes(items, pool="mean", device="gpu")
    assert backend.gpu_resident is True
    assert set(gpu_vecs) == {"red", "blue"}
    assert "corrupt" in gpu_errs

    cpu_vecs, cpu_errs = backend.encode_image_bytes(items, pool="mean", device="cpu")
    assert set(cpu_vecs) == {"red", "blue"}
    assert "corrupt" in cpu_errs

    # Identical layout_space_id and tight numerical agreement across GPU and CPU.
    assert backend.layout_space_id("mean") == f"{DEFAULT_LAYOUT_MODEL_ID}:single_vector:v1:mean"
    for key in ("red", "blue"):
        assert gpu_vecs[key].dtype == np.float32
        assert np.linalg.norm(gpu_vecs[key]) == pytest.approx(1.0, abs=1e-5)
        cos = float(np.dot(gpu_vecs[key], cpu_vecs[key]))
        assert cos >= 0.99999
        assert float(np.max(np.abs(gpu_vecs[key] - cpu_vecs[key]))) < 1e-4

    # Single-vector backend rejects pool="max" rather than returning unaligned cross-modal vectors.
    with pytest.raises(ProtocolError) as exc_lsid:
        backend.layout_space_id("max")
    assert exc_lsid.value.code == "invalid_pool"
    with pytest.raises(ProtocolError) as exc_img_max:
        backend.encode_image_bytes([("red", red_bytes)], pool="max", device="cpu")
    assert exc_img_max.value.code == "invalid_pool"
    with pytest.raises(ProtocolError) as exc_txt_max:
        backend.encode_texts(["red"], pool="max", device="cpu")
    assert exc_txt_max.value.code == "invalid_pool"
    with pytest.raises(ProtocolError) as exc_score_max:
        backend.score_texts_against_vectors(cpu_vecs, ["red"], pool="max", device="cpu")
    assert exc_score_max.value.code == "invalid_pool"

    # Concurrent GPU and CPU text/image calls serialize through _proc_lock (no Already borrowed).
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [
            pool.submit(backend.encode_texts, ["a red sunset", "a blue ocean"], device="gpu"),
            pool.submit(backend.encode_texts, ["a red sunset", "a blue ocean"], device="cpu"),
            pool.submit(backend.encode_image_bytes, [("r", red_bytes)], device="gpu"),
            pool.submit(backend.encode_image_bytes, [("b", blue_bytes)], device="cpu"),
        ]
        for fut in futs:
            fut.result()

    # Text scoring ranks matching color highest and agrees across devices.
    mode_g, scores_g = backend.score_texts_against_vectors(
        gpu_vecs, ["a red sunset", "a blue ocean"], device="gpu"
    )
    mode_c, scores_c = backend.score_texts_against_vectors(
        cpu_vecs, ["a red sunset", "a blue ocean"], device="cpu"
    )
    assert mode_g == mode_c == "cosine"
    assert scores_g["red"][0] > scores_g["red"][1]
    assert scores_g["blue"][1] > scores_g["blue"][0]
    assert scores_g["red"][0] == pytest.approx(scores_c["red"][0], abs=1e-4)

    # EXIF orientation tag (Orientation=6 -> 90 deg CW) embeds identically to upright image.
    upright = Image.new("RGB", (32, 32))
    for y in range(32):
        for x in range(32):
            upright.putpixel((x, y), (240, 20, 20) if x < 16 else (20, 30, 235))
    buf_up = io.BytesIO()
    upright.save(buf_up, format="JPEG", quality=95)
    # Rotate counter-clockwise 90 deg (transpose 270) and tag EXIF Orientation=6 (rotate CW 90).
    rotated = upright.transpose(Image.Transpose.ROTATE_90)
    exif = Image.Exif()
    exif[0x0112] = 6
    buf_exif = io.BytesIO()
    rotated.save(buf_exif, format="JPEG", quality=95, exif=exif)
    exif_vecs, exif_errs = backend.encode_image_bytes(
        [("up", buf_up.getvalue()), ("rot", buf_exif.getvalue())], device="cpu"
    )
    assert not exif_errs
    assert float(np.dot(exif_vecs["up"], exif_vecs["rot"])) >= 0.9999

    # unload_gpu() releases CUDA residency while leaving CPU fallback warm.
    backend.unload_gpu()
    assert backend.gpu_resident is False
    assert fake_torch.cuda.empty_cache_calls == 1
    assert fake_torch.cuda.sync_calls == 1

    # Verify GpuResourceManager + MediaIndexer honor peak_vram_mib + yield leases.
    probe = _StaticVramProbe(free_mib=3000)  # needs 2816 + 2048 = 4864 MiB
    store = MediaIndexStore(tmp_path / "idx.db")
    try:
        gpu = GpuResourceManager(
            peak_vram_mib=backend.peak_vram_mib,
            unload_callback=backend.unload_gpu,
            is_gpu_resident=lambda: backend.gpu_resident,
            supports_gpu=backend.supports_gpu,
            vram_probe=probe,
        )
        indexer = MediaIndexer(store=store, backend=backend, gpu=gpu)
        img_a = tmp_path / "a.png"
        img_b = tmp_path / "b.png"
        img_a.write_bytes(red_bytes)
        img_b.write_bytes(blue_bytes)

        # Tight VRAM: auto routes to CPU, explicit gpu raises insufficient_vram.
        res_cpu = await indexer.embed_images([str(img_a)], device="auto")
        assert res_cpu["device_used"] == "cpu"
        assert res_cpu["layout_space_id"] == backend.layout_space_id("mean")
        assert backend.gpu_resident is False

        with pytest.raises(ProtocolError) as exc_info:
            await indexer.embed_images([str(img_b)], device="gpu")
        assert exc_info.value.code == "insufficient_vram"

        # Ample VRAM: auto routes to GPU and loads weights.
        probe.free_mib = 12000
        res_gpu = await indexer.embed_images([str(img_b)], device="auto")
        assert res_gpu["device_used"] == "gpu"
        assert res_gpu["layout_space_id"] == res_cpu["layout_space_id"]
        assert backend.gpu_resident is True

        # Evict for external GPU job: unloads weights and routes auto back to CPU.
        evicted = await gpu.evict_if_idle(client="explorer", wait_s=1.0, ttl_s=30.0)
        assert evicted["lease_id"] is not None
        assert evicted["gpu_resident"] is False
        assert backend.gpu_resident is False

        img_c = tmp_path / "c.png"
        img_c.write_bytes(_make_png_bytes((20, 220, 30)))
        res_fallback = await indexer.embed_images([str(img_c)], device="auto")
        assert res_fallback["device_used"] == "cpu"
        assert res_fallback["layout_space_id"] == res_gpu["layout_space_id"]
        assert backend.gpu_resident is False
    finally:
        store.close()


def test_partial_gpu_load_oom_reclaims_cuda_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_torch = _make_fake_torch(cuda_available=True)
    monkeypatch.setattr(
        "media_index.transformers_backend._require_torch_and_transformers",
        lambda: (fake_torch, SimpleNamespace()),
    )

    def _oom_factory(_dev: Any, _dt: Any) -> Any:
        raise RuntimeError("CUDA out of memory")

    backend = TransformersLayoutBackend(
        model_id=DEFAULT_LAYOUT_MODEL_ID,
        family="siglip",
        dim=16,
        model_factory=_oom_factory,
        processor_factory=_FakeSiglipProcessor,
    )
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        backend.encode_image_bytes([("a", _make_png_bytes((10, 20, 30)))], device="gpu")
    assert backend.gpu_resident is False
    assert fake_torch.cuda.empty_cache_calls >= 1

    before = fake_torch.cuda.empty_cache_calls
    backend.unload_gpu()
    assert fake_torch.cuda.empty_cache_calls == before + 1


def test_transformers_backend_cpu_only_rejects_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_torch = _make_fake_torch(cuda_available=True)
    monkeypatch.setattr(
        "media_index.transformers_backend._require_torch_and_transformers",
        lambda: (fake_torch, SimpleNamespace()),
    )
    backend = TransformersLayoutBackend(
        model_id=DEFAULT_LAYOUT_MODEL_ID,
        family="siglip",
        dim=16,
        allow_gpu=False,
        model_factory=lambda dev, _dt: _FakeSiglipModel(16, str(dev)),
        processor_factory=_FakeSiglipProcessor,
    )
    assert backend.supports_gpu is False
    assert backend.peak_vram_mib == 0
    with pytest.raises(ProtocolError) as exc_info:
        backend.encode_image_bytes([("a", _make_png_bytes((10, 20, 30)))], device="gpu")
    assert exc_info.value.code == "gpu_unavailable"


def test_smart_resize_qwen3_vl_bounds_and_extreme_aspect_ratios() -> None:
    for size in ((16, 16), (320, 240), (4000, 3000), (1200, 100), (40000, 1), (1, 40000)):
        resized = smart_resize_qwen3_vl(Image.new("RGB", size))
        w, h = resized.size
        assert w % 32 == 0
        assert h % 32 == 0
        assert w >= 32 and h >= 32
        assert w * h <= QWEN3_VL_MAX_PIXELS


def test_eval_harness_pca_tiny_vectors_retrieval_and_strict_gates() -> None:
    mod = _load_eval_module()

    # Exact viewer/docs/pca.md parity on tiny nonzero vectors: v / max(||v||_2, 1e-12).
    tiny_frame = mod.fit_deterministic_pca_3d(np.asarray([[5e-13], [0.0]], dtype=np.float64))
    assert tiny_frame.rank == 1

    unit_frame = mod.fit_deterministic_pca_3d(np.asarray([[1.0], [-1.0]], dtype=np.float64))
    tiny_proj = mod.project_deterministic_pca_3d(
        unit_frame, np.asarray([[5e-13]], dtype=np.float64)
    )
    assert tiny_proj[0, 0] == pytest.approx(6.0, abs=1e-9)

    # Stratified benchmark sample covers every class (not class 0 only).
    dummy_samples = tuple(
        mod.EvalSample(
            key=f"c{c}/img{i}.jpg",
            path=Path(f"c{c}/img{i}.jpg"),
            class_idx=c,
            class_name=f"class_{c}",
            sha256=f"{c}-{i}",
        )
        for c in range(10)
        for i in range(10)
    )
    split = mod.DatasetSplit(
        "val",
        dummy_samples,
        tuple(f"class_{c}" for c in range(10)),
        tuple(f"prompt {c}" for c in range(10)),
    )
    bench = mod.select_benchmark_samples(split, count=32, seed=42)
    assert len(bench) == 32
    assert len({s.class_idx for s in bench}) == 10
    assert len({s.class_idx for s in bench[:4]}) == 4

    # Retrieval excludes failed images from hits/MRR, and all-invalid splits do not crash.
    text_vecs = np.eye(10, dtype=np.float32)
    partial_vecs = {s.key: text_vecs[s.class_idx] for s in dummy_samples if s.class_idx != 0}
    partial_errs = {s.key: "decode failed" for s in dummy_samples if s.class_idx == 0}
    res_partial = mod.evaluate_split_quality(
        split=split,
        vectors_by_key=partial_vecs,
        errors_by_key=partial_errs,
        text_vectors=text_vecs,
        n_folds=5,
        seed=42,
    )
    # Class 0 has 0 valid images, so its MRR/Hit@1/Hit@5 must be 0.0 (mean over 10 classes = 0.9).
    assert res_partial["text_to_image"]["hit_at_1"] == pytest.approx(0.9)
    assert res_partial["text_to_image"]["mrr"] == pytest.approx(0.9)

    all_errs = {s.key: "decode failed" for s in dummy_samples}
    res_all_failed = mod.evaluate_split_quality(
        split=split,
        vectors_by_key={},
        errors_by_key=all_errs,
        text_vectors=text_vecs,
        n_folds=5,
        seed=42,
    )
    assert res_all_failed["failed"] is True
    assert res_all_failed["n_errors"] == len(dummy_samples)
    assert res_all_failed["pca3_knn_acc"]["mean"] == 0.0
    assert res_all_failed["text_to_image"]["mrr"] == 0.0

    # Strict operational gates: reject supports_gpu=False, leaked post-unload memory, and
    # enforce exact +2.00 pp bps rule without silhouette overrides or held-out test inspection.
    def _mk_rec(
        name: str,
        *,
        val_acc: float,
        val_sil: float = 0.4,
        cpu_ms: float = 50.0,
        vram_mib: int = 2816,
        supports_gpu: bool = True,
        post_alloc: float = 0.0,
        post_res: float = 0.0,
        nvml_reclaimed: int = 1800,
        test_errors: int = 0,
    ) -> dict[str, Any]:
        return {
            "candidate": {"name": name, "model_id": f"{name}-id", "is_baseline": False},
            "val": {
                "n_errors": 0,
                "failed": False,
                "pca3_knn_acc": {"mean": val_acc},
                "pca3_silhouette": {"mean": val_sil},
            },
            "test": {"n_errors": test_errors},
            "hardware": {
                "supports_gpu": supports_gpu,
                "vram": {
                    "recommended_peak_vram_mib": vram_mib,
                    "gpu_resident_after_unload": False,
                    "torch_post_unload_allocated_mib": post_alloc,
                    "torch_post_unload_reserved_mib": post_res,
                    "nvml_pid_before_snapshot_mib": 700,
                    "nvml_pid_post_encode_snapshot_mib": 700 + nvml_reclaimed,
                    "nvml_pid_post_unload_snapshot_mib": 700,
                    "nvml_reclaimed_snapshot_mib": nvml_reclaimed,
                    "per_workload_peaks": {
                        "stratified_32": {"nvml_snapshot_mib": 700 + nvml_reclaimed},
                        "stress_max_tokens_2048sq": {"nvml_snapshot_mib": 700 + nvml_reclaimed},
                        "texts": {"nvml_snapshot_mib": 700 + nvml_reclaimed},
                    },
                },
                "gpu_cpu_agreement": {
                    "all_finite": True,
                    "image_min_cosine": 0.9999,
                    "image_median_cosine": 0.99995,
                    "image_max_abs_diff": 0.001,
                    "text_min_cosine": 0.9999,
                    "text_max_abs_diff": 0.001,
                },
                "batch_1": {"cpu": {"median_ms_per_image": cpu_ms}},
            },
        }

    # Missing GPU evidence and leaked CUDA memory are both rejected.
    sel_reject = mod.select_winner(
        [
            _mk_rec("no-gpu", val_acc=0.95, supports_gpu=False),
            _mk_rec("leaked", val_acc=0.95, post_alloc=800.0, post_res=1800.0, nvml_reclaimed=0),
        ]
    )
    assert sel_reject["winner"] is None
    assert any("supports_gpu=False" in n for n in sel_reject["gate_notes"]["no-gpu"])
    assert any("not reclaimed" in n for n in sel_reject["gate_notes"]["leaked"])

    # Equal accuracy with higher silhouette on a slower model keeps the faster passing model.
    # Also verify select_winner ignores test_errors completely.
    sel_tie = mod.select_winner(
        [
            _mk_rec("fast", val_acc=0.918, val_sil=0.35, cpu_ms=45.0, test_errors=99),
            _mk_rec("slower-same", val_acc=0.918, val_sil=0.80, cpu_ms=120.0),
        ]
    )
    assert sel_tie["winner_model_id"] == "fast-id"

    # Exact +2.00 pp boundary (0.918 -> 0.938) passes without floating-point drift.
    sel_exact_gap = mod.select_winner(
        [
            _mk_rec("fast", val_acc=0.918, cpu_ms=45.0),
            _mk_rec("heavier-plus-2pp", val_acc=0.938, cpu_ms=120.0),
        ]
    )
    assert sel_exact_gap["winner_model_id"] == "heavier-plus-2pp-id"

    # Non-finite values (NaN agreement / NaN post-unload memory) and missing NVML are rejected.
    nan_cos = _mk_rec("nan-cos", val_acc=0.95)
    nan_cos["hardware"]["gpu_cpu_agreement"]["image_min_cosine"] = float("nan")
    nan_vram = _mk_rec("nan-vram", val_acc=0.95)
    nan_vram["hardware"]["vram"]["torch_post_unload_reserved_mib"] = float("nan")
    no_nvml = _mk_rec("no-nvml", val_acc=0.95)
    for k in (
        "nvml_pid_before_snapshot_mib",
        "nvml_pid_post_encode_snapshot_mib",
        "nvml_pid_post_unload_snapshot_mib",
        "nvml_reclaimed_snapshot_mib",
    ):
        no_nvml["hardware"]["vram"][k] = None

    sel_invalid = mod.select_winner([nan_cos, nan_vram, no_nvml], require_nvml=True)
    assert sel_invalid["winner"] is None
    assert any("image min cosine" in n for n in sel_invalid["gate_notes"]["nan-cos"])
    assert any("invalid or not reclaimed" in n for n in sel_invalid["gate_notes"]["nan-vram"])
    assert any("NVML" in n for n in sel_invalid["gate_notes"]["no-nvml"])

    # Unreadable nvidia-smi PID memory ([N/A]) and absent active PID rows parse as None,
    # and missing or 0 MiB per-workload NVML snapshots fail required NVML gating.
    assert mod._parse_nvidia_smi_pid_output("1234, [N/A]\n", 1234) is None
    assert mod._parse_nvidia_smi_pid_output("9999, 1500\n", 1234, allow_absent=False) is None
    assert mod._parse_nvidia_smi_pid_output("9999, 1500\n", 1234, allow_absent=True) == 0
    assert mod._parse_nvidia_smi_pid_output("9999, [N/A]\n1234, 1500\n", 1234) == 1500
    missing_stress_nvml = _mk_rec("missing-stress-nvml", val_acc=0.95)
    missing_stress_nvml["hardware"]["vram"]["per_workload_peaks"]["stress_max_tokens_2048sq"][
        "nvml_snapshot_mib"
    ] = None
    zero_stress_nvml = _mk_rec("zero-stress-nvml", val_acc=0.95)
    zero_stress_nvml["hardware"]["vram"]["per_workload_peaks"]["stress_max_tokens_2048sq"][
        "nvml_snapshot_mib"
    ] = 0
    sel_missing_wl = mod.select_winner([missing_stress_nvml, zero_stress_nvml], require_nvml=True)
    assert sel_missing_wl["winner"] is None
    assert any("per-workload" in n for n in sel_missing_wl["gate_notes"]["missing-stress-nvml"])
    assert any("per-workload" in n for n in sel_missing_wl["gate_notes"]["zero-stress-nvml"])

    # Paired validation fold deltas flag provisional heavier defaults when fold gaps cross zero.
    fast_folds = _mk_rec("fast-f", val_acc=0.914, cpu_ms=18.0, vram_mib=2048)
    fast_folds["val"]["pca3_knn_acc"]["folds"] = [0.91, 0.93, 0.93, 0.87, 0.93]
    heavy_folds = _mk_rec("heavy-f", val_acc=0.934, cpu_ms=275.0, vram_mib=3840)
    heavy_folds["val"]["pca3_knn_acc"]["folds"] = [0.92, 0.95, 0.92, 0.93, 0.95]
    sel_prov = mod.select_winner([fast_folds, heavy_folds], require_nvml=True)
    assert sel_prov["winner"] == "heavy-f"
    assert sel_prov["provisional_heavier_default"] is True
    assert sel_prov["paired_val_fold_deltas_pp"] == [1.0, 2.0, -1.0, 6.0, 2.0]

    # Unrounded CPU timing summary: 500.0004 ms must NOT round down to 500.0 and pass.
    summary_over = mod._timing_summary([500.0004] * 7, batch_size=1)
    assert summary_over["median_ms_per_image"] > 500.0
    over_cpu = _mk_rec("over-cpu", val_acc=0.95)
    over_cpu["hardware"]["batch_1"]["cpu"] = summary_over
    sel_over = mod.select_winner([over_cpu], require_nvml=True)
    assert sel_over["winner"] is None
    assert any("500 ms gate" in n for n in sel_over["gate_notes"]["over-cpu"])

    # Explicit Torch-only fallback allows missing NVML and records the mode.
    sel_torch_only = mod.select_winner([no_nvml], require_nvml=False)
    assert sel_torch_only["winner"] == "no-nvml"
    assert sel_torch_only["nvml_gating"] == "torch_only_fallback"

    # Unequal fold sizes aggregate headline accuracy over examples, not mean of fold means.
    uneven_samples = tuple(
        mod.EvalSample(
            key=f"c{c}/u{i}.jpg",
            path=Path(f"c{c}/u{i}.jpg"),
            class_idx=c,
            class_name=f"c{c}",
            sha256=f"u-{c}-{i}",
        )
        for c in range(2)
        for i in range(6)
    )
    uneven_split = mod.DatasetSplit("val", uneven_samples, ("c0", "c1"), ("p0", "p1"))
    # 12 samples across 5 folds -> sizes [4, 2, 2, 2, 2]. Make exactly the 4 samples in fold 0
    # correct and all 8 samples in folds 1..4 wrong -> example acc = 4/12 = 1/3, fold mean = 0.2.
    folds = mod._stratified_folds(uneven_samples, n_folds=5, seed=42)
    fold0_keys = {uneven_samples[i].key for i in folds[0]}
    t_vecs = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    u_vecs: dict[str, np.ndarray] = {}
    for s in uneven_samples:
        target = s.class_idx if s.key in fold0_keys else (1 - s.class_idx)
        u_vecs[s.key] = t_vecs[target]
    u_res = mod.evaluate_split_quality(
        split=uneven_split,
        vectors_by_key=u_vecs,
        errors_by_key={},
        text_vectors=t_vecs,
        n_folds=5,
        seed=42,
    )
    assert u_res["zero_shot_top1_acc"]["mean"] == pytest.approx(4 / 12, abs=1e-5)
    assert u_res["zero_shot_top1_acc"]["fold_mean"] == pytest.approx(0.2, abs=1e-5)
    assert u_res["zero_shot_top1_acc"]["correct"] == 4
    assert u_res["zero_shot_top1_acc"]["total"] == 12


def test_eval_run_evaluation_isolates_candidate_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_eval_module()
    # Create a tiny synthetic folder-per-class dataset (2 classes x 12 images -> 6 val + 6 test).
    for cls_idx, rgb in enumerate(((230, 30, 30), (30, 40, 230))):
        cdir = tmp_path / f"class_{cls_idx}"
        cdir.mkdir()
        for i in range(12):
            img_rgb = (max(0, min(255, rgb[0] + i)), rgb[1], rgb[2])
            (cdir / f"img_{i:02d}.png").write_bytes(_make_png_bytes(img_rgb, size=(24, 24)))

    orig_make = mod._make_candidate_backend

    class _CleanupFailBackend(StubImageBackend):
        def unload_gpu(self) -> None:
            raise RuntimeError("synthetic unload_gpu failure")

    def _flaky_make(spec: Any) -> Any:
        if spec.name == "failing-cand":
            raise RuntimeError("synthetic init failure")
        if spec.name == "cleanup-fail":
            return _CleanupFailBackend(model_id="cleanup-fail", simulate_gpu=False)
        return orig_make(spec)

    monkeypatch.setattr(mod, "_make_candidate_backend", _flaky_make)
    report = mod.run_evaluation(
        dataset_dir=tmp_path,
        candidates=(
            mod.CandidateSpec(name="failing-cand", kind="stub", model_id="fail-id"),
            mod.CandidateSpec(name="cleanup-fail", kind="stub", model_id="cleanup-fail"),
            mod.CandidateSpec(
                name="stub-ok", kind="stub", model_id="stub-visual-v1", is_baseline=True
            ),
        ),
        samples_per_class=6,
        seed=42,
        warmup_runs=1,
        timed_runs=5,
    )
    assert len(report["candidates"]) == 3
    assert report["candidates"][0]["failed"] is True
    assert report["candidates"][0]["failure_stage"] == "init"
    assert report["candidates"][1]["failed"] is True
    assert report["candidates"][1]["failure_stage"] == "cleanup"
    assert any("unload_gpu" in e for e in report["candidates"][1]["cleanup_errors"])
    assert report["candidates"][2]["failed"] is False
    assert report["candidates"][2]["val"]["n_scored"] == 12


def test_eval_benchmark_rejects_mixed_finite_and_nan_vectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One NaN vector after a finite vector must NOT pass via Python min([1.0, nan]) == 1.0."""
    mod = _load_eval_module()

    class _FakeBenchTorch:
        class _Cuda:
            def is_available(self) -> bool:
                return True

            def empty_cache(self) -> None:
                return None

            def reset_peak_memory_stats(self) -> None:
                return None

            def synchronize(self) -> None:
                return None

            def max_memory_allocated(self) -> int:
                return 1024 * 1024 * 512

            def max_memory_reserved(self) -> int:
                return 1024 * 1024 * 600

            def memory_allocated(self) -> int:
                return 0

            def memory_reserved(self) -> int:
                return 0

        cuda = _Cuda()

    _mock_eval_torch(monkeypatch, mod, _FakeBenchTorch())
    monkeypatch.setattr(mod, "_nvidia_smi_pid_vram_mib", lambda _pid, **_kw: 1200)

    class _NanCpuBackend(StubImageBackend):
        def __init__(self) -> None:
            super().__init__(dim=16, model_id="nan-cpu", peak_vram_mib=1024, simulate_gpu=True)

        def encode_image_bytes(
            self,
            items: Any,
            *,
            pool: Any = "mean",
            device: Any = "cpu",
        ) -> tuple[dict[str, np.ndarray], dict[str, str]]:
            vecs, errs = super().encode_image_bytes(items, pool=pool, device=device)
            if device == "cpu" and len(items) >= 2:
                # First item finite (cos == 1.0), second item NaN.
                second_key = items[1][0]
                vecs[second_key] = np.full(self.dim, np.nan, dtype=np.float32)
            return vecs, errs

    raw = _make_png_bytes((220, 40, 40))
    items = [(f"img_{i}", raw) for i in range(4)]
    backend = _NanCpuBackend()
    hw = mod.benchmark_candidate_hardware(
        mod.CandidateSpec(name="nan-cpu", kind="stub", model_id="nan-cpu"),
        backend,
        bench_items=items,
        stress_items=items[:2],
        prompts=["red", "blue"],
        warmup_runs=1,
        timed_runs=5,
    )
    assert hw["gpu_cpu_agreement"]["all_finite"] is False
    assert hw["gpu_cpu_agreement"]["image_min_cosine"] is None

    # Strict RFC 8259 JSON serialization must succeed with zero NaN/Infinity tokens.
    import json

    strict_json = json.dumps(hw, allow_nan=False)
    assert '"image_min_cosine": null' in strict_json

    rec = {
        "candidate": {"name": "nan-cpu", "model_id": "nan-cpu", "is_baseline": False},
        "failed": False,
        "val": {
            "n_errors": 0,
            "failed": False,
            "pca3_knn_acc": {"mean": 0.95},
            "pca3_silhouette": {"mean": 0.4},
        },
        "hardware": hw,
    }
    sel = mod.select_winner([rec], require_nvml=False)
    assert sel["winner"] is None
    assert any("non-finite" in n or "image min cosine" in n for n in sel["gate_notes"]["nan-cpu"])

    # Unrounded below-threshold cosine (0.9989997) must NOT round up to 0.999 and pass.
    class _SubThresholdBackend(StubImageBackend):
        def __init__(self) -> None:
            super().__init__(dim=16, model_id="sub-thr", peak_vram_mib=1024, simulate_gpu=True)

        def encode_image_bytes(
            self,
            items: Any,
            *,
            pool: Any = "mean",
            device: Any = "cpu",
        ) -> tuple[dict[str, np.ndarray], dict[str, str]]:
            vecs, errs = super().encode_image_bytes(items, pool=pool, device=device)
            theta = math.acos(0.9989997)
            for k in list(vecs):
                v = np.zeros(self.dim, dtype=np.float32)
                if device == "gpu":
                    v[0] = 1.0
                else:
                    v[0] = math.cos(theta)
                    v[1] = math.sin(theta)
                vecs[k] = v
            return vecs, errs

    hw_sub = mod.benchmark_candidate_hardware(
        mod.CandidateSpec(name="sub-thr", kind="stub", model_id="sub-thr"),
        _SubThresholdBackend(),
        bench_items=items,
        stress_items=items[:2],
        prompts=["red", "blue"],
        warmup_runs=1,
        timed_runs=5,
    )
    assert hw_sub["gpu_cpu_agreement"]["image_min_cosine"] < 0.999
    rec_sub = {
        **rec,
        "candidate": {"name": "sub-thr", "model_id": "sub-thr", "is_baseline": False},
        "hardware": hw_sub,
    }
    sel_sub = mod.select_winner([rec_sub], require_nvml=False)
    assert sel_sub["winner"] is None


def test_eval_held_out_test_failure_does_not_alter_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An exception during held-out test encoding must preserve validation/hardware selection."""
    mod = _load_eval_module()
    for cls_idx, rgb in enumerate(((230, 30, 30), (30, 40, 230))):
        cdir = tmp_path / f"class_{cls_idx}"
        cdir.mkdir()
        for i in range(12):
            img_rgb = (max(0, min(255, rgb[0] + i)), rgb[1], rgb[2])
            (cdir / f"img_{i:02d}.png").write_bytes(_make_png_bytes(img_rgb, size=(24, 24)))

    class _FakeTestTorch:
        __version__ = "2.5.0-stub"

        @staticmethod
        def get_num_threads() -> int:
            return 4

        class _Cuda:
            def is_available(self) -> bool:
                return True

            def empty_cache(self) -> None:
                return None

            def reset_peak_memory_stats(self) -> None:
                return None

            def synchronize(self) -> None:
                return None

            def max_memory_allocated(self) -> int:
                return 1024 * 1024 * 512

            def max_memory_reserved(self) -> int:
                return 1024 * 1024 * 600

            def memory_allocated(self) -> int:
                return 0

            def memory_reserved(self) -> int:
                return 0

        cuda = _Cuda()

    _mock_eval_torch(monkeypatch, mod, _FakeTestTorch())
    monkeypatch.setattr(
        mod,
        "_nvidia_smi_pid_vram_mib",
        lambda _pid, *, allow_absent=False: 0 if allow_absent else 1200,
    )

    _, val_split, test_split = mod.load_dataset_splits(
        dataset_dir=tmp_path, samples_per_class=6, seed=42
    )
    test_keys = {s.key for s in test_split.samples}
    assert test_keys.isdisjoint({s.key for s in val_split.samples})

    class _TestFailLeader(StubImageBackend):
        def __init__(self, *, fail_cleanup: bool = False) -> None:
            super().__init__(dim=16, model_id="leader-id", peak_vram_mib=1024, simulate_gpu=True)
            self._fail_cleanup = fail_cleanup

        def encode_image_bytes(
            self,
            items: Any,
            *,
            pool: Any = "mean",
            device: Any = "cpu",
        ) -> tuple[dict[str, np.ndarray], dict[str, str]]:
            if any(k in test_keys for k, _ in items):
                raise RuntimeError("synthetic held-out test failure")
            return super().encode_image_bytes(items, pool=pool, device=device)

        def unload_gpu(self) -> None:
            super().unload_gpu()
            if self._fail_cleanup:
                raise RuntimeError("synthetic post-test unload failure")

    call_count = 0

    def _make_leader(_spec: Any) -> _TestFailLeader:
        nonlocal call_count
        call_count += 1
        # Phase 1 gets clean unload; Phase 2 (2nd instantiation) raises on unload_gpu().
        return _TestFailLeader(fail_cleanup=(call_count >= 2))

    monkeypatch.setattr(mod, "_make_candidate_backend", _make_leader)
    report = mod.run_evaluation(
        dataset_dir=tmp_path,
        candidates=(mod.CandidateSpec(name="leader", kind="stub", model_id="leader-id"),),
        samples_per_class=6,
        seed=42,
        warmup_runs=1,
        timed_runs=5,
        require_nvml=True,
    )
    rec = report["candidates"][0]
    assert rec["failed"] is False
    assert rec["val"] is not None
    assert rec["hardware"] is not None
    assert rec["test"] is None
    assert "synthetic held-out test failure" in rec["test_error"]
    assert any("unload_gpu" in e for e in rec["test_cleanup_errors"])
    assert report["selection"]["winner"] == "leader"
    md = mod.render_markdown_report(report)
    assert "| `leader` | FAILED |" in md

    # Also verify a held-out test file read error does NOT abort Phase 1 selection.
    orig_load = mod._load_split_bytes

    def _fail_test_read(split: Any) -> list[tuple[str, bytes]]:
        if split.name == "test":
            raise OSError("synthetic held-out read failure")
        return list(orig_load(split))

    monkeypatch.setattr(mod, "_load_split_bytes", _fail_test_read)
    monkeypatch.setattr(mod, "_make_candidate_backend", lambda _spec: _TestFailLeader())
    report_read = mod.run_evaluation(
        dataset_dir=tmp_path,
        candidates=(mod.CandidateSpec(name="leader", kind="stub", model_id="leader-id"),),
        samples_per_class=6,
        seed=42,
        warmup_runs=1,
        timed_runs=5,
        require_nvml=True,
    )
    assert report_read["selection"]["winner"] == "leader"
    assert report_read["candidates"][0]["test"] is None
    assert "held-out test read failed" in report_read["candidates"][0]["test_error"]


@pytest.mark.skipif(
    os.environ.get("MEDIA_INDEX_RUN_LIVE_GPU_TESTS") != "1",
    reason="Set MEDIA_INDEX_RUN_LIVE_GPU_TESTS=1 in a CUDA torch+transformers venv to run.",
)
async def test_live_winning_model_gpu_cpu_agreement_and_vram_budget(tmp_path: Path) -> None:
    import torch  # type: ignore[import-not-found]

    assert torch.cuda.is_available(), "CUDA GPU required for live GPU integration test"
    spec = KNOWN_LAYOUT_MODELS[DEFAULT_LAYOUT_MODEL_ID]
    backend = TransformersLayoutBackend(DEFAULT_LAYOUT_MODEL_ID, local_files_only=True)
    assert backend.supports_gpu is True
    assert backend.peak_vram_mib == spec.peak_vram_mib

    # Include varied colors, aspect ratios, and a worst-case 2048x2048 square image in peak check.
    rng = np.random.default_rng(42)
    tile = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
    buf_sq = io.BytesIO()
    Image.fromarray(np.tile(tile, (16, 16, 1)), mode="RGB").save(buf_sq, format="JPEG", quality=85)
    items = [
        ("red", _make_png_bytes((235, 30, 30), size=(320, 240))),
        ("blue", _make_png_bytes((25, 45, 235), size=(240, 360))),
        ("stress_2048sq", buf_sq.getvalue()),
    ]

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    gpu_vecs, gpu_errs = backend.encode_image_bytes(items, pool="mean", device="gpu")
    torch.cuda.synchronize()
    peak_reserved_mib = torch.cuda.max_memory_reserved() / (1024 * 1024)
    assert peak_reserved_mib <= backend.peak_vram_mib, (
        f"Measured peak reserved VRAM {peak_reserved_mib:.1f} MiB exceeded "
        f"configured budget {backend.peak_vram_mib} MiB"
    )

    cpu_vecs, cpu_errs = backend.encode_image_bytes(items, pool="mean", device="cpu")
    assert not gpu_errs and not cpu_errs
    assert backend.gpu_resident is True

    for key, _ in items:
        cos = float(np.dot(gpu_vecs[key], cpu_vecs[key]))
        assert cos >= 0.999, f"GPU/CPU cosine drift too large for {key}: {cos}"

    gpu_texts = backend.encode_texts(["a bright red square", "a deep blue square"], device="gpu")
    cpu_texts = backend.encode_texts(["a bright red square", "a deep blue square"], device="cpu")
    for idx in range(len(gpu_texts)):
        assert float(np.dot(gpu_texts[idx], cpu_texts[idx])) >= 0.999

    # Verify real unload_gpu() releases CUDA tensors and honors GpuResourceManager budget.
    backend.unload_gpu()
    torch.cuda.synchronize()
    assert backend.gpu_resident is False
    assert torch.cuda.memory_allocated() == 0
    assert torch.cuda.memory_reserved() == 0

    probe = _StaticVramProbe(free_mib=max(128, backend.peak_vram_mib - 256))
    store = MediaIndexStore(tmp_path / "live.db")
    try:
        gpu = GpuResourceManager(
            peak_vram_mib=backend.peak_vram_mib,
            unload_callback=backend.unload_gpu,
            is_gpu_resident=lambda: backend.gpu_resident,
            supports_gpu=backend.supports_gpu,
            vram_probe=probe,
        )
        indexer = MediaIndexer(store=store, backend=backend, gpu=gpu)
        p = tmp_path / "sample.png"
        p.write_bytes(items[0][1])

        res_tight = await indexer.embed_images([str(p)], device="auto")
        assert res_tight["device_used"] == "cpu"
        assert res_tight["layout_space_id"] == backend.layout_space_id("mean")
        assert backend.gpu_resident is False
    finally:
        backend.unload_gpu()
        backend.unload_cpu()
        store.close()


class _FakeQwen3VLVideoProcessor:
    """Records the video call; one input row with a mean-colour cue in the last token."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def apply_chat_template(self, conversations: list[Any], **_kwargs: Any) -> list[str]:
        return ["<video prompt>" for _ in conversations]

    def __call__(self, **kwargs: Any) -> dict[str, _FakeTensor]:
        self.calls.append(kwargs)
        (video,) = kwargs["videos"]
        cue = video.reshape(-1, 3).mean(axis=0) / 255.0
        hidden = np.zeros((1, 3, 8), dtype=np.float32)
        hidden[0, -1, :3] = cue + 0.1
        return {
            "hidden": _FakeTensor(hidden),
            "attention_mask": _FakeTensor(np.ones((1, 3), dtype=np.float32)),
        }


class _FakeQwen3VLModel:
    def eval(self) -> _FakeQwen3VLModel:
        return self

    def to(self, _device: Any) -> _FakeQwen3VLModel:
        return self

    def __call__(self, *, hidden: _FakeTensor, **_kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(last_hidden_state=hidden)


def test_qwen3_vl_native_video_keeps_every_frame_with_real_timing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_torch = _make_fake_torch(cuda_available=False)
    monkeypatch.setattr(
        "media_index.transformers_backend._require_torch_and_transformers",
        lambda: (fake_torch, SimpleNamespace()),
    )
    proc = _FakeQwen3VLVideoProcessor()
    backend = TransformersLayoutBackend(
        model_id="Qwen/Qwen3-VL-Embedding-2B",
        dim=8,
        allow_gpu=False,
        model_factory=lambda _dev, _dt: _FakeQwen3VLModel(),
        processor_factory=lambda: proc,
    )
    assert backend.supports_native_video
    frames = [Image.new("RGB", (64, 48), (200, 10, 10)) for _ in range(16)]
    vec = backend.encode_video_frames(frames, duration_sec=60.0, device="cpu")

    (call,) = proc.calls
    assert call["do_sample_frames"] is False
    assert call["videos"][0].shape == (16, 48, 64, 3)
    meta = call["video_metadata"][0]
    assert meta["total_num_frames"] == 16
    assert meta["frames_indices"] == list(range(16))
    assert meta["fps"] == pytest.approx(16 / 60.0)
    assert vec.shape == (8,)
    assert float(np.linalg.norm(vec)) == pytest.approx(1.0)
    assert int(np.argmax(vec)) == 0  # the red cue survives last-token pooling


def test_siglip_has_no_native_video(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_torch = _make_fake_torch(cuda_available=False)
    monkeypatch.setattr(
        "media_index.transformers_backend._require_torch_and_transformers",
        lambda: (fake_torch, SimpleNamespace()),
    )
    backend = TransformersLayoutBackend(
        model_id=DEFAULT_LAYOUT_MODEL_ID,
        family="siglip",
        dim=16,
        allow_gpu=False,
        model_factory=lambda dev, _dt: _FakeSiglipModel(16, str(dev)),
        processor_factory=_FakeSiglipProcessor,
    )
    assert not backend.supports_native_video
    with pytest.raises(ProtocolError) as exc_info:
        backend.encode_video_frames([Image.new("RGB", (8, 8))], duration_sec=1.0)
    assert exc_info.value.code == "unsupported_modality"


def test_qwen3_vl_native_video_pairs_a_lone_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_torch = _make_fake_torch(cuda_available=False)
    monkeypatch.setattr(
        "media_index.transformers_backend._require_torch_and_transformers",
        lambda: (fake_torch, SimpleNamespace()),
    )
    proc = _FakeQwen3VLVideoProcessor()
    backend = TransformersLayoutBackend(
        model_id="Qwen/Qwen3-VL-Embedding-2B",
        dim=8,
        allow_gpu=False,
        model_factory=lambda _dev, _dt: _FakeQwen3VLModel(),
        processor_factory=lambda: proc,
    )
    backend.encode_video_frames([Image.new("RGB", (32, 32))], duration_sec=0.5)
    (call,) = proc.calls
    assert call["videos"][0].shape[0] == 2
    assert call["video_metadata"][0]["frames_indices"] == [0, 1]


def test_qwen3_vl_family_defaults_to_v2_preprocessing_for_local_snapshots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_torch = _make_fake_torch(cuda_available=False)
    monkeypatch.setattr(
        "media_index.transformers_backend._require_torch_and_transformers",
        lambda: (fake_torch, SimpleNamespace()),
    )

    def make(**kwargs: Any) -> TransformersLayoutBackend:
        return TransformersLayoutBackend(
            model_id="/models/qwen3-vl-embedding-2b",
            family="qwen3_vl",
            dim=8,
            allow_gpu=False,
            model_factory=lambda _dev, _dt: _FakeQwen3VLModel(),
            processor_factory=_FakeQwen3VLVideoProcessor,
            **kwargs,
        )

    assert make().preprocess_version == "v2"
    assert make(preprocess_version="v1").preprocess_version == "v1"


def test_prepared_and_multichunk_encode_match_single_chunk_and_skip_model_on_all_corrupt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_torch = _make_fake_torch(cuda_available=True)
    monkeypatch.setattr(
        "media_index.transformers_backend._require_torch_and_transformers",
        lambda: (fake_torch, SimpleNamespace()),
    )
    model_loads = 0

    def counting_factory(dev: Any, _dt: Any) -> _FakeSiglipModel:
        nonlocal model_loads
        model_loads += 1
        return _FakeSiglipModel(16, str(dev))

    backend = TransformersLayoutBackend(
        model_id=DEFAULT_LAYOUT_MODEL_ID,
        family="siglip",
        dim=16,
        batch_size=2,
        model_factory=counting_factory,
        processor_factory=lambda: _FakeSiglipProcessor(hold_ms=2.0),
    )

    # Multi-chunk input where every item is corrupt must not instantiate the GPU model.
    bad_items = [(f"bad_{i}", b"not-an-image") for i in range(5)]
    bad_vecs, bad_errs = backend.encode_image_bytes(bad_items, device="gpu")
    assert bad_vecs == {}
    assert set(bad_errs) == {k for k, _ in bad_items}
    assert model_loads == 0
    assert backend.gpu_resident is False

    # Multi-chunk double-buffered encode matches decoupled prepare + encode_prepared_images.
    items = [
        ("c0", _make_png_bytes((240, 20, 20))),
        ("c1", _make_png_bytes((20, 240, 20))),
        ("bad", b"corrupt-payload"),
        ("c2", _make_png_bytes((20, 20, 240))),
        ("c3", _make_png_bytes((240, 240, 20))),
        ("c4", _make_png_bytes((240, 20, 240))),
    ]
    multi_vecs, multi_errs = backend.encode_image_bytes(items, device="gpu")
    prepared = backend.prepare_image_bytes(items, pool="mean", device="cpu")
    prep_vecs, prep_errs = backend.encode_prepared_images(prepared, device="gpu")

    assert set(multi_errs) == {"bad"} == set(prep_errs)
    assert set(multi_vecs) == {"c0", "c1", "c2", "c3", "c4"} == set(prep_vecs)
    for key in multi_vecs:
        assert np.allclose(multi_vecs[key], prep_vecs[key], atol=1e-6)


def test_real_tiny_dinov3_vit_and_convnext_end_to_end(tmp_path: Path) -> None:
    """Exercise real transformers DINOv3 ViT and ConvNeXt models via from_pretrained + unload."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    # 1. Tiny DINOv3 ViT saved as a real local snapshot (keeps RoPE inv_freq float32 as in prod).
    torch.manual_seed(0)
    vit_dir = tmp_path / "tiny-dinov3-vit"
    vit_cfg = transformers.DINOv3ViTConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        patch_size=16,
        num_register_tokens=4,
    )
    transformers.DINOv3ViTModel(vit_cfg).eval().save_pretrained(vit_dir)
    transformers.DINOv3ViTImageProcessor(
        image_mean=[0.430, 0.411, 0.296],
        image_std=[0.213, 0.156, 0.143],
    ).save_pretrained(vit_dir)

    vit_backend = TransformersLayoutBackend(
        str(vit_dir),
        gpu_dtype="bfloat16",
        cpu_dtype="bfloat16",
        local_files_only=True,
    )
    assert vit_backend.family == "dinov3_vit"
    assert vit_backend.dim == 64
    assert vit_backend.supports_text is False
    recipe = vit_backend._vision_preprocess
    assert recipe is not None
    assert recipe.mean == pytest.approx((0.430, 0.411, 0.296))
    assert recipe.std == pytest.approx((0.213, 0.156, 0.143))

    items = [
        ("red", _make_png_bytes((240, 20, 20), size=(64, 32))),
        ("blue", _make_png_bytes((20, 30, 235), size=(32, 64))),
    ]
    vit_cpu, vit_errs = vit_backend.encode_image_bytes(items, device="cpu")
    assert not vit_errs
    for key in ("red", "blue"):
        assert vit_cpu[key].shape == (64,)
        assert vit_cpu[key].dtype == np.float32
        assert np.linalg.norm(vit_cpu[key]) == pytest.approx(1.0, abs=1e-5)
    assert float(np.dot(vit_cpu["red"], vit_cpu["blue"])) < 0.9999

    if vit_backend.supports_gpu:
        vit_gpu, gpu_errs = vit_backend.encode_image_bytes(items, device="gpu")
        assert not gpu_errs
        for key in ("red", "blue"):
            assert float(np.dot(vit_gpu[key], vit_cpu[key])) >= 0.999
        vit_backend.unload_gpu()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == 0
        assert torch.cuda.memory_reserved() == 0
    vit_backend.unload_cpu()

    # 2. Tiny DINOv3 ConvNeXt saved as a real local snapshot.
    torch.manual_seed(1)
    cnx_dir = tmp_path / "tiny-dinov3-convnext"
    cnx_cfg = transformers.DINOv3ConvNextConfig(
        hidden_sizes=[16, 32, 64, 128],
        depths=[1, 1, 1, 1],
    )
    transformers.DINOv3ConvNextModel(cnx_cfg).eval().save_pretrained(cnx_dir)

    cnx_backend = TransformersLayoutBackend(
        str(cnx_dir),
        gpu_dtype="bfloat16",
        cpu_dtype="bfloat16",
        local_files_only=True,
    )
    assert cnx_backend.family == "dinov3_convnext"
    assert cnx_backend.dim == 128
    assert cnx_backend.supports_text is False
    cnx_cpu, cnx_errs = cnx_backend.encode_image_bytes(items, device="cpu")
    assert not cnx_errs
    for key in ("red", "blue"):
        assert cnx_cpu[key].shape == (128,)
        assert cnx_cpu[key].dtype == np.float32
        assert np.linalg.norm(cnx_cpu[key]) == pytest.approx(1.0, abs=1e-5)
    if cnx_backend.supports_gpu:
        cnx_gpu, gpu_errs = cnx_backend.encode_image_bytes(items, device="gpu")
        assert not gpu_errs
        for key in ("red", "blue"):
            assert float(np.dot(cnx_gpu[key], cnx_cpu[key])) >= 0.999
        cnx_backend.unload_gpu()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == 0
        assert torch.cuda.memory_reserved() == 0
    cnx_backend.unload_cpu()


def test_list_spaces_marks_dinov3_as_vision_only(tmp_path: Path) -> None:
    store = MediaIndexStore(tmp_path / "spaces.db")
    try:
        backend = StubImageBackend()
        gpu = GpuResourceManager(
            peak_vram_mib=0,
            unload_callback=backend.unload_gpu,
            is_gpu_resident=lambda: False,
            supports_gpu=False,
        )
        indexer = MediaIndexer(store=store, backend=backend, gpu=gpu)
        p = tmp_path / "img.png"
        p.write_bytes(_make_png_bytes((200, 10, 10)))
        dinov3_space = "facebook/dinov3-vitl16-pretrain-lvd1689m:single_vector:v1:mean"
        store.upsert_indexed_file(
            path=str(p),
            root_path=str(tmp_path),
            size=p.stat().st_size,
            mtime_ns=p.stat().st_mtime_ns,
            digest="abc",
            kind="image",
            width=32,
            height=32,
            layout_space_id=dinov3_space,
            vector=np.ones(8, dtype=np.float32),
        )
        spaces = {s["space_id"]: s for s in indexer.list_spaces()["spaces"]}
        assert spaces[dinov3_space]["supports_text"] is False
    finally:
        store.close()


def test_eval_harness_handles_vision_only_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Vision-only candidates skip text metrics cleanly and pass GPU/CPU + markdown reporting."""
    mod = _load_eval_module()
    for cls_idx, rgb in enumerate(((230, 30, 30), (30, 40, 230))):
        cdir = tmp_path / f"class_{cls_idx}"
        cdir.mkdir()
        for i in range(12):
            img_rgb = (max(0, min(255, rgb[0] + i)), rgb[1], rgb[2])
            (cdir / f"img_{i:02d}.png").write_bytes(_make_png_bytes(img_rgb, size=(24, 24)))

    class _FakeCudaTorch:
        __version__ = "2.5.0-stub"

        @staticmethod
        def get_num_threads() -> int:
            return 4

        class _Cuda:
            def is_available(self) -> bool:
                return True

            def empty_cache(self) -> None:
                return None

            def reset_peak_memory_stats(self) -> None:
                return None

            def synchronize(self) -> None:
                return None

            def max_memory_allocated(self) -> int:
                return 1024 * 1024 * 512

            def max_memory_reserved(self) -> int:
                return 1024 * 1024 * 600

            def memory_allocated(self) -> int:
                return 0

            def memory_reserved(self) -> int:
                return 0

        cuda = _Cuda()

    _mock_eval_torch(monkeypatch, mod, _FakeCudaTorch())
    monkeypatch.setattr(
        mod,
        "_nvidia_smi_pid_vram_mib",
        lambda _pid, *, allow_absent=False: 0 if allow_absent else 1200,
    )

    class _VisionOnlyStub(StubImageBackend):
        def __init__(self) -> None:
            super().__init__(
                dim=16,
                model_id="facebook/dinov3-vitl16-pretrain-lvd1689m",
                peak_vram_mib=2560,
                simulate_gpu=True,
            )

        @property
        def supports_text(self) -> bool:
            return False

        def encode_texts(self, *_args: Any, **_kwargs: Any) -> np.ndarray:
            raise ProtocolError("unsupported_modality", "vision-only")

    monkeypatch.setattr(mod, "_make_candidate_backend", lambda _spec: _VisionOnlyStub())
    spec = mod.CandidateSpec(
        name="dinov3-vitl16-bf16",
        kind="transformers",
        model_id="facebook/dinov3-vitl16-pretrain-lvd1689m",
        gpu_dtype="bfloat16",
        cpu_dtype="bfloat16",
        batch_size=8,
    )
    report = mod.run_evaluation(
        dataset_dir=tmp_path,
        candidates=(spec,),
        samples_per_class=6,
        seed=42,
        warmup_runs=1,
        timed_runs=5,
        require_nvml=True,
    )
    assert report["selection"]["winner"] == "dinov3-vitl16-bf16"
    assert report["selection"]["winner_supports_text"] is False
    rec = report["candidates"][0]
    assert rec["failed"] is False
    assert rec["supports_text"] is False
    assert rec["val"]["zero_shot_top1_acc"] is None
    assert rec["val"]["text_to_image"] is None
    assert rec["test"]["zero_shot_top1_acc"] is None
    assert rec["test"]["text_to_image"] is None
    assert "texts" not in rec["hardware"]["vram"]["per_workload_peaks"]
    assert rec["hardware"]["gpu_cpu_agreement"]["text_min_cosine"] is None
    md = mod.render_markdown_report(report)
    assert "| `dinov3-vitl16-bf16` |" in md
    assert "vision-only" in md
    assert "n/a" in md
