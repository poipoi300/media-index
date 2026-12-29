"""Tests for vision-only encoders, transparency compositing, and Qwen3-VL text prompting."""

from __future__ import annotations

import importlib
import io
import sys
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Executor
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from media_index.backend import DOCUMENT_TEXT_INSTRUCTION, StubImageBackend
from media_index.indexer import _image_multi_vectors
from media_index.multimodal_backends import HybridLayoutRetrievalBackend
from media_index.multivector import MultiVectorRecord, record_from_unit_vectors
from media_index.omnievie_backend import OmniEVIE4BBackend
from media_index.protocol import DeviceUsed, ProtocolError
from media_index.transformers_backend import (
    KNOWN_LAYOUT_MODELS,
    NEUTRAL_FILL,
    QWEN3_VL_DEFAULT_INSTRUCTION,
    QWEN3_VL_QUERY_INSTRUCTION,
    WHITE_FILL,
    TransformersLayoutBackend,
    build_qwen3_vl_axis_instruction,
    composite_to_rgb,
    has_visible_transparency,
    normalize_qwen3_vl_query_instruction,
    pad_square_resize,
)

DINOV2 = "facebook/dinov2-with-registers-large"
DINOV3_VITB = "facebook/dinov3-vitb16-pretrain-lvd1689m"
DINOV3_VITL = "facebook/dinov3-vitl16-pretrain-lvd1689m"
DINOV3_VITH = "facebook/dinov3-vith16plus-pretrain-lvd1689m"
DINOV3_CNX = "facebook/dinov3-convnext-large-pretrain-lvd1689m"
WD_TAGGER = "SmilingWolf/wd-eva02-large-tagger-v3"
QWEN = "Qwen/Qwen3-VL-Embedding-2B"


class _Tensor:
    """NumPy-backed tensor with the operations the vision-only and Qwen3-VL paths use."""

    def __init__(self, data: Any) -> None:
        self.data = np.asarray(data)
        self.dtypes: list[str] = []

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(n) for n in self.data.shape)

    @property
    def device(self) -> str:
        return "cpu"

    def to(self, device: Any = None, dtype: Any = None) -> _Tensor:
        _ = device
        out = _Tensor(self.data)
        out.dtypes = [*self.dtypes, str(dtype)] if dtype is not None else self.dtypes
        return out

    def detach(self) -> _Tensor:
        return self

    def numpy(self) -> np.ndarray:
        return self.data.astype(np.float32)

    def flip(self, dims: list[int]) -> _Tensor:
        return _Tensor(np.flip(self.data, axis=tuple(dims)))

    def argmax(self, dim: int) -> _Tensor:
        return _Tensor(self.data.argmax(axis=dim))

    def mean(self, dim: int) -> _Tensor:
        return _Tensor(self.data.mean(axis=dim))

    def __rsub__(self, other: int) -> _Tensor:
        return _Tensor(other - self.data)

    def __sub__(self, other: int) -> _Tensor:
        return _Tensor(self.data - other)

    def __getitem__(self, idx: Any) -> _Tensor:
        unwrapped = tuple(i.data if isinstance(i, _Tensor) else i for i in idx)
        return _Tensor(self.data[unwrapped])


class _InferenceMode:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_args: object) -> None:
        return None


@pytest.fixture(autouse=True)
def fake_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = SimpleNamespace(
        float32="float32",
        bfloat16="bfloat16",
        float16="float16",
        cuda=SimpleNamespace(is_available=lambda: False, device_count=lambda: 0),
        device=str,
        inference_mode=_InferenceMode,
        from_numpy=_Tensor,
        arange=lambda n, device=None: _Tensor(np.arange(n)),
    )
    monkeypatch.setattr(
        "media_index.transformers_backend._require_torch_and_transformers",
        lambda: (torch, SimpleNamespace()),
    )


def _png(img: Image.Image, **save: Any) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", **save)
    return buf.getvalue()


def _backend(model_id: str, model: Any, **kwargs: Any) -> TransformersLayoutBackend:
    model.eval = lambda: model
    return TransformersLayoutBackend(model_id, model_factory=lambda _dev, _dt: model, **kwargs)


# --------------------------------------------------------------------------- registry


@pytest.mark.parametrize(
    ("model_id", "dim", "vram", "batch_size", "supports_text"),
    [
        (DINOV2, 2048, 2304, 32, False),
        (DINOV3_VITB, 1536, 2048, 32, False),
        (DINOV3_VITL, 2048, 2560, 32, False),
        (DINOV3_VITH, 2560, 4096, 16, False),
        (DINOV3_CNX, 1536, 2816, 32, False),
        (WD_TAGGER, 1024, 3072, 32, False),
        (QWEN, 2048, 7168, 8, True),
        ("google/siglip2-so400m-patch14-384", 1152, 3840, 16, True),
    ],
)
def test_registry_metadata(
    model_id: str, dim: int, vram: int, batch_size: int, supports_text: bool
) -> None:
    spec = KNOWN_LAYOUT_MODELS[model_id]
    assert (spec.dim, spec.peak_vram_mib, spec.batch_size) == (dim, vram, batch_size)
    assert spec.supports_text is supports_text
    assert spec.gpu_dtype == spec.cpu_dtype == "bfloat16"
    assert _backend(model_id, SimpleNamespace()).supports_text is supports_text


@pytest.mark.parametrize(
    "model_id",
    [DINOV2, DINOV3_VITB, DINOV3_VITL, DINOV3_VITH, DINOV3_CNX, WD_TAGGER],
)
def test_vision_only_backends_reject_text(model_id: str) -> None:
    backend = _backend(model_id, SimpleNamespace())
    calls: list[Callable[[], object]] = [
        lambda: backend.encode_texts(["a red square"]),
        lambda: backend.encode_texts([]),
        lambda: backend.score_texts_against_vectors({}, ["a red square"]),
    ]
    for call in calls:
        with pytest.raises(ProtocolError, match="vision-only") as exc:
            call()
        assert exc.value.code == "unsupported_modality"


def test_hybrid_backend_text_support_follows_its_layout_backend() -> None:
    stub = StubImageBackend()
    vision = _backend(DINOV2, SimpleNamespace())
    assert stub.supports_text is True
    hybrid = HybridLayoutRetrievalBackend(retrieval_backend=stub, layout_backend=vision)
    assert hybrid.supports_text is False
    hybrid = HybridLayoutRetrievalBackend(retrieval_backend=vision, layout_backend=stub)
    assert hybrid.supports_text is True


def test_hybrid_backend_forwards_instructions() -> None:
    qwen, processor = _qwen_backend()
    hybrid = HybridLayoutRetrievalBackend(retrieval_backend=qwen, layout_backend=qwen)
    hybrid.encode_texts(["a query"], instruction="Find it.")
    hybrid.encode_text_multi_vector("a stored page")
    assert processor.instructions == ["Find it.", "Represent the user's input."]


# --------------------------------------------------------------------------- DINOv2


class _Dinov2Model:
    """Returns CLS, register and 2 patch tokens, and records its input."""

    def __init__(self, registers: int = 4) -> None:
        self.config = SimpleNamespace(num_register_tokens=registers)
        self.pixels: _Tensor | None = None

    def __call__(self, *, pixel_values: _Tensor) -> SimpleNamespace:
        self.pixels = pixel_values
        tokens = np.zeros((pixel_values.shape[0], 3 + self.config.num_register_tokens, 1024))
        tokens[:, 0, 0] = 10.0  # CLS: much larger than the patches before balancing.
        tokens[:, 1:-2, 7] = 1000.0  # Registers: must not leak into the patch mean.
        tokens[:, -2, 1] = 1.0
        tokens[:, -1, 2] = 1.0
        return SimpleNamespace(last_hidden_state=_Tensor(tokens))


@pytest.mark.parametrize("registers", [0, 4])
def test_dinov2_balances_cls_and_patch_tokens_and_skips_registers(registers: int) -> None:
    backend = _backend(DINOV2, _Dinov2Model(registers))
    vecs, errors = backend.encode_image_bytes([("a", _png(Image.new("RGB", (8, 8))))])
    assert not errors
    vec = vecs["a"]
    assert vec.shape == (backend.dim,)
    expected = np.zeros(2048, dtype=np.float32)
    expected[0] = np.sqrt(0.5)
    expected[1024 + 1] = expected[1024 + 2] = 0.5
    np.testing.assert_allclose(vec, expected, atol=1e-6)


def test_dinov2_input_is_gray_padded_imagenet_normalized_rgb() -> None:
    model = _Dinov2Model()
    backend = _backend(DINOV2, model)
    backend.encode_image_bytes([("wide", _png(Image.new("RGB", (64, 32), (255, 0, 0))))])
    assert model.pixels is not None
    assert model.pixels.shape == (1, 3, 336, 336)
    assert model.pixels.dtypes == ["bfloat16"]
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    pixels = model.pixels.data[0]
    np.testing.assert_allclose(pixels[:, 168, 168], ([1, 0, 0] - mean) / std, atol=1e-5)
    padding = (np.array([124, 116, 104]) / 255 - mean) / std
    np.testing.assert_allclose(pixels[:, 2, 168], padding, atol=1e-5)
    np.testing.assert_allclose(pixels[:, 333, 168], padding, atol=1e-5)


@pytest.mark.parametrize(
    "size", [(1, 4000), (4000, 1), (336, 336), (7, 7), (335, 337), (1000, 999)]
)
def test_pad_square_resize_always_returns_the_target_square(size: tuple[int, int]) -> None:
    assert pad_square_resize(Image.new("RGB", size), 336, NEUTRAL_FILL).size == (336, 336)


def test_pad_square_resize_preserves_the_aspect_ratio() -> None:
    out = np.asarray(pad_square_resize(Image.new("RGB", (64, 32), (255, 0, 0)), 336, WHITE_FILL))
    red_rows = np.flatnonzero((out[:, 168] == (255, 0, 0)).all(axis=1))
    assert (red_rows[0], red_rows[-1], len(red_rows)) == (84, 251, 168)


def test_dinov2_loads_through_automodel(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _Dinov2Model()
    model.to = lambda _device: model  # type: ignore[attr-defined]
    model.eval = lambda: model  # type: ignore[attr-defined]
    loaded: list[str] = []

    def from_pretrained(model_id: str, **_kwargs: Any) -> _Dinov2Model:
        loaded.append(model_id)
        return model

    backend = TransformersLayoutBackend(DINOV2)
    auto_model = SimpleNamespace(from_pretrained=from_pretrained)
    monkeypatch.setattr(backend, "_transformers", SimpleNamespace(AutoModel=auto_model))
    backend.encode_image_bytes([("a", _png(Image.new("RGB", (8, 8))))])
    assert loaded == [DINOV2]


# --------------------------------------------------------------------------- DINOv3


class _Dinov3ConvNextModel:
    """Returns ConvNeXt pooler_output (and optional hidden fallback) and records its input."""

    def __init__(self, *, with_pooler: bool = True, dim: int = 1536) -> None:
        self.with_pooler = with_pooler
        self.dim = dim
        self.pixels: _Tensor | None = None

    def __call__(self, *, pixel_values: _Tensor) -> SimpleNamespace:
        self.pixels = pixel_values
        batch = pixel_values.shape[0]
        pooled = np.zeros((batch, self.dim), dtype=np.float32)
        pooled[:, 0] = 3.0
        pooled[:, 1] = 4.0
        hidden = np.zeros((batch, 5, self.dim), dtype=np.float32)
        hidden[:, 0, :] = pooled
        hidden[:, 1:, 2] = 999.0  # Spatial tokens must not alter pooler_output.
        return SimpleNamespace(
            pooler_output=_Tensor(pooled) if self.with_pooler else None,
            last_hidden_state=_Tensor(hidden),
        )


@pytest.mark.parametrize("registers", [0, 4])
def test_dinov3_vit_balances_cls_and_patch_tokens_and_uses_384_input(registers: int) -> None:
    model = _Dinov2Model(registers)
    backend = _backend(DINOV3_VITL, model)
    vecs, errors = backend.encode_image_bytes(
        [("wide", _png(Image.new("RGB", (64, 32), (255, 0, 0))))]
    )
    assert not errors
    assert model.pixels is not None
    assert model.pixels.shape == (1, 3, 384, 384)
    assert model.pixels.dtypes == ["bfloat16"]
    expected = np.zeros(2048, dtype=np.float32)
    expected[0] = np.sqrt(0.5)
    expected[1024 + 1] = expected[1024 + 2] = 0.5
    np.testing.assert_allclose(vecs["wide"], expected, atol=1e-6)


@pytest.mark.parametrize("with_pooler", [True, False])
def test_dinov3_convnext_uses_pooler_output_and_384_input(with_pooler: bool) -> None:
    model = _Dinov3ConvNextModel(with_pooler=with_pooler, dim=1536)
    backend = _backend(DINOV3_CNX, model)
    vecs, errors = backend.encode_image_bytes(
        [("tall", _png(Image.new("RGB", (32, 64), (0, 255, 0))))]
    )
    assert not errors
    assert model.pixels is not None
    assert model.pixels.shape == (1, 3, 384, 384)
    assert model.pixels.dtypes == ["bfloat16"]
    expected = np.zeros(1536, dtype=np.float32)
    expected[0] = 0.6
    expected[1] = 0.8
    np.testing.assert_allclose(vecs["tall"], expected, atol=1e-6)


@pytest.mark.parametrize(
    ("cfg", "expected_family", "expected_dim"),
    [
        (SimpleNamespace(model_type="dinov2", hidden_size=384), "dinov2", 768),
        (SimpleNamespace(model_type="dinov2_with_registers", hidden_size=768), "dinov2", 1536),
        (SimpleNamespace(model_type="dinov3_vit", hidden_size=1024), "dinov3_vit", 2048),
        (
            SimpleNamespace(model_type="dinov3_convnext", hidden_sizes=[192, 384, 768, 1536]),
            "dinov3_convnext",
            1536,
        ),
    ],
)
def test_dinov2_and_dinov3_auto_infer_family_and_dim_from_config(
    monkeypatch: pytest.MonkeyPatch,
    cfg: SimpleNamespace,
    expected_family: str,
    expected_dim: int,
) -> None:
    fake_torch = SimpleNamespace(
        float32="float32",
        bfloat16="bfloat16",
        float16="float16",
        cuda=SimpleNamespace(is_available=lambda: False, device_count=lambda: 0),
        device=str,
        inference_mode=_InferenceMode,
        from_numpy=_Tensor,
    )
    fake_tf = SimpleNamespace(AutoConfig=SimpleNamespace(from_pretrained=lambda *_a, **_kw: cfg))
    monkeypatch.setattr(
        "media_index.transformers_backend._require_torch_and_transformers",
        lambda: (fake_torch, fake_tf),
    )
    backend = TransformersLayoutBackend("custom/local-dino-snapshot")
    assert backend.family == expected_family
    assert backend.dim == expected_dim
    assert backend.supports_text is False


def test_non_registry_dinov3_reads_checkpoint_normalization_recipe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SAT-493M or custom DINOv3 checkpoints use their preprocessor_config mean/std and fill."""
    sat_mean = (0.430, 0.411, 0.296)
    sat_std = (0.213, 0.156, 0.143)
    cfg = SimpleNamespace(model_type="dinov3_vit", hidden_size=1024)
    proc = SimpleNamespace(image_mean=list(sat_mean), image_std=list(sat_std))
    fake_torch = SimpleNamespace(
        float32="float32",
        bfloat16="bfloat16",
        float16="float16",
        cuda=SimpleNamespace(is_available=lambda: False, device_count=lambda: 0),
        device=str,
        inference_mode=_InferenceMode,
        from_numpy=_Tensor,
    )
    fake_tf = SimpleNamespace(
        AutoConfig=SimpleNamespace(from_pretrained=lambda *_a, **_kw: cfg),
        AutoImageProcessor=SimpleNamespace(from_pretrained=lambda *_a, **_kw: proc),
    )
    monkeypatch.setattr(
        "media_index.transformers_backend._require_torch_and_transformers",
        lambda: (fake_torch, fake_tf),
    )
    model = _Dinov2Model(4)
    backend = _backend("facebook/dinov3-vitl16-pretrain-sat493m", model)
    backend.encode_image_bytes([("wide", _png(Image.new("RGB", (64, 32), (255, 0, 0))))])
    assert model.pixels is not None
    pixels = model.pixels.data[0]
    mean_arr, std_arr = np.array(sat_mean), np.array(sat_std)
    np.testing.assert_allclose(
        pixels[:, 192, 192], ([1.0, 0.0, 0.0] - mean_arr) / std_arr, atol=1e-5
    )
    expected_fill = np.array([round(c * 255.0) for c in sat_mean]) / 255.0
    np.testing.assert_allclose(pixels[:, 2, 192], (expected_fill - mean_arr) / std_arr, atol=1e-5)


def test_non_registry_dinov3_propagates_processor_load_errors_but_allows_404(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """Non-404 processor load failures raise at init instead of falling back to ImageNet."""
    cfg = SimpleNamespace(model_type="dinov3_vit", hidden_size=1024)
    fake_torch = SimpleNamespace(
        float32="float32",
        bfloat16="bfloat16",
        float16="float16",
        cuda=SimpleNamespace(is_available=lambda: False, device_count=lambda: 0),
        device=str,
        inference_mode=_InferenceMode,
        from_numpy=_Tensor,
    )

    class LocalEntryNotFoundError(OSError):
        pass

    class RemoteEntryNotFoundError(OSError):
        pass

    def fail_503(*_args: Any, **_kwargs: Any) -> Any:
        try:
            raise LocalEntryNotFoundError("503 Service Unavailable")
        except LocalEntryNotFoundError as cause:
            raise OSError("Hub unavailable") from cause

    fake_tf_503 = SimpleNamespace(
        AutoConfig=SimpleNamespace(from_pretrained=lambda *_a, **_kw: cfg),
        AutoImageProcessor=SimpleNamespace(from_pretrained=fail_503),
    )
    monkeypatch.setattr(
        "media_index.transformers_backend._require_torch_and_transformers",
        lambda: (fake_torch, fake_tf_503),
    )
    with pytest.raises(OSError, match="Hub unavailable"):
        TransformersLayoutBackend("facebook/dinov3-vitl16-pretrain-sat493m")

    def fail_404(*_args: Any, **_kwargs: Any) -> Any:
        try:
            raise RemoteEntryNotFoundError("404 Not Found")
        except RemoteEntryNotFoundError as cause:
            raise OSError("missing preprocessor_config.json") from cause

    fake_tf_404 = SimpleNamespace(
        AutoConfig=SimpleNamespace(from_pretrained=lambda *_a, **_kw: cfg),
        AutoImageProcessor=SimpleNamespace(from_pretrained=fail_404),
    )
    monkeypatch.setattr(
        "media_index.transformers_backend._require_torch_and_transformers",
        lambda: (fake_torch, fake_tf_404),
    )
    ok = TransformersLayoutBackend("custom/bare-dinov3")
    assert ok._vision_preprocess is not None
    assert ok._vision_preprocess.mean == pytest.approx((0.485, 0.456, 0.406))

    # A local snapshot with a corrupt preprocessor_config.json must raise at init.
    bad_dir = tmp_path / "corrupt-dinov3"
    bad_dir.mkdir()
    (bad_dir / "preprocessor_config.json").write_text("{corrupt json", encoding="utf-8")
    with pytest.raises(ValueError):
        TransformersLayoutBackend(str(bad_dir))


def test_non_registry_hub_download_handles_404_fallback_503_and_offline_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """Production hf_hub_download handles 404, processor_config fallback, 503, and offline cache."""
    try:
        hh_mod = importlib.import_module("huggingface_hub")
        hh_errors = importlib.import_module("huggingface_hub.errors")
        cached_no_exist: Any = hh_mod._CACHED_NO_EXIST
        remote_404_cls: Any = hh_errors.RemoteEntryNotFoundError
        local_not_found_cls: type[Exception] = hh_errors.LocalEntryNotFoundError
        gated_cls: Any = hh_errors.GatedRepoError
        dummy_resp = SimpleNamespace(
            status_code=404, headers={}, request=SimpleNamespace(url="http://hub.test")
        )

        def _make_remote_404() -> Exception:
            exc: Exception = remote_404_cls("404 Not Found", response=dummy_resp)
            return exc

        def _make_local_not_found(msg: str) -> Exception:
            return local_not_found_cls(msg)

        def _make_gated() -> Exception:
            exc: Exception = gated_cls("401 Gated", response=dummy_resp)
            return exc
    except ImportError:
        cached_no_exist = object()

        class _FallbackRemote404(OSError):
            pass

        _FallbackRemote404.__name__ = "RemoteEntryNotFoundError"

        class _FallbackLocalNotFound(OSError):
            pass

        _FallbackLocalNotFound.__name__ = "LocalEntryNotFoundError"

        class _FallbackGated(OSError):
            pass

        _FallbackGated.__name__ = "GatedRepoError"

        local_not_found_cls = _FallbackLocalNotFound

        def _make_remote_404() -> Exception:
            return _FallbackRemote404("404 Not Found")

        def _make_local_not_found(msg: str) -> Exception:
            return _FallbackLocalNotFound(msg)

        def _make_gated() -> Exception:
            return _FallbackGated("401 Gated")

    cfg = SimpleNamespace(model_type="dinov3_vit", hidden_size=1024)
    fake_torch = SimpleNamespace(
        float32="float32",
        bfloat16="bfloat16",
        float16="float16",
        cuda=SimpleNamespace(is_available=lambda: False, device_count=lambda: 0),
        device=str,
        inference_mode=_InferenceMode,
        from_numpy=_Tensor,
    )

    def _wire_hub(download_fn: Any, cache_fn: Any) -> None:
        fake_tf = SimpleNamespace(
            AutoConfig=SimpleNamespace(from_pretrained=lambda *_a, **_kw: cfg),
            utils=SimpleNamespace(
                hub=SimpleNamespace(
                    hf_hub_download=download_fn,
                    try_to_load_from_cache=cache_fn,
                    _CACHED_NO_EXIST=cached_no_exist,
                )
            ),
        )
        monkeypatch.setattr(
            "media_index.transformers_backend._require_torch_and_transformers",
            lambda: (fake_torch, fake_tf),
        )

    # 1) Both preprocessor_config.json and processor_config.json 404 -> family defaults.
    seen_both_404: list[str] = []

    def dl_both_404(_repo: str, name: str, **_kw: Any) -> str:
        seen_both_404.append(name)
        raise _make_remote_404()

    _wire_hub(dl_both_404, lambda *_a, **_kw: None)
    bare = TransformersLayoutBackend("org/bare-dinov3", family="dinov2", dim=128)
    assert seen_both_404 == ["preprocessor_config.json", "processor_config.json"]
    assert bare._vision_preprocess is not None
    assert bare._vision_preprocess.mean == pytest.approx((0.485, 0.456, 0.406))

    # 2) preprocessor_config.json 404 -> falls through to processor_config.json (SAT-493M).
    sat_cfg = tmp_path / "processor_config.json"
    sat_cfg.write_text(
        '{"image_processor": {"image_mean": [0.430, 0.411, 0.296], '
        '"image_std": [0.213, 0.156, 0.143]}}',
        encoding="utf-8",
    )

    def dl_second(_repo: str, name: str, **_kw: Any) -> str:
        if name == "preprocessor_config.json":
            raise _make_remote_404()
        return str(sat_cfg)

    _wire_hub(dl_second, lambda *_a, **_kw: None)
    sat = TransformersLayoutBackend("facebook/dinov3-vitl16-pretrain-sat493m")
    assert sat._vision_preprocess is not None
    assert sat._vision_preprocess.mean == pytest.approx((0.430, 0.411, 0.296))
    assert sat._vision_preprocess.std == pytest.approx((0.213, 0.156, 0.143))

    # 3) 503 uncached -> raises LocalEntryNotFoundError at init.
    _wire_hub(
        lambda *_a, **_kw: (_ for _ in ()).throw(_make_local_not_found("503 Service Unavailable")),
        lambda *_a, **_kw: None,
    )
    with pytest.raises(local_not_found_cls):
        TransformersLayoutBackend("facebook/dinov3-vitl16-pretrain-sat493m")

    # 4) Offline with both files confirmed absent via _CACHED_NO_EXIST -> family defaults.
    _wire_hub(
        lambda *_a, **_kw: (_ for _ in ()).throw(_make_local_not_found("offline cache miss")),
        lambda *_a, **_kw: cached_no_exist,
    )
    offline_absent = TransformersLayoutBackend(
        "org/bare-dinov3", family="dinov2", dim=128, local_files_only=True
    )
    assert offline_absent._vision_preprocess is not None
    assert offline_absent._vision_preprocess.mean == pytest.approx((0.485, 0.456, 0.406))

    # 5) Offline with unknown cache status (None) -> still raises.
    _wire_hub(
        lambda *_a, **_kw: (_ for _ in ()).throw(_make_local_not_found("offline cache miss")),
        lambda *_a, **_kw: None,
    )
    with pytest.raises(local_not_found_cls):
        TransformersLayoutBackend(
            "org/unknown-dinov3", family="dinov2", dim=128, local_files_only=True
        )

    # 6) Gated repo -> actionable RuntimeError.
    _wire_hub(
        lambda *_a, **_kw: (_ for _ in ()).throw(_make_gated()),
        lambda *_a, **_kw: None,
    )
    with pytest.raises(RuntimeError, match="hf auth login"):
        TransformersLayoutBackend("org/gated-dinov3", family="dinov2", dim=128)


def test_non_registry_real_hub_client_404_processor_config_and_offline_no_exist(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """Real transformers + huggingface_hub handle 404, processor_config, and offline .no_exist."""
    import http.server
    import json as _json
    import socketserver
    import threading

    real_torch = pytest.importorskip("torch")
    real_tf = pytest.importorskip("transformers")
    hh_constants = pytest.importorskip("huggingface_hub.constants")
    hh_errors = pytest.importorskip("huggingface_hub.errors")

    monkeypatch.setattr(
        "media_index.transformers_backend._require_torch_and_transformers",
        lambda: (real_torch, real_tf),
    )

    repo_files: dict[str, dict[str, str]] = {
        "o/bare": {},
        "o/sat": {
            "processor_config.json": _json.dumps(
                {"image_mean": [0.430, 0.411, 0.296], "image_std": [0.213, 0.156, 0.143]}
            )
        },
        "o/corrupt": {
            "preprocessor_config.json": "{not valid json",
        },
    }

    requests_seen: list[tuple[str, str]] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args: Any) -> None:
            return None

        def _serve(self, *, head_only: bool) -> None:
            parts = self.path.strip("/").split("/")
            repo = f"{parts[0]}/{parts[1]}" if len(parts) >= 2 else ""
            name = parts[-1] if parts else ""
            requests_seen.append((repo, name))
            content = repo_files.get(repo, {}).get(name)
            if content is not None:
                body = content.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-Repo-Commit", "a" * 40)
                self.send_header("ETag", f'"etag-{name}"')
                self.end_headers()
                if not head_only:
                    self.wfile.write(body)
                return
            self.send_response(404)
            self.send_header("X-Error-Code", "EntryNotFound")
            self.send_header("X-Repo-Commit", "a" * 40)
            self.end_headers()

        def do_HEAD(self) -> None:
            self._serve(head_only=True)

        def do_GET(self) -> None:
            self._serve(head_only=False)

    srv = socketserver.TCPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        cache_dir = str(tmp_path / "hf_cache")
        endpoint = f"http://127.0.0.1:{port}"
        monkeypatch.setattr(hh_constants, "ENDPOINT", endpoint)
        monkeypatch.setattr(
            hh_constants,
            "HUGGINGFACE_CO_URL_TEMPLATE",
            endpoint + "/{repo_id}/resolve/{revision}/{filename}",
        )
        monkeypatch.setattr(hh_constants, "HF_HUB_CACHE", cache_dir)

        # Online 404 on both configs -> falls back cleanly to family defaults.
        bare_online = TransformersLayoutBackend("o/bare", family="dinov2", dim=128)
        assert bare_online._vision_preprocess is not None
        assert bare_online._vision_preprocess.mean == pytest.approx((0.485, 0.456, 0.406))
        assert ("o/bare", "preprocessor_config.json") in requests_seen
        assert ("o/bare", "processor_config.json") in requests_seen

        # Offline re-open of the same repo uses the cached .no_exist markers.
        bare_offline = TransformersLayoutBackend(
            "o/bare", family="dinov2", dim=128, local_files_only=True
        )
        assert bare_offline._vision_preprocess is not None
        assert bare_offline._vision_preprocess.mean == pytest.approx((0.485, 0.456, 0.406))

        # Online 404 on preprocessor_config.json -> reads processor_config.json (SAT-493M).
        sat_online = TransformersLayoutBackend("o/sat", family="dinov3_vit", dim=128)
        assert sat_online._vision_preprocess is not None
        assert sat_online._vision_preprocess.mean == pytest.approx((0.430, 0.411, 0.296))
        assert sat_online._vision_preprocess.std == pytest.approx((0.213, 0.156, 0.143))

        # Offline re-open of o/sat reads cached .no_exist + cached processor_config.json.
        sat_offline = TransformersLayoutBackend(
            "o/sat", family="dinov3_vit", dim=128, local_files_only=True
        )
        assert sat_offline._vision_preprocess is not None
        assert sat_offline._vision_preprocess.mean == pytest.approx((0.430, 0.411, 0.296))

        # Corrupt JSON from Hub raises JSONDecodeError at init.
        with pytest.raises(_json.JSONDecodeError):
            TransformersLayoutBackend("o/corrupt", family="dinov3_vit", dim=128)

        # Offline unknown repo (no cache, no .no_exist) -> raises LocalEntryNotFoundError.
        with pytest.raises(hh_errors.LocalEntryNotFoundError):
            TransformersLayoutBackend(
                "o/never-seen", family="dinov2", dim=128, local_files_only=True
            )
    finally:
        srv.shutdown()
        srv.server_close()


def test_gated_repo_error_surfaces_actionable_hf_instructions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class GatedRepoError(OSError):
        pass

    def fail_gated(*_args: Any, **_kwargs: Any) -> Any:
        try:
            raise GatedRepoError("401 Client Error: GatedRepo")
        except GatedRepoError as cause:
            raise OSError("You are trying to access a gated repo.") from cause

    backend = TransformersLayoutBackend(DINOV3_VITL)
    monkeypatch.setattr(
        backend,
        "_transformers",
        SimpleNamespace(AutoModel=SimpleNamespace(from_pretrained=fail_gated)),
    )
    with pytest.raises(RuntimeError, match="hf auth login") as exc_info:
        backend.encode_image_bytes([("a", _png(Image.new("RGB", (8, 8))))])
    assert DINOV3_VITL in str(exc_info.value)
    assert "HF_TOKEN" in str(exc_info.value)

    fake_torch = SimpleNamespace(
        float32="float32",
        bfloat16="bfloat16",
        float16="float16",
        cuda=SimpleNamespace(is_available=lambda: False, device_count=lambda: 0),
        device=str,
        inference_mode=_InferenceMode,
        from_numpy=_Tensor,
    )
    fake_tf = SimpleNamespace(AutoConfig=SimpleNamespace(from_pretrained=fail_gated))
    monkeypatch.setattr(
        "media_index.transformers_backend._require_torch_and_transformers",
        lambda: (fake_torch, fake_tf),
    )
    with pytest.raises(RuntimeError, match="hf auth login"):
        TransformersLayoutBackend("facebook/dinov3-vit7b16-pretrain-lvd1689m")


# --------------------------------------------------------------------------- WD tagger


class _WdModel:
    def __init__(self) -> None:
        self.pixels: _Tensor | None = None

    def forward_features(self, x: _Tensor) -> _Tensor:
        self.pixels = x
        return x

    def forward_head(self, x: _Tensor, pre_logits: bool = False) -> _Tensor:
        assert pre_logits
        return _Tensor(np.tile(np.arange(1024.0), (x.shape[0], 1)))


def test_wd_tagger_input_is_white_padded_bgr_and_output_normalized() -> None:
    model = _WdModel()
    backend = _backend(WD_TAGGER, model)
    vecs, errors = backend.encode_image_bytes(
        [("tall", _png(Image.new("RGB", (32, 64), (255, 0, 0))))]
    )
    assert not errors
    features = np.arange(1024.0)
    np.testing.assert_allclose(vecs["tall"], features / np.linalg.norm(features), atol=1e-6)
    assert model.pixels is not None
    assert model.pixels.shape == (1, 3, 448, 448)
    pixels = model.pixels.data[0]
    # Pure red lands in the last channel because the model expects BGR.
    np.testing.assert_allclose(pixels[:, 224, 224], [-1, -1, 1], atol=1e-5)
    np.testing.assert_allclose(pixels[:, 224, 2], [1, 1, 1], atol=1e-5)


def test_wd_tagger_without_timm_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = importlib.import_module

    def no_timm(name: str, package: str | None = None) -> Any:
        if name == "timm":
            raise ModuleNotFoundError(name)
        return real_import(name, package)

    def no_torch() -> Any:
        raise RuntimeError("install the gpu extra")

    monkeypatch.setattr(importlib, "import_module", no_timm)
    monkeypatch.setattr(
        "media_index.transformers_backend._require_torch_and_transformers", no_torch
    )
    with pytest.raises(RuntimeError, match=r"media-index\[tagger\]"):
        TransformersLayoutBackend(WD_TAGGER)


@pytest.mark.parametrize(
    ("local_files_only", "source"),
    [(False, f"hf-hub:{WD_TAGGER}"), (True, "local-dir:/cache/snapshot")],
)
def test_wd_tagger_loads_through_timm(
    monkeypatch: pytest.MonkeyPatch, local_files_only: bool, source: str
) -> None:
    model = _WdModel()
    moved: list[dict[str, Any]] = []

    def to(**kwargs: Any) -> _WdModel:
        moved.append(kwargs)
        return model

    model.to = to  # type: ignore[attr-defined]
    model.eval = lambda: model  # type: ignore[attr-defined]
    created: list[tuple[str, bool]] = []

    def create_model(name: str, *, pretrained: bool) -> _WdModel:
        created.append((name, pretrained))
        return model

    def snapshot_download(model_id: str, *, local_files_only: bool) -> str:
        assert (model_id, local_files_only) == (WD_TAGGER, True)
        return "/cache/snapshot"

    modules = {
        "timm": SimpleNamespace(create_model=create_model),
        "huggingface_hub": SimpleNamespace(snapshot_download=snapshot_download),
    }
    monkeypatch.setattr(importlib, "import_module", modules.__getitem__)
    backend = TransformersLayoutBackend(WD_TAGGER, local_files_only=local_files_only)
    backend.encode_image_bytes([("a", _png(Image.new("RGB", (8, 8))))])
    assert created == [(source, True)]
    assert moved == [{"device": "cpu", "dtype": "bfloat16"}]


# --------------------------------------------------------------------------- transparency


def _transparent_red(mode: str) -> bytes:
    """Fully transparent pixels whose hidden color is red (or bright, for grayscale)."""
    if mode == "P":
        img = Image.new("P", (4, 4), 0)
        img.putpalette([255, 0, 0, 0, 255, 0])
        return _png(img, transparency=0)
    if mode == "I;16+tRNS":
        return _png(Image.fromarray(np.full((4, 4), 32768, dtype=np.uint16)), transparency=32768)
    if mode == "RGB+tRNS":
        return _png(Image.new("RGB", (4, 4), (255, 0, 0)), transparency=(255, 0, 0))
    return _png(Image.new(mode, (4, 4), (255, 0, 0, 0) if mode == "RGBA" else (200, 0)))


@pytest.mark.parametrize("mode", ["RGBA", "LA", "P", "RGB+tRNS", "I;16+tRNS"])
@pytest.mark.parametrize(
    ("model_id", "background"),
    [
        (QWEN, (124, 116, 104)),
        ("google/siglip2-so400m-patch14-384", (124, 116, 104)),
        (DINOV2, (124, 116, 104)),
        (WD_TAGGER, (255, 255, 255)),
    ],
)
def test_decode_composites_transparency_over_the_model_background(
    mode: str, model_id: str, background: tuple[int, int, int]
) -> None:
    img = _backend(model_id, SimpleNamespace()).decode_image_rgb(_transparent_red(mode))
    assert img.mode == "RGB"
    assert img.getpixel((1, 1)) == background


@pytest.mark.parametrize("key", [0, 256, 32768, 65535])
@pytest.mark.parametrize("present", [True, False])
def test_grayscale_png_matches_transparency_at_16_bits(key: int, present: bool) -> None:
    neighbor = key - 1 if key else 1
    samples = np.array([[key if present else neighbor, neighbor]], dtype=np.uint16)
    raw = _png(Image.fromarray(samples), transparency=key)
    background = (12, 34, 56)
    with Image.open(io.BytesIO(raw)) as image:
        expected = image.convert("RGB")
        if present:
            expected.putpixel((0, 0), background)
        assert has_visible_transparency(image) is present
        result = composite_to_rgb(image, background)
        assert result.tobytes() == expected.tobytes()
        assert not result.has_transparency_data
        assert image.info["transparency"] == key
        assert composite_to_rgb(result, WHITE_FILL).tobytes() == result.tobytes()
        assert _png(result)


def test_compositing_blends_partial_alpha_and_keeps_opaque_pixels_exact() -> None:
    half = composite_to_rgb(Image.new("RGBA", (1, 1), (255, 255, 255, 128)), (0, 0, 0))
    assert half.getpixel((0, 0)) == (128, 128, 128)

    rng = np.random.default_rng(0)
    rgb = Image.fromarray(rng.integers(0, 256, (16, 16, 3), dtype=np.uint8))
    for image in (rgb, rgb.convert("RGBA")):
        assert composite_to_rgb(image).tobytes() == rgb.tobytes()


class _CapturingMultiVectorBackend:
    """Backend-agnostic multi-vector stub; records the images the indexer hands it."""

    def __init__(self) -> None:
        self.seen: list[Image.Image] = []

    def encode_images_multi_vector(
        self, images: Sequence[Image.Image], *, device: str = "cpu"
    ) -> list[MultiVectorRecord]:
        _ = device
        self.seen.extend(images)
        return [record_from_unit_vectors(np.eye(2, 4, dtype=np.float32)) for _ in images]


class _CapturingOmniEVIE(OmniEVIE4BBackend):
    """OmniEVIE backend that records the images reaching the model instead of loading it."""

    def __init__(self) -> None:
        # The calling thread decodes raw bytes as the worker processes do (_decode_or_failure).
        super().__init__(allow_gpu=False, pool_workers=0)
        self.seen: list[Image.Image] = []

    def _token_stream[T, G](
        self,
        batches: Iterator[list[tuple[int, T]]],
        inputs: Callable[[list[T]], Any],
        tokens: Callable[[Any, list[int], Any, Any], list[tuple[int, Any, G]]],
        prep: Executor,
        *,
        device: DeviceUsed,
    ) -> Iterator[list[tuple[int, Any, G]]]:
        _ = inputs, tokens, prep, device
        for batch in batches:
            self.seen.extend(img.copy() for _, img in batch if isinstance(img, Image.Image))
            yield [(idx, None, [1, 2, 2]) for idx, _ in batch]  # type: ignore[misc]


@pytest.fixture
def _stub_omnievie_pooling(monkeypatch: pytest.MonkeyPatch) -> None:
    pooled = SimpleNamespace(numpy=lambda: np.eye(2, 4, dtype=np.float32))
    pooling = SimpleNamespace(image=lambda tokens, grid: pooled)
    monkeypatch.setitem(sys.modules, "omnievie", SimpleNamespace(pooling=pooling))
    monkeypatch.setitem(sys.modules, "omnievie.pooling", pooling)


def _via_indexer(raw: bytes) -> Image.Image:
    backend = _CapturingMultiVectorBackend()
    records = _image_multi_vectors(backend, [raw], "cpu")
    assert records[0] is not None
    (img,) = backend.seen
    return img


def _via_omnievie_bytes(raw: bytes) -> Image.Image:
    backend = _CapturingOmniEVIE()
    vectors, errors = backend.encode_image_bytes([("k", raw)], device="cpu")
    assert not errors
    assert set(vectors) == {"k"}
    (img,) = backend.seen
    return img


def _via_omnievie_images(raw: bytes) -> Image.Image:
    backend = _CapturingOmniEVIE()
    with Image.open(io.BytesIO(raw)) as opened:
        backend.encode_images_multi_vector([opened], device="cpu")
    (img,) = backend.seen
    return img


_MULTI_VECTOR_DECODERS = pytest.mark.parametrize(
    "decode",
    [_via_indexer, _via_omnievie_bytes, _via_omnievie_images],
    ids=["indexer", "omnievie-bytes", "omnievie-images"],
)


@_MULTI_VECTOR_DECODERS
@pytest.mark.parametrize("mode", ["RGBA", "LA", "P", "RGB+tRNS", "I;16+tRNS"])
@pytest.mark.usefixtures("_stub_omnievie_pooling")
def test_multi_vector_decoders_composite_hidden_color_over_neutral_fill(
    decode: Callable[[bytes], Image.Image], mode: str
) -> None:
    img = decode(_transparent_red(mode))
    assert img.mode == "RGB"
    assert img.getpixel((1, 1)) == NEUTRAL_FILL
    # Same pixels as the single-vector Qwen3-VL layout decode of the same bytes.
    single = _backend(QWEN, SimpleNamespace()).decode_image_rgb(_transparent_red(mode))
    assert img.tobytes() == single.tobytes()


@_MULTI_VECTOR_DECODERS
@pytest.mark.usefixtures("_stub_omnievie_pooling")
def test_multi_vector_decoders_blend_partial_alpha(
    decode: Callable[[bytes], Image.Image],
) -> None:
    img = decode(_png(Image.new("RGBA", (2, 2), (255, 0, 0, 128))))
    # Red at alpha 128 over NEUTRAL_FILL (124, 116, 104).
    assert img.getpixel((0, 0)) == (190, 58, 52)


def test_decode_composites_after_exif_rotation() -> None:
    img = Image.new("RGBA", (4, 2), (255, 0, 0, 0))
    exif = Image.Exif()
    exif[0x0112] = 6
    out = _backend(QWEN, SimpleNamespace()).decode_image_rgb(_png(img, exif=exif))
    assert out.size == (2, 4)
    assert out.getpixel((0, 0)) == NEUTRAL_FILL


_UPRIGHT_SIZE = (48, 80)


def _upright_portrait() -> Image.Image:
    """A portrait picture whose quadrants differ, so any turn or flip changes its pixels."""
    y, x = np.mgrid[0 : _UPRIGHT_SIZE[1], 0 : _UPRIGHT_SIZE[0]]
    return Image.fromarray(
        np.stack([x * 5, y * 3, np.where(x < y, 230, 20)], axis=-1).astype(np.uint8)
    )


def _jpeg(img: Image.Image, **save: Any) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95, subsampling=0, **save)
    return buf.getvalue()


def _phone_portrait() -> tuple[bytes, Image.Image]:
    """The portrait stored landscape, as phones save it, with EXIF orientation 6 (turn CW)."""
    exif = Image.Exif()
    exif[0x0112] = 6
    stored = _upright_portrait().transpose(Image.Transpose.ROTATE_90)
    return _jpeg(stored, exif=exif), _upright_portrait()


def _untagged_landscape() -> tuple[bytes, Image.Image]:
    """The same stored pixels without an orientation tag, shown as stored."""
    stored = _upright_portrait().transpose(Image.Transpose.ROTATE_90)
    return _jpeg(stored), stored


def _via_qwen(raw: bytes) -> Image.Image:
    return _backend(QWEN, SimpleNamespace()).decode_image_rgb(raw)


# The paths that decode the bytes of a file. Callers of ``encode_images_multi_vector`` hand it
# images they opened themselves, so orienting those is theirs to do.
_BYTE_DECODERS = pytest.mark.parametrize(
    "decode",
    [_via_qwen, _via_indexer, _via_omnievie_bytes],
    ids=["qwen", "indexer", "omnievie-bytes"],
)


@_BYTE_DECODERS
@pytest.mark.parametrize("photo", [_phone_portrait, _untagged_landscape])
@pytest.mark.usefixtures("_stub_omnievie_pooling")
def test_byte_decoders_embed_photos_as_shown(
    decode: Callable[[bytes], Image.Image],
    photo: Callable[[], tuple[bytes, Image.Image]],
) -> None:
    raw, shown = photo()
    img = decode(raw)
    assert img.mode == "RGB"
    assert img.size == shown.size
    error = np.abs(np.asarray(img, np.int16) - np.asarray(shown, np.int16))
    assert error.mean() < 3
    # Same pixels as the single-vector Qwen3-VL layout decode of the same bytes.
    assert img.tobytes() == _via_qwen(raw).tobytes()


# --------------------------------------------------------------------------- Qwen3-VL prompts


class _QwenProcessor:
    """Records the system instruction of every conversation."""

    def __init__(self) -> None:
        self.instructions: list[str] = []

    def apply_chat_template(self, conversations: Any, **_kwargs: Any) -> list[str]:
        self.instructions += [conv[0]["content"][0]["text"] for conv in conversations]
        return ["prompt"] * len(conversations)

    def __call__(self, *, text: Sequence[str], **_kwargs: Any) -> dict[str, Any]:
        return {"attention_mask": _Tensor(np.ones((len(text), 2)))}


def _qwen_backend() -> tuple[TransformersLayoutBackend, _QwenProcessor]:
    processor = _QwenProcessor()

    class _Model:
        def eval(self) -> None:
            return None

        def __call__(self, *, attention_mask: _Tensor) -> SimpleNamespace:
            return SimpleNamespace(last_hidden_state=_Tensor(np.ones((*attention_mask.shape, 4))))

    backend = TransformersLayoutBackend(
        QWEN, model_factory=lambda _dev, _dt: _Model(), processor_factory=lambda: processor
    )
    return backend, processor


def test_qwen_queries_use_the_retrieval_instruction_and_images_keep_the_indexed_one() -> None:
    backend, processor = _qwen_backend()
    backend.encode_texts(["a red dress"])
    backend.score_texts_against_vectors({"a": np.zeros(4, dtype=np.float32)}, ["a red dress"])
    backend.encode_image_bytes([("a", _png(Image.new("RGB", (64, 64))))])
    assert processor.instructions == [
        "Retrieve images relevant to the user's query.",
        "Retrieve images relevant to the user's query.",
        "Represent the user's input.",
    ]


def test_qwen_custom_instructions_reach_every_batch() -> None:
    backend, processor = _qwen_backend()
    texts = [f"text {i}" for i in range(backend.batch_size + 1)]
    backend.encode_texts(texts, instruction="Find paintings like this")
    assert processor.instructions == ["Find paintings like this."] * len(texts)

    processor.instructions.clear()
    backend.encode_texts(["a stored page"], instruction=DOCUMENT_TEXT_INSTRUCTION)
    assert processor.instructions == [QWEN3_VL_DEFAULT_INSTRUCTION]


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        (None, QWEN3_VL_QUERY_INSTRUCTION),
        ("  ", QWEN3_VL_QUERY_INSTRUCTION),
        (" Find photos ", "Find photos."),
        ("Find photos.", "Find photos."),
        ("Which photo fits?", "Which photo fits?"),
        ('Find "cats"', 'Find "cats".'),
        ("Keep confidence above 90%", "Keep confidence above 90%."),
        ("查找图片。", "查找图片。"),
        ("أي صورة؟", "أي صورة؟"),
    ],
)
def test_instruction_gets_terminal_punctuation(given: str | None, expected: str) -> None:
    assert normalize_qwen3_vl_query_instruction(given) == expected


def test_axis_instruction_names_both_poles_or_falls_back() -> None:
    both = build_qwen3_vl_axis_instruction(" a dark  night . ", "a bright day")
    assert both == (
        "Retrieve images that match the user's query on an axis ranging from "
        "a dark night to a bright day."
    )
    for negative, positive in [(None, "day"), ("night", None), ("", "day"), (" . . ", "day")]:
        assert build_qwen3_vl_axis_instruction(negative, positive) == QWEN3_VL_QUERY_INSTRUCTION
