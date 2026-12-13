"""Tests for vision-only encoders, transparency compositing, and Qwen3-VL text prompting."""

from __future__ import annotations

import importlib
import io
from collections.abc import Callable, Sequence
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from media_index.backend import DOCUMENT_TEXT_INSTRUCTION, StubImageBackend
from media_index.multimodal_backends import HybridLayoutRetrievalBackend
from media_index.protocol import ProtocolError
from media_index.transformers_backend import (
    KNOWN_LAYOUT_MODELS,
    NEUTRAL_FILL,
    QWEN3_VL_DEFAULT_INSTRUCTION,
    QWEN3_VL_QUERY_INSTRUCTION,
    WHITE_FILL,
    TransformersLayoutBackend,
    build_qwen3_vl_axis_instruction,
    composite_to_rgb,
    normalize_qwen3_vl_query_instruction,
    pad_square_resize,
)

DINOV2 = "facebook/dinov2-with-registers-large"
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


@pytest.mark.parametrize("model_id", [DINOV2, WD_TAGGER])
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
    if mode == "RGB+tRNS":
        return _png(Image.new("RGB", (4, 4), (255, 0, 0)), transparency=(255, 0, 0))
    return _png(Image.new(mode, (4, 4), (255, 0, 0, 0) if mode == "RGBA" else (200, 0)))


@pytest.mark.parametrize("mode", ["RGBA", "LA", "P", "RGB+tRNS"])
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


def test_compositing_blends_partial_alpha_and_keeps_opaque_pixels_exact() -> None:
    half = composite_to_rgb(Image.new("RGBA", (1, 1), (255, 255, 255, 128)), (0, 0, 0))
    assert half.getpixel((0, 0)) == (128, 128, 128)

    rng = np.random.default_rng(0)
    rgb = Image.fromarray(rng.integers(0, 256, (16, 16, 3), dtype=np.uint8))
    for image in (rgb, rgb.convert("RGBA")):
        assert composite_to_rgb(image).tobytes() == rgb.tobytes()


def test_decode_composites_after_exif_rotation() -> None:
    img = Image.new("RGBA", (4, 2), (255, 0, 0, 0))
    exif = Image.Exif()
    exif[0x0112] = 6
    out = _backend(QWEN, SimpleNamespace()).decode_image_rgb(_png(img, exif=exif))
    assert out.size == (2, 4)
    assert out.getpixel((0, 0)) == NEUTRAL_FILL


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
