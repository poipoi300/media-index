"""PyTorch + Hugging Face Transformers layout embedding backend for media-index."""

from __future__ import annotations

import gc
import importlib
import importlib.util
import json
import math
import os
import sys
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageOps

from media_index.imaging import open_image_for_embedding
from media_index.protocol import (
    VALID_POOLS,
    DeviceUsed,
    PoolMode,
    ProtocolError,
    make_layout_space_id,
)

ModelFamily = Literal["siglip", "qwen3_vl", "dinov2", "dinov3_vit", "dinov3_convnext", "wd_tagger"]
DtypeName = Literal["float32", "bfloat16", "float16"]

QWEN3_VL_IMAGE_FACTOR = 32
QWEN3_VL_MIN_PIXELS = 4 * QWEN3_VL_IMAGE_FACTOR * QWEN3_VL_IMAGE_FACTOR
# The shipped Qwen3-VL-Embedding-2B processor budget (``max_pixels`` 1310720), which the
# ``media-index#2`` bakeoff measured.
QWEN3_VL_MAX_PIXELS = 1280 * QWEN3_VL_IMAGE_FACTOR * QWEN3_VL_IMAGE_FACTOR
# Indexed image and video vectors were built with this instruction; changing it would
# invalidate them.
QWEN3_VL_DEFAULT_INSTRUCTION = "Represent the user's input."
QWEN3_VL_QUERY_INSTRUCTION = "Retrieve images relevant to the user's query."
# ASCII, ellipsis, CJK, Arabic and Devanagari sentence endings.
SENTENCE_ENDINGS = tuple(".!?\u2026\u3002\uff01\uff1f\u061f\u0964")
SIGLIP_MAX_TEXT_LENGTH = 64

RGB = tuple[int, int, int]
NEUTRAL_FILL: RGB = (124, 116, 104)
WHITE_FILL: RGB = (255, 255, 255)


@dataclass(frozen=True, slots=True)
class SquarePreprocess:
    """Aspect-preserving padded-square input recipe of a vision-only encoder."""

    size: int
    fill: RGB
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    bgr: bool = False


# Families listed here have no text tower.
VISION_ONLY_PREPROCESS: Mapping[ModelFamily, SquarePreprocess] = {
    "dinov2": SquarePreprocess(
        size=336,
        fill=NEUTRAL_FILL,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ),
    # DINOv3 ViTs use patch_size=16 and ConvNeXt has total stride 32: 384 gives a 24x24 patch
    # grid (matching DINOv2's 336/14=24x24) and divides evenly by 32 for ConvNeXt.
    "dinov3_vit": SquarePreprocess(
        size=384,
        fill=NEUTRAL_FILL,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ),
    "dinov3_convnext": SquarePreprocess(
        size=384,
        fill=NEUTRAL_FILL,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ),
    # The WD taggers were trained on white-padded BGR input.
    "wd_tagger": SquarePreprocess(
        size=448,
        fill=WHITE_FILL,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        bgr=True,
    ),
}


@dataclass(frozen=True, slots=True)
class LayoutModelSpec:
    """Calibrated runtime metadata for a supported layout embedding model."""

    model_id: str
    family: ModelFamily
    dim: int
    peak_vram_mib: int
    gpu_dtype: DtypeName
    cpu_dtype: Literal["float32", "bfloat16"] = "float32"
    preprocess_version: str = "v1"
    batch_size: int = 32

    @property
    def supports_text(self) -> bool:
        """Whether the model embeds text into the same space as its images."""
        return self.family not in VISION_ONLY_PREPROCESS


KNOWN_LAYOUT_MODELS: dict[str, LayoutModelSpec] = {
    "google/siglip2-base-patch16-224": LayoutModelSpec(
        model_id="google/siglip2-base-patch16-224",
        family="siglip",
        dim=768,
        peak_vram_mib=2048,
        gpu_dtype="bfloat16",
        cpu_dtype="bfloat16",
        preprocess_version="v1",
        batch_size=32,
    ),
    "google/siglip2-so400m-patch14-384": LayoutModelSpec(
        model_id="google/siglip2-so400m-patch14-384",
        family="siglip",
        dim=1152,
        peak_vram_mib=3840,
        gpu_dtype="bfloat16",
        cpu_dtype="bfloat16",
        preprocess_version="v1",
        batch_size=16,
    ),
    "Qwen/Qwen3-VL-Embedding-2B": LayoutModelSpec(
        model_id="Qwen/Qwen3-VL-Embedding-2B",
        family="qwen3_vl",
        dim=2048,
        peak_vram_mib=7168,
        gpu_dtype="bfloat16",
        cpu_dtype="bfloat16",
        # v2: shipped 1.31 MP image budget and native video segments.
        preprocess_version="v2",
        batch_size=8,
    ),
    "facebook/dinov2-with-registers-large": LayoutModelSpec(
        model_id="facebook/dinov2-with-registers-large",
        family="dinov2",
        dim=2048,  # 1024-d CLS token + 1024-d mean patch token.
        peak_vram_mib=2304,  # 1938 MiB NVML peak, by the evals/image_layout_eval.py rule.
        gpu_dtype="bfloat16",
        cpu_dtype="bfloat16",
        preprocess_version="v1",
        batch_size=32,
    ),
    # DINOv3 checkpoints are gated on Hugging Face; VRAM budgets below are calibrated from
    # real DINOv3 architectures with random weights on RTX 5090 (pending live weight verification).
    "facebook/dinov3-vitb16-pretrain-lvd1689m": LayoutModelSpec(
        model_id="facebook/dinov3-vitb16-pretrain-lvd1689m",
        family="dinov3_vit",
        dim=1536,  # 768-d CLS token + 768-d mean patch token.
        peak_vram_mib=2048,
        gpu_dtype="bfloat16",
        cpu_dtype="bfloat16",
        preprocess_version="v1",
        batch_size=32,
    ),
    "facebook/dinov3-vitl16-pretrain-lvd1689m": LayoutModelSpec(
        model_id="facebook/dinov3-vitl16-pretrain-lvd1689m",
        family="dinov3_vit",
        dim=2048,  # 1024-d CLS token + 1024-d mean patch token.
        peak_vram_mib=2560,
        gpu_dtype="bfloat16",
        cpu_dtype="bfloat16",
        preprocess_version="v1",
        batch_size=32,
    ),
    "facebook/dinov3-vith16plus-pretrain-lvd1689m": LayoutModelSpec(
        model_id="facebook/dinov3-vith16plus-pretrain-lvd1689m",
        family="dinov3_vit",
        dim=2560,  # 1280-d CLS token + 1280-d mean patch token.
        peak_vram_mib=4096,
        gpu_dtype="bfloat16",
        cpu_dtype="bfloat16",
        preprocess_version="v1",
        batch_size=16,
    ),
    "facebook/dinov3-convnext-large-pretrain-lvd1689m": LayoutModelSpec(
        model_id="facebook/dinov3-convnext-large-pretrain-lvd1689m",
        family="dinov3_convnext",
        dim=1536,  # 1536-d LayerNorm(GlobalAvgPool(last_stage)) pooler_output.
        peak_vram_mib=2816,
        gpu_dtype="bfloat16",
        cpu_dtype="bfloat16",
        preprocess_version="v1",
        batch_size=32,
    ),
    "SmilingWolf/wd-eva02-large-tagger-v3": LayoutModelSpec(
        model_id="SmilingWolf/wd-eva02-large-tagger-v3",
        family="wd_tagger",
        dim=1024,
        peak_vram_mib=3072,  # 2710 MiB NVML peak, by the evals/image_layout_eval.py rule.
        gpu_dtype="bfloat16",
        cpu_dtype="bfloat16",
        preprocess_version="v1",
        batch_size=32,
    ),
}

DEFAULT_LAYOUT_MODEL_ID = "google/siglip2-so400m-patch14-384"

_DECODE_POOL_LOCK = threading.Lock()
_DECODE_POOL: ThreadPoolExecutor | None = None
_PREPARE_POOL_LOCK = threading.Lock()
_PREPARE_POOL: ThreadPoolExecutor | None = None


def _get_decode_pool() -> ThreadPoolExecutor:
    """Shared bounded CPU pool for parallel PIL image decode + resize."""
    global _DECODE_POOL
    if _DECODE_POOL is None:
        with _DECODE_POOL_LOCK:
            if _DECODE_POOL is None:
                workers = min(8, max(2, (os.cpu_count() or 4) // 2))
                _DECODE_POOL = ThreadPoolExecutor(
                    max_workers=workers,
                    thread_name_prefix="mi-img-decode",
                )
    return _DECODE_POOL


def _get_prepare_pool() -> ThreadPoolExecutor:
    """Separate 2-worker pool for double-buffered processor preparation (avoids nested deadlock)."""
    global _PREPARE_POOL
    if _PREPARE_POOL is None:
        with _PREPARE_POOL_LOCK:
            if _PREPARE_POOL is None:
                _PREPARE_POOL = ThreadPoolExecutor(
                    max_workers=2,
                    thread_name_prefix="mi-img-prep",
                )
    return _PREPARE_POOL


@dataclass(frozen=True, slots=True)
class PreparedImageBatch:
    """Pre-decoded and processor-collated image chunks ready for device forward pass."""

    pool: PoolMode
    chunks: tuple[tuple[tuple[str, ...], dict[str, Any]], ...]
    errors: dict[str, str]


def transformers_available() -> bool:
    """Return whether optional ``torch`` and ``transformers`` dependencies are installed."""
    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("transformers") is not None
    )


def _require_torch_and_transformers() -> tuple[Any, Any]:
    """Import ``torch`` and ``transformers`` lazily with an actionable install error."""
    try:
        torch_mod = importlib.import_module("torch")
        transformers_mod = importlib.import_module("transformers")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "torch and transformers are required for TransformersLayoutBackend. "
            "Install optional dependencies with 'uv sync --extra gpu' or pass "
            "'--backend stub' for deterministic RGB-patch testing."
        ) from exc
    return torch_mod, transformers_mod


def _require_timm() -> Any:
    """Import ``timm`` lazily with an actionable install error."""
    try:
        return importlib.import_module("timm")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "timm is required for WD tagger encoders. Install the optional "
            "'media-index[tagger]' dependencies with 'uv sync --extra tagger'."
        ) from exc


def _detect_cuda_available(torch_mod: Any, device_index: int) -> bool:
    if device_index < 0:
        return False
    try:
        return bool(torch_mod.cuda.is_available() and device_index < torch_mod.cuda.device_count())
    except Exception:
        return False


def _resolve_dtype(torch_mod: Any, dtype_name: DtypeName) -> Any:
    mapping: dict[DtypeName, Any] = {
        "float32": torch_mod.float32,
        "bfloat16": torch_mod.bfloat16,
        "float16": torch_mod.float16,
    }
    return mapping[dtype_name]


def _extract_feature_tensor(output: Any) -> Any:
    """Handle transformers 5.x ModelOutput objects and raw Tensor returns uniformly."""
    pooler = getattr(output, "pooler_output", None)
    if pooler is not None:
        return pooler
    last_hidden = getattr(output, "last_hidden_state", None)
    if last_hidden is not None:
        return last_hidden
    return output


def _l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize each row of a 2D array to float32, preserving zero rows."""
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe = np.where(norms < 1e-12, 1.0, norms)
    normalized = np.where(norms < 1e-12, 0.0, arr / safe)
    return normalized.astype(np.float32, copy=False)


def normalize_qwen3_vl_query_instruction(instruction: str | None) -> str:
    """Return the text-query system instruction, ending in one of :data:`SENTENCE_ENDINGS`.

    ``None`` and blank strings select :data:`QWEN3_VL_QUERY_INSTRUCTION`. The Qwen3-VL-Embedding
    guide requires instructions to end with punctuation.
    """
    text = (instruction or "").strip()
    if not text:
        return QWEN3_VL_QUERY_INSTRUCTION
    return text if text.endswith(SENTENCE_ENDINGS) else f"{text}."


def build_qwen3_vl_axis_instruction(negative: str | None, positive: str | None) -> str:
    """Build an opt-in query instruction naming both poles of a text axis.

    Use it as ``instruction`` when embedding either pole. Against the default query instruction
    it raised mean ROC-AUC by 0.03 over 24 axes but won only 13 of them, so compare both on your
    axis. With fewer than two poles the default query instruction is returned.
    """
    neg, pos = (" ".join((pole or "").split()).rstrip(" .!?") for pole in (negative, positive))
    if not neg or not pos:
        return QWEN3_VL_QUERY_INSTRUCTION
    return f"Retrieve images that match the user's query on an axis ranging from {neg} to {pos}."


def _grayscale_transparency_mask(image: Image.Image) -> Image.Image | None:
    """Match a 16-bit PNG transparency key before distinct samples collapse to the same byte."""
    key = image.info.get("transparency")
    if image.mode.startswith("I;16") and isinstance(key, int):
        return Image.fromarray(np.asarray(image) == key)
    return None


def composite_to_rgb(image: Image.Image, background: RGB = NEUTRAL_FILL) -> Image.Image:
    """Convert to RGB, compositing any transparency over ``background``.

    A plain ``convert("RGB")`` drops alpha and exposes whatever color the encoder left in the
    invisible pixels.
    """
    if not image.has_transparency_data:
        return image.convert("RGB")
    mask = _grayscale_transparency_mask(image)
    if mask is not None:
        rgb = image.convert("RGB")
        rgb.info.pop("transparency", None)
        rgb.paste(background, mask=mask)
        return rgb
    rgba = image if image.mode == "RGBA" else image.convert("RGBA")
    canvas = Image.new("RGB", rgba.size, background)
    canvas.paste(rgba, mask=rgba)
    return canvas


def decode_upright_rgb(raw_bytes: bytes, background: RGB = NEUTRAL_FILL) -> Image.Image:
    """Decode image bytes into an upright RGB image for embedding.

    The image is turned by its EXIF orientation, so a phone photo stored sideways with an
    orientation tag embeds as it is shown, and its transparency is then composited over
    ``background``.
    """
    with open_image_for_embedding(raw_bytes) as img:
        ImageOps.exif_transpose(img, in_place=True)
        return composite_to_rgb(img, background)


def has_visible_transparency(image: Image.Image) -> bool:
    """Return whether ``composite_to_rgb`` blends any pixel on the active frame.

    Opaque images without transparency metadata return ``False`` without decoding pixel data;
    images with alpha or ``tRNS`` transparency return ``True`` only when at least one pixel has
    alpha below 255.
    """
    if not image.has_transparency_data:
        return False
    mask = _grayscale_transparency_mask(image)
    if mask is not None:
        return mask.getbbox() is not None
    rgba = image if image.mode == "RGBA" else image.convert("RGBA")
    alpha_min = rgba.getchannel("A").getextrema()[0]
    if isinstance(alpha_min, tuple):
        return min(alpha_min) < 255
    return alpha_min < 255


def pad_square_resize(image: Image.Image, size: int, fill: RGB) -> Image.Image:
    """Fit an RGB image inside a centered ``size`` x ``size`` square, padding with ``fill``."""
    scale = size / max(image.size)
    width, height = (max(1, round(side * scale)) for side in image.size)
    resized = image.resize((width, height), Image.Resampling.BICUBIC)
    if width == height:
        return resized
    canvas = Image.new("RGB", (size, size), fill)
    canvas.paste(resized, ((size - width) // 2, (size - height) // 2))
    return canvas


class _SquareImageProcessor:
    """Normalize pre-squared RGB images into a ``pixel_values`` tensor, like a HF processor."""

    def __init__(self, torch_mod: Any, preprocess: SquarePreprocess) -> None:
        self._torch = torch_mod
        self._preprocess = preprocess

    def __call__(self, *, images: Sequence[Image.Image], return_tensors: str) -> dict[str, Any]:
        _ = return_tensors
        cfg = self._preprocess
        pixels = np.stack([np.asarray(img, dtype=np.float32) for img in images]) / 255.0
        pixels -= np.asarray(cfg.mean, dtype=np.float32)
        pixels /= np.asarray(cfg.std, dtype=np.float32)
        if cfg.bgr:
            pixels = pixels[..., ::-1]
        nchw = np.ascontiguousarray(pixels.transpose(0, 3, 1, 2), dtype=np.float32)
        return {"pixel_values": self._torch.from_numpy(nchw)}


def smart_resize_qwen3_vl(
    image: Image.Image,
    *,
    factor: int = QWEN3_VL_IMAGE_FACTOR,
    min_pixels: int = QWEN3_VL_MIN_PIXELS,
    max_pixels: int = QWEN3_VL_MAX_PIXELS,
) -> Image.Image:
    """Resize an RGB image to Qwen3-VL patch multiples without exceeding ``max_pixels``."""
    rgb = image.convert("RGB")
    width, height = rgb.size
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: {width}x{height}")

    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = max(factor, math.ceil(height * beta / factor) * factor)
        w_bar = max(factor, math.ceil(width * beta / factor) * factor)

    # Extreme aspect ratios (e.g. 40000x1) can still exceed max_pixels after clamping
    # the short side up to ``factor``; cap the longer side so area stays <= max_pixels.
    if h_bar * w_bar > max_pixels:
        if w_bar >= h_bar:
            w_bar = max(factor, (max_pixels // h_bar // factor) * factor)
        else:
            h_bar = max(factor, (max_pixels // w_bar // factor) * factor)

    if (w_bar, h_bar) == rgb.size:
        return rgb
    return rgb.resize((w_bar, h_bar), Image.Resampling.BICUBIC)


def _is_gated_repo_error(exc: BaseException) -> bool:
    """Return whether ``exc`` or its cause/context chain is a HF ``GatedRepoError``."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if type(cur).__name__ == "GatedRepoError":
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _gated_repo_error(model_id: str) -> RuntimeError:
    return RuntimeError(
        f"Hugging Face model {model_id!r} is gated and requires access approval plus "
        f"authentication. Request access at https://huggingface.co/{model_id}, then "
        "authenticate with 'hf auth login' or set HF_TOKEN."
    )


def _positive_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


def _rgb_float_triple(value: Any) -> tuple[float, float, float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    try:
        vals = [float(x) for x in value]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(x) for x in vals):
        return None
    return (vals[0], vals[1], vals[2])


def _is_absent_entry_error(exc: BaseException) -> bool:
    """Return whether ``exc`` proves a Hub repo lacks the file (404), never 503/offline."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        name = type(cur).__name__
        if name in {"EntryNotFoundError", "RemoteEntryNotFoundError"}:
            return True
        if name == "LocalEntryNotFoundError":
            return False
        cur = cur.__cause__ or cur.__context__
    return False


def _is_local_entry_not_found_error(exc: BaseException) -> bool:
    """Return whether ``exc`` or its cause/context chain is ``LocalEntryNotFoundError``."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if type(cur).__name__ == "LocalEntryNotFoundError":
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _hub_api_for_transformers(
    transformers_mod: Any,
) -> tuple[Callable[..., Any], Callable[..., Any] | None, Any] | None:
    """Return Hub download/cache helpers for real transformers modules."""
    hub_utils = getattr(getattr(transformers_mod, "utils", None), "hub", None)
    if hub_utils is None:
        return None
    hf_hub_download = getattr(hub_utils, "hf_hub_download", None)
    try_to_load_from_cache = getattr(hub_utils, "try_to_load_from_cache", None)
    cached_no_exist = getattr(hub_utils, "_CACHED_NO_EXIST", None)
    if not callable(hf_hub_download):
        try:
            huggingface_hub = importlib.import_module("huggingface_hub")
        except ImportError:
            return None
        hf_hub_download = getattr(huggingface_hub, "hf_hub_download", None)
        if not callable(try_to_load_from_cache):
            try_to_load_from_cache = getattr(huggingface_hub, "try_to_load_from_cache", None)
        if cached_no_exist is None:
            cached_no_exist = getattr(huggingface_hub, "_CACHED_NO_EXIST", None)
    if not callable(hf_hub_download):
        return None
    return (
        hf_hub_download,
        try_to_load_from_cache if callable(try_to_load_from_cache) else None,
        cached_no_exist,
    )


def _preprocess_from_mean_std(
    base: SquarePreprocess,
    mean_raw: Any,
    std_raw: Any,
) -> SquarePreprocess:
    mean = _rgb_float_triple(mean_raw)
    std = _rgb_float_triple(std_raw)
    if mean is None or std is None or not all(s > 0.0 for s in std):
        return base
    fill = (
        max(0, min(255, round(mean[0] * 255.0))),
        max(0, min(255, round(mean[1] * 255.0))),
        max(0, min(255, round(mean[2] * 255.0))),
    )
    return SquarePreprocess(
        size=base.size,
        fill=fill,
        mean=mean,
        std=std,
        bgr=base.bgr,
    )


def _preprocess_from_json_file(base: SquarePreprocess, path: Path) -> SquarePreprocess:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError(f"Expected JSON object in image processor config {path}")
    img_cfg = data.get("image_processor")
    source = img_cfg if isinstance(img_cfg, Mapping) else data
    return _preprocess_from_mean_std(base, source.get("image_mean"), source.get("image_std"))


def _resolve_vision_preprocess(
    model_id: str,
    family: ModelFamily,
    *,
    transformers_mod: Any,
    local_files_only: bool,
    has_processor_factory: bool,
) -> SquarePreprocess | None:
    """Resolve padding and RGB normalization once at backend construction.

    Curated registry entries use their calibrated recipe directly. Non-registry
    DINOv2/DINOv3 checkpoints (such as SAT-493M satellite weights) read their
    ``image_mean``/``image_std`` from ``preprocessor_config.json`` or
    ``processor_config.json``; only confirmed absence falls back to family
    defaults so Hub outages or corrupt configs never silently write wrong vectors.
    """
    base = VISION_ONLY_PREPROCESS.get(family)
    if base is None:
        return None
    if model_id in KNOWN_LAYOUT_MODELS or family == "wd_tagger" or has_processor_factory:
        return base

    config_names = ("preprocessor_config.json", "processor_config.json")
    local_dir = Path(model_id)
    if local_dir.is_dir():
        for name in config_names:
            candidate = local_dir / name
            if candidate.is_file():
                return _preprocess_from_json_file(base, candidate)
        return base

    hub_api = _hub_api_for_transformers(transformers_mod)
    if hub_api is not None:
        hf_hub_download, try_to_load_from_cache, cached_no_exist = hub_api
        for name in config_names:
            try:
                resolved_path = hf_hub_download(
                    model_id,
                    name,
                    local_files_only=local_files_only,
                )
            except Exception as exc:
                if _is_gated_repo_error(exc):
                    raise _gated_repo_error(model_id) from exc
                if _is_absent_entry_error(exc):
                    continue
                if (
                    _is_local_entry_not_found_error(exc)
                    and try_to_load_from_cache is not None
                    and cached_no_exist is not None
                    and try_to_load_from_cache(model_id, name) is cached_no_exist
                ):
                    continue
                raise
            if resolved_path is not None:
                return _preprocess_from_json_file(base, Path(resolved_path))
        return base

    auto_img_proc = getattr(transformers_mod, "AutoImageProcessor", None)
    if auto_img_proc is None:
        return base
    try:
        proc = auto_img_proc.from_pretrained(model_id, local_files_only=local_files_only)
    except Exception as exc:
        if _is_gated_repo_error(exc):
            raise _gated_repo_error(model_id) from exc
        if _is_absent_entry_error(exc):
            return base
        raise
    return _preprocess_from_mean_std(
        base,
        getattr(proc, "image_mean", None),
        getattr(proc, "image_std", None),
    )


def _clear_dinov3_vit_cuda_caches() -> None:
    """Clear transformers' module-level DINOv3 RoPE coordinate cache holding CUDA tensors."""
    mod = sys.modules.get("transformers.models.dinov3_vit.modeling_dinov3_vit")
    if mod is None:
        return
    fn = getattr(mod, "get_patches_center_coordinates", None)
    if fn is None:
        return
    direct = getattr(fn, "cache_clear", None)
    if callable(direct):
        direct()
    for cell in getattr(fn, "__closure__", None) or ():
        with suppress(ValueError):
            clear = getattr(cell.cell_contents, "cache_clear", None)
            if callable(clear):
                clear()


def _infer_family_and_dim(
    model_id: str,
    *,
    transformers_mod: Any,
    local_files_only: bool = False,
) -> tuple[ModelFamily, int]:
    """Read model family and embedding dimension from Hugging Face config."""
    try:
        cfg = transformers_mod.AutoConfig.from_pretrained(
            model_id, local_files_only=local_files_only
        )
    except Exception as exc:
        if _is_gated_repo_error(exc):
            raise _gated_repo_error(model_id) from exc
        raise
    model_type = str(getattr(cfg, "model_type", "")).lower()
    raw_dim: Any = None
    if model_type in {"siglip", "siglip2"}:
        family: ModelFamily = "siglip"
        text_cfg = getattr(cfg, "text_config", None)
        vision_cfg = getattr(cfg, "vision_config", None)
        raw_dim = (
            getattr(text_cfg, "projection_size", None)
            or getattr(cfg, "projection_dim", None)
            or getattr(text_cfg, "hidden_size", None)
            or getattr(vision_cfg, "hidden_size", None)
        )
    elif model_type == "qwen3_vl":
        family = "qwen3_vl"
        text_cfg = getattr(cfg, "text_config", None)
        raw_dim = getattr(text_cfg, "hidden_size", None) or getattr(cfg, "hidden_size", None)
    elif model_type in {"dinov2", "dinov2_with_registers"}:
        family = "dinov2"
        hidden = _positive_int(getattr(cfg, "hidden_size", None))
        raw_dim = hidden * 2 if hidden is not None else None
    elif model_type == "dinov3_vit":
        family = "dinov3_vit"
        hidden = _positive_int(getattr(cfg, "hidden_size", None))
        raw_dim = hidden * 2 if hidden is not None else None
    elif model_type == "dinov3_convnext":
        family = "dinov3_convnext"
        hidden_sizes = getattr(cfg, "hidden_sizes", None)
        raw_dim = (
            hidden_sizes[-1]
            if isinstance(hidden_sizes, (list, tuple)) and hidden_sizes
            else getattr(cfg, "hidden_size", None)
        )
    else:
        raise ValueError(
            f"Unsupported transformers model_type {model_type!r} for {model_id!r}. "
            "Supported families: siglip, siglip2, qwen3_vl, dinov2, dinov2_with_registers, "
            "dinov3_vit, dinov3_convnext."
        )
    dim = _positive_int(raw_dim)
    if dim is None:
        raise ValueError(f"Could not determine embedding dimension for {model_id!r}")
    return family, dim


class TransformersLayoutBackend:
    """Production single-vector layout encoder with verified GPU and CPU paths.

    Vision-language families embed images and text in one space; vision-only families
    (``supports_text`` is ``False``) embed images alone.

    Maintains isolated GPU and CPU model instances behind separate locks so:
    - CPU fallback never initializes CUDA or perturbs GPU residency.
    - ``unload_gpu()`` drops GPU weights and releases the CUDA allocator cache without
      evicting a warm CPU fallback model needed during ComfyUI ``yield_block`` leases.
    - Both devices emit identical ``layout_space_id`` strings and matching L2-normalized
      ``float32`` vectors.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_LAYOUT_MODEL_ID,
        *,
        family: Literal["auto"] | ModelFamily = "auto",
        dim: int | None = None,
        peak_vram_mib: int | None = None,
        gpu_dtype: DtypeName | None = None,
        cpu_dtype: Literal["float32", "bfloat16"] | None = None,
        preprocess_version: str | None = None,
        batch_size: int | None = None,
        allow_gpu: bool = True,
        device_index: int = 0,
        local_files_only: bool = False,
        model_factory: Callable[[Any, Any], Any] | None = None,
        processor_factory: Callable[[], Any] | None = None,
        supports_gpu_override: bool | None = None,
    ) -> None:
        spec = KNOWN_LAYOUT_MODELS.get(model_id)
        requested_family = spec.family if family == "auto" and spec is not None else family
        if requested_family == "wd_tagger" and model_factory is None:
            # Checked before torch: the tagger extra installs every dependency.
            _require_timm()
        torch_mod, transformers_mod = _require_torch_and_transformers()
        self._torch = torch_mod
        self._transformers = transformers_mod

        if family != "auto":
            resolved_family: ModelFamily = family
        elif spec is not None:
            resolved_family = spec.family
        else:
            resolved_family, inferred_dim = _infer_family_and_dim(
                model_id,
                transformers_mod=transformers_mod,
                local_files_only=local_files_only,
            )
            if dim is None:
                dim = inferred_dim

        if dim is not None:
            resolved_dim = int(dim)
        elif spec is not None:
            resolved_dim = spec.dim
        else:
            _, resolved_dim = _infer_family_and_dim(
                model_id,
                transformers_mod=transformers_mod,
                local_files_only=local_files_only,
            )
        if resolved_dim <= 0:
            raise ValueError(f"Embedding dim must be positive, got {resolved_dim}")

        self._model_id = model_id
        self._family: ModelFamily = resolved_family
        self._representation = "single_vector"
        self._preprocess_version = (
            preprocess_version
            if preprocess_version is not None
            else (
                spec.preprocess_version
                if spec is not None
                # Qwen3-VL v2: shipped 1.31 MP image budget and native video segments.
                else ("v2" if resolved_family == "qwen3_vl" else "v1")
            )
        )
        self._dim = resolved_dim
        self._gpu_dtype_name: DtypeName = (
            gpu_dtype
            if gpu_dtype is not None
            else (spec.gpu_dtype if spec is not None else "bfloat16")
        )
        self._cpu_dtype_name: Literal["float32", "bfloat16"] = (
            cpu_dtype
            if cpu_dtype is not None
            else (spec.cpu_dtype if spec is not None else "float32")
        )
        default_batch = spec.batch_size if spec is not None else 16
        self._batch_size = max(1, int(batch_size if batch_size is not None else default_batch))
        self._device_index = device_index
        self._local_files_only = local_files_only
        self._model_factory = model_factory
        self._processor_factory = processor_factory

        if supports_gpu_override is not None:
            self._supports_gpu = bool(allow_gpu and supports_gpu_override)
        else:
            self._supports_gpu = bool(allow_gpu and _detect_cuda_available(torch_mod, device_index))

        default_vram = spec.peak_vram_mib if spec is not None else 4096
        configured_vram = default_vram if peak_vram_mib is None else max(0, int(peak_vram_mib))
        self._configured_peak_vram_mib = configured_vram
        self._peak_vram_mib = configured_vram if self._supports_gpu else 0

        self._proc_lock = threading.RLock()
        self._cpu_lock = threading.RLock()
        self._gpu_lock = threading.RLock()

        self._processor: Any = None
        self._vision_preprocess: SquarePreprocess | None = _resolve_vision_preprocess(
            model_id,
            resolved_family,
            transformers_mod=transformers_mod,
            local_files_only=local_files_only,
            has_processor_factory=(processor_factory is not None),
        )
        self._cpu_model: Any = None
        self._gpu_model: Any = None
        self._gpu_resident = False
        self._cuda_touched = False

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def family(self) -> ModelFamily:
        return self._family

    @property
    def supports_text(self) -> bool:
        """Whether :meth:`encode_texts` can embed text into the image space."""
        return self._family not in VISION_ONLY_PREPROCESS

    @property
    def representation(self) -> str:
        return self._representation

    @property
    def preprocess_version(self) -> str:
        return self._preprocess_version

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def peak_vram_mib(self) -> int:
        return self._peak_vram_mib

    @property
    def configured_peak_vram_mib(self) -> int:
        """Model size estimate in MiB even when running in CPU-only mode."""
        return self._configured_peak_vram_mib

    @property
    def supports_gpu(self) -> bool:
        return self._supports_gpu

    @property
    def gpu_resident(self) -> bool:
        return self._gpu_resident

    @property
    def cpu_resident(self) -> bool:
        return self._cpu_model is not None

    @property
    def gpu_dtype(self) -> DtypeName:
        return self._gpu_dtype_name

    @property
    def cpu_dtype(self) -> Literal["float32", "bfloat16"]:
        return self._cpu_dtype_name

    @property
    def batch_size(self) -> int:
        return self._batch_size

    def layout_space_id(self, pool: PoolMode = "mean") -> str:
        self._validate_pool(pool)
        return make_layout_space_id(
            self._model_id, self._representation, self._preprocess_version, pool
        )

    def _validate_pool(self, pool: PoolMode) -> None:
        if pool not in VALID_POOLS:
            raise ProtocolError("invalid_pool", f"Unsupported pool mode: {pool!r}")
        if pool != "mean":
            raise ProtocolError(
                "invalid_pool",
                f"Single-vector layout backend {self._model_id!r} only supports "
                f"pool='mean' (got {pool!r}).",
            )

    def _get_processor(self) -> Any:
        with self._proc_lock:
            if self._processor is None:
                if self._processor_factory is not None:
                    self._processor = self._processor_factory()
                elif self._vision_preprocess is not None:
                    self._processor = _SquareImageProcessor(self._torch, self._vision_preprocess)
                elif self._family == "qwen3_vl":
                    try:
                        self._processor = self._transformers.AutoProcessor.from_pretrained(
                            self._model_id,
                            padding_side="right",
                            local_files_only=self._local_files_only,
                        )
                    except Exception as exc:
                        if _is_gated_repo_error(exc):
                            raise _gated_repo_error(self._model_id) from exc
                        raise
                else:
                    try:
                        self._processor = self._transformers.AutoProcessor.from_pretrained(
                            self._model_id,
                            local_files_only=self._local_files_only,
                        )
                    except Exception as exc:
                        if _is_gated_repo_error(exc):
                            raise _gated_repo_error(self._model_id) from exc
                        raise
            return self._processor

    def _instantiate_model(self, target_device: Any, target_dtype: Any) -> Any:
        if self._model_factory is not None:
            model = self._model_factory(target_device, target_dtype)
            model.eval()
            return model
        if self._family == "wd_tagger":
            model = _require_timm().create_model(self._timm_model_name(), pretrained=True)
            model = model.to(device=target_device, dtype=target_dtype)
            model.eval()
            return model
        try:
            if self._family == "qwen3_vl":
                model = self._transformers.Qwen3VLModel.from_pretrained(
                    self._model_id,
                    dtype=target_dtype,
                    local_files_only=self._local_files_only,
                )
            else:
                model = self._transformers.AutoModel.from_pretrained(
                    self._model_id,
                    dtype=target_dtype,
                    local_files_only=self._local_files_only,
                )
        except Exception as exc:
            if _is_gated_repo_error(exc):
                raise _gated_repo_error(self._model_id) from exc
            raise
        model = model.to(target_device)
        model.eval()
        return model

    def _timm_model_name(self) -> str:
        """Return the timm source for this model, without network access when local-only."""
        if not self._local_files_only:
            return f"hf-hub:{self._model_id}"
        hub = importlib.import_module("huggingface_hub")
        return f"local-dir:{hub.snapshot_download(self._model_id, local_files_only=True)}"

    def _release_cuda_cache(self) -> None:
        if _detect_cuda_available(self._torch, self._device_index):
            gc.collect()
            self._torch.cuda.synchronize(self._device_index)
            self._torch.cuda.empty_cache()

    @contextmanager
    def _use_model(self, device: DeviceUsed) -> Iterator[tuple[Any, Any]]:
        """Hold the device lock, lazily load the model on ``device``, and yield ``(model, dev)``."""
        if device == "gpu":
            if not self._supports_gpu:
                raise ProtocolError(
                    "gpu_unavailable",
                    "Active layout backend does not support GPU inference.",
                )
            cuda_device = self._torch.device(f"cuda:{self._device_index}")
            with self._gpu_lock:
                if self._gpu_model is None:
                    dtype = _resolve_dtype(self._torch, self._gpu_dtype_name)
                    self._cuda_touched = True
                    try:
                        self._gpu_model = self._instantiate_model(cuda_device, dtype)
                    except BaseException:
                        self._gpu_model = None
                        self._gpu_resident = False
                        self._release_cuda_cache()
                        raise
                self._gpu_resident = True
                yield self._gpu_model, cuda_device
            return

        cpu_device = self._torch.device("cpu")
        with self._cpu_lock:
            if self._cpu_model is None:
                dtype = _resolve_dtype(self._torch, self._cpu_dtype_name)
                self._cpu_model = self._instantiate_model(cpu_device, dtype)
            yield self._cpu_model, cpu_device

    def unload_gpu(self) -> None:
        """Drop CUDA weights and reclaim allocator memory without touching CPU fallback."""
        with self._gpu_lock:
            should_clear = self._gpu_model is not None or self._gpu_resident or self._cuda_touched
            self._gpu_model = None
            self._gpu_resident = False
            if should_clear:
                if self._family == "dinov3_vit":
                    _clear_dinov3_vit_cuda_caches()
                self._release_cuda_cache()
                self._cuda_touched = False

    def unload_cpu(self) -> None:
        """Release the host-RAM CPU model copy."""
        with self._cpu_lock:
            self._cpu_model = None
            gc.collect()

    def _pin_inputs_if_gpu_resident(self, raw_inputs: dict[str, Any]) -> dict[str, Any]:
        """Pin CPU tensors only when CUDA is already resident (never initializes CUDA on CPU)."""
        if not self._gpu_resident:
            return raw_inputs
        pinned: dict[str, Any] = {}
        for key, value in raw_inputs.items():
            pin_fn = getattr(value, "pin_memory", None)
            if callable(pin_fn) and getattr(getattr(value, "device", None), "type", None) == "cpu":
                try:
                    pinned[key] = pin_fn()
                except Exception:
                    pinned[key] = value
            else:
                pinned[key] = value
        return pinned

    def _move_inputs(self, inputs: Mapping[str, Any], target_device: Any) -> dict[str, Any]:
        is_cuda = getattr(target_device, "type", None) == "cuda"
        moved: dict[str, Any] = {}
        for key, value in inputs.items():
            if hasattr(value, "to"):
                if is_cuda and getattr(value, "is_pinned", None) and value.is_pinned():
                    moved[key] = value.to(target_device, non_blocking=True)
                else:
                    moved[key] = value.to(target_device)
            else:
                moved[key] = value
        return moved

    def _pool_last_token(self, hidden: Any, attention_mask: Any) -> Any:
        flipped = attention_mask.flip(dims=[1])
        last_one_from_end = flipped.argmax(dim=1)
        col = attention_mask.shape[1] - last_one_from_end - 1
        row = self._torch.arange(hidden.shape[0], device=hidden.device)
        return hidden[row, col]

    def _prepare_pixel_images(
        self, processor: Any, images: Sequence[Image.Image]
    ) -> dict[str, Any]:
        with self._proc_lock:
            raw: dict[str, Any] = processor(images=list(images), return_tensors="pt")
        return raw

    def _prepare_siglip_texts(self, processor: Any, texts: Sequence[str]) -> dict[str, Any]:
        # SigLIP2 checkpoints were trained on lowercased text padded to 64 tokens.
        normalized_texts = [t.strip().lower() for t in texts]
        with self._proc_lock:
            raw: dict[str, Any] = processor(
                text=normalized_texts,
                padding="max_length",
                max_length=SIGLIP_MAX_TEXT_LENGTH,
                truncation=True,
                return_tensors="pt",
            )
        return raw

    def _prepare_qwen3_vl_inputs(
        self,
        processor: Any,
        *,
        images: Sequence[Image.Image] | None = None,
        texts: Sequence[str] | None = None,
        already_resized: bool = False,
        text_instruction: str = QWEN3_VL_DEFAULT_INSTRUCTION,
    ) -> dict[str, Any]:
        conversations: list[list[dict[str, Any]]] = []
        resized_images: list[Image.Image] | None = None
        if images is not None:
            resized_images = (
                list(images) if already_resized else [smart_resize_qwen3_vl(img) for img in images]
            )
            for _ in resized_images:
                conversations.append(
                    [
                        {
                            "role": "system",
                            "content": [{"type": "text", "text": QWEN3_VL_DEFAULT_INSTRUCTION}],
                        },
                        {"role": "user", "content": [{"type": "image"}]},
                    ]
                )
        elif texts is not None:
            for text in texts:
                conversations.append(
                    [
                        {
                            "role": "system",
                            "content": [{"type": "text", "text": text_instruction}],
                        },
                        {"role": "user", "content": [{"type": "text", "text": text}]},
                    ]
                )
        else:
            return {}

        with self._proc_lock:
            prompts = processor.apply_chat_template(
                conversations,
                add_generation_prompt=True,
                tokenize=False,
            )
            proc_kwargs: dict[str, Any] = {
                "text": prompts,
                "padding": True,
                "return_tensors": "pt",
            }
            if resized_images is not None:
                proc_kwargs["images"] = resized_images
            else:
                proc_kwargs["truncation"] = True
                proc_kwargs["max_length"] = 2048
            raw: dict[str, Any] = processor(**proc_kwargs)
        return raw

    def _forward_siglip_image_inputs(
        self,
        model: Any,
        raw_inputs: Mapping[str, Any],
        *,
        target_device: Any,
    ) -> np.ndarray:
        inputs = self._move_inputs(raw_inputs, target_device)
        with self._torch.inference_mode():
            feats = _extract_feature_tensor(
                model.get_image_features(pixel_values=inputs["pixel_values"])
            )
            arr = feats.detach().to(device="cpu", dtype=self._torch.float32).numpy()
        return _l2_normalize_rows(arr)

    def _forward_vision_only_inputs(
        self,
        model: Any,
        raw_inputs: Mapping[str, Any],
        *,
        target_device: Any,
    ) -> np.ndarray:
        on_gpu = str(target_device).startswith("cuda")
        dtype = _resolve_dtype(
            self._torch, self._gpu_dtype_name if on_gpu else self._cpu_dtype_name
        )
        pixels = self._move_inputs(raw_inputs, target_device)["pixel_values"].to(dtype=dtype)
        with self._torch.inference_mode():
            if self._family == "wd_tagger":
                feats = model.forward_head(model.forward_features(pixels), pre_logits=True)
                return _l2_normalize_rows(self._to_numpy(feats))
            if self._family == "dinov3_convnext":
                # DINOv3ConvNextModel.pooler_output is LayerNorm(GlobalAvgPool(last_stage)).
                out = model(pixel_values=pixels)
                pooled = getattr(out, "pooler_output", None)
                if pooled is None:
                    pooled = out.last_hidden_state[:, 0, :]
                return _l2_normalize_rows(self._to_numpy(pooled))
            # DINOv2 and DINOv3 ViT: pool in float32 because a bfloat16 mean over hundreds of
            # patches loses precision.
            hidden = model(pixel_values=pixels).last_hidden_state.to(dtype=self._torch.float32)
            first_patch = 1 + int(getattr(model.config, "num_register_tokens", 0))
            cls = _l2_normalize_rows(self._to_numpy(hidden[:, 0, :]))
            patches = _l2_normalize_rows(self._to_numpy(hidden[:, first_patch:, :].mean(dim=1)))
        # Two unit halves, so normalizing weights CLS and patches equally (sqrt(0.5) each).
        return _l2_normalize_rows(np.concatenate([cls, patches], axis=1))

    def _to_numpy(self, tensor: Any) -> np.ndarray:
        arr: np.ndarray = tensor.detach().to(device="cpu", dtype=self._torch.float32).numpy()
        return arr

    def _encode_siglip_images(
        self,
        model: Any,
        processor: Any,
        images: Sequence[Image.Image],
        *,
        target_device: Any,
    ) -> np.ndarray:
        raw_inputs = self._prepare_pixel_images(processor, images)
        return self._forward_siglip_image_inputs(model, raw_inputs, target_device=target_device)

    def _encode_siglip_texts(
        self,
        model: Any,
        processor: Any,
        texts: Sequence[str],
        *,
        target_device: Any,
    ) -> np.ndarray:
        raw_inputs = self._prepare_siglip_texts(processor, texts)
        inputs = self._move_inputs(raw_inputs, target_device)
        text_kwargs: dict[str, Any] = {"input_ids": inputs["input_ids"]}
        if "attention_mask" in inputs:
            text_kwargs["attention_mask"] = inputs["attention_mask"]
        with self._torch.inference_mode():
            feats = _extract_feature_tensor(model.get_text_features(**text_kwargs))
            arr = feats.detach().to(device="cpu", dtype=self._torch.float32).numpy()
        return _l2_normalize_rows(arr)

    def _forward_qwen3_vl_inputs(
        self,
        model: Any,
        raw_inputs: Mapping[str, Any],
        *,
        target_device: Any,
    ) -> np.ndarray:
        if not raw_inputs:
            return np.zeros((0, self._dim), dtype=np.float32)
        inputs = self._move_inputs(raw_inputs, target_device)
        with self._torch.inference_mode():
            outputs = model(**inputs)
            feats = self._pool_last_token(outputs.last_hidden_state, inputs["attention_mask"])
            arr = feats.detach().to(device="cpu", dtype=self._torch.float32).numpy()
        return _l2_normalize_rows(arr)

    def _encode_qwen3_vl_batch(
        self,
        model: Any,
        processor: Any,
        *,
        images: Sequence[Image.Image] | None = None,
        texts: Sequence[str] | None = None,
        text_instruction: str = QWEN3_VL_DEFAULT_INSTRUCTION,
        target_device: Any,
    ) -> np.ndarray:
        raw_inputs = self._prepare_qwen3_vl_inputs(
            processor, images=images, texts=texts, text_instruction=text_instruction
        )
        return self._forward_qwen3_vl_inputs(model, raw_inputs, target_device=target_device)

    def _validate_pool_and_device(self, pool: PoolMode, device: DeviceUsed) -> None:
        self._validate_pool(pool)
        if device == "gpu" and not self._supports_gpu:
            raise ProtocolError(
                "gpu_unavailable",
                "Active layout backend does not support GPU inference.",
            )

    def _require_text_support(self) -> None:
        if not self.supports_text:
            raise ProtocolError(
                "unsupported_modality",
                f"Layout backend {self._model_id!r} is vision-only and cannot embed text.",
            )

    def decode_image_rgb(self, raw_bytes: bytes) -> Image.Image:
        """Decode image bytes into an EXIF-oriented RGB image, flattening transparency."""
        recipe = self._vision_preprocess
        return decode_upright_rgb(raw_bytes, recipe.fill if recipe is not None else NEUTRAL_FILL)

    def _decode_image_for_model(self, raw_bytes: bytes) -> Image.Image:
        img = self.decode_image_rgb(raw_bytes)
        if self._family == "qwen3_vl":
            return smart_resize_qwen3_vl(img)
        recipe = self._vision_preprocess
        if recipe is not None:
            return pad_square_resize(img, recipe.size, recipe.fill)
        return img

    def _decode_images_batch(
        self,
        items: Sequence[tuple[str, bytes]],
    ) -> tuple[list[tuple[str, Image.Image]], dict[str, str]]:
        decoded: list[tuple[str, Image.Image]] = []
        errors: dict[str, str] = {}
        if len(items) <= 1:
            for key, raw_bytes in items:
                try:
                    decoded.append((key, self._decode_image_for_model(raw_bytes)))
                except Exception as exc:
                    errors[key] = str(exc)
            return decoded, errors

        pool = _get_decode_pool()
        futs = [
            (key, pool.submit(self._decode_image_for_model, raw_bytes)) for key, raw_bytes in items
        ]
        for key, fut in futs:
            try:
                decoded.append((key, fut.result()))
            except Exception as exc:
                errors[key] = str(exc)
        return decoded, errors

    def _prepare_image_chunk(
        self,
        processor: Any,
        imgs: Sequence[Image.Image],
        *,
        already_resized: bool = False,
    ) -> dict[str, Any]:
        if self._family == "qwen3_vl":
            return self._prepare_qwen3_vl_inputs(
                processor,
                images=imgs,
                already_resized=already_resized,
            )
        return self._prepare_pixel_images(processor, imgs)

    def _forward_prepared_image_chunk(
        self,
        model: Any,
        raw_inputs: Mapping[str, Any],
        *,
        target_device: Any,
    ) -> np.ndarray:
        if self._family == "qwen3_vl":
            return self._forward_qwen3_vl_inputs(model, raw_inputs, target_device=target_device)
        if self._family in VISION_ONLY_PREPROCESS:
            return self._forward_vision_only_inputs(model, raw_inputs, target_device=target_device)
        return self._forward_siglip_image_inputs(model, raw_inputs, target_device=target_device)

    def prepare_image_bytes(
        self,
        items: Sequence[tuple[str, bytes]],
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "cpu",
    ) -> PreparedImageBatch:
        """Decode and run the CPU processor without acquiring the GPU model lock."""
        self._validate_pool_and_device(pool, device)
        if not items:
            return PreparedImageBatch(pool=pool, chunks=(), errors={})

        decoded, errors = self._decode_images_batch(items)
        if not decoded:
            return PreparedImageBatch(pool=pool, chunks=(), errors=errors)

        processor = self._get_processor()
        prepared_chunks: list[tuple[tuple[str, ...], dict[str, Any]]] = []
        for chunk in batched(decoded, self._batch_size):
            keys = tuple(k for k, _ in chunk)
            imgs = [im for _, im in chunk]
            raw_inputs = self._prepare_image_chunk(
                processor,
                imgs,
                already_resized=(self._family == "qwen3_vl"),
            )
            prepared_chunks.append((keys, raw_inputs))
        return PreparedImageBatch(pool=pool, chunks=tuple(prepared_chunks), errors=errors)

    def encode_prepared_images(
        self,
        prepared: PreparedImageBatch,
        *,
        device: DeviceUsed = "cpu",
    ) -> tuple[dict[str, np.ndarray], dict[str, str]]:
        """Run device forward passes on a :class:`PreparedImageBatch`."""
        self._validate_pool_and_device(prepared.pool, device)
        errors = dict(prepared.errors)
        if not prepared.chunks:
            return {}, errors

        vectors: dict[str, np.ndarray] = {}
        with self._use_model(device) as (model, target_device):
            for keys, raw_inputs in prepared.chunks:
                mat = self._forward_prepared_image_chunk(
                    model,
                    raw_inputs,
                    target_device=target_device,
                )
                for key, row in zip(keys, mat, strict=True):
                    vectors[key] = np.asarray(row, dtype=np.float32)
        return vectors, errors

    def encode_image_bytes(
        self,
        items: Sequence[tuple[str, bytes]],
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "cpu",
    ) -> tuple[dict[str, np.ndarray], dict[str, str]]:
        """Decode and embed image bytes on ``device`` with per-item error isolation."""
        self._validate_pool_and_device(pool, device)
        if not items:
            return {}, {}

        if len(items) <= self._batch_size:
            prepared = self.prepare_image_bytes(items, pool=pool, device=device)
            return self.encode_prepared_images(prepared, device=device)

        raw_chunks = list(batched(items, self._batch_size))
        prep_pool = _get_prepare_pool()
        vectors: dict[str, np.ndarray] = {}
        errors: dict[str, str] = {}
        current = self.prepare_image_bytes(raw_chunks[0], pool=pool, device=device)
        next_fut: Future[PreparedImageBatch] | None = None
        model_ctx: tuple[Any, Any] | None = None

        with ExitStack() as stack:
            try:
                for idx in range(len(raw_chunks)):
                    if idx + 1 < len(raw_chunks):
                        next_fut = prep_pool.submit(
                            self.prepare_image_bytes,
                            raw_chunks[idx + 1],
                            pool=pool,
                            device=device,
                        )
                    else:
                        next_fut = None

                    errors.update(current.errors)
                    if current.chunks:
                        if model_ctx is None:
                            model_ctx = stack.enter_context(self._use_model(device))
                        model, target_device = model_ctx
                        for keys, raw_inputs in current.chunks:
                            mat = self._forward_prepared_image_chunk(
                                model,
                                raw_inputs,
                                target_device=target_device,
                            )
                            for key, row in zip(keys, mat, strict=True):
                                vectors[key] = np.asarray(row, dtype=np.float32)

                    if next_fut is not None:
                        current = next_fut.result()
                        next_fut = None
            finally:
                if next_fut is not None:
                    next_fut.cancel()
                    with suppress(BaseException):
                        next_fut.result()

        return vectors, errors

    def encode_texts(
        self,
        texts: Sequence[str],
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "cpu",
        instruction: str | None = None,
    ) -> np.ndarray:
        """Embed text strings into the same normalized layout vector space.

        Args:
            texts: Texts to embed, as queries unless ``instruction`` says otherwise.
            pool: Pooling mode; only ``"mean"`` is supported.
            device: Device to run on.
            instruction: Qwen3-VL system instruction, ``None`` for the image-retrieval query
                default. Pass :data:`QWEN3_VL_DEFAULT_INSTRUCTION` for text that is stored
                next to images. SigLIP has no instruction and ignores it.

        Raises:
            ProtocolError: ``unsupported_modality`` if the model is vision-only.
        """
        self._require_text_support()
        self._validate_pool_and_device(pool, device)
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)

        processor = self._get_processor()
        batches: list[np.ndarray] = []
        with self._use_model(device) as (model, target_device):
            for chunk in batched(texts, self._batch_size):
                if self._family == "qwen3_vl":
                    mat = self._encode_qwen3_vl_batch(
                        model,
                        processor,
                        texts=chunk,
                        text_instruction=normalize_qwen3_vl_query_instruction(instruction),
                        target_device=target_device,
                    )
                else:
                    mat = self._encode_siglip_texts(
                        model,
                        processor,
                        chunk,
                        target_device=target_device,
                    )
                batches.append(mat)
        return np.concatenate(batches, axis=0).astype(np.float32, copy=False)

    @property
    def supports_native_video(self) -> bool:
        """Whether :meth:`encode_video_frames` embeds a frame sequence as one video input."""
        return self._family == "qwen3_vl"

    def prepare_video_frames(
        self,
        frames: Sequence[Image.Image],
        *,
        duration_sec: float,
    ) -> dict[str, Any]:
        """Run CPU processor preparation for one Qwen3-VL video segment without GPU lock."""
        if not self.supports_native_video:
            raise ProtocolError(
                "unsupported_modality",
                f"Layout backend {self._model_id!r} has no native video input.",
            )
        if not frames:
            raise ValueError("encode_video_frames needs at least one frame")
        processor = self._get_processor()
        rgb = [f if f.mode == "RGB" else f.convert("RGB") for f in frames]
        if len(rgb) == 1:
            # The processor groups frames in temporal pairs and rejects a lone frame.
            rgb = rgb * 2
        size = rgb[0].size
        array = np.stack([np.asarray(f if f.size == size else f.resize(size)) for f in rgb])
        n = len(rgb)
        metadata = {
            "fps": n / max(duration_sec, 1e-3),
            "total_num_frames": n,
            "duration": duration_sec,
            "frames_indices": list(range(n)),
        }
        conversation = [
            {"role": "system", "content": [{"type": "text", "text": QWEN3_VL_DEFAULT_INSTRUCTION}]},
            {"role": "user", "content": [{"type": "video"}]},
        ]
        with self._proc_lock:
            prompt = processor.apply_chat_template(
                [conversation], add_generation_prompt=True, tokenize=False
            )
            raw: dict[str, Any] = processor(
                text=prompt,
                videos=[array],
                video_metadata=[metadata],
                do_sample_frames=False,
                padding=True,
                return_tensors="pt",
            )
        return raw

    def encode_prepared_video_frames(
        self,
        prepared: Mapping[str, Any],
        *,
        device: DeviceUsed = "cpu",
    ) -> np.ndarray:
        """Run the device forward pass on pre-prepared Qwen3-VL video tensors."""
        self._validate_pool_and_device("mean", device)
        if not self.supports_native_video:
            raise ProtocolError(
                "unsupported_modality",
                f"Layout backend {self._model_id!r} has no native video input.",
            )
        with self._use_model(device) as (model, target_device):
            out = self._forward_qwen3_vl_inputs(model, prepared, target_device=target_device)
        vec: np.ndarray = out[0]
        return vec

    def encode_video_frames(
        self,
        frames: Sequence[Image.Image],
        *,
        duration_sec: float,
        device: DeviceUsed = "cpu",
    ) -> np.ndarray:
        """Embed pre-sampled, evenly spaced frames as one Qwen3-VL video input.

        Every frame is kept (``do_sample_frames=False``) and the real timing goes into the
        video metadata, so the prompt carries correct timestamps; without it the processor
        assumes 24 fps and drops frames.
        """
        self._validate_pool_and_device("mean", device)
        raw = self.prepare_video_frames(frames, duration_sec=duration_sec)
        return self.encode_prepared_video_frames(raw, device=device)

    def score_texts_against_vectors(
        self,
        vectors_by_path: Mapping[str, np.ndarray],
        texts: Sequence[str],
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "cpu",
    ) -> tuple[str, dict[str, list[float]]]:
        """Score precomputed layout vectors against text queries using normalized cosine."""
        self._require_text_support()
        self._validate_pool_and_device(pool, device)
        if not vectors_by_path:
            return "cosine", {}
        if not texts:
            return "cosine", {path: [] for path in vectors_by_path}
        text_vecs = self.encode_texts(texts, pool=pool, device=device)
        scores: dict[str, list[float]] = {}
        for path, img_vec in vectors_by_path.items():
            dots = text_vecs @ img_vec.astype(np.float32, copy=False)
            normed = np.clip((dots + 1.0) * 0.5, 0.0, 1.0)
            scores[path] = [round(float(x), 6) for x in normed.tolist()]
        return "cosine", scores
