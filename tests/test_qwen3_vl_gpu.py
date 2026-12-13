"""Live RTX 5090 check that production Qwen3-VL-Embedding-2B matches the bakeoff's encoder.

The ``media-index#2`` bakeoff selected Qwen3-VL-Embedding-2B through its sentence-transformers
configuration. Production serves it through ``TransformersLayoutBackend``. These tests embed the
same photos, document pages, texts and one video both ways and require near-identical vectors,
so the measured winner is the wired one. Opt-in: ``MEDIA_INDEX_GPU_TESTS=1`` plus the public
bakeoff dataset at ``~/.cache/media-index/evals/public-bakeoff-v1``.
"""

from __future__ import annotations

import io
import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

if os.environ.get("MEDIA_INDEX_GPU_TESTS") != "1":
    pytest.skip("set MEDIA_INDEX_GPU_TESTS=1 for live GPU tests", allow_module_level=True)

torch = pytest.importorskip("torch")
pytest.importorskip("sentence_transformers")
if not torch.cuda.is_available():
    pytest.skip("CUDA unavailable", allow_module_level=True)

DATASET = Path.home() / ".cache/media-index/evals/public-bakeoff-v1/dataset.json"
if not DATASET.exists():
    pytest.skip(f"public bakeoff dataset missing: {DATASET}", allow_module_level=True)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
from bakeoff_encoders import (  # type: ignore[import-not-found]  # noqa: E402
    SentenceTransformerEncoder,
    load_input,
)

from media_index.backend import DOCUMENT_TEXT_INSTRUCTION  # noqa: E402
from media_index.transformers_backend import TransformersLayoutBackend  # noqa: E402

MODEL_ID = "Qwen/Qwen3-VL-Embedding-2B"
# bf16 on both sides with different attention kernels (flash-attn vs SDPA): agreement is
# expected to be near 1, not bit-exact.
MIN_COSINE = 0.99


def _items(kind: str, n: int) -> list[dict[str, Any]]:
    data = json.loads(DATASET.read_text(encoding="utf-8"))
    return [it for it in data["items"] if it["kind"] == kind][:n]


@pytest.fixture(scope="module")
def encoders() -> Iterator[tuple[Any, TransformersLayoutBackend]]:
    ref = SentenceTransformerEncoder("qwen3-vl-2b", MODEL_ID, frame_metadata=True)
    ref.load()
    prod = TransformersLayoutBackend(MODEL_ID, local_files_only=True)
    yield ref, prod
    prod.unload_gpu()
    ref.unload()


def _png(img: Any) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _assert_close(prod: np.ndarray, ref: np.ndarray) -> None:
    cos = np.sum(prod * ref, axis=1)
    assert cos.min() >= MIN_COSINE, cos


@pytest.mark.parametrize("kind", ["image", "page"])
def test_production_images_match_bakeoff(
    encoders: tuple[Any, TransformersLayoutBackend], kind: str
) -> None:
    ref, prod = encoders
    imgs = [load_input(it) for it in _items(kind, 4)]
    expected = np.stack(ref.encode_chunk(kind, imgs))
    got_map, errors = prod.encode_image_bytes(
        [(str(i), _png(im)) for i, im in enumerate(imgs)], device="gpu"
    )
    assert not errors
    _assert_close(np.stack([got_map[str(i)] for i in range(len(imgs))]), expected)


def test_production_texts_and_queries_match_bakeoff(
    encoders: tuple[Any, TransformersLayoutBackend],
) -> None:
    ref, prod = encoders
    texts = [load_input(it) for it in _items("text", 4)]
    # The reference encoder uses one instruction for everything; production queries default to
    # a retrieval instruction, so pin the shared one to compare the two pipelines.
    got = prod.encode_texts(texts, device="gpu", instruction=DOCUMENT_TEXT_INSTRUCTION)
    _assert_close(got, np.stack(ref.encode_chunk("text", texts)))
    queries = ["a dog running on a beach", "quarterly revenue table", "a man cooking pasta"]
    got = prod.encode_texts(queries, device="gpu", instruction=DOCUMENT_TEXT_INSTRUCTION)
    _assert_close(got, np.stack(ref.encode_queries(queries)))


def test_production_native_video_matches_bakeoff(
    encoders: tuple[Any, TransformersLayoutBackend],
) -> None:
    ref, prod = encoders
    (item,) = _items("video", 1)
    frames, duration, _ = load_input(item)
    expected = np.stack(ref.encode_chunk("video", [(frames, duration, None)]))
    got = prod.encode_video_frames(frames, duration_sec=duration, device="gpu")
    _assert_close(got[None, :], expected)
