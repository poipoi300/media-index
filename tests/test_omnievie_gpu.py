"""Real-weight RTX 5090 checks for the batched OmniEVIE-4B adapter (``media-index#2``).

Opt in with ``MEDIA_INDEX_GPU_TESTS=1`` from an environment that has CUDA, ``omnievie``,
``flash-attn`` and the cached ``tencent/OmniEVIE-4B`` weights, for example::

    MEDIA_INDEX_GPU_TESTS=1 HF_HUB_OFFLINE=1 PYTHONPATH=src \\
        ~/.cache/media-index/venvs/gpu-eval/bin/python -m pytest tests/test_omnievie_gpu.py

The padding checks run the backbone in fp32 with SDPA so bf16 rounding cannot hide (or fake)
a difference; the retrieval check runs the production bf16 + flash-attn path.
"""

from __future__ import annotations

import gc
import importlib.metadata as md
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

if os.environ.get("MEDIA_INDEX_GPU_TESTS") != "1":
    pytest.skip("set MEDIA_INDEX_GPU_TESTS=1 to run real-weight GPU tests", allow_module_level=True)

# flash-linear-attention on Triton < 3.7.1 is unsupported on SM 12.0; force the torch Gated
# DeltaNet path before transformers resolves its kernels (production uses the same path).
sys.modules.setdefault("fla", None)  # type: ignore[arg-type]

torch = pytest.importorskip("torch")
omnievie = pytest.importorskip("omnievie")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
from evals.omnievie_localization_eval import (  # noqa: E402
    DENMARK_QUERY,
    FDA_EXPECTED_GRID,
    FDA_OFFICIAL_BOX,
    FDA_QUICKSTART_QUERY,
    box_center_in,
    check_box_tolerance,
    sha256_file,
)
from image_layout_eval import (  # type: ignore[import-not-found]  # noqa: E402
    IMAGENETTE_SYNSET_METADATA,
)
from packaging.version import Version  # noqa: E402
from PIL import Image  # noqa: E402

from media_index.multimodal_backends import check_rtx5090_runtime  # noqa: E402
from media_index.multivector import (  # noqa: E402
    ThreeStageMultiVectorIndex,
    gated_noise_floor_maxsim,
    record_from_unit_vectors,
)
from media_index.omnievie_backend import OmniEVIE4BBackend  # noqa: E402

if not torch.cuda.is_available():
    pytest.skip("CUDA unavailable", allow_module_level=True)

MODEL_ID = "tencent/OmniEVIE-4B"
IMAGENETTE = Path.home() / ".cache" / "media-index" / "evals" / "imagenette2-320" / "val"
DEMO_DIR = Path(
    os.environ.get(
        "MEDIA_INDEX_OMNIEVIE_DEMO_DIR",
        str(Path.home() / ".cache" / "media-index" / "evals" / "public" / "omnievie-demo"),
    )
)
FDA_DEMO_PNG = DEMO_DIR / "fda_slide.png"
FDA_DEMO_SHA256 = "138a7a3e6d997e5352eb21716b14e30e83a1b0be28e64e876585eb808b5fd6cf"
DENMARK_DEMO_PNG = (
    Path.home()
    / ".cache"
    / "media-index"
    / "evals"
    / "public-bakeoff-v1"
    / "page"
    / "vidore_v3_hr-414.png"
)
DENMARK_DEMO_SHA256 = "e550732216cee714c9f875e25224d7157ec54ef51e2e4ae28896f60d104240d1"

TEXTS = [
    "Two television hosts discuss the news while sitting on a red couch.",
    "A dog plays with a ball in a park.",
    "The 2018 roadmap proposed modernizing clinical trials, not eliminating them. " * 5,
    "x",
    "Recette : faire revenir les oignons dans le beurre, ajouter la crème et mijoter.",
    "Quarterly revenue grew five percent while operating costs stayed flat.",
]


def _backend_with(model: Any, *, max_batch_size: int) -> OmniEVIE4BBackend:
    backend = OmniEVIE4BBackend(model_id=MODEL_ID, max_batch_size=max_batch_size)
    backend._model = model
    backend._gate = omnievie.QueryGate.from_pretrained(MODEL_ID)
    backend._device_loaded = "gpu"
    return backend


@pytest.fixture(scope="module")
def fp32_model() -> Iterator[Any]:
    from omnievie.backbone import OmniEVIEBackbone  # type: ignore[import-not-found]
    from omnievie.processing import OmniEVIEProcessor  # type: ignore[import-not-found]
    from transformers.models.qwen3_5 import Qwen3_5Config  # type: ignore[import-not-found]

    config = Qwen3_5Config.from_pretrained(MODEL_ID)
    backbone = OmniEVIEBackbone.from_pretrained(
        MODEL_ID, config=config, dtype=torch.float32, attn_implementation="sdpa"
    ).eval()
    backbone.enable_bidirectional_attention()
    backbone.set_head_dim(64)
    backbone.cuda()
    model = omnievie.OmniEVIE(backbone, OmniEVIEProcessor(MODEL_ID), "cuda")
    yield model
    del model, backbone
    gc.collect()
    torch.cuda.empty_cache()


def test_rtx5090_runtime_stack() -> None:
    info = check_rtx5090_runtime()
    assert info["cuda_available"], info
    assert info["compute_capability"] == "12.0", info
    assert info["flash_attn_installed"] and info["sentence_transformers_installed"], info
    assert Version(md.version("flash-attn")) >= Version("2.7.0")
    assert Version(md.version("transformers")) >= Version("5.13.1")
    assert Version(md.version("sentence-transformers")) >= Version("6.3.0")
    # flash-attn kernels really execute on this GPU (not just import).
    from flash_attn import flash_attn_func  # type: ignore[import-not-found]

    q = torch.randn(1, 64, 4, 64, device="cuda", dtype=torch.bfloat16)
    out = flash_attn_func(q, q, q, causal=False)
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), q.transpose(1, 2), q.transpose(1, 2)
    ).transpose(1, 2)
    assert float((out - ref).abs().max()) < 2e-2


def test_right_padded_text_batches_match_batch_size_one_fp32(fp32_model: Any) -> None:
    bs1 = _backend_with(fp32_model, max_batch_size=1).text_token_vectors(TEXTS)
    batched = _backend_with(fp32_model, max_batch_size=8).text_token_vectors(TEXTS)
    worst = max(float(np.abs(a - b).max()) for a, b in zip(bs1, batched, strict=True))
    assert worst < 1e-4, worst


def test_padding_check_detects_leaking_pads_fp32(fp32_model: Any) -> None:
    """Negative control: with the attention mask dropped, pads reach the bidirectional
    full-attention layers and the same comparison must fail by orders of magnitude."""
    from omnievie import prompts  # type: ignore[import-not-found]

    suffix = prompts.AUG_TOKEN * prompts.AUG_COUNT
    full = [t + suffix for t in TEXTS]
    proc = fp32_model.processor
    proc.tokenizer.padding_side = "right"
    enc = proc.processor(text=full, padding="longest", return_tensors="pt")
    mask = enc["attention_mask"].bool()
    leaky = fp32_model._run({**enc, "attention_mask": torch.ones_like(enc["attention_mask"])})
    bs1 = _backend_with(fp32_model, max_batch_size=1).text_token_vectors(TEXTS)
    padded_rows = [i for i in range(len(full)) if not bool(mask[i].all())]
    assert padded_rows
    worst = max(float(np.abs(leaky[i][mask[i]].numpy() - bs1[i]).max()) for i in padded_rows)
    assert worst > 1e-2, worst


def test_same_geometry_image_buckets_fp32(fp32_model: Any) -> None:
    """Same-size images need no padding; what remains is GEMM-shape rounding noise that the
    deep stack amplifies (measured ~1e-3 max abs in fp32), not a padding leak."""
    rng = np.random.default_rng(0)
    images = [Image.fromarray((rng.random((448, 640, 3)) * 255).astype("uint8")) for _ in range(3)]
    bs1 = [
        _backend_with(fp32_model, max_batch_size=1)._image_token_batches([im], device="gpu")[0][0]
        for im in images
    ]
    batched = _backend_with(fp32_model, max_batch_size=8)._image_token_batches(images, device="gpu")
    for ref, (got, _) in zip(bs1, batched, strict=True):
        assert float((ref - got).abs().max()) < 5e-3
        cos = torch.nn.functional.cosine_similarity(ref, got, dim=-1)
        assert float(cos.min()) > 0.9999


@pytest.mark.skipif(not IMAGENETTE.is_dir(), reason="imagenette2-320 not cached")
def test_bf16_batched_records_rank_like_batch_size_one() -> None:
    """Production bf16 path: batched records must give the same retrieval results."""
    classes = sorted(d for d in IMAGENETTE.iterdir() if d.is_dir())
    paths = [p for d in classes for p in sorted(d.glob("*.JPEG"))[:3]]
    images = [Image.open(p).convert("RGB") for p in paths]
    queries = [IMAGENETTE_SYNSET_METADATA[d.name][1] for d in classes]
    batched = OmniEVIE4BBackend(model_id=MODEL_ID, max_batch_size=8)
    try:
        model = batched._ensure_loaded("gpu")
        bs1 = _backend_with(model, max_batch_size=1)
        recs_b = batched.encode_images_multi_vector(images)
        recs_1 = bs1.encode_images_multi_vector(images)
        text_b = batched.encode_texts_multi_vector(TEXTS)
        text_1 = bs1.encode_texts_multi_vector(TEXTS)
        encoded = [batched.encode_query_with_weights(q) for q in [*queries, *TEXTS]]
    finally:
        batched.unload_gpu()
    for recs_x, recs_y in ((recs_b, recs_1), (text_b, text_1)):
        for q in encoded:
            sx = [
                gated_noise_floor_maxsim(q.vectors, q.weights, r.dequantized_centroids())
                for r in recs_x
            ]
            sy = [
                gated_noise_floor_maxsim(q.vectors, q.weights, r.dequantized_centroids())
                for r in recs_y
            ]
            assert int(np.argmax(sx)) == int(np.argmax(sy))
            assert float(np.max(np.abs(np.subtract(sx, sy)))) < 0.02


def test_gated_index_ranks_like_official_three_stage_index() -> None:
    from omnievie.index import ThreeStageIndex  # type: ignore[import-not-found]

    rng = np.random.default_rng(7)
    official = ThreeStageIndex()
    ours = ThreeStageMultiVectorIndex()
    for i in range(300):
        vecs = rng.standard_normal((int(rng.integers(4, 128)), 64)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        official.add(f"doc-{i}", torch.from_numpy(vecs), "image")
        ours.add(f"doc-{i}", record_from_unit_vectors(vecs))
    for _ in range(10):
        q = rng.standard_normal((12, 64)).astype(np.float32)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        w = rng.uniform(0.2, 1.8, 12).astype(np.float32)
        ref = official.search(
            torch.from_numpy(q), weights=torch.from_numpy(w), topk=10, n1=300, n2=300
        )
        got = ours.search(q, top_k=10, shortlist_k=300, rerank_k=300, query_weights=w)
        assert [d for d, _ in got] == [d for d, _ in ref]


@pytest.fixture(scope="module")
def bf16_localization_model() -> Iterator[tuple[Any, Any]]:
    """Shared bf16 OmniEVIE + QueryGate for localization checks; swap processor per token cap."""
    model: Any = None
    gate: Any = None
    try:
        model = omnievie.OmniEVIE.from_pretrained(
            MODEL_ID, head_dim=64, max_image_tokens=1024, device="cuda"
        )
        gate = omnievie.QueryGate.from_pretrained(MODEL_ID)
        yield model, gate
    finally:
        model = None
        gate = None
        gc.collect()
        torch.cuda.empty_cache()


def _localize_with_cap(
    model_and_gate: tuple[Any, Any],
    image_path: Path,
    query_text: str,
    *,
    max_image_tokens: int,
) -> Any:
    """Run official ``OmniEVIE.localize_image`` with a fresh processor for ``max_image_tokens``."""
    model, gate = model_and_gate
    model.processor = omnievie.processing.OmniEVIEProcessor(
        MODEL_ID, max_image_tokens=max_image_tokens
    )
    encoded = model.encode_query(text=query_text, target="image")
    weights = gate.weights(encoded.vectors, encoded.vision_mask, encoded.aug_mask, encoded.has_text)
    with Image.open(image_path) as raw:
        return model.localize_image(
            encoded, raw.convert("RGB"), weights=weights, max_area_ratio=0.05
        )


@pytest.mark.skipif(
    not FDA_DEMO_PNG.is_file(),
    reason=(
        "FDA demo slide not cached; fetch with "
        "`python evals/omnievie_localization_eval.py --fetch-demo`"
    ),
)
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "Pinned omnievie 1.0.0 on vidore_v3_pharmaceuticals corpus_id=2206 at "
        "max_image_tokens=1024 reproduces grid (23, 42) and exact target line rows [3, 5), "
        "but returns Road/map (0.4048, 0.1304, 0.5, 0.2174) (IoU 0.133 < 0.60, "
        "max_abs_diff 0.262 > 0.05) instead of README's (0.1429, 0.1304, 0.4524, 0.2174); "
        "see evals/results/omnievie_localization_v1.md."
    ),
)
def test_fda_demo_reproduces_readme_quickstart_box_within_tolerance(
    bf16_localization_model: tuple[Any, Any],
) -> None:
    """Pre-registered exact-box tolerance check against OmniEVIE README Quick Start."""
    if sha256_file(FDA_DEMO_PNG) != FDA_DEMO_SHA256:
        raise RuntimeError(f"FDA demo SHA-256 mismatch for {FDA_DEMO_PNG}")
    loc = _localize_with_cap(
        bf16_localization_model, FDA_DEMO_PNG, FDA_QUICKSTART_QUERY, max_image_tokens=1024
    )
    if loc.grid_hw != FDA_EXPECTED_GRID or loc.top_box is None:
        raise RuntimeError(
            f"unexpected FDA precondition failure: grid={loc.grid_hw}, top_box={loc.top_box}"
        )
    winning_contrib = max((float(h["contribution"]) for h in loc.token_hits), default=0.0)
    heat_sum = float(loc.heat_map.sum())
    if winning_contrib <= 0.0 or heat_sum <= 0.0:
        raise RuntimeError(f"zero localization signal: contrib={winning_contrib}, heat={heat_sum}")
    check = check_box_tolerance(
        loc.top_box,
        FDA_OFFICIAL_BOX,
        grid_hw=loc.grid_hw,
        expected_grid=FDA_EXPECTED_GRID,
        winning_contrib=winning_contrib,
        heat_sum=heat_sum,
    )
    assert check["passed"], check


@pytest.mark.skipif(
    not FDA_DEMO_PNG.is_file(),
    reason=(
        "FDA demo slide not cached; fetch with "
        "`python evals/omnievie_localization_eval.py --fetch-demo`"
    ),
)
def test_fda_demo_localizes_target_line_at_1024_and_drops_to_none_at_4096(
    bf16_localization_model: tuple[Any, Any],
) -> None:
    """Confirm default max_image_tokens=4096 returns None while 1024 hits the exact target line."""
    assert sha256_file(FDA_DEMO_PNG) == FDA_DEMO_SHA256
    loc_4096 = _localize_with_cap(
        bf16_localization_model, FDA_DEMO_PNG, FDA_QUICKSTART_QUERY, max_image_tokens=4096
    )
    assert loc_4096.grid_hw == (47, 83)
    assert loc_4096.top_box is None

    loc_1024 = _localize_with_cap(
        bf16_localization_model, FDA_DEMO_PNG, FDA_QUICKSTART_QUERY, max_image_tokens=1024
    )
    assert loc_1024.grid_hw == FDA_EXPECTED_GRID
    assert loc_1024.top_box is not None
    assert float(loc_1024.heat_map.sum()) > 0.0
    assert max(float(h["contribution"]) for h in loc_1024.token_hits) > 0.0
    # Vertical span matches the exact README rows [3, 5) ("FDA's 2018 Strategic Policy Roadmap").
    assert loc_1024.top_box[1] == pytest.approx(FDA_OFFICIAL_BOX[1], abs=1e-3)
    assert loc_1024.top_box[3] == pytest.approx(FDA_OFFICIAL_BOX[3], abs=1e-3)
    # Center lies inside the annotated title/bullet box (qrel_boxes[1]).
    assert box_center_in(loc_1024.top_box, (0.0251, 0.0307, 0.928, 0.2527))


@pytest.mark.skipif(
    not DENMARK_DEMO_PNG.is_file(),
    reason="cached public-bakeoff-v1 ViDoRe HR page vidore_v3_hr-414.png missing",
)
def test_fig8a_denmark_table_localizes_dk_row_at_1024(
    bf16_localization_model: tuple[Any, Any],
) -> None:
    """Official Fig 8(a) page: at 1024 tokens, top_box lands on Table 42's DK row."""
    assert sha256_file(DENMARK_DEMO_PNG) == DENMARK_DEMO_SHA256
    loc = _localize_with_cap(
        bf16_localization_model, DENMARK_DEMO_PNG, DENMARK_QUERY, max_image_tokens=1024
    )
    assert loc.grid_hw == (38, 26)
    assert loc.top_box is not None
    assert float(loc.heat_map.sum()) > 0.0
    assert max(float(h["contribution"]) for h in loc.token_hits) > 0.0
    # ViDoRe V3 HR query 225 annotated DK-row bounding box (normalized on 1654x2339).
    dk_row_gt = (219 / 1654, 927 / 2339, 1081 / 1654, 997 / 2339)
    assert box_center_in(loc.top_box, dk_row_gt)
