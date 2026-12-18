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
import importlib.util
import json
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

if os.environ.get("MEDIA_INDEX_GPU_TESTS") != "1":
    pytest.skip("set MEDIA_INDEX_GPU_TESTS=1 to run real-weight GPU tests", allow_module_level=True)

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
from evals.gdn_kernels import GdnKernel, select_gdn_kernel, verify_gdn_launches  # noqa: E402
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
from media_index.transformers_backend import decode_upright_rgb  # noqa: E402

if not torch.cuda.is_available():
    pytest.skip("CUDA unavailable", allow_module_level=True)

MODEL_ID = os.environ.get("MEDIA_INDEX_OMNIEVIE_MODEL_PATH", "tencent/OmniEVIE-4B")
IMAGENETTE = Path.home() / ".cache" / "media-index" / "evals" / "imagenette2-320" / "val"


def _snapshot_dir() -> str:
    if Path(MODEL_ID).is_dir():
        return MODEL_ID
    from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

    return str(Path(hf_hub_download(MODEL_ID, "config.json", local_files_only=True)).parent)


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


@pytest.fixture(scope="module", autouse=True)
def gdn_kernel(pytestconfig: pytest.Config) -> GdnKernel:
    mode: GdnKernel = pytestconfig.getoption("--gdn-kernel")
    if mode == "torch" and importlib.util.find_spec("omnievie") is None:
        pytest.skip("omnievie is required for the live GPU tests")
    select_gdn_kernel(mode)
    return mode


def _backend_with(model: Any, *, max_batch_size: int) -> OmniEVIE4BBackend:
    from omnievie import QueryGate  # type: ignore[import-not-found]

    backend = OmniEVIE4BBackend(model_id=MODEL_ID, max_batch_size=max_batch_size)
    backend._model = model
    backend._gate = QueryGate.from_pretrained(MODEL_ID)
    backend._device_loaded = "gpu"
    return backend


@pytest.fixture(scope="class")
def fp32_model() -> Iterator[Any]:
    from omnievie import OmniEVIE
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
    model = OmniEVIE(backbone, OmniEVIEProcessor(MODEL_ID), "cuda")
    yield model
    # Move off CUDA before gc/empty_cache: pytest keeps yielded values in FixtureDef.cached_result
    # until teardown returns, so deleting locals alone leaves GPU blocks allocated.
    backbone.to("cpu")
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


class TestOmniEVIEFp32Batching:
    """Group fp32 tests so the ~17 GiB fp32_model fixture tears down before bf16/VRAM checks."""

    def test_right_padded_text_batches_match_batch_size_one_fp32(self, fp32_model: Any) -> None:
        bs1 = _backend_with(fp32_model, max_batch_size=1).text_token_vectors(TEXTS)
        batched = _backend_with(fp32_model, max_batch_size=8).text_token_vectors(TEXTS)
        worst = max(float(np.abs(a - b).max()) for a, b in zip(bs1, batched, strict=True))
        assert worst < 1e-4, worst

    def test_padding_check_detects_leaking_pads_fp32(self, fp32_model: Any) -> None:
        """Negative control: with the attention mask dropped, pads reach the bidirectional
        full-attention layers and the same comparison must fail by orders of magnitude."""
        from omnievie import prompts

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

    def test_same_geometry_image_buckets_fp32(self, fp32_model: Any) -> None:
        """Same-size images need no padding; what remains is GEMM-shape rounding noise that the
        deep stack amplifies (measured ~1e-3 max abs in fp32), not a padding leak."""
        rng = np.random.default_rng(0)
        images = [
            Image.fromarray((rng.random((448, 640, 3)) * 255).astype("uint8")) for _ in range(3)
        ]
        bs1 = [
            _backend_with(fp32_model, max_batch_size=1)._image_token_batches([im], device="gpu")[0][
                0
            ]
            for im in images
        ]
        batched = _backend_with(fp32_model, max_batch_size=8)._image_token_batches(
            images, device="gpu"
        )
        for ref, (got, _) in zip(bs1, batched, strict=True):
            assert float((ref - got).abs().max()) < 5e-3
            cos = torch.nn.functional.cosine_similarity(ref, got, dim=-1)
            assert float(cos.min()) > 0.9999


@pytest.mark.skipif(not IMAGENETTE.is_dir(), reason="imagenette2-320 not cached")
def test_bf16_batched_records_rank_like_batch_size_one(gdn_kernel: GdnKernel) -> None:
    """Production bf16 path: batched records must give the same retrieval results."""
    classes = sorted(d for d in IMAGENETTE.iterdir() if d.is_dir())
    paths = [p for d in classes for p in sorted(d.glob("*.JPEG"))[:3]]
    assert len(paths) == 3 * len(IMAGENETTE_SYNSET_METADATA), paths
    images = [Image.open(p).convert("RGB") for p in paths]
    queries = [IMAGENETTE_SYNSET_METADATA[d.name][1] for d in classes]
    batched = OmniEVIE4BBackend(model_id=MODEL_ID, max_batch_size=8)
    try:
        model = batched._ensure_loaded("gpu")
        bs1 = _backend_with(model, max_batch_size=1)
        text_b, _ = verify_gdn_launches(
            gdn_kernel, lambda: batched.encode_texts_multi_vector(TEXTS)
        )
        photo_probe, _ = verify_gdn_launches(
            gdn_kernel, lambda: batched.encode_images_multi_vector(images[:3])
        )
        assert len(text_b) == len(TEXTS) and len(photo_probe) == 3
        recs_b = batched.encode_images_multi_vector(images)
        recs_1 = bs1.encode_images_multi_vector(images)
        text_1 = bs1.encode_texts_multi_vector(TEXTS)
        assert len(recs_b) == len(recs_1) == len(images)
        assert len(text_b) == len(text_1) == len(TEXTS)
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


@pytest.mark.skipif(not IMAGENETTE.is_dir(), reason="imagenette2-320 not cached")
def test_pipelined_ward_pooling_gives_the_serial_records() -> None:
    """media-index#65, #77, #83: decode, preprocessing and pooling in worker processes beside
    the GPU, and forward passes that start before the last decode, write the same bytes as
    the serial path. Two serial runs bound the forward pass's own run-to-run noise, so a
    pipelining fault cannot hide behind it. Reordering the input so the batches run in
    another order, each keeping its images in the same rows, changes no record either; nor
    do decoded images, preprocessed on a thread and pooled on threads."""
    import io

    classes = sorted(d for d in IMAGENETTE.iterdir() if d.is_dir())[:3]
    paths = [p for d in classes for p in sorted(d.glob("*.JPEG"))[:3]]
    # Over 128 visual tokens, so Ward really runs; three sizes repeat, so batches hold
    # several, and the 1600x1200 images (1,900 tokens) run one per forward pass.
    sizes = [
        (640, 480),
        (1600, 1200),
        (960, 720),
        (640, 480),
        (512, 512),
        (960, 720),
        (1600, 1200),
        (640, 480),
        (1200, 1600),
    ]
    items = []
    for path, size in zip(paths, sizes, strict=True):
        buf = io.BytesIO()
        Image.open(path).convert("RGB").resize(size).save(buf, format="PNG")
        items.append((path.name, buf.getvalue()))
    # Largest sizes first; the sort is stable, so each size keeps its images in order.
    width = {name: size[0] for (name, _), size in zip(items, sizes, strict=True)}
    by_size = sorted(items, key=lambda item: -width[item[0]])
    items.insert(4, ("broken.png", b"not an image"))
    by_size.insert(0, ("broken.png", b"not an image"))
    serial = OmniEVIE4BBackend(model_id=MODEL_ID, pool_workers=0)
    try:
        model = serial._ensure_loaded("gpu")
        pipelined = OmniEVIE4BBackend(model_id=MODEL_ID, pool_workers=4)
        pipelined._model, pipelined._gate, pipelined._device_loaded = model, serial._gate, "gpu"
        runs = {}
        for name, backend, order in (
            ("serial_a", serial, items),
            ("pipelined", pipelined, items),
            ("pipelined_by_size", pipelined, by_size),
            ("serial_b", serial, items),
        ):
            records, errors = backend.encode_image_bytes_with_records(order)
            assert list(errors) == ["broken.png"]
            runs[name] = {key: records[key].to_bytes() for key, _ in items if key in records}
        decoded = [(key, decode_upright_rgb(raw)) for key, raw in items if key != "broken.png"]
        threaded = pipelined.encode_images_multi_vector([image for _, image in decoded])
        runs["threaded_images"] = {
            key: rec.to_bytes() for (key, _), rec in zip(decoded, threaded, strict=True)
        }
    finally:
        pipelined.unload_gpu()
        serial.unload_gpu()
    assert len(runs["serial_a"]) == len(items) - 1
    assert runs["serial_a"] == runs["serial_b"], "forward pass is not deterministic run to run"
    assert runs["pipelined"] == runs["serial_a"]
    assert runs["pipelined_by_size"] == runs["serial_a"]
    assert runs["threaded_images"] == runs["serial_a"]


@pytest.mark.skipif(not IMAGENETTE.is_dir(), reason="imagenette2-320 not cached")
def test_pipelined_video_segments_give_the_official_records() -> None:
    """media-index#84: video segments preprocessed on a thread during the previous forward
    pass and pooled on threads during the next ones give the bytes of the official path,
    ``OmniEVIE.video_tokens`` then ``pooling.video_segment`` on one thread, per segment and
    merged, on the serial path too. Each segment covers one ``prepare_frames`` case."""
    from omnievie import pooling

    paths = sorted(p for d in sorted(IMAGENETTE.iterdir()) if d.is_dir() for p in d.glob("*.JPEG"))
    sizes = [
        [(1920, 1080)] * 4,  # over the 3,600-token cap: scaled down
        [(640, 480)] * 4,
        [(320, 240)] * 2,  # a short clip under 336 px: scaled up, one temporal group
        [(1280, 720)] * 3,  # odd: the last frame repeats
        [(960, 720), (640, 480), (1600, 1200), (960, 720)],  # resized to the first frame's
    ]
    images = iter(paths)
    segments = [
        [Image.open(next(images)).convert("RGB").resize(size) for size in spec] for spec in sizes
    ]
    serial = OmniEVIE4BBackend(model_id=MODEL_ID, pool_workers=0)
    pipelined = OmniEVIE4BBackend(model_id=MODEL_ID, pool_workers=4)
    try:
        model = serial._ensure_loaded("gpu")
        pipelined._model, pipelined._gate, pipelined._device_loaded = model, serial._gate, "gpu"
        parts, token_counts = [], []
        for frames in segments:
            tokens, grids = model.video_tokens([f.convert("RGB") for f in frames])
            token_counts.append(int(tokens.shape[0]))
            parts.append(pooling.video_segment(tokens, grids))
        official = [record_from_unit_vectors(pooling.merge([p]).numpy()).to_bytes() for p in parts]
        official_video = record_from_unit_vectors(pooling.merge(parts).numpy()).to_bytes()
        runs: dict[str, Any] = {}
        for name, backend in (("serial", serial), ("pipelined", pipelined)):
            records = backend.encode_video_segments_multi_vector(segments)
            runs[name] = [r.to_bytes() for r in records]
            runs[f"{name}_video"] = backend.encode_video_multi_vector(segments).to_bytes()
        runs["pipelined_alone"] = [
            pipelined.encode_video_multi_vector([frames]).to_bytes() for frames in segments
        ]
    finally:
        pipelined.unload_gpu()
        serial.unload_gpu()
    assert max(token_counts) > 3000 and min(token_counts) > 128, token_counts  # Ward runs
    assert runs["serial"] == official
    assert runs["pipelined"] == official
    assert runs["pipelined_alone"] == official
    assert runs["serial_video"] == official_video
    assert runs["pipelined_video"] == official_video


def test_worker_inputs_equal_the_processor_on_the_whole_batch() -> None:
    """media-index#83: the worker processes preprocess each image on its own and the calling
    process concatenates them. For same-size images that equals the official processor on the
    whole batch, every key, dtype and byte, including at one torch thread as in the workers.
    Runs on the CPU (the processor alone)."""
    import io

    from media_index.omnievie_backend import OmniEVIEWorkerKit, PreparedImage

    paths = sorted(p for d in sorted(IMAGENETTE.iterdir()) if d.is_dir() for p in d.glob("*.JPEG"))
    batches = {(640, 480): 8, (1600, 1200): 2, (333, 517): 3}
    kit = OmniEVIEWorkerKit(_snapshot_dir(), 4096)
    threads = torch.get_num_threads()
    try:
        kit.start()  # also sets one torch thread, as in a worker
        reference = OmniEVIEWorkerKit(_snapshot_dir(), 4096)
        reference.start()
        torch.set_num_threads(threads)
        for (size, count), start in zip(batches.items(), (0, 8, 10), strict=True):
            raws = []
            for path in paths[start : start + count]:
                buf = io.BytesIO()
                Image.open(path).convert("RGB").resize(size).save(buf, format="PNG")
                raws.append(buf.getvalue())
            torch.set_num_threads(1)
            prepared = [kit.prepare(raw) for raw in raws]
            torch.set_num_threads(threads)
            assert all(isinstance(p, PreparedImage) and p.size == size for p in prepared)
            merged = kit.merge([p.inputs for p in prepared if isinstance(p, PreparedImage)])
            whole = reference._processor.document_images([decode_upright_rgb(r) for r in raws])
            assert list(merged) == list(whole)
            for key, value in whole.items():
                assert merged[key].dtype == value.dtype and torch.equal(merged[key], value), key
    finally:
        torch.set_num_threads(threads)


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


@pytest.fixture(scope="class")
def bf16_localization_model() -> Iterator[tuple[Any, Any]]:
    """Shared bf16 OmniEVIE + QueryGate for localization checks; swap processor per token cap."""
    import omnievie

    model: Any = None
    gate: Any = None
    try:
        model = omnievie.OmniEVIE.from_pretrained(
            MODEL_ID, head_dim=64, max_image_tokens=1024, device="cuda"
        )
        gate = omnievie.QueryGate.from_pretrained(MODEL_ID)
        yield model, gate
    finally:
        if model is not None and hasattr(model, "backbone"):
            model.backbone.to("cpu")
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
    from omnievie.processing import OmniEVIEProcessor

    model, gate = model_and_gate
    model.processor = OmniEVIEProcessor(MODEL_ID, max_image_tokens=max_image_tokens)
    encoded = model.encode_query(text=query_text, target="image")
    weights = gate.weights(encoded.vectors, encoded.vision_mask, encoded.aug_mask, encoded.has_text)
    with Image.open(image_path) as raw:
        return model.localize_image(
            encoded, raw.convert("RGB"), weights=weights, max_area_ratio=0.05
        )


class TestOmniEVIELocalization:
    """Group localization checks so bf16_localization_model tears down cleanly between groups."""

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
        self, bf16_localization_model: tuple[Any, Any]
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
            raise RuntimeError(
                f"zero localization signal: contrib={winning_contrib}, heat={heat_sum}"
            )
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
        self, bf16_localization_model: tuple[Any, Any]
    ) -> None:
        """Confirm default max_image_tokens=4096 returns None while 1024 hits the target line."""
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
        # Vertical span matches the exact README rows [3, 5) ("FDA's 2018 Policy Roadmap").
        assert loc_1024.top_box[1] == pytest.approx(FDA_OFFICIAL_BOX[1], abs=1e-3)
        assert loc_1024.top_box[3] == pytest.approx(FDA_OFFICIAL_BOX[3], abs=1e-3)
        # Center lies inside the annotated title/bullet box (qrel_boxes[1]).
        assert box_center_in(loc_1024.top_box, (0.0251, 0.0307, 0.928, 0.2527))

    @pytest.mark.skipif(
        not DENMARK_DEMO_PNG.is_file(),
        reason="cached public-bakeoff-v1 ViDoRe HR page vidore_v3_hr-414.png missing",
    )
    def test_fig8a_denmark_table_localizes_dk_row_at_1024(
        self, bf16_localization_model: tuple[Any, Any]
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


def _run_isolated_page_vram_probe(peak_vram_mib: int, gdn_kernel: GdnKernel) -> dict[str, Any]:
    """Run a clean-process mixed-size page VRAM probe so prior fixtures cannot pollute memory."""
    gc.collect()
    torch.cuda.empty_cache()
    repo_root = str(Path(__file__).resolve().parents[1])
    code = f"""
import gc, json, os, subprocess, sys
sys.path.insert(0, {repo_root + "/src"!r})
sys.path.insert(0, {repo_root!r})
import numpy as np
import torch
from PIL import Image
from evals.gdn_kernels import select_gdn_kernel
from media_index.omnievie_backend import OmniEVIE4BBackend

def proc_vram_mib():
    pid = str(os.getpid())
    out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=False,
    ).stdout.strip()
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0] == pid and parts[1].isdigit():
            return int(parts[1])
    return None

rng = np.random.default_rng(15)
page_specs = [
    (1700, 2200), (1700, 2200), (1700, 2200), (1700, 2200),
    (1654, 2339), (1654, 2339), (1654, 2339), (1654, 2339),
    (2339, 1654), (2339, 1654),
    (1387, 1970), (1387, 1970), (1387, 1970), (1387, 1970),
    (1386, 1970), (1386, 1969), (1653, 2339),
]
pages = [
    Image.fromarray(rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8))
    for (w, h) in page_specs
]
photos = [
    Image.fromarray(rng.integers(0, 255, size=(375, 500, 3), dtype=np.uint8))
    for _ in range(8)
]

select_gdn_kernel({gdn_kernel!r})
backend = OmniEVIE4BBackend(model_id={MODEL_ID!r}, max_batch_size=8, peak_vram_mib={peak_vram_mib})
model = backend._ensure_loaded("gpu")
orig_doc_images = model.processor.document_images
seen_page_batches = []
seen_photo_batches = []
mode = ["page"]

def tracked_doc_images(images):
    (seen_page_batches if mode[0] == "page" else seen_photo_batches).append(len(images))
    return orig_doc_images(images)

model.processor.document_images = tracked_doc_images
torch.cuda.reset_peak_memory_stats()
page_recs = backend.encode_images_multi_vector(pages)
torch.cuda.synchronize()
page_alloc = torch.cuda.max_memory_allocated() / 2**20
page_res = torch.cuda.max_memory_reserved() / 2**20
page_proc = proc_vram_mib()

mode[0] = "photo"
photo_recs = backend.encode_images_multi_vector(photos)
torch.cuda.synchronize()
model.processor.document_images = orig_doc_images

# Compare a multi-size subset against bs=1 on the same loaded weights (no VRAM assertion here).
bs1 = OmniEVIE4BBackend(model_id={MODEL_ID!r}, max_batch_size=1)
bs1._model = model
bs1._gate = backend._gate
bs1._device_loaded = "gpu"
subset_idx = [0, 4, 8, 10]
ref_recs = bs1.encode_images_multi_vector([pages[i] for i in subset_idx])
max_mean_diff = max(
    float(np.abs(page_recs[i].mean_f32 - r.mean_f32).max())
    for i, r in zip(subset_idx, ref_recs, strict=True)
)

backend.unload_gpu()
gc.collect()
torch.cuda.empty_cache()
print(json.dumps({{
    "peak_vram_mib_config": {peak_vram_mib},
    "page_alloc_mib": round(page_alloc, 1),
    "page_res_mib": round(page_res, 1),
    "page_proc_mib": page_proc,
    "seen_page_batches": seen_page_batches,
    "seen_photo_batches": seen_photo_batches,
    "num_page_recs": len(page_recs),
    "num_photo_recs": len(photo_recs),
    "max_mean_diff_vs_bs1": max_mean_diff,
}}))
"""
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env.setdefault("OMP_NUM_THREADS", "4")
    proc = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=300,
    )
    assert proc.returncode == 0, f"probe failed ({proc.returncode}):\n{proc.stderr}\n{proc.stdout}"
    return json.loads(proc.stdout.strip().splitlines()[-1])  # type: ignore[no-any-return]


def test_mixed_size_page_indexing_stays_within_vram_budget(gdn_kernel: GdnKernel) -> None:
    """Default 12 GiB and 16 GiB configs keep mixed-size pages under budget in clean processes."""
    res_12g = _run_isolated_page_vram_probe(12288, gdn_kernel)
    assert res_12g["num_page_recs"] == 17
    assert res_12g["num_photo_recs"] == 8
    assert max(res_12g["seen_page_batches"]) == 1
    assert res_12g["seen_photo_batches"] == [8]
    assert res_12g["page_alloc_mib"] < 12288.0, res_12g
    assert res_12g["page_res_mib"] < 12288.0, res_12g
    if res_12g["page_proc_mib"] is not None:
        assert res_12g["page_proc_mib"] < 12288, res_12g
    assert res_12g["max_mean_diff_vs_bs1"] < 1e-5, res_12g

    res_16g = _run_isolated_page_vram_probe(16384, gdn_kernel)
    assert res_16g["num_page_recs"] == 17
    assert res_16g["seen_photo_batches"] == [8]
    assert max(res_16g["seen_page_batches"]) >= 2  # exercises bs=2 and bs=3 page batching
    assert res_16g["page_alloc_mib"] < 16384.0, res_16g
    assert res_16g["page_res_mib"] < 16384.0, res_16g
    if res_16g["page_proc_mib"] is not None:
        assert res_16g["page_proc_mib"] < 16384, res_16g
    assert res_16g["max_mean_diff_vs_bs1"] < 0.04, res_16g


@pytest.mark.skipif(not IMAGENETTE.is_dir(), reason="imagenette2-320 not cached")
def test_daemon_runtime_indexes_searches_and_scores_with_omnievie(tmp_path: Path) -> None:
    """``--model tencent/OmniEVIE-4B`` runs the daemon's index, search and text-axis paths.

    ``create_backend`` routes only the hub ID, so this test ignores
    ``MEDIA_INDEX_OMNIEVIE_MODEL_PATH``."""
    import asyncio
    import shutil

    from media_index.cli import _build_runtime

    classes = {"tench": "n01440764", "springer": "n02102040", "cassette": "n02979186"}
    root = tmp_path / "photos"
    root.mkdir()
    for name, synset in classes.items():
        for i, src in enumerate(sorted((IMAGENETTE / synset).glob("*.JPEG"))[:3]):
            shutil.copy(src, root / f"{name}_{i}.jpg")

    store, indexer = _build_runtime(
        tmp_path / "index.db", model_id="tencent/OmniEVIE-4B", idle_unload_s=None
    )
    try:
        asyncio.run(indexer.index_folders([str(root)], device="gpu"))
        space = indexer.backend.layout_space_id()
        assert space == "tencent/OmniEVIE-4B:multi_vector_int8:omnievie-v2-d64:mean"
        assert {"space_id": space, "dim": 64, "count": 9, "supports_text": True} in (
            indexer.list_spaces()["spaces"]
        )

        hits = asyncio.run(
            indexer.search(query="a fisherman holding a large fish", kinds=["image"], device="gpu")
        )["hits"]
        assert [Path(h["path"]).name.split("_")[0] for h in hits[:3]] == ["tench"] * 3

        res = asyncio.run(indexer.score_texts(roots=[str(root)], texts=["a dog"], device="gpu"))
        assert res["scoring_mode"] == "maxsim"
        assert res["errors"] == {}
        by_class: dict[str, list[float]] = {}
        for path, (score,) in res["scores"].items():
            by_class.setdefault(Path(path).name.split("_")[0], []).append(score)
        assert min(by_class["springer"]) > max(by_class["tench"] + by_class["cassette"])
    finally:
        indexer.backend.unload_gpu()
        store.close()
