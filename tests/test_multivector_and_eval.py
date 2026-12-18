"""Unit and integration tests for multi-vector compression, 3-stage CPU retrieval,
MUVERA FDE, same-length bucketing, right-padding verification, hybrid backend, and eval harness."""

from __future__ import annotations

import asyncio
import contextlib
import json
import sqlite3
import sys
import threading
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest

from media_index.backend import StubImageBackend
from media_index.gpu_manager import GpuResourceManager
from media_index.indexer import MediaIndexer
from media_index.multimodal_backends import (
    MODEL_CANDIDATES,
    HybridLayoutRetrievalBackend,
    MultiVectorStubBackend,
    check_rtx5090_runtime,
)
from media_index.multivector import (
    DEFAULT_MAX_CENTROIDS,
    DEFAULT_MV_DIM,
    MAX_MV_BYTES_64D,
    MultiVectorRecord,
    ThreeStageMultiVectorIndex,
    bucket_by_token_length,
    compress_token_vectors,
    l2_normalize_rows,
    muvera_fde,
    normalized_maxsim,
    record_from_unit_vectors,
    verify_right_padding_equivalence,
)
from media_index.protocol import DeviceUsed, PoolMode
from media_index.server import MediaIndexServer
from media_index.store import MediaIndexStore

# Import eval harness directly via sys.path so tests stay self-contained.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evals.multimodal_eval import (  # noqa: E402
    EvalItem,
    EvalQuery,
    evaluate_backend_on_dataset,
    evaluate_pca_layout_gate,
    knn_cluster_purity_3d,
    knn_correct_3d,
    pca_3d_project,
    render_markdown_report,
)
from evals.multimodal_eval import main as eval_main  # noqa: E402


def test_multi_vector_record_meets_9472_byte_budget_and_roundtrips() -> None:
    rng = np.random.default_rng(7)
    tokens = rng.standard_normal((220, DEFAULT_MV_DIM)).astype(np.float32)
    rec = compress_token_vectors(tokens, max_k=DEFAULT_MAX_CENTROIDS)

    assert rec.dim == DEFAULT_MV_DIM
    assert rec.num_centroids == DEFAULT_MAX_CENTROIDS
    blob = rec.to_bytes()
    assert len(blob) == MAX_MV_BYTES_64D
    assert rec.byte_size == MAX_MV_BYTES_64D

    restored = MultiVectorRecord.from_bytes(blob, dim=DEFAULT_MV_DIM)
    np.testing.assert_allclose(restored.mean_f32, rec.mean_f32, atol=1e-7)
    np.testing.assert_array_equal(restored.signs_packed, rec.signs_packed)
    np.testing.assert_array_equal(restored.centroids_i8, rec.centroids_i8)

    # Small sequences keep exact token count (< 128) and stay strictly under 9,472 B.
    small = compress_token_vectors(rng.standard_normal((12, DEFAULT_MV_DIM)).astype(np.float32))
    assert small.num_centroids == 12
    assert len(small.to_bytes()) < MAX_MV_BYTES_64D


def test_normalized_maxsim_is_in_unit_interval_and_query_length_invariant() -> None:
    rng = np.random.default_rng(11)
    doc = l2_normalize_rows(rng.standard_normal((16, 64)).astype(np.float32))
    q_short = doc[:2]
    q_repeated = np.concatenate([doc[:2]] * 5, axis=0)  # 5x longer query with identical tokens

    s_short = normalized_maxsim(q_short, doc, noise_floor=0.15)
    s_long = normalized_maxsim(q_repeated, doc, noise_floor=0.15)
    assert 0.999 <= s_short <= 1.0
    assert abs(s_short - s_long) < 1e-6

    anti = -doc[:1]
    assert normalized_maxsim(anti, doc[:1], noise_floor=0.15) == 0.0


def test_three_stage_cpu_retriever_ranks_planted_target_first() -> None:
    rng = np.random.default_rng(19)
    index = ThreeStageMultiVectorIndex(dim=64)
    target_tokens = l2_normalize_rows(rng.standard_normal((24, 64)).astype(np.float32))

    for i in range(400):
        toks = rng.standard_normal((32, 64)).astype(np.float32)
        index.add(f"unit_{i:04d}", compress_token_vectors(toks, max_k=32))
    index.add("unit_target", compress_token_vectors(target_tokens, max_k=24))

    hits = index.search(target_tokens[:4], top_k=5, shortlist_k=80, rerank_k=25)
    assert hits[0][0] == "unit_target"
    assert hits[0][1] > 0.95
    assert all(0.0 <= score <= 1.0 for _, score in hits)


def test_muvera_fde_is_deterministic_fixed_dim_and_normalized() -> None:
    rng = np.random.default_rng(23)
    c1 = rng.standard_normal((17, 64)).astype(np.float32)
    c2 = rng.standard_normal((93, 64)).astype(np.float32)
    f1 = muvera_fde(c1, num_repetitions=4, num_simhash_bits=4, seed=42)
    f1_again = muvera_fde(c1, num_repetitions=4, num_simhash_bits=4, seed=42)
    f2 = muvera_fde(c2, num_repetitions=4, num_simhash_bits=4, seed=42)

    assert f1.shape == f2.shape == (4 * 16 * 64,)
    np.testing.assert_allclose(f1, f1_again, atol=1e-7)
    assert abs(float(np.linalg.norm(f1)) - 1.0) < 1e-5


def test_same_length_bucketing_and_right_padding_equivalence() -> None:
    items = [("a", 128), ("b", 64), ("c", 128), ("d", 64), ("e", 128), ("f", 256)]
    batches = bucket_by_token_length(items, lambda x: x[1], max_batch_size=2)
    assert [[item[0] for item in b] for b in batches] == [["b", "d"], ["a", "c"], ["e"], ["f"]]

    rng = np.random.default_rng(31)
    seqs = [
        rng.standard_normal((5, 16)).astype(np.float32),
        rng.standard_normal((9, 16)).astype(np.float32),
        rng.standard_normal((3, 16)).astype(np.float32),
    ]

    def clean_right_padded_encoder(batch: Sequence[np.ndarray]) -> list[np.ndarray]:
        max_len = max(s.shape[0] for s in batch)
        padded = np.zeros((len(batch), max_len, 16), dtype=np.float32)
        mask = np.zeros((len(batch), max_len), dtype=np.float32)
        for i, seq in enumerate(batch):
            padded[i, : seq.shape[0]] = seq
            mask[i, : seq.shape[0]] = 1.0
        # Proper attention-masked mean/projection ignores pad positions.
        outputs: list[np.ndarray] = []
        for i, seq in enumerate(batch):
            valid = padded[i] * mask[i][:, None]
            outputs.append(valid[: seq.shape[0]] * 0.5 + 0.1)
        return outputs

    ok, diff = verify_right_padding_equivalence(clean_right_padded_encoder, seqs, atol=1e-4)
    assert ok is True
    assert diff < 1e-6

    def leaky_right_padded_encoder(batch: Sequence[np.ndarray]) -> list[np.ndarray]:
        # Buggy unmasked pooling leaks batch max_len into every sample.
        max_len = max(s.shape[0] for s in batch)
        return [seq / float(max_len) for seq in batch]

    bad_ok, bad_diff = verify_right_padding_equivalence(leaky_right_padded_encoder, seqs, atol=1e-4)
    assert bad_ok is False
    assert bad_diff > 1e-2


@pytest.mark.asyncio
async def test_hybrid_backend_persists_multi_vector_blobs_and_searches_three_stage(
    tmp_path: Path,
) -> None:
    root = tmp_path / "docs"
    root.mkdir()
    doc_a = root / "aurora.md"
    doc_b = root / "ocean.md"
    doc_a.write_text("northern lights aurora magnetic storm sky glow", encoding="utf-8")
    doc_b.write_text("deep sea coral reef marine biology tide", encoding="utf-8")

    store = MediaIndexStore(tmp_path / "index.db")
    backend = HybridLayoutRetrievalBackend(
        retrieval_backend=MultiVectorStubBackend(dim=64),
        layout_backend=StubImageBackend(dim=64, model_id="wemm-stub"),
    )
    gpu = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: False,
        supports_gpu=False,
    )
    indexer = MediaIndexer(store=store, backend=backend, gpu=gpu)
    try:
        res = await indexer.index_folders([str(root)])
        assert res["indexed"] == 2

        unit_rows = store.load_unit_vectors(layout_space_id=backend.layout_space_id("mean"))
        assert len(unit_rows) == 2
        for urow in unit_rows:
            assert urow.representation == "multi_vector_int8"
            assert urow.multi_vector_blob is not None
            assert len(urow.multi_vector_blob) <= MAX_MV_BYTES_64D

        # Semantic-only search exercises ThreeStageMultiVectorIndex directly.
        sem = await indexer.search(query="aurora magnetic sky", mode="semantic")
        assert sem["hits"][0]["path"] == str(doc_a)
        assert 0.0 <= sem["hits"][0]["score"] <= 1.0
    finally:
        store.close()


class _SinglePassImageBackend(MultiVectorStubBackend):
    """Gives image records and file vectors from one call, as OmniEVIE-4B does."""

    def __init__(self) -> None:
        super().__init__(dim=64)
        self.single_pass_calls = 0

    def encode_image_bytes_with_records(
        self, items: Sequence[tuple[str, bytes]], *, device: DeviceUsed = "cpu"
    ) -> tuple[dict[str, MultiVectorRecord], dict[str, str]]:
        self.single_pass_calls += 1
        vectors, errors = super().encode_image_bytes(items, device=device)
        return {key: record_from_unit_vectors(vec[None, :]) for key, vec in vectors.items()}, errors

    def encode_image_bytes(
        self, *args: object, **kwargs: object
    ) -> tuple[dict[str, np.ndarray], dict[str, str]]:
        raise AssertionError("a second model pass over the same images")

    def encode_images_multi_vector(
        self, *args: object, **kwargs: object
    ) -> list[MultiVectorRecord]:
        raise AssertionError("a second model pass over the same images")


@pytest.mark.parametrize("batch_size", [1, 4])
async def test_single_pass_image_backend_encodes_each_batch_once(
    tmp_path: Path, batch_size: int
) -> None:
    from PIL import Image

    root = tmp_path / "photos"
    root.mkdir()
    for i, color in enumerate([(200, 30, 30), (30, 200, 30), (30, 30, 200)]):
        Image.new("RGB", (48, 32), color).save(root / f"p{i}.png")
    (root / "broken.png").write_bytes(b"not a png")

    store = MediaIndexStore(tmp_path / "index.db")
    backend = _SinglePassImageBackend()
    gpu = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: False,
        supports_gpu=False,
    )
    indexer = MediaIndexer(store=store, backend=backend, gpu=gpu)
    try:
        res = await indexer.index_folders([str(root)], batch_size=batch_size)
        assert res["indexed"] == 3
        assert list(res["errors"]) == [str(root / "broken.png")]
        assert backend.single_pass_calls >= 1
        space = backend.layout_space_id("mean")
        files = {row.path: row.vector for row in store.load_vectors(layout_space_id=space)}
        units = store.load_unit_vectors(layout_space_id=space)
        assert len(files) == len(units) == 3
        for unit in units:
            assert unit.multi_vector_blob is not None
            record = MultiVectorRecord.from_bytes(unit.multi_vector_blob, dim=64)
            np.testing.assert_allclose(files[unit.path], record.mean_f32, atol=1e-6)
    finally:
        store.close()


def test_multimodal_eval_harness_and_4way_pca_layout_gate(tmp_path: Path) -> None:
    items = [
        EvalItem("i1", "/v/a.md", "document", "astronomy", "nebula telescope galaxy starlight"),
        EvalItem(
            "i2",
            "/v/b.pdf",
            "pdf",
            "finance",
            "quarterly ledger invoice balance",
            page=2,
            box=(0.1, 0.2, 0.8, 0.5),
        ),
        EvalItem(
            "i3",
            "/v/c.wav",
            "audio",
            "music",
            "calm acoustic guitar rain pauses",
            time_range=(0.0, 30.0),
        ),
        EvalItem(
            "i4",
            "/v/d.mp4",
            "video",
            "sports",
            "soccer stadium goal replay crowd",
            time_range=(0.0, 60.0),
        ),
    ]
    queries = [
        EvalQuery("q1", "galaxy telescope nebula", "document", ("i1",)),
        EvalQuery(
            "q2",
            "invoice quarterly ledger",
            "pdf",
            ("i2",),
            target_page=2,
            target_box=(0.1, 0.2, 0.8, 0.5),
        ),
        EvalQuery("q3", "acoustic guitar rain", "audio", ("i3",), target_time_range=(0.0, 30.0)),
        EvalQuery("q4", "soccer stadium goal", "video", ("i4",), target_time_range=(0.0, 60.0)),
    ]

    mv_backend = MultiVectorStubBackend()
    metrics = evaluate_backend_on_dataset(mv_backend, items, queries)
    assert metrics.recall_at_10 == 1.0
    assert metrics.mrr == 1.0
    assert metrics.page_accuracy == 1.0
    assert metrics.mean_box_iou == 1.0
    assert metrics.mean_span_iou == 1.0
    assert metrics.throughput_files_per_sec > 0.0

    # 4-way PCA gate test with cleanly clustered synthetic embeddings.
    rng = np.random.default_rng(99)
    labels = ["cat"] * 12 + ["dog"] * 12 + ["car"] * 12
    centers = {"cat": np.eye(64)[0], "dog": np.eye(64)[1], "car": np.eye(64)[2]}
    clean_mat = l2_normalize_rows(
        np.stack([centers[lbl] + 0.05 * rng.standard_normal(64) for lbl in labels]).astype(
            np.float32
        )
    )
    noisy_mat = l2_normalize_rows(rng.standard_normal((36, 64)).astype(np.float32))
    centroids = [np.stack([v, v], axis=0) for v in clean_mat]

    gate_single = evaluate_pca_layout_gate(
        labels=labels,
        omnievie_mu_avg=clean_mat,
        omnievie_mean_high_d=clean_mat,
        omnievie_centroids=centroids,
        single_vector_baseline=clean_mat,
    )
    assert gate_single.decision == "single_model_omnievie"

    noisy_centroids = [np.stack([v, v], axis=0) for v in noisy_mat]
    gate_hybrid = evaluate_pca_layout_gate(
        labels=labels,
        omnievie_mu_avg=noisy_mat,
        omnievie_mean_high_d=noisy_mat,
        omnievie_centroids=noisy_centroids,
        single_vector_baseline=clean_mat,
    )
    assert gate_hybrid.decision == "hybrid_omnievie_plus_single_vector"

    md = render_markdown_report([metrics], gate_single, check_rtx5090_runtime())
    assert "4-Way Spatial Renderer PCA Layout Gate" in md
    assert len(MODEL_CANDIDATES) == 4

    # CLI end-to-end smoke test with --stub.
    ds_path = tmp_path / "dataset.json"
    ds_path.write_text(
        json.dumps(
            {
                "items": [
                    {
                        "item_id": it.item_id,
                        "path": it.path,
                        "kind": it.kind,
                        "category": it.category,
                        "text": it.text,
                        "page": it.page,
                        "box": list(it.box) if it.box else None,
                        "time_range": list(it.time_range) if it.time_range else None,
                    }
                    for it in items
                ],
                "queries": [
                    {
                        "query_id": q.query_id,
                        "query": q.query,
                        "kind": q.kind,
                        "relevant_ids": list(q.relevant_ids),
                        "target_page": q.target_page,
                        "target_box": list(q.target_box) if q.target_box else None,
                        "target_time_range": list(q.target_time_range)
                        if q.target_time_range
                        else None,
                    }
                    for q in queries
                ],
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    rc = eval_main(["--dataset", str(ds_path), "--output-dir", str(out_dir), "--stub"])
    assert rc == 0
    assert (out_dir / "multimodal_eval.json").exists()
    assert (out_dir / "multimodal_eval.md").exists()


def test_pca_3d_project_normalizes_rows_like_spatial_renderer() -> None:
    """Mixed-Media-Spatial-Renderer's spatial_pca L2-normalizes every row before centring,
    so the layout of a vector must not depend on its norm (e.g. unnormalized MUVERA FDEs)."""
    rng = np.random.default_rng(0)
    base = rng.standard_normal((40, 16))
    scaled = base * rng.uniform(0.1, 50.0, size=(40, 1))
    a = pca_3d_project(base)
    b = pca_3d_project(scaled)
    signs = np.sign(np.sum(a * b, axis=0))
    np.testing.assert_allclose(a, b * signs, atol=1e-9)


def test_knn_correct_3d_matches_purity() -> None:
    rng = np.random.default_rng(1)
    coords = np.vstack([rng.normal(0, 1, (20, 3)), rng.normal(6, 1, (20, 3))])
    labels = ["a"] * 20 + ["b"] * 20
    labels[3] = "b"  # one outlier inside cluster a
    correct = knn_correct_3d(coords, labels, k=5)
    assert correct.dtype == bool and correct.shape == (40,)
    assert not correct[3]
    assert knn_cluster_purity_3d(coords, labels, k=5) == pytest.approx(correct.mean())


class _VisualStub(MultiVectorStubBackend):
    """Stub with OmniEVIE's visual hooks: a solid-colour image or clip encodes as its colour
    word, and query targets are recorded so the indexer's video routing can be checked."""

    COLOURS: ClassVar[dict[str, tuple[int, int, int]]] = {
        "red": (255, 0, 0),
        "green": (0, 255, 0),
        "blue": (0, 0, 255),
    }

    def __init__(self) -> None:
        super().__init__(dim=64)
        self.targets: list[str] = []
        self.video_calls = 0

    def _colour_record(self, img: object) -> MultiVectorRecord:
        from media_index.multivector import record_from_unit_vectors

        rgb = np.asarray(img, dtype=np.float32).reshape(-1, 3).mean(axis=0)
        name = min(self.COLOURS, key=lambda c: float(np.sum((rgb - self.COLOURS[c]) ** 2)))
        return record_from_unit_vectors(self._token_vec(name)[None, :])

    def encode_images_multi_vector(
        self, images: Sequence[object], *, device: str = "cpu"
    ) -> list[MultiVectorRecord]:
        return [self._colour_record(img) for img in images]

    def encode_video_multi_vector(
        self, segments: Sequence[Sequence[object]], *, device: str = "cpu"
    ) -> MultiVectorRecord:
        self.video_calls += 1
        return self._colour_record(segments[0][0])

    def encode_query_with_weights(
        self, query: str, *, target: str = "general", device: str = "cpu"
    ) -> object:
        from types import SimpleNamespace

        self.targets.append(target)
        tokens = np.stack([self._token_vec(t) for t in query.split()])
        return SimpleNamespace(vectors=tokens, weights=np.ones(len(tokens), dtype=np.float32))


@pytest.mark.asyncio
async def test_indexer_uses_visual_multi_vectors_and_video_target_queries(
    tmp_path: Path,
) -> None:
    import shutil

    from PIL import Image

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg required")
    root = tmp_path / "media"
    root.mkdir()
    for name in ("red", "blue"):
        Image.new("RGB", (64, 48), _VisualStub.COLOURS[name]).save(root / f"{name}.png")
    clip = root / "green.mp4"
    _lavfi_clip(clip, [("green", 2)])
    store = MediaIndexStore(tmp_path / "index.db")
    stub = _VisualStub()
    backend = HybridLayoutRetrievalBackend(
        retrieval_backend=stub, layout_backend=StubImageBackend(dim=64, model_id="layout-stub")
    )
    gpu = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: False,
        supports_gpu=False,
    )
    indexer = MediaIndexer(store=store, backend=backend, gpu=gpu)
    try:
        res = await indexer.index_folders([str(root)])
        assert res["indexed"] == 3, res
        rows = store.load_unit_vectors(layout_space_id=backend.layout_space_id("mean"))
        by_id = {r.unit_id: r for r in rows}
        assert by_id[f"{root / 'red.png'}#image=0"].multi_vector_blob is not None
        vseg = [r for uid, r in by_id.items() if "#vseg=" in uid]
        assert vseg and all(r.multi_vector_blob is not None for r in vseg)
        assert stub.video_calls == len(vseg)

        for colour, path in (
            ("red", root / "red.png"),
            ("blue", root / "blue.png"),
            ("green", clip),
        ):
            stub.targets.clear()
            hits = (await indexer.search(query=colour, mode="semantic"))["hits"]
            assert hits[0]["path"] == str(path), (colour, hits[:3])
            assert sorted(stub.targets) == ["general", "video"]
    finally:
        store.close()


def test_hybrid_vram_budget_counts_both_resident_models() -> None:
    backend = HybridLayoutRetrievalBackend(
        retrieval_backend=MultiVectorStubBackend(dim=64, peak_vram_mib=12288, simulate_gpu=True),
        layout_backend=StubImageBackend(
            dim=64, model_id="layout-stub", peak_vram_mib=3840, simulate_gpu=True
        ),
    )
    assert backend.peak_vram_mib == 12288 + 3840


class _VersionedRetrievalStub(MultiVectorStubBackend):
    """Multi-vector stub with a configurable preprocess version."""

    def __init__(self, *, model_id: str = "retrieval-stub", preprocess_version: str = "v1") -> None:
        super().__init__(dim=64, model_id=model_id)
        self._preprocess_version = preprocess_version


def _hybrid(retrieval: MultiVectorStubBackend) -> HybridLayoutRetrievalBackend:
    return HybridLayoutRetrievalBackend(
        retrieval_backend=retrieval,
        layout_backend=StubImageBackend(dim=64, model_id="layout-stub"),
    )


def test_hybrid_space_is_never_its_layout_backends_plain_space() -> None:
    # The space also holds the retrieval backend's records, so a plain layout space lacks them.
    hybrid = _hybrid(_VersionedRetrievalStub())
    assert hybrid.layout_space_id("mean") != hybrid.layout_backend.layout_space_id("mean")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changed",
    [
        {"preprocess_version": "v2"},
        {"model_id": "other"},
    ],
    ids=["preprocess-version", "model"],
)
async def test_changing_the_retrieval_backend_reembeds_hybrid_files(
    tmp_path: Path, changed: dict[str, str]
) -> None:
    root = tmp_path / "docs"
    root.mkdir()
    (root / "aurora.md").write_text("northern lights aurora sky glow", encoding="utf-8")
    (root / "ocean.md").write_text("deep sea coral reef tide", encoding="utf-8")
    store = MediaIndexStore(tmp_path / "index.db")

    async def index(retrieval: _VersionedRetrievalStub) -> tuple[int, str]:
        backend = _hybrid(retrieval)
        gpu = GpuResourceManager(
            peak_vram_mib=0,
            unload_callback=backend.unload_gpu,
            is_gpu_resident=lambda: False,
            supports_gpu=False,
        )
        res = await MediaIndexer(store=store, backend=backend, gpu=gpu).index_folders([str(root)])
        return int(res["indexed"]), backend.layout_space_id("mean")

    try:
        assert (await index(_VersionedRetrievalStub()))[0] == 2
        assert (await index(_VersionedRetrievalStub()))[0] == 0
        indexed, space = await index(_VersionedRetrievalStub(**changed))
        assert indexed == 2
        units = store.load_unit_vectors(layout_space_id=space)
        assert len(units) == 2
        assert all(u.multi_vector_blob is not None for u in units)
    finally:
        store.close()


@pytest.mark.asyncio
async def test_vseg_in_a_folder_name_does_not_route_photos_to_video_queries(
    tmp_path: Path,
) -> None:
    from PIL import Image

    root = tmp_path / "trip#vseg=1"
    root.mkdir()
    Image.new("RGB", (64, 48), _VisualStub.COLOURS["red"]).save(root / "red.png")
    store = MediaIndexStore(tmp_path / "index.db")
    stub = _VisualStub()
    backend = HybridLayoutRetrievalBackend(
        retrieval_backend=stub, layout_backend=StubImageBackend(dim=64, model_id="layout-stub")
    )
    gpu = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: False,
        supports_gpu=False,
    )
    indexer = MediaIndexer(store=store, backend=backend, gpu=gpu)
    try:
        assert (await indexer.index_folders([str(root)]))["indexed"] == 1
        hits = (await indexer.search(query="red", mode="semantic"))["hits"]
        assert hits[0]["path"] == str(root / "red.png")
        assert stub.targets == ["general"]
    finally:
        store.close()


class _NativeVideoStub(StubImageBackend):
    """Single-vector stub that embeds a whole frame sequence as one video input."""

    supports_native_video = True

    def __init__(self) -> None:
        super().__init__(dim=64, model_id="native-video-stub")
        self.video_inputs: list[tuple[int, float]] = []
        self.frame_image_calls = 0

    def encode_image_bytes(
        self,
        items: Sequence[tuple[str, bytes]],
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "cpu",
    ) -> tuple[dict[str, np.ndarray], dict[str, str]]:
        if any("#vseg=" in key for key, _ in items):
            self.frame_image_calls += 1
        return super().encode_image_bytes(items, pool=pool, device=device)

    def encode_video_frames(
        self, frames: Sequence[object], *, duration_sec: float, device: str = "cpu"
    ) -> np.ndarray:
        self.video_inputs.append((len(frames), duration_sec))
        vec = np.zeros(64, dtype=np.float32)
        vec[7] = 1.0
        return vec


@pytest.mark.asyncio
async def test_indexer_embeds_video_segments_natively_when_supported(tmp_path: Path) -> None:
    import shutil

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg required")
    root = tmp_path / "media"
    root.mkdir()
    clip = root / "clip.mp4"
    _lavfi_clip(clip, [("green", 2)])
    store = MediaIndexStore(tmp_path / "index.db")
    backend = _NativeVideoStub()
    gpu = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: False,
        supports_gpu=False,
    )
    indexer = MediaIndexer(store=store, backend=backend, gpu=gpu)
    try:
        res = await indexer.index_folders([str(root)])
        assert res["indexed"] == 1, res
        rows = store.load_unit_vectors(layout_space_id=backend.layout_space_id("mean"))
        vseg = [r for r in rows if "#vseg=" in r.unit_id]
        assert len(vseg) == len(backend.video_inputs) == 1
        n_frames, duration = backend.video_inputs[0]
        assert n_frames > 1 and 1.5 < duration <= 60.0
        assert backend.frame_image_calls == 0  # no per-frame mean pooling
        assert vseg[0].vector is not None and int(np.argmax(vseg[0].vector)) == 7
    finally:
        store.close()


class _MaxSimAxisStub(_VisualStub):
    """``_VisualStub`` used directly (not through the hybrid wrapper) as an OmniEVIE-like
    backend that scores text axes by MaxSim, with a non-uniform query gate."""

    maxsim_text_axes = True

    def encode_query_with_weights(
        self, query: str, *, target: str = "general", device: str = "cpu"
    ) -> object:
        from types import SimpleNamespace

        self.targets.append(target)
        tokens = np.stack([self._token_vec(t) for t in query.split()])
        return SimpleNamespace(
            vectors=tokens, weights=np.arange(len(tokens), 0, -1, dtype=np.float32)
        )


def _maxsim_indexer(tmp_path: Path, backend: object) -> tuple[MediaIndexStore, MediaIndexer]:
    store = MediaIndexStore(tmp_path / "index.db")
    gpu = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,  # type: ignore[attr-defined]
        is_gpu_resident=lambda: False,
        supports_gpu=False,
    )
    return store, MediaIndexer(store=store, backend=backend, gpu=gpu)  # type: ignore[arg-type]


def _colour_images(root: Path, names: Sequence[str]) -> None:
    from PIL import Image

    root.mkdir(parents=True, exist_ok=True)
    for name in names:
        Image.new("RGB", (64, 48), _VisualStub.COLOURS[name]).save(root / f"{name}.png")


def _assert_unit_scores(scores: dict[str, list[float]], n_texts: int) -> None:
    for vals in scores.values():
        assert len(vals) == n_texts
        assert all(np.isfinite(v) and 0.0 <= v <= 1.0 for v in vals), vals


@pytest.mark.asyncio
async def test_maxsim_score_texts_matches_semantic_search(tmp_path: Path) -> None:
    """#89: OmniEVIE text axes score each file by its best unit's gated MaxSim, the same
    score ``search`` gives it, including the video query target for clip segments."""
    import shutil

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg required")
    root = tmp_path / "media"
    _colour_images(root, ["red", "blue"])
    clip = root / "green.mp4"
    _lavfi_clip(clip, [("green", 2)])
    stub = _MaxSimAxisStub()
    store, indexer = _maxsim_indexer(tmp_path, stub)
    try:
        assert (await indexer.index_folders([str(root)]))["indexed"] == 3
        texts = ["red green", "green blue", "blue"]
        stub.targets.clear()
        res = await indexer.score_texts(roots=[str(root)], texts=texts)
        assert res["scoring_mode"] == "maxsim"
        assert res["layout_space_id"] == stub.layout_space_id("mean")
        assert res["dim"] == stub.dim
        assert res["errors"] == {}
        assert set(res["scores"]) == {str(root / "red.png"), str(root / "blue.png"), str(clip)}
        assert sorted(set(stub.targets)) == ["general", "video"]
        _assert_unit_scores(res["scores"], len(texts))

        for i, text in enumerate(texts):
            hits = (await indexer.search(query=text, mode="semantic"))["hits"]
            best: dict[str, float] = {}
            for hit in hits:
                best.setdefault(hit["path"], hit["score"])
            assert set(best) == set(res["scores"])
            for path, score in best.items():
                assert res["scores"][path][i] == pytest.approx(score, abs=1e-6), (text, path)
            axis_order = sorted(res["scores"], key=lambda p: (-res["scores"][p][i], p))
            search_order = sorted(best, key=lambda p: (-best[p], p))
            assert axis_order == search_order, text
        # The scores really spread: the axis is not flat.
        assert res["scores"][str(root / "red.png")][0] > res["scores"][str(root / "blue.png")][0]
    finally:
        store.close()


def _count_image_records(monkeypatch: pytest.MonkeyPatch, stub: _VisualStub) -> list[int]:
    """Count the images ``stub`` encodes into multi-vector records from now on."""
    counted = [0]
    encode = stub.encode_images_multi_vector

    def counting(images: Sequence[object], *, device: str = "cpu") -> list[MultiVectorRecord]:
        counted[0] += len(images)
        return encode(images, device=device)

    monkeypatch.setattr(stub, "encode_images_multi_vector", counting)
    return counted


@pytest.mark.asyncio
async def test_maxsim_score_texts_paths_scores_indexed_records_and_encodes_other_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``score_texts_paths`` reports MaxSim for every chunk. An indexed path scores its stored
    records, exactly as ``score_texts`` scores it, and is not encoded again. An ad-hoc or
    changed image is encoded from its current content (#91). Other paths go under
    ``errors``."""
    root = tmp_path / "media"
    _colour_images(root, ["red", "blue", "green"])
    adhoc = tmp_path / "adhoc"
    _colour_images(adhoc, ["red"])
    (adhoc / "notes.txt").write_text("red", encoding="utf-8")
    stub = _MaxSimAxisStub()
    store, indexer = _maxsim_indexer(tmp_path, stub)
    try:
        assert (await indexer.index_folders([str(root)]))["indexed"] == 3
        texts = ["red", "green blue"]
        axis = await indexer.score_texts(roots=[str(root)], texts=texts)
        red, blue, green = (str(root / f"{n}.png") for n in ("red", "blue", "green"))
        # Changed on disk after indexing: its record no longer describes the file.
        from PIL import Image

        Image.new("RGB", (64, 48), (0, 0, 255)).save(green)
        missing = str(tmp_path / "missing.png")
        adhoc_red, notes = str(adhoc / "red.png"), str(adhoc / "notes.txt")
        encoded = _count_image_records(monkeypatch, stub)
        res = await indexer.score_texts_paths(
            paths=[red, blue, green, adhoc_red, notes, missing], texts=texts
        )
        assert res["scoring_mode"] == axis["scoring_mode"] == "maxsim"
        assert (res["layout_space_id"], res["dim"]) == (axis["layout_space_id"], axis["dim"])
        # Same content, same score; the changed green now scores as the blue it shows.
        assert res["scores"] == {
            red: axis["scores"][red],
            blue: axis["scores"][blue],
            green: axis["scores"][blue],
            adhoc_red: axis["scores"][red],
        }
        assert list(res["scores"]) == [red, blue, green, adhoc_red]  # in request order
        assert set(res["errors"]) == {notes, missing}
        assert "only images" in res["errors"][notes]
        assert encoded[0] == 2  # green and the ad-hoc red, not the indexed paths
        _assert_unit_scores(res["scores"], len(texts))

        # Touched but unchanged: the content hash shows its record still holds.
        import os

        st = os.stat(blue)
        os.utime(blue, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
        touched = await indexer.score_texts_paths(paths=[blue], texts=texts)
        assert touched["scores"] == {blue: axis["scores"][blue]} and touched["errors"] == {}

        # A chunk where every path errors, and one with no texts, still report MaxSim.
        only_errors = await indexer.score_texts_paths(paths=[missing], texts=texts)
        assert only_errors["scoring_mode"] == "maxsim"
        assert only_errors["scores"] == {} and set(only_errors["errors"]) == {missing}
        no_texts = await indexer.score_texts_paths(paths=[red, adhoc_red], texts=[])
        assert no_texts["scoring_mode"] == "maxsim"
        assert no_texts["scores"] == {red: [], adhoc_red: []}
        assert encoded[0] == 2
    finally:
        store.close()


@pytest.mark.asyncio
async def test_maxsim_ad_hoc_image_scores_as_it_will_once_indexed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#91: an ad-hoc image is encoded once, scores the same on the next call from the
    content-addressed cache, and scores then what ``score_texts`` gives it once indexed."""
    adhoc = tmp_path / "adhoc"
    _colour_images(adhoc, ["red", "blue", "green"])
    paths = [str(adhoc / f"{n}.png") for n in ("red", "blue", "green")]
    texts = ["red", "green blue", "blue red green"]
    stub = _MaxSimAxisStub()
    store, indexer = _maxsim_indexer(tmp_path, stub)
    try:
        encoded = _count_image_records(monkeypatch, stub)
        first = await indexer.score_texts_paths(paths=paths, texts=texts)
        assert first["scoring_mode"] == "maxsim" and first["errors"] == {}
        assert list(first["scores"]) == paths and encoded[0] == 3
        _assert_unit_scores(first["scores"], len(texts))
        assert first["scores"][paths[0]][0] > first["scores"][paths[1]][0]  # the axis spreads

        again = await indexer.score_texts_paths(paths=paths, texts=texts)
        assert again["scores"] == first["scores"] and encoded[0] == 3

        assert (await indexer.index_folders([str(adhoc)]))["indexed"] == 3
        axis = await indexer.score_texts(roots=[str(adhoc)], texts=texts)
        assert axis["scores"] == first["scores"]
        indexed = await indexer.score_texts_paths(paths=paths, texts=texts)
        assert indexed["scores"] == first["scores"]
    finally:
        store.close()


@pytest.mark.asyncio
async def test_maxsim_concurrent_calls_encode_an_ad_hoc_image_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A call that arrives while another encodes the same ad-hoc image, such as a client's
    retry after its timeout, waits for that encode and reads its cached records."""
    adhoc = tmp_path / "adhoc"
    _colour_images(adhoc, ["red"])
    stub = _MaxSimAxisStub()
    store, indexer = _maxsim_indexer(tmp_path, stub)
    try:
        encoded = _count_image_records(monkeypatch, stub)
        call = indexer.score_texts_paths(paths=[str(adhoc / "red.png")], texts=["red"])
        first, second = await asyncio.gather(
            call, indexer.score_texts_paths(paths=[str(adhoc / "red.png")], texts=["red"])
        )
        assert first == second and first["errors"] == {} and encoded[0] == 1
    finally:
        store.close()


@pytest.mark.asyncio
async def test_maxsim_score_texts_reports_files_without_records_under_errors(
    tmp_path: Path,
) -> None:
    """A file with only a mean vector is never scored by mean-vector cosine in a MaxSim reply."""
    root = tmp_path / "media"
    _colour_images(root, ["red", "blue"])
    stub = _MaxSimAxisStub()
    store, indexer = _maxsim_indexer(tmp_path, stub)
    try:
        assert (await indexer.index_folders([str(root)]))["indexed"] == 2
        blue = str(root / "blue.png")
        with store._conn:
            store._conn.execute(
                "UPDATE unit_vectors SET multi_vector_blob = NULL WHERE path = ?", (blue,)
            )
        res = await indexer.score_texts(roots=[str(root)], texts=["blue"])
        assert res["scoring_mode"] == "maxsim"
        assert set(res["scores"]) == {str(root / "red.png")}
        assert set(res["errors"]) == {blue}
        empty = await indexer.score_texts(roots=[str(root)], texts=[])
        assert empty["scoring_mode"] == "maxsim"
        assert empty["scores"] == {str(root / "red.png"): []} and set(empty["errors"]) == {blue}
        paths = await indexer.score_texts_paths(paths=[blue], texts=["blue"])
        assert paths["scores"] == {} and set(paths["errors"]) == {blue}
    finally:
        store.close()


@pytest.mark.asyncio
async def test_maxsim_flag_leaves_score_paths_and_other_backends_on_vector_scoring(
    tmp_path: Path,
) -> None:
    """``score_paths`` keeps the backend's own vector scoring, and a backend without the
    flag (here the hybrid wrapper around the same stub) keeps it for text axes too."""
    root = tmp_path / "media"
    _colour_images(root, ["red", "blue"])
    stub = _MaxSimAxisStub()
    store, indexer = _maxsim_indexer(tmp_path, stub)
    try:
        await indexer.index_folders([str(root)])
        expected_mode, _ = stub.score_texts_against_vectors({}, ["red"])
        res = await indexer.score_paths([str(root / "red.png")], ["red"])
        assert res["scoring_mode"] == expected_mode != "maxsim"
    finally:
        store.close()

    hybrid = HybridLayoutRetrievalBackend(
        retrieval_backend=_MaxSimAxisStub(),
        layout_backend=StubImageBackend(dim=64, model_id="layout-stub"),
    )
    store, indexer = _maxsim_indexer(tmp_path / "hybrid", hybrid)
    try:
        await indexer.index_folders([str(root)])
        axis = await indexer.score_texts(roots=[str(root)], texts=["red"])
        assert axis["scoring_mode"] == expected_mode
        paths = await indexer.score_texts_paths(paths=[str(root / "red.png")], texts=["red"])
        assert paths["scoring_mode"] == expected_mode
    finally:
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("maxsim", "cmd", "read"),
    [
        (True, "score_texts", "load_unit_scoring_rows"),
        (False, "score_texts", "load_vectors"),
        (True, "score_texts_paths", "get_file_units_with_vectors"),
        (False, "score_texts_paths", "get_ephemeral_vectors"),
    ],
)
async def test_hello_answers_while_a_text_axis_reads_the_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, maxsim: bool, cmd: str, read: str
) -> None:
    """#96: a text axis reads the store off the event loop, so ``hello`` and ``status``
    answer while that read is held up, and the axis then replies as it would have.

    The requests are dispatched concurrently, as from two connections: one connection's
    requests are served one after another."""
    root = tmp_path / "media"
    _colour_images(root, ["red", "blue"])
    backend = _MaxSimAxisStub() if maxsim else _VisualStub()
    store, indexer = _maxsim_indexer(tmp_path, backend)
    server = MediaIndexServer(indexer, tmp_path / "media-index.sock")
    try:
        assert (await indexer.index_folders([str(root)]))["indexed"] == 2
        scope = (
            {"roots": [str(root)]} if cmd == "score_texts" else {"paths": [str(root / "red.png")]}
        )
        request = {"cmd": cmd, "texts": ["red", "blue"], **scope}
        expected = await server.dispatch(request)
        assert expected["scores"] and not expected["errors"]

        started, release, returned = threading.Event(), threading.Event(), threading.Event()
        original = getattr(MediaIndexStore, read)

        def held_read(self: MediaIndexStore, *args: Any, **kwargs: Any) -> Any:
            started.set()
            release.wait(timeout=10)
            try:
                return original(self, *args, **kwargs)
            finally:
                returned.set()

        monkeypatch.setattr(MediaIndexStore, read, held_read)
        axis = asyncio.ensure_future(server.dispatch(request))
        try:
            while not started.is_set():
                await asyncio.sleep(0.001)
            hello = await server.dispatch({"cmd": "hello"})
            status = await server.dispatch({"cmd": "status"})
            answered_during_read = not returned.is_set()
        finally:
            release.set()
            reply = await axis
        assert answered_during_read
        assert hello["protocol_version"] and "gpu" in status
        assert reply == expected
    finally:
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("maxsim", [True, False])
async def test_score_texts_paths_lists_unresolvable_paths_under_errors(
    tmp_path: Path, maxsim: bool
) -> None:
    """A path that cannot be resolved (an unknown user's ``~``, a NUL byte) goes under
    ``errors`` alone; it used to fail the whole request."""
    root = tmp_path / "media"
    _colour_images(root, ["red"])
    store, indexer = _maxsim_indexer(tmp_path, _MaxSimAxisStub() if maxsim else _VisualStub())
    try:
        assert (await indexer.index_folders([str(root)]))["indexed"] == 1
        red = str(root / "red.png")
        bad = ["~no-such-user-9360/red.png", str(tmp_path / "a\x00b.png")]
        res = await indexer.score_texts_paths(paths=[red, *bad], texts=["red"])
        assert list(res["scores"]) == [red] and set(res["errors"]) == set(bad)
    finally:
        store.close()


def test_gated_axis_scores_skip_units_of_another_dimension() -> None:
    """A file whose only units have another dimension than the query is not scored."""
    from media_index.indexer import _gated_axis_scores

    rng = np.random.default_rng(3)
    query = {"general": (l2_normalize_rows(rng.standard_normal((3, 64))), np.ones(3))}
    rec64 = record_from_unit_vectors(rng.standard_normal((4, 64)))
    rec32 = record_from_unit_vectors(rng.standard_normal((4, 32)))
    scores, errors = _gated_axis_scores(
        [query], {"a": [("a#image=0", rec64), ("a#x=1", rec32)], "b": [("b#image=0", rec32)]}
    )
    assert list(scores) == ["a"] and 0.0 <= scores["a"][0] <= 1.0
    assert list(errors) == ["b"]


class _SegmentBatchStub(_VisualStub):
    """``_VisualStub`` with OmniEVIE's per-segment batch call (media-index#84); it records the
    number of segments of each call and fails any per-segment call."""

    def __init__(self) -> None:
        super().__init__()
        self.segment_calls: list[int] = []

    def encode_video_segments_multi_vector(
        self, segments: Sequence[Sequence[object]], *, device: str = "cpu"
    ) -> list[MultiVectorRecord]:
        assert all(segments), "a frameless segment reached the backend"
        self.segment_calls.append(len(segments))
        return [self._colour_record(frames[0]) for frames in segments]

    def encode_video_multi_vector(
        self, segments: Sequence[Sequence[object]], *, device: str = "cpu"
    ) -> MultiVectorRecord:
        raise AssertionError("segments go to the backend in batches")


def _lavfi_clip(path: Path, spans: Sequence[tuple[str, int]]) -> None:
    """A 64x48 clip of solid colours, each ``(name, seconds)`` long, one after another."""
    import shutil
    import subprocess

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg required")
    sources = []
    for name, seconds in spans:
        r, g, b = _VisualStub.COLOURS[name]
        sources += ["-f", "lavfi", "-i", f"color=c=0x{r:02x}{g:02x}{b:02x}:s=64x48:d={seconds}"]
    inputs = "".join(f"[{i}]" for i in range(len(spans)))
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            *sources,
            "-filter_complex",
            f"{inputs}concat=n={len(spans)}:v=1:a=0",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )


@pytest.mark.asyncio
async def test_indexer_encodes_a_videos_segments_in_bounded_batches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """media-index#84: a video's segments reach the backend together, so it can pool one
    segment while the next runs on the GPU, in calls of a bounded number of segments, so a
    cancelled index run waits for one call at most. Each segment unit keeps its own record."""
    from PIL import Image

    from media_index import indexer as indexer_module

    monkeypatch.setattr(indexer_module, "_VIDEO_SEGMENTS_PER_CALL", 2)
    segment_frames = indexer_module._segment_frames

    def frameless_second(seg: Any) -> list[Any]:
        return [] if seg.unit_index == 1 else segment_frames(seg)

    monkeypatch.setattr(indexer_module, "_segment_frames", frameless_second)
    root = tmp_path / "media"
    root.mkdir()
    clip = root / "clip.mp4"
    _lavfi_clip(clip, [("red", 60), ("green", 60), ("blue", 60), ("green", 30)])
    store = MediaIndexStore(tmp_path / "index.db")
    stub = _SegmentBatchStub()
    gpu = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=stub.unload_gpu,
        is_gpu_resident=lambda: False,
        supports_gpu=False,
    )
    indexer = MediaIndexer(store=store, backend=stub, gpu=gpu)
    try:
        res = await indexer.index_folders([str(root)])
        assert res["indexed"] == 1, res
        rows = store.load_unit_vectors(layout_space_id=stub.layout_space_id("mean"))
        vseg = sorted((r for r in rows if "#vseg=" in r.unit_id), key=lambda r: r.unit_id)
        assert [r.unit_id.rsplit("=", 1)[1] for r in vseg] == ["0", "1", "2", "3"]

        def record(name: str) -> bytes:
            image = Image.new("RGB", (64, 48), _VisualStub.COLOURS[name])
            return stub._colour_record(image).to_bytes()

        # Segment 1 has no frames to encode: it keeps no record, and the others their own.
        assert [r.multi_vector_blob for r in vseg] == [
            record("red"),
            None,
            record("blue"),
            record("green"),
        ]
        assert stub.segment_calls == [1, 2]  # segments 0-1 and 2-3, without the frameless one
        assert stub.video_calls == 0
    finally:
        store.close()


def test_hybrid_backend_batches_segments_when_its_retrieval_backend_can() -> None:
    """The wrapper passes a video's segments to the retrieval backend in one call when it has
    the batch call, one call per segment when it has only ``encode_video_multi_vector``, and
    gives no records when it has neither."""
    from PIL import Image as PILImage

    segments = [
        [PILImage.new("RGB", (8, 8), (0, 255, 0))],
        [PILImage.new("RGB", (8, 8), (255, 0, 0))],
    ]
    layout = StubImageBackend(dim=64, model_id="layout-stub")
    batching = _SegmentBatchStub()
    hybrid = HybridLayoutRetrievalBackend(retrieval_backend=batching, layout_backend=layout)

    def blobs(records: list[MultiVectorRecord | None]) -> list[bytes | None]:
        return [None if r is None else r.to_bytes() for r in records]

    records = blobs(hybrid.encode_video_segments_multi_vector(segments))
    assert batching.segment_calls == [2]
    assert None not in records and records[0] != records[1]
    single = _VisualStub()
    per_segment = HybridLayoutRetrievalBackend(retrieval_backend=single, layout_backend=layout)
    assert blobs(per_segment.encode_video_segments_multi_vector(segments)) == records
    assert single.video_calls == 2
    plain = HybridLayoutRetrievalBackend(
        retrieval_backend=MultiVectorStubBackend(dim=64), layout_backend=layout
    )
    assert plain.encode_video_segments_multi_vector(segments) == [None, None]


def _record_column_reads(
    store: MediaIndexStore, monkeypatch: pytest.MonkeyPatch
) -> set[tuple[str, str]]:
    """Collect the (table, column) pairs the store's statements read from now on, on its own
    connection and on its read views'. The authorizer runs as a statement is prepared, so
    this sees each new statement once."""
    reads: set[tuple[str, str]] = set()

    def authorize(action: int, table: str | None, column: str | None, *_: str | None) -> int:
        if action == sqlite3.SQLITE_READ and table:
            reads.add((table, column or ""))
        return sqlite3.SQLITE_OK

    store._conn.set_authorizer(authorize)
    read_view = store.read_view

    @contextlib.contextmanager
    def recorded_read_view() -> Iterator[MediaIndexStore]:
        with read_view() as view:
            view._conn.set_authorizer(authorize)
            yield view

    monkeypatch.setattr(store, "read_view", recorded_read_view)
    return reads


@pytest.mark.asyncio
async def test_maxsim_score_texts_reads_no_unit_text_or_file_vector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#92: a whole-index text axis reads each unit's multi-vector and the indexed paths, not
    the units' text or the files' vector blobs, which it never uses."""
    root = tmp_path / "media"
    _colour_images(root, ["red", "blue"])
    stub = _MaxSimAxisStub()
    store, indexer = _maxsim_indexer(tmp_path, stub)
    try:
        assert (await indexer.index_folders([str(root)]))["indexed"] == 2
        reads = _record_column_reads(store, monkeypatch)
        res = await indexer.score_texts(roots=[str(root)], texts=["red"])
        assert list(res["scores"]) == [str(root / "blue.png"), str(root / "red.png")]  # in order
        assert ("unit_vectors", "multi_vector_blob") in reads  # the recorder is wired
        unused = {("units", c) for c in ("text", "transcript", "caption", "features_json")}
        assert not reads & (unused | {("file_vectors", "vector_blob")})
    finally:
        store.close()


@pytest.mark.asyncio
async def test_search_reads_unit_text_only_for_the_hits_it_returns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#92: ``search`` ranks units without reading their text, then reads the snippets of the
    hits it returns. A unit deleted between the two keeps its hit, without a snippet."""
    root = tmp_path / "media"
    _colour_images(root, ["red", "blue", "green"])
    stub = _MaxSimAxisStub()
    store, indexer = _maxsim_indexer(tmp_path, stub)
    try:
        assert (await indexer.index_folders([str(root)]))["indexed"] == 3
        red, blue = str(root / "red.png"), str(root / "blue.png")
        with store._conn:
            store._conn.execute(
                "UPDATE units SET text = ? WHERE path = ?", ("  red " + "r" * 300, red)
            )
            store._conn.execute("UPDATE units SET text = 'blue' WHERE path = ?", (blue,))
        reads = _record_column_reads(store, monkeypatch)
        unit_texts = store.unit_texts
        asked: list[list[str]] = []
        read_before_snippets: list[set[tuple[str, str]]] = []

        def texts_of_returned_hits(unit_ids: Iterable[str]) -> dict[str, str]:
            asked.append(list(unit_ids))
            read_before_snippets.append(set(reads))
            return unit_texts(asked[-1])

        monkeypatch.setattr(store, "unit_texts", texts_of_returned_hits)
        top = (await indexer.search(query="red", mode="semantic", limit=1))["hits"]
        assert [hit["path"] for hit in top] == [red]
        assert top[0]["snippet"] == ("  red " + "r" * 300)[:220].strip()
        assert [len(ids) for ids in asked] == [1]
        assert ("units", "text") not in read_before_snippets[0]
        assert ("unit_vectors", "multi_vector_blob") in reads  # the recorder is wired

        encode_texts = stub.encode_texts

        def encode_while_blue_is_dropped(*args: object, **kwargs: object) -> object:
            with contextlib.closing(sqlite3.connect(tmp_path / "index.db")) as other, other:
                other.execute("DELETE FROM units WHERE path = ?", (blue,))
            return encode_texts(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(stub, "encode_texts", encode_while_blue_is_dropped)
        hits = (await indexer.search(query="red", mode="semantic"))["hits"]
        by_path = {hit["path"]: hit for hit in hits}
        assert set(by_path) == {red, blue, str(root / "green.png")}
        assert by_path[blue]["snippet"] is None
        assert by_path[red]["snippet"] == top[0]["snippet"]
    finally:
        store.close()
