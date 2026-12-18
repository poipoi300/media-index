"""CPU tests for the OmniEVIE record packing, gated noise-floor MaxSim and length batching.

The real-weight GPU checks live in ``tests/test_omnievie_gpu.py``.
"""

from __future__ import annotations

import io
import itertools
import multiprocessing
import os
import re
import signal
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from multiprocessing.synchronize import Event as SpawnEvent
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from media_index.multivector import (
    DEFAULT_MAX_CENTROIDS,
    OMNIEVIE_NOISE_BETA,
    OMNIEVIE_NOISE_THETA,
    ThreeStageMultiVectorIndex,
    gated_noise_floor_maxsim,
    l2_normalize_rows,
    record_from_unit_vectors,
)
from media_index.omnievie_backend import (
    OMNIEVIE_BASE_VRAM_MIB,
    OMNIEVIE_VISUAL_MIB_PER_TOKEN,
    OmniEVIE4BBackend,
    _length_sorted_batches,
    image_batch_token_budget,
)
from omnievie_fakes import (
    CRASH,
    IMAGE_TOKEN_ID,
    FakeArray,
    FakeWorkerKit,
    fake_inputs,
    tag_record,
    tag_rows,
)

SPAWN = multiprocessing.get_context("spawn")


def _unit(rng: np.random.Generator, n: int, d: int = 64) -> np.ndarray:
    return l2_normalize_rows(rng.standard_normal((n, d)).astype(np.float32))


def _official_score(q: np.ndarray, w: np.ndarray, d: np.ndarray) -> float:
    """Official OmniEVIE stage-3 score: sum_l w_l * boost(max_k <q_l, d_k>)."""
    best = (q @ d.T).max(axis=1)
    boosted = best + OMNIEVIE_NOISE_BETA * np.maximum(best - OMNIEVIE_NOISE_THETA, 0.0)
    return float(w @ boosted)


def test_record_from_unit_vectors_matches_official_packing() -> None:
    vecs = _unit(np.random.default_rng(0), 37)
    rec = record_from_unit_vectors(vecs)
    expected_codes = np.clip(np.rint(vecs * 127.0), -127, 127).astype(np.int8)
    np.testing.assert_array_equal(rec.centroids_i8, expected_codes)
    np.testing.assert_array_equal(
        rec.signs_packed, np.packbits((expected_codes > 0).astype(np.uint8), axis=1)
    )
    mean = vecs.mean(axis=0)
    np.testing.assert_allclose(rec.mean_f32, mean / np.linalg.norm(mean), atol=1e-6)


def test_record_from_unit_vectors_rejects_empty_and_over_budget() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        record_from_unit_vectors(np.zeros((0, 64), dtype=np.float32))
    with pytest.raises(ValueError, match="budget"):
        record_from_unit_vectors(_unit(np.random.default_rng(1), DEFAULT_MAX_CENTROIDS + 1))


def test_gated_maxsim_is_official_score_over_a_per_query_constant() -> None:
    rng = np.random.default_rng(2)
    q = _unit(rng, 9)
    w = rng.uniform(0.1, 2.0, 9).astype(np.float32)
    docs = [_unit(rng, int(rng.integers(1, 40))) for _ in range(25)]
    docs.append(np.vstack([q[:5], _unit(rng, 3)]))  # strong partial match scores high
    ours = [gated_noise_floor_maxsim(q, w, d) for d in docs]
    official = [_official_score(q, w, d) for d in docs]
    scale = float(w.sum()) * (1.0 + OMNIEVIE_NOISE_BETA * (1.0 - OMNIEVIE_NOISE_THETA))
    np.testing.assert_allclose(ours, np.clip(np.array(official) / scale, 0.0, 1.0), rtol=1e-5)
    assert np.argsort(ours, kind="stable").tolist() == np.argsort(official, kind="stable").tolist()


def test_gated_maxsim_bounds() -> None:
    rng = np.random.default_rng(3)
    q = _unit(rng, 4)
    w = np.ones(4, dtype=np.float32)
    assert gated_noise_floor_maxsim(q, w, q) == pytest.approx(1.0, abs=1e-6)
    eye = np.eye(64, dtype=np.float32)[:4]
    opposite = -eye.sum(axis=0, keepdims=True) / 2.0  # every query token at cosine -0.5
    assert gated_noise_floor_maxsim(eye, w, opposite) == 0.0  # clipped below at 0
    assert gated_noise_floor_maxsim(q, w[:3], q) == 0.0  # weight / token count mismatch


def test_three_stage_search_with_weights_ranks_like_brute_force_gated_scorer() -> None:
    rng = np.random.default_rng(4)
    index = ThreeStageMultiVectorIndex()
    docs = {f"doc-{i}": _unit(rng, int(rng.integers(4, 30))) for i in range(60)}
    for uid, vecs in docs.items():
        index.add(uid, record_from_unit_vectors(vecs))
    q = docs["doc-17"][:6] + 0.05 * rng.standard_normal((6, 64)).astype(np.float32)
    q = l2_normalize_rows(q)
    w = rng.uniform(0.2, 1.5, 6).astype(np.float32)
    hits = index.search(q, top_k=10, shortlist_k=60, rerank_k=60, query_weights=w)
    brute = sorted(
        (
            (
                uid,
                gated_noise_floor_maxsim(q, w, record_from_unit_vectors(v).dequantized_centroids()),
            )
            for uid, v in docs.items()
        ),
        key=lambda t: (-t[1], t[0]),
    )[:10]
    assert [h[0] for h in hits] == [b[0] for b in brute]
    assert hits[0][0] == "doc-17"
    np.testing.assert_allclose([h[1] for h in hits], [b[1] for b in brute], rtol=1e-5)


@pytest.mark.parametrize("seed", range(5))
def test_length_sorted_batches_partition_and_budgets(seed: int) -> None:
    rng = np.random.default_rng(seed)
    lengths = rng.integers(1, 3000, 200).tolist()
    lengths[7] = 50_000  # longer than the token budget alone: must still get its own batch
    batches = _length_sorted_batches(lengths, max_batch_size=8, max_batch_tokens=16384)
    flat = [i for b in batches for i in b]
    assert sorted(flat) == list(range(len(lengths)))
    assert [lengths[i] for i in flat] == sorted(lengths)
    for b in batches:
        assert 1 <= len(b) <= 8
        assert len(b) == 1 or len(b) * max(lengths[i] for i in b) <= 16384
    assert [7] in batches


def test_length_sorted_batches_empty() -> None:
    assert _length_sorted_batches([], max_batch_size=8, max_batch_tokens=100) == []


@pytest.mark.parametrize(
    ("peak_vram_mib", "max_batch_tokens", "expected"),
    [
        (-100, 16384, 1),
        (0, 16384, 1),
        (OMNIEVIE_BASE_VRAM_MIB - 1, 16384, 1),
        (OMNIEVIE_BASE_VRAM_MIB, 16384, 1),
        (12288, 16384, 3200),
        (16384, 16384, 8320),
        (22835, 16384, 16383),
        (22836, 16384, 16384),
        (24576, 16384, 16384),
        (24576, 4096, 4096),
        (24576, 0, 1),
    ],
)
def test_image_batch_token_budget_derives_from_vram_budget(
    peak_vram_mib: int, max_batch_tokens: int, expected: int
) -> None:
    assert image_batch_token_budget(peak_vram_mib, max_batch_tokens=max_batch_tokens) == expected


def test_image_batch_token_budget_is_monotone_in_vram_budget() -> None:
    budgets = [
        image_batch_token_budget(vram, max_batch_tokens=16384) for vram in range(8192, 26625, 512)
    ]
    assert budgets == sorted(budgets)
    assert budgets[0] == 1
    assert budgets[-1] == 16384
    assert OMNIEVIE_VISUAL_MIB_PER_TOKEN > 0.0


@pytest.mark.parametrize(
    ("peak_vram_mib", "size", "expected"),
    [
        # Default 12 GiB budget: small photos keep bs=8, all 7 bakeoff page sizes run bs=1.
        (12288, (500, 375), 8),
        (12288, (500, 333), 8),
        (12288, (256, 64), 8),
        (12288, (640, 480), 8),
        (12288, (1386, 1969), 1),
        (12288, (1386, 1970), 1),
        (12288, (1387, 1970), 1),
        (12288, (1653, 2339), 1),
        (12288, (1654, 2339), 1),
        (12288, (2339, 1654), 1),
        (12288, (1700, 2200), 1),
        (12288, (4000, 6000), 1),
        # 16 GiB coexistence budget (8,320 visual tokens): bs=2..3 on pages, bs=8 on photos.
        (16384, (500, 375), 8),
        (16384, (1387, 1970), 3),
        (16384, (1700, 2200), 2),
        (16384, (1654, 2339), 2),
        (16384, (2339, 1654), 2),
        (16384, (4000, 6000), 2),
        # Large VRAM budget hits the max_batch_tokens=16384 ceiling.
        (24576, (1387, 1970), 6),
        (24576, (1700, 2200), 4),
        (24576, (4000, 6000), 4),
        # Tight/zero/negative VRAM budgets floor safely at bs=1.
        (9728, (500, 375), 1),
        (0, (1700, 2200), 1),
        (-512, (1700, 2200), 1),
        # Non-32-aligned small image stays at bs=8 under default budget.
        (12288, (33, 33), 8),
    ],
)
def test_image_batch_limit_respects_vram_and_token_budget(
    peak_vram_mib: int, size: tuple[int, int], expected: int
) -> None:
    backend = OmniEVIE4BBackend(
        max_batch_size=8,
        max_batch_tokens=16384,
        max_image_tokens=4096,
        peak_vram_mib=peak_vram_mib,
    )
    assert backend._image_batch_limit(*size) == expected


def test_default_constructor_pins_page_limit_to_12gib_budget() -> None:
    """Default OmniEVIE4BBackend() enforces bs=1 on pages and bs=8 on small photos."""
    backend = OmniEVIE4BBackend()
    assert backend.peak_vram_mib == 12288
    assert backend._image_batch_limit(1700, 2200) == 1
    assert backend._image_batch_limit(1654, 2339) == 1
    assert backend._image_batch_limit(1387, 1970) == 1
    assert backend._image_batch_limit(500, 375) == 8


def test_image_batch_limit_respects_lower_max_batch_tokens_and_clamps_inputs() -> None:
    # Explicit lower max_batch_tokens still caps even when peak_vram_mib is generous.
    capped = OmniEVIE4BBackend(
        max_batch_size=8, max_batch_tokens=4096, max_image_tokens=4096, peak_vram_mib=32768
    )
    assert capped._image_batch_limit(1700, 2200) == 1
    assert capped._image_batch_limit(500, 375) == 8

    # Smaller max_image_tokens (e.g. 1024) scales the page batch limit up inside 12 GiB.
    cap_1024 = OmniEVIE4BBackend(
        max_batch_size=8, max_batch_tokens=16384, max_image_tokens=1024, peak_vram_mib=12288
    )
    assert cap_1024._image_batch_limit(1700, 2200) == 3

    # Non-positive peak_vram_mib and max_image_tokens clamp safely without disabling budgeting.
    clamped = OmniEVIE4BBackend(
        max_batch_size=8, max_batch_tokens=16384, max_image_tokens=0, peak_vram_mib=-100
    )
    assert clamped.peak_vram_mib == 0
    assert clamped._image_batch_limit(1700, 2200) == 1


_FakeArray = FakeArray


class _FakeImageModel:
    """OmniEVIE stand-in for image batches: each image becomes 4 visual tokens whose first
    dimension is the image's red channel, so tests can tell which image a token set came from.

    ``before_run(batch_index)`` runs at the start of each forward pass, and
    ``before_preprocess(batch_index)`` at the start of each batch's preprocessing.
    """

    image_token_id = IMAGE_TOKEN_ID

    def __init__(
        self,
        before_run: Callable[[int], None] | None = None,
        before_preprocess: Callable[[int], None] | None = None,
    ) -> None:
        self.processor = self
        self.batches: list[tuple[tuple[int, int], int]] = []
        self.batch_tags: list[list[int]] = []
        self._before_run = before_run
        self._before_preprocess = before_preprocess

    def document_images(self, images: list[Image.Image]) -> dict[str, Any]:
        if self._before_preprocess is not None:
            self._before_preprocess(len(self.batches))
        sizes = {im.size for im in images}
        assert len(sizes) == 1, f"mixed sizes in one forward batch: {sizes}"
        tags = [int(np.asarray(im)[0, 0, 0]) for im in images]
        batch = len(self.batches)
        self.batches.append((images[0].size, len(images)))
        self.batch_tags.append(tags)
        return fake_inputs(tags, batch)

    def _run(self, enc: dict[str, Any]) -> _FakeArray:
        # The batch travels in ``enc``: the next batch may already be preprocessed.
        if self._before_run is not None:
            self._before_run(enc["_batch"])
        tags: np.ndarray = enc["_tags"]
        out = np.zeros((len(tags), 6, 4), dtype=np.float32)
        out[:, :, 0] = tags[:, None]
        return _FakeArray(out)


def _fake_backend(model: _FakeImageModel, **kwargs: Any) -> OmniEVIE4BBackend:
    backend = OmniEVIE4BBackend(max_batch_size=8, max_batch_tokens=16384, allow_gpu=False, **kwargs)
    backend._model = model
    backend._device_loaded = "gpu"
    return backend


def test_image_token_batches_enforces_vram_page_limit_and_preserves_order() -> None:
    """Verify actual batch splitting on mixed-size pages + photos without loading CUDA/torch."""

    def run_with_vram(peak_vram_mib: int) -> tuple[list[tuple[tuple[int, int], int]], list[float]]:
        model = _FakeImageModel()
        backend = _fake_backend(model, max_image_tokens=4096, peak_vram_mib=peak_vram_mib)
        # Interleave 9 small photos (500x375) with mixed document pages.
        specs: list[tuple[int, int, int]] = [
            (1700, 2200, 10),
            (500, 375, 20),
            (1654, 2339, 30),
            (1387, 1970, 40),
            (1700, 2200, 50),
            (1387, 1970, 60),
            (1654, 2339, 70),
            (1387, 1970, 80),
            (1387, 1970, 90),
            *[(500, 375, 100 + i) for i in range(8)],
        ]
        out = backend._image_token_batches(_tagged_images(specs), device="gpu")
        recovered_tags = [float(tok.numpy()[0, 0]) for tok, _ in out]
        assert recovered_tags == [float(tag) for _, _, tag in specs]
        return model.batches, recovered_tags

    batches_12g, _ = run_with_vram(12288)
    page_batches_12g = [n for sz, n in batches_12g if sz != (500, 375)]
    photo_batches_12g = [n for sz, n in batches_12g if sz == (500, 375)]
    assert page_batches_12g == [1] * 8  # every document page runs bs=1 at 12 GiB
    assert photo_batches_12g == [8, 1]  # 9 photos batch as 8 + 1

    batches_16g, _ = run_with_vram(16384)
    by_size_16g: dict[tuple[int, int], list[int]] = {}
    for sz, n in batches_16g:
        by_size_16g.setdefault(sz, []).append(n)
    assert by_size_16g[(500, 375)] == [8, 1]
    assert by_size_16g[(1700, 2200)] == [2]
    assert by_size_16g[(1654, 2339)] == [2]
    assert by_size_16g[(1387, 1970)] == [3, 1]


def test_image_sizes_whose_old_bucket_keys_collide_never_share_a_forward_pass() -> None:
    """601x100 and 600x100103 both have the key ``w * 100_003 + h`` = 60,101,903, which put a
    tall strip and a small photo in one padded batch. Each size now runs on its own."""
    model = _FakeImageModel()
    backend = _fake_backend(model)
    specs = [(601, 100, 10), (600, 100_103, 20), (601, 100, 30)]
    out = backend._image_token_batches(_tagged_images(specs), device="gpu")
    assert [float(tok.numpy()[0, 0]) for tok, _ in out] == [10.0, 20.0, 30.0]
    assert sorted(model.batch_tags) == [[10, 30], [20]]


def _fake_pooling(
    monkeypatch: pytest.MonkeyPatch, pool: Callable[[_FakeArray, list[int]], _FakeArray]
) -> None:
    """Install ``pool`` as ``omnievie.pooling.image`` (the CPU test env has no omnievie)."""
    import sys

    monkeypatch.setitem(
        sys.modules, "omnievie", SimpleNamespace(pooling=SimpleNamespace(image=pool))
    )


def _tag_of(tokens: _FakeArray) -> int:
    return int(tokens.numpy()[0, 0])


def _tag_pool(tokens: _FakeArray, grid: list[int]) -> _FakeArray:
    """Deterministic stand-in for ST-HAC pooling: unit rows that depend on the image's tag."""
    assert grid == [1, 4, 4]
    return _FakeArray(tag_rows(_tag_of(tokens)))


def _tagged_images(specs: list[tuple[int, int, int]]) -> list[Image.Image]:
    return [Image.new("RGB", (w, h), color=(tag, 0, 0)) for w, h, tag in specs]


MIXED_SPECS: list[tuple[int, int, int]] = [
    (1700, 2200, 10),
    (500, 375, 20),
    (1654, 2339, 30),
    (1700, 2200, 50),
    *[(500, 375, 100 + i) for i in range(9)],
    (1387, 1970, 60),
]


def test_ward_pooling_overlaps_the_next_forward_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    """media-index#65: batch N's pooling runs while batch N+1 is on the GPU. Forward N+1 waits
    for pooling N to start (pooling after every forward fails), and pooling N waits for forward
    N+1 to start (a forward that waits for the previous batch's pooling fails)."""
    pooling_started: dict[int, threading.Event] = {}
    forward_started: dict[int, threading.Event] = {}
    pool_threads: set[str] = set()

    def event(events: dict[int, threading.Event], key: int) -> threading.Event:
        with lock:
            return events.setdefault(key, threading.Event())

    def pool(tokens: _FakeArray, grid: list[int]) -> _FakeArray:
        pool_threads.add(threading.current_thread().name)
        batch = next(b for b, tags in enumerate(model.batch_tags) if _tag_of(tokens) in tags)
        event(pooling_started, batch).set()
        if batch < len(specs) - 1:
            assert event(forward_started, batch + 1).wait(timeout=5.0), (
                f"pooling of batch {batch} blocked forward {batch + 1}"
            )
        return _tag_pool(tokens, grid)

    def before_run(batch: int) -> None:
        event(forward_started, batch).set()
        if batch > 0:
            assert event(pooling_started, batch - 1).wait(timeout=5.0), (
                f"forward {batch} ran before batch {batch - 1} began pooling"
            )

    lock = threading.Lock()
    _fake_pooling(monkeypatch, pool)
    model = _FakeImageModel(before_run)
    backend = _fake_backend(model)
    specs = [(640, 480, 10), (800, 600, 20), (1024, 768, 30), (1280, 960, 40)]
    records = backend.encode_images_multi_vector(_tagged_images(specs))

    assert len(model.batches) == 4
    assert [r.to_bytes() for r in records] == [
        record_from_unit_vectors(
            _tag_pool(_FakeArray(np.full((4, 4), t)), [1, 4, 4]).numpy()
        ).to_bytes()
        for _, _, t in specs
    ]
    assert threading.current_thread().name not in pool_threads


def test_pipelined_records_and_batches_match_serial(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pipelining changes neither the forward batches nor any record, nor their order."""
    _fake_pooling(monkeypatch, _tag_pool)
    runs = {}
    for workers in (0, 1, 4):
        model = _FakeImageModel()
        records = _fake_backend(model, pool_workers=workers).encode_images_multi_vector(
            _tagged_images(MIXED_SPECS)
        )
        runs[workers] = (model.batch_tags, [r.to_bytes() for r in records])
    assert runs[1] == runs[0]
    assert runs[4] == runs[0]
    assert len(runs[0][1]) == len(MIXED_SPECS)
    # Default budget: pages run one per forward, the ten 500x375 photos as 8 + 2.
    assert sorted(len(tags) for tags in runs[0][0]) == [1, 1, 1, 1, 2, 8]


@pytest.mark.parametrize("workers", [0, 4])
def test_pooling_error_surfaces_after_every_job_has_stopped(
    monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    """A failed pooling job or forward pass raises only once no pooling job is still running."""
    lock = threading.Lock()
    active = [0]

    def slow_pool(tokens: _FakeArray, grid: list[int]) -> _FakeArray:
        with lock:
            active[0] += 1
        try:
            time.sleep(0.05)
            if _tag_of(tokens) == 50:
                raise ValueError("ward failed")
            return _tag_pool(tokens, grid)
        finally:
            with lock:
                active[0] -= 1

    _fake_pooling(monkeypatch, slow_pool)
    with pytest.raises(ValueError, match="ward failed"):
        _fake_backend(_FakeImageModel(), pool_workers=workers).encode_images_multi_vector(
            _tagged_images(MIXED_SPECS)
        )
    assert active[0] == 0

    def fail_third_forward(batch: int) -> None:
        if batch == 2:
            raise RuntimeError("forward failed")

    with pytest.raises(RuntimeError, match="forward failed"):
        _fake_backend(
            _FakeImageModel(fail_third_forward), pool_workers=workers
        ).encode_images_multi_vector(_tagged_images(MIXED_SPECS))
    assert active[0] == 0


def _png(tag: int, size: tuple[int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=(tag, 0, 0)).save(buf, format="PNG")
    return buf.getvalue()


def test_image_bytes_keep_per_file_errors_and_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """The serial path decodes on the calling thread; worker processes are tested below."""
    _fake_pooling(monkeypatch, _tag_pool)
    from media_index import omnievie_backend

    decode_threads: set[str] = set()
    from media_index.transformers_backend import decode_upright_rgb as real_decode

    def decode(raw: bytes) -> Image.Image:
        decode_threads.add(threading.current_thread().name)
        return real_decode(raw)

    monkeypatch.setattr(omnievie_backend, "decode_upright_rgb", decode)
    items = [
        ("a", _png(10, (640, 480))),
        ("broken", b"not an image"),
        ("b", _png(20, (800, 600))),
        ("c", _png(30, (640, 480))),
    ]
    model = _FakeImageModel()
    records, errors = _fake_backend(model, pool_workers=0).encode_image_bytes_with_records(items)
    assert list(records) == ["a", "b", "c"]
    assert list(errors) == ["broken"]
    expected = {
        key: record_from_unit_vectors(
            _tag_pool(_FakeArray(np.full((4, 4), tag)), [1, 4, 4]).numpy()
        ).to_bytes()
        for key, tag in (("a", 10), ("b", 20), ("c", 30))
    }
    assert {key: rec.to_bytes() for key, rec in records.items()} == expected
    assert decode_threads == {threading.current_thread().name}


def _wait(event: threading.Event | SpawnEvent, what: str) -> None:
    assert event.wait(timeout=5.0), what


def test_next_batch_preprocesses_while_the_gpu_runs_the_current_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """media-index#77: batch N+1's preprocessing runs during forward N. Forward N waits for
    preprocessing N+1 to start, and preprocessing N+1 waits for forward N to start, so the
    test fails unless they overlap."""
    _fake_pooling(monkeypatch, _tag_pool)
    lock = threading.Lock()
    preprocess_started: dict[int, threading.Event] = {}
    forward_started: dict[int, threading.Event] = {}
    prep_threads: set[str] = set()

    def event(events: dict[int, threading.Event], key: int) -> threading.Event:
        with lock:
            return events.setdefault(key, threading.Event())

    def before_preprocess(batch: int) -> None:
        prep_threads.add(threading.current_thread().name)
        event(preprocess_started, batch).set()
        if batch > 0:
            _wait(event(forward_started, batch - 1), f"preprocess {batch} ran before forward")

    def before_run(batch: int) -> None:
        event(forward_started, batch).set()
        if batch < len(specs) - 1:
            _wait(event(preprocess_started, batch + 1), f"forward {batch} blocked preprocess")

    specs = [(640, 480, 10), (800, 600, 20), (1024, 768, 30), (1280, 960, 40)]
    model = _FakeImageModel(before_run, before_preprocess)
    records = _fake_backend(model).encode_images_multi_vector(_tagged_images(specs))

    assert sorted(model.batch_tags) == [[10], [20], [30], [40]]
    assert [r.to_bytes() for r in records] == [
        record_from_unit_vectors(
            _tag_pool(_FakeArray(np.full((4, 4), t)), [1, 4, 4]).numpy()
        ).to_bytes()
        for _, _, t in specs
    ]
    assert threading.current_thread().name not in prep_threads


@pytest.mark.parametrize("workers", [0, 2])
def test_forward_batches_match_the_size_buckets_whatever_decodes_fail(
    monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    """Every image runs in the batch the #65 serial path gave it: same-size groups in input
    order, cut at each size's batch limit, after leaving out images that fail to decode."""
    _fake_pooling(monkeypatch, _tag_pool)
    small, page = (500, 375), (1700, 2200)  # limits 8 and 1 at the default budget
    sizes = [small, page, small, small, None, small, page, (640, 480), small, small]
    sizes += [small, small, None, small, small, (640, 480)]
    items = [
        (str(i), b"not an image" if size is None else _png(100 + i, size))
        for i, size in enumerate(sizes)
    ]
    model = _FakeImageModel()
    backend = _fake_backend(model, pool_workers=workers)
    kit = FakeWorkerKit(SPAWN)
    backend._worker_kit = kit
    try:
        records, errors = backend.encode_image_bytes_with_records(items)
    finally:
        backend._stop_workers()
    assert list(errors) == ["4", "12"]
    assert list(records) == [str(i) for i, size in enumerate(sizes) if size is not None]
    assert sorted(model.batch_tags if workers == 0 else kit.batch_tags) == sorted(
        [
            [100, 102, 103, 105, 108, 109, 110, 111],  # first eight 500x375, failures left out
            [113, 114],
            [101],
            [106],
            [107, 115],
        ]
    )


@contextmanager
def _worker_backend(
    model: _FakeImageModel, kit: FakeWorkerKit, workers: int = 2
) -> Iterator[OmniEVIE4BBackend]:
    """A fake backend whose raw images go to ``workers`` spawned processes running ``kit``."""
    backend = _fake_backend(model, pool_workers=workers)
    backend._worker_kit = kit
    try:
        yield backend
    finally:
        backend._stop_workers()


def _worker_pids() -> set[int]:
    return {p.pid for p in multiprocessing.active_children() if p.pid is not None}


# Mixed sizes, failed decodes, partial and full batches: 500x375 runs 8 per forward pass and
# 1700x2200 alone, at the default budget.
WORKER_SIZES: list[tuple[int, int] | None] = [
    (500, 375),
    (1700, 2200),
    (500, 375),
    None,
    (640, 480),
    *[(500, 375)] * 7,
    (1700, 2200),
    None,
    (640, 480),
]


def _worker_items(order: list[int] | None = None) -> list[tuple[str, bytes]]:
    items = [
        (str(i), b"not an image" if size is None else _png(100 + i, size))
        for i, size in enumerate(WORKER_SIZES)
    ]
    return [items[i] for i in order] if order is not None else items


def _without_addresses(errors: dict[str, str]) -> dict[str, str]:
    """Pillow names the buffer it read in its message, by memory address."""
    return {k: re.sub(r"0x[0-9a-f]+", "0x?", message) for k, message in errors.items()}


def test_raw_images_decode_preprocess_and_pool_in_worker_processes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """media-index#83: decode, preprocessing and Ward pooling of raw images run in worker
    processes with no GPU, not on threads that share the GPU thread's GIL; only the first
    image of a call is prepared on the calling thread, before any forward pass. The records,
    errors and forward batches equal the serial path's, also with the input reordered."""
    _fake_pooling(monkeypatch, _tag_pool)
    reorder = [14, 1, 0, 5, 3, 2, 4, *range(6, 14)]
    serial = {}
    for name, order in (("given", None), ("reordered", reorder)):
        model = _FakeImageModel()
        records, errors = _fake_backend(model, pool_workers=0).encode_image_bytes_with_records(
            _worker_items(order)
        )
        serial[name] = (
            {k: r.to_bytes() for k, r in records.items()},
            _without_addresses(errors),
            sorted(model.batch_tags),
        )
    kit = FakeWorkerKit(SPAWN)
    with _worker_backend(_FakeImageModel(), kit) as backend:
        for name, order in (("given", None), ("reordered", reorder)):
            before = len(kit.batch_tags)
            records, errors = backend.encode_image_bytes_with_records(_worker_items(order))
            assert list(records) == sorted(records, key=[k for k, _ in _worker_items(order)].index)
            got = ({k: r.to_bytes() for k, r in records.items()}, _without_addresses(errors))
            assert got == serial[name][:2], name
            assert sorted(kit.batch_tags[before:]) == serial[name][2], name
    assert set(serial["given"][1]) == {"3", "13"}
    assert serial["given"][0] == {
        str(i): tag_record(100 + i) for i, size in enumerate(WORKER_SIZES) if size is not None
    }
    events = kit.events()
    workers = {pid for e, pid, _ in events if e == "start"}
    assert os.getpid() not in workers and len(workers) <= 2
    assert {detail for event, _, detail in events if event == "start"} == {""}  # no GPU
    prepared = [(d, pid) for e, pid, d in events if e == "prepare"]
    tags = {100 + i for i, size in enumerate(WORKER_SIZES) if size is not None}
    assert {d for d, _ in prepared} == tags
    # Each call's first image is prepared on the calling thread, while the GPU is idle.
    firsts = {100 + int(_worker_items(order)[0][0]) for order in (None, reorder)}
    assert {d for d, pid in prepared if pid == os.getpid()} == firsts
    assert {pid for _, pid in prepared if pid != os.getpid()} <= workers
    assert len(prepared) == 2 * len(tags)
    pooled = [(d, pid) for e, pid, d in events if e == "pool"]
    assert {d for d, _ in pooled} == tags and {pid for _, pid in pooled} <= workers


def _pages(tags: list[int]) -> list[tuple[str, bytes]]:
    # 1700x2200 pages exceed half the default token budget: one per forward pass.
    return [(str(tag), _png(tag, (1700, 2200))) for tag in tags]


def test_first_forward_starts_before_later_images_are_prepared() -> None:
    """media-index#77, #83: an image that runs alone in its forward pass goes to the GPU as
    soon as a worker has prepared it; the last image waits for the first forward to start."""
    first_forward = SPAWN.Event()

    def before_run(batch: int) -> None:
        if batch == 0:
            first_forward.set()

    model = _FakeImageModel(before_run)
    kit = FakeWorkerKit(SPAWN, wait_at={"prepare:40": first_forward})
    with _worker_backend(model, kit) as backend:
        records, errors = backend.encode_image_bytes_with_records(_pages([10, 20, 30, 40]))
    assert not errors
    assert list(records) == ["10", "20", "30", "40"]
    assert kit.batch_tags == [[10], [20], [30], [40]]


def test_worker_pooling_runs_beside_the_next_forward_pass() -> None:
    """media-index#65, #83: batch N's pooling, in a worker, runs while batch N+1 is on the
    GPU. Forward N+1 waits for pooling N to start, and pooling N waits for forward N+1 to
    start, so the test fails unless they overlap."""
    tags = [10, 20, 30, 40]
    pool_started = {tag: SPAWN.Event() for tag in tags}
    forward_started = {tag: SPAWN.Event() for tag in tags}

    def before_run(batch: int) -> None:
        forward_started[tags[batch]].set()
        if batch > 0:
            _wait(pool_started[tags[batch - 1]], f"forward {batch} ran before pooling")

    kit = FakeWorkerKit(
        SPAWN,
        set_at={f"pool:{tag}": pool_started[tag] for tag in tags},
        wait_at={f"pool:{a}": forward_started[b] for a, b in itertools.pairwise(tags)},
    )
    with _worker_backend(_FakeImageModel(before_run), kit) as backend:
        records, errors = backend.encode_image_bytes_with_records(_pages(tags))
    assert not errors
    assert {k: r.to_bytes() for k, r in records.items()} == {str(t): tag_record(t) for t in tags}


def test_workers_prepare_a_bounded_number_of_images_ahead() -> None:
    """Prepared images wait in memory, so a call keeps at most two per worker submitted beyond
    the one its batch planner waits on. Forward 0 runs while the planner holds image 1 for the
    next batch: images 0 and 1 and 2 x 2 workers beyond, so image 5 is the last one prepared
    until forward 0 ends."""
    tags = list(range(10, 26))
    last_allowed = SPAWN.Event()
    seen: list[int] = []

    def before_run(batch: int) -> None:
        if batch == 0:
            _wait(last_allowed, "the workers never ran ahead")
            time.sleep(0.5)  # room for a prepare past the bound to show up
            seen.extend(d for e, _, d in kit.events(timeout=0.5) if e == "prepare")

    kit = FakeWorkerKit(SPAWN, set_at={f"prepare:{tags[5]}": last_allowed})
    with _worker_backend(_FakeImageModel(before_run), kit, workers=2) as backend:
        records, _ = backend.encode_image_bytes_with_records(_pages(tags))
    assert len(records) == len(tags)
    assert sorted(seen) == tags[:6]


def test_a_finished_call_job_does_not_keep_its_prepared_image() -> None:
    """A prepared image is freed once its batch is built: the call tracks only unfinished
    jobs, so a long window holds no more prepared images than the lookahead allows."""
    held: list[int] = []

    def before_run(batch: int) -> None:
        jobs = calls[0]
        held.append(len(jobs._running))

    calls: list[Any] = []
    kit = FakeWorkerKit(SPAWN)
    with _worker_backend(_FakeImageModel(before_run), kit, workers=2) as backend:
        original = backend._worker_jobs

        @contextmanager
        def spy(device: Any) -> Iterator[Any]:
            with original(device) as (jobs, prep):
                calls.append(jobs)
                yield jobs, prep

        backend._worker_jobs = spy  # type: ignore[method-assign]
        records, _ = backend.encode_image_bytes_with_records(_pages(list(range(10, 40))))
    assert len(records) == 30
    assert max(held) <= 2 * 2 + 2 + 2, held  # lookahead, the held image, pooling in flight


def test_a_dead_worker_fails_the_call_and_the_next_call_gets_new_workers() -> None:
    """A worker that dies (a native decoder crash, the OOM killer) fails the call, not the
    other files one by one, and the next call runs on new workers; so does a call after a
    worker died between calls."""
    from concurrent.futures.process import BrokenProcessPool

    kit = FakeWorkerKit(SPAWN)
    with _worker_backend(_FakeImageModel(), kit) as backend:
        items = _pages([10, 20])
        with pytest.raises(BrokenProcessPool):
            backend.encode_image_bytes_with_records([items[0], ("dies", CRASH), items[1]])
        first = {pid for e, pid, _ in kit.events() if e == "start"}
        records, errors = backend.encode_image_bytes_with_records(items)
        assert list(records) == ["10", "20"] and not errors
        second = {pid for e, pid, _ in kit.events() if e == "start"}
        assert second and not second & first
        # A worker killed between calls: the next call notices and starts new workers.
        os.kill(next(iter(second)), signal.SIGKILL)
        pool = backend._workers
        assert pool is not None
        deadline = time.monotonic() + 10.0
        while not pool.executor._broken and time.monotonic() < deadline:
            time.sleep(0.05)
        records, errors = backend.encode_image_bytes_with_records(items)
        assert list(records) == ["10", "20"] and not errors
        assert backend._workers is not pool


def test_unloading_idle_workers_waits_until_they_have_exited(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The next model can load once ``unload_gpu`` returns: no worker is left running."""
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None))
    )
    kit = FakeWorkerKit(SPAWN)
    backend = _fake_backend(_FakeImageModel(), pool_workers=2)
    backend._worker_kit = kit
    try:
        backend.encode_image_bytes_with_records(_pages([10, 20, 30]))
        workers = {pid for e, pid, _ in kit.events(timeout=0.5) if e == "start"}
        assert workers and workers <= _worker_pids()
        backend.unload_gpu()
        assert not workers & _worker_pids(), "unload_gpu returned before the workers exited"
    finally:
        backend._stop_workers()


def test_unloading_during_a_call_lets_it_finish_then_stops_the_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The workers stop with the model, but a call still running keeps them until it ends."""
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None))
    )
    reached, unloaded = SPAWN.Event(), SPAWN.Event()
    kit = FakeWorkerKit(SPAWN, set_at={"prepare:40": reached}, wait_at={"prepare:40": unloaded})
    backend = _fake_backend(_FakeImageModel(), pool_workers=2)
    backend._worker_kit = kit
    outcome: list[Any] = []
    tags = [10, 20, 30, 40]
    call = threading.Thread(
        target=lambda: outcome.append(backend.encode_image_bytes_with_records(_pages(tags)))
    )
    call.start()
    try:
        _wait(reached, "the call never reached its last image")
        workers = {pid for e, pid, _ in kit.events(timeout=0.5) if e == "start"}
        assert workers and workers <= _worker_pids()
        backend.unload_gpu()
        assert workers <= _worker_pids(), "unload stopped the workers under a running call"
        unloaded.set()
        call.join(timeout=20.0)
    finally:
        unloaded.set()
        backend._stop_workers()
    assert not call.is_alive()
    records, errors = outcome[0]
    assert {k: r.to_bytes() for k, r in records.items()} == {str(t): tag_record(t) for t in tags}
    assert not errors
    assert not workers & _worker_pids(), "the workers outlived the model"
    assert backend._workers is None


def test_a_failed_worker_job_surfaces_after_every_job_has_stopped() -> None:
    """A failed pooling job or forward pass raises only once none of the call's jobs is still
    running in a worker."""
    tags = [10, 20, 30, 40, 50, 60]
    kit = FakeWorkerKit(SPAWN, fail_pool_tag=30, pool_seconds=0.1)
    with _worker_backend(_FakeImageModel(), kit, workers=3) as backend:
        with pytest.raises(ValueError, match="ward failed"):
            backend.encode_image_bytes_with_records(_pages(tags))
        assert kit.active.value == 0

    def fail_third_forward(batch: int) -> None:
        if batch == 2:
            raise RuntimeError("forward failed")

    kit = FakeWorkerKit(SPAWN, pool_seconds=0.1)
    with _worker_backend(_FakeImageModel(fail_third_forward), kit, workers=3) as backend:
        with pytest.raises(RuntimeError, match="forward failed"):
            backend.encode_image_bytes_with_records(_pages(tags))
        assert kit.active.value == 0


class _ExclusiveProcessorModel(_FakeImageModel):
    """Fails when two threads are inside the processor or tokenizer at once, as the shared
    fast tokenizer's padding state requires."""

    padding_side = "left"

    def __init__(self, before_text_run: Callable[[], None]) -> None:
        super().__init__()
        self.tokenizer = self
        self._inside = threading.Lock()
        self._before_text_run = before_text_run
        self.overlaps = 0

    @contextmanager
    def _exclusive(self) -> Iterator[None]:
        if not self._inside.acquire(blocking=False):
            self.overlaps += 1
            self._inside.acquire()
        try:
            time.sleep(0.002)
            yield
        finally:
            self._inside.release()

    def document_images(self, images: list[Image.Image]) -> dict[str, Any]:
        with self._exclusive():
            return super().document_images(images)

    def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Both the tokenizer (``texts``) and the inner processor (``text=``)."""
        with self._exclusive():
            texts = args[0] if args else kwargs["text"]
            n = len(texts)
            return {
                "input_ids": [[1] * 4 for _ in texts],
                "attention_mask": _FakeArray(np.ones((n, 4), dtype=np.int64)),
                "_text": True,
            }

    def _run(self, enc: dict[str, Any]) -> _FakeArray:
        if "_text" in enc:
            self._before_text_run()
            return _FakeArray(np.ones((enc["attention_mask"].shape[0], 4, 8), dtype=np.float32))
        return super()._run(enc)


def test_image_preprocessing_shares_the_processor_lock_but_not_the_model_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """media-index#77: image preprocessing runs while another thread's text forward holds the
    model, yet never inside the processor or tokenizer alongside the text path."""
    import sys

    monkeypatch.setitem(
        sys.modules,
        "omnievie",
        SimpleNamespace(
            pooling=SimpleNamespace(image=_tag_pool),
            prompts=SimpleNamespace(AUG_TOKEN=" <aug>", AUG_COUNT=1),
        ),
    )
    image_preprocessed = threading.Event()
    text_forwarding = threading.Event()

    def before_text_run() -> None:
        text_forwarding.set()
        _wait(image_preprocessed, "the text forward pass blocked image preprocessing")

    model = _ExclusiveProcessorModel(before_text_run)
    original = model.document_images

    def document_images(images: list[Image.Image]) -> dict[str, Any]:
        enc = original(images)
        if text_forwarding.is_set():
            image_preprocessed.set()
        return enc

    model.document_images = document_images  # type: ignore[method-assign]
    backend = _fake_backend(model)
    errors: list[BaseException] = []

    def texts() -> None:
        try:
            for _ in range(5):
                assert len(backend.text_token_vectors(["a", "bb", "ccc"])) == 3
        except BaseException as exc:
            errors.append(exc)

    text_thread = threading.Thread(target=texts)
    text_thread.start()
    _wait(text_forwarding, "the text path never reached its forward pass")
    specs = [(640 + 32 * i, 480, i) for i in range(6)]
    records = backend.encode_images_multi_vector(_tagged_images(specs))
    text_thread.join(timeout=10.0)
    assert not text_thread.is_alive(), "the text path deadlocked"
    assert not errors, errors
    assert len(records) == len(specs)
    assert model.overlaps == 0


def test_real_ward_pooling_is_identical_on_worker_threads() -> None:
    """The official ST-HAC Ward pooling gives bit-identical results whichever thread runs it,
    and whatever torch's intra-op thread count (runs where omnievie and torch are installed)."""
    torch = pytest.importorskip("torch")
    pooling = pytest.importorskip("omnievie.pooling")
    from concurrent.futures import ThreadPoolExecutor

    gen = torch.Generator().manual_seed(65)
    grids = [[1, 40, 40], [1, 24, 60], [1, 64, 64], [1, 40, 40]]  # 400 to 1,024 tokens
    tokens = [torch.randn((g[1] // 2) * (g[2] // 2), 64, generator=gen) for g in grids]
    previous_threads = torch.get_num_threads()
    runs = []
    try:
        for workers, torch_threads in ((0, 1), (0, 4), (2, 1), (4, 4)):
            torch.set_num_threads(torch_threads)
            if workers == 0:
                out = [pooling.image(t, g) for t, g in zip(tokens, grids, strict=True)]
            else:
                with ThreadPoolExecutor(workers) as pool:
                    out = list(pool.map(pooling.image, tokens, grids))
            runs.append([record_from_unit_vectors(o.numpy()).to_bytes() for o in out])
    finally:
        torch.set_num_threads(previous_threads)
    assert all(run == runs[0] for run in runs[1:])


def test_text_token_vectors_not_throttled_by_tight_peak_vram_mib(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Text batching stays governed by max_batch_tokens=16384 even when peak_vram_mib is tight."""
    import sys

    monkeypatch.setitem(
        sys.modules,
        "omnievie",
        SimpleNamespace(prompts=SimpleNamespace(AUG_TOKEN=" <aug>", AUG_COUNT=1)),
    )
    seen_batch_sizes: list[int] = []

    class _FakeTokenizer:
        padding_side = "left"

        def __call__(self, texts: list[str]) -> dict[str, list[list[int]]]:
            # Each text has 1,000 tokens -> 8 texts = 8,000 tokens (< 16,384, > 3,200).
            return {"input_ids": [[1] * 1000 for _ in texts]}

    class _FakeInnerProcessor:
        def __call__(self, *, text: list[str], padding: str, return_tensors: str) -> dict[str, Any]:
            _ = padding, return_tensors
            seen_batch_sizes.append(len(text))
            n = len(text)
            return {"attention_mask": _FakeArray(np.ones((n, 4), dtype=np.int64))}

    class _FakeModel:
        def __init__(self) -> None:
            self.processor = SimpleNamespace(
                tokenizer=_FakeTokenizer(), processor=_FakeInnerProcessor()
            )

        def _run(self, enc: dict[str, Any]) -> _FakeArray:
            n = enc["attention_mask"].shape[0]
            return _FakeArray(np.ones((n, 4, 8), dtype=np.float32))

    backend = OmniEVIE4BBackend(
        max_batch_size=8, max_batch_tokens=16384, peak_vram_mib=0, allow_gpu=False
    )
    backend._model = _FakeModel()
    backend._device_loaded = "gpu"

    vecs = backend.text_token_vectors([f"doc {i}" for i in range(8)], device="gpu")
    assert len(vecs) == 8
    assert seen_batch_sizes == [8]


@pytest.fixture
def omnievie_runtime_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("media_index.omnievie_backend.runtime_unavailable_reason", lambda: None)


@pytest.mark.usefixtures("omnievie_runtime_ok")
def test_create_backend_serves_omnievie_model_id_without_loading_it() -> None:
    import sys

    from media_index.backend import create_backend

    loaded_before = "omnievie" in sys.modules
    backend = create_backend(
        "transformers", model_id="tencent/OmniEVIE-4B", peak_vram_mib=14336, batch_size=4
    )

    assert isinstance(backend, OmniEVIE4BBackend)
    assert backend.model_id == "tencent/OmniEVIE-4B"
    assert backend.peak_vram_mib == 14336
    assert backend._max_batch_size == 4
    assert backend.layout_space_id() == "tencent/OmniEVIE-4B:multi_vector_int8:omnievie-v2-d64:mean"
    assert not backend.supports_cpu
    assert not backend.gpu_resident
    assert backend.maxsim_text_axes
    assert ("omnievie" in sys.modules) == loaded_before


@pytest.mark.usefixtures("omnievie_runtime_ok")
def test_create_backend_omnievie_defaults() -> None:
    from media_index.backend import OMNIEVIE_MODEL_ID, create_backend
    from media_index.omnievie_backend import DEFAULT_OMNIEVIE_MODEL_ID

    backend = create_backend("transformers", model_id="tencent/OmniEVIE-4B")

    assert OMNIEVIE_MODEL_ID == DEFAULT_OMNIEVIE_MODEL_ID
    assert isinstance(backend, OmniEVIE4BBackend)
    assert backend.peak_vram_mib == 12288
    assert backend._max_batch_size == 8


@pytest.mark.usefixtures("omnievie_runtime_ok")
def test_create_backend_refuses_omnievie_without_gpu() -> None:
    from media_index.backend import create_backend

    with pytest.raises(ValueError, match="only on CUDA"):
        create_backend("transformers", model_id="tencent/OmniEVIE-4B", allow_gpu=False)


def test_create_backend_refuses_omnievie_when_runtime_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from media_index.backend import create_backend

    monkeypatch.setattr(
        "media_index.omnievie_backend.runtime_unavailable_reason", lambda: "no omnievie here"
    )
    with pytest.raises(RuntimeError, match="cannot run here: no omnievie here"):
        create_backend("transformers", model_id="tencent/OmniEVIE-4B")


@pytest.mark.parametrize("module", ["omnievie", "flash_attn"])
def test_runtime_unavailable_reason_names_an_unimportable_module(
    monkeypatch: pytest.MonkeyPatch, module: str
) -> None:
    import sys

    from media_index.omnievie_backend import runtime_unavailable_reason

    for name in ("omnievie", "flash_attn"):
        monkeypatch.setitem(sys.modules, name, None if name == module else SimpleNamespace())
    reason = runtime_unavailable_reason()
    assert reason is not None and f"cannot import {module}" in reason


def test_gpu_only_backend_never_picks_the_cpu_for_audio_enrichment() -> None:
    from media_index.qwen3_omni import _select_embed_device

    class Probe:
        def driver_vram_free_bytes(self) -> int:
            return 0  # far below the backend's budget

    backend = OmniEVIE4BBackend()
    backend.__class__ = type(
        "_CudaOmniEVIE", (OmniEVIE4BBackend,), {"supports_gpu": property(lambda self: True)}
    )
    assert _select_embed_device(backend, "auto", Probe()) == "gpu"
    with pytest.raises(RuntimeError, match="only on the GPU"):
        _select_embed_device(backend, "cpu", Probe())
    backend.__class__ = OmniEVIE4BBackend  # CUDA gone: no device would work
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        _select_embed_device(backend, "auto", Probe())


@pytest.mark.usefixtures("omnievie_runtime_ok")
def test_omnievie_local_files_only_loads_from_the_cache_alone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    import sys

    from media_index.backend import create_backend

    calls: list[tuple[str, str, bool]] = []

    def hf_hub_download(repo_id: str, filename: str, *, local_files_only: bool = False) -> str:
        calls.append((repo_id, filename, local_files_only))
        return str(tmp_path / filename)

    # The project venv lacks huggingface_hub; the omnievie extra brings it.
    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=hf_hub_download)
    )
    offline = create_backend("transformers", model_id="tencent/OmniEVIE-4B", local_files_only=True)
    assert isinstance(offline, OmniEVIE4BBackend)
    assert offline._checkpoint_source() == str(tmp_path)
    assert calls == [("tencent/OmniEVIE-4B", "config.json", True)]
    assert offline.model_id == "tencent/OmniEVIE-4B"  # the space keeps the Hub ID
    online = create_backend("transformers", model_id="tencent/OmniEVIE-4B")
    assert isinstance(online, OmniEVIE4BBackend)
    assert online._checkpoint_source() == "tencent/OmniEVIE-4B"
    assert len(calls) == 1


def test_cli_exits_cleanly_when_omnievie_cannot_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    from media_index import cli

    monkeypatch.setattr(
        "media_index.omnievie_backend.runtime_unavailable_reason", lambda: "no CUDA"
    )
    code = cli.main(
        [
            "--db",
            str(tmp_path / "i.db"),
            "index",
            str(tmp_path),
            "--model",
            "tencent/OmniEVIE-4B",
            "--asr",
            "none",
        ]
    )
    assert code == 2
    assert "cannot run here: no CUDA" in capsys.readouterr().err
