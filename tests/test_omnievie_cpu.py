"""CPU tests for the OmniEVIE record packing, gated noise-floor MaxSim and length batching.

The real-weight GPU checks live in ``tests/test_omnievie_gpu.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from media_index.multivector import (
    DEFAULT_MAX_CENTROIDS,
    OMNIEVIE_NOISE_BETA,
    OMNIEVIE_NOISE_THETA,
    ThreeStageMultiVectorIndex,
    gated_noise_floor_maxsim,
    l2_normalize_rows,
    record_from_unit_vectors,
)
from media_index.omnievie_backend import _length_sorted_batches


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
    ("size", "expected"),
    [((500, 375), 8), ((1700, 2200), 4), ((4000, 6000), 4), ((256, 64), 8)],
)
def test_image_batch_limit_respects_token_budget(size: tuple[int, int], expected: int) -> None:
    from media_index.omnievie_backend import OmniEVIE4BBackend

    backend = OmniEVIE4BBackend(max_batch_size=8, max_batch_tokens=16384, max_image_tokens=4096)
    assert backend._image_batch_limit(*size) == expected
