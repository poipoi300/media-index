"""Per-kind score calibration for the mixed-corpus bakeoff (``evals/score_calibration.py``)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from media_index.multivector import gated_noise_floor_maxsim

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))

import score_calibration as sc  # type: ignore[import-not-found]
from run_bakeoff import macro, per_query_metrics  # type: ignore[import-not-found]

KINDS = ("image", "video")


def _two_kind_corpus(
    seed: int, n_queries: int = 60, per_kind: int = 40, video_shift: float = -0.3
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray]:
    """Each query has one relevant item of its own kind that stands out within that kind, but
    every video score sits ``video_shift`` lower, as OmniEVIE's video-target scores do."""
    rng = np.random.default_rng(seed)
    item_kinds = np.array([k for k in KINDS for _ in range(per_kind)])
    item_ids = [f"{k}:{i:03d}" for k in KINDS for i in range(per_kind)]
    query_kinds = np.array([KINDS[q % 2] for q in range(n_queries)])
    scores = rng.normal(0.4, 0.05, size=(n_queries, item_kinds.size))
    scores[:, item_kinds == "video"] += video_shift
    relevant = np.zeros_like(scores, dtype=bool)
    for q, kind in enumerate(query_kinds):
        target = rng.choice(np.flatnonzero(item_kinds == kind))
        relevant[q, target] = True
        scores[q, target] += 0.12
    return scores, relevant, item_ids, item_kinds, query_kinds


def _v1_rank(scores: dict[str, float], relevant: set[str], own: set[str]) -> tuple[Any, Any]:
    """``run_bakeoff.run_model``'s ranking, written out the way v1 computes it."""
    order = sorted(scores, key=lambda u: (-scores[u], u))
    first = next((i + 1 for i, u in enumerate(order) if u in relevant), None)
    within = next(
        (i + 1 for i, u in enumerate([u for u in order if u in own]) if u in relevant), None
    )
    return first, within


def test_rank_rows_matches_v1_ranking_including_ties() -> None:
    rng = np.random.default_rng(0)
    item_ids = [f"{k}:{i}" for k in ("text", "image") for i in range(30)]
    item_kinds = np.array([u.split(":")[0] for u in item_ids])
    scores = rng.integers(0, 6, size=(25, len(item_ids))).astype(np.float64)  # many exact ties
    query_kinds = np.array(["image", "text"] * 12 + ["image"])
    relevant = rng.random(scores.shape) < 0.05
    relevant[np.arange(25), rng.integers(0, len(item_ids), 25)] = True
    rows = sc.rank_rows(scores, relevant, item_ids, item_kinds, query_kinds, top_k=5)
    for q, row in enumerate(rows):
        by_id = dict(zip(item_ids, scores[q].tolist(), strict=True))
        rel = {u for u, r in zip(item_ids, relevant[q], strict=True) if r}
        own = {u for u, k in zip(item_ids, item_kinds, strict=True) if k == query_kinds[q]}
        first, within = _v1_rank(by_id, rel, own)
        assert (row["first_relevant_rank"], row["first_relevant_rank_within_kind"]) == (
            first,
            within,
        )
        assert row["top"] == sorted(by_id, key=lambda u: (-by_id[u], u))[:5]


def test_macro_mrr_matches_run_bakeoff_macro() -> None:
    scores, relevant, item_ids, item_kinds, query_kinds = _two_kind_corpus(1)
    rows = sc.rank_rows(scores, relevant, item_ids, item_kinds, query_kinds)
    queries = [{"query_id": f"q{i}", "kind": k} for i, k in enumerate(query_kinds)]
    pq = per_query_metrics({f"q{i}": r for i, r in enumerate(rows)}, queries)
    assert sc.macro_mrr(rows, query_kinds) == pytest.approx(macro("rr", pq))


def test_omnievie_production_scores_equal_gated_noise_floor_maxsim() -> None:
    """The bakeoff's unnormalized gated sum, normalized per target, is production's score."""
    rng = np.random.default_rng(2)
    docs = [rng.normal(size=(int(rng.integers(3, 9)), 16)) for _ in range(6)]
    docs = [d / np.linalg.norm(d, axis=1, keepdims=True) for d in docs]
    is_video = np.array([False, False, True, False, True, True])
    raw = np.empty((4, len(docs)))
    weight_sums = np.empty((4, 2))
    expected = np.empty_like(raw)
    for q in range(4):
        # The video query has extra instruction tokens, so its weights sum higher.
        encs = []
        for n_tokens in (int(rng.integers(4, 9)), int(rng.integers(12, 20))):
            tokens = rng.normal(size=(n_tokens, 16))
            weights = rng.uniform(0.2, 2.0, n_tokens)
            weights *= n_tokens / weights.sum()
            encs.append((tokens, weights))
        weight_sums[q] = [encs[0][1].sum(), encs[1][1].sum()]
        for d, centroids in enumerate(docs):
            tokens, weights = encs[1] if is_video[d] else encs[0]
            unit = tokens / np.linalg.norm(tokens, axis=1, keepdims=True)
            best = (unit @ centroids.T).max(axis=1)
            boosted = best + sc.OMNIEVIE_NOISE_BETA * np.maximum(best - sc.OMNIEVIE_NOISE_THETA, 0)
            raw[q, d] = float(weights @ boosted)
            expected[q, d] = gated_noise_floor_maxsim(tokens, weights, centroids)
    got = sc.omnievie_production_scores(raw, weight_sums, is_video)
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("method", [*sc.SELECTABLE, *sc.EXPLORATORY])
def test_every_calibrator_keeps_the_order_within_each_kind(method: str) -> None:
    scores, relevant, _, item_kinds, _ = _two_kind_corpus(3)
    cal = sc.fit(method, scores, relevant, item_kinds)
    out = sc.apply(cal, scores, item_kinds)
    for kind in KINDS:
        cols = item_kinds == kind
        np.testing.assert_array_equal(
            np.argsort(out[:, cols], axis=1), np.argsort(scores[:, cols], axis=1)
        )


def test_kind_softmax_gradient_and_hessian_match_finite_differences() -> None:
    scores, relevant, _, item_kinds, _ = _two_kind_corpus(4, n_queries=12, per_kind=10)
    kind_index = np.array([KINDS.index(k) for k in item_kinds])
    rel_weight = relevant / relevant.sum(axis=1, keepdims=True)
    theta = np.array([3.0, 5.0, -0.7])  # a_image, a_video, b_video
    loss, grad, hess = sc._softmax_terms(theta, scores, rel_weight, kind_index, 2)
    eps = 1e-6
    for j in range(theta.size):
        step = np.eye(theta.size)[j] * eps
        up = sc._softmax_terms(theta + step, scores, rel_weight, kind_index, 2)
        down = sc._softmax_terms(theta - step, scores, rel_weight, kind_index, 2)
        assert grad[j] == pytest.approx((up[0] - down[0]) / (2 * eps), rel=1e-5, abs=1e-8)
        np.testing.assert_allclose(hess[:, j], (up[1] - down[1]) / (2 * eps), rtol=1e-4, atol=1e-7)
    assert np.isfinite(loss)


def test_kind_softmax_and_kind_zscore_undo_a_shifted_kind_on_held_out_queries() -> None:
    fit_scores, fit_rel, item_ids, item_kinds, _ = _two_kind_corpus(5)
    test_scores, test_rel, _, _, test_kinds = _two_kind_corpus(6)
    raw = sc.macro_mrr(
        sc.rank_rows(test_scores, test_rel, item_ids, item_kinds, test_kinds), test_kinds
    )
    for method in ("kind-zscore", "kind-softmax"):
        cal = sc.fit(method, fit_scores, fit_rel, item_kinds)
        rows = sc.rank_rows(
            sc.apply(cal, test_scores, item_kinds), test_rel, item_ids, item_kinds, test_kinds
        )
        assert sc.macro_mrr(rows, test_kinds) > raw + 0.2, method


def test_kind_softmax_rejects_a_fit_query_without_relevant_items() -> None:
    scores, relevant, _, item_kinds, _ = _two_kind_corpus(7)
    relevant[3] = False
    with pytest.raises(ValueError, match="relevant"):
        sc.fit("kind-softmax", scores, relevant, item_kinds)


def test_query_zscore_rejects_a_kind_with_one_item() -> None:
    scores = np.random.default_rng(8).random((3, 4))
    with pytest.raises(ValueError, match="fewer than 2"):
        sc.apply(sc.Calibration("query-zscore"), scores, np.array(["image"] * 3 + ["video"]))


def test_stratified_folds_balance_kinds_and_repeat() -> None:
    query_kinds = np.array(["image"] * 100 + ["video"] * 100 + ["text"] * 37)
    folds = sc.stratified_folds(query_kinds)
    np.testing.assert_array_equal(folds, sc.stratified_folds(query_kinds))
    for kind in ("image", "video", "text"):
        counts = np.bincount(folds[query_kinds == kind], minlength=sc.CV_FOLDS)
        assert counts.max() - counts.min() <= 1


def test_selection_prefers_the_simplest_calibrator_on_a_tie() -> None:
    """With one kind every per-kind monotone map ranks identically, so ``none`` wins."""
    scores, relevant, item_ids, item_kinds, query_kinds = _two_kind_corpus(9)
    keep = item_kinds == "image"
    own = query_kinds == "image"
    sel = sc.select_calibrator(
        scores[own][:, keep],
        relevant[own][:, keep],
        [u for u, k in zip(item_ids, keep, strict=True) if k],
        item_kinds[keep],
        query_kinds[own],
        exploratory=(),
    )
    assert len(set(sel.cv_macro_mrr.values())) == 1
    assert sel.selected == "none"


def test_selection_picks_a_fitted_calibrator_when_kinds_are_miscalibrated() -> None:
    scores, relevant, item_ids, item_kinds, query_kinds = _two_kind_corpus(10)
    sel = sc.select_calibrator(scores, relevant, item_ids, item_kinds, query_kinds)
    assert sel.selected in ("kind-zscore", "kind-softmax")
    assert sel.cv_macro_mrr[sel.selected] > sel.cv_macro_mrr["none"] + 0.2
    assert set(sel.calibrations) == {*sc.SELECTABLE, *sc.EXPLORATORY}
    restored = sc.Calibration.from_json(sel.calibrations["kind-softmax"].to_json())
    assert restored == sel.calibrations["kind-softmax"]


def test_reproduction_gate_passes_identical_rows_and_fails_on_drift() -> None:
    scores, relevant, item_ids, item_kinds, query_kinds = _two_kind_corpus(11)
    rows = sc.rank_rows(scores, relevant, item_ids, item_kinds, query_kinds)
    ids = [f"q{i}" for i in range(len(rows))]
    reference = dict(zip(ids, rows, strict=True))
    gate = sc.reproduction_gate(rows, ids, query_kinds, reference)
    assert gate["passed"] and gate["exact_first_rank_share"] == 1.0

    moved = [dict(r) for r in rows]
    deep = max(range(len(rows)), key=lambda i: rows[i]["first_relevant_rank"])
    assert rows[deep]["first_relevant_rank"] > 5
    moved[deep]["first_relevant_rank"] = 1  # one query of ~30 in its kind: MRR moves > 0.002
    assert not sc.reproduction_gate(moved, ids, query_kinds, reference)["passed"]

    shuffled = [dict(r, top=[f"other:{i}" for i in range(10)]) for r in rows]
    assert sc.reproduction_gate(shuffled, ids, query_kinds, reference)["mean_top10_overlap"] == 0
    assert not sc.reproduction_gate(shuffled, ids, query_kinds, reference)["passed"]


def test_omnievie_production_scores_validate_inputs() -> None:
    raw = np.ones((2, 3))
    with pytest.raises(ValueError, match="weight_sums shape"):
        sc.omnievie_production_scores(raw, np.ones((2, 1)), np.array([False, True, False]))
    with pytest.raises(ValueError, match="is_video shape"):
        sc.omnievie_production_scores(raw, np.ones((2, 2)), np.array([False, True]))
    for bad_weights in (np.array([[0.0, 1.0], [1.0, 1.0]]), np.array([[np.nan, 1.0], [1.0, 1.0]])):
        with pytest.raises(ValueError, match="finite and positive"):
            sc.omnievie_production_scores(raw, bad_weights, np.array([False, True, False]))


def test_kind_softmax_enforces_positive_slopes_and_handles_bad_conditioning() -> None:
    """Anti-correlated kinds keep positive slopes; collinear and large-scale inputs converge."""
    scores, relevant, _, item_kinds, _ = _two_kind_corpus(12, n_queries=40, per_kind=20)
    vid = item_kinds == "video"
    scores[:, vid] = -scores[:, vid]  # relevant videos now score lower than distractors
    cal = sc.fit("kind-softmax", scores, relevant, item_kinds)
    assert all(s > 0 for s in cal.slope.values())
    out = sc.apply(cal, scores, item_kinds)
    np.testing.assert_array_equal(
        np.argsort(out[:, vid], axis=1), np.argsort(scores[:, vid], axis=1)
    )

    # Collinear 2-item, 2-kind matrix has a singular Hessian without damping.
    collinear = np.column_stack([np.arange(10.0), np.arange(10.0)])
    rel = np.zeros_like(collinear, dtype=bool)
    rel[np.arange(10), np.arange(10) % 2] = True
    cal_col = sc.fit("kind-softmax", collinear, rel, np.array(["image", "video"]))
    assert all(np.isfinite(v) and v > 0 for v in cal_col.slope.values())

    # Large-scale scores (1e8 + 1e6 noise, and 1e155 where squaring raw deviations overflows)
    # converge cleanly via overflow-safe standardization.
    for big in (scores * 1e6 + 1e8, scores * 1e155):
        cal_big = sc.fit("kind-softmax", big, relevant, item_kinds)
        assert all(np.isfinite(v) and v > 0 for v in cal_big.slope.values())


def test_kind_softmax_handles_multi_relevant_queries() -> None:
    scores, relevant, _, item_kinds, _ = _two_kind_corpus(13, n_queries=30, per_kind=20)
    for q in range(0, 30, 2):
        same = np.flatnonzero(item_kinds == ("image" if q % 2 == 0 else "video"))
        extra = int(same[0] if not relevant[q, same[0]] else same[1])
        relevant[q, extra] = True
        scores[q, extra] += 0.10
    cal = sc.fit("kind-softmax", scores, relevant, item_kinds)
    assert all(v > 0 for v in cal.slope.values())
    kind_index = np.array([KINDS.index(k) for k in item_kinds])
    rel_weight = relevant / relevant.sum(axis=1, keepdims=True)
    theta = np.array([cal.slope["image"], cal.slope["video"], cal.intercept["video"]])
    _, grad, _ = sc._softmax_terms(theta, scores, rel_weight, kind_index, 2)
    assert np.abs(grad).max() < 1e-7


def test_apply_rejects_unknown_calibrator() -> None:
    with pytest.raises(ValueError, match="unknown calibrator"):
        sc.apply(sc.Calibration("bogus"), np.ones((2, 2)), np.array(["image", "video"]))


def test_selection_respects_tie_margin_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    scores, relevant, item_ids, item_kinds, query_kinds = _two_kind_corpus(14, n_queries=20)
    mrrs = iter([0.800, 0.804, 0.805])  # kind-softmax beats none by 0.005 (within tie_margin)
    monkeypatch.setattr(sc, "macro_mrr", lambda _rows, _qk: next(mrrs))
    sel = sc.select_calibrator(
        scores, relevant, item_ids, item_kinds, query_kinds, exploratory=(), tie_margin=0.005
    )
    assert sel.selected == "none"

    mrrs2 = iter([0.800, 0.804, 0.806])  # kind-softmax beats none by 0.006 (> tie_margin)
    monkeypatch.setattr(sc, "macro_mrr", lambda _rows, _qk: next(mrrs2))
    sel2 = sc.select_calibrator(
        scores, relevant, item_ids, item_kinds, query_kinds, exploratory=(), tie_margin=0.005
    )
    assert sel2.selected == "kind-zscore"  # earliest within 0.005 of best (0.806 - 0.005 = 0.801)


def test_select_rows_requires_every_target_query() -> None:
    matrix = np.arange(12).reshape(4, 3)
    np.testing.assert_array_equal(
        sc.select_rows(matrix, ["a", "b", "c", "d"], ["c", "a"]), matrix[[2, 0]]
    )
    with pytest.raises(KeyError):
        sc.select_rows(matrix, ["a", "b", "c", "d"], ["e"])
    with pytest.raises(ValueError, match="duplicate"):
        sc.select_rows(matrix, ["a", "a", "c", "d"], ["a"])
