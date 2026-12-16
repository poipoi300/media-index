"""Per-kind score calibration for one mixed-corpus ranking (``media-index#10``).

Pure numpy over dense score matrices: ``scores[q, d]`` is query ``q`` against corpus item
``d``, ``relevant[q, d]`` marks the qrels, ``item_kinds[d]`` and ``query_kinds[q]`` name each
row's and column's kind. Every calibrator is a monotone map per item kind (and, for
``query-zscore``, per query), so the order inside one kind never changes and the within-kind
rank is every calibrator's ceiling.

Ranks follow ``run_bakeoff.run_model``: score descending, then item id ascending.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from media_index.multivector import OMNIEVIE_NOISE_BETA, OMNIEVIE_NOISE_THETA

Matrix = NDArray[np.float64]
Mask = NDArray[np.bool_]
Labels = NDArray[np.str_]

SELECTABLE = ("none", "kind-zscore", "kind-softmax")
EXPLORATORY = ("query-zscore",)
TIE_MARGIN = 0.005
CV_FOLDS = 5
CV_SEED = 0


@dataclass(frozen=True)
class Calibration:
    """One fitted calibrator: ``slope[k] * s + intercept[k]`` for the ``kind-*`` methods."""

    method: str
    slope: dict[str, float] = field(default_factory=dict)
    intercept: dict[str, float] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {"method": self.method, "slope": self.slope, "intercept": self.intercept}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Calibration:
        return cls(data["method"], dict(data["slope"]), dict(data["intercept"]))


def omnievie_production_scores(
    raw: Matrix,
    weight_sums: Matrix,
    is_video: Mask,
    *,
    beta: float = OMNIEVIE_NOISE_BETA,
    theta: float = OMNIEVIE_NOISE_THETA,
) -> Matrix:
    """Bakeoff OmniEVIE sums mapped to production's ``gated_noise_floor_maxsim`` in ``[0, 1]``.

    ``raw[q, d]`` is ``sum_l w_l * boost_l`` with the video-target query for video items and the
    general one otherwise (``OmniEVIEEncoder.score``); ``weight_sums[q]`` holds ``sum_l w_l`` for
    the (general, video) query encodings. Production divides by that sum times the boost
    ceiling, which differs per target because the video query carries an instruction prefix.
    """
    if weight_sums.shape != (raw.shape[0], 2):
        raise ValueError(f"weight_sums shape {weight_sums.shape} != ({raw.shape[0]}, 2)")
    if is_video.shape != (raw.shape[1],):
        raise ValueError(f"is_video shape {is_video.shape} != ({raw.shape[1]},)")
    if not (np.isfinite(weight_sums).all() and (weight_sums > 0).all()):
        raise ValueError("weight_sums must be finite and positive")
    scale = np.where(is_video[None, :], weight_sums[:, 1:2], weight_sums[:, 0:1])
    denom = np.maximum(scale * (1.0 + beta * (1.0 - theta)), 1e-12)
    return np.clip(raw / denom, 0.0, 1.0)


# --------------------------------------------------------------------------- ranks


def rank_rows(
    scores: Matrix,
    relevant: Mask,
    item_ids: Sequence[str],
    item_kinds: Labels,
    query_kinds: Labels,
    *,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """v1-format ranking rows: first relevant rank (mixed and within the query's kind), top ids."""
    id_rank = np.argsort(np.argsort(np.asarray(item_ids)))
    rows = []
    for q in range(scores.shape[0]):
        order = np.lexsort((id_rank, -scores[q].astype(np.float64)))
        hits = np.flatnonzero(relevant[q, order])
        own = order[item_kinds[order] == query_kinds[q]]
        own_hits = np.flatnonzero(relevant[q, own])
        rows.append(
            {
                "first_relevant_rank": int(hits[0]) + 1 if hits.size else None,
                "first_relevant_rank_within_kind": int(own_hits[0]) + 1 if own_hits.size else None,
                "top": [item_ids[i] for i in order[:top_k]],
            }
        )
    return rows


def macro_mrr(rows: Sequence[dict[str, Any]], query_kinds: Labels) -> float:
    """Mean over kinds of the per-kind mean reciprocal first-relevant rank (v1's ``macro``)."""
    rr = np.array(
        [1.0 / r["first_relevant_rank"] if r["first_relevant_rank"] else 0.0 for r in rows]
    )
    return float(np.mean([rr[query_kinds == k].mean() for k in dict.fromkeys(query_kinds)]))


def top_k_composition(
    rows: Sequence[dict[str, Any]], query_kinds: Labels, kind_of: dict[str, str]
) -> dict[str, dict[str, float]]:
    """Share of top-k slots filled by each item kind, per query kind."""
    out: dict[str, dict[str, float]] = {}
    for qk in dict.fromkeys(query_kinds):
        tops = [u for r, k in zip(rows, query_kinds, strict=True) if k == qk for u in r["top"]]
        counts: dict[str, int] = {}
        for u in tops:
            counts[kind_of[u]] = counts.get(kind_of[u], 0) + 1
        out[str(qk)] = {k: n / len(tops) for k, n in sorted(counts.items())}
    return out


# --------------------------------------------------------------------------- calibrators


def _kinds(item_kinds: Labels) -> list[str]:
    return [str(k) for k in dict.fromkeys(item_kinds)]


def fit_kind_zscore(scores: Matrix, item_kinds: Labels) -> Calibration:
    """Per item kind, standardize by the mean and std of every fit-split score on that kind."""
    slope, intercept = {}, {}
    for k in _kinds(item_kinds):
        block = scores[:, item_kinds == k].astype(np.float64)
        mu = float(block.mean())
        centered = block - mu
        peak = float(np.abs(centered).max())
        sigma = peak * float(np.sqrt(np.mean((centered / peak) ** 2))) if peak > 0 else 0.0
        if not (np.isfinite(mu) and np.isfinite(sigma) and sigma > 0):
            raise ValueError(f"kind {k!r} has constant or non-finite fit scores")
        slope[k], intercept[k] = 1.0 / sigma, -mu / sigma
    return Calibration("kind-zscore", slope, intercept)


def _softmax_terms(
    theta: Matrix, scores: Matrix, rel_weight: Matrix, kind_index: NDArray[np.intp], n_kinds: int
) -> tuple[float, Matrix, Matrix]:
    """Loss, gradient and Hessian of the listwise softmax NLL in ``(a_0..a_K-1, b_1..b_K-1)``."""
    a, b = theta[:n_kinds], np.concatenate([[0.0], theta[n_kinds:]])
    z = scores * a[kind_index] + b[kind_index]
    zmax = z.max(axis=1, keepdims=True)
    e = np.exp(z - zmax)
    norm = e.sum(axis=1, keepdims=True)
    p = e / norm
    lse = (zmax + np.log(norm))[:, 0]
    loss = float(np.mean(lse - (rel_weight * z).sum(axis=1)))
    ps, ps2, rs = p * scores, p * scores * scores, rel_weight * scores
    onehot = np.eye(n_kinds, dtype=bool)[kind_index]  # (d, K)
    m0, m1, m2 = p @ onehot, ps @ onehot, ps2 @ onehot  # (q, K) each
    r0, r1 = rel_weight @ onehot, rs @ onehot
    grad_full = np.concatenate([(m1 - r1).mean(axis=0), (m0 - r0).mean(axis=0)])
    mean_vec = np.concatenate([m1, m0], axis=1)  # E_p[phi] per query, (q, 2K)
    hess = -(mean_vec.T @ mean_vec) / scores.shape[0]
    idx = np.arange(n_kinds)
    hess[idx, idx] += m2.mean(axis=0)
    hess[idx, idx + n_kinds] += m1.mean(axis=0)
    hess[idx + n_kinds, idx] += m1.mean(axis=0)
    hess[idx + n_kinds, idx + n_kinds] += m0.mean(axis=0)
    keep = np.r_[idx, idx[1:] + n_kinds]  # b_0 = 0 fixes the softmax's shift invariance
    return loss, grad_full[keep], hess[np.ix_(keep, keep)]


MIN_SOFTMAX_SLOPE = 1e-6


def _damped_newton_step(hess: Matrix, grad: Matrix) -> Matrix:
    """Solve ``(hess + damp * I) step = -grad`` with minimal damping for a descent direction."""
    eye = np.eye(hess.shape[0])
    for damp in (0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1.0, 1e2, 1e4):
        try:
            step: Matrix = np.linalg.solve(hess + damp * eye, -grad)
        except np.linalg.LinAlgError:
            continue
        if np.isfinite(step).all() and float(grad @ step) < 0:
            return step
    return -grad


def fit_kind_softmax(
    scores: Matrix, relevant: Mask, item_kinds: Labels, *, tol: float = 1e-9, max_iter: int = 100
) -> Calibration:
    """Per-kind strictly monotone affine map fitted by listwise softmax NLL over the mixed corpus.

    Each query weighs the same: its loss is ``logsumexp_d s'_d`` minus the mean calibrated
    score of its relevant items, so it directly scores cross-kind competition. Optimization runs
    in ``kind-zscore`` standardized coordinates with ``a'_k >= MIN_SOFTMAX_SLOPE`` (preserving
    within-kind order) using projected damped Newton steps, then composes back to raw scores.
    """
    if not relevant.any(axis=1).all():
        raise ValueError("every fit query needs at least one relevant item")
    kinds = _kinds(item_kinds)
    kind_index = np.array([kinds.index(str(k)) for k in item_kinds], dtype=np.intp)
    rel_weight = relevant / relevant.sum(axis=1, keepdims=True)
    start = fit_kind_zscore(scores, item_kinds)
    std_scores = apply(start, scores, item_kinds)
    n = len(kinds)
    theta = np.concatenate([np.ones(n), np.zeros(n - 1)])
    lb = np.concatenate([np.full(n, MIN_SOFTMAX_SLOPE), np.full(n - 1, -np.inf)])
    loss, grad, hess = _softmax_terms(theta, std_scores, rel_weight, kind_index, n)
    converged = False
    for _ in range(max_iter):
        active = (theta <= lb + 1e-12) & (grad > 0)
        free = ~active
        proj_grad = np.where(free, grad, 0.0)
        if not free.any() or np.abs(proj_grad).max() < tol:
            converged = True
            break
        step = np.zeros_like(theta)
        step[free] = _damped_newton_step(hess[np.ix_(free, free)], grad[free])
        t = 1.0
        while True:
            cand = np.maximum(theta + t * step, lb)
            cand_loss, cand_grad, cand_hess = _softmax_terms(
                cand, std_scores, rel_weight, kind_index, n
            )
            if cand_loss <= loss + 1e-4 * float(grad @ (cand - theta)):
                break
            t /= 2
            if t < 1e-12:
                raise RuntimeError("kind-softmax line search found no decrease")
        theta, loss, grad, hess = cand, cand_loss, cand_grad, cand_hess
    if not converged:
        active = (theta <= lb + 1e-12) & (grad > 0)
        residual = float(np.abs(np.where(~active, grad, 0.0)).max())
        if residual >= tol:
            raise RuntimeError(f"kind-softmax did not converge: max |grad| {residual:.3g}")
    a_std = theta[:n]
    b_std = np.concatenate([[0.0], theta[n:]])
    a_raw = {k: float(a_std[i] * start.slope[k]) for i, k in enumerate(kinds)}
    b_unshifted = [float(b_std[i] + a_std[i] * start.intercept[k]) for i, k in enumerate(kinds)]
    b_raw = {k: float(b_unshifted[i] - b_unshifted[0]) for i, k in enumerate(kinds)}
    return Calibration("kind-softmax", a_raw, b_raw)


def fit(method: str, scores: Matrix, relevant: Mask, item_kinds: Labels) -> Calibration:
    """Fit ``method`` on fit-split rows only."""
    if method in ("none", "query-zscore"):
        return Calibration(method)
    if method == "kind-zscore":
        return fit_kind_zscore(scores, item_kinds)
    if method == "kind-softmax":
        return fit_kind_softmax(scores, relevant, item_kinds)
    raise ValueError(f"unknown calibrator {method!r}")


def apply(cal: Calibration, scores: Matrix, item_kinds: Labels) -> Matrix:
    """Calibrated scores (float64) for any rows: per-kind affine, per-query z-score, or none."""
    s = scores.astype(np.float64)
    if cal.method == "none":
        return s
    if cal.method == "query-zscore":
        out = np.empty_like(s)
        for k in _kinds(item_kinds):
            cols = item_kinds == k
            if cols.sum() < 2:
                raise ValueError(f"kind {k!r} has fewer than 2 items")
            block = s[:, cols]
            sigma = block.std(axis=1, keepdims=True)
            if not (sigma > 0).all():
                raise ValueError(f"kind {k!r} has a constant score row")
            out[:, cols] = (block - block.mean(axis=1, keepdims=True)) / sigma
        return out
    if cal.method not in ("kind-zscore", "kind-softmax"):
        raise ValueError(f"unknown calibrator {cal.method!r}")
    slope = np.array([cal.slope[str(k)] for k in item_kinds], dtype=np.float64)
    intercept = np.array([cal.intercept[str(k)] for k in item_kinds], dtype=np.float64)
    affine: Matrix = s * slope + intercept
    return affine


# --------------------------------------------------------------------------- selection


def stratified_folds(
    query_kinds: Labels, n_folds: int = CV_FOLDS, seed: int = CV_SEED
) -> NDArray[np.intp]:
    """Fold index per query: each kind's queries are shuffled (seeded) and dealt round-robin."""
    rng = np.random.default_rng(seed)
    folds = np.empty(len(query_kinds), dtype=np.intp)
    for k in dict.fromkeys(query_kinds):
        members = np.flatnonzero(query_kinds == k)
        folds[rng.permutation(members)] = np.arange(members.size) % n_folds
    return folds


@dataclass(frozen=True)
class Selection:
    """Cross-validated fit-split macro MRR per candidate, the pick, and every refit calibrator."""

    cv_macro_mrr: dict[str, float]
    selected: str
    calibrations: dict[str, Calibration]

    def to_json(self) -> dict[str, Any]:
        return {
            "cv_macro_mrr": self.cv_macro_mrr,
            "selected": self.selected,
            "calibrations": {m: c.to_json() for m, c in self.calibrations.items()},
        }


def select_calibrator(
    scores: Matrix,
    relevant: Mask,
    item_ids: Sequence[str],
    item_kinds: Labels,
    query_kinds: Labels,
    *,
    candidates: Iterable[str] = SELECTABLE,
    exploratory: Iterable[str] = EXPLORATORY,
    tie_margin: float = TIE_MARGIN,
) -> Selection:
    """Pick a calibrator from fit-split rows only, then refit every method on all of them.

    Each candidate's macro MRR comes from 5-fold cross-validation stratified by query kind
    (a fold is ranked by a calibrator fitted on the other four). The pick is the earliest
    candidate within ``tie_margin`` of the best, so simpler calibrators win ties.
    """
    candidates, exploratory = list(candidates), list(exploratory)
    folds = stratified_folds(query_kinds)
    cv: dict[str, float] = {}
    for method in candidates:
        rows: list[dict[str, Any]] = [{}] * len(query_kinds)
        for f in range(CV_FOLDS):
            train, test = folds != f, folds == f
            cal = fit(method, scores[train], relevant[train], item_kinds)
            ranked = rank_rows(
                apply(cal, scores[test], item_kinds),
                relevant[test],
                item_ids,
                item_kinds,
                query_kinds[test],
                top_k=0,
            )
            for i, row in zip(np.flatnonzero(test), ranked, strict=True):
                rows[i] = row
        cv[method] = macro_mrr(rows, query_kinds)
    best = max(cv.values())
    selected = next(m for m in candidates if cv[m] >= best - tie_margin)
    calibrations = {m: fit(m, scores, relevant, item_kinds) for m in candidates + exploratory}
    return Selection(cv, selected, calibrations)


def select_rows(
    matrix: NDArray[Any], query_ids: Sequence[str], target_ids: Sequence[str]
) -> NDArray[Any]:
    """Rows of ``matrix`` for ``target_ids`` in that order; every id must be present once."""
    pos = {q: i for i, q in enumerate(query_ids)}
    if len(pos) != len(query_ids):
        raise ValueError("duplicate query ids")
    missing = [q for q in target_ids if q not in pos]
    if missing:
        raise KeyError(f"{len(missing)} queries missing from the score matrix: {missing[:3]}")
    return matrix[[pos[q] for q in target_ids]]


# --------------------------------------------------------------------------- reproduction gate

GATE_MAX_KIND_MRR_DELTA = 0.002
GATE_MIN_TOP10_OVERLAP = 0.95


def reproduction_gate(
    rows: Sequence[dict[str, Any]],
    query_ids: Sequence[str],
    query_kinds: Labels,
    reference: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compare re-scored v1 queries with v1's saved ``rankings.json`` rows.

    Passes when every kind's MRR is within ``GATE_MAX_KIND_MRR_DELTA`` of v1 and the mean
    overlap of the top-10 lists is at least ``GATE_MIN_TOP10_OVERLAP``. The share of queries
    with an identical first relevant rank is reported, not gated: deep-tail ranks can move on
    bf16 noise without changing any metric.
    """

    def reciprocal(rank: int | None) -> float:
        return 1.0 / rank if rank else 0.0

    per_kind = {}
    for k in dict.fromkeys(query_kinds):
        idx = np.flatnonzero(query_kinds == k).tolist()
        now = np.mean([reciprocal(rows[i]["first_relevant_rank"]) for i in idx])
        then = np.mean([reciprocal(reference[query_ids[i]]["first_relevant_rank"]) for i in idx])
        per_kind[str(k)] = {"mrr": float(now), "v1_mrr": float(then), "delta": float(now - then)}
    overlap = float(
        np.mean(
            [
                len(set(r["top"][:10]) & set(reference[q]["top"][:10])) / 10
                for r, q in zip(rows, query_ids, strict=True)
            ]
        )
    )
    exact = float(
        np.mean(
            [
                r["first_relevant_rank"] == reference[q]["first_relevant_rank"]
                for r, q in zip(rows, query_ids, strict=True)
            ]
        )
    )
    passed = (
        all(abs(v["delta"]) <= GATE_MAX_KIND_MRR_DELTA for v in per_kind.values())
        and overlap >= GATE_MIN_TOP10_OVERLAP
    )
    return {
        "passed": bool(passed),
        "per_kind": per_kind,
        "mean_top10_overlap": overlap,
        "exact_first_rank_share": exact,
        "max_kind_mrr_delta": GATE_MAX_KIND_MRR_DELTA,
        "min_top10_overlap": GATE_MIN_TOP10_OVERLAP,
    }
