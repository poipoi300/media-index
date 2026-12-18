"""CPU tests for the ``media-index#66`` image-token cap evaluation helpers."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "src"), str(_REPO_ROOT / "evals")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from evals.omnievie_token_cap import (  # noqa: E402
    bootstrap_mean_ci,
    consecutive_runs,
    creator_labels,
    decide,
    load_records,
    ndcg_at_10,
    save_records,
    score_judgments,
    topk_rows,
    visual_tokens,
)


@pytest.mark.parametrize(
    ("size", "cap", "tokens"),
    [
        # Grids the real OmniEVIE processor produced (image_grid_thw / 4).
        ((1024, 1024), 1024, 1024),
        ((1033, 1015), 1024, 1024),
        ((3024, 4032), 1024, 972),
        ((1700, 2200), 1024, 1008),
        # A thin image under 1 MP still rounds to a multiple of 32 px.
        ((4000, 250), 1024, 1000),
        # Small photos are below both caps, so the cap changes nothing.
        ((500, 375), 1024, 192),
        ((500, 375), 4096, 192),
    ],
)
def test_visual_tokens_follow_the_processor_resize(
    size: tuple[int, int], cap: int, tokens: int
) -> None:
    assert visual_tokens(*size, cap) == tokens


def test_visual_tokens_match_transformers_smart_resize() -> None:
    qwen2_vl = pytest.importorskip("transformers.models.qwen2_vl.image_processing_qwen2_vl")
    rng = random.Random(0)
    for _ in range(20_000):
        w, h = rng.randint(16, 9000), rng.randint(16, 9000)
        if max(w, h) / min(w, h) > 200:
            continue
        for cap in (1024, 4096):
            rh, rw = qwen2_vl.smart_resize(h, w, factor=32, min_pixels=65536, max_pixels=cap * 1024)
            assert visual_tokens(w, h, cap) == (rh // 32) * (rw // 32), (w, h, cap)


def test_visual_tokens_stay_under_each_cap_for_large_photos() -> None:
    assert visual_tokens(4032, 3024, 4096) <= 4096
    assert visual_tokens(4032, 3024, 1024) <= 1024
    assert visual_tokens(4032, 3024, 4096) > 3 * visual_tokens(4032, 3024, 1024)


def test_ndcg_at_10_uses_graded_gains_and_ideal_order() -> None:
    gains = {"a": 2, "b": 1}
    assert ndcg_at_10(["a", "b", "x"], gains) == pytest.approx(1.0)
    swapped = (1 + 2 / np.log2(3)) / (2 + 1 / np.log2(3))
    assert ndcg_at_10(["b", "a"], gains) == pytest.approx(swapped)
    # A relevant page below rank 10 earns nothing.
    assert ndcg_at_10([f"x{i}" for i in range(10)] + ["a"], {"a": 1}) == 0.0


def test_bootstrap_mean_ci_resamples_whole_clusters() -> None:
    values = np.array([1.0, 1.0, 1.0, 0.0])
    clusters = np.array(["d1", "d1", "d1", "d2"])
    ci = bootstrap_mean_ci(values, clusters, n_boot=2000, seed=1)
    assert ci["clusters"] == 2 and ci["n"] == 4
    assert ci["mean"] == pytest.approx(0.75)
    # Resampling clusters can only give means of 0, 0.75 or 1 here.
    assert ci["ci_low"] == 0.0 and ci["ci_high"] == 1.0
    constant = bootstrap_mean_ci(np.full(50, 0.3), seed=0)
    assert constant["ci_low"] == pytest.approx(0.3) and constant["ci_high"] == pytest.approx(0.3)


def test_creator_labels_split_mixed_folders_by_subfolder() -> None:
    root = "/cat/"
    paths = [
        "/cat/alice/1.jpg",
        "/cat/alice/set/2.jpg",
        "/cat/mixed/bob/3.jpg",
        "/cat/mixed/4.jpg",
        "/cat/5.jpg",
    ]
    labels, leaves = creator_labels(paths, root, ["mixed"])
    assert labels.tolist() == ["alice", "alice", "mixed/bob", "mixed", "(root)"]
    assert leaves.tolist() == ["alice", "alice/set", "mixed/bob", "mixed", ""]


def test_consecutive_runs_do_not_overlap() -> None:
    idx = consecutive_runs(200, 4, 16, random.Random(3))
    assert len(idx) == 64 and len(set(idx)) == 64
    assert idx == sorted(idx)
    runs = [idx[i : i + 16] for i in range(0, 64, 16)]
    assert all(r == list(range(r[0], r[0] + 16)) for r in runs)


def test_consecutive_runs_reach_the_last_start_and_refuse_impossible_requests() -> None:
    assert consecutive_runs(16, 1, 16, random.Random(0)) == list(range(16))
    with pytest.raises(ValueError, match="do not fit"):
        consecutive_runs(30, 2, 16, random.Random(0))


def test_topk_rows_breaks_ties_by_index_and_skips_the_anchor() -> None:
    scores = np.array([0.9, 0.5, 0.9, 0.1, 0.5])
    assert topk_rows(scores, 3).tolist() == [0, 2, 1]
    assert topk_rows(scores, 2, exclude=0).tolist() == [2, 1]
    # Many exact ties at the cut-off (duplicate files): the lowest indices win.
    rng = np.random.default_rng(0)
    for _ in range(200):
        s = rng.integers(0, 3, size=40).astype(np.float64)
        want = sorted(range(40), key=lambda i: (-s[i], i))[:7]
        assert topk_rows(s, 7).tolist() == want


def test_records_round_trip_and_errors_only_when_given(tmp_path: Path) -> None:
    done = {"a.jpg": b"\x01\x02", "b.jpg": b"", "c.jpg": b"\xff" * 5}
    save_records(tmp_path / "r.npz", done)
    assert load_records(tmp_path / "r.npz") == done
    assert not (tmp_path / "errors.json").exists()
    save_records(tmp_path / "r.npz", done, {"d.jpg": "OSError: truncated"})
    assert (tmp_path / "errors.json").read_text(encoding="utf-8").count("truncated") == 1
    assert load_records(tmp_path / "missing.npz") == {}


def test_score_judgments_counts_repeats_and_leaves_unsure_out() -> None:
    key = {
        "sheets": [
            {
                "sheet": "axis_01.png",
                # Item 7 is shown twice (#1 and #4).
                "items": {"1": 7, "2": 8, "3": 9, "4": 7},
                "picks": {
                    "mu_avg:4096": [7, 8],
                    "mu_avg:1024": [7, 9],
                    "maxsim:4096": [8],
                    "maxsim:1024": [9],
                },
            }
        ]
    }
    judgments = {"axis_01.png": {"1": "yes", "2": "unsure", "3": "no", "4": "yes"}}
    r = score_judgments(key, judgments, seed=0)
    assert (r["judge_repeats"], r["judge_repeat_agreement"]) == (1, 1.0)
    assert r["unjudged_picks"] == 2  # item 8 was picked twice, both left out
    assert r["precision"] == {
        "mu_avg:4096": 1.0,
        "mu_avg:1024": 0.5,
        "maxsim:4096": pytest.approx(np.nan, nan_ok=True),
        "maxsim:1024": 0.0,
    }
    assert r["mu_avg: 1024 - 4096 per-axis mean"]["mean"] == pytest.approx(-0.5)
    # No judged maxsim:4096 pick: the axis has no difference, so nothing is averaged.
    maxsim = r["maxsim: 1024 - 4096 per-axis mean"]
    assert (maxsim["n"], maxsim["axes_without_judged_picks"]) == (0, 1)


def test_score_judgments_rejects_malformed_verdicts() -> None:
    key = {"sheets": [{"sheet": "s.png", "items": {"1": 3}, "picks": {}}]}
    with pytest.raises(ValueError, match="outside"):
        score_judgments(key, {"s.png": {"1": "Yes."}}, seed=0)
    with pytest.raises(ValueError, match="differ"):
        score_judgments(key, {"s.png": {"1": "yes", "2": "no"}}, seed=0)


def _ci(low: float, high: float) -> dict[str, float]:
    return {"ci_low": low, "ci_high": high}


def test_decide_applies_the_pre_registered_rule() -> None:
    faster = ["1024 faster", "1024 faster"]
    # Ties on quality, clearly cheaper: 1024.
    tie = decide(_ci(-0.01, 0.01), _ci(-0.002, 0.004), faster)
    assert tie["outcome"] == "default 1024"
    # Not cheaper on every workload: no rule picks a winner.
    assert decide(
        _ci(-0.01, 0.01), _ci(-0.002, 0.004), ["1024 faster", "no measurable difference"]
    )["outcome"].startswith("no single winner")
    # 4096 better beyond the margin: 4096.
    assert decide(_ci(-0.05, -0.03), _ci(-0.002, 0.004), faster)["outcome"] == "default 4096"
    # 4096 measurably better but inside the margin, 1024 cheaper: both branches hold.
    both = decide(_ci(-0.019, -0.002), _ci(-0.001, 0.004), faster)
    assert sum(both["rules"].values()) == 2
    assert both["outcome"].startswith("no single winner")


def test_symmetric_maxsim_matches_numpy_with_padding() -> None:
    torch = pytest.importorskip("torch")
    from evals.omnievie_token_cap import symmetric_maxsim

    rng = np.random.default_rng(0)

    def unit(n: int) -> np.ndarray:
        x = rng.standard_normal((n, 8)).astype(np.float32)
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    docs = [unit(5), unit(3), unit(7)]
    cents = np.zeros((3, 7, 8), dtype=np.float32)
    valid = np.zeros((3, 7), dtype=bool)
    for i, d in enumerate(docs):
        cents[i, : len(d)] = d
        valid[i, : len(d)] = True
    got = symmetric_maxsim(
        torch.from_numpy(cents[1]),
        torch.from_numpy(valid[1]),
        torch.from_numpy(cents),
        torch.from_numpy(valid),
        chunk=2,
    )
    a = docs[1]
    want = [0.5 * ((a @ d.T).max(1).mean() + (d @ a.T).max(1).mean()) for d in docs]
    np.testing.assert_allclose(got, want, rtol=1e-5)


def test_bakeoff_registers_the_1024_token_variant() -> None:
    pytest.importorskip("torch")
    from bakeoff_encoders import (  # type: ignore[import-not-found]
        OMNIEVIE_TOK1024,
        OmniEVIEEncoder,
        make_encoder,
    )

    enc = make_encoder(OMNIEVIE_TOK1024)
    assert isinstance(enc, OmniEVIEEncoder)
    assert (enc.name, enc.max_image_tokens) == ("omnievie-4b-tok1024", 1024)
    default = make_encoder("omnievie-4b")
    assert (default.name, default.max_image_tokens) == ("omnievie-4b", 4096)
