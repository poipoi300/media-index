"""Deterministic CPU tests for OmniEVIE-4B page-box localization diagnostics (``media-index#11``).

Pure NumPy/stdlib tests run under the default ``uv run pytest`` environment with no GPU, network,
or optional ``torch``/``omnievie`` dependencies. A final parity test against real
``omnievie.localize.localize_image`` runs automatically when ``omnievie`` is installed (for
example in the ``gpu-eval`` venv).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from evals.multimodal_eval import box_iou  # noqa: E402
from evals.omnievie_localization_eval import (  # noqa: E402
    FDA_EXPECTED_GRID,
    FDA_OFFICIAL_BOX,
    check_box_tolerance,
    cluster_geometry,
    compute_trivial_baselines,
    connected_components_4,
    evaluate_usability_gate,
    load_page_token_cache,
    load_query_cache,
    localize_from_clusters,
    monotone_2d_position_code,
    paired_bootstrap_ci,
    paired_cluster_bootstrap_ci,
    save_page_token_cache,
    save_query_cache,
    score_heat_lift,
    score_query_prediction,
    summarize_condition,
    theoretical_iou_ceiling,
)


def _unit_vec(idx: int, dim: int = 64) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[idx] = 1.0
    return v


def test_check_box_tolerance_matches_23x42_grid_geometry() -> None:
    ref = FDA_OFFICIAL_BOX  # cols [6, 19), rows [3, 5) on 23x42
    exact = check_box_tolerance(
        ref,
        ref,
        grid_hw=FDA_EXPECTED_GRID,
        expected_grid=FDA_EXPECTED_GRID,
        winning_contrib=0.8,
        heat_sum=2.4,
    )
    assert exact["passed"] is True
    assert exact["iou"] == pytest.approx(1.0)
    assert exact["max_abs_diff"] == pytest.approx(0.0)

    # +1 row expansion (height 2 -> 3): IoU = 2/3 >= 0.60, dy = 1/23 = 0.0435 <= 0.05 -> pass.
    plus_one_row = (6 / 42, 3 / 23, 19 / 42, 6 / 23)
    res_expand = check_box_tolerance(
        plus_one_row,
        ref,
        grid_hw=FDA_EXPECTED_GRID,
        expected_grid=FDA_EXPECTED_GRID,
        winning_contrib=0.5,
        heat_sum=1.0,
    )
    assert res_expand["passed"] is True
    assert res_expand["iou"] == pytest.approx(2 / 3, abs=1e-3)

    # 1-row shift (rows [4, 6)): IoU = 1/3 < 0.60 -> reject.
    shifted = (6 / 42, 4 / 23, 19 / 42, 6 / 23)
    res_shift = check_box_tolerance(
        shifted,
        ref,
        grid_hw=FDA_EXPECTED_GRID,
        expected_grid=FDA_EXPECTED_GRID,
        winning_contrib=0.5,
        heat_sum=1.0,
    )
    assert res_shift["passed"] is False

    # Wrong grid, zero contribution, or empty heat must fail even if coordinates match.
    assert (
        check_box_tolerance(
            ref, ref, grid_hw=(46, 84), expected_grid=FDA_EXPECTED_GRID, winning_contrib=0.5
        )["passed"]
        is False
    )
    assert (
        check_box_tolerance(
            ref,
            ref,
            grid_hw=FDA_EXPECTED_GRID,
            expected_grid=FDA_EXPECTED_GRID,
            winning_contrib=0.0,
        )["passed"]
        is False
    )
    # None pred must report contrib_ok=False, and non-finite coords must fail safely.
    none_res = check_box_tolerance(
        None, ref, grid_hw=(47, 83), expected_grid=FDA_EXPECTED_GRID, heat_sum=0.0
    )
    assert none_res["passed"] is False
    assert none_res["grid_ok"] is False
    assert none_res["contrib_ok"] is False
    assert none_res["heat_ok"] is False
    assert (
        check_box_tolerance((0.1429, float("nan"), 0.4524, 0.2174), ref, grid_hw=FDA_EXPECTED_GRID)[
            "passed"
        ]
        is False
    )


def test_zero_contribution_top_box_trap_and_empty_heat_lift() -> None:
    """When all <=5% clusters have sim <= 0.38, official localize_image emits a c=0 top_box."""
    gh, gw = 10, 10
    labels = np.zeros(gh * gw, dtype=np.int64)
    labels[0] = 1  # single cell: 1% area <= 5%
    centroids = np.stack([_unit_vec(0), _unit_vec(1)])
    # Query matches cluster 1 (sim = 0.30 <= 0.38 -> contrib = 0.0), not background cluster 0.
    q0 = np.zeros(64, dtype=np.float32)
    q0[1] = 0.30
    q0[2] = float(np.sqrt(1.0 - 0.30**2))
    q = np.stack([q0])

    loc_official = localize_from_clusters(
        q, centroids, labels, (gh, gw), max_area_ratio=0.05, require_positive_contrib=False
    )
    assert loc_official["top_box"] == (0.0, 0.0, 0.1, 0.1)
    assert loc_official["zero_contrib_top_box"] is True
    assert float(loc_official["heat_map"].sum()) == 0.0

    loc_gated = localize_from_clusters(
        q, centroids, labels, (gh, gw), max_area_ratio=0.05, require_positive_contrib=True
    )
    assert loc_gated["top_box"] is None
    assert loc_gated["zero_contrib_top_box"] is False

    row = score_query_prediction(
        loc_official,
        [(0.0, 0.0, 0.2, 0.2)],
        query_id="q0",
        domain="cs",
        page_id="p0",
        max_area_ratio=0.05,
    )
    assert row["heat_lift"] is None
    summary = summarize_condition([row], max_area_ratio=0.05)
    assert summary["zero_contrib_top_box_rate"] == 1.0
    assert summary["nonempty_heat_count"] == 0
    assert summary["median_heat_lift_filtered_cond"] is None
    assert summary["median_heat_lift_filtered_uncond"] == 0.0


def test_legacy_rounding_vs_direct_localize_boundary() -> None:
    """Verify 4-decimal rounding in run_bakeoff.py can diverge from unrounded localize_image."""
    # Grid 23 x 43 = 989 cells; a 10 x 5 = 50-cell box has exact area 50/989 = 0.050556 > 0.05,
    # whereas a 7 x 7 = 49-cell box has exact area 49/989 = 0.049545 <= 0.05.
    # For a sharper rounding flip, choose grid 100 x 100 with a box whose exact area > 0.05
    # vs rounded area <= 0.05: grid 13 x 23 = 299? Instead verify exact tie flip on contribution:
    # token 0 has c = 0.00001 (rounds to 0.0), token 1 has c = 0.00004 (rounds to 0.0).
    gh, gw = 10, 10
    labels = np.zeros(gh * gw, dtype=np.int64)
    labels[0] = 1  # cell (0, 0)
    labels[99] = 2  # cell (9, 9)
    centroids = np.stack([_unit_vec(0), _unit_vec(1), _unit_vec(2)])

    # Two query vectors: sim = 0.38001 (tok 0 -> cl 1) and sim = 0.38004 (tok 1 -> cl 2).
    q0 = np.zeros(64, dtype=np.float32)
    q0[1] = 0.38001
    q0[3] = float(np.sqrt(1.0 - q0[1] ** 2))
    q1 = np.zeros(64, dtype=np.float32)
    q1[2] = 0.38004
    q1[4] = float(np.sqrt(1.0 - q1[2] ** 2))
    q = np.stack([q0, q1])

    direct = localize_from_clusters(q, centroids, labels, (gh, gw), max_area_ratio=0.05)
    legacy = localize_from_clusters(
        q, centroids, labels, (gh, gw), max_area_ratio=0.05, round_legacy=True
    )
    # Direct picks token 1 (0.00004 > 0.00001 -> cell (9,9)); legacy ties at 0.0 -> first (0,0).
    assert direct["top_box"] == (0.9, 0.9, 1.0, 1.0)
    assert legacy["top_box"] == (0.0, 0.0, 0.1, 0.1)


def test_aug_mask_excludes_trailing_tokens_from_box_and_heat() -> None:
    gh, gw = 10, 10
    labels = np.zeros(gh * gw, dtype=np.int64)
    labels[0] = 1  # content cluster
    labels[99] = 2  # distractor cluster hit strongly by aug token
    centroids = np.stack([_unit_vec(0), _unit_vec(1), _unit_vec(2)])

    q_content = np.zeros(64, dtype=np.float32)
    q_content[1] = 0.60
    q_content[5] = float(np.sqrt(1.0 - 0.60**2))
    q_aug = _unit_vec(2)  # sim = 1.0 with cluster 2!
    q = np.stack([q_content, q_aug])
    aug_mask = np.array([False, True], dtype=bool)

    masked = localize_from_clusters(
        q, centroids, labels, (gh, gw), token_mask=~aug_mask, max_area_ratio=0.05
    )
    unmasked = localize_from_clusters(
        q, centroids, labels, (gh, gw), token_mask=None, max_area_ratio=0.05
    )
    assert masked["top_box"] == (0.0, 0.0, 0.1, 0.1)
    assert float(masked["heat_map"][9, 9]) == 0.0
    assert float(masked["heat_map"][0, 0]) > 0.0
    assert unmasked["top_box"] == (0.9, 0.9, 1.0, 1.0)


def test_scattered_cluster_fails_5pct_cap_while_lcc_and_contiguous_succeed() -> None:
    """Two clusters with 2% patch share: contiguous passes <=5%, scattered blows up to 100%."""
    gh, gw = 10, 10
    # Cluster 1: contiguous 2 cells at (0,0) and (0,1) -> bbox area = 0.02, 1 comp, fill = 1.0.
    # Cluster 2: scattered 2 cells at (0,0) and (9,9) -> bbox area = 1.00, 2 comps, fill = 0.02.
    g_contig = cluster_geometry([0, 1], gh, gw)
    assert g_contig["bbox_area"] == pytest.approx(0.02)
    assert g_contig["patch_share"] == pytest.approx(0.02)
    assert g_contig["fill_ratio"] == pytest.approx(1.0)
    assert g_contig["num_components"] == 1

    g_scat = cluster_geometry([0, 99], gh, gw)
    assert g_scat["bbox_area"] == pytest.approx(1.0)
    assert g_scat["patch_share"] == pytest.approx(0.02)
    assert g_scat["fill_ratio"] == pytest.approx(0.02)
    assert g_scat["num_components"] == 2
    assert g_scat["lcc_bbox_area"] == pytest.approx(0.01)

    labels = np.zeros(gh * gw, dtype=np.int64)
    labels[0] = 1
    labels[99] = 1  # scattered 2-cell cluster
    centroids = np.stack([_unit_vec(0), _unit_vec(1)])
    q = np.stack([_unit_vec(1)])

    loc_aabb = localize_from_clusters(q, centroids, labels, (gh, gw), max_area_ratio=0.05)
    loc_lcc = localize_from_clusters(
        q, centroids, labels, (gh, gw), max_area_ratio=0.05, use_lcc=True
    )
    assert loc_aabb["top_box"] is None
    assert loc_lcc["top_box"] == (0.0, 0.0, 0.1, 0.1)
    assert loc_lcc["min_cluster_area"] == pytest.approx(0.01)
    assert loc_lcc["median_matched_fill_ratio"] == pytest.approx(1.0)
    assert loc_lcc["median_matched_components"] == pytest.approx(1.0)


def test_max_heat_cluster_selection_beats_single_token_peak() -> None:
    gh, gw = 10, 10
    labels = np.zeros(gh * gw, dtype=np.int64)
    labels[0] = 1  # hit once with contrib 0.52 (sim 0.90)
    labels[99] = 2  # hit twice with contrib 0.32 each -> total 0.64 > 0.52
    centroids = np.stack([_unit_vec(0), _unit_vec(1), _unit_vec(2)])

    def _q_with_sim(col: int, s: float) -> np.ndarray:
        v = np.zeros(64, dtype=np.float32)
        v[col] = s
        v[5] = float(np.sqrt(1.0 - s * s))
        return v

    q = np.stack([_q_with_sim(1, 0.90), _q_with_sim(2, 0.70), _q_with_sim(2, 0.70)])
    top_tok = localize_from_clusters(
        q, centroids, labels, (gh, gw), max_area_ratio=0.05, selection_mode="top_token"
    )
    max_heat = localize_from_clusters(
        q, centroids, labels, (gh, gw), max_area_ratio=0.05, selection_mode="max_heat_cluster"
    )
    assert top_tok["top_box"] == (0.0, 0.0, 0.1, 0.1)
    assert max_heat["top_box"] == (0.9, 0.9, 1.0, 1.0)


def test_connected_components_deterministic_tie_breaking() -> None:
    # Grid gw=10. Two equal-size 3-cell components:
    # Comp A: L-shape at (0,0),(0,1),(1,0) -> bbox 2x2=4 cells.
    # Comp B: 1x3 bar at (5,5),(5,6),(5,7) -> bbox 1x3=3 cells (smaller bbox -> wins!).
    # Comp C: 1x3 bar at (3,0),(3,1),(3,2) -> 3 cells, smaller (min_r,min_c) wins over B.
    members = [0, 1, 10, 55, 56, 57, 30, 31, 32]
    comps = connected_components_4(members, gw=10)
    assert [len(c) for c in comps] == [3, 3, 3]
    assert comps[0] == [(3, 0), (3, 1), (3, 2)]
    assert comps[1] == [(5, 5), (5, 6), (5, 7)]
    assert comps[2] == [(0, 0), (0, 1), (1, 0)]


def test_degenerate_tiny_and_multibox_scoring_and_iou_ceiling() -> None:
    heat = np.zeros((10, 10), dtype=np.float32)
    heat[0, 0] = 2.0
    heat[9, 9] = 2.0

    # Tiny box strictly between cell centers (0.05, 0.05) -> inside.sum() == 0 -> lift None.
    lift_tiny, _, area_tiny, _ = score_heat_lift(heat, [(0.0, 0.0, 0.01, 0.01)], mode="cell_center")
    assert area_tiny == 0.0
    assert lift_tiny is None

    # Exact overlap mode gives non-zero overlap for the tiny box.
    lift_ex, _, area_ex, peak_ex = score_heat_lift(
        heat, [(0.0, 0.0, 0.01, 0.01)], mode="exact_overlap"
    )
    assert area_ex == pytest.approx(0.0001)
    assert lift_ex == pytest.approx(50.0)
    assert peak_ex is True

    # Degenerate zero-area box -> ceiling 0, lift None.
    assert theoretical_iou_ceiling((0.2, 0.2, 0.2, 0.5), 0.05) == 0.0
    lift_deg, _, _, _ = score_heat_lift(heat, [(0.2, 0.2, 0.2, 0.5)], mode="exact_overlap")
    assert lift_deg is None

    # Two disjoint corner boxes: set-union covers 2/100 cells = 0.02 (not 1.0 enclosing box),
    # and holds 100% of heat -> lift = 1.0 / 0.02 = 50.0.
    boxes = [(0.0, 0.0, 0.1, 0.1), (0.9, 0.9, 1.0, 1.0)]
    lift_mb, heat_in_mb, area_mb, peak_mb = score_heat_lift(heat, boxes, mode="cell_center")
    assert area_mb == pytest.approx(0.02)
    assert heat_in_mb == pytest.approx(1.0)
    assert lift_mb == pytest.approx(50.0)
    assert peak_mb is True

    # Observed IoU must never exceed continuous theoretical ceiling.
    gt = (0.1, 0.1, 0.6, 0.6)  # area 0.25
    pred = (0.2, 0.2, 0.4, 0.45)  # area 0.05 inside gt
    assert box_iou(pred, gt) <= theoretical_iou_ceiling(gt, 0.05) + 1e-12
    assert theoretical_iou_ceiling(gt, 0.05) == pytest.approx(0.2)

    bad_heat = heat.copy()
    bad_heat[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        score_heat_lift(bad_heat, [gt])


def test_monotone_2d_position_code_decreases_with_distance() -> None:
    enc = monotone_2d_position_code(20, 20, 64).reshape(20, 20, 64)
    origin = enc[0, 0]
    row_sims = [float(origin @ enc[0, c]) for c in range(20)]
    col_sims = [float(origin @ enc[r, 0]) for r in range(20)]
    diag_sims = [float(origin @ enc[k, k]) for k in range(20)]
    assert all(row_sims[i] > row_sims[i + 1] for i in range(19))
    assert all(col_sims[i] > col_sims[i + 1] for i in range(19))
    assert all(diag_sims[i] > diag_sims[i + 1] for i in range(19))
    # Immediate diagonal neighbor must beat distant same-row / same-column cells.
    assert float(origin @ enc[1, 1]) > float(origin @ enc[0, 10])
    assert float(origin @ enc[1, 1]) > float(origin @ enc[10, 0])


def test_paired_bootstrap_identities_and_validation() -> None:
    a = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    b = [x + 0.25 for x in a]
    strata = ["cs", "cs", "cs", "hr", "hr", "hr"]
    same = paired_bootstrap_ci(a, a, strata, n_boot=500, seed=0)
    assert same["diff"] == 0.0
    assert same["ci_low"] == 0.0
    assert same["ci_high"] == 0.0

    shift = paired_bootstrap_ci(a, b, strata, n_boot=500, seed=0)
    assert shift["diff"] == pytest.approx(0.25)
    assert shift["ci_low"] == pytest.approx(0.25)
    assert shift["ci_high"] == pytest.approx(0.25)

    # Reproducibility with same seed + cluster bootstrap.
    c1 = paired_cluster_bootstrap_ci(a, b, ["p0", "p0", "p1", "p2", "p3", "p3"], n_boot=300, seed=4)
    c2 = paired_cluster_bootstrap_ci(a, b, ["p0", "p0", "p1", "p2", "p3", "p3"], n_boot=300, seed=4)
    assert c1 == c2

    with pytest.raises(ValueError, match="finite"):
        paired_bootstrap_ci([0.0, float("nan")], [0.0, 1.0], ["cs", "hr"])
    with pytest.raises(ValueError, match="unsupported stat"):
        paired_cluster_bootstrap_ci(a, b, ["p0", "p0", "p1", "p2", "p3", "p3"], stat="bogus")


def test_baselines_and_usability_gate() -> None:
    gts = [[(0.25, 0.25, 0.75, 0.75)], [(0.0, 0.0, 0.1, 0.1)]]
    base = compute_trivial_baselines(gts, max_area_ratio=0.05)
    assert base["page_center_hit_rate"] == pytest.approx(0.5)
    assert base["gt_area_gt_5pct_rate"] == pytest.approx(0.5)

    good = {
        "no_prediction_rate": 0.10,
        "center_hit_rate": 0.65,
        "median_pred_area": 0.03,
        "median_heat_lift_unfiltered": 3.0,
    }
    assert evaluate_usability_gate(good, {"ci_low": 0.15})["passed"] is True
    # Giant predicted box fails the area bound even if center hit is high.
    giant = {**good, "median_pred_area": 0.25}
    assert evaluate_usability_gate(giant, {"ci_low": 0.15})["passed"] is False


def test_atomic_caches_round_trip_and_reject_manifest_mismatch(tmp_path: Path) -> None:
    manifest = {"model_id": "tencent/OmniEVIE-4B", "max_image_tokens": 1024, "gdn_kernel": "torch"}
    page_path = tmp_path / "page_tokens_1024.npz"
    entries = {
        "page:a": (np.ones((6, 64), dtype=np.float32) * 0.5, (1, 4, 6)),
        "page:b": (np.arange(12 * 64, dtype=np.float32).reshape(12, 64), (1, 6, 8)),
    }
    save_page_token_cache(page_path, entries, manifest)
    loaded = load_page_token_cache(page_path, manifest)
    assert set(loaded) == {"page:a", "page:b"}
    assert loaded["page:a"][1] == (1, 4, 6)
    np.testing.assert_array_equal(loaded["page:b"][0], entries["page:b"][0])

    with pytest.raises(ValueError, match="manifest mismatch"):
        load_page_token_cache(page_path, {**manifest, "max_image_tokens": 4096})

    q_path = tmp_path / "queries.npz"
    q_manifest = {"model_id": "tencent/OmniEVIE-4B", "num_queries": 1}
    q_entries: dict[str, dict[str, Any]] = {
        "q0": {
            "vectors": np.ones((5, 64), dtype=np.float32),
            "weights": np.array([1.2, 0.8, 1.0, 1.0, 1.0], dtype=np.float32),
            "aug_mask": np.array([False, False, True, True, True], dtype=bool),
            "vision_mask": np.zeros(5, dtype=bool),
            "has_text": True,
        }
    }
    save_query_cache(q_path, q_entries, q_manifest)
    q_loaded = load_query_cache(q_path, q_manifest)
    np.testing.assert_array_equal(q_loaded["q0"]["aug_mask"], q_entries["q0"]["aug_mask"])
    np.testing.assert_array_equal(q_loaded["q0"]["weights"], q_entries["q0"]["weights"])
    assert q_loaded["q0"]["has_text"] is True

    with pytest.raises(ValueError, match="manifest mismatch"):
        load_query_cache(q_path, {**q_manifest, "num_queries": 99})
    q_path.with_suffix(".manifest.json").unlink()
    with pytest.raises(ValueError, match="missing manifest"):
        load_query_cache(q_path, q_manifest)


def test_localize_from_clusters_matches_upstream_omnievie_when_installed() -> None:
    torch = pytest.importorskip("torch")
    omnievie = pytest.importorskip("omnievie")

    torch.manual_seed(17)
    target = torch.nn.functional.normalize(torch.randn(64), dim=-1)
    bg = torch.nn.functional.normalize(torch.randn(64), dim=-1)
    bg = torch.nn.functional.normalize(bg - (bg @ target) * target, dim=-1)
    tokens = bg.unsqueeze(0).repeat(100, 1)
    tokens[99] = target
    grid = [1, 20, 20]
    q = torch.stack([target, bg, target])
    w = torch.tensor([1.4, 0.6, 1.0], dtype=torch.float32)
    aug_mask = torch.tensor([False, False, True], dtype=torch.bool)

    ref = omnievie.localize.localize_image(
        q, tokens, grid, weights=w, token_mask=~aug_mask, budget=4, max_area_ratio=0.05
    )
    centroids, labels = omnievie.pooling.image(tokens, grid, budget=4, return_labels=True)
    got = localize_from_clusters(
        q.numpy(),
        centroids.numpy(),
        labels.numpy(),
        (10, 10),
        weights=w.numpy(),
        token_mask=~aug_mask.numpy(),
        max_area_ratio=0.05,
    )
    assert got["top_box"] == pytest.approx(ref.top_box, abs=1e-6)
    np.testing.assert_allclose(got["heat_map"], ref.heat_map.numpy(), atol=1e-6)
    assert len(got["token_hits"]) == len(ref.token_hits)
