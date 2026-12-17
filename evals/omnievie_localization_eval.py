"""Diagnostic evaluation for OmniEVIE-4B page-box localization (``media-index#11``).

Pure NumPy/stdlib geometry, clustering-scatter, multi-box, bootstrap, and reporting helpers live
in the first half so ``uv run pytest`` and strict ``uv run mypy src tests`` cover them without
requiring ``torch``, ``omnievie``, ``scikit-learn``, or ``polars``. GPU extraction, ST-HAC Ward
clustering, and public demo fetching lazy-import those optional dependencies inside the CLI paths.

Typical usage (from the ``gpu-eval`` venv, serialized with any concurrent GPU work)::

    HF_HUB_OFFLINE=0 python evals/omnievie_localization_eval.py --fetch-demo
    HF_HUB_OFFLINE=1 python evals/omnievie_localization_eval.py --run-demo --run-vidore \\
        --report evals/results/omnievie_localization_v1
"""

from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import importlib
import importlib.metadata as md
import json
import math
import os
import platform
import subprocess
import sys
import time
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from evals.multimodal_eval import box_iou  # noqa: E402

Box = tuple[float, float, float, float]

DEFAULT_MODEL_ID = "tencent/OmniEVIE-4B"
VIDORE_PHARMA_REPO = "vidore/vidore_v3_pharmaceuticals"
VIDORE_PHARMA_REV = "3abd4aa8a9445fb5538a78a19ba50bd57bd22b5c"
FDA_CORPUS_ID = 2206
FDA_QUICKSTART_QUERY = "Did the FDA's 2018 Strategic Policy Roadmap eliminate clinical trials?"
FDA_FIG7_QUERY = (
    "Did the FDA's 2018 Strategic Policy Roadmap eliminate the need for "
    "clinical trials in biosimilar approval processes?"
)
FDA_OFFICIAL_BOX: Box = (0.1429, 0.1304, 0.4524, 0.2174)
FDA_EXPECTED_GRID: tuple[int, int] = (23, 42)
FDA_TOL_MAX_ABS_DIFF = 0.05
FDA_TOL_MIN_IOU = 0.60

DENMARK_ITEM_ID = "page:vidore_v3_hr:414"
DENMARK_QUERY = (
    "Did the share of part-time contracts for EU movers in Denmark decrease from 2022 to 2023?"
)

NOISE_THETA = 0.38
QUANT_SCALE = 127.0
STHAC_BUDGET = 128

DEFAULT_DATASET = Path.home() / ".cache/media-index/evals/public-bakeoff-v1/dataset.json"
DEFAULT_DENMARK_PAGE = (
    Path.home() / ".cache/media-index/evals/public-bakeoff-v1/page/vidore_v3_hr-414.png"
)
DEFAULT_VIDORE_ROOT = Path.home() / ".cache/media-index/evals/public"
DEFAULT_DEMO_DIR = Path.home() / ".cache/media-index/evals/public/omnievie-demo"
DEFAULT_RUN_DIR = Path.home() / ".cache/media-index/evals/runs/omnievie-localization-v1"


# --------------------------------------------------------------------------- pure NumPy/stdlib core


def sha256_file(path: Path) -> str:
    """Return lowercase hex SHA-256 of ``path``."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def box_area(box: Box) -> float:
    """Normalized area of ``(x0, y0, x1, y1)`` clamped to non-negative."""
    return max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))


def box_center_in(pred: Box, gt: Box) -> bool:
    """Whether the center of ``pred`` lies inside ``gt`` (inclusive boundaries)."""
    cx = 0.5 * (pred[0] + pred[2])
    cy = 0.5 * (pred[1] + pred[3])
    return gt[0] <= cx <= gt[2] and gt[1] <= cy <= gt[3]


def theoretical_iou_ceiling(gt: Box, max_area_ratio: float) -> float:
    """Exact upper bound on ``box_iou(pred, gt)`` when ``box_area(pred) <= max_area_ratio``."""
    gt_area = box_area(gt)
    if gt_area <= 1e-12 or max_area_ratio <= 0.0:
        return 0.0
    if gt_area <= max_area_ratio:
        return 1.0
    return float(max_area_ratio / gt_area)


def check_box_tolerance(
    pred: Box | None,
    ref: Box,
    *,
    grid_hw: tuple[int, int] | None = None,
    expected_grid: tuple[int, int] | None = None,
    max_abs_diff: float = FDA_TOL_MAX_ABS_DIFF,
    min_iou: float = FDA_TOL_MIN_IOU,
    winning_contrib: float | None = None,
    heat_sum: float | None = None,
) -> dict[str, Any]:
    """Evaluate a predicted box against a pre-registered reference box and tolerance."""
    grid_ok = expected_grid is None or grid_hw == expected_grid
    heat_ok = (
        False
        if heat_sum is not None and not math.isfinite(heat_sum)
        else (heat_sum is None or heat_sum > 0.0)
    )
    if pred is None:
        return {
            "passed": False,
            "pred": None,
            "ref": list(ref),
            "grid_hw": list(grid_hw) if grid_hw is not None else None,
            "grid_ok": grid_ok,
            "contrib_ok": False,
            "heat_ok": False if heat_sum is None else heat_ok,
            "iou": 0.0,
            "max_abs_diff": None,
        }
    if not (all(math.isfinite(v) for v in pred) and all(math.isfinite(v) for v in ref)):
        return {
            "passed": False,
            "pred": None,
            "ref": list(ref),
            "grid_hw": list(grid_hw) if grid_hw is not None else None,
            "grid_ok": grid_ok,
            "contrib_ok": False,
            "heat_ok": heat_ok,
            "iou": 0.0,
            "max_abs_diff": None,
        }
    contrib_ok = winning_contrib is None or (
        math.isfinite(winning_contrib) and winning_contrib > 0.0
    )
    iou = float(box_iou(pred, ref))
    diff = max(abs(float(a) - float(b)) for a, b in zip(pred, ref, strict=True))
    passed = grid_ok and contrib_ok and heat_ok and diff <= max_abs_diff and iou >= min_iou
    return {
        "passed": passed,
        "pred": [round(float(v), 4) for v in pred],
        "ref": [round(float(v), 4) for v in ref],
        "grid_hw": list(grid_hw) if grid_hw is not None else None,
        "grid_ok": grid_ok,
        "contrib_ok": contrib_ok,
        "heat_ok": heat_ok,
        "iou": round(iou, 6),
        "max_abs_diff": round(diff, 6),
    }


def connected_components_4(members: Sequence[int], gw: int) -> list[list[tuple[int, int]]]:
    """4-connected components of raster-indexed grid cells, deterministically ordered.

    Sorted by: patch count descending, bounding-box cell area ascending, ``(min_row, min_col)``
    ascending.
    """
    if gw <= 0:
        raise ValueError(f"gw must be positive, got {gw}")
    remaining = {(int(p) // gw, int(p) % gw) for p in members}
    components: list[list[tuple[int, int]]] = []
    while remaining:
        start = min(remaining)
        queue: deque[tuple[int, int]] = deque([start])
        remaining.remove(start)
        comp: list[tuple[int, int]] = []
        while queue:
            r, c = queue.popleft()
            comp.append((r, c))
            for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if (nr, nc) in remaining:
                    remaining.remove((nr, nc))
                    queue.append((nr, nc))
        comp.sort()
        components.append(comp)

    def _key(comp: list[tuple[int, int]]) -> tuple[int, int, int, int]:
        rows = [r for r, _ in comp]
        cols = [c for _, c in comp]
        bbox_cells = (max(rows) - min(rows) + 1) * (max(cols) - min(cols) + 1)
        return (-len(comp), bbox_cells, min(rows), min(cols))

    components.sort(key=_key)
    return components


def cluster_geometry(members: Sequence[int], gh: int, gw: int) -> dict[str, Any]:
    """Compute AABB, patch share, fill ratio, and largest 4-connected component for a cluster."""
    if gh <= 0 or gw <= 0:
        raise ValueError(f"grid dimensions must be positive, got {(gh, gw)}")
    if not members:
        raise ValueError("cluster must contain at least one member")
    total_cells = float(gh * gw)
    rows = [int(p) // gw for p in members]
    cols = [int(p) % gw for p in members]
    box_grid = (min(cols), min(rows), max(cols) + 1, max(rows) + 1)
    box_norm: Box = (box_grid[0] / gw, box_grid[1] / gh, box_grid[2] / gw, box_grid[3] / gh)
    bbox_area = box_area(box_norm)
    patch_count = len(set(int(p) for p in members))
    patch_share = patch_count / total_cells
    fill_ratio = patch_share / bbox_area if bbox_area > 0.0 else 0.0

    comps = connected_components_4(members, gw)
    lcc = comps[0]
    lcc_rows = [r for r, _ in lcc]
    lcc_cols = [c for _, c in lcc]
    lcc_box_grid = (min(lcc_cols), min(lcc_rows), max(lcc_cols) + 1, max(lcc_rows) + 1)
    lcc_box_norm: Box = (
        lcc_box_grid[0] / gw,
        lcc_box_grid[1] / gh,
        lcc_box_grid[2] / gw,
        lcc_box_grid[3] / gh,
    )
    return {
        "box_grid": box_grid,
        "box_norm": box_norm,
        "bbox_area": bbox_area,
        "patch_count": patch_count,
        "patch_share": patch_share,
        "fill_ratio": fill_ratio,
        "num_components": len(comps),
        "lcc_box_norm": lcc_box_norm,
        "lcc_bbox_area": box_area(lcc_box_norm),
        "lcc_patch_share": len(lcc) / total_cells,
        "lcc_cells": lcc,
    }


def quantize_centroids_np(centroids: np.ndarray) -> np.ndarray:
    """Match ``omnievie.localize._quantize_centroids`` in float32 NumPy."""
    c = np.asarray(centroids, dtype=np.float32)
    norms = np.maximum(np.linalg.norm(c, axis=-1, keepdims=True), 1e-12)
    unit = c / norms
    return np.asarray(
        np.clip(np.rint(unit * QUANT_SCALE), -127.0, 127.0) / QUANT_SCALE, dtype=np.float32
    )


def localize_from_clusters(
    query_vectors: np.ndarray,
    centroids: np.ndarray,
    labels: np.ndarray,
    grid_hw: tuple[int, int],
    *,
    weights: np.ndarray | None = None,
    token_mask: np.ndarray | None = None,
    max_area_ratio: float | None = 0.05,
    require_positive_contrib: bool = False,
    selection_mode: str = "top_token",
    use_lcc: bool = False,
    round_legacy: bool = False,
) -> dict[str, Any]:
    """Pure-NumPy equivalent of ``omnievie.localize.localize_image`` with ablation switches.

    - ``selection_mode="top_token"`` + ``require_positive_contrib=False`` + ``use_lcc=False`` +
      ``round_legacy=False`` matches upstream ``omnievie.localize.localize_image`` verbatim.
    - ``round_legacy=True`` reproduces ``evals/run_bakeoff.py:231-241`` (unfiltered heat map,
      then 4-decimal rounded ``box_norm`` area check and 4-decimal rounded ``contribution`` argmax).
    - ``selection_mode="max_heat_cluster"`` picks the surviving cluster with highest total
      positive token contribution instead of the single highest-contribution token.
    """
    gh, gw = grid_hw
    if labels.shape[0] != gh * gw:
        raise ValueError(f"labels length {labels.shape[0]} != grid {gh}*{gw}")
    if selection_mode not in ("top_token", "max_heat_cluster"):
        raise ValueError(f"unknown selection_mode {selection_mode!r}")

    q = np.asarray(query_vectors, dtype=np.float32)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    w = (
        np.ones(q.shape[0], dtype=np.float32)
        if weights is None
        else np.asarray(weights, dtype=np.float32)
    )
    if token_mask is None:
        keep = list(range(q.shape[0]))
    else:
        keep = [int(i) for i in np.flatnonzero(np.asarray(token_mask, dtype=bool))]
    if not keep:
        keep = list(range(q.shape[0]))

    u = q[keep]
    wk = w[keep]
    mu = quantize_centroids_np(centroids)
    sims = u @ mu.T
    arg = np.argmax(sims, axis=-1)
    sim = sims[np.arange(len(keep)), arg]
    contrib = wk * np.maximum(sim - NOISE_THETA, 0.0)

    # Precompute geometry only for clusters actually matched by query tokens.
    members_by_cluster: dict[int, list[int]] = {}
    geom_by_cluster: dict[int, dict[str, Any]] = {}
    for k in sorted({int(v) for v in arg.tolist()}):
        m = [int(i) for i in np.flatnonzero(labels == k)]
        members_by_cluster[k] = m
        geom_by_cluster[k] = cluster_geometry(m, gh, gw)

    heat = np.zeros((gh, gw), dtype=np.float32)
    hits: list[dict[str, Any]] = []
    best_box: Box | None = None
    best_contrib = 0.0 if require_positive_contrib else -1.0
    cluster_heat_sum: dict[int, float] = {}
    cluster_box_map: dict[int, Box] = {}

    matched_bbox_areas: list[float] = []
    matched_patch_shares: list[float] = []
    matched_fill_ratios: list[float] = []
    matched_components: list[int] = []

    for idx, orig_idx in enumerate(keep):
        k = int(arg[idx])
        c = float(contrib[idx])
        geom = geom_by_cluster[k]
        if use_lcc:
            box_norm: Box = geom["lcc_box_norm"]
            area_ratio = float(geom["lcc_bbox_area"])
            eff_patch_share = float(geom["lcc_patch_share"])
            eff_fill_ratio = eff_patch_share / area_ratio if area_ratio > 0.0 else 0.0
            eff_components = 1
            cells = geom["lcc_cells"]
        else:
            box_norm = geom["box_norm"]
            area_ratio = float(geom["bbox_area"])
            eff_patch_share = float(geom["patch_share"])
            eff_fill_ratio = float(geom["fill_ratio"])
            eff_components = int(geom["num_components"])
            cells = [(p // gw, p % gw) for p in members_by_cluster[k]]

        matched_bbox_areas.append(area_ratio)
        matched_patch_shares.append(eff_patch_share)
        matched_fill_ratios.append(eff_fill_ratio)
        matched_components.append(eff_components)

        if not round_legacy and max_area_ratio is not None and area_ratio > max_area_ratio:
            continue
        if c > 0.0:
            for r, col in cells:
                heat[r, col] += c
        if not round_legacy:
            if selection_mode == "top_token":
                if c > best_contrib:
                    best_contrib = c
                    best_box = box_norm
            else:
                cluster_heat_sum[k] = cluster_heat_sum.get(k, 0.0) + c
                cluster_box_map[k] = box_norm
        hits.append(
            {
                "token_idx": orig_idx,
                "cluster": k,
                "score": round(float(sim[idx]), 4),
                "weight": round(float(wk[idx]), 4),
                "contribution": round(c, 4),
                "contribution_raw": c,
                "box_norm": tuple(round(v, 4) for v in box_norm),
                "box_norm_raw": box_norm,
                "area_ratio": area_ratio,
                "patch_share": eff_patch_share,
                "fill_ratio": eff_fill_ratio,
                "num_components": eff_components,
            }
        )

    if round_legacy:
        small = [
            h for h in hits if max_area_ratio is None or box_area(h["box_norm"]) <= max_area_ratio
        ]
        if small:
            winner = max(small, key=lambda h: float(h["contribution"]))
            best_box = tuple(float(v) for v in winner["box_norm"])  # type: ignore[assignment]
            best_contrib = float(winner["contribution_raw"])
        else:
            best_box = None
            best_contrib = -1.0
    elif selection_mode == "max_heat_cluster":
        candidates = [
            (tot, k)
            for k, tot in cluster_heat_sum.items()
            if (tot > 0.0 if require_positive_contrib else tot >= 0.0)
        ]
        if candidates:
            # Deterministic tie-break: higher heat sum, then lower cluster id.
            best_tot, best_k = max(candidates, key=lambda pair: (pair[0], -pair[1]))
            best_box = cluster_box_map[best_k]
            best_contrib = best_tot
        else:
            best_box = None
            best_contrib = -1.0

    zero_contrib_top_box = best_box is not None and best_contrib <= 0.0
    return {
        "grid_hw": (gh, gw),
        "heat_map": heat,
        "top_box": best_box,
        "winning_contrib": best_contrib if best_box is not None else None,
        "zero_contrib_top_box": zero_contrib_top_box,
        "token_hits": hits,
        "min_cluster_area": min(matched_bbox_areas) if matched_bbox_areas else None,
        "median_matched_bbox_area": float(np.median(matched_bbox_areas))
        if matched_bbox_areas
        else None,
        "median_matched_patch_share": float(np.median(matched_patch_shares))
        if matched_patch_shares
        else None,
        "median_matched_fill_ratio": float(np.median(matched_fill_ratios))
        if matched_fill_ratios
        else None,
        "median_matched_components": float(np.median(matched_components))
        if matched_components
        else None,
    }


def score_heat_lift(
    heat_map: np.ndarray,
    gt_boxes: Sequence[Box],
    *,
    mode: str = "cell_center",
) -> tuple[float | None, float | None, float, bool]:
    """Compute ``(heat_lift, heat_in_gt, gt_area_eff, heat_peak_in_gt)`` over ``gt_boxes``.

    - ``mode="cell_center"`` matches ``evals/run_bakeoff.py:248-254`` (grid cell centers inside
      the set-union of ``gt_boxes``).
    - ``mode="exact_overlap"`` computes exact per-cell fractional area overlap for a single box
      (and falls back to cell-center set-union if multiple boxes are supplied).
    """
    heat = np.asarray(heat_map, dtype=np.float64)
    if not np.all(np.isfinite(heat)):
        raise ValueError("heat_map must contain only finite values")
    gh, gw = heat.shape
    total = float(heat.sum())
    if not gt_boxes or gh <= 0 or gw <= 0:
        return None, None, 0.0, False

    if mode == "exact_overlap" and len(gt_boxes) == 1:
        gt = gt_boxes[0]
        x0 = np.arange(gw, dtype=np.float64) / gw
        x1 = (np.arange(gw, dtype=np.float64) + 1.0) / gw
        y0 = np.arange(gh, dtype=np.float64) / gh
        y1 = (np.arange(gh, dtype=np.float64) + 1.0) / gh
        wx = np.maximum(0.0, np.minimum(x1, gt[2]) - np.maximum(x0, gt[0])) * gw
        wy = np.maximum(0.0, np.minimum(y1, gt[3]) - np.maximum(y0, gt[1])) * gh
        frac = wy[:, None] * wx[None, :]
        area = float(frac.mean())
        if total <= 0.0 or area <= 1e-12:
            return None, None, area, False
        heat_in = float((heat * frac).sum()) / total
        peak_flat = int(np.argmax(heat))
        pr, pc = divmod(peak_flat, gw)
        peak_in = bool(frac[pr, pc] > 0.0)
        return heat_in / area, heat_in, area, peak_in

    cy, cx = (np.mgrid[0:gh, 0:gw] + 0.5) / np.array([gh, gw], dtype=np.float64)[:, None, None]
    inside = np.zeros((gh, gw), dtype=bool)
    for gt in gt_boxes:
        inside |= (cx >= gt[0]) & (cx <= gt[2]) & (cy >= gt[1]) & (cy <= gt[3])
    area = float(inside.mean())
    if total <= 0.0:
        return None, None, area, False
    peak_flat = int(np.argmax(heat))
    pr, pc = divmod(peak_flat, gw)
    peak_in = bool(inside[pr, pc])
    if area <= 0.0:
        return None, None, area, peak_in
    heat_in = float(heat[inside].sum()) / total
    return heat_in / area, heat_in, area, peak_in


def score_query_prediction(
    loc: Mapping[str, Any],
    gt_boxes: Sequence[Box],
    *,
    query_id: str,
    domain: str,
    page_id: str,
    max_area_ratio: float | None,
) -> dict[str, Any]:
    """Score one localization output against primary ``gt_boxes[0]`` and optional all boxes."""
    gt0 = gt_boxes[0]
    pred: Box | None = loc["top_box"]
    iou = float(box_iou(pred, gt0)) if pred is not None else 0.0
    center_in = box_center_in(pred, gt0) if pred is not None else False
    pred_area = box_area(pred) if pred is not None else None
    heat_map = loc["heat_map"]
    lift, heat_in, gt_grid_area, peak_in = score_heat_lift(heat_map, [gt0], mode="cell_center")
    lift_exact, _, _, _ = score_heat_lift(heat_map, [gt0], mode="exact_overlap")

    any_center = any(box_center_in(pred, b) for b in gt_boxes) if pred is not None else False
    max_iou = max((float(box_iou(pred, b)) for b in gt_boxes), default=0.0) if pred else 0.0
    mb_lift, _, _, mb_peak = score_heat_lift(heat_map, gt_boxes, mode="cell_center")

    cap = 1.0 if max_area_ratio is None else max_area_ratio
    return {
        "query_id": query_id,
        "domain": domain,
        "page_id": page_id,
        "pred": [round(float(v), 4) for v in pred] if pred is not None else None,
        "gt": [round(float(v), 4) for v in gt0],
        "num_gt_boxes": len(gt_boxes),
        "gt_area_cont": round(box_area(gt0), 6),
        "gt_area_grid": round(gt_grid_area, 6),
        "pred_area": round(pred_area, 6) if pred_area is not None else None,
        "iou": round(iou, 6),
        "iou_ceiling": round(theoretical_iou_ceiling(gt0, cap), 6),
        "center_in_gt": bool(center_in),
        "zero_contrib_top_box": bool(loc["zero_contrib_top_box"]),
        "winning_contrib": round(float(loc["winning_contrib"]), 6)
        if loc["winning_contrib"] is not None
        else None,
        "heat_lift": round(lift, 6) if lift is not None else None,
        "heat_lift_exact": round(lift_exact, 6) if lift_exact is not None else None,
        "heat_in_gt": round(heat_in, 6) if heat_in is not None else None,
        "heat_peak_in_gt": bool(peak_in),
        "min_cluster_area": round(float(loc["min_cluster_area"]), 6)
        if loc["min_cluster_area"] is not None
        else None,
        "median_matched_bbox_area": round(float(loc["median_matched_bbox_area"]), 6)
        if loc["median_matched_bbox_area"] is not None
        else None,
        "median_matched_patch_share": round(float(loc["median_matched_patch_share"]), 6)
        if loc["median_matched_patch_share"] is not None
        else None,
        "median_matched_fill_ratio": round(float(loc["median_matched_fill_ratio"]), 6)
        if loc["median_matched_fill_ratio"] is not None
        else None,
        "median_matched_components": round(float(loc["median_matched_components"]), 4)
        if loc["median_matched_components"] is not None
        else None,
        "multibox_center_in_gt": bool(any_center),
        "multibox_max_iou": round(max_iou, 6),
        "multibox_heat_lift": round(mb_lift, 6) if mb_lift is not None else None,
        "multibox_heat_peak_in_gt": bool(mb_peak),
    }


def _round_median(values: Sequence[float], ndigits: int = 6) -> float | None:
    if not values:
        return None
    return round(float(np.median(np.asarray(values, dtype=np.float64))), ndigits)


def summarize_condition(
    rows: Sequence[Mapping[str, Any]],
    *,
    unfiltered_rows: Sequence[Mapping[str, Any]] | None = None,
    max_area_ratio: float | None,
) -> dict[str, Any]:
    """Aggregate per-query rows cleanly without survivor bias or empty-median NaNs."""
    n = len(rows)
    if n == 0:
        raise ValueError("rows must be non-empty")
    unfilt = rows if unfiltered_rows is None else unfiltered_rows
    if len(unfilt) != n:
        raise ValueError("unfiltered_rows length must match rows")

    pred_areas = [float(r["pred_area"]) for r in rows if r["pred_area"] is not None]
    filt_lifts_cond = [float(r["heat_lift"]) for r in rows if r["heat_lift"] is not None]
    filt_lifts_uncond = [float(r["heat_lift"]) if r["heat_lift"] is not None else 0.0 for r in rows]
    unfilt_lifts = [float(r["heat_lift"]) if r["heat_lift"] is not None else 0.0 for r in unfilt]
    unfilt_lifts_exact = [
        float(r["heat_lift_exact"]) if r["heat_lift_exact"] is not None else 0.0 for r in unfilt
    ]
    mb_unfilt_lifts = [
        float(r["multibox_heat_lift"]) if r["multibox_heat_lift"] is not None else 0.0
        for r in unfilt
    ]
    min_areas = [float(r["min_cluster_area"]) for r in unfilt if r["min_cluster_area"] is not None]
    bbox_areas = [
        float(r["median_matched_bbox_area"])
        for r in unfilt
        if r["median_matched_bbox_area"] is not None
    ]
    patch_shares = [
        float(r["median_matched_patch_share"])
        for r in unfilt
        if r["median_matched_patch_share"] is not None
    ]
    fill_ratios = [
        float(r["median_matched_fill_ratio"])
        for r in unfilt
        if r["median_matched_fill_ratio"] is not None
    ]
    comp_counts = [
        float(r["median_matched_components"])
        for r in unfilt
        if r["median_matched_components"] is not None
    ]

    return {
        "queries": n,
        "max_area_ratio": max_area_ratio,
        "no_prediction_rate": round(float(np.mean([r["pred"] is None for r in rows])), 6),
        "pred_count": len(pred_areas),
        "zero_contrib_top_box_rate": round(
            float(np.mean([bool(r["zero_contrib_top_box"]) for r in rows])), 6
        ),
        "mean_iou": round(float(np.mean([float(r["iou"]) for r in rows])), 6),
        "center_hit_rate": round(float(np.mean([bool(r["center_in_gt"]) for r in rows])), 6),
        "median_pred_area": _round_median(pred_areas, 6),
        "median_heat_lift_unfiltered": round(float(np.median(unfilt_lifts)), 6),
        "median_heat_lift_unfiltered_exact": round(float(np.median(unfilt_lifts_exact)), 6),
        "median_heat_lift_filtered_uncond": round(float(np.median(filt_lifts_uncond)), 6),
        "median_heat_lift_filtered_cond": _round_median(filt_lifts_cond, 6),
        "nonempty_heat_count": len(filt_lifts_cond),
        "nonempty_heat_rate": round(len(filt_lifts_cond) / n, 6),
        "heat_peak_in_gt_rate": round(
            float(np.mean([bool(r["heat_peak_in_gt"]) for r in rows])), 6
        ),
        "heat_peak_in_gt_unfiltered_rate": round(
            float(np.mean([bool(r["heat_peak_in_gt"]) for r in unfilt])), 6
        ),
        "median_min_cluster_area": _round_median(min_areas, 6),
        "median_matched_bbox_area": _round_median(bbox_areas, 6),
        "median_matched_patch_share": _round_median(patch_shares, 6),
        "median_matched_fill_ratio": _round_median(fill_ratios, 6),
        "median_matched_components": _round_median(comp_counts, 4),
        "multibox_center_hit_rate": round(
            float(np.mean([bool(r["multibox_center_in_gt"]) for r in rows])), 6
        ),
        "multibox_mean_max_iou": round(
            float(np.mean([float(r["multibox_max_iou"]) for r in rows])), 6
        ),
        "multibox_median_heat_lift_unfiltered": round(float(np.median(mb_unfilt_lifts)), 6),
    }


def paired_bootstrap_ci(
    values_a: Sequence[float],
    values_b: Sequence[float],
    strata: Sequence[str],
    *,
    stat: str = "mean",
    n_boot: int = 10_000,
    seed: int = 0,
) -> dict[str, float]:
    """Stratified paired bootstrap 95% CI for ``stat(b) - stat(a)`` (unweighted overall)."""
    if not values_a or len(values_a) != len(values_b) or len(values_a) != len(strata):
        raise ValueError("values_a, values_b, and strata must be non-empty and equal length")
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("bootstrap inputs must be finite (no None/NaN/inf)")
    if stat not in ("mean", "median"):
        raise ValueError(f"unsupported stat {stat!r}")

    fn = np.mean if stat == "mean" else np.median
    pt_a = float(fn(a))
    pt_b = float(fn(b))
    diff = pt_b - pt_a

    by_stratum: dict[str, np.ndarray] = {}
    for s in sorted(set(strata)):
        by_stratum[s] = np.asarray([i for i, v in enumerate(strata) if v == s], dtype=np.int64)

    rng = np.random.default_rng(seed)
    # Vectorized sampling across strata: shape (n_boot, n)
    idx_parts = [
        idxs[rng.integers(0, len(idxs), size=(n_boot, len(idxs)))] for idxs in by_stratum.values()
    ]
    sample_idx = np.concatenate(idx_parts, axis=1)
    if stat == "mean":
        diffs = b[sample_idx].mean(axis=1) - a[sample_idx].mean(axis=1)
    else:
        diffs = np.median(b[sample_idx], axis=1) - np.median(a[sample_idx], axis=1)
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return {
        "a": round(pt_a, 6),
        "b": round(pt_b, 6),
        "diff": round(diff, 6),
        "ci_low": round(float(lo), 6),
        "ci_high": round(float(hi), 6),
    }


def paired_cluster_bootstrap_ci(
    values_a: Sequence[float],
    values_b: Sequence[float],
    clusters: Sequence[str],
    *,
    stat: str = "mean",
    n_boot: int = 10_000,
    seed: int = 0,
) -> dict[str, float]:
    """Page-clustered paired bootstrap 95% CI sensitivity check for shared pages."""
    if not values_a or len(values_a) != len(values_b) or len(values_a) != len(clusters):
        raise ValueError("inputs must be non-empty and equal length")
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("bootstrap inputs must be finite")
    if stat not in ("mean", "median"):
        raise ValueError(f"unsupported stat {stat!r}")
    fn = np.mean if stat == "mean" else np.median
    pt_a, pt_b = float(fn(a)), float(fn(b))
    groups: list[list[int]] = []
    seen: dict[str, int] = {}
    for i, cid in enumerate(clusters):
        if cid not in seen:
            seen[cid] = len(groups)
            groups.append([])
        groups[seen[cid]].append(i)
    rng = np.random.default_rng(seed)
    n_groups = len(groups)
    diffs = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        picks = rng.integers(0, n_groups, size=n_groups)
        idx = [i for g in picks for i in groups[int(g)]]
        diffs[k] = float(fn(b[idx]) - fn(a[idx]))
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return {
        "a": round(pt_a, 6),
        "b": round(pt_b, 6),
        "diff": round(pt_b - pt_a, 6),
        "ci_low": round(float(lo), 6),
        "ci_high": round(float(hi), 6),
    }


def compute_trivial_baselines(
    gt_boxes_list: Sequence[Sequence[Box]],
    *,
    max_area_ratio: float = 0.05,
) -> dict[str, Any]:
    """Trivial baselines and theoretical IoU ceiling for the 99 boxed ViDoRe queries."""
    if not gt_boxes_list:
        raise ValueError("gt_boxes_list must be non-empty")
    gt0s = [boxes[0] for boxes in gt_boxes_list]
    side = math.sqrt(max_area_ratio)
    center_box: Box = (0.5 - side / 2.0, 0.5 - side / 2.0, 0.5 + side / 2.0, 0.5 + side / 2.0)
    full_box: Box = (0.0, 0.0, 1.0, 1.0)

    center_hits = [1.0 if box_center_in(center_box, gt) else 0.0 for gt in gt0s]
    center_hits_mb = [
        1.0 if any(box_center_in(center_box, b) for b in boxes) else 0.0 for boxes in gt_boxes_list
    ]
    center_ious = [float(box_iou(center_box, gt)) for gt in gt0s]
    full_ious = [float(box_iou(full_box, gt)) for gt in gt0s]
    gt_areas = [box_area(gt) for gt in gt0s]
    ceilings = [theoretical_iou_ceiling(gt, max_area_ratio) for gt in gt0s]
    return {
        "queries": len(gt0s),
        "max_area_ratio": max_area_ratio,
        "page_center_hit_rate": round(float(np.mean(center_hits)), 6),
        "page_center_hit_rate_multibox": round(float(np.mean(center_hits_mb)), 6),
        "page_center_hits_per_query": center_hits,
        "centered_5pct_box": [round(v, 4) for v in center_box],
        "centered_5pct_box_mean_iou": round(float(np.mean(center_ious)), 6),
        "full_page_box_mean_iou": round(float(np.mean(full_ious)), 6),
        "uniform_random_point_expected_hit_rate": round(float(np.mean(gt_areas)), 6),
        "chance_heat_lift": 1.0,
        "gt_area_min": round(min(gt_areas), 6),
        "gt_area_median": round(float(np.median(gt_areas)), 6),
        "gt_area_mean": round(float(np.mean(gt_areas)), 6),
        "gt_area_max": round(max(gt_areas), 6),
        "gt_area_gt_5pct_rate": round(float(np.mean([a > max_area_ratio for a in gt_areas])), 6),
        "iou_ceiling_5pct_mean": round(float(np.mean(ceilings)), 6),
        "iou_ceiling_5pct_median": round(float(np.median(ceilings)), 6),
    }


def monotone_2d_position_code(gh: int, gw: int, dim: int) -> np.ndarray:
    """Monotonic 2D sinusoidal position code (frequencies in ``[pi/4, pi]`` per axis)."""
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, gh, dtype=np.float32),
        np.linspace(0.0, 1.0, gw, dtype=np.float32),
        indexing="ij",
    )
    x = xx.reshape(-1, 1)
    y = yy.reshape(-1, 1)
    quarter = max(1, dim // 4)
    freqs = np.linspace(0.25 * math.pi, math.pi, quarter, dtype=np.float32)[None, :]
    enc = np.concatenate(
        [np.sin(x * freqs), np.cos(x * freqs), np.sin(y * freqs), np.cos(y * freqs)], axis=1
    )
    if enc.shape[1] < dim:
        enc = np.pad(enc, ((0, 0), (0, dim - enc.shape[1])))
    enc = enc[:, :dim]
    norms = np.maximum(np.linalg.norm(enc, axis=-1, keepdims=True), 1e-8)
    return np.asarray(enc / norms, dtype=np.float32)


def evaluate_usability_gate(
    summary: Mapping[str, Any],
    center_vs_page_center_ci: Mapping[str, float],
) -> dict[str, Any]:
    """Evaluate the pre-registered practical usability gate."""
    checks = {
        "no_prediction_rate_le_0.20": float(summary["no_prediction_rate"]) <= 0.20,
        "center_hit_rate_ge_0.50": float(summary["center_hit_rate"]) >= 0.50,
        "center_beats_page_center_ci_gt_0": float(center_vs_page_center_ci["ci_low"]) > 0.0,
        "median_pred_area_le_0.10": summary["median_pred_area"] is not None
        and float(summary["median_pred_area"]) <= 0.10,
        "unfiltered_median_heat_lift_ge_2.0": float(summary["median_heat_lift_unfiltered"]) >= 2.0,
    }
    return {"passed": all(checks.values()), "checks": checks}


# --------------------------------------------------------------------------- atomic cache helpers


def write_json(path: Path, payload: Any) -> None:
    """Atomically write JSON to ``path`` with a trailing newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def save_page_token_cache(
    cache_path: Path,
    entries: Mapping[str, tuple[np.ndarray, tuple[int, int, int]]],
    manifest: Mapping[str, Any],
) -> None:
    """Atomically save variable-length page visual tokens + grids with a sidecar manifest."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    ids = sorted(entries)
    arrays = [np.asarray(entries[k][0], dtype=np.float32) for k in ids]
    grids = np.asarray([entries[k][1] for k in ids], dtype=np.int32)
    offsets = np.zeros(len(ids) + 1, dtype=np.int64)
    for i, arr in enumerate(arrays):
        offsets[i + 1] = offsets[i] + arr.shape[0]
    data = np.concatenate(arrays, axis=0) if arrays else np.zeros((0, 64), dtype=np.float32)
    tmp = cache_path.with_name(cache_path.stem + ".tmp.npz")
    np.savez(tmp, ids=np.asarray(ids, dtype=object), data=data, offsets=offsets, grids=grids)
    os.replace(tmp, cache_path)
    write_json(cache_path.with_suffix(".manifest.json"), dict(manifest))


def load_page_token_cache(
    cache_path: Path, expected_manifest: Mapping[str, Any]
) -> dict[str, tuple[np.ndarray, tuple[int, int, int]]]:
    """Load page token cache, failing loudly on manifest mismatch."""
    manifest_path = cache_path.with_suffix(".manifest.json")
    if not cache_path.exists():
        return {}
    if not manifest_path.exists():
        raise ValueError(f"missing manifest sidecar for {cache_path}")
    actual = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key, expected_val in expected_manifest.items():
        if actual.get(key) != expected_val:
            raise ValueError(
                f"cache manifest mismatch for {cache_path} key {key!r}: "
                f"found {actual.get(key)!r}, expected {expected_val!r}"
            )
    with np.load(cache_path, allow_pickle=True) as z:
        ids = [str(x) for x in z["ids"].tolist()]
        data = np.asarray(z["data"], dtype=np.float32)
        offsets = np.asarray(z["offsets"], dtype=np.int64)
        grids = np.asarray(z["grids"], dtype=np.int32)
    out: dict[str, tuple[np.ndarray, tuple[int, int, int]]] = {}
    for i, item_id in enumerate(ids):
        s, e = int(offsets[i]), int(offsets[i + 1])
        g = tuple(int(v) for v in grids[i].tolist())
        out[item_id] = (data[s:e], (g[0], g[1], g[2]))
    return out


def save_query_cache(
    cache_path: Path,
    entries: Mapping[str, Mapping[str, Any]],
    manifest: Mapping[str, Any],
) -> None:
    """Atomically save encoded queries including ``weights`` and ``aug_mask``."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    qids = sorted(entries)
    vecs = [np.asarray(entries[q]["vectors"], dtype=np.float32) for q in qids]
    weights = [np.asarray(entries[q]["weights"], dtype=np.float32) for q in qids]
    aug_masks = [np.asarray(entries[q]["aug_mask"], dtype=bool) for q in qids]
    vis_masks = [np.asarray(entries[q]["vision_mask"], dtype=bool) for q in qids]
    has_text = np.asarray([bool(entries[q]["has_text"]) for q in qids], dtype=bool)
    offsets = np.zeros(len(qids) + 1, dtype=np.int64)
    for i, arr in enumerate(vecs):
        offsets[i + 1] = offsets[i] + arr.shape[0]
    tmp = cache_path.with_name(cache_path.stem + ".tmp.npz")
    np.savez(
        tmp,
        qids=np.asarray(qids, dtype=object),
        vectors=np.concatenate(vecs, axis=0) if vecs else np.zeros((0, 64), dtype=np.float32),
        weights=np.concatenate(weights, axis=0) if weights else np.zeros((0,), dtype=np.float32),
        aug_mask=np.concatenate(aug_masks, axis=0) if aug_masks else np.zeros((0,), dtype=bool),
        vision_mask=np.concatenate(vis_masks, axis=0) if vis_masks else np.zeros((0,), dtype=bool),
        has_text=has_text,
        offsets=offsets,
    )
    os.replace(tmp, cache_path)
    write_json(cache_path.with_suffix(".manifest.json"), dict(manifest))


def load_query_cache(
    cache_path: Path, expected_manifest: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    """Load query cache with manifest validation."""
    manifest_path = cache_path.with_suffix(".manifest.json")
    if not cache_path.exists():
        return {}
    if not manifest_path.exists():
        raise ValueError(f"missing manifest sidecar for {cache_path}")
    actual = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key, expected_val in expected_manifest.items():
        if actual.get(key) != expected_val:
            raise ValueError(
                f"query manifest mismatch for {cache_path} key {key!r}: "
                f"found {actual.get(key)!r}, expected {expected_val!r}"
            )
    with np.load(cache_path, allow_pickle=True) as z:
        qids = [str(x) for x in z["qids"].tolist()]
        vectors = np.asarray(z["vectors"], dtype=np.float32)
        weights = np.asarray(z["weights"], dtype=np.float32)
        aug_mask = np.asarray(z["aug_mask"], dtype=bool)
        vision_mask = np.asarray(z["vision_mask"], dtype=bool)
        has_text = np.asarray(z["has_text"], dtype=bool)
        offsets = np.asarray(z["offsets"], dtype=np.int64)
    out: dict[str, dict[str, Any]] = {}
    for i, qid in enumerate(qids):
        s, e = int(offsets[i]), int(offsets[i + 1])
        out[qid] = {
            "vectors": vectors[s:e],
            "weights": weights[s:e],
            "aug_mask": aug_mask[s:e],
            "vision_mask": vision_mask[s:e],
            "has_text": bool(has_text[i]),
        }
    return out


# --------------------------------------------------------------------------- GPU & I/O paths (lazy)


def _configure_runtime_env() -> None:
    """Disable Blackwell-unsafe FLA kernels and cap CPU math threads to 4."""
    sys.modules.setdefault("fla", None)  # type: ignore[arg-type]
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(var, "4")


def runtime_info() -> dict[str, Any]:
    """Collect pinned runtime/package metadata including sklearn/scipy/numpy."""
    _configure_runtime_env()
    torch: Any = importlib.import_module("torch")

    def ver(pkg: str) -> str | None:
        try:
            return md.version(pkg)
        except md.PackageNotFoundError:
            return None

    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "compute_capability": ".".join(map(str, torch.cuda.get_device_capability(0)))
        if torch.cuda.is_available()
        else None,
        "nvidia_smi": smi,
        "gdn_kernel": "torch" if "fla" in sys.modules and sys.modules["fla"] is None else "fla",
        "packages": {
            p: ver(p)
            for p in (
                "transformers",
                "flash-attn",
                "flash-linear-attention",
                "triton",
                "omnievie",
                "scikit-learn",
                "scipy",
                "numpy",
                "polars",
                "pillow",
            )
        },
        "git_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=_REPO, check=False
        ).stdout.strip(),
        "load_average": list(os.getloadavg()),
    }


def fetch_fda_demo(demo_dir: Path = DEFAULT_DEMO_DIR) -> dict[str, Any]:
    """Fetch the public FDA slide (``corpus_id=2206``) from ViDoRe V3 Pharmaceuticals."""
    import io

    pl: Any = importlib.import_module("polars")
    hf_hub: Any = importlib.import_module("huggingface_hub")
    HfApi = hf_hub.HfApi
    hf_hub_download = hf_hub.hf_hub_download
    from PIL import Image

    demo_dir.mkdir(parents=True, exist_ok=True)
    out_png = demo_dir / "fda_slide.png"
    manifest_path = demo_dir / "fda_slide.manifest.json"
    if out_png.exists() and manifest_path.exists():
        meta = json.loads(manifest_path.read_text(encoding="utf-8"))
        if meta.get("revision") == VIDORE_PHARMA_REV and meta.get("sha256") == sha256_file(out_png):
            return dict(meta)

    api = HfApi()
    info = api.dataset_info(VIDORE_PHARMA_REPO, revision=VIDORE_PHARMA_REV)
    corpus_files = sorted(
        s.rfilename
        for s in (info.siblings or [])
        if s.rfilename.startswith("corpus/") and s.rfilename.endswith(".parquet")
    )
    meta_file = hf_hub_download(
        VIDORE_PHARMA_REPO,
        "documents_metadata/test-00000-of-00001.parquet",
        repo_type="dataset",
        revision=VIDORE_PHARMA_REV,
    )
    qrels_file = hf_hub_download(
        VIDORE_PHARMA_REPO,
        "qrels/test-00000-of-00001.parquet",
        repo_type="dataset",
        revision=VIDORE_PHARMA_REV,
    )

    found_row: dict[str, Any] | None = None
    shard_used = ""
    for shard in corpus_files:
        local_shard = hf_hub_download(
            VIDORE_PHARMA_REPO, shard, repo_type="dataset", revision=VIDORE_PHARMA_REV
        )
        df = pl.read_parquet(local_shard).filter(pl.col("corpus_id") == FDA_CORPUS_ID)
        if df.height > 0:
            found_row = df.row(0, named=True)
            shard_used = shard
            break
    if found_row is None:
        raise RuntimeError(f"corpus_id={FDA_CORPUS_ID} not found in {VIDORE_PHARMA_REPO}")

    raw_bytes = found_row["image"]["bytes"]
    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        width, height = rgb.size
        tmp_png = out_png.with_name(out_png.stem + ".tmp.png")
        rgb.save(tmp_png)
        os.replace(tmp_png, out_png)

    doc_id = str(found_row["doc_id"])
    doc_meta_df = pl.read_parquet(meta_file).filter(pl.col("doc_id") == doc_id)
    doc_meta = doc_meta_df.row(0, named=True) if doc_meta_df.height > 0 else {}
    qr_df = pl.read_parquet(qrels_file).filter(
        (pl.col("query_id") == 123) & (pl.col("corpus_id") == FDA_CORPUS_ID)
    )
    qrel_boxes: list[Box] = []
    if qr_df.height > 0:
        raw_b = qr_df["bounding_boxes"][0]
        parsed = (
            ast.literal_eval(raw_b)
            if isinstance(raw_b, str)
            else ([] if raw_b is None else list(raw_b))
        )
        for b in parsed:
            qrel_boxes.append(
                (b["x1"] / width, b["y1"] / height, b["x2"] / width, b["y2"] / height)
            )

    manifest = {
        "repo": VIDORE_PHARMA_REPO,
        "revision": VIDORE_PHARMA_REV,
        "dataset_license": "cc-by-4.0",
        "shard": shard_used,
        "corpus_id": FDA_CORPUS_ID,
        "doc_id": doc_id,
        "file_name": doc_meta.get("file_name"),
        "source_url": doc_meta.get("url"),
        "source_license": doc_meta.get("license"),
        "page_number_in_doc": int(found_row["page_number_in_doc"]),
        "image_size": [width, height],
        "path": str(out_png),
        "sha256": sha256_file(out_png),
        "qrel_boxes": [[round(v, 4) for v in b] for b in qrel_boxes],
    }
    write_json(manifest_path, manifest)
    return manifest


def _load_omnievie_model(*, max_image_tokens: int, dtype: str = "bf16") -> tuple[Any, Any]:
    """Load one ``OmniEVIE`` + ``QueryGate`` instance with ``torch`` GDN."""
    _configure_runtime_env()
    torch: Any = importlib.import_module("torch")
    omnievie_mod: Any = importlib.import_module("omnievie")
    OmniEVIE = omnievie_mod.OmniEVIE
    QueryGate = omnievie_mod.QueryGate

    torch.set_num_threads(4)
    if dtype == "bf16":
        model = OmniEVIE.from_pretrained(
            DEFAULT_MODEL_ID, head_dim=64, max_image_tokens=max_image_tokens, device="cuda"
        )
    elif dtype == "fp32":
        OmniEVIEBackbone = importlib.import_module("omnievie.backbone").OmniEVIEBackbone
        OmniEVIEProcessor = importlib.import_module("omnievie.processing").OmniEVIEProcessor
        Qwen3_5Config = importlib.import_module("transformers.models.qwen3_5").Qwen3_5Config

        config = Qwen3_5Config.from_pretrained(DEFAULT_MODEL_ID)
        backbone = OmniEVIEBackbone.from_pretrained(
            DEFAULT_MODEL_ID, config=config, dtype=torch.float32, attn_implementation="sdpa"
        ).eval()
        backbone.enable_bidirectional_attention()
        backbone.set_head_dim(64)
        backbone.cuda()
        model = OmniEVIE(
            backbone,
            OmniEVIEProcessor(DEFAULT_MODEL_ID, max_image_tokens=max_image_tokens),
            "cuda",
        )
    else:
        raise ValueError(f"unsupported dtype {dtype!r}")
    gate = QueryGate.from_pretrained(DEFAULT_MODEL_ID)
    return model, gate


def _clear_cuda() -> None:
    torch: Any = importlib.import_module("torch")

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_demo_checks(
    demo_dir: Path = DEFAULT_DEMO_DIR,
    denmark_page: Path = DEFAULT_DENMARK_PAGE,
    *,
    run_dir: Path = DEFAULT_RUN_DIR,
) -> dict[str, Any]:
    """Verify official upstream demo examples (FDA Quick Start + Fig 8a Denmark table)."""
    OmniEVIEProcessor: Any = importlib.import_module("omnievie.processing").OmniEVIEProcessor
    from PIL import Image

    fda_png = demo_dir / "fda_slide.png"
    fda_manifest_path = demo_dir / "fda_slide.manifest.json"
    if not fda_png.exists():
        raise FileNotFoundError(f"{fda_png} missing; run with --fetch-demo first")
    fda_manifest = (
        json.loads(fda_manifest_path.read_text(encoding="utf-8"))
        if fda_manifest_path.exists()
        else {"path": str(fda_png), "sha256": sha256_file(fda_png)}
    )

    def _eval_one(
        model: Any,
        gate: Any,
        img: Image.Image,
        query_text: str,
        *,
        use_gate: bool,
        ref_box: Box | None = None,
        expected_grid: tuple[int, int] | None = None,
    ) -> dict[str, Any]:
        encoded = model.encode_query(text=query_text, target="image")
        weights = (
            gate.weights(encoded.vectors, encoded.vision_mask, encoded.aug_mask, encoded.has_text)
            if use_gate
            else None
        )
        loc = model.localize_image(encoded, img, weights=weights, max_area_ratio=0.05)
        loc_unfilt = model.localize_image(encoded, img, weights=weights, max_area_ratio=None)
        tokenizer = model.processor.tokenizer
        input_ids = model.processor.texts([query_text])["input_ids"][0].tolist()
        token_strs = [tokenizer.decode([tid]) for tid in input_ids]
        winning_contrib = (
            max((float(h["contribution"]) for h in loc.token_hits), default=None)
            if loc.top_box is not None
            else None
        )
        heat_sum = float(loc.heat_map.sum())
        top_hits = sorted(loc.token_hits, key=lambda h: -float(h["contribution"]))[:6]
        for h in top_hits:
            idx = int(h["token_idx"])
            h["token_text"] = token_strs[idx] if idx < len(token_strs) else ""
        unfilt_top = sorted(loc_unfilt.token_hits, key=lambda h: -float(h["contribution"]))[:6]
        for h in unfilt_top:
            idx = int(h["token_idx"])
            h["token_text"] = token_strs[idx] if idx < len(token_strs) else ""
        out: dict[str, Any] = {
            "grid_hw": list(loc.grid_hw),
            "tokens": int(loc.grid_hw[0] * loc.grid_hw[1]),
            "top_box": [round(float(v), 4) for v in loc.top_box]
            if loc.top_box is not None
            else None,
            "winning_contrib": winning_contrib,
            "heat_sum": round(heat_sum, 4),
            "num_hits_5pct": len(loc.token_hits),
            "num_hits_unfiltered": len(loc_unfilt.token_hits),
            "min_cluster_area": round(
                min(
                    (
                        box_area(tuple(float(v) for v in h["box_norm"]))  # type: ignore[arg-type]
                        for h in loc_unfilt.token_hits
                    ),
                    default=1.0,
                ),
                4,
            ),
            "top_hits_5pct": top_hits,
            "top_hits_unfiltered": unfilt_top,
        }
        if ref_box is not None:
            out["tolerance_check"] = check_box_tolerance(
                loc.top_box,
                ref_box,
                grid_hw=loc.grid_hw,
                expected_grid=expected_grid,
                winning_contrib=winning_contrib,
                heat_sum=heat_sum,
            )
        return out

    results: dict[str, Any] = {"fda_manifest": fda_manifest, "fda": {}, "denmark": {}}
    model: Any = None
    gate: Any = None
    try:
        model, gate = _load_omnievie_model(max_image_tokens=1024, dtype="bf16")
        with Image.open(fda_png) as fda_img_raw:
            fda_img = fda_img_raw.convert("RGB")
        denmark_img = None
        if denmark_page.exists():
            with Image.open(denmark_page) as dm_raw:
                denmark_img = dm_raw.convert("RGB")
            results["denmark_manifest"] = {
                "item_id": DENMARK_ITEM_ID,
                "file": denmark_page.name,
                "image_size": list(denmark_img.size),
                "sha256": sha256_file(denmark_page),
            }

        for cap in (1024, 4096):
            model.processor = OmniEVIEProcessor(DEFAULT_MODEL_ID, max_image_tokens=cap)
            for q_key, q_text in (("quickstart", FDA_QUICKSTART_QUERY), ("fig7", FDA_FIG7_QUERY)):
                for use_gate in (True, False):
                    label = f"tokens_{cap}_{q_key}_{'gated' if use_gate else 'uniform'}"
                    results["fda"][label] = _eval_one(
                        model,
                        gate,
                        fda_img,
                        q_text,
                        use_gate=use_gate,
                        ref_box=FDA_OFFICIAL_BOX if q_key == "quickstart" else None,
                        expected_grid=FDA_EXPECTED_GRID if q_key == "quickstart" else None,
                    )
            if denmark_img is not None:
                results["denmark"][f"tokens_{cap}_gated"] = _eval_one(
                    model, gate, denmark_img, DENMARK_QUERY, use_gate=True
                )
    finally:
        model = None
        gate = None
        _clear_cuda()

    write_json(run_dir / "demo_results.json", results)

    # Fallback fp32 + sdpa control ONLY if bf16 Quick Start at 1024 missed tolerance.
    qs_1024 = results["fda"]["tokens_1024_quickstart_gated"]["tolerance_check"]
    if not qs_1024["passed"]:
        fp32_model: Any = None
        fp32_gate: Any = None
        try:
            fp32_model, fp32_gate = _load_omnievie_model(max_image_tokens=1024, dtype="fp32")
            with Image.open(fda_png) as fda_img_raw:
                fda_img = fda_img_raw.convert("RGB")
            results["fda"]["tokens_1024_quickstart_gated_fp32"] = _eval_one(
                fp32_model,
                fp32_gate,
                fda_img,
                FDA_QUICKSTART_QUERY,
                use_gate=True,
                ref_box=FDA_OFFICIAL_BOX,
                expected_grid=FDA_EXPECTED_GRID,
            )
        finally:
            fp32_model = None
            fp32_gate = None
            _clear_cuda()
        write_json(run_dir / "demo_results.json", results)

    return results


def _load_boxed_page_queries(dataset_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    queries = [q for q in dataset["queries"] if q["kind"] == "page" and q.get("target_box")]
    return dataset, queries


def extract_vidore_caches(
    dataset_path: Path = DEFAULT_DATASET,
    run_dir: Path = DEFAULT_RUN_DIR,
    *,
    token_caps: Sequence[int] = (4096, 1024),
    checkpoint_every_s: float = 60.0,
) -> dict[str, Any]:
    """Extract and checkpoint exact batch-1 page tokens (96 pages) and 99 query encodings."""
    OmniEVIEProcessor: Any = importlib.import_module("omnievie.processing").OmniEVIEProcessor
    from PIL import Image

    run_dir.mkdir(parents=True, exist_ok=True)
    dataset, page_queries = _load_boxed_page_queries(dataset_path)
    items = {it["item_id"]: it for it in dataset["items"]}
    unique_page_ids = sorted({str(q["target_box_item"]) for q in page_queries})
    ds_sha = sha256_file(dataset_path)

    base_manifest = {
        "model_id": DEFAULT_MODEL_ID,
        "head_dim": 64,
        "dtype": "bfloat16",
        "gdn_kernel": "torch",
        "dataset_sha256": ds_sha,
    }
    q_cache_path = run_dir / "queries_99.npz"
    q_manifest = {**base_manifest, "num_queries": len(page_queries)}
    q_done = load_query_cache(q_cache_path, q_manifest)

    page_caches: dict[int, dict[str, tuple[np.ndarray, tuple[int, int, int]]]] = {}
    for cap in token_caps:
        p_path = run_dir / f"page_tokens_{cap}.npz"
        p_manifest = {**base_manifest, "max_image_tokens": int(cap)}
        page_caches[int(cap)] = load_page_token_cache(p_path, p_manifest)

    need_queries = len(q_done) < len(page_queries)
    need_caps = [int(c) for c in token_caps if len(page_caches[int(c)]) < len(unique_page_ids)]
    stats: dict[str, Any] = {
        "unique_pages": len(unique_page_ids),
        "queries": len(page_queries),
        "errors": [],
    }
    if not need_queries and not need_caps:
        print("[extract] all caches already complete", flush=True)
        return stats

    model: Any = None
    gate: Any = None
    try:
        model, gate = _load_omnievie_model(max_image_tokens=int(token_caps[0]), dtype="bf16")
        if need_queries:
            t0 = time.perf_counter()
            last_save = time.monotonic()
            for q in page_queries:
                qid = str(q["query_id"])
                if qid in q_done:
                    continue
                enc = model.encode_query(text=q["query"], target="image")
                w = gate.weights(enc.vectors, enc.vision_mask, enc.aug_mask, enc.has_text)
                q_done[qid] = {
                    "vectors": enc.vectors.numpy().astype(np.float32),
                    "weights": w.numpy().astype(np.float32),
                    "aug_mask": enc.aug_mask.numpy().astype(bool),
                    "vision_mask": enc.vision_mask.numpy().astype(bool),
                    "has_text": bool(enc.has_text),
                }
                if time.monotonic() - last_save >= checkpoint_every_s:
                    save_query_cache(q_cache_path, q_done, q_manifest)
                    last_save = time.monotonic()
            save_query_cache(q_cache_path, q_done, q_manifest)
            stats["query_encode_seconds"] = round(time.perf_counter() - t0, 2)
            print(
                f"[extract] queries: {len(q_done)}/{len(page_queries)} in "
                f"{stats['query_encode_seconds']}s",
                flush=True,
            )

        for cap in need_caps:
            model.processor = OmniEVIEProcessor(DEFAULT_MODEL_ID, max_image_tokens=cap)
            p_path = run_dir / f"page_tokens_{cap}.npz"
            p_manifest = {**base_manifest, "max_image_tokens": cap}
            done = page_caches[cap]
            t0 = time.perf_counter()
            last_save = time.monotonic()
            encoded_now = 0
            for item_id in unique_page_ids:
                if item_id in done:
                    continue
                with Image.open(items[item_id]["path"]) as raw:
                    img = raw.convert("RGB")
                [(tokens, grid)] = model.image_tokens([img])
                t_count = (int(grid[1]) // 2) * (int(grid[2]) // 2)
                if t_count > cap:
                    raise RuntimeError(
                        f"token cap violated for {item_id} at cap={cap}: got {t_count} ({grid})"
                    )
                if int(tokens.shape[0]) != t_count:
                    raise RuntimeError(
                        f"token count mismatch for {item_id}: {tokens.shape[0]} != {t_count}"
                    )
                done[item_id] = (
                    tokens.numpy().astype(np.float32),
                    (int(grid[0]), int(grid[1]), int(grid[2])),
                )
                encoded_now += 1
                if time.monotonic() - last_save >= checkpoint_every_s:
                    save_page_token_cache(p_path, done, p_manifest)
                    last_save = time.monotonic()
            save_page_token_cache(p_path, done, p_manifest)
            elapsed = round(time.perf_counter() - t0, 2)
            stats[f"pages_{cap}_seconds"] = elapsed
            stats[f"pages_{cap}_encoded_now"] = encoded_now
            print(
                f"[extract] pages@{cap}: {len(done)}/{len(unique_page_ids)} in {elapsed}s",
                flush=True,
            )
    finally:
        model = None
        gate = None
        _clear_cuda()

    return stats


def _as_box(raw: Sequence[float]) -> Box:
    return (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))


def _load_multibox_annotations(
    page_queries: Sequence[Mapping[str, Any]],
    items: Mapping[str, Mapping[str, Any]],
    vidore_root: Path | None,
) -> dict[str, list[Box]]:
    """Join cached ViDoRe parquets to recover all annotated bounding boxes per query."""
    fallback: dict[str, list[Box]] = {
        str(q["query_id"]): [_as_box(q["target_box"])] for q in page_queries
    }
    if vidore_root is None or not vidore_root.exists():
        return fallback
    pl: Any = importlib.import_module("polars")
    from PIL import Image

    qs_by_dom: dict[str, Any] = {}
    qrels_by_dom: dict[str, Any] = {}
    out: dict[str, list[Box]] = {}
    for q in page_queries:
        qid = str(q["query_id"])
        item_id = str(q["target_box_item"])
        _, dom, cid = item_id.split(":")
        dom_dir = vidore_root / dom
        if not dom_dir.exists():
            return fallback
        if dom not in qs_by_dom:
            qs_by_dom[dom] = pl.read_parquet(dom_dir / "queries" / "*.parquet")
            qrels_by_dom[dom] = pl.read_parquet(dom_dir / "qrels" / "*.parquet").with_columns(
                pl.col("query_id").cast(pl.Utf8), pl.col("corpus_id").cast(pl.Utf8)
            )
        m = qs_by_dom[dom].filter(pl.col("query") == q["query"])
        if m.height != 1:
            raise RuntimeError(f"expected 1 parquet query match for {qid}, got {m.height}")
        raw_qid = str(m["query_id"][0])
        r = qrels_by_dom[dom].filter((pl.col("query_id") == raw_qid) & (pl.col("corpus_id") == cid))
        if r.height != 1:
            raise RuntimeError(f"expected 1 qrel match for {qid} ({item_id}), got {r.height}")
        raw_b = r["bounding_boxes"][0]
        parsed = (
            ast.literal_eval(raw_b)
            if isinstance(raw_b, str)
            else ([] if raw_b is None else list(raw_b))
        )
        with Image.open(items[item_id]["path"]) as im:
            w, h = im.size
        boxes: list[Box] = [(b["x1"] / w, b["y1"] / h, b["x2"] / w, b["y2"] / h) for b in parsed]
        legacy_box = tuple(float(v) for v in q["target_box"])
        if not boxes or max(abs(a - b) for a, b in zip(boxes[0], legacy_box, strict=True)) > 1e-6:
            raise RuntimeError(
                f"multi-box join mismatch for {qid}: parquet boxes[0]={boxes[:1]} != {legacy_box}"
            )
        out[qid] = boxes
    return out


def _cluster_page(
    tokens: np.ndarray,
    grid: tuple[int, int, int],
    *,
    budget: int | None,
    position_weight: float = 0.10,
    position_mode: str = "official",
    grid_connectivity: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Run ST-HAC Ward clustering (or ablations) on one page's float32 visual tokens."""
    torch: Any = importlib.import_module("torch")
    pooling: Any = importlib.import_module("omnievie.pooling")
    coo_matrix: Any = importlib.import_module("scipy.sparse").coo_matrix
    AgglomerativeClustering: Any = importlib.import_module(
        "sklearn.cluster"
    ).AgglomerativeClustering

    gh, gw = int(grid[1]) // 2, int(grid[2]) // 2
    n_tok = tokens.shape[0]
    if budget is None or n_tok <= budget:
        norms = np.maximum(np.linalg.norm(tokens, axis=-1, keepdims=True), 1e-8)
        return np.asarray(tokens / norms, dtype=np.float32), np.arange(n_tok, dtype=np.int64)

    if position_mode == "official" and not grid_connectivity:
        centroids_t, labels_t = pooling.image(
            torch.from_numpy(tokens),
            list(grid),
            budget=budget,
            position_weight=position_weight,
            return_labels=True,
        )
        return centroids_t.numpy().astype(np.float32), labels_t.numpy().astype(np.int64)

    vals = tokens.astype(np.float32)
    normed = vals / np.maximum(np.linalg.norm(vals, axis=-1, keepdims=True), 1e-8)
    if position_mode == "official":
        pos_enc = pooling.sinusoidal_2d(pooling.grid_positions(list(grid)), vals.shape[1]).numpy()
    elif position_mode == "monotone_2d":
        pos_enc = monotone_2d_position_code(gh, gw, vals.shape[1])
    else:
        raise ValueError(f"unknown position_mode {position_mode!r}")

    guide = (1.0 - position_weight) * normed + position_weight * pos_enc
    guide = guide / np.maximum(np.linalg.norm(guide, axis=-1, keepdims=True), 1e-8)

    conn = None
    if grid_connectivity:
        rows_i: list[int] = []
        cols_i: list[int] = []
        for r in range(gh):
            for c in range(gw):
                u = r * gw + c
                if c + 1 < gw:
                    v = u + 1
                    rows_i.extend((u, v))
                    cols_i.extend((v, u))
                if r + 1 < gh:
                    v = u + gw
                    rows_i.extend((u, v))
                    cols_i.extend((v, u))
        conn = coo_matrix(
            (np.ones(len(rows_i), dtype=np.int8), (rows_i, cols_i)), shape=(n_tok, n_tok)
        ).tocsr()

    labels = AgglomerativeClustering(
        n_clusters=budget, linkage="ward", connectivity=conn
    ).fit_predict(guide)
    centroids = np.zeros((budget, vals.shape[1]), dtype=np.float32)
    counts = np.zeros(budget, dtype=np.float32)
    np.add.at(centroids, labels, vals)
    np.add.at(counts, labels, 1.0)
    centroids /= np.maximum(counts[:, None], 1.0)
    centroids /= np.maximum(np.linalg.norm(centroids, axis=-1, keepdims=True), 1e-8)
    return centroids, labels.astype(np.int64)


def _mini_pool_retrieval_mrr(
    page_queries: Sequence[Mapping[str, Any]],
    q_cache: Mapping[str, Mapping[str, Any]],
    clustered_pages: Mapping[str, tuple[np.ndarray, np.ndarray]],
) -> dict[str, float]:
    """Exploratory 96-page mini-pool retrieval MRR / R@1 using official gated noise-floor MaxSim."""
    from media_index.multivector import gated_noise_floor_maxsim

    page_ids = sorted(clustered_pages)
    quant_pages = {pid: quantize_centroids_np(clustered_pages[pid][0]) for pid in page_ids}
    rrs: list[float] = []
    r1s: list[float] = []
    for q in page_queries:
        qid = str(q["query_id"])
        rel = {str(r) for r in q["relevant_ids"]}
        qe = q_cache[qid]
        q_vec = qe["vectors"]
        q_w = qe["weights"]
        scored = [(gated_noise_floor_maxsim(q_vec, q_w, quant_pages[pid]), pid) for pid in page_ids]
        scored.sort(key=lambda t: (-t[0], t[1]))
        rank = next(i + 1 for i, (_, pid) in enumerate(scored) if pid in rel)
        rrs.append(1.0 / rank)
        r1s.append(1.0 if rank == 1 else 0.0)
    return {
        "pool_pages": float(len(page_ids)),
        "mrr": round(float(np.mean(rrs)), 6),
        "r1": round(float(np.mean(r1s)), 6),
    }


def _random_valid_cluster_baseline(
    page_queries: Sequence[Mapping[str, Any]],
    clustered_pages: Mapping[str, tuple[np.ndarray, np.ndarray]],
    page_cache: Mapping[str, tuple[np.ndarray, tuple[int, int, int]]],
    gt_map: Mapping[str, list[Box]],
    *,
    max_area_ratio: float = 0.05,
) -> dict[str, Any]:
    """Exact uniform expectation over all valid (``<= max_area_ratio``) ST-HAC clusters."""
    no_preds: list[float] = []
    center_hits: list[float] = []
    ious: list[float] = []
    valid_counts: list[int] = []
    total_counts: list[int] = []
    for q in page_queries:
        qid = str(q["query_id"])
        pid = str(q["target_box_item"])
        _, labels = clustered_pages[pid]
        _, grid = page_cache[pid]
        gh, gw = grid[1] // 2, grid[2] // 2
        n_clusters = int(labels.max()) + 1
        valid_boxes: list[Box] = []
        for k in range(n_clusters):
            members = [int(i) for i in np.flatnonzero(labels == k)]
            if not members:
                continue
            geom = cluster_geometry(members, gh, gw)
            if float(geom["bbox_area"]) <= max_area_ratio:
                valid_boxes.append(geom["box_norm"])
        valid_counts.append(len(valid_boxes))
        total_counts.append(n_clusters)
        if not valid_boxes:
            no_preds.append(1.0)
            center_hits.append(0.0)
            ious.append(0.0)
        else:
            gt0 = gt_map[qid][0]
            no_preds.append(0.0)
            center_hits.append(
                float(np.mean([1.0 if box_center_in(b, gt0) else 0.0 for b in valid_boxes]))
            )
            ious.append(float(np.mean([float(box_iou(b, gt0)) for b in valid_boxes])))
    return {
        "max_area_ratio": max_area_ratio,
        "median_valid_clusters_per_page": round(float(np.median(valid_counts)), 2),
        "mean_valid_cluster_fraction": round(
            float(
                np.mean([v / max(t, 1) for v, t in zip(valid_counts, total_counts, strict=True)])
            ),
            6,
        ),
        "no_prediction_rate": round(float(np.mean(no_preds)), 6),
        "center_hit_rate": round(float(np.mean(center_hits)), 6),
        "mean_iou": round(float(np.mean(ious)), 6),
    }


def analyze_vidore_caches(
    dataset_path: Path = DEFAULT_DATASET,
    run_dir: Path = DEFAULT_RUN_DIR,
    *,
    vidore_root: Path | None = DEFAULT_VIDORE_ROOT,
    demo_results: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run all offline causal ablations and build the versioned report dictionary."""
    _configure_runtime_env()
    dataset, page_queries = _load_boxed_page_queries(dataset_path)
    items = {it["item_id"]: it for it in dataset["items"]}
    ds_sha = sha256_file(dataset_path)
    base_manifest = {
        "model_id": DEFAULT_MODEL_ID,
        "head_dim": 64,
        "dtype": "bfloat16",
        "gdn_kernel": "torch",
        "dataset_sha256": ds_sha,
    }
    q_cache = load_query_cache(
        run_dir / "queries_99.npz", {**base_manifest, "num_queries": len(page_queries)}
    )
    missing_q = [str(q["query_id"]) for q in page_queries if str(q["query_id"]) not in q_cache]
    if missing_q:
        raise FileNotFoundError(
            f"query cache incomplete in {run_dir} (missing {len(missing_q)}/{len(page_queries)}, "
            f"e.g. {missing_q[:3]}); run with --run-vidore first"
        )
    unique_page_ids = sorted({str(q["target_box_item"]) for q in page_queries})
    page_caches = {
        cap: load_page_token_cache(
            run_dir / f"page_tokens_{cap}.npz", {**base_manifest, "max_image_tokens": cap}
        )
        for cap in (4096, 1024)
    }
    for cap, cache in page_caches.items():
        missing_p = [pid for pid in unique_page_ids if pid not in cache]
        if missing_p:
            raise FileNotFoundError(
                f"page token cache for cap={cap} incomplete in {run_dir} "
                f"(missing {len(missing_p)}/{len(unique_page_ids)}, e.g. {missing_p[:3]}); "
                "run with --run-vidore first"
            )
    gt_map = _load_multibox_annotations(page_queries, items, vidore_root)
    multi_box_count = sum(1 for boxes in gt_map.values() if len(boxes) > 1)

    # Precompute clusterings per (cap, clustering_key) across the 96 unique pages.
    cluster_specs: list[tuple[str, int, dict[str, Any]]] = [
        (
            "4096_sthac_k128",
            4096,
            {
                "budget": STHAC_BUDGET,
                "position_weight": 0.10,
                "position_mode": "official",
                "grid_connectivity": False,
            },
        ),
        (
            "1024_sthac_k128",
            1024,
            {
                "budget": STHAC_BUDGET,
                "position_weight": 0.10,
                "position_mode": "official",
                "grid_connectivity": False,
            },
        ),
        (
            "4096_sthac_k480",
            4096,
            {
                "budget": 480,
                "position_weight": 0.10,
                "position_mode": "official",
                "grid_connectivity": False,
            },
        ),
        (
            "4096_sthac_w0",
            4096,
            {
                "budget": STHAC_BUDGET,
                "position_weight": 0.0,
                "position_mode": "official",
                "grid_connectivity": False,
            },
        ),
        (
            "4096_sthac_w30",
            4096,
            {
                "budget": STHAC_BUDGET,
                "position_weight": 0.30,
                "position_mode": "official",
                "grid_connectivity": False,
            },
        ),
        (
            "4096_monotone2d_w10",
            4096,
            {
                "budget": STHAC_BUDGET,
                "position_weight": 0.10,
                "position_mode": "monotone_2d",
                "grid_connectivity": False,
            },
        ),
        (
            "4096_monotone2d_w30",
            4096,
            {
                "budget": STHAC_BUDGET,
                "position_weight": 0.30,
                "position_mode": "monotone_2d",
                "grid_connectivity": False,
            },
        ),
        (
            "4096_conn4_w10",
            4096,
            {
                "budget": STHAC_BUDGET,
                "position_weight": 0.10,
                "position_mode": "official",
                "grid_connectivity": True,
            },
        ),
        (
            "1024_sthac_w0",
            1024,
            {
                "budget": STHAC_BUDGET,
                "position_weight": 0.0,
                "position_mode": "official",
                "grid_connectivity": False,
            },
        ),
        (
            "1024_sthac_w30",
            1024,
            {
                "budget": STHAC_BUDGET,
                "position_weight": 0.30,
                "position_mode": "official",
                "grid_connectivity": False,
            },
        ),
        (
            "1024_monotone2d_w10",
            1024,
            {
                "budget": STHAC_BUDGET,
                "position_weight": 0.10,
                "position_mode": "monotone_2d",
                "grid_connectivity": False,
            },
        ),
        (
            "1024_monotone2d_w30",
            1024,
            {
                "budget": STHAC_BUDGET,
                "position_weight": 0.30,
                "position_mode": "monotone_2d",
                "grid_connectivity": False,
            },
        ),
        (
            "1024_conn4_w10",
            1024,
            {
                "budget": STHAC_BUDGET,
                "position_weight": 0.10,
                "position_mode": "official",
                "grid_connectivity": True,
            },
        ),
        ("4096_unclustered", 4096, {"budget": None}),
        ("1024_unclustered", 1024, {"budget": None}),
    ]
    clustered: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for key, cap, kwargs in cluster_specs:
        t0 = time.perf_counter()
        clustered[key] = {
            pid: _cluster_page(tokens, grid, **kwargs)
            for pid, (tokens, grid) in page_caches[cap].items()
        }
        print(f"[analyze] clustered {key} in {time.perf_counter() - t0:.1f}s", flush=True)

    def _eval_rows(
        cluster_key: str,
        cap: int,
        *,
        max_area_ratio: float | None = 0.05,
        use_gate: bool = True,
        mask_aug: bool = True,
        require_positive_contrib: bool = False,
        selection_mode: str = "top_token",
        use_lcc: bool = False,
        round_legacy: bool = False,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for q in page_queries:
            qid = str(q["query_id"])
            pid = str(q["target_box_item"])
            dom = pid.split(":")[1]
            _, grid = page_caches[cap][pid]
            centroids, labels = clustered[cluster_key][pid]
            qe = q_cache[qid]
            loc = localize_from_clusters(
                qe["vectors"],
                centroids,
                labels,
                (grid[1] // 2, grid[2] // 2),
                weights=qe["weights"] if use_gate else None,
                token_mask=~qe["aug_mask"] if mask_aug else None,
                max_area_ratio=max_area_ratio,
                require_positive_contrib=require_positive_contrib,
                selection_mode=selection_mode,
                use_lcc=use_lcc,
                round_legacy=round_legacy,
            )
            rows.append(
                score_query_prediction(
                    loc,
                    gt_map[qid],
                    query_id=qid,
                    domain=dom,
                    page_id=pid,
                    max_area_ratio=max_area_ratio,
                )
            )
        return rows

    # Evaluate unfiltered references first for consistent unfiltered heat_lift.
    unfilt_by_key: dict[str, list[dict[str, Any]]] = {
        key: _eval_rows(key, cap, max_area_ratio=None) for key, cap, _ in cluster_specs
    }

    conditions_rows: dict[str, list[dict[str, Any]]] = {}
    conditions_unfilt: dict[str, list[dict[str, Any]]] = {}
    conditions_summary: dict[str, dict[str, Any]] = {}

    def _record(
        name: str,
        cluster_key: str,
        cap: int,
        *,
        max_area_ratio: float | None = 0.05,
        use_gate: bool = True,
        mask_aug: bool = True,
        require_positive_contrib: bool = False,
        selection_mode: str = "top_token",
        use_lcc: bool = False,
        round_legacy: bool = False,
    ) -> None:
        rows = _eval_rows(
            cluster_key,
            cap,
            max_area_ratio=max_area_ratio,
            use_gate=use_gate,
            mask_aug=mask_aug,
            require_positive_contrib=require_positive_contrib,
            selection_mode=selection_mode,
            use_lcc=use_lcc,
            round_legacy=round_legacy,
        )
        unfilt = (
            unfilt_by_key[cluster_key]
            if (use_gate and mask_aug and not use_lcc and not round_legacy)
            else _eval_rows(
                cluster_key,
                cap,
                max_area_ratio=None,
                use_gate=use_gate,
                mask_aug=mask_aug,
                use_lcc=use_lcc,
            )
        )
        conditions_rows[name] = rows
        conditions_unfilt[name] = unfilt
        conditions_summary[name] = summarize_condition(
            rows, unfiltered_rows=unfilt, max_area_ratio=max_area_ratio
        )

    # 1. Primary + legacy parity
    _record(
        "tokens_4096_legacy_rounded",
        "4096_sthac_k128",
        4096,
        max_area_ratio=0.05,
        round_legacy=True,
    )
    _record("tokens_4096_official_005", "4096_sthac_k128", 4096, max_area_ratio=0.05)
    _record("tokens_1024_official_005", "1024_sthac_k128", 1024, max_area_ratio=0.05)

    # 2. Compression ratio de-confounder
    _record("tokens_4096_k480_005", "4096_sthac_k480", 4096, max_area_ratio=0.05)

    # 3. Spatial position / contiguity / LCC ablations at 0.05 cap
    for cap in (4096, 1024):
        _record(f"tokens_{cap}_w0_005", f"{cap}_sthac_w0", cap, max_area_ratio=0.05)
        _record(f"tokens_{cap}_w30_005", f"{cap}_sthac_w30", cap, max_area_ratio=0.05)
        _record(
            f"tokens_{cap}_monotone2d_w10_005", f"{cap}_monotone2d_w10", cap, max_area_ratio=0.05
        )
        _record(
            f"tokens_{cap}_monotone2d_w30_005", f"{cap}_monotone2d_w30", cap, max_area_ratio=0.05
        )
        _record(f"tokens_{cap}_conn4_w10_005", f"{cap}_conn4_w10", cap, max_area_ratio=0.05)
        _record(
            f"tokens_{cap}_lcc_005", f"{cap}_sthac_k128", cap, max_area_ratio=0.05, use_lcc=True
        )

    # 4. Mechanical area-cap sweep (reported separately from non-tautological causes)
    for cap in (4096, 1024):
        for area in (0.10, 0.25, None):
            tag = "none" if area is None else f"{round(area * 100):03d}"
            _record(f"tokens_{cap}_area_{tag}", f"{cap}_sthac_k128", cap, max_area_ratio=area)

    # 5. Query / selection ablations
    for cap in (4096, 1024):
        _record(
            f"tokens_{cap}_uniform_weights_005",
            f"{cap}_sthac_k128",
            cap,
            max_area_ratio=0.05,
            use_gate=False,
        )
        _record(
            f"tokens_{cap}_with_aug_005",
            f"{cap}_sthac_k128",
            cap,
            max_area_ratio=0.05,
            mask_aug=False,
        )
        _record(
            f"tokens_{cap}_pos_contrib_005",
            f"{cap}_sthac_k128",
            cap,
            max_area_ratio=0.05,
            require_positive_contrib=True,
        )
        _record(
            f"tokens_{cap}_max_heat_cluster_005",
            f"{cap}_sthac_k128",
            cap,
            max_area_ratio=0.05,
            selection_mode="max_heat_cluster",
        )

    # 6. Unclustered token-level upper bound
    _record("tokens_4096_unclustered_005", "4096_unclustered", 4096, max_area_ratio=0.05)
    _record("tokens_1024_unclustered_005", "1024_unclustered", 1024, max_area_ratio=0.05)

    # Legacy parity diff check against committed bakeoff_public_v1.json
    legacy_path = _REPO / "evals/results/bakeoff_public_v1.json"
    legacy_parity: dict[str, Any] = {}
    if legacy_path.exists():
        legacy_loc = json.loads(legacy_path.read_text(encoding="utf-8"))["models"]["omnievie-4b"][
            "localization"
        ]
        repro = conditions_summary["tokens_4096_legacy_rounded"]
        official = conditions_summary["tokens_4096_official_005"]
        pred_diffs = sum(
            1
            for a, b in zip(
                conditions_rows["tokens_4096_legacy_rounded"],
                conditions_rows["tokens_4096_official_005"],
                strict=True,
            )
            if a["pred"] != b["pred"]
        )
        legacy_by_qid = {str(r["query_id"]): r for r in legacy_loc.get("rows", [])}
        legacy_row_pred_diffs = sum(
            1
            for r in conditions_rows["tokens_4096_legacy_rounded"]
            if legacy_by_qid.get(str(r["query_id"]), {}).get("pred") != r["pred"]
        )
        legacy_parity = {
            "legacy_bakeoff_v1": {
                "no_prediction_rate": round(float(legacy_loc["no_prediction_rate"]), 6),
                "mean_iou": round(float(legacy_loc["mean_iou"]), 6),
                "center_hit_rate": round(float(legacy_loc["center_hit_rate"]), 6),
                "median_heat_lift": round(float(legacy_loc["median_heat_lift"]), 6),
                "median_min_cluster_area": round(float(legacy_loc["median_min_cluster_area"]), 6),
            },
            "reproduced_legacy_rounded": {
                "no_prediction_rate": repro["no_prediction_rate"],
                "mean_iou": repro["mean_iou"],
                "center_hit_rate": repro["center_hit_rate"],
                "median_heat_lift": repro["median_heat_lift_unfiltered"],
                "median_min_cluster_area": repro["median_min_cluster_area"],
            },
            "legacy_bakeoff_v1_vs_reproduced_pred_diffs": legacy_row_pred_diffs,
            "direct_official_vs_legacy_rounded_pred_diffs": pred_diffs,
            "direct_official_4096": {
                "no_prediction_rate": official["no_prediction_rate"],
                "mean_iou": official["mean_iou"],
                "center_hit_rate": official["center_hit_rate"],
                "median_heat_lift_unfiltered": official["median_heat_lift_unfiltered"],
            },
        }

    # Baselines + paired bootstraps
    gt_boxes_ordered = [gt_map[str(q["query_id"])] for q in page_queries]
    baselines = compute_trivial_baselines(gt_boxes_ordered, max_area_ratio=0.05)
    page_center_hits = baselines.pop("page_center_hits_per_query")
    baselines["random_valid_cluster_4096"] = _random_valid_cluster_baseline(
        page_queries, clustered["4096_sthac_k128"], page_caches[4096], gt_map
    )
    baselines["random_valid_cluster_1024"] = _random_valid_cluster_baseline(
        page_queries, clustered["1024_sthac_k128"], page_caches[1024], gt_map
    )

    strata = [str(q["target_box_item"]).split(":")[1] for q in page_queries]
    page_ids = [str(q["target_box_item"]) for q in page_queries]

    def _pair_ci(name_a: str, name_b: str) -> dict[str, Any]:
        ra, rb = conditions_rows[name_a], conditions_rows[name_b]
        ua, ub = conditions_unfilt[name_a], conditions_unfilt[name_b]
        return {
            "no_prediction_rate": paired_bootstrap_ci(
                [1.0 if r["pred"] is None else 0.0 for r in ra],
                [1.0 if r["pred"] is None else 0.0 for r in rb],
                strata,
            ),
            "no_prediction_rate_page_clustered": paired_cluster_bootstrap_ci(
                [1.0 if r["pred"] is None else 0.0 for r in ra],
                [1.0 if r["pred"] is None else 0.0 for r in rb],
                page_ids,
            ),
            "center_hit_rate": paired_bootstrap_ci(
                [1.0 if r["center_in_gt"] else 0.0 for r in ra],
                [1.0 if r["center_in_gt"] else 0.0 for r in rb],
                strata,
            ),
            "mean_iou": paired_bootstrap_ci(
                [float(r["iou"]) for r in ra],
                [float(r["iou"]) for r in rb],
                strata,
            ),
            "median_heat_lift_unfiltered": paired_bootstrap_ci(
                [float(r["heat_lift"]) if r["heat_lift"] is not None else 0.0 for r in ua],
                [float(r["heat_lift"]) if r["heat_lift"] is not None else 0.0 for r in ub],
                strata,
                stat="median",
            ),
            "median_heat_lift_filtered_uncond": paired_bootstrap_ci(
                [float(r["heat_lift"]) if r["heat_lift"] is not None else 0.0 for r in ra],
                [float(r["heat_lift"]) if r["heat_lift"] is not None else 0.0 for r in rb],
                strata,
                stat="median",
            ),
        }

    paired_comparisons = {
        "1024_minus_4096_official_005": _pair_ci(
            "tokens_4096_official_005", "tokens_1024_official_005"
        ),
        "4096_k480_minus_4096_k128": _pair_ci("tokens_4096_official_005", "tokens_4096_k480_005"),
        "4096_conn4_minus_4096_official": _pair_ci(
            "tokens_4096_official_005", "tokens_4096_conn4_w10_005"
        ),
        "1024_conn4_minus_1024_official": _pair_ci(
            "tokens_1024_official_005", "tokens_1024_conn4_w10_005"
        ),
        "4096_monotone2d_w30_minus_4096_official": _pair_ci(
            "tokens_4096_official_005", "tokens_4096_monotone2d_w30_005"
        ),
        "4096_lcc_minus_4096_official": _pair_ci("tokens_4096_official_005", "tokens_4096_lcc_005"),
        "1024_lcc_minus_1024_official": _pair_ci("tokens_1024_official_005", "tokens_1024_lcc_005"),
    }

    # Pre-registered usability gates (official API configs only)
    usability_gates: dict[str, Any] = {}
    for cfg in ("tokens_4096_official_005", "tokens_1024_official_005", "tokens_1024_area_010"):
        ci_vs_center = paired_bootstrap_ci(
            page_center_hits,
            [1.0 if r["center_in_gt"] else 0.0 for r in conditions_rows[cfg]],
            strata,
        )
        usability_gates[cfg] = {
            **evaluate_usability_gate(conditions_summary[cfg], ci_vs_center),
            "center_minus_page_center_ci": ci_vs_center,
        }

    # Exploratory mini-pool retrieval (96 pages)
    retrieval_check = {
        "tokens_4096_k128": _mini_pool_retrieval_mrr(
            page_queries, q_cache, clustered["4096_sthac_k128"]
        ),
        "tokens_1024_k128": _mini_pool_retrieval_mrr(
            page_queries, q_cache, clustered["1024_sthac_k128"]
        ),
    }

    # Save full per-query dumps outside git under run_dir.
    write_json(run_dir / "all_conditions_rows.json", conditions_rows)

    # Compact demo summary without private host paths so committed JSON stays <= 60 KB
    # (full per-token hits and all per-query rows remain in run_dir outside git).
    def _sanitize_manifest(
        raw: Mapping[str, Any] | None, *, item_id: str | None = None
    ) -> dict[str, Any] | None:
        if raw is None:
            return None
        cleaned = {k: v for k, v in raw.items() if k != "path"}
        if "path" in raw and "file" not in cleaned:
            cleaned["file"] = Path(str(raw["path"])).name
        if item_id is not None and "item_id" not in cleaned:
            cleaned["item_id"] = item_id
        return cleaned

    def _compact_demo_entry(
        rec: Mapping[str, Any], *, is_quickstart: bool = False
    ) -> dict[str, Any]:
        top_box_raw = rec.get("top_box")
        top_box_tuple = _as_box(top_box_raw) if top_box_raw is not None else None
        grid_hw_raw = rec["grid_hw"]
        grid_hw = (int(grid_hw_raw[0]), int(grid_hw_raw[1]))
        out: dict[str, Any] = {
            "grid_hw": [grid_hw[0], grid_hw[1]],
            "tokens": rec["tokens"],
            "top_box": rec["top_box"],
            "winning_contrib": rec["winning_contrib"],
            "heat_sum": rec["heat_sum"],
            "num_hits_5pct": rec["num_hits_5pct"],
            "num_hits_unfiltered": rec["num_hits_unfiltered"],
            "min_cluster_area": rec["min_cluster_area"],
            "top_hits_5pct": [
                {
                    "token_text": h.get("token_text", ""),
                    "score": h["score"],
                    "contribution": h["contribution"],
                    "box_norm": h["box_norm"],
                }
                for h in rec.get("top_hits_5pct", [])[:4]
            ],
        }
        if is_quickstart:
            out["tolerance_check"] = check_box_tolerance(
                top_box_tuple,
                FDA_OFFICIAL_BOX,
                grid_hw=grid_hw,
                expected_grid=FDA_EXPECTED_GRID,
                winning_contrib=rec.get("winning_contrib"),
                heat_sum=rec.get("heat_sum"),
            )
        return out

    compact_demo: dict[str, Any] | None = None
    if demo_results is not None:
        compact_demo = {
            "fda_manifest": _sanitize_manifest(demo_results.get("fda_manifest")),
            "denmark_manifest": _sanitize_manifest(
                demo_results.get("denmark_manifest"), item_id=DENMARK_ITEM_ID
            ),
            "fda": {
                k: _compact_demo_entry(v, is_quickstart="quickstart" in k)
                for k, v in demo_results.get("fda", {}).items()
            },
            "denmark": {
                k: _compact_demo_entry(v) for k, v in demo_results.get("denmark", {}).items()
            },
        }

    missing_box_qids = [
        str(q["query_id"])
        for q in dataset["queries"]
        if q["kind"] == "page" and not q.get("target_box")
    ]

    return {
        "schema_version": "omnievie_localization_v1",
        "model_id": DEFAULT_MODEL_ID,
        "dataset": {
            "name": str(dataset.get("name") or dataset_path.parent.name),
            "sha256": ds_sha,
            "boxed_page_queries": len(page_queries),
            "missing_box_page_queries": len(missing_box_qids),
            "missing_box_query_ids": missing_box_qids,
            "unique_target_pages": len(page_caches[4096]),
            "domains": {
                "vidore_v3_computer_science": sum(
                    1 for s in strata if s == "vidore_v3_computer_science"
                ),
                "vidore_v3_hr": sum(1 for s in strata if s == "vidore_v3_hr"),
            },
            "queries_with_multiple_gt_boxes": multi_box_count,
        },
        "pre_registered_criteria": {
            "fda_reference_box": list(FDA_OFFICIAL_BOX),
            "fda_expected_grid": list(FDA_EXPECTED_GRID),
            "fda_tol_max_abs_diff": FDA_TOL_MAX_ABS_DIFF,
            "fda_tol_min_iou": FDA_TOL_MIN_IOU,
            "primary_cause_min_no_pred_drop_pp": 25.0,
            "usability_gate": {
                "max_no_prediction_rate": 0.20,
                "min_center_hit_rate": 0.50,
                "center_beats_page_center_95ci": True,
                "max_median_pred_area": 0.10,
                "min_unfiltered_median_heat_lift": 2.0,
            },
        },
        "runtime": runtime_info(),
        "demo": compact_demo,
        "legacy_parity": legacy_parity,
        "baselines": baselines,
        "conditions": conditions_summary,
        "paired_comparisons": paired_comparisons,
        "usability_gates": usability_gates,
        "exploratory_mini_pool_retrieval": retrieval_check,
    }


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render concise Markdown report for ``evals/results/omnievie_localization_v1.md``."""
    ds = report["dataset"]
    conds = report["conditions"]
    pairs = report["paired_comparisons"]
    base = report["baselines"]
    gates = report["usability_gates"]
    demo = report.get("demo") or {}
    rt = report["runtime"]

    def _pct(v: float | None) -> str:
        return "n/a" if v is None else f"{100.0 * v:.1f}%"

    def _f3(v: float | None) -> str:
        return "n/a" if v is None else f"{v:.3f}"

    def _f2(v: float | None) -> str:
        return "n/a" if v is None else f"{v:.2f}"

    def _ci_pp(c: Mapping[str, float]) -> str:
        return f"{100 * c['diff']:+.1f} pp [{100 * c['ci_low']:+.1f}, {100 * c['ci_high']:+.1f}]"

    c4096 = conds["tokens_4096_official_005"]
    c1024 = conds["tokens_1024_official_005"]
    c_k480 = conds["tokens_4096_k480_005"]
    c_conn4 = conds["tokens_4096_conn4_w10_005"]
    c_lcc = conds["tokens_4096_lcc_005"]
    p_1024 = pairs["1024_minus_4096_official_005"]
    p_k480 = pairs["4096_k480_minus_4096_k128"]
    p_conn4 = pairs["4096_conn4_minus_4096_official"]
    p_lcc = pairs["4096_lcc_minus_4096_official"]
    lp = report.get("legacy_parity") or {}

    missing_qids = ds.get("missing_box_query_ids") or []
    missing_note = (
        f"; `{', '.join(missing_qids)}` has no annotated box in ViDoRe" if missing_qids else ""
    )
    fda_1024 = demo.get("fda", {}).get("tokens_1024_quickstart_gated")
    fda_4096 = demo.get("fda", {}).get("tokens_4096_quickstart_gated")
    fda_summary = ""
    if fda_1024 and fda_4096:
        tc_1024 = fda_1024.get("tolerance_check") or {}
        g1024 = f"{fda_1024['grid_hw'][0]}x{fda_1024['grid_hw'][1]}"
        fda_summary = (
            f"On the public FDA Quick Start slide (`corpus_id={FDA_CORPUS_ID}`), `4096` returns "
            f"`top_box = {fda_4096['top_box']}`; `1024` reproduces the `{g1024}` grid and target "
            f"line rows (`y = {fda_1024['top_box'][1]}..{fda_1024['top_box'][3]}`), returning "
            f"`{fda_1024['top_box']}` vs README's `{list(FDA_OFFICIAL_BOX)}` "
            f"(`IoU = {_f3(tc_1024.get('iou'))}`, identical in BF16 and FP32), while `1024` "
            "reproduces both Fig 8(a) highlights (DK row and `contracts` title) on the cached "
            "Denmark table page."
        )

    lines = [
        "# OmniEVIE-4B Page-Box Localization Diagnostic (`media-index#11`)",
        "",
        f"Evaluates `tencent/OmniEVIE-4B` (`omnievie {rt['packages'].get('omnievie')}`) on the "
        f"{ds['boxed_page_queries']} boxed ViDoRe V3 pages from "
        f"`{ds.get('name', 'public-bakeoff-v1')}` "
        f"({ds['domains']['vidore_v3_computer_science']} CS, {ds['domains']['vidore_v3_hr']} HR; "
        f"{ds['unique_target_pages']} unique pages{missing_note}) "
        "and on OmniEVIE's official documented demo pages. Legacy `bakeoff_public_v1.{json,md}` "
        "results are preserved untouched.",
        "",
        "## Root Cause Summary",
        "",
        "1. **No call-site bug in `media-index`.** Direct `omnievie.localize.localize_image` "
        f"matches `evals/run_bakeoff.py` on all {ds['boxed_page_queries']} queries "
        f"(`{lp.get('direct_official_vs_legacy_rounded_pred_diffs', 0)}` direct-vs-rounded diffs, "
        f"`{lp.get('legacy_bakeoff_v1_vs_reproduced_pred_diffs', 0)}` diffs vs committed "
        f"`bakeoff_public_v1.json`; exact reproduction of {_pct(c4096['no_prediction_rate'])} "
        f"no-box, {_f3(c4096['mean_iou'])} IoU, {_pct(c4096['center_hit_rate'])} center hit, "
        f"{_f2(c4096['median_heat_lift_unfiltered'])} unfiltered heat lift).",
        "2. **Primary cause — spatially scattered ST-HAC clusters inflate axis-aligned bounding "
        "boxes past the 5% cap.** Unconstrained Ward clustering (`position_weight = 0.10`) "
        "splits each matched cluster into a median of "
        f"**{c4096['median_matched_components']:.0f}** "
        "disconnected components (median fill ratio "
        f"`{c4096['median_matched_fill_ratio']:.3f}`), turning clusters covering `<1%` of page "
        f"patches into bounding rectangles with median smallest area "
        f"**{_pct(c4096['median_min_cluster_area'])}**. Enforcing 4-neighbor spatial contiguity "
        f"(`conn4`, still `K=128`, `cap=5%`) or extracting the largest 4-connected component "
        f"(`lcc`) cuts no-box from **{_pct(c4096['no_prediction_rate'])} -> "
        f"{_pct(c_conn4['no_prediction_rate'])}** ({_ci_pp(p_conn4['no_prediction_rate'])}) "
        f"and lifts center hit from **{_pct(c4096['center_hit_rate'])} -> "
        f"{_pct(c_conn4['center_hit_rate'])}** (`conn4`) / "
        f"**{_pct(c_lcc['center_hit_rate'])}** (`lcc`, heat lift "
        f"{_f2(c_lcc['median_heat_lift_unfiltered'])}, {_ci_pp(p_lcc['center_hit_rate'])}). "
        f"Mean IoU remains very low ({_f3(c_conn4['mean_iou'])} / {_f3(c_lcc['mean_iou'])}) "
        "because single-token boxes are tiny "
        f"({_pct(c_conn4['median_pred_area'])} / {_pct(c_lcc['median_pred_area'])} vs "
        f"{_pct(base['gt_area_median'])} median GT area), and even these non-official variants "
        "miss the `>= 50%` center-hit usability bar. Replacing `sinusoidal_2d` with `monotone_2d` "
        "alone does not fix scatter at `4096` because `position_weight` (0.10 to 0.30) is "
        "dominated by semantic similarity across repeated text on dense pages.",
        "3. **Compounding cause — `omnievie 1.0.0` overrides the checkpoint's 1024-token pixel "
        "cap with 4096 tokens (~29:1 vs ~8:1 ST-HAC compression).** `processor_config.json` ships "
        "`max_pixels = 1,048,576` (1,024 tokens, matching Fig 7's 23x42 = 966-patch slide), but "
        "`OmniEVIEProcessor` defaults to `max_image_tokens = 4096`. Switching to `1024` tokens "
        f"cuts ViDoRe no-box by **{_ci_pp(p_1024['no_prediction_rate'])}** "
        f"({_pct(c4096['no_prediction_rate'])} -> {_pct(c1024['no_prediction_rate'])}, "
        f"median smallest cluster {_pct(c4096['median_min_cluster_area'])} -> "
        f"{_pct(c1024['median_min_cluster_area'])}). Keeping `4096` tokens while matching "
        f"1024's ~8:1 compression (`budget = 480`) cuts no-box by "
        f"**{_ci_pp(p_k480['no_prediction_rate'])}** (to {_pct(c_k480['no_prediction_rate'])}, "
        f"center hit {_pct(c_k480['center_hit_rate'])}), proving the degradation at `4096` is "
        "driven by 29:1 ST-HAC compression rather than degraded visual tokens.",
        "4. **Outcome for `#2` and upstream demo.** Even at `1024` tokens, every official-API "
        "configuration fails the pre-registered usability gate and trails the trivial page-center "
        f"baseline ({_pct(c1024['center_hit_rate'])} vs {_pct(base['page_center_hit_rate'])}). "
        f"{fda_summary}",
        "",
        "## 1. Upstream Demo Reproduction",
        "",
    ]

    if demo and "fda" in demo:
        fm = demo.get("fda_manifest", {})
        lines.append(
            f"- **Quick Start / Fig 7 slide provenance:** "
            f"`{fm.get('repo')}@{fm.get('revision', '')[:12]}` "
            f"`corpus_id={fm.get('corpus_id')}` (`{fm.get('file_name')}`, "
            f"page `{fm.get('page_number_in_doc')}`, size `{fm.get('image_size')}`, "
            f"dataset `{fm.get('dataset_license')}`, FDA public domain)."
        )
        lines.append(
            f"- **Pre-registered tolerance:** `grid_hw == {list(FDA_EXPECTED_GRID)}`, "
            f"`top_box != None`, `contrib > 0`, `heat_sum > 0`, "
            f"`max_abs_diff <= {FDA_TOL_MAX_ABS_DIFF}`, `IoU >= {FDA_TOL_MIN_IOU}` "
            f"vs official `{list(FDA_OFFICIAL_BOX)}`."
        )
        lines.extend(
            [
                "",
                "| Run | Grid (h x w) | `top_box` | IoU vs official | "
                "Max abs diff | Min cluster area | Pass |",
                "|---|---:|---|---:|---:|---:|---|",
            ]
        )
        for key, rec in demo["fda"].items():
            tc = rec.get("tolerance_check")
            iou_s = _f3(tc["iou"]) if tc else "—"
            diff_s = f"{tc['max_abs_diff']:.4f}" if (tc and tc["max_abs_diff"] is not None) else "—"
            pass_s = ("**PASS**" if tc["passed"] else "FAIL") if tc else "—"
            lines.append(
                f"| `{key}` | `{rec['grid_hw'][0]}x{rec['grid_hw'][1]}` | `{rec['top_box']}` | "
                f"{iou_s} | {diff_s} | {_pct(rec['min_cluster_area'])} | {pass_s} |"
            )
        if demo.get("denmark"):
            lines.extend(
                [
                    "",
                    "Fig 8(a) cached Denmark table page (`vidore_v3_hr-414.png`, query 225; "
                    "ViDoRe GT boxes: DK row `[0.1324, 0.3963, 0.6536, 0.4263]`, "
                    "title/header `[0.1119, 0.0864, 0.8622, 0.2168]`):",
                    "",
                ]
            )
            for key, rec in demo["denmark"].items():
                hits_s = ", ".join(
                    f"`{h['token_text'].strip() or repr(h['token_text'])}` -> `{h['box_norm']}`"
                    for h in rec.get("top_hits_5pct", [])
                )
                lines.append(
                    f"- `{key}`: grid `{rec['grid_hw'][0]}x{rec['grid_hw'][1]}`, "
                    f"`top_box={rec['top_box']}`, `num_hits_5pct={rec['num_hits_5pct']}`, "
                    f"min cluster area `{_pct(rec['min_cluster_area'])}` "
                    f"(top <=5% hits: {hits_s})."
                )
    else:
        lines.append("- Demo checks not run.")

    lines.extend(
        [
            "",
            "## 2. ViDoRe V3 Localization (99 Boxed Pages)",
            "",
            "### Primary Comparison & Causal Ablations (Fixed `max_area_ratio = 0.05`)",
            "",
            "| Condition | No-box | Zero-contrib | Center hit | Mean IoU | Med pred area | "
            "Unfilt lift | Filt lift (uncond / cond, n) | Peak in GT | Med min-cluster area | "
            "Med fill ratio | Med comps |",
            "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|",
        ]
    )

    primary_order = [
        "tokens_4096_legacy_rounded",
        "tokens_4096_official_005",
        "tokens_1024_official_005",
        "tokens_4096_k480_005",
        "tokens_4096_w0_005",
        "tokens_4096_w30_005",
        "tokens_4096_monotone2d_w10_005",
        "tokens_4096_monotone2d_w30_005",
        "tokens_4096_conn4_w10_005",
        "tokens_4096_lcc_005",
        "tokens_1024_w0_005",
        "tokens_1024_w30_005",
        "tokens_1024_monotone2d_w10_005",
        "tokens_1024_monotone2d_w30_005",
        "tokens_1024_conn4_w10_005",
        "tokens_1024_lcc_005",
        "tokens_4096_unclustered_005",
        "tokens_1024_unclustered_005",
    ]
    for name in primary_order:
        if name not in conds:
            continue
        c = conds[name]
        filt_s = (
            f"{_f2(c['median_heat_lift_filtered_uncond'])} / "
            f"{_f2(c['median_heat_lift_filtered_cond'])} (n={c['nonempty_heat_count']})"
        )
        lines.append(
            f"| `{name}` | {_pct(c['no_prediction_rate'])} | "
            f"{_pct(c['zero_contrib_top_box_rate'])} | "
            f"{_pct(c['center_hit_rate'])} | {_f3(c['mean_iou'])} | "
            f"{_pct(c['median_pred_area'])} | "
            f"{_f2(c['median_heat_lift_unfiltered'])} | {filt_s} | "
            f"{_pct(c['heat_peak_in_gt_rate'])} | "
            f"{_pct(c['median_min_cluster_area'])} | {_f3(c['median_matched_fill_ratio'])} | "
            f"{_f2(c['median_matched_components'])} |"
        )

    lines.append("")
    lines.append(
        "_Note:_ `tokens_4096_legacy_rounded` mirrors `evals/run_bakeoff.py`'s single unfiltered "
        "heat map (`max_area_ratio=None`, `n=99`) so its `Filt lift` column equals `Unfilt lift`. "
        "`tokens_*_lcc_005` rows report effective largest-4-connected-component geometry."
    )

    lines.extend(
        [
            "",
            "### Mechanical Area-Cap Sweep & Query/Selection Ablations",
            "",
            "| Condition | Cap | No-box | Center hit | Mean IoU | Med pred area | "
            "Multi-box center | Multi-box max IoU |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    secondary_order = [
        "tokens_4096_area_010",
        "tokens_4096_area_025",
        "tokens_4096_area_none",
        "tokens_1024_area_010",
        "tokens_1024_area_025",
        "tokens_1024_area_none",
        "tokens_4096_uniform_weights_005",
        "tokens_4096_with_aug_005",
        "tokens_4096_pos_contrib_005",
        "tokens_4096_max_heat_cluster_005",
        "tokens_1024_uniform_weights_005",
        "tokens_1024_with_aug_005",
        "tokens_1024_pos_contrib_005",
        "tokens_1024_max_heat_cluster_005",
    ]
    for name in secondary_order:
        if name not in conds:
            continue
        c = conds[name]
        cap_s = "None" if c["max_area_ratio"] is None else f"{c['max_area_ratio']:.2f}"
        lines.append(
            f"| `{name}` | {cap_s} | {_pct(c['no_prediction_rate'])} | "
            f"{_pct(c['center_hit_rate'])} | "
            f"{_f3(c['mean_iou'])} | {_pct(c['median_pred_area'])} | "
            f"{_pct(c['multibox_center_hit_rate'])} | {_f3(c['multibox_mean_max_iou'])} |"
        )

    lines.extend(
        [
            "",
            "### Paired Bootstrap Comparisons (10,000 Resamples Stratified by CS/HR, Seed 0)",
            "",
            "| Comparison | Δ No-box [95% CI] | Δ Center hit [95% CI] | "
            "Δ Mean IoU [95% CI] | Δ Unfilt median lift [95% CI] |",
            "|---|---|---|---|---|",
        ]
    )
    for key, comp in pairs.items():
        iou_c = comp["mean_iou"]
        lift_c = comp["median_heat_lift_unfiltered"]
        lines.append(
            f"| `{key}` | {_ci_pp(comp['no_prediction_rate'])} | "
            f"{_ci_pp(comp['center_hit_rate'])} | "
            f"{iou_c['diff']:+.3f} [{iou_c['ci_low']:+.3f}, {iou_c['ci_high']:+.3f}] | "
            f"{lift_c['diff']:+.2f} [{lift_c['ci_low']:+.2f}, {lift_c['ci_high']:+.2f}] |"
        )

    r4096 = base["random_valid_cluster_4096"]
    r1024 = base["random_valid_cluster_1024"]
    lines.extend(
        [
            "",
            "### Trivial Baselines & Mathematical Ceilings",
            "",
            f"- Page-center point `(0.5, 0.5)`: **{_pct(base['page_center_hit_rate'])}** "
            f"single-box center hit ({_pct(base['page_center_hit_rate_multibox'])} multi-box); "
            f"centered 5% box mean IoU **{_f3(base['centered_5pct_box_mean_iou'])}**.",
            f"- Full-page box `(0, 0, 1, 1)`: mean IoU "
            f"**{_f3(base['full_page_box_mean_iou'])}** (= mean GT area).",
            f"- Uniform random point expected hit rate: "
            f"**{_pct(base['uniform_random_point_expected_hit_rate'])}**; "
            "chance heat lift: **1.00**.",
            f"- GT box area distribution: min `{_pct(base['gt_area_min'])}`, "
            f"median `{_pct(base['gt_area_median'])}`, max `{_pct(base['gt_area_max'])}`; "
            f"**{_pct(base['gt_area_gt_5pct_rate'])}** of GT boxes exceed 5% of page.",
            f"- Continuous theoretical IoU ceiling at `area <= 5%`: mean "
            f"**{_f3(base['iou_ceiling_5pct_mean'])}**, "
            f"median **{_f3(base['iou_ceiling_5pct_median'])}**.",
            f"- Random valid (`<= 5%`) ST-HAC cluster: at 4096 tokens median "
            f"`{r4096['median_valid_clusters_per_page']}` valid clusters/page "
            f"(no-box {_pct(r4096['no_prediction_rate'])}, "
            f"center hit {_pct(r4096['center_hit_rate'])}); "
            f"at 1024 tokens median `{r1024['median_valid_clusters_per_page']}` "
            f"valid clusters/page (no-box {_pct(r1024['no_prediction_rate'])}, "
            f"center hit {_pct(r1024['center_hit_rate'])}).",
            "",
            "### Pre-Registered Usability Gate & Exploratory 96-Page Retrieval Check",
            "",
        ]
    )
    check_labels = {
        "no_prediction_rate_le_0.20": "no-box<=20%",
        "center_hit_rate_ge_0.50": "center>=50%",
        "center_beats_page_center_ci_gt_0": "beats-center-95%CI",
        "median_pred_area_le_0.10": "med-area<=10%",
        "unfiltered_median_heat_lift_ge_2.0": "unfilt-lift>=2.0",
    }
    for cfg, g in gates.items():
        ci = g["center_minus_page_center_ci"]
        chk_s = ", ".join(
            f"{check_labels.get(k, k)}={'PASS' if v else 'FAIL'}" for k, v in g["checks"].items()
        )
        lines.append(
            f"- `{cfg}`: **{'PASS' if g['passed'] else 'FAIL'}** "
            f"(center - page_center = {_ci_pp(ci)}; {chk_s})."
        )
    ret = report["exploratory_mini_pool_retrieval"]
    r4 = ret["tokens_4096_k128"]
    r1 = ret["tokens_1024_k128"]
    lines.append(
        "- Exploratory 96-page mini-pool retrieval (`K=128`, any `relevant_id`): "
        f"`4096` MRR **{r4['mrr']:.3f}** (R@1 {r4['r1']:.3f}) vs "
        f"`1024` MRR **{r1['mrr']:.3f}** (R@1 {r1['r1']:.3f})."
    )

    fda_4096_grid = (
        f"{fda_4096['grid_hw'][0]}x{fda_4096['grid_hw'][1]} = {fda_4096['tokens']}"
        if fda_4096
        else "n/a"
    )
    fda_4096_min_area = _pct(fda_4096["min_cluster_area"]) if fda_4096 else "n/a"
    fda_1024_box = fda_1024["top_box"] if fda_1024 else None
    fda_1024_iou = _f3((fda_1024.get("tolerance_check") or {}).get("iou")) if fda_1024 else "n/a"
    lines.extend(
        [
            "",
            "## 3. Local Upstream Discrepancy Notes (Not Posted Upstream)",
            "",
            "Captured locally for reference (no upstream issue posted):",
            "",
            "- **Default `max_image_tokens = 4096` breaks even the Quick Start slide.** "
            "`tencent/OmniEVIE-4B` `processor_config.json` sets `max_pixels = 1,048,576` "
            "(1,024 tokens), which produces the `23x42 = 966`-patch grid cited in README/Fig 7 "
            f"for the FDA slide (`{VIDORE_PHARMA_REPO}` `corpus_id={FDA_CORPUS_ID}`). "
            "However, `omnievie.processing.OmniEVIEProcessor` overrides `max_pixels` to "
            f"`4096 * 1024 = 4,194,304`, yielding `{fda_4096_grid}` tokens and "
            f"`top_box = {fda_4096['top_box'] if fda_4096 else None}` "
            f"(0 hits <= 5%, smallest matched cluster {fda_4096_min_area}).",
            "- **Horizontal cluster split on the FDA slide at `max_image_tokens = 1024`.** "
            "At `1024` tokens, pinned `omnievie 1.0.0` (`Tencent/OmniEVIE@af99816`) reproduces "
            f"the `23x42` grid and target line rows, returning `{fda_1024_box}` in both "
            f"BF16+flash_attn and FP32+SDPA (gated or uniform), vs README's "
            f"`{list(FDA_OFFICIAL_BOX)}` (`IoU = {fda_1024_iou}`). Tencent's exact "
            "`photos/fda_slide.png` bytes are not shipped in the repo, and in BF16 the "
            "higher-scoring `Strategic`/`Policy` cluster pulls in a bottom-row outlier patch "
            "(`y1 = 23`), pushing its AABB past 5%.",
            "- **Non-contiguous Ward clusters + AABB area filter + zero-contrib `top_box`.** "
            "`omnievie.localize.localize_image` computes an axis-aligned bounding rectangle over "
            "all patches of a Ward cluster (`position_weight = 0.10`), so a single distant patch "
            "discards valid clusters under `max_area_ratio = 0.05`. In addition, initializing "
            "`best_contrib = -1.0` allows `c == 0.0` tokens (`sim <= 0.38`) to become `top_box` "
            f"even when `heat_map.sum() == 0` ({_pct(c4096['zero_contrib_top_box_rate'])} of "
            f"ViDoRe queries at 4096; {_pct(c1024['zero_contrib_top_box_rate'])} at 1024).",
            "",
            "## 4. Runtime & Provenance",
            "",
            f"- GPU: `{rt['nvidia_smi']}` (SM `{rt['compute_capability']}`)",
            f"- Python `{rt['python']}`, torch `{rt['torch']}` (CUDA `{rt['cuda_runtime']}`), "
            f"gdn_kernel `{rt['gdn_kernel']}`",
            f"- Packages: `transformers {rt['packages'].get('transformers')}`, "
            f"`flash-attn {rt['packages'].get('flash-attn')}`, "
            f"`omnievie {rt['packages'].get('omnievie')}`, "
            f"`scikit-learn {rt['packages'].get('scikit-learn')}`, "
            f"`scipy {rt['packages'].get('scipy')}`, `numpy {rt['packages'].get('numpy')}`",
            f"- Git commit: `{rt['git_commit']}`",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--vidore-root", type=Path, default=DEFAULT_VIDORE_ROOT)
    parser.add_argument("--demo-dir", type=Path, default=DEFAULT_DEMO_DIR)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--fetch-demo", action="store_true")
    parser.add_argument("--run-demo", action="store_true")
    parser.add_argument("--run-vidore", action="store_true")
    parser.add_argument("--report", type=Path, default=None, help="Output prefix for .json and .md")
    parser.add_argument("--checkpoint-every", type=float, default=60.0)
    args = parser.parse_args(argv)

    _configure_runtime_env()
    if args.fetch_demo:
        manifest = fetch_fda_demo(args.demo_dir)
        print(
            f"[fetch-demo] {manifest['path']} ({manifest['image_size']}, "
            f"sha256={manifest['sha256'][:12]})"
        )

    demo_results: dict[str, Any] | None = None
    demo_path = args.run_dir / "demo_results.json"
    if args.run_demo:
        demo_results = run_demo_checks(args.demo_dir, run_dir=args.run_dir)
        print(
            "[run-demo] FDA 1024 quickstart:",
            demo_results["fda"]["tokens_1024_quickstart_gated"]["tolerance_check"],
            flush=True,
        )
    elif demo_path.exists():
        demo_results = json.loads(demo_path.read_text(encoding="utf-8"))

    if args.run_vidore:
        extract_vidore_caches(args.dataset, args.run_dir, checkpoint_every_s=args.checkpoint_every)

    if args.report is not None:
        report = analyze_vidore_caches(
            args.dataset,
            args.run_dir,
            vidore_root=args.vidore_root if args.vidore_root.exists() else None,
            demo_results=demo_results,
        )
        json_path = args.report.with_suffix(".json")
        md_path = args.report.with_suffix(".md")
        write_json(json_path, report)
        md_path.write_text(render_markdown_report(report), encoding="utf-8")
        print(f"[report] wrote {json_path} ({json_path.stat().st_size} B) and {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
