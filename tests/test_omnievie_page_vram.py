"""Deterministic CPU tests for the OmniEVIE-4B mixed-size page VRAM eval (``media-index#15``)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from evals.omnievie_page_vram import (  # noqa: E402
    CONDITIONS,
    build_checkpoint_payload,
    build_report,
    check_record_invariants,
    compare_page_centroids,
    evaluate_gates,
    exact_mannwhitney_u_pvalue,
    is_competing_compute_process,
    load_checkpoint_state,
    merge_peak,
    parse_nvidia_smi_compute_apps,
    render_markdown,
    select_abba_mixed_indices,
    select_mixed_chunk_starts,
    summarize_parity,
)

from media_index.omnievie_backend import (  # noqa: E402
    OmniEVIE4BBackend,
    image_batch_token_budget,
)


def test_condition_configs_pin_budgeted_vs_legacy_batch_limits() -> None:
    """Ensure legacy_16k truly hits 16384 tokens (bs=4/6) while default 12g runs bs=1."""
    c12 = CONDITIONS["full-12g"]
    c16 = CONDITIONS["mixed-16g"]
    cleg = CONDITIONS["mixed-legacy-16k"]

    assert (
        image_batch_token_budget(c12.peak_vram_mib, max_batch_tokens=c12.max_batch_tokens) == 3200
    )
    assert (
        image_batch_token_budget(c16.peak_vram_mib, max_batch_tokens=c16.max_batch_tokens) == 8320
    )
    assert (
        image_batch_token_budget(cleg.peak_vram_mib, max_batch_tokens=cleg.max_batch_tokens)
        == 16384
    )

    b_leg = OmniEVIE4BBackend(
        max_batch_size=cleg.max_batch_size,
        max_batch_tokens=cleg.max_batch_tokens,
        peak_vram_mib=cleg.peak_vram_mib,
    )
    assert b_leg._image_batch_limit(1700, 2200) == 4
    assert b_leg._image_batch_limit(1386, 1970) == 6

    b_12 = OmniEVIE4BBackend(
        max_batch_size=c12.max_batch_size,
        max_batch_tokens=c12.max_batch_tokens,
        peak_vram_mib=c12.peak_vram_mib,
    )
    assert b_12._image_batch_limit(1700, 2200) == 1
    assert b_12._image_batch_limit(500, 375) == 8


def test_exact_mannwhitney_u_pvalue_handles_disjoint_and_tied_samples() -> None:
    # 6 vs 6 non-overlapping: 2 / C(12, 6) = 2 / 924.
    p_disjoint = exact_mannwhitney_u_pvalue([1, 2, 3, 4, 5, 6], [10, 11, 12, 13, 14, 15])
    assert p_disjoint == pytest.approx(2.0 / 924.0, abs=1e-12)
    # Identical samples: p = 1.0.
    assert exact_mannwhitney_u_pvalue([5.0] * 6, [5.0] * 6) == pytest.approx(1.0, abs=1e-12)
    with pytest.raises(ValueError, match="non-empty"):
        exact_mannwhitney_u_pvalue([], [1.0])


def test_parse_nvidia_smi_compute_apps_isolates_pid_and_ignores_na() -> None:
    sample = "1234, 11432\n5678, 2772\n9999, [N/A]\nbadline\n"
    mine, foreign = parse_nvidia_smi_compute_apps(sample, my_pid=1234)
    assert mine == 11432
    assert foreign == {5678: 2772}
    # Baseline small desktop process (<512 MiB) is not competing load; large or new process is.
    assert is_competing_compute_process(2929, 306, baseline_small_pids={2929}) is False
    assert is_competing_compute_process(2929, 600, baseline_small_pids={2929}) is True
    assert is_competing_compute_process(5678, 250, baseline_small_pids={2929}) is True


def test_merge_peak_and_parity_invariants() -> None:
    assert merge_peak(None, 11200.0) == 11200.0
    assert merge_peak(11400.0, 11200.0) == 11400.0
    assert merge_peak(None, None) is None

    rng = np.random.default_rng(7)
    vecs = rng.standard_normal((32, 64)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    i8 = np.clip(np.rint(vecs * 127.0), -127, 127).astype(np.int8)
    assert check_record_invariants(i8) == []
    cmp = compare_page_centroids(i8, i8)
    assert cmp["mean_cosine"] == pytest.approx(1.0, abs=1e-5)
    assert cmp["sym_centroid_maxsim"] == pytest.approx(1.0, abs=1e-5)

    bad = np.zeros((2, 64), dtype=np.int8)
    assert "zero_row_norm" in check_record_invariants(bad)

    summary = summarize_parity({"p1": i8, "p2": bad}, {"p1": i8, "p2": i8})
    assert summary["structural_error_count"] == 1
    assert summary["items_matched_ref"] == 1


def test_subset_selection_covers_mixed_chunks_and_abba() -> None:
    sizes = (
        [(1700, 2200)] * 32
        + [(1654, 2339)] * 16
        + ([(1654, 2339)] * 6 + [(1386, 1970)] * 8 + [(1386, 1969)] * 2)
    )
    starts = select_mixed_chunk_starts(sizes, chunk_size=16, max_chunks=10)
    assert starts == [0, 32, 48]
    abba_idx = select_abba_mixed_indices(sizes, chunk_size=16)
    assert len(abba_idx) == 32
    assert abba_idx[:16] == list(range(0, 16))
    assert abba_idx[16:] == list(range(48, 64))


def test_build_report_and_render_markdown(tmp_path: Path) -> None:
    (tmp_path / "full-12g").mkdir()
    full_payload = {
        "condition": "full-12g",
        "chunk_size": 16,
        "config": {
            "peak_vram_mib": 12288,
            "max_batch_size": 8,
            "max_batch_tokens": 16384,
            "image_batch_token_budget": 3200,
        },
        "items_total": 2470,
        "items_encoded": 2470,
        "resumed_from": 0,
        "wall_seconds": 1700.0,
        "pages_per_sec": 1.453,
        "stage_seconds": {"decode": 20.0, "forward_gpu": 1100.0, "sthac_pooling_cpu": 580.0},
        "vram_mib": {
            "peak_allocated": 9920.1,
            "peak_reserved": 10784.0,
            "peak_process_nvml": 11432.0,
            "peak_gpu_used": 12500.0,
            "min_gpu_free": 20100.0,
        },
        "gpu_monitor": {"gpu_util_mean": 71.0},
        "shape_stats": {
            "unique_sizes": 1,
            "size_counts": {"1700x2200": 2470},
            "actual_grid_by_size": {
                "1700x2200": {
                    "grid_thw": [1, 138, 106],
                    "actual_visual_tokens": 3657,
                    "estimated_visual_tokens": 3726,
                    "seq_len": 3664,
                    "effective_batch_limit": 1,
                }
            },
            "forward_batch_size_counts": {"1": 2470},
            "max_batch_size_executed": 1,
            "max_visual_tokens_per_forward": 3657,
        },
        "error_count": 0,
        "parity_vs_frozen_bakeoff_v1": {
            "items_checked": 2470,
            "items_matched_ref": 2470,
            "structural_error_count": 0,
            "mean_cosine": {"min": 0.991, "p01": 0.996, "median": 0.999, "mean": 0.999, "max": 1.0},
            "mean_max_abs_diff": {
                "min": 0.0,
                "p01": 0.0,
                "median": 0.005,
                "mean": 0.006,
                "max": 0.03,
            },
            "sym_centroid_maxsim": {
                "min": 0.98,
                "p01": 0.99,
                "median": 0.995,
                "mean": 0.995,
                "max": 1.0,
            },
        },
        "runtime": {
            "nvidia_smi": "RTX 5090",
            "compute_capability": "12.0",
            "python": "3.12.16",
            "torch": "2.10.0+cu130",
            "cuda_runtime": "13.0",
            "gdn_kernel": "torch",
            "packages": {"omnievie": "1.0.0"},
            "git_commit": "deadbeef",
        },
    }
    (tmp_path / "full-12g" / "result.json").write_text(json.dumps(full_payload), encoding="utf-8")

    rep = build_report(tmp_path)
    assert rep["gates"]["passed"] is True
    md = render_markdown(rep)
    assert "PASS" in md
    assert "`full-12g`" in md
    assert "11432.0 MiB" in md

    # Resumed run must fail the unbroken-run gate.
    resumed = dict(full_payload, resumed_from=16)
    assert evaluate_gates(resumed, None, None)["passed"] is False

    # Incomplete or low-VRAM-aborted mixed-16g must fail the mixed_16g_complete gate.
    mixed_aborted = {
        "items_total": 160,
        "items_encoded": 64,
        "aborted_low_vram": True,
        "error_count": 0,
        "vram_mib": {
            "peak_allocated": 11100.0,
            "peak_reserved": 13400.0,
            "peak_process_nvml": 14100.0,
        },
        "shape_stats": {"max_batch_size_executed": 3},
    }
    mixed_gates = evaluate_gates(full_payload, mixed_aborted, None)
    assert mixed_gates["checks"]["mixed_16g_complete"] is False
    assert mixed_gates["passed"] is False


def test_checkpoint_payload_roundtrip_preserves_flat_resume_keys(tmp_path: Path) -> None:
    """Flat checkpoint schema matches every key read on resume after an abort."""
    ckpt = tmp_path / "checkpoint.json"
    payload = build_checkpoint_payload(
        condition="full-12g",
        items_done=160,
        items_total=2470,
        items_timed=160,
        resumed_from=0,
        wall_seconds=112.5,
        decode_seconds=4.0,
        forward_seconds=74.0,
        pooling_seconds=25.0,
        peak_allocated_mib=9920.1,
        peak_reserved_mib=10784.0,
        peak_process_vram_mib=11432.0,
        forward_batch_size_counts={1: 160},
        actual_grid_by_size={"1700x2200": {"grid_thw": [1, 138, 106]}},
        max_visual_tokens_per_forward=3796,
        errors=[],
    )
    ckpt.write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_checkpoint_state(ckpt)
    assert loaded["decode_seconds"] == 4.0
    assert loaded["forward_seconds"] == 74.0
    assert loaded["pooling_seconds"] == 25.0
    assert loaded["peak_allocated_mib"] == 9920.1
    assert loaded["peak_reserved_mib"] == 10784.0
    assert loaded["peak_process_vram_mib"] == 11432.0
    assert loaded["forward_batch_size_counts"] == {"1": 160}
    assert loaded["max_visual_tokens_per_forward"] == 3796
