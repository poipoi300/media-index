"""Checkpoint round-trip for the live bakeoff's per-kind representation files."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))

from run_bakeoff import load_reps, save_reps  # type: ignore[import-not-found]


def test_load_reps_round_trips_variable_length_rows(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    reps = {f"item-{i}": rng.standard_normal((i + 1, 4)).astype(np.float32) for i in range(5)}
    path = tmp_path / "reps-page.npz"
    save_reps(path, reps)
    loaded = load_reps(path, single_vector=False)
    assert list(loaded) == list(reps)
    for key, mat in reps.items():
        np.testing.assert_array_equal(loaded[key], mat)


def test_load_reps_holds_one_copy_of_the_data(tmp_path: Path) -> None:
    """Each ``NpzFile[key]`` access decompresses a fresh full copy; rows must not each keep
    their own (2470 page rows x 25 MB once OOM-killed the bakeoff at 70 GB)."""
    reps = {f"item-{i}": np.full((1, 8), i, dtype=np.float32) for i in range(50)}
    path = tmp_path / "reps-text.npz"
    save_reps(path, reps)
    loaded = load_reps(path, single_vector=True)
    bases = {id(r.base if r.base is not None else r) for r in loaded.values()}
    assert len(bases) == 1
    assert [float(r[0]) for r in loaded.values()] == list(range(50))
