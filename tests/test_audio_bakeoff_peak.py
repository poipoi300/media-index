"""The #3 bakeoff keeps the highest ASR VRAM peak across interrupted and resumed segments."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
from audio_bakeoff import asr_peak_vram_mib  # type: ignore[import-not-found]


def test_interrupted_segment_peak_survives_a_resume() -> None:
    rows = [
        {"id": "a", "peak_process_vram_mib": 1800},  # interrupted segment, no metadata saved
        {"id": "b", "peak_process_vram_mib": 1200},  # resumed segment
    ]
    assert asr_peak_vram_mib(rows, {"peak_process_vram_mib": 1200}) == 1800


def test_peak_falls_back_to_metadata_for_older_runs() -> None:
    assert asr_peak_vram_mib([{"id": "a"}], {"peak_process_vram_mib": 1312}) == 1312
    assert asr_peak_vram_mib([{"id": "a"}], {}) is None
