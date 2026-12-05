"""Live GPU check: the production ParaSpeechCLAP captioner reproduces the #3 bakeoff run.

Opt-in (``MEDIA_INDEX_GPU_TESTS=1``); needs the bakeoff's recorded captions under
``~/.cache/media-index/evals/runs/audio-bakeoff-v1``.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

if os.environ.get("MEDIA_INDEX_GPU_TESTS") != "1":
    pytest.skip("set MEDIA_INDEX_GPU_TESTS=1 for live GPU tests", allow_module_level=True)
torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA unavailable", allow_module_level=True)

RUNS = Path.home() / ".cache/media-index/evals/runs/audio-bakeoff-v1"
RECORDED = RUNS / "captions-paraspeechclap.jsonl"
if not RECORDED.exists():
    pytest.skip(f"recorded captions missing: {RECORDED}", allow_module_level=True)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
from audio_bakeoff import decode, load_dataset  # type: ignore[import-not-found]  # noqa: E402

from media_index.audio import compute_deterministic_features  # noqa: E402
from media_index.audio_captioners import ParaSpeechClapCaptioner  # noqa: E402


def test_production_captioner_matches_recorded_bakeoff_run() -> None:
    recorded = {r["id"]: r for r in map(json.loads, RECORDED.read_text().splitlines())}
    data = load_dataset()
    clips = [c for c in data["attributes"] + data["clotho"] if c["id"] in recorded][::12]
    assert len(clips) >= 50
    cap = ParaSpeechClapCaptioner()
    worst = 0.0
    for c in clips:
        wav = decode(c["path"])
        scores = cap.scores(wav, device="gpu")
        ref = recorded[c["id"]]["scores"]
        worst = max(worst, max(abs(scores[k] - ref[k]) for k in ref))
        caption = cap.caption(wav, 16000, compute_deterministic_features(wav, 16000), device="gpu")
        assert caption == recorded[c["id"]]["caption"], c["id"]
    assert worst < 1e-4, worst


def test_cpu_captioner_matches_recorded_gpu_run() -> None:
    """A CPU-granted slot runs the captioner in fp32; its scores must match the GPU bakeoff."""
    recorded = {r["id"]: r for r in map(json.loads, RECORDED.read_text().splitlines())}
    data = load_dataset()
    clips = [c for c in data["attributes"] if c["id"] in recorded][::54]
    assert len(clips) >= 8
    cap = ParaSpeechClapCaptioner()
    for c in clips:
        scores = cap.scores(decode(c["path"]), device="cpu")
        ref = recorded[c["id"]]["scores"]
        assert max(abs(scores[k] - ref[k]) for k in ref) < 1e-3, c["id"]
