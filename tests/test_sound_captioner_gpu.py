"""Live GPU check: vendored MOSS-Audio-4B + ParaSpeechCLAP offline on cached public clips.

Opt-in (``MEDIA_INDEX_GPU_TESTS=1``); runs strictly offline (``HF_HUB_OFFLINE=1`` and
``local_files_only=True``) against cached weights and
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
RECORDED_CLAP = RUNS / "captions-paraspeechclap.jsonl"
if not RECORDED_CLAP.exists():
    pytest.skip(
        f"recorded ParaSpeechCLAP captions missing: {RECORDED_CLAP}", allow_module_level=True
    )

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
from audio_bakeoff import decode, load_dataset  # type: ignore[import-not-found]  # noqa: E402

from media_index.audio import AudioPipelineOptions, process_audio_samples  # noqa: E402
from media_index.audio_captioners import ParaSpeechClapCaptioner  # noqa: E402
from media_index.sound_captioners import (  # noqa: E402
    CompositeAudioCaptioner,
    MossAudio4BCaptioner,
)


def test_live_composite_window_carries_voice_tags_and_moss_sound_description(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    recorded_clap = {r["id"]: r for r in map(json.loads, RECORDED_CLAP.read_text().splitlines())}
    data = load_dataset()
    clotho_clip = next(c for c in data["clotho"] if c["id"] in recorded_clap)
    speech_clip = next(c for c in data["attributes"] if c["id"] in recorded_clap)

    clap = ParaSpeechClapCaptioner()
    moss = MossAudio4BCaptioner(local_files_only=True)
    composite = CompositeAudioCaptioner(clap, moss)
    try:
        for clip in (clotho_clip, speech_clip):
            wav = decode(clip["path"])
            units = process_audio_samples(
                wav,
                sample_rate=16000,
                options=AudioPipelineOptions(captioner=composite),
                device="gpu",
            )
            assert len(units) >= 1
            doc = units[0].document
            cap = units[0].caption
            expected_voice = recorded_clap[clip["id"]]["caption"]
            assert expected_voice in cap
            assert expected_voice in doc
            assert "Audio description:" in cap
            assert "Audio description:" in doc
            sound_part = cap.split("Audio description:", 1)[1].strip()
            assert len(sound_part) >= 20
            assert sound_part in doc
            assert doc.index(expected_voice) < doc.index("Audio description:")
        assert clap.gpu_resident and moss.gpu_resident
    finally:
        composite.unload_gpu()
    assert not clap.gpu_resident and not moss.gpu_resident
