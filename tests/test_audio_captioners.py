"""ParaSpeechCLAP caption rendering and the captioner contract (no model download)."""

from __future__ import annotations

import numpy as np
import pytest

from media_index.audio import compute_deterministic_features
from media_index.audio_captioners import (
    CLAP_INTRINSIC,
    ParaSpeechClapCaptioner,
    best_label,
    clap_prompts,
    render_clap_caption,
)


def _scores(**top: float) -> dict[str, float]:
    scores = dict.fromkeys(clap_prompts(), 0.0)
    scores.update(top)
    return scores


def test_prompts_cover_gender_emotion_and_styles_once() -> None:
    keys = list(clap_prompts())
    assert len(keys) == len(set(keys)) == 2 + 8 + len(CLAP_INTRINSIC)


def test_caption_names_the_best_gender_emotion_and_three_styles() -> None:
    scores = _scores(
        **{
            "gender:male": 0.3,
            "emotion:sad": 0.4,
            "style:husky": 0.9,
            "style:deep": 0.8,
            "style:soft": 0.7,
        }
    )
    assert render_clap_caption(scores) == "A male voice in a saddened style; husky, deep, soft."


def test_best_label_restricts_to_a_dataset_label_set() -> None:
    scores = _scores(**{"emotion:calm": 0.9, "emotion:neutral": 0.5})
    assert best_label(scores, "emotion:") == "calm"
    assert best_label(scores, "emotion:", ("neutral", "sad")) == "neutral"


def test_captioner_validates_rate_and_skips_tiny_windows() -> None:
    cap = ParaSpeechClapCaptioner()
    wav = np.zeros(800, dtype=np.float32)
    feats = compute_deterministic_features(wav, 16000)
    assert cap.caption(wav, 16000, feats) == ""
    with pytest.raises(ValueError, match="16000 Hz"):
        cap.caption(np.zeros(16000, dtype=np.float32), 8000, feats)


def test_unload_flushes_cuda_cache_after_a_failed_gpu_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    from types import SimpleNamespace

    flushed: list[bool] = []
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: flushed.append(True)))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    cap = ParaSpeechClapCaptioner()

    def failing_load(device: str) -> None:
        raise RuntimeError("CUDA out of memory while moving weights")

    monkeypatch.setattr(cap, "_load", failing_load)
    with pytest.raises(RuntimeError):
        cap.scores(np.zeros(16000, dtype=np.float32), device="gpu")
    assert not cap.gpu_resident
    cap.unload_gpu()
    assert flushed == [True]


def test_unload_flushes_only_once_per_gpu_load(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    from types import SimpleNamespace

    flushed: list[bool] = []
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: flushed.append(True)))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    cap = ParaSpeechClapCaptioner()
    cap._gpu_attempted = True
    cap.unload_gpu()
    cap.unload_gpu()
    assert flushed == [True]
