"""Tests for overlapping 30 s audio-as-described-text pipeline and 60 s video sampling."""

from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from media_index.audio import (
    CAPTIONER_CANDIDATES,
    AsrResult,
    AudioPipelineOptions,
    DeterministicAudioFeatures,
    WordTimestamp,
    compute_deterministic_features,
    extract_audio_units,
    extract_video_segments,
    iter_audio_windows,
)


def _write_wav(path: Path, samples: np.ndarray, sample_rate: int = 16000) -> None:
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _sine(freq_hz: float, duration_sec: float, amp: float = 0.4, sr: int = 16000) -> np.ndarray:
    t = np.arange(round(duration_sec * sr), dtype=np.float32) / sr
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def test_overlapping_30s_windows_cover_full_duration() -> None:
    sr = 16000
    samples = np.zeros(int(65 * sr), dtype=np.float32)
    windows = iter_audio_windows(samples, sample_rate=sr, window_sec=30.0, hop_sec=25.0)
    bounds = [(start, end) for start, end, _ in windows]
    assert bounds == [(0.0, 30.0), (25.0, 55.0), (50.0, 65.0)]


def test_deterministic_pauses_loudness_swings_and_speaker_turns(tmp_path: Path) -> None:
    sr = 16000
    # 1.0s low-pitch burst (speaker A, quiet) -> 2.1s silence pause -> 1.0s high-pitch loud burst
    seg1 = _sine(260.0, 1.0, amp=0.06, sr=sr)
    gap = np.zeros(int(2.1 * sr), dtype=np.float32)
    seg2 = _sine(1500.0, 1.0, amp=0.65, sr=sr)
    audio = np.concatenate([seg1, gap, seg2])

    wav_path = tmp_path / "interview.wav"
    _write_wav(wav_path, audio, sample_rate=sr)

    units = extract_audio_units(wav_path)
    assert len(units) == 1
    feat = units[0].features
    assert len(feat.pauses_sec) == 1
    assert 1.9 <= feat.pauses_sec[0] <= 2.25
    assert feat.loudness_swing_db >= 12.0
    assert feat.swing_label == "large loudness swings"
    assert feat.estimated_speakers >= 2
    assert feat.speaker_turns >= 1
    assert "long pauses" in units[0].document.lower()
    assert "large loudness swings" in units[0].document.lower()


def test_word_timestamps_drive_exact_speaking_rate_pauses_and_separate_fields(
    tmp_path: Path,
) -> None:
    sr = 16000
    audio = _sine(440.0, 8.0, amp=0.25, sr=sr)
    wav_path = tmp_path / "meeting.wav"
    _write_wav(wav_path, audio, sample_rate=sr)

    class StubAsr:
        def transcribe(
            self, samples_16k: np.ndarray, sample_rate: int = 16000, *, device: str = "cpu"
        ) -> AsrResult:
            _ = (samples_16k, sample_rate)
            return AsrResult(
                text="deploy pipeline now wait confirmed",
                language="en",
                words=(
                    WordTimestamp("deploy", 0.2, 0.6, speaker="S1"),
                    WordTimestamp("pipeline", 0.65, 1.1, speaker="S1"),
                    WordTimestamp("now", 1.15, 1.5, speaker="S1"),
                    # 2.1 s pause before S2 answers
                    WordTimestamp("wait", 3.6, 4.0, speaker="S2"),
                    WordTimestamp("confirmed", 4.1, 4.7, speaker="S2"),
                ),
            )

    class StubCaptioner:
        def caption(
            self,
            samples_16k: np.ndarray,
            sample_rate: int,
            features: DeterministicAudioFeatures,
            *,
            device: str = "cpu",
        ) -> str:
            _ = (samples_16k, sample_rate, features)
            return "Woman, calm, slight Irish accent. Rain in the background."

    units = extract_audio_units(
        wav_path,
        options=AudioPipelineOptions(asr=StubAsr(), captioner=StubCaptioner()),
    )
    assert len(units) == 1
    u = units[0]
    assert u.transcript == "deploy pipeline now wait confirmed"
    assert u.caption == "Woman, calm, slight Irish accent. Rain in the background."
    assert u.features.pauses_sec == (2.1,)
    assert u.features.estimated_speakers == 2
    assert u.features.speaker_turns == 1
    assert u.features.speaking_rate_wpm is not None
    assert 90.0 <= u.features.speaking_rate_wpm <= 160.0
    assert "2 speakers" in u.document
    assert "2.1 s" in u.document
    assert "Rain in the background." in u.document
    assert "Transcript: deploy pipeline now wait confirmed" in u.document

    # Candidate registry is populated for model evaluation.
    names = {c.name for c in CAPTIONER_CANDIDATES}
    assert {"qwen3-omni-captioner", "moss-audio", "paraspeechcaps"} <= names


def test_pyav_decodes_and_resamples_a_wav_in_process(tmp_path: Path) -> None:
    from media_index.audio import _decode_audio_pyav

    path = tmp_path / "tone.wav"
    _write_wav(path, _sine(440.0, 1.0), sample_rate=16000)
    decoded = _decode_audio_pyav(path, 8000)
    assert decoded is not None, "PyAV (the dev group installs it) must decode, not defer to ffmpeg"
    assert decoded.dtype == np.float32
    assert abs(decoded.size - 8000) <= 64
    assert 0.25 < float(np.abs(decoded).max()) < 0.5


def test_real_ffmpeg_mp4_extracts_both_video_frames_and_soundtrack(tmp_path: Path) -> None:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg/ffprobe not available")

    mp4_path = tmp_path / "clip.mp4"
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=160x120:d=3",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=520:duration=3",
            "-c:v",
            "mpeg4",
            "-c:a",
            "aac",
            "-shortest",
            str(mp4_path),
        ],
        capture_output=True,
        check=False,
        timeout=30.0,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")

    segments = extract_video_segments(mp4_path, segment_sec=60.0, frames_per_segment=4)
    assert len(segments) == 1
    assert segments[0].start_sec == 0.0
    assert segments[0].end_sec >= 2.5
    assert len(segments[0].frame_images) == 4
    assert all(len(img) > 100 for img in segments[0].frame_images)

    audio_units = extract_audio_units(mp4_path)
    assert len(audio_units) == 1
    assert audio_units[0].features.duration_sec >= 2.5
    assert -25.0 < audio_units[0].features.rms_dbfs < -15.0
    assert 480.0 < audio_units[0].features.spectral_centroid_hz < 560.0
    assert audio_units[0].features.loudness_label == "moderate"

    # Sanity-check empty samples helper returns zeroed features safely.
    empty = compute_deterministic_features(np.zeros(0, dtype=np.float32))
    assert empty.loudness_label == "silent"
    assert empty.pauses_sec == ()


def test_whisper_adapter_loads_one_model_under_concurrent_first_use(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import threading
    import time
    from types import SimpleNamespace

    from media_index.audio import FasterWhisperAsrBackend

    built: list[object] = []

    class _SlowWhisper:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            time.sleep(0.05)
            built.append(self)

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=_SlowWhisper))
    asr = FasterWhisperAsrBackend("small")
    threads = [threading.Thread(target=asr._ensure_loaded) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(built) == 1


def test_gpu_unload_does_not_wait_on_cpu_model_locks() -> None:
    """A yield lease evicts from the event loop; a CPU load or score must not block it."""
    import threading

    from media_index.audio import FasterWhisperAsrBackend
    from media_index.audio_captioners import ParaSpeechClapCaptioner

    asr = FasterWhisperAsrBackend("small")
    cap = ParaSpeechClapCaptioner()
    asr._models["gpu"] = object()
    with asr._load_locks["cpu"], cap._locks["cpu"]:
        done = threading.Event()

        def unload() -> None:
            asr.unload_gpu()
            cap.unload_gpu()
            done.set()

        threading.Thread(target=unload, daemon=True).start()
        assert done.wait(2.0)
    assert not asr.gpu_resident


def test_cublas_preload_explains_a_missing_wheel(monkeypatch: pytest.MonkeyPatch) -> None:
    import ctypes
    import importlib.util
    import sys
    import types

    from media_index import audio

    def no_lib(*_a: object, **_k: object) -> None:
        raise OSError("not found")

    def no_namespace(name: str) -> None:
        raise ModuleNotFoundError(name)

    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    monkeypatch.setattr(ctypes, "CDLL", no_lib)
    monkeypatch.setattr(importlib.util, "find_spec", no_namespace)
    with pytest.raises(RuntimeError, match="nvidia-cublas-cu12"):
        audio._load_cuda12_cublas()
