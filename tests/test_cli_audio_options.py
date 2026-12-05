"""``--asr``, ``--audio-captioner`` and ``--audio-device`` wiring of the #3 audio pipeline."""

from __future__ import annotations

from pathlib import Path

import pytest

from media_index.audio import FasterWhisperAsrBackend
from media_index.audio_captioners import ParaSpeechClapCaptioner
from media_index.cli import (
    _build_runtime,
    _resolve_asr,
    _resolve_audio_device,
    _resolve_captioner,
    main,
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("MEDIA_INDEX_ASR", "MEDIA_INDEX_AUDIO_CAPTIONER", "MEDIA_INDEX_AUDIO_DEVICE"):
        monkeypatch.delenv(var, raising=False)


def test_audio_models_are_off_by_default() -> None:
    device = _resolve_audio_device(None, allow_gpu=True)
    assert device == "cpu"
    assert _resolve_asr(None, device) is None
    assert _resolve_asr("none", device) is None
    assert _resolve_captioner(None, device) is None
    assert _resolve_captioner("deterministic", device) is None


def test_asr_model_and_precision_follow_the_device() -> None:
    cpu = _resolve_asr("small", "cpu")
    assert isinstance(cpu, FasterWhisperAsrBackend)
    assert (cpu.model_size, cpu.device, cpu.compute_type) == ("small", "cpu", "int8")
    gpu = _resolve_asr("large-v3", "cuda")
    assert isinstance(gpu, FasterWhisperAsrBackend)
    assert (gpu.model_size, gpu.device, gpu.compute_type) == ("large-v3", "cuda", "float16")


def test_captioner_selection_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEDIA_INDEX_AUDIO_CAPTIONER", "paraspeechclap")
    monkeypatch.setenv("MEDIA_INDEX_AUDIO_DEVICE", "cuda")
    cap = _resolve_captioner(None, _resolve_audio_device(None, allow_gpu=True))
    assert isinstance(cap, ParaSpeechClapCaptioner) and cap.device == "cuda"
    with pytest.raises(ValueError, match="expected 'deterministic' or 'paraspeechclap'"):
        _resolve_captioner("moss", "cpu")


def test_audio_device_conflicts() -> None:
    with pytest.raises(ValueError, match="cpu-only"):
        _resolve_audio_device("cuda", allow_gpu=False)
    with pytest.raises(ValueError, match="expected 'cpu' or 'cuda'"):
        _resolve_audio_device("tpu", allow_gpu=True)


def test_runtime_passes_audio_models_to_the_indexer(tmp_path: Path) -> None:
    asr = FasterWhisperAsrBackend("small")
    cap = ParaSpeechClapCaptioner()
    store, indexer = _build_runtime(
        tmp_path / "index.db", backend_kind="stub", asr=asr, captioner=cap
    )
    try:
        assert indexer.audio_options.asr is asr
        assert indexer.audio_options.captioner is cap
    finally:
        store.close()


def test_cli_rejects_cuda_audio_with_cpu_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["--db", str(tmp_path / "i.db"), "index", str(tmp_path), "--backend", "stub"]
    with pytest.raises(SystemExit):
        main([*argv, "--cpu-only", "--asr", "small", "--audio-device", "cuda"])
    assert "cpu-only" in capsys.readouterr().err
