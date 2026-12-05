"""``--asr`` / ``MEDIA_INDEX_ASR`` wiring of the #3 transcript stage."""

from __future__ import annotations

from pathlib import Path

import pytest

from media_index.audio import FasterWhisperAsrBackend
from media_index.cli import _build_runtime, _resolve_asr, main


def test_asr_is_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MEDIA_INDEX_ASR", raising=False)
    assert _resolve_asr(None, None, allow_gpu=True) is None
    assert _resolve_asr("none", None, allow_gpu=True) is None


def test_asr_flag_selects_model_device_and_precision(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MEDIA_INDEX_ASR_DEVICE", raising=False)
    cpu = _resolve_asr("small", None, allow_gpu=True)
    assert isinstance(cpu, FasterWhisperAsrBackend)
    assert (cpu.model_size, cpu.device, cpu.compute_type) == ("small", "cpu", "int8")
    gpu = _resolve_asr("large-v3", "cuda", allow_gpu=True)
    assert isinstance(gpu, FasterWhisperAsrBackend)
    assert (gpu.model_size, gpu.device, gpu.compute_type) == ("large-v3", "cuda", "float16")


def test_asr_env_and_conflicts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEDIA_INDEX_ASR", "large-v3")
    monkeypatch.setenv("MEDIA_INDEX_ASR_DEVICE", "cuda")
    asr = _resolve_asr(None, None, allow_gpu=True)
    assert isinstance(asr, FasterWhisperAsrBackend) and asr.device == "cuda"
    with pytest.raises(ValueError, match="cpu-only"):
        _resolve_asr(None, None, allow_gpu=False)
    with pytest.raises(ValueError, match="expected 'cpu' or 'cuda'"):
        _resolve_asr("small", "tpu", allow_gpu=True)


def test_runtime_passes_asr_to_the_indexer(tmp_path: Path) -> None:
    asr = FasterWhisperAsrBackend("small")
    store, indexer = _build_runtime(tmp_path / "index.db", backend_kind="stub", asr=asr)
    try:
        assert indexer.audio_options.asr is asr
    finally:
        store.close()


def test_cli_rejects_cuda_asr_with_cpu_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("MEDIA_INDEX_ASR", raising=False)
    argv = ["--db", str(tmp_path / "i.db"), "index", str(tmp_path), "--backend", "stub"]
    with pytest.raises(SystemExit):
        main([*argv, "--cpu-only", "--asr", "small", "--asr-device", "cuda"])
    assert "cpu-only" in capsys.readouterr().err
