"""``--asr`` and ``--audio-captioner`` wiring of the #3 audio pipeline."""

from __future__ import annotations

from pathlib import Path

import pytest

from media_index import cli
from media_index.audio import FasterWhisperAsrBackend
from media_index.audio_captioners import ParaSpeechClapCaptioner
from media_index.backend import StubImageBackend
from media_index.cli import _build_runtime, _resolve_asr, _resolve_captioner, main


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("MEDIA_INDEX_ASR", "MEDIA_INDEX_AUDIO_CAPTIONER"):
        monkeypatch.delenv(var, raising=False)


def test_audio_defaults_are_the_bakeoff_picks_when_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli, "_faster_whisper_available", lambda: True)
    monkeypatch.setattr(cli, "transformers_available", lambda: True)
    asr = _resolve_asr(None)
    assert isinstance(asr, FasterWhisperAsrBackend) and asr.model_size == "small"
    assert isinstance(_resolve_captioner(None), ParaSpeechClapCaptioner)
    assert _resolve_asr("none") is None
    assert _resolve_captioner("deterministic") is None


def test_audio_defaults_fall_back_without_the_audio_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli, "_faster_whisper_available", lambda: False)
    monkeypatch.setattr(cli, "transformers_available", lambda: False)
    assert _resolve_asr(None) is None
    assert _resolve_captioner(None) is None


def test_audio_model_options(monkeypatch: pytest.MonkeyPatch) -> None:
    asr = _resolve_asr("large-v3")
    assert isinstance(asr, FasterWhisperAsrBackend)
    assert (asr.model_size, asr.cpu_compute_type, asr.gpu_compute_type) == (
        "large-v3",
        "int8",
        "float16",
    )
    monkeypatch.setenv("MEDIA_INDEX_AUDIO_CAPTIONER", "paraspeechclap")
    assert isinstance(_resolve_captioner(None), ParaSpeechClapCaptioner)
    with pytest.raises(ValueError, match="expected 'deterministic' or 'paraspeechclap'"):
        _resolve_captioner("moss")


def test_gpu_budget_and_eviction_cover_the_audio_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = StubImageBackend(dim=16, peak_vram_mib=1000, simulate_gpu=True)
    monkeypatch.setattr(cli, "create_backend", lambda *a, **k: backend)
    asr = FasterWhisperAsrBackend("small")
    cap = ParaSpeechClapCaptioner()
    asr._models["gpu"] = object()
    store, indexer = _build_runtime(tmp_path / "index.db", asr=asr, captioner=cap)
    try:
        gpu = indexer.gpu
        assert gpu._peak_vram_mib == 1000 + asr.peak_vram_mib + cap.peak_vram_mib
        assert gpu._is_gpu_resident is not None and gpu._is_gpu_resident()
        assert gpu._unload_callback is not None
        gpu._unload_callback()
        assert not asr.gpu_resident and not gpu._is_gpu_resident()
    finally:
        store.close()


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


def test_cli_rejects_unknown_captioner(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["--db", str(tmp_path / "i.db"), "index", str(tmp_path), "--backend", "stub"]
    with pytest.raises(SystemExit):
        main([*argv, "--audio-captioner", "moss"])
    assert "invalid choice" in capsys.readouterr().err
