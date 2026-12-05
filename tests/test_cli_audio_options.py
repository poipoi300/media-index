"""``--asr`` and ``--audio-captioner`` wiring of the #3 audio pipeline (CPU only)."""

from __future__ import annotations

from pathlib import Path

import pytest

from media_index.audio import FasterWhisperAsrBackend
from media_index.audio_captioners import ParaSpeechClapCaptioner
from media_index.cli import _build_runtime, _resolve_asr, _resolve_captioner, main


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("MEDIA_INDEX_ASR", "MEDIA_INDEX_AUDIO_CAPTIONER"):
        monkeypatch.delenv(var, raising=False)


def test_audio_models_are_off_by_default() -> None:
    assert _resolve_asr(None) is None
    assert _resolve_asr("none") is None
    assert _resolve_captioner(None) is None
    assert _resolve_captioner("deterministic") is None


def test_audio_models_run_on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    asr = _resolve_asr("small")
    assert isinstance(asr, FasterWhisperAsrBackend)
    assert (asr.model_size, asr.device, asr.compute_type) == ("small", "cpu", "int8")
    monkeypatch.setenv("MEDIA_INDEX_AUDIO_CAPTIONER", "paraspeechclap")
    cap = _resolve_captioner(None)
    assert isinstance(cap, ParaSpeechClapCaptioner) and cap.device == "cpu"
    with pytest.raises(ValueError, match="expected 'deterministic' or 'paraspeechclap'"):
        _resolve_captioner("moss")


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
