"""Offline tests for the #16 additive sound-description pass, composite captioning, and CLI."""

from __future__ import annotations

import asyncio
import sys
import threading
import time
import wave
import weakref
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Literal

import numpy as np
import pytest

from media_index import cli
from media_index.audio import (
    AsrResult,
    AudioPipelineOptions,
    DeterministicAudioFeatures,
    FasterWhisperAsrBackend,
    WordTimestamp,
    audio_pipeline_signature,
    compute_deterministic_features,
    extract_audio_units,
    process_audio_samples,
)
from media_index.audio_captioners import ParaSpeechClapCaptioner
from media_index.backend import StubImageBackend
from media_index.cli import (
    _build_runtime,
    _compose_audio_captioner,
    _resolve_sound_captioner,
    main,
)
from media_index.gpu_manager import GpuResourceManager
from media_index.indexer import MediaIndexer
from media_index.sound_captioners import (
    CompositeAudioCaptioner,
    MossAudio4BCaptioner,
    combine_voice_and_sound_caption,
    iter_gpu_audio_models,
)
from media_index.store import MediaIndexStore


@pytest.fixture(autouse=True)
def _clean_audio_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "MEDIA_INDEX_ASR",
        "MEDIA_INDEX_AUDIO_CAPTIONER",
        "MEDIA_INDEX_AUDIO_SOUND_CAPTIONER",
    ):
        monkeypatch.delenv(var, raising=False)


def _write_wav(path: Path, samples: np.ndarray, sample_rate: int = 16000) -> None:
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _sine(freq_hz: float, duration_sec: float, amp: float = 0.3, sr: int = 16000) -> np.ndarray:
    t = np.arange(round(duration_sec * sr), dtype=np.float32) / sr
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


class _StubVoiceCaptioner:
    def caption(
        self,
        samples_16k: np.ndarray,
        sample_rate: int,
        features: DeterministicAudioFeatures,
        *,
        device: str = "cpu",
    ) -> str:
        _ = (samples_16k, sample_rate, features, device)
        return "A female voice in a calm style; silky, soft, flowing."


class _StubSoundCaptioner:
    def caption(
        self,
        samples_16k: np.ndarray,
        sample_rate: int,
        features: DeterministicAudioFeatures,
        *,
        device: str = "cpu",
    ) -> str:
        _ = (samples_16k, sample_rate, features, device)
        return "Steady rain falls outside while an acoustic guitar plays softly in the background."


class _StubGpuLeaf:
    def __init__(
        self,
        name: str,
        *,
        peak_vram_mib: int,
        gpu_resident: bool = False,
        cpu_resident: bool = False,
    ) -> None:
        self.name = name
        self.peak_vram_mib = peak_vram_mib
        self.gpu_resident = gpu_resident
        self.cpu_resident = cpu_resident
        self.unload_calls = 0

    @property
    def pipeline_signature(self) -> str:
        return f"StubGpuLeaf({self.name})"

    def unload_gpu(self) -> None:
        self.unload_calls += 1
        self.gpu_resident = False

    def caption(
        self,
        samples_16k: np.ndarray,
        sample_rate: int,
        features: DeterministicAudioFeatures,
        *,
        device: str = "cpu",
    ) -> str:
        _ = (samples_16k, sample_rate, features, device)
        return f"caption from {self.name}"


def test_combine_voice_and_sound_caption_formatting_and_ordering() -> None:
    voice = "A female voice in a calm style; silky, soft, flowing."
    sound = "Heavy rain\n\nfalls outside   with distant thunder."
    combined = combine_voice_and_sound_caption(voice, sound)
    assert combined == (
        "A female voice in a calm style; silky, soft, flowing. "
        "Audio description: Heavy rain falls outside with distant thunder."
    )
    assert combine_voice_and_sound_caption("A male voice in an angry style", "Dog barking.") == (
        "A male voice in an angry style. Audio description: Dog barking."
    )
    assert combine_voice_and_sound_caption(voice, "   \n ") == voice
    assert combine_voice_and_sound_caption("  ", "Cricket chirping.") == (
        "Audio description: Cricket chirping."
    )
    assert combine_voice_and_sound_caption("", "") == ""


def test_window_document_carries_both_voice_tags_and_sound_description(tmp_path: Path) -> None:
    wav_path = tmp_path / "rain_voice.wav"
    _write_wav(wav_path, _sine(440.0, 4.0), sample_rate=16000)

    composite = CompositeAudioCaptioner(_StubVoiceCaptioner(), _StubSoundCaptioner())
    units = extract_audio_units(wav_path, options=AudioPipelineOptions(captioner=composite))
    assert len(units) == 1
    unit = units[0]
    assert "A female voice in a calm style; silky, soft, flowing." in unit.caption
    assert "Audio description: Steady rain falls outside while an acoustic guitar" in unit.caption
    assert unit.caption.index("A female voice") < unit.caption.index("Audio description:")
    assert "A female voice in a calm style; silky, soft, flowing." in unit.document
    assert "Audio description: Steady rain falls outside while an acoustic guitar" in unit.document


def test_composite_forwards_device_to_both_child_captioners() -> None:
    seen: list[tuple[str, str]] = []

    class _RecVoice:
        def caption(
            self,
            samples_16k: np.ndarray,
            sample_rate: int,
            features: DeterministicAudioFeatures,
            *,
            device: str = "cpu",
        ) -> str:
            _ = (samples_16k, sample_rate, features)
            seen.append(("voice", device))
            return "A male voice."

    class _RecSound:
        def caption(
            self,
            samples_16k: np.ndarray,
            sample_rate: int,
            features: DeterministicAudioFeatures,
            *,
            device: str = "cpu",
        ) -> str:
            _ = (samples_16k, sample_rate, features)
            seen.append(("sound", device))
            return "Distant thunder."

    wav = _sine(440.0, 1.0)
    feats = compute_deterministic_features(wav, 16000)
    comp = CompositeAudioCaptioner(_RecVoice(), _RecSound())
    out = comp.caption(wav, 16000, feats, device="gpu")
    assert out == "A male voice. Audio description: Distant thunder."
    assert seen == [("voice", "gpu"), ("sound", "gpu")]


def test_composite_passes_asr_derived_features_across_multiple_windows() -> None:
    """Multi-window audio must not bypass per-window ASR-derived features via caption_batch."""
    sr = 16000
    # Two full windows + a tiny 0.05 s tail (800 samples) with window=2.0, hop=2.0.
    samples = _sine(330.0, 4.05, sr=sr)
    seen_pauses: list[tuple[float, ...]] = []

    class _PauseAsr:
        def transcribe(
            self, samples_16k: np.ndarray, sample_rate: int = 16000, *, device: str = "cpu"
        ) -> AsrResult:
            _ = (sample_rate, device)
            if samples_16k.size < sr:
                return AsrResult(text="", language="en", words=())
            return AsrResult(
                text="hello world",
                language="en",
                words=(
                    WordTimestamp("hello", 0.1, 0.3),
                    WordTimestamp("world", 1.2, 1.5),
                ),
            )

    class _FeatureReadingVoice:
        def caption(
            self,
            samples_16k: np.ndarray,
            sample_rate: int,
            features: DeterministicAudioFeatures,
            *,
            device: str = "cpu",
        ) -> str:
            _ = (samples_16k, sample_rate, device)
            seen_pauses.append(features.pauses_sec)
            return f"Voice pause={features.pauses_sec}."

    class _OrderCheckingSound:
        def __init__(self) -> None:
            self.calls = 0

        def caption(
            self,
            samples_16k: np.ndarray,
            sample_rate: int,
            features: DeterministicAudioFeatures,
            *,
            device: str = "cpu",
        ) -> str:
            _ = (sample_rate, features, device)
            idx = self.calls
            self.calls += 1
            if samples_16k.size < sr // 10:
                return ""
            return f"Wind blowing in window {idx}."

    composite = CompositeAudioCaptioner(_FeatureReadingVoice(), _OrderCheckingSound())
    assert getattr(composite, "caption_batch", None) is None

    units = process_audio_samples(
        samples,
        sample_rate=sr,
        options=AudioPipelineOptions(
            window_sec=2.0,
            hop_sec=2.0,
            asr=_PauseAsr(),
            captioner=composite,
        ),
    )
    assert len(units) == 3
    assert seen_pauses == [(0.9,), (0.9,), ()]
    assert "Voice pause=(0.9,)." in units[0].document
    assert "Audio description: Wind blowing in window 0." in units[0].document
    assert "Audio description: Wind blowing in window 1." in units[1].document
    # Tiny tail gets no sound description without shifting earlier windows.
    assert "Audio description:" not in units[2].document


def test_moss_captioner_validates_rate_and_skips_tiny_windows_without_loading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cap = MossAudio4BCaptioner()
    loaded: list[str] = []
    monkeypatch.setattr(cap, "_load", lambda dev: loaded.append(dev))
    tiny = np.zeros(800, dtype=np.float32)
    feats = compute_deterministic_features(tiny, 16000)
    assert cap.caption(tiny, 16000, feats) == ""
    assert loaded == []
    with pytest.raises(ValueError, match="16000 Hz"):
        cap.caption(np.zeros(16000, dtype=np.float32), 8000, feats)
    assert loaded == []


def test_moss_captioner_missing_torch_raises_actionable_error_and_unload_is_safe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    cap = MossAudio4BCaptioner()
    wav = _sine(440.0, 1.0)
    feats = compute_deterministic_features(wav, 16000)
    with pytest.raises(RuntimeError, match=r"media-index\[gpu\]"):
        cap.caption(wav, 16000, feats, device="gpu")
    assert not cap.gpu_resident
    # Must not raise ModuleNotFoundError even though _gpu_attempted was set.
    cap.unload_gpu()
    cap.unload_gpu()


def test_moss_captioner_failed_gpu_load_flushes_and_unload_flushes_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flushed: list[bool] = []
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: flushed.append(True)))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    cap = MossAudio4BCaptioner()

    def failing_load(_device: str) -> Any:
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(cap, "_load", failing_load)
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        cap.warm("gpu")
    assert not cap.gpu_resident
    cap.unload_gpu()
    cap.unload_gpu()
    assert flushed == [True]


def test_moss_captioner_load_options_mel_dtype_and_oom_releases_model_before_empty_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_calls: list[dict[str, Any]] = []
    proc_calls: list[dict[str, Any]] = []
    moved_targets: list[str] = []
    empty_cache_events: list[bool] = []
    oom_model_ref: list[weakref.ref[Any]] = []
    fail_on_to = False

    class _FakeMelConfig:
        def __init__(self, *, mel_dtype: str) -> None:
            self.mel_dtype = mel_dtype

    class _FakeLoadedModel:
        def to(self, target: str) -> _FakeLoadedModel:
            moved_targets.append(target)
            if fail_on_to:
                raise RuntimeError("CUDA out of memory during .to(cuda)")
            return self

        def eval(self) -> _FakeLoadedModel:
            return self

    class _FakeModelCls:
        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> _FakeLoadedModel:
            model_calls.append({"model_id": model_id, **kwargs})
            inst = _FakeLoadedModel()
            if fail_on_to:
                oom_model_ref.append(weakref.ref(inst))
            return inst

    class _FakeProcCls:
        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> SimpleNamespace:
            proc_calls.append({"model_id": model_id, **kwargs})
            return SimpleNamespace(mel_config=kwargs.get("mel_config"))

    def _empty_cache() -> None:
        # The failed model must already be garbage-collected before empty_cache() runs.
        alive = bool(oom_model_ref and oom_model_ref[-1]() is not None)
        empty_cache_events.append(alive)

    fake_torch = SimpleNamespace(
        bfloat16="bf16",
        float32="fp32",
        cuda=SimpleNamespace(empty_cache=_empty_cache),
    )
    fake_vendor = ModuleType("media_index.vendor.moss_audio")
    fake_vendor.MelConfig = _FakeMelConfig  # type: ignore[attr-defined]
    fake_vendor.MossAudioModel = _FakeModelCls  # type: ignore[attr-defined]
    fake_vendor.MossAudioProcessor = _FakeProcCls  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "media_index.vendor.moss_audio", fake_vendor)

    # 1. CPU float32 passes trust_remote_code=False, local_files_only, and fp32 MelConfig.
    cap_cpu = MossAudio4BCaptioner(
        model_id="test/moss",
        local_files_only=True,
        cpu_dtype="float32",
    )
    cap_cpu.warm("cpu")
    assert cap_cpu.cpu_resident and not cap_cpu.gpu_resident
    assert model_calls[-1] == {
        "model_id": "test/moss",
        "dtype": "fp32",
        "local_files_only": True,
        "trust_remote_code": False,
    }
    assert moved_targets[-1] == "cpu"
    assert proc_calls[-1]["model_id"] == "test/moss"
    assert proc_calls[-1]["enable_time_marker"] is True
    assert proc_calls[-1]["local_files_only"] is True
    assert proc_calls[-1]["mel_config"].mel_dtype == "fp32"

    # 2. Default CPU load (cpu_dtype="bfloat16") uses bf16 for both model and MelConfig.
    cap_cpu_bf16 = MossAudio4BCaptioner(model_id="test/moss", local_files_only=True)
    cap_cpu_bf16.warm("cpu")
    assert cap_cpu_bf16.cpu_resident and not cap_cpu_bf16.gpu_resident
    assert model_calls[-1]["dtype"] == "bf16"
    assert moved_targets[-1] == "cpu"
    assert proc_calls[-1]["mel_config"].mel_dtype == "bf16"

    # 3. GPU always loads bf16 regardless of cpu_dtype.
    cap_cpu.warm("gpu")
    assert cap_cpu.gpu_resident
    assert model_calls[-1]["dtype"] == "bf16"
    assert moved_targets[-1] == "cuda"
    assert proc_calls[-1]["mel_config"].mel_dtype == "bf16"

    # 4. OOM inside model.to("cuda") clears traceback frames and collects model BEFORE empty_cache.
    fail_on_to = True
    cap_oom = MossAudio4BCaptioner(local_files_only=True)
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        cap_oom.warm("gpu")
    assert not cap_oom.gpu_resident
    assert empty_cache_events == [False]
    assert oom_model_ref and oom_model_ref[0]() is None


def test_moss_captioner_concurrent_first_use_loads_once_and_unload_ignores_cpu_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: list[object] = []

    def slow_load(_device: str) -> object:
        time.sleep(0.05)
        obj = object()
        built.append(obj)
        return obj

    cap = MossAudio4BCaptioner()
    monkeypatch.setattr(cap, "_load", slow_load)
    threads = [threading.Thread(target=cap.warm, args=("cpu",)) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(built) == 1
    assert cap.cpu_resident and not cap.gpu_resident

    with cap._locks["cpu"]:
        done = threading.Event()

        def do_unload() -> None:
            cap.unload_gpu()
            done.set()

        threading.Thread(target=do_unload, daemon=True).start()
        assert done.wait(2.0)


def test_moss_captioner_casts_audio_dtype_and_decodes_only_new_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeTensor:
        def __init__(self, vals: list[int], dtype: str = "bfloat16", ndim: int = 2) -> None:
            self.vals = vals
            self.dtype = dtype
            self.device = "cpu"
            self.shape: tuple[int, ...] = (1, len(vals)) if ndim == 2 else (len(vals),)

        def to(self, device: str | None = None, *, dtype: str | None = None) -> _FakeTensor:
            out = _FakeTensor(list(self.vals), dtype=dtype or self.dtype, ndim=len(self.shape))
            out.device = device or self.device
            return out

        def __eq__(self, other: object) -> list[bool]:  # type: ignore[override]
            return [v == other for v in self.vals]

        def __getitem__(self, item: tuple[int, slice]) -> _FakeTensor:
            _, sl = item
            return _FakeTensor(self.vals[sl], dtype=self.dtype, ndim=1)

    class _FakeBatch(dict[str, Any]):
        def to(self, device: str) -> _FakeBatch:
            return _FakeBatch({k: v.to(device) if hasattr(v, "to") else v for k, v in self.items()})

    class _FakeProcessor:
        audio_token_id = 151654

        def __call__(
            self, *, text: str, audios: list[np.ndarray], return_tensors: str
        ) -> _FakeBatch:
            assert text == cap.prompt
            assert len(audios) == 1 and audios[0].dtype == np.float32
            assert return_tensors == "pt"
            return _FakeBatch(
                {
                    "input_ids": _FakeTensor([10, 151654, 11], dtype="long"),
                    "audio_data": _FakeTensor([1, 2, 3], dtype="bfloat16"),
                }
            )

        def decode(self, ids: _FakeTensor, *, skip_special_tokens: bool) -> str:
            assert skip_special_tokens is True
            assert ids.vals == [99, 100]
            return "  Gentle rainfall and distant birdsong.  "

    captured_calls: list[dict[str, Any]] = []

    class _FakeModel:
        dtype = "float32"

        def generate(self, **kwargs: Any) -> _FakeTensor:
            captured_calls.append(kwargs)
            return _FakeTensor([10, 151654, 11, 99, 100], dtype="long")

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_a: object) -> None:
            return None

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=_NoGrad))
    cap = MossAudio4BCaptioner(max_new_tokens=128)
    cap._states["cpu"] = SimpleNamespace(model=_FakeModel(), processor=_FakeProcessor())  # type: ignore[assignment]
    cap._states["gpu"] = SimpleNamespace(model=_FakeModel(), processor=_FakeProcessor())  # type: ignore[assignment]

    wav = _sine(440.0, 1.0)
    feats = compute_deterministic_features(wav, 16000)
    targets: tuple[tuple[Literal["cpu", "gpu"], str], ...] = (("cpu", "cpu"), ("gpu", "cuda"))
    for dev, expected_target in targets:
        text, n_tok = cap.generate_caption(wav, device=dev)
        assert text == "Gentle rainfall and distant birdsong."
        assert n_tok == 2
        call = captured_calls[-1]
        assert call["input_ids"].device == expected_target
        assert call["audio_data"].device == expected_target
        assert call["audio_data"].dtype == "float32"
        assert call["audio_input_mask"] == [False, True, False]
        assert call["do_sample"] is False
        assert call["num_beams"] == 1
        assert call["max_new_tokens"] == 128
        assert call["use_cache"] is True

        # Also verify caption() forwards device through generate_caption().
        assert cap.caption(wav, 16000, feats, device=dev) == "Gentle rainfall and distant birdsong."
        assert captured_calls[-1]["input_ids"].device == expected_target
        assert captured_calls[-1]["audio_data"].device == expected_target


def test_pipeline_signature_backward_compat_and_validation() -> None:
    # Unchanged when sound pass is off.
    assert audio_pipeline_signature(AudioPipelineOptions()) == (
        "audio-v1;asr=none;captioner=DeterministicAcousticCaptioner;window=30.0/25.0;pause=0.4"
    )
    assert audio_pipeline_signature(AudioPipelineOptions(captioner=ParaSpeechClapCaptioner())) == (
        "audio-v1;asr=none;captioner=ParaSpeechClapCaptioner;window=30.0/25.0;pause=0.4"
    )

    moss_a = MossAudio4BCaptioner(max_new_tokens=256)
    moss_b = MossAudio4BCaptioner(max_new_tokens=512)
    moss_c = MossAudio4BCaptioner(max_new_tokens=256, prompt="Describe music only.")
    moss_dirty = MossAudio4BCaptioner(model_id="org/model;v1|beta rev")
    for candidate in (moss_a, moss_b, moss_c, moss_dirty):
        assert ";" not in candidate.pipeline_signature
        assert "|" not in candidate.pipeline_signature
        assert " " not in candidate.pipeline_signature
    assert moss_a.pipeline_signature != moss_b.pipeline_signature
    assert moss_a.pipeline_signature != moss_c.pipeline_signature
    assert "org/model_v1_beta_rev" in moss_dirty.pipeline_signature

    comp = CompositeAudioCaptioner(ParaSpeechClapCaptioner(), moss_a)
    sig = audio_pipeline_signature(AudioPipelineOptions(captioner=comp))
    assert "ParaSpeechClapCaptioner+MossAudio4BCaptioner" in sig
    assert sig != audio_pipeline_signature(
        AudioPipelineOptions(captioner=ParaSpeechClapCaptioner())
    )

    for bad_sig in ("bad;sig", "bad|sig"):

        class _BadSigCaptioner:
            pipeline_signature = bad_sig

            def caption(
                self,
                samples_16k: np.ndarray,
                sample_rate: int,
                features: DeterministicAudioFeatures,
                *,
                device: str = "cpu",
            ) -> str:
                _ = (samples_16k, sample_rate, features, device)
                return ""

        with pytest.raises(ValueError, match="must not contain"):
            audio_pipeline_signature(AudioPipelineOptions(captioner=_BadSigCaptioner()))


def test_end_to_end_indexer_persists_both_passes_searchable_via_fts_and_reindexes_on_toggle(
    tmp_path: Path,
) -> None:
    media_dir = tmp_path / "media"
    media_dir.mkdir()
    wav_path = media_dir / "garden.wav"
    _write_wav(wav_path, _sine(520.0, 3.0), sample_rate=16000)

    db_path = tmp_path / "index.db"
    backend = StubImageBackend(dim=32)

    def _make_indexer(captioner: Any) -> tuple[MediaIndexStore, MediaIndexer]:
        store = MediaIndexStore(db_path)
        gpu = GpuResourceManager(
            peak_vram_mib=0,
            unload_callback=lambda: None,
            is_gpu_resident=lambda: False,
            supports_gpu=False,
        )
        return store, MediaIndexer(
            store=store,
            backend=backend,
            gpu=gpu,
            audio_options=AudioPipelineOptions(captioner=captioner),
        )

    # 1. Index voice-only pass.
    store1, idx1 = _make_indexer(_StubVoiceCaptioner())
    try:
        res1 = asyncio.run(idx1.index_folders([str(media_dir)], device="cpu"))
        assert res1["indexed"] == 1
        # Unchanged repeat skips.
        res1_repeat = asyncio.run(idx1.index_folders([str(media_dir)], device="cpu"))
        assert res1_repeat["skipped"] == 1
        voice_key_audio = idx1._rate_pipeline_key("audio")
        voice_key_video = idx1._rate_pipeline_key("video")
        hits_voice = asyncio.run(idx1.search(query="silky", mode="fts"))
        assert hits_voice["hits"]
        hits_rain = asyncio.run(idx1.search(query="acoustic guitar", mode="fts"))
        assert not hits_rain["hits"]
    finally:
        store1.close()

    # 2. Enable additive sound pass -> signature changes -> re-indexes file with BOTH passes.
    composite = CompositeAudioCaptioner(_StubVoiceCaptioner(), _StubSoundCaptioner())
    store2, idx2 = _make_indexer(composite)
    try:
        assert idx2._rate_pipeline_key("audio") != voice_key_audio
        assert idx2._rate_pipeline_key("video") != voice_key_video
        res2 = asyncio.run(idx2.index_folders([str(media_dir)], device="cpu"))
        assert res2["indexed"] == 1
        hits_voice = asyncio.run(idx2.search(query="silky", mode="fts"))
        hits_sound = asyncio.run(idx2.search(query="acoustic guitar", mode="fts"))
        assert hits_voice["hits"] and hits_sound["hits"]
        assert hits_voice["hits"][0]["path"] == hits_sound["hits"][0]["path"]
        assert hits_voice["hits"][0]["time_range"] == hits_sound["hits"][0]["time_range"]
        row = store2._conn.execute(
            "SELECT text, caption FROM units WHERE path = ?",
            (hits_sound["hits"][0]["path"],),
        ).fetchone()
        assert row is not None
        assert "female voice" in row["text"].lower()
        assert "audio description: steady rain falls outside" in row["text"].lower()
        assert "female voice" in row["caption"].lower()
        assert "audio description: steady rain falls outside" in row["caption"].lower()
    finally:
        store2.close()

    # 3. Disable sound pass again -> re-indexes back to voice-only.
    store3, idx3 = _make_indexer(_StubVoiceCaptioner())
    try:
        res3 = asyncio.run(idx3.index_folders([str(media_dir)], device="cpu"))
        assert res3["indexed"] == 1
        hits_sound_after = asyncio.run(idx3.search(query="acoustic guitar", mode="fts"))
        assert not hits_sound_after["hits"]
    finally:
        store3.close()


def test_cli_sound_captioner_resolution_and_composition(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _resolve_sound_captioner(None) is None
    assert _resolve_sound_captioner("none") is None
    assert isinstance(_resolve_sound_captioner("moss-4b"), MossAudio4BCaptioner)

    monkeypatch.setenv("MEDIA_INDEX_AUDIO_SOUND_CAPTIONER", "moss-4b")
    assert isinstance(_resolve_sound_captioner(None), MossAudio4BCaptioner)
    # Explicit CLI 'none' overrides env var.
    assert _resolve_sound_captioner("none") is None

    with pytest.raises(ValueError, match="expected 'none' or 'moss-4b'"):
        _resolve_sound_captioner("qwen3-omni")

    argv = ["--db", str(tmp_path / "i.db"), "index", str(tmp_path), "--backend", "stub"]
    with pytest.raises(SystemExit):
        main([*argv, "--audio-sound-captioner", "qwen3-omni"])
    assert "invalid choice" in capsys.readouterr().err

    # Composition: voice=None (deterministic) + sound=moss-4b returns sound directly.
    moss = MossAudio4BCaptioner()
    clap = ParaSpeechClapCaptioner()
    assert _compose_audio_captioner(clap, None) is clap
    assert _compose_audio_captioner(None, moss) is moss
    composed = _compose_audio_captioner(clap, moss)
    assert isinstance(composed, CompositeAudioCaptioner)
    assert composed.voice_captioner is clap
    assert composed.sound_captioner is moss


def test_cli_main_wires_sound_captioner_for_index_and_daemon(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    empty_dir = tmp_path / "media"
    empty_dir.mkdir()
    captured: list[dict[str, Any]] = []

    def _fake_build_runtime(db_path: Any, **kwargs: Any) -> tuple[Any, Any]:
        captured.append({"db_path": db_path, **kwargs})

        class _FakeStore:
            def close(self) -> None:
                return None

        class _FakeIndexer:
            async def index_folders(self, *_a: Any, **_k: Any) -> dict[str, int]:
                return {"indexed": 0, "skipped": 0}

        return _FakeStore(), _FakeIndexer()

    async def _fake_run_daemon(_sock: Any, _store: Any, _indexer: Any) -> None:
        return None

    monkeypatch.setattr(cli, "_build_runtime", _fake_build_runtime)
    monkeypatch.setattr(cli, "_run_daemon", _fake_run_daemon)

    base = ["--db", str(tmp_path / "i.db"), "index", str(empty_dir), "--backend", "stub"]

    # 1. Explicit CLI flag passes MossAudio4BCaptioner to _build_runtime.
    assert main([*base, "--audio-sound-captioner", "moss-4b"]) == 0
    assert isinstance(captured[-1]["sound_captioner"], MossAudio4BCaptioner)

    # 2. Env var activates MossAudio4BCaptioner without CLI flag.
    monkeypatch.setenv("MEDIA_INDEX_AUDIO_SOUND_CAPTIONER", "moss-4b")
    assert main(base) == 0
    assert isinstance(captured[-1]["sound_captioner"], MossAudio4BCaptioner)

    # 3. CLI 'none' overrides env 'moss-4b'.
    assert main([*base, "--audio-sound-captioner", "none"]) == 0
    assert captured[-1]["sound_captioner"] is None

    # 4. CLI 'moss-4b' overrides env 'none'.
    monkeypatch.setenv("MEDIA_INDEX_AUDIO_SOUND_CAPTIONER", "none")
    assert main([*base, "--audio-sound-captioner", "moss-4b"]) == 0
    assert isinstance(captured[-1]["sound_captioner"], MossAudio4BCaptioner)

    # 5. Invalid env var is rejected through parser.error.
    monkeypatch.setenv("MEDIA_INDEX_AUDIO_SOUND_CAPTIONER", "qwen3-omni")
    with pytest.raises(SystemExit):
        main(base)
    assert "expected 'none' or 'moss-4b'" in capsys.readouterr().err

    # 6. Daemon subcommand wires --audio-sound-captioner moss-4b.
    monkeypatch.delenv("MEDIA_INDEX_AUDIO_SOUND_CAPTIONER", raising=False)
    daemon_argv = [
        "--db",
        str(tmp_path / "d.db"),
        "--socket",
        str(tmp_path / "d.sock"),
        "daemon",
        "--backend",
        "stub",
        "--audio-sound-captioner",
        "moss-4b",
    ]
    assert main(daemon_argv) == 0
    assert isinstance(captured[-1]["sound_captioner"], MossAudio4BCaptioner)


def test_partial_gpu_residency_vram_budget_cold_load_and_eviction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = StubImageBackend(dim=16, peak_vram_mib=1000, simulate_gpu=True)
    monkeypatch.setattr(cli, "create_backend", lambda *a, **k: backend)
    asr = FasterWhisperAsrBackend("small")
    voice_leaf = _StubGpuLeaf("voice", peak_vram_mib=3584, gpu_resident=True)
    sound_leaf = _StubGpuLeaf("sound", peak_vram_mib=12288, gpu_resident=False)

    # iter_gpu_audio_models expands leaves and deduplicates without returning composite itself.
    composite = CompositeAudioCaptioner(voice_leaf, sound_leaf)
    leaves = list(iter_gpu_audio_models(asr, composite, voice_leaf))
    assert leaves == [asr, voice_leaf, sound_leaf]
    # Direct CompositeAudioCaptioner VRAM/residency/unload properties reflect leaf state.
    assert composite.peak_vram_mib == 3584 + 12288
    assert composite.gpu_resident is True
    assert composite.cpu_resident is False
    voice_leaf.cpu_resident = True
    assert composite.cpu_resident is True
    voice_leaf.cpu_resident = False
    composite.unload_gpu()
    assert voice_leaf.unload_calls == 1 and sound_leaf.unload_calls == 1
    assert composite.gpu_resident is False
    voice_leaf.gpu_resident = True
    voice_leaf.unload_calls = 0
    sound_leaf.unload_calls = 0

    store, indexer = _build_runtime(
        tmp_path / "index.db",
        asr=asr,
        captioner=voice_leaf,
        sound_captioner=sound_leaf,
    )
    try:
        gpu = indexer.gpu
        assert gpu._peak_vram_mib == 1000 + asr.peak_vram_mib + 3584 + 12288
        assert gpu._is_gpu_resident is not None and gpu._is_gpu_resident()
        assert gpu._unloaded_vram_mib is not None
        # Voice is already resident, but unloaded backend + ASR + sound must still be budgeted.
        assert gpu._unloaded_vram_mib(True) == 1000 + asr.peak_vram_mib + 12288
        # Cold load seconds still charges ASR (1.5s) + sound (>6144 MiB -> 10.0s), not voice.
        cold_before = indexer._cold_load_seconds(["audio"], embed_device="gpu", audio_device="gpu")
        assert cold_before == pytest.approx(3.0 + 1.5 + 10.0)
        # CPU cold load charges >6144 MiB sound model at 15.0s and tracks cpu_resident leaves.
        cold_cpu_before = indexer._cold_load_seconds(
            ["audio"], embed_device="cpu", audio_device="cpu"
        )
        assert cold_cpu_before == pytest.approx(4.0 + 4.0 + 4.0 + 15.0)
        cpu_snap_before = indexer._residency_snapshot("cpu", kinds=["audio"], with_audio=True)
        sound_leaf.cpu_resident = True
        cpu_snap_after = indexer._residency_snapshot("cpu", kinds=["audio"], with_audio=True)
        assert indexer._did_cold_load(cpu_snap_before, cpu_snap_after)
        assert indexer._cold_load_seconds(
            ["audio"], embed_device="cpu", audio_device="cpu"
        ) == pytest.approx(4.0 + 4.0 + 4.0)
        # Residency snapshot detects when sound transitions from unloaded -> resident.
        snap_before = indexer._residency_snapshot("gpu", kinds=["audio"], with_audio=True)
        sound_leaf.gpu_resident = True
        snap_after = indexer._residency_snapshot("gpu", kinds=["audio"], with_audio=True)
        assert indexer._did_cold_load(snap_before, snap_after)
        assert gpu._unloaded_vram_mib(True) == 1000 + asr.peak_vram_mib
        # Eviction unloads every leaf GPU model.
        assert gpu._unload_callback is not None
        gpu._unload_callback()
        assert voice_leaf.unload_calls == 1 and sound_leaf.unload_calls == 1
        assert not voice_leaf.gpu_resident and not sound_leaf.gpu_resident
        assert not gpu._is_gpu_resident()
    finally:
        store.close()


def test_heavy_sound_captioner_increases_audio_and_video_cold_prior(tmp_path: Path) -> None:
    store_fast, idx_fast = _build_runtime(
        tmp_path / "fast.db",
        backend_kind="stub",
        captioner=ParaSpeechClapCaptioner(),
    )
    store_sound, idx_sound = _build_runtime(
        tmp_path / "sound.db",
        backend_kind="stub",
        captioner=ParaSpeechClapCaptioner(),
        sound_captioner=MossAudio4BCaptioner(),
    )
    try:
        for dev in ("gpu", "cpu"):
            fast_audio = idx_fast._cold_prior_seconds("audio", 1, 1_000_000, device=dev)
            sound_audio = idx_sound._cold_prior_seconds("audio", 1, 1_000_000, device=dev)
            assert sound_audio > fast_audio * 2.0
            fast_video = idx_fast._cold_prior_seconds("video", 1, 10_000_000, device=dev)
            sound_video = idx_sound._cold_prior_seconds("video", 1, 10_000_000, device=dev)
            assert sound_video > fast_video
    finally:
        store_fast.close()
        store_sound.close()


def test_deterministic_plus_moss_cli_runtime_works_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = StubImageBackend(dim=16, peak_vram_mib=1000, simulate_gpu=True)
    monkeypatch.setattr(cli, "create_backend", lambda *a, **k: backend)
    sound_stub = _StubGpuLeaf("moss-only", peak_vram_mib=12288, gpu_resident=False)
    store, indexer = _build_runtime(
        tmp_path / "det_moss.db",
        captioner=None,
        sound_captioner=sound_stub,
    )
    try:
        assert indexer.audio_options.captioner is sound_stub
        assert indexer.gpu._peak_vram_mib == 1000 + 12288
        sig = audio_pipeline_signature(indexer.audio_options)
        assert "StubGpuLeaf(moss-only)" in sig
        wav = tmp_path / "clip.wav"
        _write_wav(wav, _sine(440.0, 2.0), sample_rate=16000)
        units = extract_audio_units(wav, options=indexer.audio_options)
        assert len(units) == 1
        assert "caption from moss-only" in units[0].document
    finally:
        store.close()


def test_vendored_moss_audio_avoids_remote_code_and_uninitialized_meta_buffers() -> None:
    """Guard against upstream auto_map stdin hangs and transformers-5 meta-buffer NaNs."""
    import ast

    vendor_path = (
        Path(__file__).resolve().parents[1] / "src" / "media_index" / "vendor" / "moss_audio.py"
    )
    tree = ast.parse(vendor_path.read_text(encoding="utf-8"))

    imported_names: set[str] = set()
    used_names: set[str] = set()
    used_attrs: set[str] = set()
    sinusoids_attrs: set[str] = set()
    found_sinusoids = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported_names.add(node.module.split(".")[0])
            imported_names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.Name):
            used_names.add(node.id)
        elif isinstance(node, ast.Attribute):
            used_attrs.add(node.attr)
        elif isinstance(node, ast.ClassDef) and node.name == "SinusoidsPositionEmbedding":
            found_sinusoids = True
            for child in ast.walk(node):
                if isinstance(child, ast.Attribute):
                    sinusoids_attrs.add(child.attr)

    assert found_sinusoids, "SinusoidsPositionEmbedding class missing from vendor/moss_audio.py"
    assert "torchaudio" not in imported_names
    assert "AutoTokenizer" not in imported_names
    assert "AutoTokenizer" not in used_names
    assert "exec_module" not in used_attrs
    assert "register_buffer" not in sinusoids_attrs
    assert "Qwen2Tokenizer" in imported_names and "Qwen2Tokenizer" in used_names
