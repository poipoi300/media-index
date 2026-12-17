"""Exercise offline Qwen3-Omni enrichment with generated audio and a private worker."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import wave
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from media_index.audio import AsrResult, AudioPipelineOptions, DeterministicAudioFeatures
from media_index.backend import DOCUMENT_TEXT_INSTRUCTION, StubImageBackend
from media_index.cli import main
from media_index.gpu_manager import GpuResourceManager, NvidiaSmiVramProbe
from media_index.indexer import MediaIndexer
from media_index.protocol import DeviceUsed, PoolMode
from media_index.qwen3_omni import (
    QWEN3_OMNI_MIN_FREE_VRAM_MIB,
    Qwen3OmniCancelledError,
    Qwen3OmniCaptioner,
    Qwen3OmniError,
    Qwen3OmniTimeoutError,
    enrich_audio_store,
)
from media_index.sound_captioners import CompositeAudioCaptioner
from media_index.store import MediaIndexStore, VectorRow

VOICE = "A calm, soft-spoken woman."
TRANSCRIPT = "The test phrase ends with Language: fr."
SOUND = "A continuous electronic tone."
FAKE_WORKER = """
import argparse
import json
import os
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--reply-fd", type=int)
parser.add_argument("--model")
args, _ = parser.parse_known_args()
marker = Path(__file__).with_name("worker.json")
assert os.environ["HF_HUB_OFFLINE"] == "1"
assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
assert os.environ["VLLM_NO_USAGE_STATS"] == "1"
assert os.getpgrp() == os.getpid()

def reply(record):
    os.write(args.reply_fd, (json.dumps(record) + "\\n").encode())

marker.write_text(json.dumps({"pid": os.getpid()}))
print("Model logging on stdout " * 1000)
reply({"ok": True, "ready": True})
for line in sys.stdin:
    paths = json.loads(line)["audio_paths"]
    assert all(Path(p).read_bytes().startswith(b"\\x93NUMPY") for p in paths)
    marker.write_text(json.dumps({"pid": os.getpid(), "paths": paths}))
    MODE
"""


class _Probe:
    def __init__(self, free_mib: int = QWEN3_OMNI_MIN_FREE_VRAM_MIB) -> None:
        self.free_mib = free_mib

    def driver_vram_free_bytes(self) -> int:
        return self.free_mib * 1024 * 1024


class _VoiceCaptioner:
    pipeline_signature = "ParaSpeechClapCaptioner"

    def caption(
        self,
        samples_16k: np.ndarray,
        sample_rate: int,
        features: DeterministicAudioFeatures,
        *,
        device: DeviceUsed = "cpu",
    ) -> str:
        return VOICE


class _PriorSoundCaptioner(_VoiceCaptioner):
    pipeline_signature = "MossAudio4BCaptioner(fixture)"

    def caption(
        self,
        samples_16k: np.ndarray,
        sample_rate: int,
        features: DeterministicAudioFeatures,
        *,
        device: DeviceUsed = "cpu",
    ) -> str:
        return "An obsolete sound description."


class _Asr:
    def transcribe(
        self, samples_16k: np.ndarray, sample_rate: int = 16000, *, device: DeviceUsed = "cpu"
    ) -> AsrResult:
        return AsrResult(TRANSCRIPT, language="en")


class _Backend(StubImageBackend):
    worker_marker: Path | None = None

    def encode_texts(
        self,
        texts: Sequence[str],
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "cpu",
        instruction: str | None = None,
    ) -> np.ndarray:
        assert instruction == DOCUMENT_TEXT_INSTRUCTION
        if self.worker_marker is not None:
            _assert_worker_stopped(self.worker_marker)
        return super().encode_texts(texts, pool=pool, device=device, instruction=instruction)


def _assert_worker_stopped(marker: Path) -> None:
    worker = json.loads(marker.read_text())
    assert not Path(f"/proc/{worker['pid']}").exists()
    assert all(not Path(path).exists() for path in worker["paths"])


def _fake_captioner(
    tmp_path: Path,
    *,
    mode: str = f'reply({{"ok": True, "captions": [{SOUND!r}] * len(paths)}})',
    request_timeout_s: float = 3,
    probe: _Probe | None = None,
) -> tuple[Qwen3OmniCaptioner, Path]:
    model = tmp_path / "snapshot"
    model.mkdir()
    for name in (
        "config.json",
        "preprocessor_config.json",
        "tokenizer_config.json",
        "model.safetensors",
    ):
        (model / name).write_bytes(b"{}")
    worker = tmp_path / "worker.py"
    worker.write_text(FAKE_WORKER.replace("MODE", mode))
    return (
        Qwen3OmniCaptioner(
            python_executable=sys.executable,
            worker_script=worker,
            model_id=str(model),
            vram_probe=probe or _Probe(),
            request_timeout_s=request_timeout_s,
            startup_timeout_s=3,
            shutdown_grace_s=0.2,
            batch_size=1,
        ),
        tmp_path / "worker.json",
    )


def _tone(path: Path, *, rate: int = 16000, frames: int = 24000) -> None:
    t = np.arange(frames, dtype=np.float32) / rate
    pcm = (12000 * np.sin(2 * np.pi * 440 * t)).astype("<i2")
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes(pcm.tobytes())


def _index_audio(
    root: Path, store: MediaIndexStore, backend: _Backend, options: AudioPipelineOptions
) -> None:
    indexer = MediaIndexer(
        store=store,
        backend=backend,
        gpu=GpuResourceManager(
            peak_vram_mib=0,
            unload_callback=backend.unload_gpu,
            is_gpu_resident=lambda: False,
            supports_gpu=False,
        ),
        audio_options=options,
    )
    asyncio.run(indexer.index_folders([str(root)], device="cpu"))


@pytest.fixture
def indexed_tone(tmp_path: Path) -> Iterator[tuple[Path, MediaIndexStore, _Backend]]:
    root = tmp_path / "media"
    root.mkdir()
    path = root / "tone.wav"
    _tone(path)
    backend = _Backend()
    store = MediaIndexStore(tmp_path / "index.sqlite")
    try:
        _index_audio(
            root,
            store,
            backend,
            AudioPipelineOptions(
                asr=_Asr(),
                captioner=_VoiceCaptioner(),
                window_sec=1,
                hop_sec=0.75,
            ),
        )
        yield path, store, backend
    finally:
        store.close()


def test_cli_offline_enrichment_reuses_voice_transcript_and_windows(
    tmp_path: Path,
    indexed_tone: tuple[Path, MediaIndexStore, _Backend],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path, store, backend = indexed_tone
    space = backend.layout_space_id()
    other = _Backend(model_id="other")
    options = AudioPipelineOptions(
        asr=_Asr(),
        captioner=CompositeAudioCaptioner(_VoiceCaptioner(), _PriorSoundCaptioner()),
        window_sec=1,
        hop_sec=0.75,
    )
    _index_audio(path.parent, store, backend, options)
    _index_audio(path.parent, store, other, options)
    assert str(path) in store.get_vectors_for_space(other.layout_space_id())
    generation = store.vector_generation()

    before = store.get_file_units_with_vectors(str(path), space)
    assert len(before) == 2
    assert all(
        unit.caption == f"{VOICE} Audio description: An obsolete sound description."
        for unit in before
    )
    captioner, marker = _fake_captioner(
        tmp_path,
        mode=(
            "import numpy as np\n"
            f'    reply({{"ok": True, "captions": [{SOUND!r} + f" {{np.load(p).size}} samples." '
            "for p in paths]})"
        ),
    )
    backend.worker_marker = marker
    monkeypatch.setattr("media_index.qwen3_omni.Qwen3OmniCaptioner", lambda **_: captioner)
    monkeypatch.setattr("media_index.cli.create_backend", lambda *_, **__: backend)
    args = [
        "--db",
        str(tmp_path / "index.sqlite"),
        "enrich-audio",
        str(path.parent),
        "--backend",
        "stub",
    ]
    assert main(args) == 0
    output = json.loads(capsys.readouterr().out)
    assert (output["enriched"], output["windows_captioned"]) == (1, 2)

    after = store.get_file_units_with_vectors(str(path), space)
    for old, new, count in zip(before, after, (16000, 12000), strict=True):
        assert (new.unit_id, new.start_sec, new.end_sec) == (
            old.unit_id,
            old.start_sec,
            old.end_sec,
        )
        assert new.caption == f"{VOICE} Audio description: {SOUND} {count} samples."
        assert new.text == old.text.replace(old.caption, new.caption)
        assert new.transcript == TRANSCRIPT and new.features_json == old.features_json
        assert old.vector is not None and new.vector is not None
        assert not np.array_equal(old.vector, new.vector)
    assert {hit.unit_id for hit in store.fts_search_units("electronic")} == {
        unit.unit_id for unit in after
    }
    assert str(path) not in store.get_vectors_for_space(other.layout_space_id())
    assert store.vector_generation() > generation
    stamp = marker.stat().st_mtime_ns
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["enriched"] == 0
    assert stamp == marker.stat().st_mtime_ns
    _assert_worker_stopped(marker)


def test_default_index_does_not_start_qwen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "media"
    root.mkdir()
    path = root / "tone.wav"
    _tone(path)
    db = tmp_path / "index.sqlite"
    monkeypatch.setenv("MEDIA_INDEX_QWEN3_OMNI_PYTHON", str(tmp_path / "absent"))
    monkeypatch.delenv("MEDIA_INDEX_AUDIO_SOUND_CAPTIONER", raising=False)
    base = ["--db", str(db)]
    assert (
        main(
            [
                *base,
                "index",
                str(root),
                "--backend",
                "stub",
                "--cpu-only",
                "--asr",
                "none",
                "--audio-captioner",
                "deterministic",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert main([*base, "enrich-audio", str(root), "--backend", "stub"]) == 2
    assert "Python executable not found" in capsys.readouterr().err

    store = MediaIndexStore(db)
    try:
        units = store.get_file_units_with_vectors(str(path), StubImageBackend().layout_space_id())
        assert len(units) == 1 and "Qwen3Omni" not in units[0].caption
    finally:
        store.close()


def test_vram_denial_never_spawns_worker(tmp_path: Path) -> None:
    captioner, marker = _fake_captioner(tmp_path, probe=_Probe(QWEN3_OMNI_MIN_FREE_VRAM_MIB - 1))
    with pytest.raises(Qwen3OmniError, match=r"30\.0 GiB"):
        captioner.caption_batch([np.zeros(16000, dtype=np.float32)])
    assert not marker.exists()


def test_worker_failure_does_not_write_base_index(
    tmp_path: Path, indexed_tone: tuple[Path, MediaIndexStore, _Backend]
) -> None:
    path, store, backend = indexed_tone
    space = backend.layout_space_id()
    captioner, marker = _fake_captioner(tmp_path, mode='reply({"ok": False, "error": "failed"})')
    original = store.get_file_meta(str(path), space)
    with pytest.raises(Qwen3OmniError, match="caption error: failed"):
        enrich_audio_store(store, backend, captioner, roots=[str(path.parent)])
    assert store.get_file_meta(str(path), space) == original
    assert not store.fts_search_units("electronic")
    _assert_worker_stopped(marker)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires ffmpeg for a generated MP4")
def test_video_enrichment_preserves_visual_units_and_file_vector(tmp_path: Path) -> None:
    root = tmp_path / "media"
    root.mkdir()
    path = root / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=160x120:d=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=520:duration=2",
            "-c:v",
            "mpeg4",
            "-threads",
            "1",
            "-c:a",
            "aac",
            "-shortest",
            str(path),
        ],
        check=True,
        timeout=15,
    )
    db = tmp_path / "index.sqlite"
    assert (
        main(
            [
                "--db",
                str(db),
                "index",
                str(root),
                "--backend",
                "stub",
                "--cpu-only",
                "--asr",
                "none",
                "--audio-captioner",
                "deterministic",
                "--audio-sound-captioner",
                "none",
            ]
        )
        == 0
    )
    backend = _Backend()
    space = backend.layout_space_id()
    store = MediaIndexStore(db)
    try:
        (visual, audio) = store.get_file_units_with_vectors(str(path), space)
        assert visual.unit_id.endswith("#vseg=0")
        assert audio.unit_id.endswith("#vaudio=0") and audio.unit_index == 1
        before = store.get_vectors_for_space(space, paths=[str(path)])[str(path)]
        captioner, marker = _fake_captioner(tmp_path)
        backend.worker_marker = marker
        out = enrich_audio_store(store, backend, captioner, roots=[str(root)], embed_device="cpu")
        assert out["enriched"] == 1
        (updated_visual, updated_audio) = store.get_file_units_with_vectors(str(path), space)
        assert updated_visual.vector is not None and visual.vector is not None
        assert np.array_equal(visual.vector, updated_visual.vector)
        assert updated_visual.unit_id == visual.unit_id and updated_visual.text == visual.text
        assert updated_audio.unit_id == audio.unit_id and updated_audio.unit_index == 1
        assert SOUND in updated_audio.caption
        after = store.get_vectors_for_space(space, paths=[str(path)])[str(path)]
        assert np.array_equal(before, after)
    finally:
        store.close()


@pytest.mark.parametrize("cancel", [False, True])
def test_inflight_timeout_and_cancel_reap_worker(tmp_path: Path, cancel: bool) -> None:
    captioner, marker = _fake_captioner(
        tmp_path,
        mode='os.write(args.reply_fd, b"partial json"); time.sleep(30)',
        request_timeout_s=3 if cancel else 0.2,
    )

    def interrupt_request() -> None:
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            if marker.exists() and '"paths"' in marker.read_text():
                captioner.cancel()
                return
            time.sleep(0.01)

    if cancel:
        interrupter = threading.Thread(target=interrupt_request)
        interrupter.start()
    try:
        with pytest.raises(Qwen3OmniCancelledError if cancel else Qwen3OmniTimeoutError):
            captioner.caption_batch([np.zeros(16000, dtype=np.float32)])
        _assert_worker_stopped(marker)
    finally:
        if cancel:
            interrupter.join()
        captioner.unload_gpu()


def test_interrupt_during_worker_shutdown_reaps_process_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captioner = Qwen3OmniCaptioner()
    proc = Mock(pid=12345)
    kill_group = Mock()
    monkeypatch.setattr(captioner, "_proc", proc)
    monkeypatch.setattr(os, "waitid", Mock(side_effect=KeyboardInterrupt))
    monkeypatch.setattr(os, "killpg", kill_group)
    with pytest.raises(KeyboardInterrupt):
        captioner.unload_gpu()
    kill_group.assert_called_once_with(proc.pid, signal.SIGKILL)
    proc.wait.assert_called_once_with(timeout=5)


def test_update_after_caption_does_not_overwrite_index(
    tmp_path: Path, indexed_tone: tuple[Path, MediaIndexStore, _Backend]
) -> None:
    path, store, backend = indexed_tone
    space = backend.layout_space_id()
    captioner, marker = _fake_captioner(
        tmp_path,
        mode=f'Path({str(path)!r}).write_bytes(b"changed"); '
        f'reply({{"ok": True, "captions": [{SOUND!r}] * len(paths)}})',
    )
    original = store.get_file_meta(str(path), space)
    result = enrich_audio_store(store, backend, captioner, roots=[str(path.parent)])
    assert (result["enriched"], result["modified"]) == (0, 1)
    assert store.get_file_meta(str(path), space) == original
    _assert_worker_stopped(marker)


@pytest.mark.parametrize(
    ("rate", "frames", "window", "hop"), [(44100, 11026, 0.25, 0.125), (16000, 16800, 1.0, 1.0)]
)
def test_original_window_boundaries_include_the_short_tail(
    tmp_path: Path, rate: int, frames: int, window: float, hop: float
) -> None:
    root = tmp_path / "media"
    root.mkdir()
    path = root / "tone.wav"
    _tone(path, rate=rate, frames=frames)
    backend = _Backend()
    space = backend.layout_space_id()
    store = MediaIndexStore(tmp_path / "index.sqlite")
    try:
        _index_audio(
            root,
            store,
            backend,
            AudioPipelineOptions(
                captioner=_VoiceCaptioner(),
                sample_rate=rate,
                window_sec=window,
                hop_sec=hop,
            ),
        )
        before = store.get_file_units_with_vectors(str(path), space)
        assert len(before) == 2
        captioner, marker = _fake_captioner(tmp_path)
        result = enrich_audio_store(store, backend, captioner, roots=[str(root)])
        assert result["windows_captioned"] == 2
        after = store.get_file_units_with_vectors(str(path), space)
        for original, enriched in zip(before, after, strict=True):
            assert (original.start_sec, original.end_sec) == (enriched.start_sec, enriched.end_sec)
            assert enriched.caption == f"{VOICE} Audio description: {SOUND}"
        _assert_worker_stopped(marker)
    finally:
        store.close()


def test_refresh_in_a_different_layout_preserves_new_shared_voice_tags(
    tmp_path: Path,
    indexed_tone: tuple[Path, MediaIndexStore, _Backend],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, store, backend = indexed_tone
    captioner, marker = _fake_captioner(tmp_path)
    caption_batch = captioner.caption_batch
    latest_voice = "A new voice tag written by another layout."

    class NewCaptioner(_VoiceCaptioner):
        def caption(self, *_args: Any, **_kwargs: Any) -> str:
            return latest_voice

    def caption_after_other_layout_refresh(chunks: Sequence[np.ndarray]) -> list[str]:
        other_store = MediaIndexStore(store.db_path)
        try:
            _index_audio(
                path.parent,
                other_store,
                _Backend(model_id="other"),
                AudioPipelineOptions(
                    asr=_Asr(),
                    captioner=NewCaptioner(),
                    window_sec=1,
                    hop_sec=0.75,
                ),
            )
        finally:
            other_store.close()
        return caption_batch(chunks)

    monkeypatch.setattr(captioner, "caption_batch", caption_after_other_layout_refresh)
    result = enrich_audio_store(store, backend, captioner, roots=[str(path.parent)])
    assert (result["enriched"], result["modified"]) == (0, 1)
    units = store.get_file_units_with_vectors(str(path), backend.layout_space_id())
    assert [unit.caption for unit in units] == [latest_voice, latest_voice]
    _assert_worker_stopped(marker)


@pytest.mark.parametrize("hub_ref", [False, True])
def test_freshness_distinguishes_resolved_checkpoints(
    tmp_path: Path,
    indexed_tone: tuple[Path, MediaIndexStore, _Backend],
    monkeypatch: pytest.MonkeyPatch,
    hub_ref: bool,
) -> None:
    path, store, backend = indexed_tone
    _, marker = _fake_captioner(
        tmp_path,
        mode='reply({"ok": True, "captions": [Path(args.model).name] * len(paths)})',
    )
    hub = tmp_path / "hub"
    model_id = "test/captioner"
    model_cache = hub / "models--test--captioner"
    models = model_cache / "snapshots" if hub_ref else tmp_path
    first, second = models / "model one", models / "model_one"
    for model in (first, second):
        shutil.copytree(tmp_path / "snapshot", model)
    ref = model_cache / "refs" / "main"
    if hub_ref:
        monkeypatch.setenv("HF_HUB_CACHE", str(hub))
        ref.parent.mkdir(parents=True)

    for model in (first, second):
        if hub_ref:
            ref.write_text(model.name)
        captioner = Qwen3OmniCaptioner(
            python_executable=sys.executable,
            worker_script=tmp_path / "worker.py",
            model_id=model_id if hub_ref else str(model),
            vram_probe=_Probe(),
        )
        result = enrich_audio_store(store, backend, captioner, roots=[str(path.parent)])
        assert result["enriched"] == 1
        units = store.get_file_units_with_vectors(str(path), backend.layout_space_id())
        assert all(unit.caption == f"{VOICE} Audio description: {model.name}" for unit in units)
        _assert_worker_stopped(marker)


@pytest.mark.parametrize("binary", [False, True])
def test_vector_reader_detects_concurrent_enrichment_invalidation(
    tmp_path: Path,
    indexed_tone: tuple[Path, MediaIndexStore, _Backend],
    monkeypatch: pytest.MonkeyPatch,
    binary: bool,
) -> None:
    path, store, backend = indexed_tone
    other = _Backend(model_id="other")
    _index_audio(
        path.parent,
        store,
        other,
        AudioPipelineOptions(asr=_Asr(), captioner=_VoiceCaptioner(), window_sec=1, hop_sec=0.75),
    )
    indexer = MediaIndexer(
        store=store,
        backend=other,
        gpu=GpuResourceManager(
            peak_vram_mib=0,
            unload_callback=other.unload_gpu,
            is_gpu_resident=lambda: False,
            supports_gpu=False,
        ),
    )
    captioner, marker = _fake_captioner(tmp_path)
    load_vectors = store.load_vectors
    generation = store.vector_generation()

    def load_then_enrich(**kwargs: Any) -> list[VectorRow]:
        rows = load_vectors(**kwargs)
        monkeypatch.setattr(store, "load_vectors", load_vectors)
        writer = MediaIndexStore(store.db_path)
        try:
            result = enrich_audio_store(writer, backend, captioner, roots=[str(path.parent)])
            assert result["enriched"] == 1
        finally:
            writer.close()
        return rows

    def fetch(since: float | None = None) -> dict[str, Any]:
        if binary:
            return indexer.vectors_binary(since=since).payload
        return indexer.vectors(since=since)

    monkeypatch.setattr(store, "load_vectors", load_then_enrich)
    before = fetch()
    field = "items" if binary else "vectors"
    assert len(before[field]) == 1
    assert before["generation"] == generation
    delta = fetch(since=before["cursor"])
    assert not delta[field] and delta["generation"] > before["generation"]
    _assert_worker_stopped(marker)


@pytest.mark.skipif(
    os.environ.get("MEDIA_INDEX_QWEN3_OMNI_GPU_TESTS") != "1",
    reason="requires a reserved RTX 5090, local checkpoint and isolated vLLM environment",
)
def test_live_rtx_5090_offline_qwen3_omni_enrichment(
    indexed_tone: tuple[Path, MediaIndexStore, _Backend],
) -> None:
    path, store, backend = indexed_tone
    probe = NvidiaSmiVramProbe()
    before = probe.driver_vram_free_bytes()
    assert before is not None and before >= QWEN3_OMNI_MIN_FREE_VRAM_MIB * 1024 * 1024
    captioner = Qwen3OmniCaptioner(batch_size=1)
    assert captioner.preflight().is_dir()
    result: dict[str, Any] = enrich_audio_store(
        store,
        backend,
        captioner,
        roots=[str(path.parent)],
        max_files=1,
    )
    units = store.get_file_units_with_vectors(str(path), backend.layout_space_id())
    after = probe.driver_vram_free_bytes()
    print(
        json.dumps(
            {
                "run": "media-index-39-rtx5090",
                "free_bytes_before": before,
                "free_bytes_after": after,
                "result": result,
                "caption_lengths": [len(unit.caption) for unit in units],
            }
        )
    )
    assert result["enriched"] == 1 and result["windows_captioned"] == len(units) == 2
    assert all(unit.caption.startswith(VOICE + " Audio description: ") for unit in units)
    assert after is not None and after >= before - 512 * 1024 * 1024
