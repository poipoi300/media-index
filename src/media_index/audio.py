"""Audio-as-described-text pipeline (30 s windows, deterministic features, ASR, captioner)
and native 60 s video segment frame sampling."""

from __future__ import annotations

import ctypes
import gc
import importlib.util
import io
import itertools
import json
import math
import shutil
import struct
import subprocess
import threading
import wave
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from media_index.protocol import DeviceUsed

AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    {".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aac", ".wma"}
)
VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v"})

TARGET_SAMPLE_RATE = 16000
DEFAULT_WINDOW_SEC = 30.0
DEFAULT_HOP_SEC = 25.0
DEFAULT_VIDEO_SEGMENT_SEC = 60.0


@dataclass(frozen=True, slots=True)
class CaptionerCandidateSpec:
    """Metadata for candidate neural audio captioners evaluated on labelled recordings."""

    name: str
    model_id: str
    license: str
    estimated_vram_mib: int
    separate_pass_recommended: bool
    notes: str


CAPTIONER_CANDIDATES: tuple[CaptionerCandidateSpec, ...] = (
    CaptionerCandidateSpec(
        name="qwen3-omni-captioner",
        model_id="Qwen/Qwen3-Omni-30B-A3B-Captioner",
        license="Apache-2.0",
        estimated_vram_mib=20480,
        separate_pass_recommended=True,
        notes=(
            "Strong on emotion and intent; writes English only; does not reliably analyze fine "
            "timbre/pitch/intonation; run as optional separate slower pass under VRAM budget."
        ),
    ),
    CaptionerCandidateSpec(
        name="moss-audio",
        model_id="OpenMOSS-Team/MOSS-Audio",
        license="verify-before-adoption",
        estimated_vram_mib=12288,
        separate_pass_recommended=True,
        notes=(
            "Covers gender, age, accent, pitch, speed, voice texture, emotion, and tone; "
            "verify license and released weights before adopting."
        ),
    ),
    CaptionerCandidateSpec(
        name="paraspeechcaps",
        model_id="ParaSpeechCaps",
        license="research-verify",
        estimated_vram_mib=8192,
        separate_pass_recommended=False,
        notes=(
            "Free-text speaking-style captions including accent, pace, and pauses (English only)."
        ),
    ),
)


@dataclass(frozen=True, slots=True)
class WordTimestamp:
    """One ASR word with window-relative start/end seconds and optional speaker label."""

    word: str
    start_sec: float
    end_sec: float
    speaker: str | None = None


@dataclass(frozen=True, slots=True)
class AsrResult:
    """ASR output for one audio window."""

    text: str
    language: str | None = None
    words: tuple[WordTimestamp, ...] = ()


@dataclass(frozen=True, slots=True)
class DeterministicAudioFeatures:
    """Measured acoustic and timing features computed deterministically (never LLM-guessed)."""

    duration_sec: float
    speech_seconds: float
    speech_ratio: float
    pauses_sec: tuple[float, ...]
    speaking_rate_wpm: float | None
    rms_dbfs: float
    peak_dbfs: float
    loudness_swing_db: float
    loudness_label: str
    swing_label: str
    spectral_centroid_hz: float
    zero_crossing_rate: float
    estimated_speakers: int
    speaker_turns: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dictionary."""
        return {
            "duration_sec": round(self.duration_sec, 3),
            "speech_seconds": round(self.speech_seconds, 3),
            "speech_ratio": round(self.speech_ratio, 4),
            "pauses_sec": [round(p, 2) for p in self.pauses_sec],
            "speaking_rate_wpm": (
                round(self.speaking_rate_wpm, 1) if self.speaking_rate_wpm is not None else None
            ),
            "rms_dbfs": round(self.rms_dbfs, 2),
            "peak_dbfs": round(self.peak_dbfs, 2),
            "loudness_swing_db": round(self.loudness_swing_db, 2),
            "loudness_label": self.loudness_label,
            "swing_label": self.swing_label,
            "spectral_centroid_hz": round(self.spectral_centroid_hz, 1),
            "zero_crossing_rate": round(self.zero_crossing_rate, 4),
            "estimated_speakers": self.estimated_speakers,
            "speaker_turns": self.speaker_turns,
        }


@dataclass(frozen=True, slots=True)
class AudioWindowUnit:
    """One overlapping 30 s audio window with separate fields and merged descriptive document."""

    unit_index: int
    start_sec: float
    end_sec: float
    transcript: str
    language: str | None
    features: DeterministicAudioFeatures
    caption: str
    document: str


@dataclass(frozen=True, slots=True)
class VideoVisualSegment:
    """One native 60 s visual video segment with sampled frames."""

    unit_index: int
    start_sec: float
    end_sec: float
    frame_images: tuple[bytes, ...]
    pil_frames: tuple[Any, ...] = ()


class AsrBackend(Protocol):
    """Pluggable Whisper-class ASR backend with word timestamps and language detection.

    ``device`` is the device the indexer's GPU slot granted for this file.
    """

    def transcribe(
        self, samples_16k: np.ndarray, sample_rate: int = 16000, *, device: DeviceUsed = "cpu"
    ) -> AsrResult: ...


class AudioCaptioner(Protocol):
    """Pluggable audio captioner describing voice attributes, emotion, and non-speech sounds."""

    def caption(
        self,
        samples_16k: np.ndarray,
        sample_rate: int,
        features: DeterministicAudioFeatures,
        *,
        device: DeviceUsed = "cpu",
    ) -> str: ...


@runtime_checkable
class GpuAudioModel(Protocol):
    """An audio model that can hold GPU memory, so the GPU manager can budget and evict it."""

    @property
    def peak_vram_mib(self) -> int: ...

    @property
    def gpu_resident(self) -> bool: ...

    def unload_gpu(self) -> None: ...


class NullAsrBackend:
    """No-op ASR backend used when no Whisper runtime is installed or configured."""

    def transcribe(
        self, samples_16k: np.ndarray, sample_rate: int = 16000, *, device: DeviceUsed = "cpu"
    ) -> AsrResult:
        _ = (samples_16k, sample_rate, device)
        return AsrResult(text="", language=None, words=())


# The media-index#3 pick: lower WER than large-v3 on LibriSpeech test-clean.
DEFAULT_ASR_MODEL = "small"

# Peak process memory (nvidia-smi every 50 ms, CUDA context included) of faster-whisper fp16
# over the #3 LibriSpeech run on the RTX 5090: small peaked at 1312 MiB, about 620 MiB of it
# the CUDA context the daemon already pays for with torch; the budget adds ~15%. Other sizes
# are unmeasured and get a conservative budget.
WHISPER_PEAK_VRAM_MIB = {"small": 1536}
_DEFAULT_WHISPER_PEAK_VRAM_MIB = 6144


def _load_cuda12_cublas() -> None:
    """ctranslate2 4.x loads CUDA 12 cuBLAS by soname, which CUDA 13 torch builds do not ship.

    Load it process-wide from the system or from the ``nvidia-cublas-cu12`` wheel (the
    ``audio`` extra) before the first CUDA model. cuDNN 9 is the one torch already loaded.
    """
    import torch  # type: ignore[import-not-found]  # noqa: F401  (loads cuDNN 9)

    names = ("libcublasLt.so.12", "libcublas.so.12")
    try:
        for name in names:
            ctypes.CDLL(name, mode=ctypes.RTLD_GLOBAL)
        return
    except OSError:
        pass
    try:
        spec = importlib.util.find_spec("nvidia.cublas")
    except ModuleNotFoundError:  # no ``nvidia`` namespace package at all
        spec = None
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError(
            "CUDA ASR needs CUDA 12 cuBLAS: install media-index[audio] (nvidia-cublas-cu12)"
        )
    lib = Path(next(iter(spec.submodule_search_locations))) / "lib"
    for name in names:
        ctypes.CDLL(str(lib / name), mode=ctypes.RTLD_GLOBAL)


class FasterWhisperAsrBackend:
    """Whisper ASR adapter backed by ``faster-whisper``: int8 on CPU, fp16 on the GPU."""

    def __init__(
        self,
        model_size: str = "small",
        *,
        cpu_compute_type: str = "int8",
        gpu_compute_type: str = "float16",
    ) -> None:
        self.model_size = model_size
        self.cpu_compute_type = cpu_compute_type
        self.gpu_compute_type = gpu_compute_type
        self._models: dict[DeviceUsed, Any] = {}
        # One lock per device: concurrent requests must not load two copies, and GPU eviction
        # must not wait on a CPU load.
        self._load_locks: dict[DeviceUsed, threading.Lock] = {
            "cpu": threading.Lock(),
            "gpu": threading.Lock(),
        }

    @property
    def peak_vram_mib(self) -> int:
        return WHISPER_PEAK_VRAM_MIB.get(self.model_size, _DEFAULT_WHISPER_PEAK_VRAM_MIB)

    @property
    def gpu_resident(self) -> bool:
        return "gpu" in self._models

    @property
    def cpu_resident(self) -> bool:
        return "cpu" in self._models

    def unload_gpu(self) -> None:
        with self._load_locks["gpu"]:
            if self._models.pop("gpu", None) is not None:
                gc.collect()

    def _ensure_loaded(self, device: DeviceUsed = "cpu") -> Any:
        with self._load_locks[device]:
            if device not in self._models:
                from faster_whisper import WhisperModel  # type: ignore[import-not-found]

                if device == "gpu":
                    _load_cuda12_cublas()
                self._models[device] = WhisperModel(
                    self.model_size,
                    device="cuda" if device == "gpu" else "cpu",
                    compute_type=self.gpu_compute_type
                    if device == "gpu"
                    else self.cpu_compute_type,
                )
            return self._models[device]

    def transcribe(
        self, samples_16k: np.ndarray, sample_rate: int = 16000, *, device: DeviceUsed = "cpu"
    ) -> AsrResult:
        _ = sample_rate
        if samples_16k.size == 0:
            return AsrResult(text="", language=None, words=())
        model = self._ensure_loaded(device)
        segments, info = model.transcribe(
            samples_16k.astype(np.float32, copy=False),
            word_timestamps=True,
            vad_filter=True,
        )
        words: list[WordTimestamp] = []
        texts: list[str] = []
        for seg in segments:
            seg_text = str(getattr(seg, "text", "")).strip()
            if seg_text:
                texts.append(seg_text)
            for w in getattr(seg, "words", None) or ():
                word_str = str(getattr(w, "word", "")).strip()
                if word_str:
                    words.append(
                        WordTimestamp(
                            word=word_str,
                            start_sec=float(getattr(w, "start", 0.0)),
                            end_sec=float(getattr(w, "end", 0.0)),
                        )
                    )
        lang = getattr(info, "language", None)
        return AsrResult(
            text=" ".join(texts).strip(),
            language=str(lang) if lang else None,
            words=tuple(words),
        )


class DeterministicAcousticCaptioner:
    """Lightweight CPU captioner that summarizes measurable acoustic texture without hallucination.

    Never invents gender, age, accent, or emotion — those come only from an explicit
    neural captioner. Produces honest acoustic cues (quiet/loud, steady vs dynamic swings,
    low tonal hum vs broadband high-frequency hiss/ambient noise, silence).
    """

    def caption(
        self,
        samples_16k: np.ndarray,
        sample_rate: int,
        features: DeterministicAudioFeatures,
        *,
        device: DeviceUsed = "cpu",
    ) -> str:
        _ = (samples_16k, sample_rate, device)
        if features.loudness_label == "silent" or features.peak_dbfs <= -55.0:
            return "Mostly silent audio."
        parts: list[str] = []
        if features.speech_ratio >= 0.15:
            parts.append("Active vocal or foreground sound")
        else:
            parts.append("Sparse ambient sound")
        if features.zero_crossing_rate >= 0.18 and features.spectral_centroid_hz >= 2500.0:
            parts.append("broadband high-frequency noise or hiss")
        elif features.spectral_centroid_hz <= 600.0 and features.zero_crossing_rate < 0.08:
            parts.append("low-pitched tonal sound or hum")
        elif features.zero_crossing_rate < 0.12 and features.loudness_swing_db < 6.0:
            parts.append("steady harmonic tone or music-like bed")
        if features.swing_label != "steady":
            parts.append(features.swing_label)
        return ", ".join(parts) + "."


@dataclass(frozen=True, slots=True)
class AudioPipelineOptions:
    """Configuration for the overlapping 30 s audio-as-described-text pipeline."""

    window_sec: float = DEFAULT_WINDOW_SEC
    hop_sec: float = DEFAULT_HOP_SEC
    sample_rate: int = TARGET_SAMPLE_RATE
    min_pause_sec: float = 0.4
    asr: AsrBackend | None = None
    captioner: AudioCaptioner | None = None
    captioner_vram_budget_mib: int = 0


def audio_pipeline_signature(options: AudioPipelineOptions) -> str:
    """Configuration that shapes audio window documents, for incremental freshness checks.

    Enabling ASR or switching the captioner changes this, so unchanged audio and video files
    are re-described instead of keeping their old documents.
    """
    asr = options.asr
    asr_part = (
        "none"
        if asr is None
        else ":".join(
            [type(asr).__name__]
            + [
                str(getattr(asr, attr))
                for attr in ("model_size", "cpu_compute_type", "gpu_compute_type")
                if hasattr(asr, attr)
            ]
        )
    )
    cap = options.captioner
    if cap is None:
        cap_part = "DeterministicAcousticCaptioner"
    else:
        custom_sig = getattr(cap, "pipeline_signature", None)
        if isinstance(custom_sig, str) and custom_sig.strip():
            if ";" in custom_sig or "|" in custom_sig:
                raise ValueError(
                    "audio captioner pipeline_signature must not contain ';' or '|': "
                    f"{custom_sig!r}"
                )
            cap_part = custom_sig.strip()
        else:
            cap_part = type(cap).__name__
    return (
        f"audio-v1;asr={asr_part};captioner={cap_part};"
        f"window={options.window_sec}/{options.hop_sec};pause={options.min_pause_sec}"
    )


def _resample_linear(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate or samples.size == 0:
        return samples.astype(np.float32, copy=False)
    dst_len = max(1, round(samples.size * dst_rate / src_rate))
    x_old = np.linspace(0.0, 1.0, num=samples.size, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, num=dst_len, dtype=np.float64)
    return np.interp(x_new, x_old, samples.astype(np.float64)).astype(np.float32)


def _decode_wav_stdlib(path: Path, target_rate: int) -> np.ndarray | None:
    """Decode uncompressed 8/16/32-bit PCM WAV directly with stdlib ``wave``."""
    try:
        with wave.open(str(path), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            nframes = wf.getnframes()
            raw = wf.readframes(nframes)
    except (wave.Error, OSError):
        return None

    if nframes == 0 or channels <= 0 or framerate <= 0:
        return np.zeros(0, dtype=np.float32)

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        return None

    if channels > 1:
        trimmed = data[: (data.size // channels) * channels]
        data = trimmed.reshape(-1, channels).mean(axis=1)
    return _resample_linear(data, framerate, target_rate)


def _proc_fd_pass_fds(path: Path) -> tuple[int, ...]:
    """Return ``(fd,)`` when ``path`` is a Linux ``/proc/self/fd/<n>`` pinned descriptor."""
    raw = str(path)
    prefix = "/proc/self/fd/"
    if not raw.startswith(prefix):
        return ()
    tail = raw[len(prefix) :]
    if tail.isdigit():
        return (int(tail),)
    return ()


def _looks_like_wav(path: Path) -> bool:
    if path.suffix.lower() == ".wav":
        return True
    try:
        with open(path, "rb") as fh:
            hdr = fh.read(12)
        return len(hdr) == 12 and hdr[:4] == b"RIFF" and hdr[8:12] == b"WAVE"
    except OSError:
        return False


def _decode_audio_pyav(path: Path, target_rate: int) -> np.ndarray | None:
    """Decode audio stream in-process via PyAV (zero subprocesses, works on ``/proc/self/fd``).

    Returns ``None`` when PyAV is unavailable or cannot open the container, or an empty
    array when the container validly has no audio stream.
    """
    try:
        import av
    except ImportError:
        return None
    try:
        with av.open(str(path)) as container:
            astreams = container.streams.audio
            if not astreams:
                return np.zeros(0, dtype=np.float32)
            astream = astreams[0]
            resampler = av.AudioResampler(format="flt", layout="mono", rate=target_rate)
            chunks: list[np.ndarray] = []
            for frame in container.decode(astream):
                for rf in resampler.resample(frame):
                    chunks.append(rf.to_ndarray().reshape(-1))
            for rf in resampler.resample(None):
                chunks.append(rf.to_ndarray().reshape(-1))
            if not chunks:
                return np.zeros(0, dtype=np.float32)
            return np.concatenate(chunks).astype(np.float32, copy=False)
    except Exception:
        return None


def decode_audio_mono_16k(
    path: Path,
    *,
    target_rate: int = TARGET_SAMPLE_RATE,
    timeout_s: float = 60.0,
) -> tuple[np.ndarray, int]:
    """Decode standalone audio or a video soundtrack into mono float32 PCM in ``[-1, 1]``."""
    if _looks_like_wav(path):
        decoded = _decode_wav_stdlib(path, target_rate)
        if decoded is not None:
            return decoded, target_rate

    pyav_samples = _decode_audio_pyav(path, target_rate)
    if pyav_samples is not None:
        return pyav_samples, target_rate

    if shutil.which("ffmpeg") is None:
        return np.zeros(0, dtype=np.float32), target_rate

    pass_fds = _proc_fd_pass_fds(path)
    proc = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(target_rate),
            "-f",
            "s16le",
            "-",
        ],
        capture_output=True,
        check=False,
        timeout=timeout_s,
        pass_fds=pass_fds,
    )
    if proc.returncode != 0 or not proc.stdout:
        return np.zeros(0, dtype=np.float32), target_rate
    # Ensure exact multiple of 2 bytes for int16.
    usable = (len(proc.stdout) // 2) * 2
    samples = np.frombuffer(proc.stdout[:usable], dtype="<i2").astype(np.float32) / 32768.0
    return samples, target_rate


def iter_audio_windows(
    samples: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    *,
    window_sec: float = DEFAULT_WINDOW_SEC,
    hop_sec: float = DEFAULT_HOP_SEC,
) -> list[tuple[float, float, np.ndarray]]:
    """Slice mono samples into overlapping ``window_sec`` windows advancing by ``hop_sec``."""
    if samples.size == 0 or sample_rate <= 0:
        return []
    win_samples = max(1, round(window_sec * sample_rate))
    hop_samples = max(1, round(min(hop_sec, window_sec) * sample_rate))
    total = int(samples.size)
    if total <= win_samples:
        return [(0.0, round(total / sample_rate, 3), samples)]

    windows: list[tuple[float, float, np.ndarray]] = []
    start = 0
    while start < total:
        end = min(total, start + win_samples)
        windows.append(
            (
                round(start / sample_rate, 3),
                round(end / sample_rate, 3),
                samples[start:end],
            )
        )
        if end >= total:
            break
        start += hop_samples
    return windows


def _dbfs(linear: float) -> float:
    return 20.0 * math.log10(max(linear, 1e-6))


def compute_deterministic_features(
    samples: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    *,
    asr_result: AsrResult | None = None,
    min_pause_sec: float = 0.4,
) -> DeterministicAudioFeatures:
    """Compute pauses, speaking rate, loudness/swings, spectral cues, and speaker turns."""
    n = int(samples.size)
    if n == 0 or sample_rate <= 0:
        return DeterministicAudioFeatures(
            duration_sec=0.0,
            speech_seconds=0.0,
            speech_ratio=0.0,
            pauses_sec=(),
            speaking_rate_wpm=None,
            rms_dbfs=-120.0,
            peak_dbfs=-120.0,
            loudness_swing_db=0.0,
            loudness_label="silent",
            swing_label="steady",
            spectral_centroid_hz=0.0,
            zero_crossing_rate=0.0,
            estimated_speakers=0,
            speaker_turns=0,
        )

    arr = samples.astype(np.float32, copy=False)
    duration_sec = n / float(sample_rate)
    rms = float(np.sqrt(np.mean(arr * arr)))
    peak = float(np.max(np.abs(arr)))
    rms_dbfs = _dbfs(rms)
    peak_dbfs = _dbfs(peak)

    # Frame-level energy VAD: 20 ms window, 10 ms hop.
    frame_len = max(16, round(0.020 * sample_rate))
    hop_len = max(8, round(0.010 * sample_rate))
    if n < frame_len:
        frame_rms = np.asarray([rms], dtype=np.float32)
        frame_centroids = np.asarray([0.0], dtype=np.float32)
    else:
        num_frames = 1 + (n - frame_len) // hop_len
        idx = (
            np.arange(frame_len, dtype=np.int64)[None, :]
            + (np.arange(num_frames, dtype=np.int64) * hop_len)[:, None]
        )
        frames = arr[idx]
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        # Lightweight spectral centroid per frame for timbre/speaker-turn estimation.
        window = np.hanning(frame_len).astype(np.float32)
        spec = np.abs(np.fft.rfft(frames * window[None, :], axis=1))
        freqs = np.fft.rfftfreq(frame_len, d=1.0 / sample_rate).astype(np.float32)
        spec_sum = np.sum(spec, axis=1) + 1e-9
        frame_centroids = ((spec @ freqs) / spec_sum).astype(np.float32)

    frame_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-6))
    noise_floor_db = float(np.percentile(frame_db, 15))
    vad_threshold_db = max(-45.0, min(-18.0, noise_floor_db + 10.0))
    # When the whole clip is steady loud signal (e.g., constant speech/tone), keep active.
    if noise_floor_db > -30.0:
        vad_threshold_db = -42.0
    active_mask = frame_db >= vad_threshold_db
    hop_sec = hop_len / float(sample_rate)
    speech_seconds = float(np.sum(active_mask) * hop_sec)
    speech_ratio = min(1.0, speech_seconds / max(duration_sec, 1e-6))

    # Loudness swing across active frames (90th - 10th percentile dB).
    active_db = frame_db[active_mask]
    if active_db.size >= 4:
        loudness_swing_db = float(np.percentile(active_db, 90) - np.percentile(active_db, 10))
    else:
        loudness_swing_db = 0.0

    if rms_dbfs <= -50.0:
        loudness_label = "silent"
    elif rms_dbfs <= -30.0:
        loudness_label = "quiet"
    elif rms_dbfs <= -16.0:
        loudness_label = "moderate"
    else:
        loudness_label = "loud"

    if loudness_swing_db >= 12.0:
        swing_label = "large loudness swings"
    elif loudness_swing_db >= 6.0:
        swing_label = "moderate loudness swings"
    else:
        swing_label = "steady"

    # Measure pauses from BOTH word timestamps (preferred when present) and VAD silence gaps.
    pauses: list[float] = []
    if asr_result is not None and len(asr_result.words) >= 2:
        for prev, curr in zip(asr_result.words, asr_result.words[1:], strict=False):
            gap = curr.start_sec - prev.end_sec
            if gap >= min_pause_sec:
                pauses.append(round(gap, 2))
    else:
        # Find contiguous inactive spans bounded by active speech on both sides.
        active_indices = np.flatnonzero(active_mask)
        if active_indices.size >= 2:
            first_act = int(active_indices[0])
            last_act = int(active_indices[-1])
            in_gap = False
            gap_start = 0
            for fi in range(first_act, last_act + 1):
                if not active_mask[fi] and not in_gap:
                    in_gap = True
                    gap_start = fi
                elif active_mask[fi] and in_gap:
                    gap_dur = (fi - gap_start) * hop_sec
                    if gap_dur >= min_pause_sec:
                        pauses.append(round(gap_dur, 2))
                    in_gap = False

    # Speaking rate (words per minute) computed strictly from measured words & speech duration.
    speaking_rate_wpm: float | None = None
    if asr_result is not None:
        word_count = (
            len(asr_result.words)
            if asr_result.words
            else len([w for w in asr_result.text.split() if w])
        )
        if word_count > 0:
            if len(asr_result.words) >= 2:
                span = max(0.25, asr_result.words[-1].end_sec - asr_result.words[0].start_sec)
                effective_speech_sec = max(0.25, span - sum(pauses))
            else:
                effective_speech_sec = max(0.5, speech_seconds or duration_sec)
            speaking_rate_wpm = word_count / (effective_speech_sec / 60.0)

    # Zero-crossing rate and mean active spectral centroid.
    zcr = float(np.mean(np.abs(np.diff(np.signbit(arr).astype(np.int8))))) if n >= 2 else 0.0
    spectral_centroid_hz = (
        float(np.mean(frame_centroids[active_mask])) if active_db.size > 0 else 0.0
    )

    # Speaker turns: use explicit diarization labels when present, else burst centroid jumps.
    estimated_speakers = 0
    speaker_turns = 0
    explicit_speakers = [
        w.speaker for w in (asr_result.words if asr_result else ()) if w.speaker is not None
    ]
    if explicit_speakers:
        estimated_speakers = len(set(explicit_speakers))
        speaker_turns = sum(1 for a, b in itertools.pairwise(explicit_speakers) if a != b)
    elif active_db.size > 0:
        # Group active frames into bursts separated by >= 0.35 s silence and compare mean centroid.
        burst_centroids: list[float] = []
        min_gap_frames = max(1, round(0.35 / hop_sec))
        burst_vals: list[float] = []
        silent_run = 0
        for fi, is_act in enumerate(active_mask):
            if is_act:
                burst_vals.append(float(frame_centroids[fi]))
                silent_run = 0
            else:
                silent_run += 1
                if silent_run >= min_gap_frames and burst_vals:
                    burst_centroids.append(float(np.mean(burst_vals)))
                    burst_vals = []
        if burst_vals:
            burst_centroids.append(float(np.mean(burst_vals)))
        if burst_centroids:
            clusters: list[float] = [burst_centroids[0]]
            prev_cluster = 0
            for c in burst_centroids[1:]:
                dists = [abs(c - center) for center in clusters]
                best_idx = int(np.argmin(dists))
                # Distinct voice/source shift threshold (~350 Hz spectral centroid separation).
                if dists[best_idx] > 350.0 and len(clusters) < 4:
                    clusters.append(c)
                    cur_cluster = len(clusters) - 1
                else:
                    cur_cluster = best_idx
                if cur_cluster != prev_cluster:
                    speaker_turns += 1
                    prev_cluster = cur_cluster
            estimated_speakers = len(clusters)

    return DeterministicAudioFeatures(
        duration_sec=duration_sec,
        speech_seconds=speech_seconds,
        speech_ratio=speech_ratio,
        pauses_sec=tuple(pauses),
        speaking_rate_wpm=speaking_rate_wpm,
        rms_dbfs=rms_dbfs,
        peak_dbfs=peak_dbfs,
        loudness_swing_db=loudness_swing_db,
        loudness_label=loudness_label,
        swing_label=swing_label,
        spectral_centroid_hz=spectral_centroid_hz,
        zero_crossing_rate=zcr,
        estimated_speakers=estimated_speakers,
        speaker_turns=speaker_turns,
    )


def format_audio_window_document(
    *,
    transcript: str,
    features: DeterministicAudioFeatures,
    caption: str,
    language: str | None = None,
) -> str:
    """Merge deterministic acoustic features, caption, and transcript into one searchable text."""
    sentences: list[str] = []
    if features.estimated_speakers == 1:
        sentences.append("1 speaker.")
    elif features.estimated_speakers > 1:
        turn_note = (
            f" ({features.speaker_turns} speaker turns)" if features.speaker_turns > 0 else ""
        )
        sentences.append(f"{features.estimated_speakers} speakers{turn_note}.")

    timing_parts: list[str] = []
    if features.speaking_rate_wpm is not None:
        timing_parts.append(f"speaking rate {round(features.speaking_rate_wpm)} wpm")
    if features.pauses_sec:
        formatted_pauses = ", ".join(f"{p:.1f} s" for p in features.pauses_sec[:6])
        label = "long pauses" if max(features.pauses_sec) >= 1.5 else "pauses"
        timing_parts.append(f"{label} ({formatted_pauses})")
    if timing_parts:
        sentences.append(
            timing_parts[0].capitalize()
            + (", " + ", ".join(timing_parts[1:]) if len(timing_parts) > 1 else "")
            + "."
        )

    loudness_desc = f"Loudness {features.loudness_label} ({features.rms_dbfs:.1f} dBFS"
    if features.swing_label != "steady":
        loudness_desc += f", {features.swing_label} {features.loudness_swing_db:.1f} dB"
    loudness_desc += ")."
    sentences.append(loudness_desc)

    if caption.strip():
        sentences.append(caption.strip())
    if language:
        sentences.append(f"Language: {language}.")
    if transcript.strip():
        sentences.append(f"Transcript: {transcript.strip()}")
    return " ".join(sentences)


def process_audio_samples(
    samples: np.ndarray,
    *,
    sample_rate: int = TARGET_SAMPLE_RATE,
    options: AudioPipelineOptions | None = None,
    device: DeviceUsed = "cpu",
) -> list[AudioWindowUnit]:
    """Run the 4-stage overlapping 30 s audio pipeline over decoded mono samples."""
    opts = options or AudioPipelineOptions()
    asr = opts.asr or NullAsrBackend()
    captioner = opts.captioner or DeterministicAcousticCaptioner()

    windows = iter_audio_windows(
        samples,
        sample_rate=sample_rate,
        window_sec=opts.window_sec,
        hop_sec=opts.hop_sec,
    )
    if not windows:
        return []
    caption_batch_fn = getattr(captioner, "caption_batch", None)
    batched_captions: list[str] | None = None
    if len(windows) > 1 and callable(caption_batch_fn):
        batched_captions = caption_batch_fn(
            [chunk for _, _, chunk in windows],
            sample_rate,
            device=device,
        )

    units: list[AudioWindowUnit] = []
    for idx, (start_sec, end_sec, chunk) in enumerate(windows):
        asr_res = asr.transcribe(chunk, sample_rate=sample_rate, device=device)
        features = compute_deterministic_features(
            chunk,
            sample_rate=sample_rate,
            asr_result=asr_res,
            min_pause_sec=opts.min_pause_sec,
        )
        caption = (
            batched_captions[idx]
            if batched_captions is not None
            else captioner.caption(chunk, sample_rate, features, device=device)
        )
        document = format_audio_window_document(
            transcript=asr_res.text,
            features=features,
            caption=caption,
            language=asr_res.language,
        )
        units.append(
            AudioWindowUnit(
                unit_index=idx,
                start_sec=start_sec,
                end_sec=end_sec,
                transcript=asr_res.text,
                language=asr_res.language,
                features=features,
                caption=caption,
                document=document,
            )
        )
    return units


def extract_audio_units(
    path: Path,
    *,
    options: AudioPipelineOptions | None = None,
    device: DeviceUsed = "cpu",
) -> list[AudioWindowUnit]:
    """Decode an audio file or video soundtrack and produce overlapping 30 s units on
    ``device`` (the GPU slot's grant)."""
    opts = options or AudioPipelineOptions()
    samples, sr = decode_audio_mono_16k(path, target_rate=opts.sample_rate)
    if samples.size == 0:
        return []
    return process_audio_samples(samples, sample_rate=sr, options=opts, device=device)


def probe_media_duration_seconds(path: Path, *, timeout_s: float = 10.0) -> float | None:
    """Return media duration in seconds via ``ffprobe`` (or None if unavailable)."""
    if shutil.which("ffprobe") is None:
        return None
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout_s,
        pass_fds=_proc_fd_pass_fds(path),
    )
    if proc.returncode != 0:
        return None
    try:
        payload = json.loads(proc.stdout)
        raw = payload.get("format", {}).get("duration")
        if raw is None:
            return None
        dur = float(raw)
        return dur if math.isfinite(dur) and dur >= 0.0 else None
    except (ValueError, TypeError, json.JSONDecodeError):
        return None


def _extract_single_video_frame_jpeg(
    path: Path,
    timestamp_sec: float,
    *,
    timeout_s: float = 15.0,
) -> bytes | None:
    if shutil.which("ffmpeg") is None:
        return None
    proc = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-ss",
            f"{max(0.0, timestamp_sec):.3f}",
            "-i",
            str(path),
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "-",
        ],
        capture_output=True,
        check=False,
        timeout=timeout_s,
        pass_fds=_proc_fd_pass_fds(path),
    )
    if proc.returncode != 0 or not proc.stdout:
        return None
    return proc.stdout


def _pil_to_jpeg_bytes(img: Any) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _video_stream_rotation_ccw(vstream: Any) -> int:
    """Return counter-clockwise display rotation in ``{0, 90, 180, 270}`` matching ffmpeg."""
    angle: float | None = None
    csd = getattr(getattr(vstream, "codec_context", None), "coded_side_data", None)
    raw = csd.get("display_matrix") if isinstance(csd, dict) else None
    if isinstance(raw, (bytes, bytearray)) and len(raw) == 36:
        m = struct.unpack("<9i", raw)
        s0 = math.hypot(m[0], m[3])
        s1 = math.hypot(m[1], m[4])
        if s0 > 0.0 and s1 > 0.0:
            # Matches libavutil av_display_rotation_get().
            angle = -math.degrees(math.atan2(m[1] / s1, m[0] / s0))
    if angle is None:
        meta = getattr(vstream, "metadata", None)
        rot_str = meta.get("rotate") if isinstance(meta, dict) else None
        if rot_str is not None:
            with suppress(ValueError, TypeError):
                # Stream rotate tag is clockwise; convert to CCW to match PIL transpose.
                angle = -float(rot_str)
    if angle is None or not math.isfinite(angle):
        return 0
    return int(round(angle / 90.0) * 90) % 360


def _apply_video_rotation(img: Any, rot_ccw: int) -> Any:
    """Apply ``rot_ccw`` degrees counter-clockwise rotation matching ffmpeg auto-rotate."""
    if rot_ccw == 0:
        return img
    from PIL import Image

    if rot_ccw == 90:
        return img.transpose(Image.Transpose.ROTATE_90)
    if rot_ccw == 180:
        return img.transpose(Image.Transpose.ROTATE_180)
    if rot_ccw == 270:
        return img.transpose(Image.Transpose.ROTATE_270)
    return img


def _extract_video_segments_pyav(
    path: Path,
    *,
    segment_sec: float,
    n_frames: int,
    include_jpeg: bool,
) -> list[VideoVisualSegment] | None:
    """In-process PyAV keyframe-seek + forward-decode extractor (zero subprocesses)."""
    try:
        import av
    except ImportError:
        return None
    try:
        with av.open(str(path)) as container:
            vstreams = container.streams.video
            if not vstreams:
                return []
            vstream = vstreams[0]
            vstream.thread_type = "AUTO"
            rot_ccw = _video_stream_rotation_ccw(vstream)
            duration: float | None = None
            if container.duration is not None and container.duration > 0:
                duration = float(container.duration) / float(av.time_base)
            elif (
                vstream.duration is not None
                and vstream.time_base is not None
                and vstream.duration > 0
            ):
                duration = float(vstream.duration * vstream.time_base)

            def _decode_at(ts: float) -> Any | None:
                if ts > 0.0:
                    try:
                        container.seek(int(ts * av.time_base), any_frame=False, backward=True)
                    except Exception:
                        return None
                else:
                    with suppress(Exception):
                        container.seek(0, any_frame=False, backward=True)
                chosen: Any | None = None
                # Seek lands on the nearest preceding keyframe; decode forward to ts so
                # sparse-keyframe clips yield distinct frames matching ffmpeg -ss.
                for decoded_idx, frame in enumerate(container.decode(video=0)):
                    chosen = frame
                    ftime = frame.time
                    if ftime is None or ftime >= ts - 1e-3 or decoded_idx >= 600:
                        break
                if chosen is None:
                    return None
                img: Any = chosen.to_image()
                return _apply_video_rotation(img.convert("RGB"), rot_ccw)

            if duration is None or not math.isfinite(duration) or duration <= 0.0:
                first_img = _decode_at(0.0)
                if first_img is None:
                    return None
                jpegs = (_pil_to_jpeg_bytes(first_img),) if include_jpeg else ()
                return [
                    VideoVisualSegment(
                        unit_index=0,
                        start_sec=0.0,
                        end_sec=0.0,
                        frame_images=jpegs,
                        pil_frames=(first_img,),
                    )
                ]

            segments: list[VideoVisualSegment] = []
            seg_idx = 0
            start = 0.0
            while start < duration:
                end = min(duration, start + segment_sec)
                span = max(0.01, end - start)
                timestamps = [
                    min(start + span * ((i + 0.5) / n_frames), max(0.0, duration - 0.05))
                    for i in range(n_frames)
                ]
                pil_list: list[Any] = []
                jpeg_list: list[bytes] = []
                for ts in timestamps:
                    img = _decode_at(ts)
                    if img is not None:
                        pil_list.append(img)
                        if include_jpeg:
                            jpeg_list.append(_pil_to_jpeg_bytes(img))
                if pil_list:
                    segments.append(
                        VideoVisualSegment(
                            unit_index=seg_idx,
                            start_sec=round(start, 3),
                            end_sec=round(end, 3),
                            frame_images=tuple(jpeg_list),
                            pil_frames=tuple(pil_list),
                        )
                    )
                    seg_idx += 1
                if end >= duration:
                    break
                start += segment_sec
            # If every seek failed on a video with positive duration, let ffmpeg try.
            if not segments:
                return None
            return segments
    except Exception:
        return None


def extract_video_segments(
    path: Path,
    *,
    segment_sec: float = DEFAULT_VIDEO_SEGMENT_SEC,
    frames_per_segment: int = 4,
    include_jpeg: bool = True,
) -> list[VideoVisualSegment]:
    """Sample native 60 s visual video segments densely enough for ``Δt_patch = 2`` pairing."""
    # Keep frame count even (>= 2) to respect temporal patch stride Δt_patch = 2.
    n_frames = max(2, int(frames_per_segment))
    if n_frames % 2 != 0:
        n_frames += 1

    pyav_segs = _extract_video_segments_pyav(
        path,
        segment_sec=segment_sec,
        n_frames=n_frames,
        include_jpeg=include_jpeg,
    )
    if pyav_segs is not None:
        return pyav_segs

    duration = probe_media_duration_seconds(path)
    if duration is None or duration <= 0.0:
        frame = _extract_single_video_frame_jpeg(path, 0.0)
        if frame is None:
            return []
        return [VideoVisualSegment(unit_index=0, start_sec=0.0, end_sec=0.0, frame_images=(frame,))]

    segments: list[VideoVisualSegment] = []
    seg_idx = 0
    start = 0.0
    while start < duration:
        end = min(duration, start + segment_sec)
        span = max(0.01, end - start)
        timestamps = [start + span * ((i + 0.5) / n_frames) for i in range(n_frames)]
        frames: list[bytes] = []
        for ts in timestamps:
            frame = _extract_single_video_frame_jpeg(path, min(ts, max(0.0, duration - 0.05)))
            if frame is not None:
                frames.append(frame)
        if frames:
            segments.append(
                VideoVisualSegment(
                    unit_index=seg_idx,
                    start_sec=round(start, 3),
                    end_sec=round(end, 3),
                    frame_images=tuple(frames),
                )
            )
            seg_idx += 1
        if end >= duration:
            break
        start += segment_sec
    return segments


def extract_video_media_cpu(
    path: Path,
    *,
    segment_sec: float = DEFAULT_VIDEO_SEGMENT_SEC,
    frames_per_segment: int = 4,
    target_sample_rate: int = TARGET_SAMPLE_RATE,
    include_jpeg: bool = False,
) -> tuple[list[VideoVisualSegment], np.ndarray, int]:
    """Decode both video visual segments and 16 kHz mono audio strictly on CPU (no GPU lock)."""
    segments = extract_video_segments(
        path,
        segment_sec=segment_sec,
        frames_per_segment=frames_per_segment,
        include_jpeg=include_jpeg,
    )
    samples, sr = decode_audio_mono_16k(path, target_rate=target_sample_rate)
    return segments, samples, sr
