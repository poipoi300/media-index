"""Additive non-speech sound & music description pass for audio windows (``media-index#16``).

:class:`MossAudio4BCaptioner` runs ``OpenMOSS-Team/MOSS-Audio-4B-Instruct`` through the
vendored Apache-2.0 inference subset (zero ``trust_remote_code``) and pairs with
:class:`~media_index.audio_captioners.ParaSpeechClapCaptioner` via
:class:`CompositeAudioCaptioner` so one audio window document carries both the voice tags
and a free-text description of non-speech sounds, sound events, and music.
"""

from __future__ import annotations

import gc
import hashlib
import re
import threading
import traceback
from collections.abc import Iterator
from contextlib import suppress
from typing import Any, Literal

import numpy as np

from media_index.audio import (
    TARGET_SAMPLE_RATE,
    AudioCaptioner,
    DeterministicAudioFeatures,
    GpuAudioModel,
)
from media_index.protocol import DeviceUsed

MOSS_4B_MODEL_ID = "OpenMOSS-Team/MOSS-Audio-4B-Instruct"

# Exact prompt pre-registered in evals/README.md (matches #3 cached bakeoff outputs).
MOSS_AUDIO_PROMPT = (
    "Describe this audio in detail. If someone speaks, describe the speaker's gender, "
    "approximate age range, accent, emotion and tone, voice texture, pitch and speaking "
    "speed. Describe any background sounds, sound events or music."
)

# Calibrated on RTX 5090 (bf16, vendored MOSS-Audio-4B-Instruct): 11,278 MiB nvidia-smi
# process peak = 10,650 MiB above the 628 MiB CUDA context (torch allocated 10,315.3 MiB,
# reserved 10,632.0 MiB), plus ~15% safety margin rounded to 256 MiB (12,288 MiB).
# Co-resident ParaSpeechCLAP + MOSS-4B peaked at 14,064 MiB process VRAM (<= 16 GiB).
MOSS_4B_PEAK_VRAM_MIB = 12288

_SIGNATURE_FORBIDDEN_RE = re.compile(r"[;|\s]+")


def _sanitize_sig_token(value: str) -> str:
    return _SIGNATURE_FORBIDDEN_RE.sub("_", value.strip())


def _collapse_whitespace(text: str) -> str:
    return " ".join(text.split())


AUDIO_DESCRIPTION_PREFIX = "Audio description:"


def combine_voice_and_sound_caption(voice_caption: str, sound_caption: str) -> str:
    """Combine voice tags and a sound/audio description into one single-paragraph caption.

    Voice tags are always placed first so left-to-right voice-attribute parsers and users
    retain the voice-tag prefix unchanged, followed by ``Audio description: ...``.
    """
    voice = _collapse_whitespace(voice_caption)
    sound = _collapse_whitespace(sound_caption)
    if voice and sound:
        if voice[-1] not in ".!?":
            voice = f"{voice}."
        return f"{voice} {AUDIO_DESCRIPTION_PREFIX} {sound}"
    if voice:
        return voice
    if sound:
        return f"{AUDIO_DESCRIPTION_PREFIX} {sound}"
    return ""


def strip_sound_description(caption: str) -> str:
    """Remove an appended ``Audio description: ...`` tail, preserving any leading voice tags."""
    collapsed = _collapse_whitespace(caption)
    if not collapsed:
        return ""
    if collapsed.startswith(AUDIO_DESCRIPTION_PREFIX):
        return ""
    marker = f" {AUDIO_DESCRIPTION_PREFIX}"
    idx = collapsed.find(marker)
    if idx != -1:
        return collapsed[:idx].strip()
    return collapsed


def iter_gpu_audio_models(*models: object) -> Iterator[GpuAudioModel]:
    """Yield leaf :class:`GpuAudioModel` instances from audio models and composite wrappers.

    Composite wrappers expose ``gpu_models`` (checked before ``isinstance(..., GpuAudioModel)``)
    so VRAM admission, residency snapshots, and cold-load estimates track each underlying GPU
    model individually rather than conflating partially loaded composites.
    """
    seen: set[int] = set()

    def _walk(obj: object) -> Iterator[GpuAudioModel]:
        if obj is None:
            return
        children = getattr(obj, "gpu_models", None)
        if children is not None:
            for child in children:
                yield from _walk(child)
            return
        if isinstance(obj, GpuAudioModel):
            oid = id(obj)
            if oid not in seen:
                seen.add(oid)
                yield obj

    for model in models:
        yield from _walk(model)


def _captioner_signature(captioner: AudioCaptioner) -> str:
    raw = getattr(captioner, "pipeline_signature", None)
    if isinstance(raw, str) and raw.strip():
        return _sanitize_sig_token(raw)
    return _sanitize_sig_token(type(captioner).__name__)


class _MossState:
    def __init__(self, model: Any, processor: Any) -> None:
        self.model = model
        self.processor = processor


class MossAudio4BCaptioner:
    """MOSS-Audio-4B-Instruct free-text sound & audio description captioner.

    Uses the vendored Apache-2.0 inference subset (``media_index.vendor.moss_audio``) with
    ``trust_remote_code=False``. Keeps one lazy model per device under independent locks so
    GPU eviction never blocks on CPU inference.
    """

    peak_vram_mib = MOSS_4B_PEAK_VRAM_MIB

    def __init__(
        self,
        *,
        model_id: str = MOSS_4B_MODEL_ID,
        prompt: str = MOSS_AUDIO_PROMPT,
        max_new_tokens: int = 512,
        local_files_only: bool = False,
        cpu_dtype: Literal["bfloat16", "float32"] = "bfloat16",
    ) -> None:
        self.model_id = model_id
        self.prompt = prompt
        self.max_new_tokens = max(1, int(max_new_tokens))
        self.local_files_only = bool(local_files_only)
        self.cpu_dtype: Literal["bfloat16", "float32"] = cpu_dtype
        self._locks: dict[DeviceUsed, threading.Lock] = {
            "cpu": threading.Lock(),
            "gpu": threading.Lock(),
        }
        self._states: dict[DeviceUsed, _MossState] = {}
        self._gpu_attempted = False

    @property
    def pipeline_signature(self) -> str:
        prompt_hash = hashlib.sha256(self.prompt.encode("utf-8")).hexdigest()[:8]
        model_tok = _sanitize_sig_token(self.model_id)
        return f"MossAudio4BCaptioner({model_tok},p={prompt_hash},tok={self.max_new_tokens})"

    @property
    def gpu_resident(self) -> bool:
        return "gpu" in self._states

    @property
    def cpu_resident(self) -> bool:
        return "cpu" in self._states

    def unload_gpu(self) -> None:
        with self._locks["gpu"]:
            self._states.pop("gpu", None)
            if self._gpu_attempted:
                try:
                    import torch  # type: ignore[import-not-found]

                    gc.collect()
                    torch.cuda.empty_cache()
                except ImportError:
                    gc.collect()
                finally:
                    self._gpu_attempted = False

    def _state(self, device: DeviceUsed) -> _MossState:
        """Return loaded state for ``device``; caller must hold ``self._locks[device]``."""
        st = self._states.get(device)
        if st is None:
            if device == "gpu":
                self._gpu_attempted = True
            st = self._states[device] = self._load(device)
        return st

    def warm(self, device: DeviceUsed) -> None:
        with self._locks[device]:
            self._state(device)

    def _load(self, device: DeviceUsed) -> _MossState:
        try:
            import torch

            from media_index.vendor.moss_audio import (
                MelConfig,
                MossAudioModel,
                MossAudioProcessor,
            )
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "MossAudio4BCaptioner requires PyTorch and Transformers; install media-index[gpu]."
            ) from exc

        target = "cuda" if device == "gpu" else "cpu"
        target_dtype = (
            torch.bfloat16 if device == "gpu" or self.cpu_dtype == "bfloat16" else torch.float32
        )
        model: Any = None
        try:
            model = MossAudioModel.from_pretrained(
                self.model_id,
                dtype=target_dtype,
                local_files_only=self.local_files_only,
                trust_remote_code=False,
            )
            model = model.to(target).eval()
            processor: Any = MossAudioProcessor.from_pretrained(  # type: ignore[no-untyped-call]
                self.model_id,
                mel_config=MelConfig(mel_dtype=target_dtype),
                enable_time_marker=True,
                local_files_only=self.local_files_only,
            )
            return _MossState(model, processor)
        except BaseException as exc:
            # Release any partially allocated tensors immediately on OOM/error so the GPU
            # allocator cache is not held when gpu_resident remains False. Clear traceback
            # frames too because nn.Module.to/_apply frames otherwise keep `model` alive.
            if model is not None:
                del model
            traceback.clear_frames(exc.__traceback__)
            if device == "gpu":
                gc.collect()
                with suppress(Exception):
                    torch.cuda.empty_cache()
            raise

    def caption(
        self,
        samples_16k: np.ndarray,
        sample_rate: int,
        features: DeterministicAudioFeatures,
        *,
        device: DeviceUsed = "cpu",
    ) -> str:
        del features
        if sample_rate != TARGET_SAMPLE_RATE:
            raise ValueError(f"expected {TARGET_SAMPLE_RATE} Hz samples, got {sample_rate}")
        if samples_16k.size < TARGET_SAMPLE_RATE // 10:
            return ""
        text, _new_tokens = self.generate_caption(samples_16k, device=device)
        return text

    def generate_caption(
        self,
        samples_16k: np.ndarray,
        *,
        device: DeviceUsed = "cpu",
    ) -> tuple[str, int]:
        """Generate a greedy audio description and return ``(caption_text, new_tokens)``."""
        if samples_16k.size < TARGET_SAMPLE_RATE // 10:
            return "", 0
        # Hold the device lock across the entire generate() call: MOSS-Audio registers
        # temporary DeepStack forward hooks on language_model.layers during prefill.
        with self._locks[device]:
            st = self._state(device)
            import torch

            target = "cuda" if device == "gpu" else "cpu"
            wav = np.asarray(samples_16k, dtype=np.float32)
            inp = st.processor(text=self.prompt, audios=[wav], return_tensors="pt")
            inp = inp.to(target)
            model_dtype = getattr(st.model, "dtype", None)
            if "audio_data" in inp and model_dtype is not None:
                inp["audio_data"] = inp["audio_data"].to(dtype=model_dtype)
            inp["audio_input_mask"] = inp["input_ids"] == st.processor.audio_token_id
            with torch.inference_mode():
                out = st.model.generate(
                    **inp,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    num_beams=1,
                    use_cache=True,
                )
            prompt_len = int(inp["input_ids"].shape[1])
            new_ids = out[0, prompt_len:]
            decoded = str(st.processor.decode(new_ids, skip_special_tokens=True)).strip()
            return decoded, int(new_ids.shape[0])


class CompositeAudioCaptioner:
    """Combines a voice captioner (e.g. ParaSpeechCLAP) with an additive sound pass.

    Intentionally omits ``caption_batch``: MOSS-Audio is batch-size-1 and omitting
    ``caption_batch`` guarantees per-window ``features`` (including ASR-derived timing) are
    always passed to voice captioners that depend on them.
    """

    def __init__(
        self,
        voice_captioner: AudioCaptioner,
        sound_captioner: AudioCaptioner,
    ) -> None:
        self.voice_captioner = voice_captioner
        self.sound_captioner = sound_captioner

    @property
    def gpu_models(self) -> tuple[GpuAudioModel, ...]:
        return tuple(iter_gpu_audio_models(self.voice_captioner, self.sound_captioner))

    @property
    def pipeline_signature(self) -> str:
        return (
            f"{_captioner_signature(self.voice_captioner)}"
            f"+{_captioner_signature(self.sound_captioner)}"
        )

    @property
    def peak_vram_mib(self) -> int:
        return sum(m.peak_vram_mib for m in self.gpu_models)

    @property
    def gpu_resident(self) -> bool:
        return any(m.gpu_resident for m in self.gpu_models)

    @property
    def cpu_resident(self) -> bool:
        return any(bool(getattr(m, "cpu_resident", False)) for m in self.gpu_models)

    def unload_gpu(self) -> None:
        for model in self.gpu_models:
            model.unload_gpu()

    def caption(
        self,
        samples_16k: np.ndarray,
        sample_rate: int,
        features: DeterministicAudioFeatures,
        *,
        device: DeviceUsed = "cpu",
    ) -> str:
        voice = self.voice_captioner.caption(samples_16k, sample_rate, features, device=device)
        sound = self.sound_captioner.caption(samples_16k, sample_rate, features, device=device)
        return combine_voice_and_sound_caption(voice, sound)
