"""Neural audio captioners for the audio-as-described-text pipeline (``media-index#3``).

:class:`ParaSpeechClapCaptioner` won the pre-registered public bakeoff among captioners that
fit the 16 GiB coexistence budget (``evals/README.md``). It scores a 30 s window against
fixed text prompts with ParaSpeechCLAP-Combined and renders the best gender, emotion and
three voice-style tags as one sentence. It describes voices only, never non-speech sounds.
"""

from __future__ import annotations

import gc
import threading
from collections.abc import Iterable, Mapping
from itertools import batched
from typing import Any

import numpy as np

from media_index.audio import TARGET_SAMPLE_RATE, DeterministicAudioFeatures
from media_index.protocol import DeviceUsed

CLAP_SPEECH_MODEL = "microsoft/wavlm-large"
CLAP_TEXT_MODEL = "ibm-granite/granite-embedding-278m-multilingual"
CLAP_CHECKPOINT_REPO = "ajd12342/paraspeechclap-combined"
CLAP_CHECKPOINT_FILE = "slap-combined.pth.tar"

CLAP_TEMPLATE = "A person is speaking in a {} style."
CLAP_GENDER = {"female": "A woman is speaking.", "male": "A man is speaking."}
# Emotion labels -> ParaSpeechCLAP's trained situational tags (``neutral`` and ``surprised``
# are not in its vocabulary and run zero-shot through the same template).
CLAP_EMOTION = {
    "anger": "angry",
    "disgust": "disgusted",
    "fear": "scared",
    "happy": "happy",
    "neutral": "neutral",
    "sad": "saddened",
    "calm": "calm",
    "surprise": "surprised",
}
CLAP_INTRINSIC = (
    "shrill",
    "nasal",
    "deep",
    "silky",
    "husky",
    "raspy",
    "guttural",
    "vocal-fry",
    "crisp",
    "slurred",
    "stammering",
    "flowing",
    "punctuated",
    "hesitant",
    "singsong",
    "monotonous",
    "booming",
    "authoritative",
    "loud",
    "soft",
)


def clap_prompts() -> dict[str, str]:
    """Score key -> text prompt, in a fixed order."""
    return {
        **{f"gender:{k}": v for k, v in CLAP_GENDER.items()},
        **{f"emotion:{k}": CLAP_TEMPLATE.format(v) for k, v in CLAP_EMOTION.items()},
        **{f"style:{t}": CLAP_TEMPLATE.format(t) for t in CLAP_INTRINSIC},
    }


def best_label(
    scores: Mapping[str, float], prefix: str, allowed: Iterable[str] | None = None
) -> str:
    """Highest-scoring label under ``prefix`` (ties broken by label), optionally restricted."""
    cands = {k.split(":", 1)[1]: v for k, v in scores.items() if k.startswith(prefix)}
    if allowed is not None:
        keep = set(allowed)
        cands = {k: v for k, v in cands.items() if k in keep}
    return max(cands, key=lambda k: (cands[k], k))


def render_clap_caption(scores: Mapping[str, float]) -> str:
    styles = sorted((k for k in scores if k.startswith("style:")), key=lambda k: -scores[k])
    gender = best_label(scores, "gender:")
    emotion = best_label(scores, "emotion:")
    return (
        f"A {gender} voice in a {CLAP_EMOTION[emotion]} style; "
        + ", ".join(s.split(":", 1)[1] for s in styles[:3])
        + "."
    )


# fp32 model on the RTX 5090: 3062 MiB of process memory above the CUDA context (nvidia-smi;
# allocator reserved 3046 MiB, max allocated 3036 MiB in the #3 run), plus a 15% margin.
CLAP_PEAK_VRAM_MIB = 3584


class _ClapState:
    def __init__(self, model: Any, fe: Any, keys: list[str], text_emb: Any) -> None:
        self.model, self.fe, self.keys, self.text_emb = model, fe, keys, text_emb


class ParaSpeechClapCaptioner:
    """ParaSpeechCLAP-Combined zero-shot voice tags as a caption (fp32, one lazy model per
    device; the GPU copy is budgeted and evicted by the GPU manager)."""

    peak_vram_mib = CLAP_PEAK_VRAM_MIB

    def __init__(self) -> None:
        # One lock per device, so GPU eviction never waits on CPU loading or scoring.
        self._locks: dict[DeviceUsed, threading.Lock] = {
            "cpu": threading.Lock(),
            "gpu": threading.Lock(),
        }
        self._states: dict[DeviceUsed, _ClapState] = {}
        self._gpu_attempted = False  # a failed GPU load can leave allocator blocks behind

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
                import torch  # type: ignore[import-not-found]

                gc.collect()
                torch.cuda.empty_cache()
                self._gpu_attempted = False

    def _state(self, device: DeviceUsed) -> _ClapState:
        """The loaded model for ``device``; call with that device's lock held."""
        st = self._states.get(device)
        if st is None:
            self._gpu_attempted |= device == "gpu"
            st = self._states[device] = self._load(device)
        return st

    def warm(self, device: DeviceUsed) -> None:
        with self._locks[device]:
            self._state(device)

    def _load(self, device: DeviceUsed) -> _ClapState:
        import torch
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]
        from transformers import (  # type: ignore[import-not-found]
            AutoTokenizer,
            Wav2Vec2FeatureExtractor,
        )

        from media_index.vendor.paraspeechclap import CLAP

        target = "cuda" if device == "gpu" else "cpu"
        model = CLAP(speech_name=CLAP_SPEECH_MODEL, text_name=CLAP_TEXT_MODEL, embedding_dim=768)
        model = model.float()
        state = torch.load(
            hf_hub_download(CLAP_CHECKPOINT_REPO, CLAP_CHECKPOINT_FILE),
            map_location="cpu",
            weights_only=True,
        )
        state = state.get("state_dict", state) if isinstance(state, dict) else state
        missing, _unexpected = model.load_state_dict(state, strict=False)
        if missing:
            raise RuntimeError(
                f"ParaSpeechCLAP checkpoint missing {len(missing)} keys: {missing[:5]}"
            )
        model.to(target).eval()
        prompts = clap_prompts()
        tok = AutoTokenizer.from_pretrained(CLAP_TEXT_MODEL)
        with torch.inference_mode():
            t = tok(
                list(prompts.values()), padding="longest", truncation=True, return_tensors="pt"
            ).to(target)
            text_emb = model.get_text_embedding(t, normalize=True)
        fe = Wav2Vec2FeatureExtractor.from_pretrained(CLAP_SPEECH_MODEL)
        return _ClapState(model, fe, list(prompts), text_emb)

    def scores(self, samples_16k: np.ndarray, *, device: DeviceUsed = "cpu") -> dict[str, float]:
        """Cosine similarity of the clip to every prompt in :func:`clap_prompts`."""
        import torch

        with self._locks[device]:
            st = self._state(device)
            x = st.fe(
                samples_16k,
                sampling_rate=TARGET_SAMPLE_RATE,
                return_tensors="pt",
                padding="do_not_pad",
            ).input_values.to("cuda" if device == "gpu" else "cpu")
            with torch.inference_mode():
                a = st.model.get_audio_embedding(x, normalize=True)
                sims = (a @ st.text_emb.T).squeeze(0).tolist()
        return dict(zip(st.keys, sims, strict=True))

    def caption(
        self,
        samples_16k: np.ndarray,
        sample_rate: int,
        features: DeterministicAudioFeatures,
        *,
        device: DeviceUsed = "cpu",
    ) -> str:
        del features  # pauses, rate and loudness come from the deterministic stage
        if sample_rate != TARGET_SAMPLE_RATE:
            raise ValueError(f"expected {TARGET_SAMPLE_RATE} Hz samples, got {sample_rate}")
        if samples_16k.size < TARGET_SAMPLE_RATE // 10:
            return ""
        return render_clap_caption(self.scores(samples_16k, device=device))

    def caption_batch(
        self,
        chunks: list[np.ndarray],
        sample_rate: int,
        *,
        device: DeviceUsed = "cpu",
    ) -> list[str]:
        """Score and render captions for multiple audio windows in one GPU/CPU forward pass."""
        import torch

        if sample_rate != TARGET_SAMPLE_RATE:
            raise ValueError(f"expected {TARGET_SAMPLE_RATE} Hz samples, got {sample_rate}")
        min_len = TARGET_SAMPLE_RATE // 10
        out = [""] * len(chunks)
        valid_idx = [i for i, ch in enumerate(chunks) if ch.size >= min_len]
        if not valid_idx:
            return out
        target = "cuda" if device == "gpu" else "cpu"
        with self._locks[device]:
            st = self._state(device)
            # Group windows by exact sample length (all full 30 s windows share length) to avoid
            # padding artifacts on trailing partial windows.
            groups: dict[int, list[int]] = {}
            for i in valid_idx:
                groups.setdefault(int(chunks[i].size), []).append(i)
            for indices in groups.values():
                for chunk_indices in batched(indices, 8):
                    batch_arrays = [chunks[i] for i in chunk_indices]
                    feats = st.fe(
                        batch_arrays,
                        sampling_rate=TARGET_SAMPLE_RATE,
                        return_tensors="pt",
                        padding="do_not_pad",
                    ).input_values.to(target)
                    with torch.inference_mode():
                        embs = st.model.get_audio_embedding(feats, normalize=True)
                        sims = (embs @ st.text_emb.T).detach().cpu().tolist()
                    for idx, row in zip(chunk_indices, sims, strict=True):
                        out[idx] = render_clap_caption(dict(zip(st.keys, row, strict=True)))
        return out
