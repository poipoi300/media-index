"""Neural audio captioners for the audio-as-described-text pipeline (``media-index#3``).

:class:`ParaSpeechClapCaptioner` won the pre-registered public bakeoff among captioners that
fit the 16 GiB coexistence budget (``evals/README.md``). It scores a 30 s window against
fixed text prompts with ParaSpeechCLAP-Combined and renders the best gender, emotion and
three voice-style tags as one sentence. It describes voices only, never non-speech sounds.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

from media_index.audio import TARGET_SAMPLE_RATE, DeterministicAudioFeatures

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


class ParaSpeechClapCaptioner:
    """ParaSpeechCLAP-Combined zero-shot voice tags as a caption (fp32, lazy-loaded)."""

    def __init__(self, *, device: str = "cpu") -> None:
        if device not in ("cpu", "cuda"):
            raise ValueError(f"device must be 'cpu' or 'cuda', got {device!r}")
        self.device = device
        self._lock = threading.Lock()
        self._model: Any = None
        self._fe: Any = None
        self._keys: list[str] = []
        self._text_emb: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch  # type: ignore[import-not-found]
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]
        from transformers import (  # type: ignore[import-not-found]
            AutoTokenizer,
            Wav2Vec2FeatureExtractor,
        )

        from media_index.vendor.paraspeechclap import CLAP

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
        model.to(self.device).eval()
        prompts = clap_prompts()
        tok = AutoTokenizer.from_pretrained(CLAP_TEXT_MODEL)
        with torch.inference_mode():
            t = tok(
                list(prompts.values()), padding="longest", truncation=True, return_tensors="pt"
            ).to(self.device)
            self._text_emb = model.get_text_embedding(t, normalize=True)
        self._fe = Wav2Vec2FeatureExtractor.from_pretrained(CLAP_SPEECH_MODEL)
        self._keys = list(prompts)
        self._model = model

    def scores(self, samples_16k: np.ndarray) -> dict[str, float]:
        """Cosine similarity of the clip to every prompt in :func:`clap_prompts`."""
        import torch

        with self._lock:
            self._ensure_loaded()
            x = self._fe(
                samples_16k,
                sampling_rate=TARGET_SAMPLE_RATE,
                return_tensors="pt",
                padding="do_not_pad",
            ).input_values.to(self.device)
            with torch.inference_mode():
                a = self._model.get_audio_embedding(x, normalize=True)
                sims = (a @ self._text_emb.T).squeeze(0).tolist()
        return dict(zip(self._keys, sims, strict=True))

    def caption(
        self,
        samples_16k: np.ndarray,
        sample_rate: int,
        features: DeterministicAudioFeatures,
    ) -> str:
        del features  # pauses, rate and loudness come from the deterministic stage
        if sample_rate != TARGET_SAMPLE_RATE:
            raise ValueError(f"expected {TARGET_SAMPLE_RATE} Hz samples, got {sample_rate}")
        if samples_16k.size < TARGET_SAMPLE_RATE // 10:
            return ""
        return render_clap_caption(self.scores(samples_16k))
