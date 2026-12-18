"""Live GPU encoders for the ``media-index#2`` bakeoff (one class per candidate model).

Each encoder turns dataset items (real files on disk) and text queries into representations
and scores every query against the whole mixed corpus. Every model receives the same video
frames (OmniEVIE's keyframe sampler, 16 frames per minute), and otherwise its vendor
preprocessing and recommended prompts:

- ``tencent/OmniEVIE-4B``: official ``omnievie`` package through ``OmniEVIE4BBackend``
  (ST-HAC ``K <= 128 x d = 64`` records, query gate, noise-floor MaxSim). Video candidates
  are scored with the video-target query encoding, everything else with the general one.
- ``tencent/WeMM-Embedding-4B`` and ``Qwen/Qwen3-VL-Embedding-2B``: their Sentence
  Transformers configurations (``trust_remote_code`` for WeMM).
- ``ATH-MaaS/Ovis-Omni-Embedding-3B``: Qwen2.5-Omni thinker with the authors' embedding
  template (system instruction, user content, empty assistant turn and ``<|endoftext|>``).
  The corrected condition pools the last attended token and L2-normalizes it.
"""

from __future__ import annotations

import gc
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image

if __package__:
    from .ovis_protocol import OVIS_LAST_TOKEN, OVIS_LEGACY, OVIS_MODEL_ID, OVIS_REVISION
else:
    from ovis_protocol import OVIS_LAST_TOKEN, OVIS_LEGACY, OVIS_MODEL_ID, OVIS_REVISION

VideoFrames = list[Image.Image]

OMNIEVIE_TOK1024 = "omnievie-4b-tok1024"  # media-index#66 token-cap comparison


def load_video_frames(path: str) -> tuple[VideoFrames, float, list[float]]:
    """Frames shared by every model: OmniEVIE's keyframe sampler (16 per minute)."""
    from omnievie import media  # type: ignore[import-not-found]

    duration = media.probe_duration(path)
    times = media.select_frame_times(path, duration)
    return [media.scale_frame(media.extract_frame(path, t)) for t in times], duration, times


def load_input(item: dict[str, Any]) -> Any:
    """Decode one dataset item into the object an encoder consumes."""
    kind = item["kind"]
    if kind in ("image", "page"):
        with Image.open(item["path"]) as img:
            return img.convert("RGB")
    if kind == "video":
        return load_video_frames(item["path"])
    if kind in ("text", "audio"):
        return item.get("text") or Path(item["path"]).read_text(encoding="utf-8")
    raise ValueError(f"unsupported kind {kind!r}")


@dataclass
class EncodeStats:
    """Wall time and peak VRAM for one kind, measured only on items encoded in this process."""

    items: int = 0
    seconds: float = 0.0
    peak_vram_mib: float = 0.0
    errors: list[str] = field(default_factory=list)


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class LiveEncoder:
    """Shared driver: chunked, timed, checkpointable encoding."""

    name: str = ""
    model_id: str = ""
    representation: str = "single_vector"
    chunk_size: int = 16

    def load(self) -> None:
        raise NotImplementedError

    def unload(self) -> None:
        raise NotImplementedError

    def encode_chunk(self, kind: str, inputs: list[Any]) -> list[np.ndarray]:
        raise NotImplementedError

    def encode_queries(self, queries: Sequence[str]) -> list[Any]:
        raise NotImplementedError

    def score(
        self, query_rep: Any, corpus: dict[str, np.ndarray], kinds: dict[str, str]
    ) -> dict[str, float]:
        raise NotImplementedError

    def encode_kind(
        self,
        kind: str,
        items: Sequence[dict[str, Any]],
        done: dict[str, np.ndarray],
        *,
        checkpoint: Callable[[dict[str, np.ndarray]], None],
        checkpoint_every_s: float = 120.0,
    ) -> EncodeStats:
        """Encode ``items`` not yet in ``done``; time decode + forward; checkpoint on a budget."""
        stats = EncodeStats()
        todo = [it for it in items if it["item_id"] not in done]
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        last_save = time.monotonic()
        for start in range(0, len(todo), self.chunk_size):
            chunk = todo[start : start + self.chunk_size]
            _sync()
            t0 = time.perf_counter()
            inputs, ok = [], []
            for it in chunk:
                try:
                    inputs.append(load_input(it))
                    ok.append(it)
                except Exception as exc:  # decode failures are counted, never dropped silently
                    stats.errors.append(f"{it['item_id']}: {type(exc).__name__}: {exc}")
            reps = self.encode_chunk(kind, inputs) if inputs else []
            _sync()
            stats.seconds += time.perf_counter() - t0
            stats.items += len(ok)
            for it, rep in zip(ok, reps, strict=True):
                done[it["item_id"]] = rep
            if time.monotonic() - last_save >= checkpoint_every_s:
                checkpoint(done)
                last_save = time.monotonic()
        if torch.cuda.is_available():
            stats.peak_vram_mib = torch.cuda.max_memory_allocated() / 2**20
        checkpoint(done)
        return stats


# --------------------------------------------------------------------------- OmniEVIE-4B


class OmniEVIEEncoder(LiveEncoder):
    name = "omnievie-4b"
    model_id = "tencent/OmniEVIE-4B"
    representation = "multi_vector_int8"
    chunk_size = 16

    def __init__(
        self, head_dim: int = 64, *, max_image_tokens: int = 4096, name: str = "omnievie-4b"
    ) -> None:
        self.head_dim = head_dim
        self.max_image_tokens = max_image_tokens
        # run_bakeoff adds the general-query and localization fields only for "omnievie-4b".
        self.name = name
        self.backend: Any = None

    def load(self) -> None:
        from media_index.omnievie_backend import OmniEVIE4BBackend

        self.backend = OmniEVIE4BBackend(
            head_dim=self.head_dim, max_batch_size=8, max_image_tokens=self.max_image_tokens
        )
        self.backend._ensure_loaded("gpu")

    def unload(self) -> None:
        self.backend.unload_gpu()
        self.backend = None
        free_cuda()

    def encode_chunk(self, kind: str, inputs: list[Any]) -> list[np.ndarray]:
        if kind in ("image", "page"):
            recs = self.backend.encode_images_multi_vector(inputs)
        elif kind == "video":
            recs = []
            for frames, _, times in inputs:
                # 60 s segments exactly as omnievie.media.iter_segments groups them.
                grouped: dict[int, list[Image.Image]] = {}
                for frame, t in zip(frames, times, strict=True):
                    grouped.setdefault(int(t // 60.0), []).append(frame)
                recs.append(
                    self.backend.encode_video_multi_vector([grouped[k] for k in sorted(grouped)])
                )
        else:
            recs = self.backend.encode_texts_multi_vector(inputs)
        return [r.centroids_i8 for r in recs]

    def encode_queries(self, queries: Sequence[str]) -> list[Any]:
        out = []
        for q in queries:
            general = self.backend.encode_query_with_weights(q, target="general")
            video = self.backend.encode_query_with_weights(q, target="video")
            out.append((general, video))
        return out

    def score(
        self,
        query_rep: Any,
        corpus: dict[str, np.ndarray],
        kinds: dict[str, str],
        *,
        video_query_for_video: bool = True,
    ) -> dict[str, float]:
        from media_index.multivector import OMNIEVIE_NOISE_BETA, OMNIEVIE_NOISE_THETA

        ids = list(corpus)
        if not hasattr(self, "_codes_cache") or self._codes_cache[0] is not corpus:
            codes = torch.zeros(len(ids), 128, self.head_dim, dtype=torch.float32)
            valid = torch.zeros(len(ids), 128, dtype=torch.bool)
            for i, uid in enumerate(ids):
                c = torch.from_numpy(corpus[uid].astype(np.float32)) / 127.0
                codes[i, : c.shape[0]] = c
                valid[i, : c.shape[0]] = True
            is_video = torch.tensor([kinds[u] == "video" for u in ids])
            self._codes_cache = (corpus, codes.cuda(), valid.cuda(), is_video.cuda())
        _, codes, valid, is_video = self._codes_cache
        scores = []
        for enc in query_rep:
            u = torch.nn.functional.normalize(torch.from_numpy(enc.vectors).cuda(), dim=-1)
            w = torch.from_numpy(enc.weights).cuda()
            sim = torch.einsum("lh,nkh->nlk", u, codes).masked_fill(
                ~valid[:, None, :], float("-inf")
            )
            best = sim.amax(dim=2)
            boosted = best + OMNIEVIE_NOISE_BETA * torch.relu(best - OMNIEVIE_NOISE_THETA)
            scores.append((boosted * w[None, :]).sum(dim=1))
        video_scores = scores[1] if video_query_for_video else scores[0]
        final = torch.where(is_video, video_scores, scores[0]).cpu().numpy()
        return dict(zip(ids, final.tolist(), strict=True))


# --------------------------------------------------------------------------- Sentence Transformers


class SentenceTransformerEncoder(LiveEncoder):
    """WeMM-Embedding-4B and Qwen3-VL-Embedding-2B through their ST configurations."""

    chunk_size = 16

    def __init__(
        self, name: str, model_id: str, *, batch_size: int = 8, frame_metadata: bool = False
    ) -> None:
        self.name = name
        self.model_id = model_id
        self.batch_size = batch_size
        # Qwen3-VL's video processor resamples a frame list at an assumed 24 fps (16 frames -> 4);
        # passing the real timing with do_sample_frames=False keeps every pre-sampled frame and
        # gives correct timestamps. WeMM's processor keeps the list as-is and rejects the dict.
        self.frame_metadata = frame_metadata
        self.model: Any = None

    def load(self) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(
            self.model_id,
            device="cuda",
            trust_remote_code=True,
            model_kwargs={"dtype": torch.bfloat16, "attn_implementation": "flash_attention_2"},
        )

    def unload(self) -> None:
        self.model = None
        free_cuda()

    def _doc_input(self, kind: str, x: Any) -> Any:
        if kind != "video":
            return x
        frames, duration, _ = x
        if not self.frame_metadata:
            return {"video": frames}
        n = len(frames)
        return {
            "video": {
                "array": np.stack([np.asarray(f) for f in frames]),
                "video_metadata": {
                    "fps": n / max(duration, 1e-3),
                    "total_num_frames": n,
                    "duration": duration,
                    "frames_indices": list(range(n)),
                },
            }
        }

    def encode_chunk(self, kind: str, inputs: list[Any]) -> list[np.ndarray]:
        docs = [self._doc_input(kind, x) for x in inputs]
        extra: dict[str, Any] = {}
        if kind == "video" and self.frame_metadata:
            extra["processing_kwargs"] = {"video": {"do_sample_frames": False}}
        emb = self.model.encode_document(
            docs,
            batch_size=1 if kind == "video" else self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            **extra,
        )
        return [np.asarray(e, dtype=np.float32) for e in emb]

    def encode_queries(self, queries: Sequence[str]) -> list[Any]:
        emb = self.model.encode_query(
            list(queries), batch_size=32, normalize_embeddings=True, convert_to_numpy=True
        )
        return [np.asarray(e, dtype=np.float32) for e in emb]

    def score(
        self, query_rep: Any, corpus: dict[str, np.ndarray], kinds: dict[str, str]
    ) -> dict[str, float]:
        ids = list(corpus)
        if not hasattr(self, "_mat_cache") or self._mat_cache[0] is not corpus:
            self._mat_cache = (corpus, np.stack([corpus[u] for u in ids]))
        dots = self._mat_cache[1] @ query_rep
        return dict(zip(ids, dots.tolist(), strict=True))


# --------------------------------------------------------------------------- Ovis-Omni-Embedding-3B


OVIS_INSTRUCTION = "Represent the user's input."
OVIS_PLACEHOLDER = {
    "image": "<|vision_bos|><|IMAGE|><|vision_eos|>",
    "page": "<|vision_bos|><|IMAGE|><|vision_eos|>",
    "video": "<|vision_bos|><|VIDEO|><|vision_eos|>",
    "audio": "<|audio_bos|><|AUDIO|><|audio_eos|>",
}


def ovis_prompt(content: str, instruction: str = OVIS_INSTRUCTION) -> str:
    return (
        f"<|im_start|>system\n{instruction}<|im_end|>\n<|im_start|>user\n{content}<|im_end|>\n"
        "<|im_start|>assistant\n<|endoftext|>"
    )


class OvisOmniEncoder(SentenceTransformerEncoder):
    """Qwen2.5-Omni thinker, last non-padding token of the final hidden state."""

    def __init__(self, *, batch_size: int = 8, legacy: bool = False) -> None:
        name = OVIS_LEGACY if legacy else OVIS_LAST_TOKEN
        super().__init__(name, OVIS_MODEL_ID, batch_size=batch_size)
        self.legacy = legacy
        self.processor: Any = None

    def load(self) -> None:
        from huggingface_hub import snapshot_download
        from transformers import (
            Qwen2_5OmniConfig,
            Qwen2_5OmniProcessor,
            Qwen2_5OmniThinkerForConditionalGeneration,
        )

        root = (
            Path(snapshot_download(self.model_id, revision=OVIS_REVISION, local_files_only=True))
            / "model"
        )
        # Load only the thinker: the full Omni class insists on the talker's spk_dict.pt,
        # which this embedding checkpoint does not ship. Talker/token2wav weights are skipped.
        thinker, info = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            root,
            config=Qwen2_5OmniConfig.from_pretrained(root).thinker_config,
            dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            use_safetensors=True,
            key_mapping={r"^thinker\.": ""},
            output_loading_info=True,
        )
        if info["missing_keys"] or info["mismatched_keys"]:
            raise RuntimeError(f"Ovis thinker weights incomplete: {info}")
        self.model = thinker.cuda().eval()
        self.processor = Qwen2_5OmniProcessor.from_pretrained(root)
        self.processor.tokenizer.padding_side = "right"

    def unload(self) -> None:
        self.model = None
        self.processor = None
        free_cuda()

    @torch.inference_mode()
    def _embed(self, prompts: list[str], **media: Any) -> list[np.ndarray]:
        batch = self.processor(text=prompts, padding=True, return_tensors="pt", **media)
        batch = {k: v.cuda() if hasattr(v, "cuda") else v for k, v in batch.items()}
        out = self.model(**batch, output_hidden_states=True, use_cache=False)
        hidden = out.hidden_states[-1]
        mask = batch["attention_mask"]
        if self.legacy:
            # Reproduce the embeddings already stored under the historical cache key.
            last = mask.sum(dim=1) - 1
        else:
            # The processor can left-pad even if the tokenizer is set to right padding.
            positions = torch.arange(mask.shape[1], device=mask.device)
            last = (positions * mask).amax(dim=1)
        vec = hidden[torch.arange(hidden.shape[0], device=hidden.device), last].float()
        vec = torch.nn.functional.normalize(vec, dim=-1)
        return [v for v in vec.cpu().numpy()]

    def encode_chunk(self, kind: str, inputs: list[Any]) -> list[np.ndarray]:
        if kind == "audio_native":
            return self.encode_native_audio(inputs)
        out: list[np.ndarray] = []
        # Pages run one at a time: the shipped 12.8 MP budget makes a batch of 8 pages OOM.
        step = 1 if kind in ("video", "page") else self.batch_size
        for start in range(0, len(inputs), step):
            part = inputs[start : start + step]
            if kind in ("image", "page"):
                out += self._embed([ovis_prompt(OVIS_PLACEHOLDER[kind])] * len(part), images=part)
            elif kind == "video":
                frames, duration, _ = part[0]
                arr = np.stack([np.asarray(f) for f in frames])
                out += self._embed(
                    [ovis_prompt(OVIS_PLACEHOLDER["video"])],
                    videos=[arr],
                    fps=len(frames) / max(duration, 1e-3),
                    do_sample_frames=False,
                )
            else:
                out += self._embed([ovis_prompt(t) for t in part])
        return out

    def encode_native_audio(
        self, inputs: list[np.ndarray], *, query_text: str = ""
    ) -> list[np.ndarray]:
        prompt = ovis_prompt(OVIS_PLACEHOLDER["audio"] + query_text)
        out = []
        for start in range(0, len(inputs), self.batch_size):
            part = inputs[start : start + self.batch_size]
            out.extend(self._embed([prompt] * len(part), audio=part, sampling_rate=16000))
        return out

    def encode_queries(self, queries: Sequence[str]) -> list[Any]:
        reps: list[np.ndarray] = []
        for start in range(0, len(queries), self.batch_size):
            reps += self._embed([ovis_prompt(q) for q in queries[start : start + self.batch_size]])
        return reps


class OmniEVIEMeanHighD(LiveEncoder):
    """Mean of the unit-normalized 2048D OmniEVIE token vectors of one item."""

    name = "omnievie-4b-mean2048"
    model_id = "tencent/OmniEVIE-4B"

    def __init__(self) -> None:
        self.backend: Any = None

    def load(self) -> None:
        from media_index.omnievie_backend import OmniEVIE4BBackend

        self.backend = OmniEVIE4BBackend(head_dim=2048, max_batch_size=8)
        self.backend._ensure_loaded("gpu")

    def unload(self) -> None:
        self.backend.unload_gpu()
        self.backend = None
        free_cuda()

    @staticmethod
    def _mean(tokens: Any) -> NDArray[np.float32]:
        import torch.nn.functional as F

        v = F.normalize(tokens.float(), dim=-1).mean(dim=0)
        return cast(NDArray[np.float32], F.normalize(v, dim=0).cpu().numpy().astype(np.float32))

    def encode_chunk(self, kind: str, inputs: list[Any]) -> list[np.ndarray]:
        if kind in ("image", "page"):
            pairs = self.backend._image_token_batches(inputs, device="gpu")
            return [self._mean(tokens) for tokens, _ in pairs]
        if kind == "video":
            model = self.backend._ensure_loaded("gpu")
            out = []
            for frames, _, times in inputs:
                grouped: dict[int, list[Any]] = {}
                for frame, t in zip(frames, times, strict=True):
                    grouped.setdefault(int(t // 60.0), []).append(frame)
                parts = [model.video_tokens(grouped[k])[0] for k in sorted(grouped)]
                out.append(self._mean(torch.cat(parts)))
            return out
        return [self._mean(torch.from_numpy(t)) for t in self.backend.text_token_vectors(inputs)]


def make_encoder(name: str) -> LiveEncoder:
    if name == "omnievie-4b":
        return OmniEVIEEncoder()
    if name == OMNIEVIE_TOK1024:
        # media-index#66: the checkpoint's own processor cap (~1,024 visual tokens per image).
        return OmniEVIEEncoder(max_image_tokens=1024, name=OMNIEVIE_TOK1024)
    if name == "wemm-4b":
        return SentenceTransformerEncoder("wemm-4b", "tencent/WeMM-Embedding-4B")
    if name == "qwen3-vl-2b":
        return SentenceTransformerEncoder(
            "qwen3-vl-2b", "Qwen/Qwen3-VL-Embedding-2B", frame_metadata=True
        )
    if name in (OVIS_LEGACY, OVIS_LAST_TOKEN):
        return OvisOmniEncoder(legacy=name == OVIS_LEGACY)
    raise ValueError(f"unknown encoder {name!r}")


ENCODER_NAMES = ("omnievie-4b", "wemm-4b", OVIS_LEGACY, "qwen3-vl-2b")
