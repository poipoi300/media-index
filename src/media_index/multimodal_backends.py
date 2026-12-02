"""Multi-vector retrieval backends (OmniEVIE-4B, WeMM-4B, Ovis-Omni-3B, Qwen3-VL-2B)
and hybrid retrieval + layout backend composition."""

from __future__ import annotations

import hashlib
import importlib.util
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np

from media_index.backend import EmbeddingBackend, StubImageBackend
from media_index.multivector import (
    DEFAULT_MAX_CENTROIDS,
    DEFAULT_MV_DIM,
    MultiVectorRecord,
    bucket_by_token_length,
    compress_token_vectors,
    l2_normalize_rows,
    muvera_fde,
    normalized_maxsim,
)
from media_index.protocol import DeviceUsed, PoolMode, make_layout_space_id

QueryTarget = Literal["general", "video"]
LayoutProjectionMode = Literal["mu_avg", "mean_2048d", "muvera_fde"]


@dataclass(frozen=True, slots=True)
class ModelCandidateSpec:
    """Metadata for one Apache-2.0 multimodal embedding candidate in the #2 bakeoff."""

    short_name: str
    model_id: str
    license: str
    representation: Literal["multi_vector_int8", "single_vector"]
    dim: int
    supports_native_audio: bool
    supports_localization: bool
    estimated_vram_mib: int
    notes: str


MODEL_CANDIDATES: tuple[ModelCandidateSpec, ...] = (
    ModelCandidateSpec(
        short_name="omnievie-4b",
        model_id="tencent/OmniEVIE-4B",
        license="Apache-2.0",
        representation="multi_vector_int8",
        dim=64,
        supports_native_audio=False,
        supports_localization=True,
        estimated_vram_mib=10240,
        notes=(
            "Multi-vector late interaction (ST-HAC K<=128 x d=64 int8 + 1-bit + 64D mean "
            "<=9,472 B); native page box & video span localization; zero native audio."
        ),
    ),
    ModelCandidateSpec(
        short_name="wemm-4b",
        model_id="tencent/WeMM-Embedding-4B",
        license="Apache-2.0",
        representation="single_vector",
        dim=2560,
        supports_native_audio=False,
        supports_localization=False,
        estimated_vram_mib=10240,
        notes=(
            "Qwen3.5-4B single-vector MRL baseline; reference single-vector model for "
            "Spatial Renderer 3D PCA."
        ),
    ),
    ModelCandidateSpec(
        short_name="ovis-omni-3b",
        model_id="ATH-MaaS/Ovis-Omni-Embedding-3B",
        license="Apache-2.0",
        representation="single_vector",
        dim=2048,
        supports_native_audio=True,
        supports_localization=False,
        estimated_vram_mib=8192,
        notes=(
            "Qwen2.5-Omni-3B elastic 128-2048D single-vector baseline with native audio support."
        ),
    ),
    ModelCandidateSpec(
        short_name="qwen3-vl-2b",
        model_id="Qwen/Qwen3-VL-Embedding-2B",
        license="Apache-2.0",
        representation="single_vector",
        dim=1536,
        supports_native_audio=False,
        supports_localization=False,
        estimated_vram_mib=5120,
        notes="Lightweight single-vector visual-language reference baseline.",
    ),
)


class MultimodalRetrievalBackend(EmbeddingBackend, Protocol):
    """Extended contract supporting multi-vector indexing, localization, and layout vectors."""

    def encode_query(
        self,
        query: str,
        *,
        target: QueryTarget = "general",
        device: DeviceUsed = "cpu",
    ) -> np.ndarray: ...

    def encode_query_tokens(
        self,
        query: str,
        *,
        target: QueryTarget = "general",
        device: DeviceUsed = "cpu",
    ) -> np.ndarray: ...

    def encode_text_multi_vector(
        self,
        text: str,
        *,
        device: DeviceUsed = "cpu",
    ) -> MultiVectorRecord: ...

    def encode_video_segments(
        self,
        segments: Sequence[tuple[str, Sequence[bytes]]],
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "cpu",
    ) -> dict[str, np.ndarray]: ...

    def score_candidates(
        self,
        query: str,
        candidates: Mapping[str, MultiVectorRecord | np.ndarray],
        *,
        target: QueryTarget = "general",
        noise_floor: float = 0.0,
        device: DeviceUsed = "cpu",
    ) -> dict[str, float]: ...

    def localize_image(
        self,
        image_bytes: bytes,
        query: str,
        *,
        device: DeviceUsed = "cpu",
    ) -> tuple[float, float, float, float] | None: ...

    def localize_video(
        self,
        segment_frames: Sequence[tuple[float, float, Sequence[bytes]]],
        query: str,
        *,
        device: DeviceUsed = "cpu",
    ) -> tuple[float, float] | None: ...

    def layout_vector(
        self,
        item_bytes: bytes,
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "cpu",
    ) -> np.ndarray: ...

    def embed_layout_text(
        self,
        texts: Sequence[str],
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "cpu",
    ) -> np.ndarray: ...


def check_rtx5090_runtime() -> dict[str, Any]:
    """Inspect local CUDA/PyTorch/Transformers/Flash-Attn/Sentence-Transformers availability."""
    info: dict[str, Any] = {
        "torch_installed": importlib.util.find_spec("torch") is not None,
        "transformers_installed": importlib.util.find_spec("transformers") is not None,
        "sentence_transformers_installed": (
            importlib.util.find_spec("sentence_transformers") is not None
        ),
        "flash_attn_installed": importlib.util.find_spec("flash_attn") is not None,
        "cuda_available": False,
        "device_name": None,
        "compute_capability": None,
        "cuda_error": None,
    }
    if not info["torch_installed"]:
        return info
    import torch  # type: ignore[import-not-found]

    info["torch_version"] = str(getattr(torch, "__version__", "unknown"))
    try:
        avail = bool(torch.cuda.is_available())
        info["cuda_available"] = avail
        if avail:
            info["device_name"] = str(torch.cuda.get_device_name(0))
            cap = torch.cuda.get_device_capability(0)
            info["compute_capability"] = f"{cap[0]}.{cap[1]}"
    except Exception as exc:
        info["cuda_error"] = str(exc)
    return info


class MultiVectorStubBackend(StubImageBackend):
    """Deterministic multi-vector backend implementing OmniEVIE-style ST-HAC + MaxSim on CPU.

    Produces token matrices compressed via ST-HAC Ward clustering to ``<= 9,472 B/unit``
    (``K <= 128 x d = 64 int8`` + 1-bit signs + 64D fp32 mean), supports cross-modal
    ``target="video"`` query prefixes, and supports 3 layout projection modes
    (``mu_avg``, ``mean_2048d``, ``muvera_fde``) for testing the 4-way PCA gate.
    """

    VIDEO_QUERY_PREFIX = "Retrieve relevant video segment: "

    def __init__(
        self,
        *,
        dim: int = DEFAULT_MV_DIM,
        max_centroids: int = DEFAULT_MAX_CENTROIDS,
        model_id: str = "omnievie-4b-stub-v1",
        noise_floor: float = 0.0,
        layout_mode: LayoutProjectionMode = "mu_avg",
        peak_vram_mib: int = 0,
        simulate_gpu: bool = False,
    ) -> None:
        super().__init__(
            dim=dim,
            model_id=model_id,
            peak_vram_mib=peak_vram_mib,
            simulate_gpu=simulate_gpu,
        )
        self._representation = "multi_vector_int8"
        self._max_centroids = max_centroids
        self._noise_floor = noise_floor
        self._layout_mode = layout_mode

    def _token_vec(self, token: str) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        cleaned = token.strip().lower()
        if not cleaned:
            vec[0] = 1.0
            return vec
        # Deterministic sparse signed projection across token + character trigrams.
        grams = [cleaned] + [cleaned[i : i + 3] for i in range(max(0, len(cleaned) - 2))]
        for gram in grams:
            digest = hashlib.sha256(f"mv:{gram}".encode()).digest()
            idx = int.from_bytes(digest[:4], "little") % self._dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        return l2_normalize_rows(vec)

    def _text_to_token_matrix(self, text: str) -> np.ndarray:
        tokens = [tok for tok in text.strip().split() if tok]
        if not tokens:
            tokens = ["<empty>"]
        return np.stack([self._token_vec(tok) for tok in tokens], axis=0)

    def encode_query(
        self,
        query: str,
        *,
        target: QueryTarget = "general",
        device: DeviceUsed = "cpu",
    ) -> np.ndarray:
        return self.encode_query_tokens(query, target=target, device=device)

    def encode_query_tokens(
        self,
        query: str,
        *,
        target: QueryTarget = "general",
        device: DeviceUsed = "cpu",
    ) -> np.ndarray:
        self._touch_device(device)
        effective = (
            f"{self.VIDEO_QUERY_PREFIX}{query}"
            if target == "video" and not query.startswith(self.VIDEO_QUERY_PREFIX)
            else query
        )
        return self._text_to_token_matrix(effective)

    def encode_text_multi_vector(
        self,
        text: str,
        *,
        device: DeviceUsed = "cpu",
    ) -> MultiVectorRecord:
        self._touch_device(device)
        tokens = self._text_to_token_matrix(text)
        return compress_token_vectors(tokens, max_k=self._max_centroids, target_dim=self._dim)

    def encode_video_segments(
        self,
        segments: Sequence[tuple[str, Sequence[bytes]]],
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "cpu",
    ) -> dict[str, np.ndarray]:
        self._touch_device(device)
        # Bucket identical frame-count segments to mirror bit-exact same-length batching.
        batches = bucket_by_token_length(
            list(segments), lambda item: len(item[1]), max_batch_size=8
        )
        out: dict[str, np.ndarray] = {}
        for batch in batches:
            for seg_id, frames in batch:
                if not frames:
                    out[seg_id] = np.zeros(self._dim, dtype=np.float32)
                    continue
                frame_items = [(f"{seg_id}:{i}", raw) for i, raw in enumerate(frames)]
                vecs, _ = self.encode_image_bytes(frame_items, pool=pool, device=device)
                mat = np.stack([vecs[k] for k, _ in frame_items if k in vecs], axis=0)
                pooled = mat.max(axis=0) if pool == "max" else mat.mean(axis=0)
                out[seg_id] = l2_normalize_rows(pooled)
        return out

    def score_candidates(
        self,
        query: str,
        candidates: Mapping[str, MultiVectorRecord | np.ndarray],
        *,
        target: QueryTarget = "general",
        noise_floor: float | None = None,
        device: DeviceUsed = "cpu",
    ) -> dict[str, float]:
        q_tokens = self.encode_query_tokens(query, target=target, device=device)
        floor = self._noise_floor if noise_floor is None else noise_floor
        scores: dict[str, float] = {}
        for cid, rep in candidates.items():
            if isinstance(rep, MultiVectorRecord):
                doc_mat = rep.dequantized_centroids()
            else:
                doc_mat = np.asarray(rep, dtype=np.float32)
            scores[cid] = normalized_maxsim(q_tokens, doc_mat, noise_floor=floor)
        return scores

    def localize_image(
        self,
        image_bytes: bytes,
        query: str,
        *,
        device: DeviceUsed = "cpu",
    ) -> tuple[float, float, float, float] | None:
        self._touch_device(device)
        if not image_bytes or not query.strip():
            return None
        # Deterministic quadrant localization stub driven by query/image similarity.
        vecs, _ = self.encode_image_bytes([("q", image_bytes)], pool="mean", device=device)
        if "q" not in vecs:
            return None
        q_vec = self.encode_texts([query], pool="mean", device=device)[0]
        quad_scores = [
            float(np.dot(vecs["q"][i * 6 : (i + 1) * 6], q_vec[i * 6 : (i + 1) * 6]))
            for i in range(4)
        ]
        best_q = int(np.argmax(quad_scores))
        boxes = (
            (0.0, 0.0, 0.5, 0.5),
            (0.5, 0.0, 1.0, 0.5),
            (0.0, 0.5, 0.5, 1.0),
            (0.5, 0.5, 1.0, 1.0),
        )
        return boxes[best_q]

    def localize_video(
        self,
        segment_frames: Sequence[tuple[float, float, Sequence[bytes]]],
        query: str,
        *,
        device: DeviceUsed = "cpu",
    ) -> tuple[float, float] | None:
        self._touch_device(device)
        if not segment_frames or not query.strip():
            return None
        seg_inputs = [(str(i), frames) for i, (_, _, frames) in enumerate(segment_frames)]
        seg_vecs = self.encode_video_segments(seg_inputs, device=device)
        q_vec = self.encode_texts([query], device=device)[0]
        best_idx = max(
            range(len(segment_frames)),
            key=lambda i: float(np.dot(seg_vecs[str(i)], q_vec)),
        )
        start_s, end_s, _ = segment_frames[best_idx]
        return (start_s, end_s)

    def layout_vector(
        self,
        item_bytes: bytes,
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "cpu",
    ) -> np.ndarray:
        vecs, _ = self.encode_image_bytes([("item", item_bytes)], pool=pool, device=device)
        base = vecs["item"]
        if self._layout_mode == "muvera_fde":
            rec = compress_token_vectors(
                np.stack([base, np.roll(base, 1)], axis=0), max_k=self._max_centroids
            )
            return muvera_fde(rec.dequantized_centroids(), num_repetitions=2, num_simhash_bits=3)
        return base

    def embed_layout_text(
        self,
        texts: Sequence[str],
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "cpu",
    ) -> np.ndarray:
        return self.encode_texts(texts, pool=pool, device=device)


class OmniEVIE4BBackend:
    """Production runtime adapter for ``tencent/OmniEVIE-4B`` via sentence-transformers/torch.

    Lazy-loads weights on first inference call so importing or initializing under CPU-only
    or broken-CUDA conditions never crashes until GPU weights are actually requested.
    """

    VIDEO_QUERY_PREFIX = "Retrieve relevant video segment: "

    def __init__(
        self,
        *,
        model_id: str = "tencent/OmniEVIE-4B",
        max_centroids: int = DEFAULT_MAX_CENTROIDS,
        peak_vram_mib: int = 10240,
        noise_floor: float = 0.15,
        allow_gpu: bool = True,
        batch_size: int = 8,
    ) -> None:
        self._model_id = model_id
        self._max_centroids = max_centroids
        self._peak_vram_mib = peak_vram_mib
        self._noise_floor = noise_floor
        self._allow_gpu = allow_gpu
        self._batch_size = max(1, int(batch_size))
        self._dim = DEFAULT_MV_DIM
        self._representation = "multi_vector_int8"
        self._preprocess_version = "omnievie-v1"
        self._model: Any = None
        self._device_loaded: DeviceUsed | None = None

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def representation(self) -> str:
        return self._representation

    @property
    def preprocess_version(self) -> str:
        return self._preprocess_version

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def peak_vram_mib(self) -> int:
        return self._peak_vram_mib

    @property
    def supports_gpu(self) -> bool:
        if not self._allow_gpu:
            return False
        return bool(check_rtx5090_runtime()["cuda_available"])

    @property
    def gpu_resident(self) -> bool:
        return self._model is not None and self._device_loaded == "gpu"

    def layout_space_id(self, pool: PoolMode = "mean") -> str:
        return make_layout_space_id(
            self._model_id, self._representation, self._preprocess_version, pool
        )

    def _ensure_loaded(self, device: DeviceUsed) -> Any:
        if self._model is not None and self._device_loaded == device:
            return self._model
        runtime = check_rtx5090_runtime()
        if not runtime["torch_installed"]:
            raise RuntimeError("PyTorch is required to load tencent/OmniEVIE-4B")
        if device == "gpu" and not runtime["cuda_available"]:
            raise RuntimeError(
                f"CUDA unavailable for OmniEVIE-4B (cuda_error={runtime['cuda_error']!r})"
            )
        if not runtime["sentence_transformers_installed"]:
            raise RuntimeError(
                "sentence-transformers>=6.3.0 is required for OmniEVIE-4B MultiVectorEncoder"
            )
        import torch
        from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

        target_device = "cuda" if device == "gpu" else "cpu"
        kwargs: dict[str, Any] = {"trust_remote_code": True}
        if device == "gpu":
            kwargs["model_kwargs"] = {
                "torch_dtype": torch.bfloat16,
                "attn_implementation": (
                    "flash_attention_2" if runtime["flash_attn_installed"] else "sdpa"
                ),
            }
        self._model = SentenceTransformer(self._model_id, device=target_device, **kwargs)
        self._device_loaded = device
        return self._model

    def unload_gpu(self) -> None:
        if self._model is not None and self._device_loaded == "gpu":
            self._model = None
            self._device_loaded = None
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def encode_query_tokens(
        self,
        query: str,
        *,
        target: QueryTarget = "general",
        device: DeviceUsed = "cpu",
    ) -> np.ndarray:
        model = self._ensure_loaded(device)
        text = f"{self.VIDEO_QUERY_PREFIX}{query}" if target == "video" else query
        raw = model.encode([text], convert_to_numpy=True)[0]
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        return l2_normalize_rows(arr[:, : self._dim])

    def encode_text_multi_vector(
        self,
        text: str,
        *,
        device: DeviceUsed = "cpu",
    ) -> MultiVectorRecord:
        model = self._ensure_loaded(device)
        raw = model.encode([text], convert_to_numpy=True)[0]
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        return compress_token_vectors(arr, max_k=self._max_centroids, target_dim=self._dim)

    def encode_texts(
        self,
        texts: Sequence[str],
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "cpu",
    ) -> np.ndarray:
        _ = pool
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        rows = [self.encode_text_multi_vector(t, device=device).mean_f32 for t in texts]
        return np.stack(rows, axis=0)

    def encode_image_bytes(
        self,
        items: Sequence[tuple[str, bytes]],
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "cpu",
    ) -> tuple[dict[str, np.ndarray], dict[str, str]]:
        import io

        from PIL import Image

        _ = pool
        model = self._ensure_loaded(device)
        vectors: dict[str, np.ndarray] = {}
        errors: dict[str, str] = {}
        decoded: list[tuple[str, Image.Image]] = []
        for key, raw in items:
            try:
                img = Image.open(io.BytesIO(raw)).convert("RGB")
                decoded.append((key, img))
            except Exception as exc:
                errors[key] = str(exc)

        # Bucket identical-resolution images for bit-exact batch_size > 1 forward passes.
        batches = bucket_by_token_length(
            decoded,
            lambda pair: pair[1].width * 100000 + pair[1].height,
            max_batch_size=self._batch_size,
        )
        for batch in batches:
            imgs = [img for _, img in batch]
            embs = model.encode(imgs, batch_size=len(imgs), convert_to_numpy=True)
            for (key, img), raw_emb in zip(batch, embs, strict=True):
                arr = np.asarray(raw_emb, dtype=np.float32)
                rec = compress_token_vectors(arr, max_k=self._max_centroids, target_dim=self._dim)
                vectors[key] = rec.mean_f32
                img.close()
        return vectors, errors

    def score_texts_against_vectors(
        self,
        vectors_by_path: Mapping[str, np.ndarray],
        texts: Sequence[str],
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "cpu",
    ) -> tuple[str, dict[str, list[float]]]:
        q_vecs = self.encode_texts(texts, pool=pool, device=device)
        scores: dict[str, list[float]] = {}
        for path, vec in vectors_by_path.items():
            if not texts:
                scores[path] = []
                continue
            dots = q_vecs @ np.asarray(vec, dtype=np.float32)
            normed = np.clip((dots + 1.0) * 0.5, 0.0, 1.0)
            scores[path] = [round(float(x), 6) for x in normed.tolist()]
        return "maxsim", scores


class HybridLayoutRetrievalBackend:
    """Compose a multi-vector retrieval backend with a dedicated single-vector layout backend.

    When the PCA decision gate favors a dedicated single-vector model (e.g. WeMM-Embedding-4B
    or Qwen3-VL-Embedding-2B) for 3D spatial layouts, this wrapper exposes one unified
    ``EmbeddingBackend`` contract to ``MediaIndexer``:
      - Layout vectors (`encode_image_bytes`, `encode_texts`, `vectors`) use ``layout_backend``.
      - Multi-vector unit representations (`encode_text_multi_vector`, `encode_query_tokens`,
        `score_texts_against_vectors`) use ``retrieval_backend``.
    """

    def __init__(
        self,
        *,
        retrieval_backend: EmbeddingBackend,
        layout_backend: EmbeddingBackend,
    ) -> None:
        self.retrieval_backend = retrieval_backend
        self.layout_backend = layout_backend

    @property
    def model_id(self) -> str:
        return f"{self.retrieval_backend.model_id}+{self.layout_backend.model_id}"

    @property
    def representation(self) -> str:
        return (
            f"hybrid:{self.retrieval_backend.representation}+{self.layout_backend.representation}"
        )

    @property
    def preprocess_version(self) -> str:
        return self.layout_backend.preprocess_version

    @property
    def dim(self) -> int:
        return self.layout_backend.dim

    @property
    def peak_vram_mib(self) -> int:
        return max(self.retrieval_backend.peak_vram_mib, self.layout_backend.peak_vram_mib)

    @property
    def supports_gpu(self) -> bool:
        return self.retrieval_backend.supports_gpu or self.layout_backend.supports_gpu

    @property
    def gpu_resident(self) -> bool:
        return self.retrieval_backend.gpu_resident or self.layout_backend.gpu_resident

    def layout_space_id(self, pool: PoolMode = "mean") -> str:
        return self.layout_backend.layout_space_id(pool)

    def encode_image_bytes(
        self,
        items: Sequence[tuple[str, bytes]],
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "cpu",
    ) -> tuple[dict[str, np.ndarray], dict[str, str]]:
        return self.layout_backend.encode_image_bytes(items, pool=pool, device=device)

    def encode_texts(
        self,
        texts: Sequence[str],
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "cpu",
    ) -> np.ndarray:
        return self.layout_backend.encode_texts(texts, pool=pool, device=device)

    def encode_text_multi_vector(
        self,
        text: str,
        *,
        device: DeviceUsed = "cpu",
    ) -> MultiVectorRecord:
        fn = getattr(self.retrieval_backend, "encode_text_multi_vector", None)
        if callable(fn):
            res: MultiVectorRecord = fn(text, device=device)
            return res
        vec = self.retrieval_backend.encode_texts([text], device=device)[0]
        return compress_token_vectors(vec[None, :], target_dim=DEFAULT_MV_DIM)

    def encode_query_tokens(
        self,
        query: str,
        *,
        target: QueryTarget = "general",
        device: DeviceUsed = "cpu",
    ) -> np.ndarray:
        fn = getattr(self.retrieval_backend, "encode_query_tokens", None)
        if callable(fn):
            res: np.ndarray = fn(query, target=target, device=device)
            return res
        return self.retrieval_backend.encode_texts([query], device=device)

    def score_texts_against_vectors(
        self,
        vectors_by_path: Mapping[str, np.ndarray],
        texts: Sequence[str],
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "cpu",
    ) -> tuple[str, dict[str, list[float]]]:
        return self.layout_backend.score_texts_against_vectors(
            vectors_by_path, texts, pool=pool, device=device
        )

    def unload_gpu(self) -> None:
        self.retrieval_backend.unload_gpu()
        self.layout_backend.unload_gpu()
