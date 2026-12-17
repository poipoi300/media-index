"""``tencent/OmniEVIE-4B`` runtime adapter built on the official ``omnievie`` package.

The official encoder runs one forward pass per item because left padding perturbs the
causal Qwen3.5 linear-attention (Gated DeltaNet) layers. This adapter keeps the official
prompts, ST-HAC pooling and query gate, but batches forward passes:

- Text windows are sorted by token length and **right-padded**. Transformers zeroes padded
  positions before every linear-attention layer and those layers (and their causal conv)
  only look backwards, so trailing pads cannot reach real tokens; the bidirectional
  full-attention layers mask pads out. ``tests/test_omnievie_gpu.py`` checks this on real
  weights against the official ``batch_size=1`` path.
- Images and video segments are bucketed by identical input geometry, so every batch has
  one token length and needs no padding at all.
"""

from __future__ import annotations

import itertools
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from media_index.imaging import open_image_for_embedding
from media_index.multimodal_backends import QueryTarget, check_rtx5090_runtime
from media_index.multivector import (
    DEFAULT_MV_DIM,
    MultiVectorRecord,
    bucket_by_token_length,
    record_from_unit_vectors,
)
from media_index.protocol import DeviceUsed, PoolMode, make_layout_space_id
from media_index.transformers_backend import composite_to_rgb

DEFAULT_OMNIEVIE_MODEL_ID = "tencent/OmniEVIE-4B"
TEXT_WINDOW_CHUNKS = 8  # matches omnievie.encoder.TEXT_WINDOW_CHUNKS (about 1K tokens)
DEFAULT_OMNIEVIE_BATCH_SIZE = 8
DEFAULT_OMNIEVIE_PEAK_VRAM_MIB = 12288
# Empirically measured on RTX 5090 (bf16 weights ~8,765 MiB + active CUDA context ~648 MiB
# + ~315 MiB driver margin = 9,728 MiB; ~0.305 MiB/token live activations + up to ~0.32 MiB/token
# mixed-shape PyTorch caching-allocator retention, padded to 0.80 MiB/token for diverse shapes).
OMNIEVIE_BASE_VRAM_MIB = 9728
OMNIEVIE_VISUAL_MIB_PER_TOKEN = 0.80


def image_batch_token_budget(peak_vram_mib: int, *, max_batch_tokens: int = 16384) -> int:
    """Visual token budget per forward pass derived from ``peak_vram_mib``.

    ``max_batch_tokens`` acts as an upper ceiling; when ``peak_vram_mib`` is at or below
    ``OMNIEVIE_BASE_VRAM_MIB`` the budget floors at ``1`` (so ``_image_batch_limit`` runs
    one image at a time).
    """
    cap = max(1, int(max_batch_tokens))
    headroom_mib = max(0, int(peak_vram_mib) - OMNIEVIE_BASE_VRAM_MIB)
    vram_budget = int(headroom_mib / OMNIEVIE_VISUAL_MIB_PER_TOKEN)
    return max(1, min(cap, vram_budget))


def runtime_unavailable_reason() -> str | None:
    """Why this process cannot run OmniEVIE-4B, or None. Imports ``omnievie`` and flash-attn
    (no weights), so a missing package or a flash-attn build that does not match torch shows
    here at startup instead of failing every file later."""
    import importlib

    for module in ("omnievie", "flash_attn"):
        try:
            importlib.import_module(module)
        except (ImportError, OSError) as exc:
            return (
                f"cannot import {module} ({exc}); install the `omnievie` extra with the "
                "flash-attn wheel matching your torch build (evals/README.md 'GPU environment')"
            )
    runtime = check_rtx5090_runtime()
    if not runtime["cuda_available"]:
        return f"CUDA is unavailable (cuda_error={runtime.get('cuda_error')!r})"
    return None


@dataclass(frozen=True, slots=True)
class EncodedQueryTokens:
    """Query token vectors plus the learned query-gate weights (sum to ``L``)."""

    vectors: np.ndarray  # (L, dim) float32 unit rows
    weights: np.ndarray  # (L,) float32


def _length_sorted_batches(
    lengths: Sequence[int], *, max_batch_size: int, max_batch_tokens: int
) -> list[list[int]]:
    """Group indices by ascending length so each right-padded batch wastes little compute."""
    order = sorted(range(len(lengths)), key=lambda i: (lengths[i], i))
    batches: list[list[int]] = []
    current: list[int] = []
    for idx in order:
        longest = lengths[idx]  # ascending order: the newest item is the longest
        if current and (
            len(current) >= max_batch_size or (len(current) + 1) * longest > max_batch_tokens
        ):
            batches.append(current)
            current = []
        current.append(idx)
    if current:
        batches.append(current)
    return batches


class OmniEVIE4BBackend:
    """Multi-vector OmniEVIE-4B backend (``K <= 128 x d = 64`` int8 records + query gate).

    Weights load lazily on first use so constructing the backend never touches CUDA.
    ``encode_texts`` / ``encode_image_bytes`` return the 64D ``mu_avg`` vector so the class
    also satisfies the single-vector ``EmbeddingBackend`` contract; retrieval uses the
    multi-vector methods.
    """

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_OMNIEVIE_MODEL_ID,
        head_dim: int = DEFAULT_MV_DIM,
        max_batch_size: int = DEFAULT_OMNIEVIE_BATCH_SIZE,
        max_batch_tokens: int = 16384,
        max_image_tokens: int = 4096,
        peak_vram_mib: int = DEFAULT_OMNIEVIE_PEAK_VRAM_MIB,
        allow_gpu: bool = True,
        local_files_only: bool = False,
    ) -> None:
        """Configure OmniEVIE-4B batching and VRAM budget.

        ``peak_vram_mib`` bounds the visual/page batch token budget via
        :func:`image_batch_token_budget` (with ``max_batch_tokens`` as the upper ceiling).
        Text batches in :meth:`text_token_vectors` continue using ``max_batch_tokens`` directly.
        ``local_files_only`` loads a Hub ID from the local cache and fails if it is not there.
        """
        self._model_id = model_id
        self._head_dim = int(head_dim)
        self._max_batch_size = max(1, int(max_batch_size))
        self._max_batch_tokens = max(1, int(max_batch_tokens))
        self._max_image_tokens = max(1, int(max_image_tokens))
        self._peak_vram_mib = max(0, int(peak_vram_mib))
        self._allow_gpu = allow_gpu
        self._local_files_only = local_files_only
        self._model: Any = None
        self._gate: Any = None
        self._device_loaded: DeviceUsed | None = None
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ contract properties

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def representation(self) -> str:
        return "multi_vector_int8"

    @property
    def supports_text(self) -> bool:
        return True

    @property
    def preprocess_version(self) -> str:
        return f"omnievie-v1-d{self._head_dim}"

    @property
    def dim(self) -> int:
        return self._head_dim

    @property
    def peak_vram_mib(self) -> int:
        return self._peak_vram_mib

    @property
    def supports_cpu(self) -> bool:
        """The official encoder needs CUDA (flash-attn), so the daemon never falls back to CPU."""
        return False

    @property
    def supports_gpu(self) -> bool:
        return self._allow_gpu and bool(check_rtx5090_runtime()["cuda_available"])

    @property
    def gpu_resident(self) -> bool:
        return self._model is not None and self._device_loaded == "gpu"

    @property
    def cpu_resident(self) -> bool:
        return self._model is not None and self._device_loaded == "cpu"

    def layout_space_id(self, pool: PoolMode = "mean") -> str:
        return make_layout_space_id(
            self._model_id, self.representation, self.preprocess_version, pool
        )

    # ------------------------------------------------------------------ loading

    def _ensure_loaded(self, device: DeviceUsed) -> Any:
        with self._lock:
            if self._model is not None and self._device_loaded == device:
                return self._model
            if device != "gpu":
                raise RuntimeError(
                    "OmniEVIE-4B requires CUDA (the official encoder hard-requires flash-attn)"
                )
            runtime = check_rtx5090_runtime()
            if not runtime["cuda_available"]:
                raise RuntimeError(
                    f"CUDA unavailable for OmniEVIE-4B (cuda_error={runtime['cuda_error']!r})"
                )
            from omnievie import OmniEVIE, QueryGate  # type: ignore[import-not-found]

            source = self._checkpoint_source()
            self._model = OmniEVIE.from_pretrained(
                source,
                head_dim=self._head_dim,
                max_image_tokens=self._max_image_tokens,
                device="cuda",
            )
            self._gate = QueryGate.from_pretrained(source)
            self._device_loaded = device
            return self._model

    def _checkpoint_source(self) -> str:
        """Where to load from: the model ID, or its cached snapshot with ``local_files_only``.

        The official loaders take a Hub ID or a local directory, but no offline flag. The
        snapshot is found through its cached config: ``snapshot_download`` would refuse a
        cache that lacks repo files the loaders never fetch, such as the README figures.
        """
        if not self._local_files_only or Path(self._model_id).is_dir():
            return self._model_id
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

        return str(
            Path(hf_hub_download(self._model_id, "config.json", local_files_only=True)).parent
        )

    def unload_gpu(self) -> None:
        with self._lock:
            if self._model is None:
                return
            self._model = None
            self._gate = None
            self._device_loaded = None
            import torch  # type: ignore[import-not-found]

            torch.cuda.empty_cache()

    # ------------------------------------------------------------------ batched forward passes

    def text_token_vectors(
        self, texts: Sequence[str], *, device: DeviceUsed = "gpu"
    ) -> list[np.ndarray]:
        """Per-token unit vectors for text documents/queries via right-padded batches."""
        if not texts:
            return []
        model = self._ensure_loaded(device)
        from omnievie import prompts

        suffix = prompts.AUG_TOKEN * prompts.AUG_COUNT
        full = [(t if t and t.strip() else " ") + suffix for t in texts]
        tokenizer = model.processor.tokenizer
        with self._lock:  # the fast tokenizer's padding state is shared
            lengths = [len(ids) for ids in tokenizer(full)["input_ids"]]
        out: list[np.ndarray | None] = [None] * len(full)
        for batch in _length_sorted_batches(
            lengths, max_batch_size=self._max_batch_size, max_batch_tokens=self._max_batch_tokens
        ):
            with self._lock:
                previous_side = tokenizer.padding_side
                tokenizer.padding_side = "right"
                try:
                    enc = model.processor.processor(
                        text=[full[i] for i in batch], padding="longest", return_tensors="pt"
                    )
                finally:
                    tokenizer.padding_side = previous_side
                emb = model._run(enc)
            mask = enc["attention_mask"].bool()
            for row, idx in enumerate(batch):
                out[idx] = emb[row][mask[row]].numpy()
        return [arr for arr in out if arr is not None]

    def _image_batch_limit(self, width: int, height: int) -> int:
        """Images per forward pass so a bucket stays within the VRAM-derived token budget.

        Visual tokens are bounded by one per 32x32 px after the processor's resize, capped at
        ``max_image_tokens``. The effective token budget is
        ``image_batch_token_budget(self._peak_vram_mib, max_batch_tokens=self._max_batch_tokens)``:
        at the default ``peak_vram_mib=12288`` (3,200 visual tokens), small photos (e.g. 500x375,
        192 tokens) keep full ``max_batch_size=8`` batching while rendered document pages
        (2,700-4,096 tokens) run one at a time to stay inside the VRAM budget across mixed page
        sizes. Higher ``peak_vram_mib`` budgets scale page batches up toward ``max_batch_tokens``.
        """
        tokens = min(self._max_image_tokens, -(-width // 32) * -(-height // 32))
        budget = image_batch_token_budget(
            self._peak_vram_mib, max_batch_tokens=self._max_batch_tokens
        )
        return max(1, min(self._max_batch_size, budget // max(1, tokens)))

    def _image_token_batches(
        self, images: Sequence[Image.Image], *, device: DeviceUsed
    ) -> list[tuple[Any, list[int]]]:
        """Run same-size images together (identical token counts, no padding)."""
        model = self._ensure_loaded(device)
        indexed = list(enumerate(images))
        results: list[tuple[Any, list[int]] | None] = [None] * len(images)
        batches = [
            group[i : i + limit]
            for group in bucket_by_token_length(
                indexed,
                lambda pair: pair[1].width * 100_003 + pair[1].height,
                max_batch_size=len(indexed),
            )
            for limit in [self._image_batch_limit(group[0][1].width, group[0][1].height)]
            for i in range(0, len(group), limit)
        ]
        for batch in batches:
            with self._lock:
                enc = model.processor.document_images([img for _, img in batch])
                emb = model._run(enc)
            image_token = model.processor.image_token_id
            for row, (idx, _) in enumerate(batch):
                keep = enc["attention_mask"][row].bool()
                ids = enc["input_ids"][row][keep]
                tokens = emb[row][keep][ids == image_token]
                grid = [int(v) for v in enc["image_grid_thw"][row].tolist()]
                if tokens.shape[0] != (grid[1] // 2) * (grid[2] // 2):
                    raise RuntimeError(f"visual token count does not match grid {grid}")
                results[idx] = (tokens.contiguous(), grid)
        return [r for r in results if r is not None]

    # ------------------------------------------------------------------ documents

    def encode_texts_multi_vector(
        self, texts: Sequence[str], *, device: DeviceUsed = "gpu"
    ) -> list[MultiVectorRecord]:
        """Text documents -> ST-HAC compressed records (official chunking and pooling)."""
        if not texts:
            return []
        model = self._ensure_loaded(device)
        import torch.nn.functional as F  # type: ignore[import-not-found]
        from omnievie import media, pooling

        windows_per_doc: list[list[str]] = []
        for text in texts:
            with self._lock:  # shares the tokenizer with the padded batches
                chunks = media.chunk_text(text, model.tokenizer)
            windows_per_doc.append(
                [
                    " ".join(chunks[i : i + TEXT_WINDOW_CHUNKS])
                    for i in range(0, len(chunks), TEXT_WINDOW_CHUNKS)
                ]
            )
        flat = list(itertools.chain.from_iterable(windows_per_doc))
        token_sets = iter(self.text_token_vectors(flat, device=device))
        import torch

        records: list[MultiVectorRecord] = []
        for windows in windows_per_doc:
            parts = [
                pooling.text_window(F.normalize(torch.from_numpy(next(token_sets)), dim=-1))
                for _ in windows
            ]
            records.append(record_from_unit_vectors(pooling.merge(parts).numpy()))
        return records

    def encode_text_multi_vector(
        self, text: str, *, device: DeviceUsed = "gpu"
    ) -> MultiVectorRecord:
        return self.encode_texts_multi_vector([text], device=device)[0]

    def encode_images_multi_vector(
        self, images: Sequence[Image.Image], *, device: DeviceUsed = "gpu"
    ) -> list[MultiVectorRecord]:
        """Photos, screenshots or rendered pages -> ST-HAC compressed records."""
        from omnievie import pooling

        rgb = [composite_to_rgb(img) for img in images]
        return [
            record_from_unit_vectors(pooling.image(tokens, grid).numpy())
            for tokens, grid in self._image_token_batches(rgb, device=device)
        ]

    def encode_video_multi_vector(
        self, segments: Sequence[Sequence[Image.Image]], *, device: DeviceUsed = "gpu"
    ) -> MultiVectorRecord:
        """Frames of each <= 60 s segment of one video -> one merged ST-HAC record."""
        model = self._ensure_loaded(device)
        from omnievie import pooling

        parts = []
        for frames in segments:
            if not frames:
                continue
            with self._lock:
                tokens, grids = model.video_tokens([f.convert("RGB") for f in frames])
            parts.append(pooling.video_segment(tokens, grids))
        if not parts:
            raise ValueError("video has no decodable frames")
        return record_from_unit_vectors(pooling.merge(parts).numpy())

    # ------------------------------------------------------------------ queries

    def encode_query_with_weights(
        self, query: str, *, target: QueryTarget = "general", device: DeviceUsed = "gpu"
    ) -> EncodedQueryTokens:
        """Text query -> token vectors and query-gate weights (official prompts)."""
        model = self._ensure_loaded(device)
        with self._lock:
            encoded = model.encode_query(
                text=query, target="video" if target == "video" else "image"
            )
            weights = self._gate.weights(
                encoded.vectors, encoded.vision_mask, encoded.aug_mask, encoded.has_text
            )
        return EncodedQueryTokens(
            vectors=encoded.vectors.numpy().astype(np.float32),
            weights=weights.numpy().astype(np.float32),
        )

    def encode_query_tokens(
        self, query: str, *, target: QueryTarget = "general", device: DeviceUsed = "gpu"
    ) -> np.ndarray:
        return self.encode_query_with_weights(query, target=target, device=device).vectors

    def encode_query(
        self, query: str, *, target: QueryTarget = "general", device: DeviceUsed = "gpu"
    ) -> np.ndarray:
        return self.encode_query_tokens(query, target=target, device=device)

    # ------------------------------------------------------------------ single-vector contract

    def encode_texts(
        self,
        texts: Sequence[str],
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "gpu",
        instruction: str | None = None,
    ) -> np.ndarray:
        _ = pool, instruction
        if not texts:
            return np.zeros((0, self._head_dim), dtype=np.float32)
        return np.stack([r.mean_f32 for r in self.encode_texts_multi_vector(texts, device=device)])

    def encode_image_bytes(
        self,
        items: Sequence[tuple[str, bytes]],
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "gpu",
    ) -> tuple[dict[str, np.ndarray], dict[str, str]]:
        _ = pool
        records, errors = self.encode_image_bytes_with_records(items, device=device)
        return {key: rec.mean_f32 for key, rec in records.items()}, errors

    def encode_image_bytes_with_records(
        self, items: Sequence[tuple[str, bytes]], *, device: DeviceUsed = "gpu"
    ) -> tuple[dict[str, MultiVectorRecord], dict[str, str]]:
        """One pass over raw images: each record, whose ``mean_f32`` is the file vector."""
        errors: dict[str, str] = {}
        decoded: list[tuple[str, Image.Image]] = []
        for key, raw in items:
            try:
                with open_image_for_embedding(raw) as img:
                    decoded.append((key, composite_to_rgb(img)))
            except Exception as exc:
                errors[key] = str(exc)
        records = self.encode_images_multi_vector([img for _, img in decoded], device=device)
        return {key: rec for (key, _), rec in zip(decoded, records, strict=True)}, errors

    def score_texts_against_vectors(
        self,
        vectors_by_path: Mapping[str, np.ndarray],
        texts: Sequence[str],
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "gpu",
    ) -> tuple[str, dict[str, list[float]]]:
        q_vecs = self.encode_texts(texts, pool=pool, device=device)
        scores: dict[str, list[float]] = {}
        for path, vec in vectors_by_path.items():
            dots = q_vecs @ np.asarray(vec, dtype=np.float32) if texts else np.zeros(0)
            scores[path] = [round(float(x), 6) for x in np.clip((dots + 1.0) * 0.5, 0.0, 1.0)]
        return "cosine_mu_avg", scores
