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

Image work around the GPU runs on other threads, so the thread driving the GPU only runs
forward passes:

- Raw image bytes decode on worker threads. A batch goes to preprocessing as soon as its
  images are decoded and it is full, so the GPU starts before the last decode ends
  (``media-index#77``).
- One preprocessing thread builds the next batch's inputs while the GPU runs the current one.
  It shares the processor and tokenizer with the text path under ``_processor_lock``, not the
  model's ``_lock`` (``media-index#77``).
- Each batch's ST-HAC pooling (sklearn Ward, about 0.2 s on 4,096 tokens) runs on the worker
  threads while the GPU encodes the next batch (``media-index#65``). Nearly all of Ward's time
  is in scipy's pdist and linkage code, which leaves the GIL free.

Every batch holds the images the serial path gives it, and each step is a pure function of
its batch, so the records match a serial run's byte for byte
(``evals/results/omnievie_ward_overlap_v1.md`` and ``omnievie_preprocess_overlap_v1.md``).
"""

from __future__ import annotations

import itertools
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from media_index.multimodal_backends import QueryTarget, check_rtx5090_runtime
from media_index.multivector import (
    DEFAULT_MV_DIM,
    MultiVectorRecord,
    record_from_unit_vectors,
)
from media_index.protocol import DeviceUsed, PoolMode, make_layout_space_id
from media_index.transformers_backend import composite_to_rgb, decode_upright_rgb

DEFAULT_OMNIEVIE_MODEL_ID = "tencent/OmniEVIE-4B"
TEXT_WINDOW_CHUNKS = 8  # matches omnievie.encoder.TEXT_WINDOW_CHUNKS (about 1K tokens)
DEFAULT_OMNIEVIE_BATCH_SIZE = 8
DEFAULT_OMNIEVIE_PEAK_VRAM_MIB = 12288
# Threads per encode call for image decode and Ward pooling (media-index#65); each call also
# has one preprocessing thread (media-index#77).
DEFAULT_OMNIEVIE_POOL_WORKERS = 4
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


type _ImageBatch = list[tuple[int, Image.Image]]


class _CallingThread(Executor):
    """Runs each job at submit on the calling thread (``pool_workers=0``)."""

    def submit[T](self, fn: Callable[..., T], /, *args: Any, **kwargs: Any) -> Future[T]:
        future: Future[T] = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except Exception as exc:
            future.set_exception(exc)
        return future


def _done[T](values: Sequence[T]) -> list[Future[T]]:
    """Values that are already at hand, as finished futures."""
    futures: list[Future[T]] = []
    for value in values:
        future: Future[T] = Future()
        future.set_result(value)
        futures.append(future)
    return futures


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
        pool_workers: int = DEFAULT_OMNIEVIE_POOL_WORKERS,
    ) -> None:
        """Configure OmniEVIE-4B batching and VRAM budget.

        ``peak_vram_mib`` bounds the visual/page batch token budget via
        :func:`image_batch_token_budget` (with ``max_batch_tokens`` as the upper ceiling).
        Text batches in :meth:`text_token_vectors` continue using ``max_batch_tokens`` directly.
        ``local_files_only`` loads a Hub ID from the local cache and fails if it is not there.
        ``pool_workers`` threads per image encode call decode raw bytes and run each batch's
        ST-HAC pooling, beside the GPU's forward passes, and one more thread preprocesses the
        next batch; ``0`` does all of it on the calling thread.
        """
        self._model_id = model_id
        self._head_dim = int(head_dim)
        self._max_batch_size = max(1, int(max_batch_size))
        self._max_batch_tokens = max(1, int(max_batch_tokens))
        self._max_image_tokens = max(1, int(max_image_tokens))
        self._peak_vram_mib = max(0, int(peak_vram_mib))
        self._allow_gpu = allow_gpu
        self._local_files_only = local_files_only
        self._pool_workers = max(0, int(pool_workers))
        self._model: Any = None
        self._gate: Any = None
        self._device_loaded: DeviceUsed | None = None
        # The model lock guards loading and forward passes; the processor lock guards the
        # shared HF processor and fast tokenizer, whose padding state the text path changes.
        # A thread that needs both takes the processor lock first (``_processor_and_model``).
        # Backends that share one loaded model (the evals) must run one call at a time.
        self._lock = threading.RLock()
        self._processor_lock = threading.Lock()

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
    def maxsim_text_axes(self) -> bool:
        """Text axes (``score_texts``) score files by gated MaxSim, as ``search`` ranks them.

        The indexer then encodes axis prompts with ``encode_query_with_weights``.
        """
        return True

    @property
    def preprocess_version(self) -> str:
        # v2: photos are turned upright by their EXIF orientation before embedding.
        return f"omnievie-v2-d{self._head_dim}"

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
        model = self._model
        if model is not None and self._device_loaded == device:
            # Loaded: no wait behind another thread's forward pass. An unload right after
            # this read leaves the caller with the model it read, as it always could once
            # the lock was released.
            return model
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

    @contextmanager
    def _processor_and_model(self) -> Iterator[None]:
        """Both locks, in the one order every thread takes them, for official helpers that
        preprocess and run the model in one call."""
        with self._processor_lock, self._lock:
            yield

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
        with self._processor_lock:  # the fast tokenizer's padding state is shared
            lengths = [len(ids) for ids in tokenizer(full)["input_ids"]]
        out: list[np.ndarray | None] = [None] * len(full)
        for batch in _length_sorted_batches(
            lengths, max_batch_size=self._max_batch_size, max_batch_tokens=self._max_batch_tokens
        ):
            with self._processor_lock:
                previous_side = tokenizer.padding_side
                tokenizer.padding_side = "right"
                try:
                    enc = model.processor.processor(
                        text=[full[i] for i in batch], padding="longest", return_tensors="pt"
                    )
                finally:
                    tokenizer.padding_side = previous_side
            with self._lock:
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

    def _image_batches(
        self, decoded: Sequence[Future[Image.Image]], errors: dict[int, str]
    ) -> Iterator[_ImageBatch]:
        """Forward batches of ``(index, image)``, each yielded once its images are decoded.

        Same-size images share a batch (identical token counts, no padding), up to the size's
        :meth:`_image_batch_limit`, in input order. A batch is yielded as soon as it is full,
        and the partial ones after the last decode, so a batch holds the same images it would
        if every decode had finished first. Images that fail to decode go to ``errors``, by
        input index, and are left out.
        """
        by_size: dict[tuple[int, int], _ImageBatch] = {}
        for idx, future in enumerate(decoded):
            try:
                image = future.result()
            except Exception as exc:
                errors[idx] = str(exc)
                continue
            group = by_size.setdefault(image.size, [])
            group.append((idx, image))
            if len(group) == self._image_batch_limit(*image.size):
                yield group
                by_size[image.size] = []
        for _, group in sorted(by_size.items()):
            if group:
                yield group

    def _image_token_stream(
        self, batches: Iterator[_ImageBatch], prep: Executor, *, device: DeviceUsed
    ) -> Iterator[list[tuple[int, Any, list[int]]]]:
        """Run each batch, yielding its ``(index, visual tokens, grid)`` as soon as its forward
        pass ends. ``prep`` preprocesses the next batch meanwhile; it alone advances
        ``batches``, one job at a time."""
        model = self._ensure_loaded(device)
        stopped = threading.Event()

        def preprocess() -> tuple[list[int], Any] | None:
            batch = None if stopped.is_set() else next(batches, None)
            if batch is None or stopped.is_set():
                return None
            with self._processor_lock:
                enc = model.processor.document_images([img for _, img in batch])
            return [idx for idx, _ in batch], enc

        try:
            upcoming = prep.submit(preprocess)
            while (ready := upcoming.result()) is not None:
                upcoming = prep.submit(preprocess)
                indices, enc = ready
                with self._lock:
                    emb = model._run(enc)
                image_token = model.processor.image_token_id
                out: list[tuple[int, Any, list[int]]] = []
                for row, idx in enumerate(indices):
                    keep = enc["attention_mask"][row].bool()
                    ids = enc["input_ids"][row][keep]
                    tokens = emb[row][keep][ids == image_token]
                    grid = [int(v) for v in enc["image_grid_thw"][row].tolist()]
                    if tokens.shape[0] != (grid[1] // 2) * (grid[2] // 2):
                        raise RuntimeError(f"visual token count does not match grid {grid}")
                    out.append((idx, tokens.contiguous(), grid))
                yield out
        finally:
            stopped.set()  # a preprocessing job not yet at the processor ends without it

    def _image_token_batches(
        self, images: Sequence[Image.Image], *, device: DeviceUsed
    ) -> list[tuple[Any, list[int]]]:
        """Visual tokens and grid of every image, in input order (tests and evals inspect the
        tokens; encoding goes through :meth:`_pooled_image_records`)."""
        results: list[tuple[Any, list[int]] | None] = [None] * len(images)
        batches = self._image_batches(_done(images), {})
        for batch in self._image_token_stream(batches, _CallingThread(), device=device):
            for idx, tokens, grid in batch:
                results[idx] = (tokens, grid)
        return [r for r in results if r is not None]

    @contextmanager
    def _cpu_jobs(self) -> Iterator[tuple[Executor, Executor]]:
        """Threads for one encode call: workers for decode and pooling, and one for
        preprocessing. On the way out, queued jobs are cancelled and running ones finish, so
        no job outlives the call (an error surfaces only after that). The workers stop first:
        a preprocessing job waiting on a cancelled decode then ends at once."""
        if self._pool_workers == 0:
            yield _CallingThread(), _CallingThread()
            return
        prep = ThreadPoolExecutor(1, thread_name_prefix="omnievie-prep")
        try:
            jobs = ThreadPoolExecutor(self._pool_workers, thread_name_prefix="omnievie-cpu")
            try:
                yield jobs, prep
            finally:
                jobs.shutdown(wait=True, cancel_futures=True)
        finally:
            prep.shutdown(wait=True, cancel_futures=True)

    def _pooled_image_records(
        self,
        decoded: Sequence[Future[Image.Image]],
        jobs: Executor,
        prep: Executor,
        *,
        device: DeviceUsed,
    ) -> tuple[dict[int, MultiVectorRecord], dict[int, str]]:
        """ST-HAC records of decoded RGB images, and decode errors, by input index. Each
        batch's pooling runs on ``jobs`` while the next batch's forward pass runs."""
        from omnievie import pooling

        def record(tokens: Any, grid: list[int]) -> MultiVectorRecord:
            return record_from_unit_vectors(pooling.image(tokens, grid).numpy())

        errors: dict[int, str] = {}
        pending: dict[int, Future[MultiVectorRecord]] = {}
        batches = self._image_batches(decoded, errors)
        for batch in self._image_token_stream(batches, prep, device=device):
            for idx, tokens, grid in batch:
                pending[idx] = jobs.submit(record, tokens, grid)
        records = {idx: pending[idx].result() for idx in sorted(pending)}
        return records, errors  # in input order: the batches walk the decodes in it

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
            with self._processor_lock:  # shares the tokenizer with the padded batches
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
        rgb = [composite_to_rgb(img) for img in images]
        with self._cpu_jobs() as (jobs, prep):
            records, _ = self._pooled_image_records(_done(rgb), jobs, prep, device=device)
        return [records[idx] for idx in range(len(rgb))]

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
            with self._processor_and_model():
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
        with self._processor_and_model():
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
        with self._cpu_jobs() as (jobs, prep):
            decoded = [jobs.submit(decode_upright_rgb, raw) for _, raw in items]
            records, errors = self._pooled_image_records(decoded, jobs, prep, device=device)
        return (
            {items[idx][0]: rec for idx, rec in records.items()},
            {items[idx][0]: message for idx, message in errors.items()},
        )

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
