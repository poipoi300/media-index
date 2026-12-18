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

Image work around the GPU stays off the thread driving it:

- For raw image bytes, worker processes decode each image and preprocess it on its own, and
  run each image's ST-HAC pooling (sklearn Ward). In threads both held the GIL often enough to
  slow the GPU thread's kernel dispatch (``media-index#83``). A batch's inputs are its images'
  one-image inputs stacked, which equal the processor's output for the whole batch. The
  workers get the raw bytes as tmpfs files and return pixel values in shared memory, so the
  GPU's process never copies either while holding the GIL, so both need room in
  ``/dev/shm`` (a call stages at most ``PREPARE_AHEAD_PER_WORKER`` raw images per worker, plus
  one). Only a call's first image is prepared, and decoded, in the calling thread, while
  nothing runs on the GPU yet; a decoder crash on any other image fails only the call.
- A batch goes to the GPU as soon as its images are prepared and it is full, so the GPU starts
  before the last decode ends, and one thread stacks the next batch's inputs while the GPU
  runs the current one (``media-index#77``).
- Each worker imports torch, transformers and the official package and holds a processor,
  about 0.9 GiB of proportional set size, from the first raw-image call until the model
  unloads (``evals/results/omnievie_preprocess_overlap_v2.md``).
- Decoded images (``encode_images_multi_vector``) are preprocessed on that thread, under
  ``_processor_lock`` rather than the model's ``_lock``, and pooled on worker threads
  (``media-index#65``).

Video segments run one per forward pass, as the official ``video_tokens`` runs them
(``media-index#84``). One thread preprocesses the next segment under ``_processor_lock`` while
the GPU runs the current one under ``_lock``, and worker threads pool each segment while the
next one runs. At most ``pool_workers`` segments wait for or run their pooling, so the forward
passes run ahead of slow pooling by that many segments and no further.

Every batch holds the images the serial path gives it, and each step is a pure function of
its batch, so the records match a serial run's byte for byte
(``evals/results/omnievie_ward_overlap_v1.md``, ``omnievie_preprocess_overlap_v1.md``,
``omnievie_preprocess_overlap_v2.md`` and ``omnievie_video_overlap_v1.md``).
"""

from __future__ import annotations

import itertools
import multiprocessing
import os
import signal
import tempfile
import threading
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import (
    FIRST_COMPLETED,
    CancelledError,
    Executor,
    Future,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple, Protocol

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
# Worker processes that decode, preprocess and pool raw images (media-index#83); decoded images
# get as many pooling threads per call (media-index#65). Each call also has one thread that
# readies the next batch (media-index#77).
DEFAULT_OMNIEVIE_POOL_WORKERS = 4
# Images a call has the workers prepare beyond the one its batch planner waits on, per worker.
# Images whose same-size batch is not yet full still wait in memory until it is, or until
# the last image of the call is prepared, as decoded images did before.
PREPARE_AHEAD_PER_WORKER = 2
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


@dataclass(frozen=True, slots=True)
class DecodeFailed:
    """An image that did not decode. It travels as a value, so only its own file fails: an
    exception from a job means the job itself broke, and fails the whole call."""

    message: str


class PreparedImage(NamedTuple):
    """One decoded image's processor inputs, made in a worker process, and its upright size."""

    size: tuple[int, int]
    inputs: dict[str, Any]


def _decode_or_failure(raw: bytes) -> Image.Image | DecodeFailed:
    try:
        return decode_upright_rgb(raw)
    except Exception as exc:
        return DecodeFailed(str(exc))


class WorkerKit(Protocol):
    """What the worker processes run, plus how a batch's prepared images are joined back in
    the calling process. It is pickled into each worker, which calls :meth:`start` once."""

    def start(self) -> None: ...

    def prepare(
        self, raw: bytes, preprocess: Callable[[list[Image.Image]], Any] | None = None
    ) -> PreparedImage | DecodeFailed:
        """Decode one image and build its one-image processor inputs: in a worker, with the
        processor :meth:`start` made, or in the calling process with ``preprocess``."""
        ...

    def pool(self, tokens: np.ndarray, grid: list[int]) -> MultiVectorRecord:
        """One image's ST-HAC record from its visual tokens (in a worker)."""
        ...

    def merge(self, inputs: Sequence[dict[str, Any]]) -> Any:
        """A batch's model inputs from its images' prepared inputs (in the calling process)."""
        ...


@dataclass(slots=True)
class OmniEVIEWorkerKit:
    """The official processor and pooling, in a worker process.

    A batch's inputs are its images' one-image inputs concatenated along the batch axis. For
    same-size images they equal ``document_images`` on the whole batch, key by key, dtype and
    bytes (checked on the #65 photos and in ``tests/test_omnievie_gpu.py``), and preprocessing
    gives the same bytes at any torch thread count, so a worker uses one thread. Pixel values
    come back in shared memory, so the calling process never copies them while holding the
    GIL; the small tensors come back as arrays.
    """

    checkpoint: str
    max_image_tokens: int
    _processor: Any = field(default=None, repr=False)

    def start(self) -> None:
        import torch  # type: ignore[import-not-found]
        import torch.multiprocessing  # type: ignore[import-not-found]  # shared-memory tensors
        from omnievie.processing import OmniEVIEProcessor  # type: ignore[import-not-found]

        torch.set_num_threads(1)
        self._processor = OmniEVIEProcessor(self.checkpoint, max_image_tokens=self.max_image_tokens)

    def prepare(
        self, raw: bytes, preprocess: Callable[[list[Image.Image]], Any] | None = None
    ) -> PreparedImage | DecodeFailed:
        image = _decode_or_failure(raw)
        if isinstance(image, DecodeFailed):
            return image
        enc = (preprocess or self._processor.document_images)([image])
        return PreparedImage(
            image.size,
            {k: v if k == "pixel_values" else v.numpy() for k, v in enc.items()},
        )

    def pool(self, tokens: np.ndarray, grid: list[int]) -> MultiVectorRecord:
        import torch
        from omnievie import pooling  # type: ignore[import-not-found]

        return record_from_unit_vectors(pooling.image(torch.from_numpy(tokens), grid).numpy())

    def merge(self, inputs: Sequence[dict[str, Any]]) -> Any:
        import torch

        return {k: torch.cat([torch.as_tensor(enc[k]) for enc in inputs]) for k in inputs[0]}


# The kit of this worker process, set by ``_worker_start``.
_worker_kit: WorkerKit | None = None


def _worker_start(kit: WorkerKit) -> None:
    """Worker process initializer. The workers never touch the GPU, and Ctrl-C goes to the
    parent, which stops them."""
    global _worker_kit
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    kit.start()
    _worker_kit = kit


def _worker_prepare(staged: str) -> PreparedImage | DecodeFailed:
    """Prepare the image staged at ``staged``, which this job then removes."""
    assert _worker_kit is not None
    path = Path(staged)
    raw = path.read_bytes()
    path.unlink()
    return _worker_kit.prepare(raw)


# Raw images reach the workers as files here (RAM-backed where it exists) rather than through
# the job pipe: pickling several megabytes holds the GIL, and it lands right between two
# forward passes, while ``os.write`` copies them with the GIL released.
_STAGING_ROOT = "/dev/shm" if os.path.isdir("/dev/shm") else None


def _stage(directory: str, index: int, raw: bytes) -> str:
    path = os.path.join(directory, f"{index}.raw")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        view = memoryview(raw)
        while view:
            view = view[os.write(fd, view) :]
    finally:
        os.close(fd)
    return path


def _worker_pool(tokens: np.ndarray, grid: list[int]) -> MultiVectorRecord:
    assert _worker_kit is not None
    return _worker_kit.pool(tokens, grid)


@dataclass(slots=True)
class _WorkerPool:
    """The backend's worker processes and the encode calls using them. A retired pool shuts
    down once its last call ends."""

    executor: ProcessPoolExecutor
    calls: int = 0
    retired: bool = False


class _CallJobs:
    """One encode call's jobs on the worker processes. :meth:`cancel` cancels those not yet
    started and refuses new ones; :meth:`wait` then waits for the rest, so no job outlives
    the call. Only unfinished jobs are tracked: a finished one's result belongs to whoever
    took it, so a prepared image is freed once its batch is built."""

    def __init__(self, executor: Executor, ahead: int) -> None:
        self._executor = executor
        self._ahead = max(1, ahead)
        self._running: set[Future[Any]] = set()
        self._lock = threading.Lock()
        self._cancelled = False
        self._staging: tempfile.TemporaryDirectory[str] | None = None

    def staged(self, raws: Iterable[bytes]) -> Iterator[str]:
        """Each raw image written to a file of this call's staging directory, as it is
        needed; a job that reads one removes it, :meth:`cleanup` the rest."""
        if self._staging is None:
            self._staging = tempfile.TemporaryDirectory(prefix="omnievie-", dir=_STAGING_ROOT)
        for index, raw in enumerate(raws):
            yield _stage(self._staging.name, index, raw)

    def cleanup(self) -> None:
        if self._staging is not None:
            self._staging.cleanup()

    def submit[T](self, fn: Callable[..., T], /, *args: Any) -> Future[T]:
        with self._lock:
            if self._cancelled:
                raise CancelledError("the encode call is ending")
            future = self._executor.submit(fn, *args)
            self._running.add(future)
        future.add_done_callback(self._finished)
        return future

    def _finished(self, future: Future[Any]) -> None:
        with self._lock:
            self._running.discard(future)

    def ahead[A, T](self, fn: Callable[[A], T], inputs: Iterable[A]) -> Iterator[Future[T]]:
        """``fn`` of each input, in order, keeping at most ``ahead`` inputs submitted beyond
        the one the consumer holds, so prepared images do not pile up in memory. The first
        ones are submitted at once, not when the consumer first asks."""
        pending: deque[Future[T]] = deque()
        source = iter(inputs)

        def fill() -> None:
            for arg in itertools.islice(source, self._ahead + 1 - len(pending)):
                pending.append(self.submit(fn, arg))

        def drain() -> Iterator[Future[T]]:
            while pending:
                yield pending.popleft()
                fill()

        fill()
        return drain()

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            futures = list(self._running)
        for future in futures:
            future.cancel()

    def wait(self) -> None:
        with self._lock:
            futures = list(self._running)
        wait(futures)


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
        ``pool_workers`` worker processes decode, preprocess and pool raw images beside the
        GPU's forward passes (decoded images and video segments get as many pooling threads
        per call), and one thread per call readies the next batch; ``0`` does all of it on the
        calling thread.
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
        # Worker processes start with the first raw-image call and stop when the model
        # unloads; ``_workers_lock`` is taken after ``_lock`` when both are held. Tests swap
        # in a fake kit.
        self._worker_kit: WorkerKit | None = None
        self._workers: _WorkerPool | None = None
        self._workers_lock = threading.Lock()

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
            from omnievie import OmniEVIE, QueryGate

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

    # ------------------------------------------------------------------ worker processes

    def _kit(self) -> WorkerKit:
        if self._worker_kit is None:
            source = self._checkpoint_source()
            if not Path(source).is_dir():
                # The model is loaded, so its files are cached: every worker reads the
                # snapshot the model came from.
                from huggingface_hub import hf_hub_download

                source = str(
                    Path(hf_hub_download(source, "config.json", local_files_only=True)).parent
                )
            self._worker_kit = OmniEVIEWorkerKit(source, self._max_image_tokens)
        return self._worker_kit

    def _lease_workers(self) -> _WorkerPool:
        """The running worker pool, started if there is none, counted as used by one more
        encode call in the same step, so it cannot shut down in between. Workers
        spawn as jobs arrive, up to ``pool_workers``, and live until the model unloads, so
        only the first image call after a load waits for them; text-only use starts none."""
        broken = None
        with self._workers_lock:
            if self._workers is not None and self._workers.executor._broken:
                # A worker died between calls (the OOM killer, a kill): start afresh.
                broken = self._workers if self._retire_locked(self._workers) else None
            if self._workers is None:
                executor = ProcessPoolExecutor(
                    self._pool_workers,
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=_worker_start,
                    initargs=(self._kit(),),
                )
                self._workers = _WorkerPool(executor)
            self._workers.calls += 1
            pool = self._workers
        if broken is not None:
            broken.executor.shutdown(wait=True, cancel_futures=True)
        return pool

    def _retire_locked(self, pool: _WorkerPool) -> bool:
        """Take ``pool`` out of use (``_workers_lock`` held). True when no call uses it, so
        the caller shuts it down once the lock is released; otherwise its last call does."""
        pool.retired = True
        if self._workers is pool:
            self._workers = None
        return pool.calls == 0

    def _stop_workers(self) -> None:
        """Retire the workers and, unless a call still uses them, wait until they exit."""
        with self._workers_lock:
            pool = self._workers
            idle = pool is not None and self._retire_locked(pool)
        if pool is not None and idle:
            pool.executor.shutdown(wait=True, cancel_futures=True)

    @contextmanager
    def _worker_jobs(self, device: DeviceUsed) -> Iterator[tuple[_CallJobs, Executor]]:
        """Worker-process jobs for one encode call, and its thread that readies the next
        batch. A pool whose worker died is retired; the next call starts a new one. The model
        loads first, so the workers read the snapshot it loaded from."""
        self._ensure_loaded(device)
        pool = self._lease_workers()
        jobs = _CallJobs(pool.executor, PREPARE_AHEAD_PER_WORKER * self._pool_workers)
        prep = ThreadPoolExecutor(1, thread_name_prefix="omnievie-prep")
        try:
            try:
                yield jobs, prep
            finally:
                # Cancelled first, so a batch the prep thread still plans ends at its next
                # image instead of waiting for the window's remaining ones.
                jobs.cancel()
                prep.shutdown(wait=True, cancel_futures=True)
                jobs.wait()
                jobs.cleanup()
        except BrokenProcessPool:
            with self._workers_lock:
                self._retire_locked(pool)  # still in use by this call: shuts down below
            raise
        finally:
            with self._workers_lock:
                pool.calls -= 1
                last = pool.retired and pool.calls == 0
            if last:
                pool.executor.shutdown(wait=True, cancel_futures=True)

    def unload_gpu(self) -> None:
        with self._lock:
            self._stop_workers()
            if self._model is None:
                return
            self._model = None
            self._gate = None
            self._device_loaded = None
            import torch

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

    def _image_batches[T: (Image.Image, PreparedImage)](
        self, decoded: Iterable[Future[T | DecodeFailed]], errors: dict[int, str]
    ) -> Iterator[list[tuple[int, T]]]:
        """Forward batches of ``(index, image)``, each yielded once its images are decoded.

        Same-size images share a batch (identical token counts, no padding), up to the size's
        :meth:`_image_batch_limit`, in input order. A batch is yielded as soon as it is full,
        and the partial ones after the last decode, so a batch holds the same images it would
        if every decode had finished first. Images that fail to decode go to ``errors``, by
        input index, and are left out; a job that raises fails the call.
        """
        by_size: dict[tuple[int, int], list[tuple[int, T]]] = {}
        for idx, future in enumerate(decoded):
            image = future.result()
            if isinstance(image, DecodeFailed):
                errors[idx] = image.message
                continue
            group = by_size.setdefault(image.size, [])
            group.append((idx, image))
            if len(group) == self._image_batch_limit(*image.size):
                yield group
                by_size[image.size] = []
        for _, group in sorted(by_size.items()):
            if group:
                yield group

    def _document_images(self, device: DeviceUsed) -> Callable[[list[Image.Image]], Any]:
        """The official preprocessing of a batch of decoded images."""

        def preprocess(images: list[Image.Image]) -> Any:
            model = self._ensure_loaded(device)
            with self._processor_lock:
                return model.processor.document_images(images)

        return preprocess

    def _token_stream[T, G](
        self,
        batches: Iterator[list[tuple[int, T]]],
        inputs: Callable[[list[T]], Any],
        tokens: Callable[[Any, list[int], Any, Any], list[tuple[int, Any, G]]],
        prep: Executor,
        *,
        device: DeviceUsed,
    ) -> Iterator[list[tuple[int, Any, G]]]:
        """Run each batch, yielding its ``(index, visual tokens, grid)`` as soon as its forward
        pass ends, as ``tokens(model, indices, inputs, output)`` picks them out (for video the
        grid is a list, one per temporal group). ``prep`` builds the next batch's model
        ``inputs`` meanwhile; it alone advances ``batches``, one job at a time."""
        model = self._ensure_loaded(device)
        stopped = threading.Event()

        def preprocess() -> tuple[list[int], Any] | None:
            batch = None if stopped.is_set() else next(batches, None)
            if batch is None or stopped.is_set():
                return None
            return [idx for idx, _ in batch], inputs([item for _, item in batch])

        try:
            upcoming = prep.submit(preprocess)
            while (ready := upcoming.result()) is not None:
                upcoming = prep.submit(preprocess)
                indices, enc = ready
                with self._lock:
                    emb = model._run(enc)
                yield tokens(model, indices, enc, emb)
        finally:
            stopped.set()  # a preprocessing job not yet at the processor ends without it

    @staticmethod
    def _image_tokens(
        model: Any, indices: list[int], enc: Any, emb: Any
    ) -> list[tuple[int, Any, list[int]]]:
        """Each image's visual tokens and grid, as ``OmniEVIE.image_tokens`` picks them out."""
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
        return out

    @staticmethod
    def _video_tokens(
        model: Any, indices: list[int], enc: Any, emb: Any
    ) -> list[tuple[int, Any, list[list[int]]]]:
        """One segment's video tokens and its ``[1, h, w]`` grid per temporal group, as
        ``OmniEVIE.video_tokens`` picks them out. That takes the whole row, which holds no
        padding only while each forward pass runs a single segment."""
        if len(indices) != 1:
            raise RuntimeError(f"{len(indices)} video segments in one forward pass")
        tokens = emb[0][enc["input_ids"][0] == model.processor.video_token_id]
        t, h, w = (int(v) for v in enc["video_grid_thw"][0].tolist())
        if tokens.shape[0] != t * (h // 2) * (w // 2):
            raise RuntimeError(f"video token count does not match grid {[t, h, w]}")
        return [(indices[0], tokens.contiguous(), [[1, h, w]] * t)]

    def _image_token_batches(
        self, images: Sequence[Image.Image], *, device: DeviceUsed
    ) -> list[tuple[Any, list[int]]]:
        """Visual tokens and grid of every image, in input order (tests and evals inspect the
        tokens; encoding goes through :meth:`_pooled_image_records`)."""
        results: list[tuple[Any, list[int]] | None] = [None] * len(images)
        batches = self._image_batches(_done(images), {})
        stream = self._token_stream(
            batches,
            self._document_images(device),
            self._image_tokens,
            _CallingThread(),
            device=device,
        )
        for batch in stream:
            for idx, tokens, grid in batch:
                results[idx] = (tokens, grid)
        return [r for r in results if r is not None]

    @contextmanager
    def _cpu_jobs(self) -> Iterator[tuple[Executor, Executor]]:
        """Threads for one encode call: workers for decode and pooling (of decoded images and
        video segments), and one for preprocessing. On the way out, queued jobs are cancelled
        and running ones finish, so no job outlives the call (an error surfaces only after
        that). The workers stop first: a preprocessing job waiting on a cancelled decode then
        ends at once. Raw images use worker processes instead (:meth:`_worker_jobs`)."""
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

    def _pooled_image_records[T: (Image.Image, PreparedImage)](
        self,
        decoded: Iterable[Future[T | DecodeFailed]],
        inputs: Callable[[list[T]], Any],
        pool: Callable[[Any, list[int]], Future[MultiVectorRecord]],
        prep: Executor,
        *,
        device: DeviceUsed,
    ) -> tuple[dict[int, MultiVectorRecord], dict[int, str]]:
        """ST-HAC records of decoded images, and decode errors, by input index. ``inputs``
        builds a batch's model inputs on ``prep`` while the previous batch's forward pass
        runs, and ``pool`` starts each image's pooling while the next one runs."""
        errors: dict[int, str] = {}
        pending: dict[int, Future[MultiVectorRecord]] = {}
        batches = self._image_batches(decoded, errors)
        for batch in self._token_stream(batches, inputs, self._image_tokens, prep, device=device):
            for idx, tokens, grid in batch:
                pending[idx] = pool(tokens, grid)
        records = {idx: pending[idx].result() for idx in sorted(pending)}
        return records, errors  # in input order: the batches walk the decodes in it

    @staticmethod
    def _pool_on(jobs: Executor) -> Callable[[Any, list[int]], Future[MultiVectorRecord]]:
        """Official ST-HAC pooling of one image's visual tokens, as a job on ``jobs``."""
        from omnievie import pooling

        def record(tokens: Any, grid: list[int]) -> MultiVectorRecord:
            return record_from_unit_vectors(pooling.image(tokens, grid).numpy())

        return lambda tokens, grid: jobs.submit(record, tokens, grid)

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
            records, _ = self._pooled_image_records(
                _done(rgb), self._document_images(device), self._pool_on(jobs), prep, device=device
            )
        return [records[idx] for idx in range(len(rgb))]

    def encode_video_multi_vector(
        self, segments: Sequence[Sequence[Image.Image]], *, device: DeviceUsed = "gpu"
    ) -> MultiVectorRecord:
        """Frames of each <= 60 s segment of one video -> one merged ST-HAC record. Segments
        without frames are left out."""
        from omnievie import pooling

        parts = self._video_segment_parts([s for s in segments if s], device=device)
        if not parts:
            raise ValueError("video has no decodable frames")
        return record_from_unit_vectors(pooling.merge(parts).numpy())

    def encode_video_segments_multi_vector(
        self, segments: Sequence[Sequence[Image.Image]], *, device: DeviceUsed = "gpu"
    ) -> list[MultiVectorRecord]:
        """The ST-HAC record of each segment, each equal byte for byte to
        ``encode_video_multi_vector([segment])``. Every segment needs frames."""
        from omnievie import pooling

        for idx, frames in enumerate(segments):
            if not frames:
                raise ValueError(f"video segment {idx} has no frames")
        return [
            record_from_unit_vectors(pooling.merge([part]).numpy())
            for part in self._video_segment_parts(segments, device=device)
        ]

    def _video_segment_parts(
        self, segments: Sequence[Sequence[Image.Image]], *, device: DeviceUsed
    ) -> list[Any]:
        """Each segment's pooled ST-HAC vectors, in order. The prep thread preprocesses the
        next segment during each forward pass, and a pooling thread pools each segment
        during the next ones. Before it hands a segment to the pooling threads, the calling
        thread waits until fewer than ``pool_workers`` segments' pooling jobs are unfinished,
        so on a long video the queued jobs (each holding its segment's tokens, about 0.9 MB at
        the 3,600-token cap) cannot pile up behind slow pooling. A failed job ends the call."""
        if not segments:
            return []
        from omnievie import media, pooling

        def inputs(batch: list[Sequence[Image.Image]]) -> Any:
            [frames] = batch
            clip = media.prepare_frames([f.convert("RGB") for f in frames], media.VIDEO_TOKEN_CAP)
            model = self._ensure_loaded(device)
            with self._processor_lock:
                return model.processor.video([clip])

        limit = max(1, self._pool_workers)
        parts: list[Future[Any]] = []
        unfinished: set[Future[Any]] = set()
        with self._cpu_jobs() as (jobs, prep):
            batches = ([(idx, frames)] for idx, frames in enumerate(segments))
            for batch in self._token_stream(
                batches, inputs, self._video_tokens, prep, device=device
            ):
                [(_, tokens, grids)] = batch
                while len(unfinished) >= limit:
                    done, unfinished = wait(unfinished, return_when=FIRST_COMPLETED)
                    for future in done:
                        future.result()  # a failed job raises here, not after the video
                job = jobs.submit(pooling.video_segment, tokens, grids)
                parts.append(job)
                if job.done():
                    job.result()
                else:
                    unfinished.add(job)
            return [part.result() for part in parts]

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
        """One pass over raw images: each record, whose ``mean_f32`` is the file vector.

        With ``pool_workers``, the worker processes decode, preprocess and pool every image
        but the first, so the only Python work left beside the forward passes is stacking
        each batch's inputs; otherwise the calling thread does it all, in the same batches."""
        raws = [raw for _, raw in items]
        if not raws:
            return {}, {}
        if self._pool_workers == 0:
            calling = _CallingThread()
            records, errors = self._pooled_image_records(
                [calling.submit(_decode_or_failure, raw) for raw in raws],
                self._document_images(device),
                self._pool_on(calling),
                calling,
                device=device,
            )
        else:
            with self._worker_jobs(device) as (jobs, prep):
                kit = self._kit()

                def pool(tokens: Any, grid: list[int]) -> Future[MultiVectorRecord]:
                    return jobs.submit(_worker_pool, tokens.numpy(), grid)

                def inputs(batch: list[PreparedImage]) -> Any:
                    return kit.merge([image.inputs for image in batch])

                # The workers start on the rest while the calling thread prepares the first
                # image itself: nothing runs on the GPU yet, so its GIL use costs nothing,
                # and it gets every torch thread.
                rest = jobs.ahead(_worker_prepare, jobs.staged(raws[1:]))
                first = _done([kit.prepare(raws[0], self._document_images(device))])
                records, errors = self._pooled_image_records(
                    itertools.chain(first, rest), inputs, pool, prep, device=device
                )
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
