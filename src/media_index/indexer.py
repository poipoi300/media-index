"""Incremental image-folder indexer and hybrid search coordinator."""

from __future__ import annotations

import asyncio
import errno
import hashlib
import inspect
import json
import logging
import math
import os
import re
import secrets
import sqlite3
import stat
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable, Container, Iterable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AbstractContextManager, suppress
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image

from media_index import backend as backend_module
from media_index.audio import (
    AudioPipelineOptions,
    DeterministicAcousticCaptioner,
    GpuAudioModel,
    NullAsrBackend,
    VideoVisualSegment,
    audio_pipeline_signature,
    extract_audio_units,
    extract_video_media_cpu,
    process_audio_samples,
)
from media_index.backend import (
    EmbeddingBackend,
    hash_regular_file_sha256,
    open_directory_fd,
    open_regular_file_fd,
    read_regular_file_bytes,
)
from media_index.documents import (
    DocumentExtractionOptions,
    ExtractedUnit,
    extract_document_units,
    extract_image_ocr_unit,
    pdf_backend_available,
)
from media_index.gpu_manager import GpuResourceManager
from media_index.imaging import image_size, open_image
from media_index.manifold import (
    MAX_DENSE_GPU,
    align_modality_vectors,
    compute_exemplar_axis,
    mix_id,
    mix_space_vectors,
    project_manifold,
    projection_params,
    validate_weights,
)
from media_index.multimodal_backends import encode_video_segment_records, gives_video_records
from media_index.multivector import (
    MultiVectorRecord,
    ThreeStageMultiVectorIndex,
    gated_noise_floor_maxsim,
    l2_normalize_rows,
    normalized_maxsim,
)
from media_index.protocol import (
    FILE_MODALITIES,
    MAX_JSON_RESPONSE_BYTES,
    MODALITIES,
    PROTOCOL_VERSION_V2,
    SUPPORTED_PROTOCOL_VERSIONS,
    V2_CAPABILITIES,
    BinaryResponse,
    BinaryStreamBuilder,
    DeviceRequest,
    DeviceUsed,
    EmbeddingSpaceSpec,
    KnownDigests,
    PoolMode,
    ProtocolError,
    SearchHit,
    SearchMode,
    V2SearchHit,
    validate_known_digests,
)
from media_index.sound_captioners import iter_gpu_audio_models
from media_index.store import (
    IndexedFileWrite,
    MediaIndexStore,
    ThroughputRate,
    ThroughputRateDelta,
    UnitRecord,
    UnitVectorRow,
    VectorRow,
    classify_file_kind,
    is_skipped_dir,
    is_supported_image,
)
from media_index.transformers_backend import decode_upright_rgb, has_visible_transparency

logger = logging.getLogger(__name__)

ESTIMATED_SECONDS_PER_IMAGE = 0.04
# Files checked against the index between yields to the event loop, so a large folder's
# checks never hold up searches for long.
_YIELD_EVERY = 1000
#: Stale rows forgotten per batch, between which the event loop serves requests.
_PRUNE_BATCH = 500
#: Legacy images probed for transparency per chunk before persisting verified-opaque marks.
_ALPHA_PROBE_CHUNK_SIZE = 64
#: Seconds between checks of a GPU yield lease that a ``device="gpu"`` run holds for.
_LEASE_RECHECK_S = 1.0
ESTIMATED_SECONDS_BY_KIND: dict[str, float] = {
    "image": 0.04,
    "pdf": 0.25,
    "document": 0.02,
    "code": 0.02,
    "audio": 0.60,
    "video": 1.20,
}
#: Flush dirty calibrated throughput rates to SQLite at most every N seconds during long runs.
_RATE_PERSIST_INTERVAL_S = 15.0
#: Modalities whose indexing time scales primarily with file byte size rather than file count.
_BYTE_PRIMARY_KINDS: frozenset[str] = frozenset({"video", "audio", "pdf"})


@dataclass(frozen=True, slots=True)
class _ColdPrior:
    """Size- and file-count-aware cold-start time prior for one modality."""

    sec_per_file: float
    bytes_per_sec: float = 0.0

    def estimate(self, files: int, n_bytes: int) -> float:
        if files <= 0:
            return 0.0
        base = files * self.sec_per_file
        if self.bytes_per_sec > 0.0 and n_bytes > 0:
            return base + (n_bytes / self.bytes_per_sec)
        return base


# Visual video segment units end in ``#vseg=<n>``; matching the suffix keeps a ``#vseg=`` in
# a folder or file name from routing photos, pages or soundtracks to the video query.
_VISUAL_VIDEO_UNIT = re.compile(r"#vseg=\d+$")

# One text's gate-weighted query tokens per query target: "general", plus "video" for clip
# segments when the scored files have any.
type _GatedQuery = dict[str, tuple[np.ndarray, np.ndarray]]


def _query_target(unit_id: str, targets: Container[str]) -> str:
    """The query target a unit is scored against: "video" for clip segments when encoded."""
    return "video" if _VISUAL_VIDEO_UNIT.search(unit_id) and "video" in targets else "general"


def _gated_axis_scores(
    queries: Sequence[_GatedQuery],
    units_by_path: dict[str, list[tuple[str, MultiVectorRecord]]],
) -> tuple[dict[str, list[float]], dict[str, str]]:
    """Score each path by its best unit's gated MaxSim for every query, as ``search`` does.

    Each unit takes the query target ``search`` gives it. Units whose dimension differs from
    the query tokens' are skipped. A path left with nothing to score, or with a non-finite
    score, goes under errors.
    """
    scores: dict[str, list[float]] = {}
    errors: dict[str, str] = {}
    for path, units in units_by_path.items():
        centroids = [(unit_id, rec.dequantized_centroids()) for unit_id, rec in units]
        row: list[float] = []
        for query in queries:
            unit_scores: list[float] = []
            for unit_id, cents in centroids:
                tokens, weights = query[_query_target(unit_id, query)]
                if cents.shape[1] == tokens.shape[1]:
                    unit_scores.append(gated_noise_floor_maxsim(tokens, weights, cents))
            if not unit_scores:
                errors[path] = "No multi-vector record of the query's dimension"
                break
            if not all(math.isfinite(s) for s in unit_scores):
                errors[path] = "Non-finite MaxSim score"
                break
            row.append(round(max(unit_scores), 6))
        else:
            scores[path] = row
    return scores, errors


# The text axes' store reads run on a worker thread (#96), each through a view opened by
# ``MediaIndexStore.read_view``; the helpers take only that method, so none can reach the
# store's own connection, which belongs to the event loop.
type _ReadView = Callable[[], AbstractContextManager[MediaIndexStore]]
type _UnitRecords = list[tuple[str, MultiVectorRecord]]


@dataclass(frozen=True, slots=True)
class _Unindexed:
    """Why an explicit path has no current indexed record: it is not indexed in the layout
    space, or it changed since it was indexed. Its image can be encoded ad hoc (#91)."""

    reason: str


def _resolve_raw_path(raw: str) -> Path:
    """A caller's path with ``~`` expanded and symlinks resolved; a missing file resolves too.

    Raises ``OSError`` or ``ValueError`` (an unknown user's ``~``, a NUL byte) for that path
    alone."""
    expanded = os.path.expanduser(raw)
    if expanded.startswith("~"):
        raise ValueError("no such user")
    return Path(os.path.realpath(expanded, strict=os.path.ALLOW_MISSING))


def _read_index_records(
    read_view: _ReadView, layout_id: str, roots: Sequence[str]
) -> dict[str, _UnitRecords]:
    """Every file indexed under ``roots`` in the layout space, in path order, with its
    multi-vector units. Neither a file's vector blob nor a unit's text is read (#92): the
    paths come from their stamps, which go unused."""
    with read_view() as view:
        units_by_path: dict[str, _UnitRecords] = {
            path: [] for path in view.layout_stamps([layout_id], None, roots)
        }
        for unit in view.load_unit_scoring_rows(layout_space_id=layout_id, roots=roots):
            units = units_by_path.get(unit.path)
            if units is not None and unit.multi_vector_blob is not None:
                units.append(
                    (
                        unit.unit_id,
                        MultiVectorRecord.from_bytes(unit.multi_vector_blob, dim=unit.dim),
                    )
                )
    return units_by_path


def _read_index_vectors(
    read_view: _ReadView, layout_id: str, roots: Sequence[str]
) -> dict[str, np.ndarray]:
    """The layout vector of every file indexed under ``roots`` in the layout space."""
    with read_view() as view:
        rows = view.load_vectors(layout_space_id=layout_id, roots=roots)
    return {row.path: row.vector for row in rows}


def _read_indexed_records(
    read_view: _ReadView, paths: Sequence[str], layout_id: str
) -> dict[str, _UnitRecords | _Unindexed | str]:
    """The indexed multi-vector units of each explicit path, once, or why it has none.

    A file is hashed only when its size matches its index row but its mtime does not."""
    out: dict[str, _UnitRecords | _Unindexed | str] = {}
    with read_view() as view:
        for raw in dict.fromkeys(paths):
            out[raw] = _indexed_records_of(view, raw, layout_id)
    return out


def _indexed_records_of(
    view: MediaIndexStore, raw: str, layout_id: str
) -> _UnitRecords | _Unindexed | str:
    try:
        path = _resolve_raw_path(raw)
        st = path.lstat()
    except (OSError, ValueError) as exc:
        return str(exc)
    if not stat.S_ISREG(st.st_mode):
        return f"Not a regular file: {path}"
    meta = view.get_file_meta(str(path), layout_id)
    if meta is None:
        return _Unindexed("Not indexed in this layout space")
    stale = _Unindexed("Changed since it was indexed")
    if st.st_size != meta.size:
        return stale
    if st.st_mtime_ns != meta.mtime_ns:
        try:
            digest, _, _ = hash_regular_file_sha256(path)
        except OSError as exc:
            return str(exc)
        if digest != meta.file_sha256:
            return stale
    return [
        (unit.unit_id, unit.multi_vector)
        for unit in view.get_file_units_with_vectors(str(path), layout_id)
        if unit.multi_vector is not None
    ]


def _unit_multi_vector(unit: UnitRecord | UnitVectorRow) -> MultiVectorRecord | None:
    """A unit's multi-vector record: an encoded unit's own, a stored row's decoded."""
    if isinstance(unit, UnitRecord):
        return unit.multi_vector
    if unit.multi_vector_blob is None:
        return None
    return MultiVectorRecord.from_bytes(unit.multi_vector_blob, dim=unit.dim)


type _EphemeralHit = tuple[Path, bytes, str, int, int, np.ndarray]
type _EphemeralMiss = tuple[str, Path, bytes, str, int, int]


def _read_with_ephemeral_vectors(
    read_view: _ReadView, paths: Sequence[str], layout_id: str
) -> tuple[dict[str, _EphemeralHit], list[_EphemeralMiss], dict[str, str]]:
    """Read files once, check the ephemeral cache by exact hashed bytes, return hits/misses."""
    entries: list[_EphemeralMiss] = []
    errors: dict[str, str] = {}
    for raw in paths:
        try:
            path = _resolve_raw_path(raw)
            lst = path.lstat()
        except (OSError, ValueError) as exc:
            errors[raw] = str(exc)
            continue
        if not stat.S_ISREG(lst.st_mode):
            errors[raw] = f"Not a regular file: {path}"
            continue
        try:
            raw_bytes, digest, size, mtime_ns = read_regular_file_bytes(path)
        except OSError as exc:
            errors[raw] = str(exc)
            continue
        entries.append((raw, path, raw_bytes, digest, size, mtime_ns))

    with read_view() as view:
        cached = view.get_ephemeral_vectors((e[3] for e in entries), layout_id)
    hits: dict[str, _EphemeralHit] = {}
    misses: list[_EphemeralMiss] = []
    for raw, path, raw_bytes, digest, size, mtime_ns in entries:
        vec = cached.get(digest)
        if vec is not None:
            hits[raw] = (path, raw_bytes, digest, size, mtime_ns, vec)
        else:
            misses.append((raw, path, raw_bytes, digest, size, mtime_ns))
    return hits, misses, errors


def _hit_order(hit: SearchHit) -> tuple[float, str, int, float]:
    """Search hits rank by score, then path, page and start time."""
    return (
        -hit.score,
        hit.path,
        hit.page if hit.page is not None else -1,
        hit.time_range[0] if hit.time_range is not None else -1.0,
    )


def _unit_snippet(text: str) -> str | None:
    """A semantic unit hit's snippet: the start of its unit's text, if it has any."""
    return text[:220].strip() if text else None


def _decode_rgb(raw: bytes) -> Image.Image | None:
    """Decode image bytes for multi-vector encoding; ``None`` if PIL cannot read them.

    The image is turned upright by its EXIF orientation and its transparency composited over
    ``NEUTRAL_FILL``, the default layout background.
    """
    try:
        return decode_upright_rgb(raw)
    except (OSError, ValueError, Image.DecompressionBombError):
        return None


def _segment_frames(seg: VideoVisualSegment) -> list[Image.Image]:
    """A video segment's frames: its decoded ones, else its JPEGs that decode."""
    if seg.pil_frames:
        return list(seg.pil_frames)
    return [img for img in map(_decode_rgb, seg.frame_images) if img is not None]


def _probe_image_transparency(
    file_path: Path,
    root_fd: int,
    rel_path: Path,
    expected_size: int,
    expected_mtime_ns: int,
) -> Literal["opaque", "refresh", "skip"]:
    """Inspect a legacy image anchored under ``root_fd`` to decide whether it needs refresh.

    Open/``fstat`` errors and snapshot mismatches return ``"skip"`` so the row stays marked for
    a later run. Decode errors return ``"refresh"`` so the normal indexing pipeline handles and
    records any persistent failure.
    """
    try:
        fd = open_regular_file_fd(file_path, root_fd=root_fd, relative_path=rel_path)
    except OSError:
        return "skip"
    try:
        try:
            st = os.fstat(fd)
        except OSError:
            return "skip"
        if st.st_size != expected_size or st.st_mtime_ns != expected_mtime_ns:
            return "skip"
        try:
            with os.fdopen(fd, "rb", closefd=False) as fh, open_image(fh) as img:
                return "refresh" if has_visible_transparency(img) else "opaque"
        except Exception:
            return "refresh"
    finally:
        os.close(fd)


def _image_multi_vectors(
    backend: Any, images: Sequence[bytes], device: DeviceUsed
) -> list[MultiVectorRecord | None]:
    """Visual multi-vector records for raw images when the backend has a visual path."""
    fn = getattr(backend, "encode_images_multi_vector", None)
    if not callable(fn) or not images:
        return [None] * len(images)
    decoded = [_decode_rgb(raw) for raw in images]
    ok = [i for i, img in enumerate(decoded) if img is not None]
    out: list[MultiVectorRecord | None] = [None] * len(images)
    if ok:
        records = fn([decoded[i] for i in ok], device=device)
        for i, rec in zip(ok, records, strict=True):
            out[i] = rec
    return out


def _image_vectors_and_records(
    backend: Any,
    items: Sequence[tuple[str, bytes]],
    *,
    pool: PoolMode,
    device: DeviceUsed,
    records: bool,
) -> tuple[dict[str, np.ndarray], dict[str, str], list[MultiVectorRecord | None]]:
    """File vectors, errors and, with ``records``, visual multi-vector records aligned with
    ``items``. A backend whose file vector is its record's mean (OmniEVIE-4B) does both in one
    model pass through ``encode_image_bytes_with_records``."""
    single_pass = getattr(backend, "encode_image_bytes_with_records", None)
    if callable(single_pass):
        by_key, errors = single_pass(items, device=device)
        vectors = {key: rec.mean_f32 for key, rec in by_key.items()}
        return vectors, errors, [by_key.get(key) if records else None for key, _ in items]
    vectors, errors = backend.encode_image_bytes(items, pool=pool, device=device)
    mvs: list[MultiVectorRecord | None] = [None] * len(items)
    if records:
        mvs = _image_multi_vectors(backend, [raw for _, raw in items], device)
    return vectors, errors, mvs


async def _run_in_thread_shielded[T](fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """Run ``fn`` on a worker thread and never return before the thread finishes.

    Prevents single or repeated task cancellations from releasing a GPU
    inference slot while the worker thread is still executing CUDA work.
    """
    fut = asyncio.ensure_future(asyncio.to_thread(fn, *args, **kwargs))
    cancelled = False
    while not fut.done():
        try:
            await asyncio.shield(fut)
        except asyncio.CancelledError:
            cancelled = True
        except Exception:
            if cancelled:
                break
            raise
    if cancelled:
        raise asyncio.CancelledError
    return fut.result()


#: Re-hash files up to 16 MiB at commit time; larger files validate via stat signature
#: ``(dev, ino, size, mtime, ctime)`` so gigabyte videos are not re-read under SQLite lock.
_REHASH_VALIDATE_MAX_BYTES = 16 * 1024 * 1024

#: Video segments per multi-vector call: the backend overlaps one segment's pooling with the
#: next one's forward pass within a call (media-index#84), and a cancelled run, which waits
#: for the call its thread is in, waits for this many segments at most (about 2-3 s of GPU
#: time at OmniEVIE's 3,600-token cap).
_VIDEO_SEGMENTS_PER_CALL = 8

_INDEX_IO_POOL_LOCK = threading.Lock()
_INDEX_IO_POOL: ThreadPoolExecutor | None = None
_OCR_POOL_LOCK = threading.Lock()
_OCR_POOL: ThreadPoolExecutor | None = None
_VIDEO_CPU_POOL_LOCK = threading.Lock()
_VIDEO_CPU_POOL: ThreadPoolExecutor | None = None


def _get_index_io_pool() -> ThreadPoolExecutor:
    """Bounded worker pool for file reads and CPU tensor preparation (isolated from OCR)."""
    global _INDEX_IO_POOL
    if _INDEX_IO_POOL is None:
        with _INDEX_IO_POOL_LOCK:
            if _INDEX_IO_POOL is None:
                workers = min(6, max(2, (os.cpu_count() or 4) // 2))
                _INDEX_IO_POOL = ThreadPoolExecutor(
                    max_workers=workers,
                    thread_name_prefix="mi-idx-io",
                )
    return _INDEX_IO_POOL


def _get_ocr_pool() -> ThreadPoolExecutor:
    """Bounded CPU pool for parallel local OCR across cores."""
    global _OCR_POOL
    if _OCR_POOL is None:
        with _OCR_POOL_LOCK:
            if _OCR_POOL is None:
                workers = max(2, min(24, (os.cpu_count() or 4) - 2))
                _OCR_POOL = ThreadPoolExecutor(
                    max_workers=workers,
                    thread_name_prefix="mi-ocr",
                )
    return _OCR_POOL


def _get_video_cpu_pool() -> ThreadPoolExecutor:
    """Bounded CPU pool for zero-copy video prefetch (hashing, PyAV decode, AutoProcessor)."""
    global _VIDEO_CPU_POOL
    if _VIDEO_CPU_POOL is None:
        with _VIDEO_CPU_POOL_LOCK:
            if _VIDEO_CPU_POOL is None:
                _VIDEO_CPU_POOL = ThreadPoolExecutor(
                    max_workers=_VIDEO_PREFETCH_AHEAD,
                    thread_name_prefix="mi-vid-cpu",
                )
    return _VIDEO_CPU_POOL


async def _wait_future_shielded[T](fut: Future[T]) -> T:
    """Await a ``concurrent.futures.Future`` without returning before its thread finishes."""
    loop = asyncio.get_running_loop()
    wrapped = asyncio.wrap_future(fut, loop=loop)
    cancelled = False
    while not wrapped.done():
        try:
            await asyncio.shield(wrapped)
        except asyncio.CancelledError:
            cancelled = True
        except Exception:
            if cancelled:
                break
            raise
    if cancelled:
        raise asyncio.CancelledError
    return wrapped.result()


async def _drain_background_futures(futures: Sequence[Future[Any]]) -> None:
    """Cancel unstarted futures and wait shielded for running ones (e.g. before closing fds)."""
    running: list[Future[Any]] = []
    for fut in futures:
        if not fut.cancel() and not fut.done():
            running.append(fut)
    if not running:
        return
    loop = asyncio.get_running_loop()
    for fut in running:
        wrapped = asyncio.wrap_future(fut, loop=loop)
        while not wrapped.done():
            with suppress(BaseException):
                await asyncio.shield(wrapped)


def _supports_prepared_encode(backend: Any) -> bool:
    """Return True when ``backend`` supports decoupled prepare+forward without override drift."""
    prepare_fn = getattr(backend, "prepare_image_bytes", None)
    encode_prepared_fn = getattr(backend, "encode_prepared_images", None)
    if not callable(prepare_fn) or not callable(encode_prepared_fn):
        return False
    mro = type(backend).__mro__
    encode_owner = next((cls for cls in mro if "encode_image_bytes" in cls.__dict__), None)
    prepare_owner = next((cls for cls in mro if "prepare_image_bytes" in cls.__dict__), None)
    return encode_owner is not None and encode_owner is prepare_owner


def _supports_prepared_video_encode(backend: Any) -> bool:
    """Return True when ``backend`` supports decoupled video prepare+forward without drift."""
    if not bool(getattr(backend, "supports_native_video", False)):
        return False
    prep_fn = getattr(backend, "prepare_video_frames", None)
    enc_fn = getattr(backend, "encode_prepared_video_frames", None)
    if not callable(prep_fn) or not callable(enc_fn):
        return False
    mro = type(backend).__mro__
    encode_owner = next((cls for cls in mro if "encode_video_frames" in cls.__dict__), None)
    prepare_owner = next((cls for cls in mro if "prepare_video_frames" in cls.__dict__), None)
    return encode_owner is not None and encode_owner is prepare_owner


type _PendingItem = tuple[str, Path, Path, str, int, int, bool]
type _ReadImageItem = tuple[str, str, Path, Path, bytes, str, int, int, bool]
type _ReadOtherItem = tuple[str, str, Path, Path, str, bytes, str, int, int, bool]
type _ReadErrorItem = tuple[str, str, str, int, int, str, bool]


@dataclass(slots=True)
class _ReadWindow:
    """Off-loop disk read (and optional CPU tensor preparation) for one indexing window."""

    read_images: list[_ReadImageItem]
    read_others: list[_ReadOtherItem]
    read_errors: list[_ReadErrorItem]
    prepared: Any = None


def _prepared_nbytes(obj: Any) -> int:
    """Estimate RAM footprint in bytes of prepared tensor/array structures."""
    if obj is None:
        return 0
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return len(obj)
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    # PyTorch tensors expose element_size() * nelement() without importing torch here.
    elem_size = getattr(obj, "element_size", None)
    nelement = getattr(obj, "nelement", None)
    if callable(elem_size) and callable(nelement):
        try:
            return int(elem_size()) * int(nelement())
        except Exception:
            return 0
    if isinstance(obj, dict):
        return sum(_prepared_nbytes(v) for v in obj.values())
    if isinstance(obj, (tuple, list)):
        return sum(_prepared_nbytes(v) for v in obj)
    chunks = getattr(obj, "chunks", None)
    if chunks is not None:
        return _prepared_nbytes(chunks)
    return 0


@dataclass(slots=True)
class _ReadyImageBatch:
    """Pre-read, pre-prepared image batch queued for the dedicated GPU consumer thread."""

    window_len: int
    read_window: _ReadWindow
    ocr_futures: dict[str, Future[ExtractedUnit]]
    raw_bytes: int
    prepared_bytes: int


@dataclass(slots=True)
class _EncodedImageBatch:
    """GPU-encoded image batch queued for the concurrent event-loop batch committer."""

    window_len: int
    read_errors: list[_ReadErrorItem]
    read_images: list[_ReadImageItem]
    vectors: dict[str, np.ndarray]
    batch_errors: dict[str, str]
    mv_by_path: dict[str, MultiVectorRecord | None]
    ocr_futures: dict[str, Future[ExtractedUnit]]
    raw_bytes: int
    device_used: DeviceUsed = "cpu"
    included_cold_load: bool = False
    gpu_elapsed_s: float = 0.0


@dataclass(slots=True)
class _PreparedVideoMedia:
    """CPU-decoded video visual segments, prepared tensors, and 16 kHz mono audio."""

    digest: str
    size: int
    mtime_ns: int
    stat_sig: tuple[int, int, int, int, int] | None
    unchanged_during_decode: bool
    segments: list[VideoVisualSegment]
    prepared_segments: list[dict[str, Any] | None]
    audio_samples: np.ndarray
    sample_rate: int
    nbytes: int = 0
    error: Exception | None = None


def _read_and_prepare_window(
    chunk: Sequence[_PendingItem],
    root_fds: dict[str, int],
    *,
    prepare_backend: Any | None,
    use_pool: PoolMode,
) -> _ReadWindow:
    """Read regular files in ``chunk`` via anchored fds and optionally pre-prepare image tensors."""
    read_images: list[_ReadImageItem] = []
    read_others: list[_ReadOtherItem] = []
    read_errors: list[_ReadErrorItem] = []
    for (
        root_str,
        file_path,
        rel_path,
        kind,
        st_size,
        st_mtime_ns,
        use_deepseek,
    ) in chunk:
        path_str = str(file_path)
        if kind in ("audio", "video"):
            read_others.append(
                (
                    root_str,
                    path_str,
                    file_path,
                    rel_path,
                    kind,
                    b"",
                    "",
                    st_size,
                    st_mtime_ns,
                    use_deepseek,
                )
            )
            continue
        try:
            raw_bytes, digest, real_size, real_mtime = read_regular_file_bytes(
                file_path,
                root_fd=root_fds[root_str],
                relative_path=rel_path,
            )
        except OSError as exc:
            read_errors.append(
                (
                    root_str,
                    path_str,
                    kind,
                    st_size,
                    st_mtime_ns,
                    str(exc),
                    isinstance(exc, FileNotFoundError),
                )
            )
            continue
        if kind == "image":
            read_images.append(
                (
                    root_str,
                    path_str,
                    file_path,
                    rel_path,
                    raw_bytes,
                    digest,
                    real_size,
                    real_mtime,
                    use_deepseek,
                )
            )
        else:
            read_others.append(
                (
                    root_str,
                    path_str,
                    file_path,
                    rel_path,
                    kind,
                    raw_bytes,
                    digest,
                    real_size,
                    real_mtime,
                    use_deepseek,
                )
            )

    prepared: Any = None
    if prepare_backend is not None and read_images and not read_others:
        prepared = prepare_backend.prepare_image_bytes(
            [(item[1], item[4]) for item in read_images],
            pool=use_pool,
            device="cpu",
        )
    return _ReadWindow(
        read_images=read_images,
        read_others=read_others,
        read_errors=read_errors,
        prepared=prepared,
    )


@dataclass(slots=True)
class IndexingState:
    """Mutable progress state reported by ``status``."""

    total_estimated: int = 0
    processed_in_run: int = 0


#: Request states. A request holds its place in line, by id, until it ends.
_UNFINISHED = ("waiting", "running", "paused")
#: Ended requests ``status`` keeps listing: for this many seconds, at most this many.
_ENDED_KEEP_S = 600.0
_ENDED_KEEP_MAX = 64
#: Filesystem types whose folders ``index_folders`` asks consent for (``"network"``). Any
#: other FUSE subtype counts as local.
NETWORK_FSTYPES: frozenset[str] = frozenset(
    {
        "nfs",
        "nfs4",
        "cifs",
        "smb3",
        "smbfs",
        "9p",
        "afs",
        "ceph",
        "glusterfs",
        "lustre",
        "fuse.sshfs",
        "fuse.rclone",
        "fuse.s3fs",
        "fuse.gcsfuse",
    }
)


@dataclass(frozen=True, slots=True)
class _IndexJob:
    """What an ``index_folders`` request indexes, and how; a paused one continues from it."""

    #: Resolved when the request came in, so a folder later swapped for a link stays put.
    roots: tuple[Path, ...]
    #: ``None`` keeps each folder's registered (or inherited) exclusions.
    excludes: tuple[str, ...] | None
    steps: int | None
    batch_size: int
    pool: PoolMode
    device: DeviceRequest
    include_code: bool | None = None

    def join_key(self) -> tuple[Any, ...]:
        """Requests with equal keys index the same thing: their folders as a set, and every
        other field as given (omitted ``excludes`` differs from an explicit list)."""
        return (
            frozenset(self.roots),
            self.excludes,
            self.include_code,
            self.steps,
            self.batch_size,
            self.pool,
            self.device,
        )


#: Fast-first modality grouping order for multi-file indexing runs.
_KIND_ORDER: dict[str, int] = {
    "image": 0,
    "document": 1,
    "code": 2,
    "pdf": 3,
    "audio": 4,
    "video": 5,
}
#: Bounded RAM DataLoader caps (pre-prepared GPU batches + raw bytes + prepared tensors).
_MAX_READY_GPU_BATCHES = 8
_MAX_COMMIT_BACKLOG = 12
_MIN_READY_GPU_BATCHES = 2
_MAX_DATALOADER_BYTES = 3 * 1024 * 1024 * 1024  # 3 GiB (raw + prepared tensors)
#: Number of CPU-fallback batches before ``device="auto"`` re-checks GPU admission.
_CPU_RETRY_GPU_BATCHES = 2
#: Number of videos (and max RAM bytes) to CPU-decode ahead of the GPU consumer.
_VIDEO_PREFETCH_AHEAD = 4
_MIN_VIDEO_PREFETCH_AHEAD = 3  # active video + at least 2 decoding ahead
_MAX_VIDEO_PREFETCH_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB


@dataclass(slots=True)
class _KindProgress:
    """Per-kind progress counters and EWMA throughput observed during a run."""

    total_files: int = 0
    done_files: int = 0
    total_bytes: int = 0
    done_bytes: int = 0
    window_bytes: int = 0
    window_files: int = 0
    window_seconds: float = 0.0
    bytes_per_sec: float | None = None
    files_per_sec: float | None = None
    last_device: DeviceUsed | None = None


@dataclass(eq=False, slots=True)
class _Request:
    """One ``index_folders`` request, from when it comes in until ``status`` forgets it.

    The single record of it: ``status`` lists ``runs``, ``queued`` and ``requests`` from these,
    requests take their turns by ``id``, and ``resume`` runs the ``paused`` ones.
    """

    #: Its place in line too: requests run in id order.
    id: int
    #: What is left to do: a request paused mid-run continues with fewer ``steps``.
    job: _IndexJob
    #: The job as asked, which a later identical request joins.
    key: tuple[Any, ...]
    #: ``waiting`` its turn, ``running`` (walking or indexing), ``paused`` (queued for
    #: ``resume``), or ended: ``done`` or ``failed``.
    state: str = "waiting"
    error: str | None = None
    #: When it ended, on the indexer's clock.
    ended_at: float | None = None
    #: Its folders are still being walked (or wait to be): nothing is found yet.
    scanning: bool = True
    total_files: int = 0
    total_bytes: int = 0
    done_files: int = 0
    done_bytes: int = 0
    #: Each file still to end, by path, at ``(size, kind, deepseek_ocr)`` discovery found.
    left: dict[str, tuple[int, str, bool]] = field(default_factory=dict)
    by_slice: dict[tuple[str, bool], _KindProgress] = field(default_factory=dict)
    _pending_rate: dict[tuple[str, bool], list[int]] = field(default_factory=dict)
    _last_tick_at: float | None = None
    _last_kind: str | None = None
    last_device: DeviceUsed | None = None

    @property
    def roots(self) -> list[str]:
        return [str(root) for root in self.job.roots]

    def start(self) -> None:
        """Its run begins (again): it waits its turn, then walks."""
        self.state = "waiting"
        self.scanning = True
        self.total_files = self.total_bytes = self.done_files = self.done_bytes = 0
        self.left = {}
        self.by_slice = {}
        self._pending_rate = {}
        self._last_tick_at = None
        self._last_kind = None
        self.last_device = None

    def found(
        self,
        files: Iterable[tuple[str, int, str] | tuple[str, int, str, bool]],
        *,
        now: float | None = None,
    ) -> None:
        """The walk ended with ``files`` to index: ``(path, size, kind[, deepseek_ocr])``."""
        left: dict[str, tuple[int, str, bool]] = {}
        by_slice: dict[tuple[str, bool], _KindProgress] = {}
        for item in files:
            if len(item) == 4:
                path, size, kind, use_ds = item
                use_deepseek = bool(use_ds) and kind in ("image", "pdf")
            else:
                path, size, kind = item
                use_deepseek = False
            if path not in left:
                left[path] = (size, kind, use_deepseek)
        for size, kind, use_deepseek in left.values():
            s_key = (kind, use_deepseek)
            ks = by_slice.get(s_key)
            if ks is None:
                ks = _KindProgress()
                by_slice[s_key] = ks
            ks.total_files += 1
            ks.total_bytes += size
        self.left = left
        self.by_slice = by_slice
        self._pending_rate = {}
        self.total_files = len(left)
        self.total_bytes = sum(size for size, _, _ in left.values())
        self.scanning = False
        self._last_tick_at = now if now is not None else time.monotonic()
        self._last_kind = None
        self.last_device = None

    def note_activity(self, now: float | None = None) -> None:
        """Reset rate-sampling anchor after a pause or GPU yield hold."""
        self._last_tick_at = now if now is not None else time.monotonic()

    @staticmethod
    def _emit_window_rate(
        slice_key: tuple[str, bool],
        ks: _KindProgress,
        *,
        device_used: DeviceUsed | None,
        daemon_bps: dict[tuple[str, bool], float] | None = None,
        daemon_fps: dict[tuple[str, bool], float] | None = None,
        on_rate_sample: Callable[[str, bool, DeviceUsed, float, float, int, int], None]
        | None = None,
    ) -> None:
        if ks.window_seconds <= 0.0 or ks.window_files <= 0:
            ks.window_bytes = 0
            ks.window_files = 0
            ks.window_seconds = 0.0
            return
        inst_bps = ks.window_bytes / ks.window_seconds
        inst_fps = ks.window_files / ks.window_seconds
        alpha = 0.3
        if inst_bps > 0.0:
            ks.bytes_per_sec = (
                inst_bps
                if ks.bytes_per_sec is None
                else alpha * inst_bps + (1.0 - alpha) * ks.bytes_per_sec
            )
            if daemon_bps is not None:
                prev_bps = daemon_bps.get(slice_key)
                daemon_bps[slice_key] = (
                    inst_bps if prev_bps is None else alpha * inst_bps + (1.0 - alpha) * prev_bps
                )
        if inst_fps > 0.0:
            ks.files_per_sec = (
                inst_fps
                if ks.files_per_sec is None
                else alpha * inst_fps + (1.0 - alpha) * ks.files_per_sec
            )
            if daemon_fps is not None:
                prev_fps = daemon_fps.get(slice_key)
                daemon_fps[slice_key] = (
                    inst_fps if prev_fps is None else alpha * inst_fps + (1.0 - alpha) * prev_fps
                )
        if on_rate_sample is not None and device_used is not None:
            kind, use_deepseek = slice_key
            on_rate_sample(
                kind,
                use_deepseek,
                device_used,
                inst_bps,
                inst_fps,
                ks.window_files,
                ks.window_bytes,
            )
        ks.window_bytes = 0
        ks.window_files = 0
        ks.window_seconds = 0.0

    def _switch_slice_device(
        self,
        slice_key: tuple[str, bool],
        ks: _KindProgress,
        device_used: DeviceUsed,
        *,
        daemon_bps: dict[tuple[str, bool], float] | None = None,
        daemon_fps: dict[tuple[str, bool], float] | None = None,
        on_rate_sample: Callable[[str, bool, DeviceUsed, float, float, int, int], None]
        | None = None,
    ) -> None:
        """Finalize any buffered window under the old device before switching ``ks``."""
        if ks.last_device is not None and ks.last_device != device_used:
            if ks.window_files > 0 and ks.window_seconds >= 0.05:
                self._emit_window_rate(
                    slice_key,
                    ks,
                    device_used=ks.last_device,
                    daemon_bps=daemon_bps,
                    daemon_fps=daemon_fps,
                    on_rate_sample=on_rate_sample,
                )
            else:
                ks.window_bytes = 0
                ks.window_files = 0
                ks.window_seconds = 0.0
            ks.bytes_per_sec = None
            ks.files_per_sec = None
        ks.last_device = device_used

    def flush_rate(
        self,
        *,
        now: float | None = None,
        device_used: DeviceUsed | None = None,
        daemon_bps: dict[tuple[str, bool], float] | None = None,
        daemon_fps: dict[tuple[str, bool], float] | None = None,
        on_rate_sample: Callable[[str, bool, DeviceUsed, float, float, int, int], None]
        | None = None,
        skip_rate_sample: bool = False,
        min_dt: float | None = None,
        fallback_slices: Iterable[tuple[str, bool]] = (),
        slice_durations: dict[tuple[str, bool], float] | None = None,
        discarded: bool = False,
    ) -> None:
        """Apply accumulated file/byte counts since the last rate tick to EWMA speeds."""
        per_slice = self._pending_rate
        self._pending_rate = {}
        ts = now if now is not None else time.monotonic()
        if skip_rate_sample:
            # Always finalize/reset any switched slice and advance the timing anchor past
            # cold model load — even when every file in the cold batch failed (empty per_slice).
            target_slices: set[tuple[str, bool]] = set(per_slice) | set(fallback_slices)
            if device_used is not None:
                self.last_device = device_used
                for slice_key in target_slices:
                    ks = self.by_slice.get(slice_key)
                    if ks is not None:
                        self._switch_slice_device(
                            slice_key,
                            ks,
                            device_used,
                            daemon_bps=daemon_bps,
                            daemon_fps=daemon_fps,
                            on_rate_sample=on_rate_sample,
                        )
            if math.isfinite(ts):
                self._last_tick_at = ts
            if per_slice:
                self._last_kind = next(iter(per_slice))[0]
            elif target_slices:
                self._last_kind = next(iter(target_slices))[0]
            return
        if not per_slice:
            if (fallback_slices or discarded) and math.isfinite(ts):
                self._last_tick_at = ts
            return
        primary_slice = next(iter(per_slice))
        if device_used is not None:
            self.last_device = device_used
        if not math.isfinite(ts):
            return
        if self._last_tick_at is None:
            self._last_tick_at = ts
            self._last_kind = primary_slice[0]
            if device_used is not None:
                for slice_key in per_slice:
                    ks = self.by_slice.get(slice_key)
                    if ks is not None:
                        self._switch_slice_device(
                            slice_key,
                            ks,
                            device_used,
                            daemon_bps=daemon_bps,
                            daemon_fps=daemon_fps,
                            on_rate_sample=on_rate_sample,
                        )
            return
        raw_dt = ts - self._last_tick_at
        self._last_tick_at = ts
        self._last_kind = primary_slice[0]
        # Switch devices before checking dt so an old unflushed window isn't lost on invalid dt.
        if device_used is not None:
            for slice_key in per_slice:
                ks = self.by_slice[slice_key]
                self._switch_slice_device(
                    slice_key,
                    ks,
                    device_used,
                    daemon_bps=daemon_bps,
                    daemon_fps=daemon_fps,
                    on_rate_sample=on_rate_sample,
                )
        has_valid_min_dt = min_dt is not None and math.isfinite(min_dt) and min_dt > 0.0
        if has_valid_min_dt:
            assert min_dt is not None
            base_dt = raw_dt if (math.isfinite(raw_dt) and raw_dt >= 0.0) else 0.0
            dt = max(base_dt, min_dt)
        else:
            if not math.isfinite(raw_dt) or raw_dt <= 0.0:
                return
            dt = raw_dt
        total_batch_files = sum(v[0] for v in per_slice.values())
        measured_by_slice: dict[tuple[str, bool], float] = {}
        measured_total = 0.0
        if slice_durations:
            for slice_key in per_slice:
                val = slice_durations.get(slice_key, 0.0)
                if math.isfinite(val) and val > 0.0:
                    measured_by_slice[slice_key] = val
                    measured_total += val
        for slice_key, (n_files, n_bytes) in per_slice.items():
            kind, _ = slice_key
            ks = self.by_slice[slice_key]
            if measured_total > 0.0:
                own_dt = measured_by_slice.get(slice_key, 0.0)
                if measured_total <= dt:
                    shared_dt = dt - measured_total
                    share = (n_files / total_batch_files) if total_batch_files > 0 else 1.0
                    kind_dt = own_dt + shared_dt * share
                else:
                    kind_dt = dt * (own_dt / measured_total)
            else:
                kind_dt = dt * (n_files / total_batch_files) if total_batch_files > 0 else dt
            ks.window_bytes += n_bytes
            ks.window_files += n_files
            ks.window_seconds += kind_dt
            min_window = 0.05 if kind in ("video", "audio") else 0.4
            if ks.window_seconds >= min_window:
                self._emit_window_rate(
                    slice_key,
                    ks,
                    device_used=ks.last_device or device_used,
                    daemon_bps=daemon_bps,
                    daemon_fps=daemon_fps,
                    on_rate_sample=on_rate_sample,
                )

    def finalize_rates(
        self,
        *,
        daemon_bps: dict[tuple[str, bool], float] | None = None,
        daemon_fps: dict[tuple[str, bool], float] | None = None,
        on_rate_sample: Callable[[str, bool, DeviceUsed, float, float, int, int], None]
        | None = None,
    ) -> None:
        """Flush any accumulated steady-state windows >= 50 ms when a run finishes or pauses."""
        for slice_key, ks in self.by_slice.items():
            if ks.window_files > 0 and ks.window_seconds >= 0.05:
                self._emit_window_rate(
                    slice_key,
                    ks,
                    device_used=ks.last_device or self.last_device,
                    daemon_bps=daemon_bps,
                    daemon_fps=daemon_fps,
                    on_rate_sample=on_rate_sample,
                )

    def advance_batch(
        self,
        paths: Sequence[str],
        *,
        now: float | None = None,
        device_used: DeviceUsed | None = None,
        daemon_bps: dict[tuple[str, bool], float] | None = None,
        daemon_fps: dict[tuple[str, bool], float] | None = None,
        on_rate_sample: Callable[[str, bool, DeviceUsed, float, float, int, int], None]
        | None = None,
        update_rate: bool = True,
        skip_rate_sample: bool = False,
        min_dt: float | None = None,
    ) -> None:
        """Advance progress for one or more finished files under one shared timing sample."""
        touched_slices: set[tuple[str, bool]] = set()
        for path in paths:
            entry = self.left.pop(path, None)
            if entry is None:
                continue
            size, kind, use_deepseek = entry
            slice_key = (kind, use_deepseek)
            touched_slices.add(slice_key)
            self.done_files += 1
            self.done_bytes += size
            ks = self.by_slice.get(slice_key)
            if ks is None:
                ks = _KindProgress(total_files=1, total_bytes=size)
                self.by_slice[slice_key] = ks
            ks.done_files += 1
            ks.done_bytes += size
            if update_rate:
                acc = self._pending_rate.get(slice_key)
                if acc is None:
                    self._pending_rate[slice_key] = [1, size]
                else:
                    acc[0] += 1
                    acc[1] += size
        if update_rate:
            self.flush_rate(
                now=now,
                device_used=device_used,
                daemon_bps=daemon_bps,
                daemon_fps=daemon_fps,
                on_rate_sample=on_rate_sample,
                skip_rate_sample=skip_rate_sample,
                min_dt=min_dt,
                fallback_slices=touched_slices,
            )

    def advance(
        self,
        path: str,
        *,
        now: float | None = None,
        device_used: DeviceUsed | None = None,
        daemon_bps: dict[tuple[str, bool], float] | None = None,
        daemon_fps: dict[tuple[str, bool], float] | None = None,
        on_rate_sample: Callable[[str, bool, DeviceUsed, float, float, int, int], None]
        | None = None,
        update_rate: bool = True,
        record_pending_rate: bool = True,
        skip_rate_sample: bool = False,
        min_dt: float | None = None,
    ) -> None:
        """``path`` ended, indexed or failed: it counts at its discovered size, once."""
        entry = self.left.pop(path, None)
        if entry is None:
            return
        size, kind, use_deepseek = entry
        slice_key = (kind, use_deepseek)
        self.done_files += 1
        self.done_bytes += size
        ks = self.by_slice.get(slice_key)
        if ks is None:
            ks = _KindProgress(total_files=1, total_bytes=size)
            self.by_slice[slice_key] = ks
        ks.done_files += 1
        ks.done_bytes += size
        if record_pending_rate:
            acc = self._pending_rate.get(slice_key)
            if acc is None:
                self._pending_rate[slice_key] = [1, size]
            else:
                acc[0] += 1
                acc[1] += size
        if update_rate:
            self.flush_rate(
                now=now,
                device_used=device_used,
                daemon_bps=daemon_bps,
                daemon_fps=daemon_fps,
                on_rate_sample=on_rate_sample,
                skip_rate_sample=skip_rate_sample,
                min_dt=min_dt,
                fallback_slices=(slice_key,),
            )

    def _effective_slice_rates(
        self,
        slice_key: tuple[str, bool],
        ks: _KindProgress,
        *,
        daemon_bps: dict[tuple[str, bool], float] | None = None,
        daemon_fps: dict[tuple[str, bool], float] | None = None,
        expected_device_by_slice: dict[tuple[str, bool], DeviceUsed] | None = None,
    ) -> tuple[float | None, float | None]:
        expected_dev = (
            expected_device_by_slice.get(slice_key)
            if expected_device_by_slice is not None
            else None
        )
        local_matches = expected_dev is None or ks.last_device == expected_dev
        bps = (ks.bytes_per_sec if local_matches else None) or (
            daemon_bps.get(slice_key) if daemon_bps else None
        )
        fps = (ks.files_per_sec if local_matches else None) or (
            daemon_fps.get(slice_key) if daemon_fps else None
        )
        return bps, fps

    def eta_seconds(
        self,
        daemon_bps: dict[tuple[str, bool], float] | None = None,
        daemon_fps: dict[tuple[str, bool], float] | None = None,
        *,
        expected_device_by_slice: dict[tuple[str, bool], DeviceUsed] | None = None,
        prior_seconds: Callable[[str, bool, int, int], float] | None = None,
        cold_load_seconds: float = 0.0,
    ) -> float | None:
        """Estimate remaining seconds across every unfinished modality slice."""
        if self.scanning:
            return None
        total_eta = 0.0
        has_remaining = False
        for slice_key, ks in self.by_slice.items():
            kind, use_deepseek = slice_key
            rem_files = max(0, ks.total_files - ks.done_files)
            if rem_files == 0:
                continue
            has_remaining = True
            rem_bytes = max(0, ks.total_bytes - ks.done_bytes)
            bps, fps = self._effective_slice_rates(
                slice_key,
                ks,
                daemon_bps=daemon_bps,
                daemon_fps=daemon_fps,
                expected_device_by_slice=expected_device_by_slice,
            )
            if kind in _BYTE_PRIMARY_KINDS:
                if bps is not None and bps > 0.0 and rem_bytes > 0:
                    total_eta += rem_bytes / bps
                elif fps is not None and fps > 0.0:
                    total_eta += rem_files / fps
                elif prior_seconds is not None:
                    total_eta += prior_seconds(kind, use_deepseek, rem_files, rem_bytes)
                else:
                    total_eta += rem_files * ESTIMATED_SECONDS_BY_KIND.get(
                        kind, ESTIMATED_SECONDS_PER_IMAGE
                    )
            else:
                if fps is not None and fps > 0.0:
                    total_eta += rem_files / fps
                elif bps is not None and bps > 0.0 and rem_bytes > 0:
                    total_eta += rem_bytes / bps
                elif prior_seconds is not None:
                    total_eta += prior_seconds(kind, use_deepseek, rem_files, rem_bytes)
                else:
                    total_eta += rem_files * ESTIMATED_SECONDS_BY_KIND.get(
                        kind, ESTIMATED_SECONDS_PER_IMAGE
                    )
        if has_remaining and cold_load_seconds > 0.0:
            total_eta += cold_load_seconds
        return round(total_eta, 1)

    def _by_kind_summary(
        self,
        *,
        daemon_bps: dict[tuple[str, bool], float] | None = None,
        daemon_fps: dict[tuple[str, bool], float] | None = None,
        expected_device_by_slice: dict[tuple[str, bool], DeviceUsed] | None = None,
    ) -> dict[str, dict[str, Any]]:
        grouped: dict[str, list[tuple[tuple[str, bool], _KindProgress]]] = {}
        for slice_key, ks in self.by_slice.items():
            if ks.total_files <= 0:
                continue
            grouped.setdefault(slice_key[0], []).append((slice_key, ks))
        by_kind_out: dict[str, dict[str, Any]] = {}
        for kind in sorted(grouped, key=lambda k: (_KIND_ORDER.get(k, 99), k)):
            entries = grouped[kind]
            tot_files = sum(ks.total_files for _, ks in entries)
            done_files = sum(ks.done_files for _, ks in entries)
            tot_bytes = sum(ks.total_bytes for _, ks in entries)
            done_bytes = sum(ks.done_bytes for _, ks in entries)
            # Prefer rate from an unfinished slice (or the first slice with a rate).
            chosen_bps: float | None = None
            chosen_fps: float | None = None
            ordered = sorted(entries, key=lambda item: (item[1].done_files >= item[1].total_files,))
            for slice_key, ks in ordered:
                bps, fps = self._effective_slice_rates(
                    slice_key,
                    ks,
                    daemon_bps=daemon_bps,
                    daemon_fps=daemon_fps,
                    expected_device_by_slice=expected_device_by_slice,
                )
                if chosen_bps is None and bps is not None:
                    chosen_bps = bps
                if chosen_fps is None and fps is not None:
                    chosen_fps = fps
                if chosen_bps is not None and chosen_fps is not None:
                    break
            by_kind_out[kind] = {
                "total_files": tot_files,
                "done_files": done_files,
                "total_bytes": tot_bytes,
                "done_bytes": done_bytes,
                "bytes_per_sec": round(chosen_bps, 1) if chosen_bps is not None else None,
                "files_per_sec": round(chosen_fps, 3) if chosen_fps is not None else None,
            }
        return by_kind_out

    def progress(
        self,
        *,
        daemon_bps: dict[tuple[str, bool], float] | None = None,
        daemon_fps: dict[tuple[str, bool], float] | None = None,
        expected_device_by_slice: dict[tuple[str, bool], DeviceUsed] | None = None,
        prior_seconds: Callable[[str, bool, int, int], float] | None = None,
        cold_load_seconds: float = 0.0,
    ) -> dict[str, Any]:
        return {
            "scanning": self.scanning,
            "total_files": self.total_files,
            "total_bytes": self.total_bytes,
            "done_files": self.done_files,
            "done_bytes": self.done_bytes,
            "eta_seconds": self.eta_seconds(
                daemon_bps,
                daemon_fps,
                expected_device_by_slice=expected_device_by_slice,
                prior_seconds=prior_seconds,
                cold_load_seconds=cold_load_seconds,
            ),
            "by_kind": self._by_kind_summary(
                daemon_bps=daemon_bps,
                daemon_fps=daemon_fps,
                expected_device_by_slice=expected_device_by_slice,
            ),
        }

    def as_run(
        self,
        *,
        daemon_bps: dict[tuple[str, bool], float] | None = None,
        daemon_fps: dict[tuple[str, bool], float] | None = None,
        expected_device_by_slice: dict[tuple[str, bool], DeviceUsed] | None = None,
        prior_seconds: Callable[[str, bool, int, int], float] | None = None,
        cold_load_seconds: float = 0.0,
    ) -> dict[str, Any]:
        """Its ``status`` ``runs`` entry, while it waits or runs."""
        return {
            "request": self.id,
            "roots": self.roots,
            "state": "running",
            **self.progress(
                daemon_bps=daemon_bps,
                daemon_fps=daemon_fps,
                expected_device_by_slice=expected_device_by_slice,
                prior_seconds=prior_seconds,
                cold_load_seconds=cold_load_seconds,
            ),
        }

    def as_dict(
        self,
        *,
        daemon_bps: dict[tuple[str, bool], float] | None = None,
        daemon_fps: dict[tuple[str, bool], float] | None = None,
        expected_device_by_slice: dict[tuple[str, bool], DeviceUsed] | None = None,
        prior_seconds: Callable[[str, bool, int, int], float] | None = None,
        cold_load_seconds: float = 0.0,
    ) -> dict[str, Any]:
        """Its ``status`` ``requests`` entry."""
        return {
            "request": self.id,
            "roots": self.roots,
            "state": self.state,
            **self.progress(
                daemon_bps=daemon_bps,
                daemon_fps=daemon_fps,
                expected_device_by_slice=expected_device_by_slice,
                prior_seconds=prior_seconds,
                cold_load_seconds=cold_load_seconds,
            ),
            "error": self.error,
        }


def _pool_vectors(vectors: Sequence[np.ndarray], pool: PoolMode) -> np.ndarray:
    """Pool multiple unit vectors into one L2-normalized file layout vector."""
    mat = np.stack([np.asarray(v, dtype=np.float32) for v in vectors], axis=0)
    pooled = mat.max(axis=0) if pool == "max" else mat.mean(axis=0)
    return l2_normalize_rows(pooled)


#: How a walk opens each folder below its root: never through a link.
_WALK_DIR_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_DIRECTORY", 0)
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_CLOEXEC", 0)
)

#: The errors of a lookup that show its path gone, or reached through a link a walk does not
#: follow (``O_NOFOLLOW`` on a folder's link fails with ``ENOTDIR`` on Linux, ``ELOOP`` elsewhere).
_GONE_ERRNOS = frozenset({errno.ENOENT, errno.ENOTDIR, errno.ELOOP})


def _exclude_paths(resolved_root: Path, excludes: Sequence[str]) -> frozenset[Path]:
    """The folders ``excludes`` names, relative to ``resolved_root`` or absolute, resolved as far
    as they resolve. One through a symlink loop is kept as it is, as Python 3.13's
    ``Path.resolve`` does, rather than raised on, as 3.12's does: a walk enters no folder there,
    and the walk and the lookups after it resolve it at different times."""
    return frozenset(Path(os.path.realpath(resolved_root / ex)) for ex in excludes)


def _walks_into(abs_dir: Path, exclude_paths: frozenset[Path]) -> bool:
    """Whether a walk goes into ``abs_dir``, a folder below its root."""
    return not is_skipped_dir(abs_dir) and abs_dir not in exclude_paths


def _walked_kind(abs_path: Path, st: os.stat_result, *, include_code: bool) -> str | None:
    """The kind a walk indexes ``abs_path`` as, from its ``lstat`` ``st``; ``None`` for one it
    passes over: a link, a folder or other file that is not regular, or a kind it skips."""
    if not stat.S_ISREG(st.st_mode):
        return None
    return classify_file_kind(abs_path, include_code=include_code)


def _same_directory(resolved_root: Path, root_fd: int) -> bool:
    """Whether ``resolved_root`` still names the folder ``root_fd`` was opened on."""
    try:
        live_fd = open_directory_fd(resolved_root)
    except OSError:
        return False
    try:
        live, anchored = os.fstat(live_fd), os.fstat(root_fd)
    finally:
        os.close(live_fd)
    return (live.st_dev, live.st_ino) == (anchored.st_dev, anchored.st_ino)


def _would_walk(
    resolved_root: Path,
    root_fd: int,
    path: str,
    exclude_paths: frozenset[Path],
    *,
    include_code: bool,
) -> bool:
    """Whether a walk of ``root_fd``, the folder ``resolved_root``, would find ``path`` now.

    It is looked up as the walk reaches it: each folder opened without following links, and
    skipped as the walk skips it. The file is only ``stat``-ed, as the walk does: one it lists
    but cannot open, as a failed file can be, is found. An error that shows the path gone or
    behind a link answers ``False``; any other ``True``, as a walk that cannot read part of its
    folder prunes nothing.
    """
    abs_path = Path(path)
    try:
        parts = abs_path.relative_to(resolved_root).parts
    except ValueError:
        return False
    # The walk names each file ``str(resolved_root / rel)``; a path spelled otherwise is not one.
    if not parts or ".." in parts or str(resolved_root.joinpath(*parts)) != path:
        return False
    cur_fd = root_fd
    try:
        abs_dir = resolved_root
        for part in parts[:-1]:
            abs_dir = abs_dir / part
            if not _walks_into(abs_dir, exclude_paths):
                return False
            next_fd = os.open(part, _WALK_DIR_FLAGS, dir_fd=cur_fd)
            if cur_fd != root_fd:
                os.close(cur_fd)
            cur_fd = next_fd
        st = os.stat(parts[-1], dir_fd=cur_fd, follow_symlinks=False)
    except OSError as exc:
        return exc.errno not in _GONE_ERRNOS
    finally:
        if cur_fd != root_fd:
            os.close(cur_fd)
    return _walked_kind(abs_path, st, include_code=include_code) is not None


def _still_missing(
    resolved_root: Path,
    root_fd: int,
    excludes: Sequence[str],
    paths: Sequence[str],
    *,
    include_code: bool,
) -> list[str] | None:
    """Those of ``paths`` that a walk of ``root_fd``, the folder ``resolved_root``, would still
    not find, each looked up again now (:func:`_would_walk`), with ``excludes`` as they resolve
    now. ``None`` once ``resolved_root`` names another folder than ``root_fd``: the folder
    walked can no longer tell what is gone.
    """
    if not _same_directory(resolved_root, root_fd):
        return None
    exclude_paths = _exclude_paths(resolved_root, excludes)
    return [
        path
        for path in paths
        if not _would_walk(resolved_root, root_fd, path, exclude_paths, include_code=include_code)
    ]


def _discover_files_anchored(
    resolved_root: Path,
    root_fd: int,
    excludes: Sequence[str] = (),
    *,
    include_code: bool = False,
) -> tuple[list[tuple[Path, Path, str, int, int]], bool]:
    """Walk an already-opened verified root directory descriptor without following symlinks.

    Returns ``([(abs_path, rel_path, kind, size, mtime_ns), ...], scan_complete)``.
    Every subdirectory is opened via ``O_NOFOLLOW | O_DIRECTORY`` relative to its
    parent descriptor so concurrent pathname swaps cannot escape ``root_fd``.
    """
    exclude_paths = _exclude_paths(resolved_root, excludes)
    found: list[tuple[Path, Path, str, int, int]] = []
    scan_error = False

    def _walk(cur_fd: int, rel_dir: Path) -> None:
        nonlocal scan_error
        try:
            with os.scandir(cur_fd) as it:
                entries = sorted(it, key=lambda e: e.name)
        except OSError:
            scan_error = True
            return

        subdirs: list[tuple[str, Path]] = []
        for entry in entries:
            name = entry.name
            rel_path = rel_dir / name if str(rel_dir) != "." else Path(name)
            abs_path = resolved_root / rel_path
            try:
                st = entry.stat(follow_symlinks=False)
            except OSError:
                scan_error = True
                continue
            if stat.S_ISLNK(st.st_mode):
                continue
            if stat.S_ISDIR(st.st_mode):
                if _walks_into(abs_path, exclude_paths):
                    subdirs.append((name, rel_path))
                continue
            kind = _walked_kind(abs_path, st, include_code=include_code)
            if kind is None:
                continue
            found.append((abs_path, rel_path, kind, st.st_size, st.st_mtime_ns))

        for name, sub_rel in subdirs:
            try:
                sub_fd = os.open(name, _WALK_DIR_FLAGS, dir_fd=cur_fd)
            except OSError:
                scan_error = True
                continue
            try:
                _walk(sub_fd, sub_rel)
            finally:
                os.close(sub_fd)

    _walk(root_fd, Path("."))
    return found, not scan_error


def _discover_images_anchored(
    resolved_root: Path,
    root_fd: int,
    excludes: Sequence[str] = (),
) -> tuple[list[tuple[Path, Path, int, int]], bool]:
    """Backwards-compatible anchored image-only discovery helper."""
    entries, complete = _discover_files_anchored(
        resolved_root, root_fd, excludes=excludes, include_code=False
    )
    images = [
        (abs_p, rel_p, sz, mt)
        for abs_p, rel_p, kind, sz, mt in entries
        if kind == "image" and is_supported_image(abs_p)
    ]
    return images, complete


def _walk_anchored(
    resolved_root: Path,
    root_fd: int,
    excludes: Sequence[str],
    *,
    include_code: bool,
) -> tuple[list[tuple[Path, Path, str, int, int]], set[str], bool]:
    """:func:`_discover_files_anchored`, with the set of paths it found, built off the loop."""
    found, complete = _discover_files_anchored(
        resolved_root, root_fd, excludes=excludes, include_code=include_code
    )
    return found, {str(abs_path) for abs_path, _, _, _, _ in found}, complete


def _discover_with_stats(
    resolved_root: Path,
    excludes: Sequence[str] = (),
    *,
    include_code: bool = False,
) -> tuple[list[tuple[Path, Path, str, int, int]], bool]:
    """Walk the already-resolved ``resolved_root`` like :func:`discover_files`, keeping each
    file's size and mtime. It is opened without following links: one swapped in since it was
    resolved is not walked."""
    try:
        root_fd = open_directory_fd(resolved_root)
    except OSError:
        return [], False
    try:
        return _discover_files_anchored(
            resolved_root, root_fd, excludes=excludes, include_code=include_code
        )
    finally:
        os.close(root_fd)


def discover_files(
    root: Path,
    excludes: Sequence[str] = (),
    *,
    include_code: bool = False,
) -> tuple[list[tuple[Path, str]], bool]:
    """Walk ``root`` yielding safe regular indexable ``(path, kind)`` pairs."""
    entries, scan_complete = _discover_with_stats(
        root.expanduser().resolve(), excludes, include_code=include_code
    )
    return [(abs_path, kind) for abs_path, _, kind, _, _ in entries], scan_complete


def discover_images(root: Path, excludes: Sequence[str] = ()) -> tuple[list[Path], bool]:
    """Walk ``root`` yielding safe regular images and whether the scan completed cleanly."""
    resolved_root = root.expanduser().resolve()
    try:
        root_fd = open_directory_fd(resolved_root)
    except OSError:
        return [], False
    try:
        entries, scan_complete = _discover_images_anchored(
            resolved_root, root_fd, excludes=excludes
        )
    finally:
        os.close(root_fd)
    return [abs_path for abs_path, _, _, _ in entries], scan_complete


def _resolve_roots(roots: Iterable[str]) -> tuple[Path, ...]:
    """The folders ``roots`` name, resolved, each once, in order. Missing parts are allowed; a
    symlink loop, a malformed path, or a ``~user`` naming no user is ``invalid_request``.
    ``Path.resolve`` will not do: 3.14's passes a loop through."""
    if not hasattr(os.path, "ALLOW_MISSING"):
        raise RuntimeError(
            "media-index needs os.path.realpath(strict=os.path.ALLOW_MISSING), which Python "
            "3.12.11+ and 3.13.4+ have, to resolve folders without passing symlink loops through"
        )
    resolved: dict[Path, None] = {}
    for root in roots:
        try:
            expanded = os.path.expanduser(root)
            if expanded.startswith("~"):
                raise ValueError("no such user")
            resolved[Path(os.path.realpath(expanded, strict=os.path.ALLOW_MISSING))] = None
        except (OSError, ValueError) as exc:
            raise ProtocolError("invalid_request", f"Cannot resolve {root!r}: {exc}") from exc
    return tuple(resolved)


def _overlap(a: Iterable[Path], b: Iterable[Path]) -> bool:
    """Whether a folder in ``a`` is one in ``b``, inside it, or around it."""
    others = tuple(b)
    return any(x.is_relative_to(y) or y.is_relative_to(x) for x in a for y in others)


def _read_mountinfo() -> str:
    """This process's mount table, ``/proc/self/mountinfo``; empty where there is none."""
    try:
        return os.fsdecode(Path("/proc/self/mountinfo").read_bytes())
    except OSError:
        return ""


def _unescape_mount_path(field: str) -> str:
    r"""A mountinfo path field with the kernel's escapes undone: ``\040`` (space), ``\011``
    (tab), ``\012`` (newline) and ``\134`` (backslash), and only those."""
    raw = re.sub(rb"\\(040|011|012|134)", lambda m: bytes([int(m[1], 8)]), os.fsencode(field))
    return os.fsdecode(raw)


@dataclass(frozen=True, slots=True)
class _Mount:
    """One line of ``/proc/self/mountinfo``."""

    id: int
    parent: int
    point: Path
    fstype: str


def _parse_mountinfo(mountinfo: str) -> list[_Mount]:
    """The mounts ``mountinfo`` lists, in its order, read as the kernel writes them: one per
    line, fields separated by single spaces, optional fields ending at a ``-`` field."""
    mounts = []
    for line in mountinfo.split("\n"):
        fields = line.split(" ")
        try:
            end = fields.index("-", 6)
            mounts.append(
                _Mount(
                    id=int(fields[0]),
                    parent=int(fields[1]),
                    point=Path(_unescape_mount_path(fields[4])),
                    fstype=fields[end + 1],
                )
            )
        except (ValueError, IndexError):
            continue
    return mounts


def _fstype_of(path: Path, mountinfo: str) -> str | None:
    """The type of the filesystem ``path`` lies on, by the mounts in ``mountinfo``.

    A path lookup crosses the first mount point it meets, then goes on within that mount, so
    this follows mounts from the top by their parent ids, at each step into the child mounted
    nearest the top of the path (the last of those on one point, which covers the others). A
    mount covered by one made later on the same point or one around it is not reached."""
    mounts = _parse_mountinfo(mountinfo)
    ids = {mount.id for mount in mounts}
    children = [mount for mount in mounts if mount.parent not in ids or mount.parent == mount.id]
    current: _Mount | None = None
    seen: set[int] = set()
    while around := [m for m in children if path.is_relative_to(m.point) and m.id not in seen]:
        nearest = min(len(m.point.parts) for m in around)
        current = [m for m in around if len(m.point.parts) == nearest][-1]
        seen.add(current.id)
        children = [mount for mount in mounts if mount.parent == current.id]
    return None if current is None else current.fstype


def _is_transient_device_error(exc: BaseException) -> bool:
    """GPU admission denials and CUDA out-of-memory (torch or CTranslate2) errors."""
    if isinstance(exc, ProtocolError):
        return exc.code in ("insufficient_vram", "gpu_unavailable")
    return type(exc).__name__ == "OutOfMemoryError" or (
        isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()
    )


#: Max bytes of newly generated vectors persisted to ``ephemeral_vectors`` per v2 call.
_MAX_EPHEMERAL_CACHE_BATCH_BYTES = 32 * 1024 * 1024
#: Maximum image/modality items read into memory per encoding chunk in v2 path commands.
_PATH_ENCODE_BATCH_SIZE = 256
#: Chunk size (1 MiB) used when stream-copying audio/video into private 0600 decode snapshots.
_MEDIA_SNAPSHOT_CHUNK_BYTES = 1024 * 1024


def _has_surrogates(value: str) -> bool:
    """Return True if ``value`` contains surrogate-escaped bytes that SQLite TEXT cannot store."""
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return True
    return False


def _wire_json_len(value: Any) -> int:
    """Serialized byte length matching ``server.py``'s ASCII-escaped JSON wire encoder."""
    return len(json.dumps(value, separators=(",", ":"), ensure_ascii=True).encode("ascii"))


@dataclass(slots=True)
class _PathCheck:
    """Result of resolving, validating, classifying, and hashing one caller-supplied path."""

    raw: str
    resolved: Path | None = None
    modality: str | None = None
    status: str = "ok"
    sha256: str | None = None
    size: int = 0
    mtime_ns: int = 0
    error: str | None = None


@dataclass(slots=True)
class _NonImageBuildResult:
    """Extracted file vector, units, and fallback provenance from ``_build_non_image_units``."""

    vector: np.ndarray
    units: list[UnitRecord]
    used_filename_fallback: bool = False
    decode_fallback: bool = False


@dataclass(slots=True)
class _EncodedPathResult:
    """Unified output of ``_encode_path_checks`` across all v2 path commands."""

    vector: np.ndarray
    unit_count: int
    units: list[UnitRecord | UnitVectorRow] | None = None


@dataclass(slots=True)
class _FileSnapshot:
    """Zero-copy pinned regular-file descriptor (never writes temp copies to disk)."""

    decode_path: Path
    raw_bytes: bytes
    sha256: str
    size: int
    mtime_ns: int
    _fd: int = -1
    # (st_dev, st_ino, st_size, st_mtime_ns, st_ctime_ns, st_nlink)
    _fstat_sig: tuple[int, int, int, int, int, int] | None = None

    @property
    def commit_stat_sig(self) -> tuple[int, int, int, int, int] | None:
        if self._fstat_sig is None:
            return None
        dev, ino, size, mtime_ns, ctime_ns, _nlink = self._fstat_sig
        return (dev, ino, size, mtime_ns, ctime_ns)

    def still_unchanged(self) -> bool:
        """True if the pinned inode's content has not been mutated in place since hashing.

        Atomic rename/replace unlinks the inode (dropping ``st_nlink`` and bumping
        ``st_ctime_ns``) without modifying its bytes; in-place writes change ``st_size`` /
        ``st_mtime_ns``, and write+utime bumps ``st_ctime_ns`` while ``st_nlink`` is unchanged.
        """
        if self._fd < 0 or self._fstat_sig is None:
            return True
        try:
            st = os.fstat(self._fd)
        except OSError:
            return False
        dev, ino, size, mtime_ns, ctime_ns, nlink = self._fstat_sig
        if (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns) != (dev, ino, size, mtime_ns):
            return False
        return not (st.st_ctime_ns != ctime_ns and st.st_nlink == nlink)

    def close(self) -> None:
        """Close any pinned regular-file descriptor without masking caller errors."""
        if self._fd >= 0:
            fd = self._fd
            self._fd = -1
            with suppress(OSError):
                os.close(fd)


class _SnapshotStorageError(OSError):
    """Transient resource error opening a media snapshot (not a defect of the source file)."""

    def __init__(self, exc: OSError) -> None:
        if exc.errno is not None:
            if exc.filename2 is not None:
                super().__init__(exc.errno, exc.strerror, exc.filename, None, exc.filename2)
            elif exc.filename is not None:
                super().__init__(exc.errno, exc.strerror, exc.filename)
            else:
                super().__init__(exc.errno, exc.strerror)
        else:
            super().__init__(*exc.args)
        self.__cause__ = exc


def _safe_utf8_text(text: str) -> str:
    """Replace lone surrogate code points so text encoders always receive valid UTF-8."""
    return text.encode("utf-8", errors="replace").decode("utf-8")


def _create_stable_media_snapshot(
    path: Path,
    *,
    root_fd: int | None = None,
    relative_path: Path | None = None,
) -> _FileSnapshot:
    """Pin ``path`` by open regular-file descriptor and hash it in place (zero ``/tmp`` copy).

    The pinned descriptor stays open on Linux as ``/proc/self/fd/<fd>`` so decoders read the
    exact same inode even if the path is renamed or replaced, without copying multi-GB media
    files into ``/tmp``. In-place mutations are caught via ``still_unchanged()`` (``fstat``
    dev/ino/size/mtime/ctime) before caching or committing.
    """
    fd = open_regular_file_fd(path, root_fd=root_fd, relative_path=relative_path)
    try:
        st_before = os.fstat(fd)
        hasher = hashlib.sha256()
        total = 0
        with os.fdopen(fd, "rb", closefd=False) as src_fh:
            while True:
                chunk = src_fh.read(_MEDIA_SNAPSHOT_CHUNK_BYTES)
                if not chunk:
                    break
                hasher.update(chunk)
                total += len(chunk)
        os.lseek(fd, 0, os.SEEK_SET)
        snap = _FileSnapshot(
            decode_path=Path(f"/proc/self/fd/{fd}"),
            raw_bytes=b"",
            sha256=hasher.hexdigest(),
            size=total,
            mtime_ns=st_before.st_mtime_ns,
            _fd=fd,
            _fstat_sig=(
                st_before.st_dev,
                st_before.st_ino,
                st_before.st_size,
                st_before.st_mtime_ns,
                st_before.st_ctime_ns,
                st_before.st_nlink,
            ),
        )
        fd = -1
        return snap
    finally:
        if fd >= 0:
            with suppress(OSError):
                os.close(fd)


def _open_modality_snapshot(
    modality: str, path: Path, *, materialize_path: bool = False
) -> _FileSnapshot:
    """Open and hash ``path`` once without writing temp files to disk."""
    if modality in ("audio", "video"):
        return _create_stable_media_snapshot(path)
    if not materialize_path:
        raw_b, digest, size, mtime_ns = read_regular_file_bytes(path)
        return _FileSnapshot(
            decode_path=path,
            raw_bytes=raw_b,
            sha256=digest,
            size=size,
            mtime_ns=mtime_ns,
        )
    fd = open_regular_file_fd(path)
    try:
        st_before = os.fstat(fd)
        with os.fdopen(fd, "rb", closefd=False) as src_fh:
            raw_b = src_fh.read()
        os.lseek(fd, 0, os.SEEK_SET)
        digest = hashlib.sha256(raw_b).hexdigest()
        snap = _FileSnapshot(
            decode_path=Path(f"/proc/self/fd/{fd}"),
            raw_bytes=raw_b,
            sha256=digest,
            size=len(raw_b),
            mtime_ns=st_before.st_mtime_ns,
            _fd=fd,
            _fstat_sig=(
                st_before.st_dev,
                st_before.st_ino,
                st_before.st_size,
                st_before.st_mtime_ns,
                st_before.st_ctime_ns,
                st_before.st_nlink,
            ),
        )
        fd = -1
        return snap
    finally:
        if fd >= 0:
            with suppress(OSError):
                os.close(fd)


def _prepare_video_item_cpu(
    file_path: Path,
    *,
    root_fd: int,
    relative_path: Path,
    audio_options: AudioPipelineOptions,
    backend: Any,
    can_prepare_video: bool,
    native_video: bool,
) -> _PreparedVideoMedia:
    """Pin, hash, and CPU-decode one video (zero ``/tmp`` copy, outside GPU lock)."""
    snap: _FileSnapshot | None = None
    try:
        snap = _create_stable_media_snapshot(
            file_path,
            root_fd=root_fd,
            relative_path=relative_path,
        )
        segments, audio_samples, sample_rate = extract_video_media_cpu(
            snap.decode_path,
            target_sample_rate=audio_options.sample_rate,
            include_jpeg=not native_video,
        )
        prepared_segments: list[dict[str, Any] | None] = []
        keep_raw_frames = gives_video_records(backend)
        if can_prepare_video:
            for seg_i, seg in enumerate(segments):
                frames = _segment_frames(seg)
                if frames:
                    prepared_segments.append(
                        backend.prepare_video_frames(
                            frames,
                            duration_sec=max(seg.end_sec - seg.start_sec, 1e-3),
                        )
                    )
                    if not keep_raw_frames:
                        # Drop full-resolution RGB PIL buffers once tensors are prepared so
                        # long 4K videos do not retain gigabytes of uncompressed bitmaps.
                        segments[seg_i] = VideoVisualSegment(
                            unit_index=seg.unit_index,
                            start_sec=seg.start_sec,
                            end_sec=seg.end_sec,
                            frame_images=(),
                            pil_frames=(),
                        )
                else:
                    prepared_segments.append(None)
        unchanged = snap.still_unchanged()
        seg_bytes = sum(
            sum(len(b) for b in seg.frame_images)
            + sum(img.width * img.height * 3 for img in seg.pil_frames)
            for seg in segments
        )
        total_bytes = seg_bytes + _prepared_nbytes(prepared_segments) + int(audio_samples.nbytes)
        return _PreparedVideoMedia(
            digest=snap.sha256,
            size=snap.size,
            mtime_ns=snap.mtime_ns,
            stat_sig=snap.commit_stat_sig,
            unchanged_during_decode=unchanged,
            segments=segments,
            prepared_segments=prepared_segments,
            audio_samples=audio_samples,
            sample_rate=sample_rate,
            nbytes=total_bytes,
        )
    except Exception as exc:
        return _PreparedVideoMedia(
            digest="",
            size=0,
            mtime_ns=0,
            stat_sig=None,
            unchanged_during_decode=False,
            segments=[],
            prepared_segments=[],
            audio_samples=np.zeros(0, dtype=np.float32),
            sample_rate=audio_options.sample_rate,
            error=exc,
        )
    finally:
        if snap is not None:
            snap.close()


def _rebind_units(
    units: Sequence[UnitRecord],
    source_path: Path,
    target_path: Path,
) -> list[UnitRecord]:
    """Rewrite unit_id path prefixes from a snapshot/representative path to a target path."""
    if source_path == target_path:
        return list(units)
    src = str(source_path)
    dst = str(target_path)
    return [
        replace(u, unit_id=u.unit_id.replace(src, dst, 1)) if u.unit_id.startswith(src) else u
        for u in units
    ]


def _partition_verified_group(
    group: list[tuple[int, _PathCheck]],
    rep_resolved: Path,
    decoded_digest: str,
    decoded_size: int,
    decoded_mtime_ns: int,
) -> tuple[
    list[tuple[int, _PathCheck]],
    list[tuple[int, _PathCheck]],
    dict[int, tuple[str, str]],
]:
    """Verify every distinct path in a deduplicated group matches ``decoded_digest``."""
    matched: list[tuple[int, _PathCheck]] = []
    mismatched: list[tuple[int, _PathCheck]] = []
    path_failures: dict[int, tuple[str, str]] = {}
    verified_cache: dict[Path, tuple[str, int, int] | tuple[str, str]] = {}

    for idx, chk in group:
        assert chk.resolved is not None
        if chk.resolved == rep_resolved:
            chk.sha256 = decoded_digest
            chk.size = decoded_size
            chk.mtime_ns = decoded_mtime_ns
            matched.append((idx, chk))
            continue

        cached = verified_cache.get(chk.resolved)
        if cached is None:
            try:
                cached = hash_regular_file_sha256(chk.resolved)
            except FileNotFoundError as exc:
                cached = ("missing", str(exc))
            except OSError as exc:
                cached = ("error", str(exc))
            verified_cache[chk.resolved] = cached

        if len(cached) == 2:
            path_failures[idx] = cached
            continue
        cur_digest, cur_size, cur_mtime_ns = cached
        chk.sha256 = cur_digest
        chk.size = cur_size
        chk.mtime_ns = cur_mtime_ns
        if cur_digest == decoded_digest:
            matched.append((idx, chk))
        else:
            mismatched.append((idx, chk))

    return matched, mismatched, path_failures


def _lookup_known_digest(
    known_digests: KnownDigests,
    index: int,
    raw: str,
    resolved: Path,
) -> str | None:
    """Return the caller's known digest for request path ``index``.

    A list is aligned with the request paths. A mapping is looked up by the raw path first,
    then by the resolved path.
    """
    if isinstance(known_digests, list):
        return known_digests[index]
    if raw in known_digests:
        return known_digests[raw]
    return known_digests.get(str(resolved))


def _inspect_and_hash_paths(
    paths: Sequence[str],
    *,
    modalities_filter: frozenset[str] | None = None,
    compute_hash: bool = True,
) -> list[_PathCheck]:
    """Resolve, stat, classify, and stream-hash caller paths off the event loop."""
    out: list[_PathCheck] = []
    hash_cache: dict[Path, tuple[str, int, int]] = {}
    for raw in paths:
        try:
            expanded = os.path.expanduser(raw)
            if expanded.startswith("~"):
                raise ValueError("no such user")
            resolved = Path(os.path.realpath(expanded, strict=os.path.ALLOW_MISSING))
        except (OSError, ValueError) as exc:
            out.append(_PathCheck(raw=raw, status="error", error=str(exc)))
            continue

        try:
            lst = resolved.lstat()
        except FileNotFoundError as exc:
            out.append(_PathCheck(raw=raw, resolved=resolved, status="missing", error=str(exc)))
            continue
        except OSError as exc:
            out.append(_PathCheck(raw=raw, resolved=resolved, status="error", error=str(exc)))
            continue

        if not stat.S_ISREG(lst.st_mode):
            out.append(
                _PathCheck(
                    raw=raw,
                    resolved=resolved,
                    status="error",
                    error=f"Not a regular file: {resolved}",
                )
            )
            continue

        modality = classify_file_kind(resolved, include_code=False)
        if modality is None or modality not in FILE_MODALITIES:
            out.append(
                _PathCheck(
                    raw=raw,
                    resolved=resolved,
                    status="unsupported",
                    error=f"Unsupported file type: {resolved.suffix or resolved.name}",
                )
            )
            continue

        if modalities_filter is not None and modality not in modalities_filter:
            out.append(
                _PathCheck(
                    raw=raw,
                    resolved=resolved,
                    modality=modality,
                    status="filtered",
                    error=f"Modality {modality!r} excluded by modalities filter",
                )
            )
            continue

        if not compute_hash:
            out.append(
                _PathCheck(
                    raw=raw,
                    resolved=resolved,
                    modality=modality,
                    status="ok",
                    size=lst.st_size,
                    mtime_ns=lst.st_mtime_ns,
                )
            )
            continue

        cached = hash_cache.get(resolved)
        if cached is None:
            try:
                cached = hash_regular_file_sha256(resolved)
            except FileNotFoundError as exc:
                out.append(
                    _PathCheck(
                        raw=raw,
                        resolved=resolved,
                        modality=modality,
                        status="missing",
                        error=str(exc),
                    )
                )
                continue
            except OSError as exc:
                out.append(
                    _PathCheck(
                        raw=raw,
                        resolved=resolved,
                        modality=modality,
                        status="error",
                        error=str(exc),
                    )
                )
                continue
            hash_cache[resolved] = cached

        digest, size, mtime_ns = cached
        out.append(
            _PathCheck(
                raw=raw,
                resolved=resolved,
                modality=modality,
                status="ok",
                sha256=digest,
                size=size,
                mtime_ns=mtime_ns,
            )
        )
    return out


def _lexical_match_and_snippet(
    query: str,
    *,
    filename: str,
    stem: str,
    text: str,
    transcript: str = "",
    caption: str = "",
) -> tuple[float, str | None]:
    """Compute a [0, 1] lexical match score and highlighted ``<mark>`` snippet for one unit."""
    q_stripped = query.strip()
    body = " ".join(part.strip() for part in (text, transcript, caption) if part.strip())
    if not q_stripped:
        return 0.0, (body[:220].strip() or None)

    q_cf = q_stripped.casefold()
    if filename.casefold() == q_cf or stem.casefold() == q_cf:
        return 1.0, f"<mark>{filename}</mark>"

    raw_tokens = [
        "".join(ch for ch in tok if ch.isalnum() or ch in ("_", "-")) for tok in q_stripped.split()
    ]
    tokens = [tok for tok in dict.fromkeys(raw_tokens) if tok]
    if not tokens:
        return 0.0, (body[:220].strip() or None)

    if body:
        body_cf = body.casefold()
        matched = [tok for tok in tokens if tok.casefold() in body_cf]
        if matched:
            lex_score = (
                0.92 if len(matched) == len(tokens) else 0.55 + 0.25 * (len(matched) / len(tokens))
            )
            pattern = re.compile(
                "|".join(re.escape(tok) for tok in sorted(matched, key=len, reverse=True)),
                flags=re.IGNORECASE,
            )
            first = pattern.search(body)
            start = max(0, (first.start() if first is not None else 0) - 60)
            window = body[start : start + 220].strip()
            highlighted = pattern.sub(lambda m: f"<mark>{m.group(0)}</mark>", window)
            if start > 0:
                highlighted = f"…{highlighted}"
            if start + 220 < len(body):
                highlighted = f"{highlighted}…"
            return lex_score, highlighted

    fn_cf = filename.casefold()
    matched_fn = [tok for tok in tokens if tok.casefold() in fn_cf]
    if matched_fn:
        lex_score = 0.72 if len(matched_fn) == len(tokens) else 0.55
        pattern = re.compile(
            "|".join(re.escape(tok) for tok in sorted(matched_fn, key=len, reverse=True)),
            flags=re.IGNORECASE,
        )
        return lex_score, pattern.sub(lambda m: f"<mark>{m.group(0)}</mark>", filename)

    return 0.0, (body[:220].strip() or None)


def _components(rows: Sequence[VectorRow]) -> dict[str, dict[str, np.ndarray]]:
    result: dict[str, dict[str, np.ndarray]] = {}
    for row in rows:
        result.setdefault(row.layout_space_id, {})[row.path] = row.vector
    return result


class MediaIndexer:
    """Coordinates incremental multimodal indexing, ad-hoc embedding, and hybrid search."""

    def __init__(
        self,
        *,
        store: MediaIndexStore,
        backend: EmbeddingBackend,
        gpu: GpuResourceManager,
        default_pool: PoolMode = "mean",
        document_options: DocumentExtractionOptions | None = None,
        audio_options: AudioPipelineOptions | None = None,
    ) -> None:
        self.store = store
        self._layout_lock = asyncio.Lock()
        # Held while text axes encode ad-hoc images, so a call that wants an image another
        # call is encoding, such as a client's retry after its timeout, finds it cached.
        self._ad_hoc_axis_lock = asyncio.Lock()
        self.backend = backend
        self.gpu = gpu
        self.default_pool: PoolMode = default_pool
        self.document_options = document_options or DocumentExtractionOptions()
        self.audio_options = audio_options or AudioPipelineOptions()
        self._state = IndexingState()
        self._pause_event = asyncio.Event()
        self._pause_event.set()
        #: Fixed for this indexer's life, which is the daemon's: request ids are unique within it.
        self.instance = secrets.token_hex(8)
        # Requests run one at a time, in the order they came in: each keeps its place, by id,
        # from then until it ends, also while queued, and runs once it holds the lowest.
        self._requests: dict[int, _Request] = {}
        self._next_request = 1
        self._turn_changed = asyncio.Event()
        # ``wait: false`` requests run here, referenced until they end.
        self._background: set[asyncio.Task[None]] = set()
        # Each task running a request attempt, whatever started it: a background task, a
        # ``wait: true`` handler, or ``resume`` running the queue. Shutdown ends them all.
        self._executing: set[asyncio.Task[Any]] = set()
        #: Set once shutdown begins: from then on, nothing new is admitted.
        self._closing = False
        #: When requests end, for how long ``status`` keeps them.
        self.clock: Callable[[], float] = time.monotonic
        self._control_barrier: Callable[[], Awaitable[None]] | None = None
        #: Persisted per-(pipeline_key, device, kind) EWMA throughput loaded from SQLite.
        self._throughput_rates: dict[tuple[str, str, str], ThroughputRate] = (
            self.store.load_throughput_rates()
        )
        #: Unflushed associative EWMA deltas merged atomically into SQLite on flush.
        self._pending_rate_deltas: dict[tuple[str, str, str], ThroughputRateDelta] = {}
        self._last_rate_persist_at: float = 0.0
        self.gpu.set_has_pending_work(lambda: bool(self._in_state("waiting", "running")))

    def _deepseek_mode(self, kind: str, folder_deepseek: bool = False) -> str:
        """Effective DeepSeek-OCR 2 policy for ``kind``: ``none``, ``auto``, or ``forced``."""
        if kind not in ("image", "pdf") or self.document_options.deepseek_stage is None:
            return "none"
        forced = bool(self.document_options.deepseek_ocr_enabled or folder_deepseek)
        if kind == "pdf":
            if forced:
                return "forced"
            return "auto" if self.document_options.enable_ocr else "none"
        if not self.document_options.enable_ocr:
            return "none"
        return "forced" if forced else "auto"

    def _effective_deepseek(self, kind: str, folder_deepseek: bool = False) -> bool:
        """Whether forced DeepSeek-OCR 2 execution applies to ``kind`` under current options."""
        return self._deepseek_mode(kind, folder_deepseek) == "forced"

    def _rate_pipeline_key(self, kind: str, *, deepseek_ocr: bool = False) -> str:
        """Stable throughput calibration key for ``kind`` under the active backend and stages."""
        parts = [f"model={self.backend.model_id}"]
        if kind in ("image", "pdf"):
            parts.append(f"ocr={int(bool(self.document_options.enable_ocr))}")
            ds_mode = self._deepseek_mode(kind, deepseek_ocr)
            if ds_mode == "forced":
                parts.append("deepseek=1")
            elif ds_mode == "auto":
                parts.append("deepseek=auto")
        elif kind == "audio":
            parts.append(f"audio={audio_pipeline_signature(self.audio_options)}")
        elif kind == "video":
            native = int(bool(getattr(self.backend, "supports_native_video", False)))
            parts.append(f"native={native}")
            parts.append(f"audio={audio_pipeline_signature(self.audio_options)}")
        return "|".join(parts)

    def _lookup_rate(
        self, kind: str, device: DeviceUsed, *, deepseek_ocr: bool = False
    ) -> ThroughputRate | None:
        return self._throughput_rates.get(
            (self._rate_pipeline_key(kind, deepseek_ocr=deepseek_ocr), device, kind)
        )

    def _record_rate_sample(
        self,
        kind: str,
        deepseek_ocr: bool,
        device: DeviceUsed,
        inst_bps: float,
        inst_fps: float,
        n_files: int,
        n_bytes: int,
    ) -> None:
        """Fold one steady-state throughput observation into memory and periodically persist."""
        valid_bps = math.isfinite(inst_bps) and inst_bps > 0.0
        valid_fps = math.isfinite(inst_fps) and inst_fps > 0.0
        if not valid_bps and not valid_fps:
            return
        p_key = self._rate_pipeline_key(kind, deepseek_ocr=deepseek_ocr)
        key = (p_key, device, kind)
        alpha = 0.3
        beta = 1.0 - alpha

        prev_rate = self._throughput_rates.get(key)
        if valid_bps:
            new_bps: float | None = (
                inst_bps
                if prev_rate is None or prev_rate.bytes_per_sec is None
                else alpha * inst_bps + beta * prev_rate.bytes_per_sec
            )
        else:
            new_bps = prev_rate.bytes_per_sec if prev_rate is not None else None
        if valid_fps:
            new_fps: float | None = (
                inst_fps
                if prev_rate is None or prev_rate.files_per_sec is None
                else alpha * inst_fps + beta * prev_rate.files_per_sec
            )
        else:
            new_fps = prev_rate.files_per_sec if prev_rate is not None else None
        self._throughput_rates[key] = ThroughputRate(
            pipeline_key=p_key,
            device=device,
            kind=kind,
            bytes_per_sec=new_bps,
            files_per_sec=new_fps,
            sample_files=(prev_rate.sample_files if prev_rate is not None else 0)
            + max(0, int(n_files)),
            sample_bytes=(prev_rate.sample_bytes if prev_rate is not None else 0)
            + max(0, int(n_bytes)),
            updated_at=prev_rate.updated_at if prev_rate is not None else 0.0,
        )

        prev_d = self._pending_rate_deltas.get(key)
        if valid_bps:
            bps_init: float | None = (
                inst_bps
                if prev_d is None or prev_d.bps_init is None
                else alpha * inst_bps + beta * prev_d.bps_init
            )
            bps_decay = (prev_d.bps_decay if prev_d is not None else 1.0) * beta
            bps_num = (prev_d.bps_num if prev_d is not None else 0.0) * beta + alpha * inst_bps
        else:
            bps_init = prev_d.bps_init if prev_d is not None else None
            bps_decay = prev_d.bps_decay if prev_d is not None else 1.0
            bps_num = prev_d.bps_num if prev_d is not None else 0.0
        if valid_fps:
            fps_init: float | None = (
                inst_fps
                if prev_d is None or prev_d.fps_init is None
                else alpha * inst_fps + beta * prev_d.fps_init
            )
            fps_decay = (prev_d.fps_decay if prev_d is not None else 1.0) * beta
            fps_num = (prev_d.fps_num if prev_d is not None else 0.0) * beta + alpha * inst_fps
        else:
            fps_init = prev_d.fps_init if prev_d is not None else None
            fps_decay = prev_d.fps_decay if prev_d is not None else 1.0
            fps_num = prev_d.fps_num if prev_d is not None else 0.0
        self._pending_rate_deltas[key] = ThroughputRateDelta(
            pipeline_key=p_key,
            device=device,
            kind=kind,
            bps_init=bps_init,
            bps_decay=bps_decay,
            bps_num=bps_num,
            fps_init=fps_init,
            fps_decay=fps_decay,
            fps_num=fps_num,
            sample_files=(prev_d.sample_files if prev_d is not None else 0) + max(0, int(n_files)),
            sample_bytes=(prev_d.sample_bytes if prev_d is not None else 0) + max(0, int(n_bytes)),
        )
        self._persist_dirty_rates(force=False)

    def _persist_dirty_rates(self, *, force: bool = False) -> None:
        """Atomically merge dirty calibrated rate deltas into SQLite on a time budget or run end."""
        if not self._pending_rate_deltas:
            return
        now = self.clock()
        if not force and (now - self._last_rate_persist_at) < _RATE_PERSIST_INTERVAL_S:
            return
        dirty_keys = tuple(self._pending_rate_deltas)
        rows = [self._pending_rate_deltas[k] for k in dirty_keys]
        try:
            merged = self.store.merge_throughput_rates(rows)
        except sqlite3.Error as exc:
            logger.debug("Skipping throughput rate persistence: %s", exc)
            return
        for k in dirty_keys:
            self._pending_rate_deltas.pop(k, None)
        for rate in merged:
            self._throughput_rates[(rate.pipeline_key, rate.device, rate.kind)] = rate
        self._last_rate_persist_at = now

    def _backend_components(self, kinds: Iterable[str] | None = None) -> tuple[Any, ...]:
        if kinds is not None:
            for_kinds = getattr(self.backend, "components_for_kinds", None)
            if callable(for_kinds):
                return tuple(for_kinds(kinds))
        comps = getattr(self.backend, "component_backends", None)
        if comps:
            return tuple(comps)
        return (self.backend,)

    @staticmethod
    def _component_vram_tier_mib(comp: Any) -> int:
        configured = getattr(comp, "configured_peak_vram_mib", None)
        if configured is not None:
            return max(0, int(configured))
        return max(0, int(getattr(comp, "peak_vram_mib", 0)))

    def _model_vram_tier_mib(self) -> int:
        """Model size indicator in MiB, preserved even in CPU-only mode when available."""
        comps = self._backend_components()
        if len(comps) > 1:
            return sum(self._component_vram_tier_mib(c) for c in comps)
        return self._component_vram_tier_mib(comps[0])

    def _model_compute_scale(self) -> float:
        """Relative compute factor derived from model size tier."""
        vram_mib = self._model_vram_tier_mib()
        if vram_mib == 0:
            if not self.backend.supports_gpu and "stub" in self.backend.model_id.lower():
                return 0.25
            return 0.6
        if vram_mib <= 4096:
            return 0.6
        if vram_mib <= 8192:
            return 1.0
        return 1.6

    @classmethod
    def _component_cold_load_seconds(cls, comp: Any, device: DeviceUsed) -> float:
        """Estimated cold-start load duration for one embedding component, or 0 for stubs."""
        vram_mib = cls._component_vram_tier_mib(comp)
        if vram_mib == 0:
            return 0.0
        if vram_mib <= 4096:
            return 3.0 if device == "gpu" else 4.0
        if vram_mib <= 8192:
            return 8.0 if device == "gpu" else 10.0
        return 15.0 if device == "gpu" else 20.0

    @staticmethod
    def _component_resident(comp: Any, device: DeviceUsed) -> bool:
        if device == "gpu":
            return bool(getattr(comp, "gpu_resident", False))
        return bool(getattr(comp, "cpu_resident", False))

    def _audio_model_cold_load_seconds(self, model: GpuAudioModel, device: DeviceUsed) -> float:
        """Estimated cold-start load duration for one lazy audio model."""
        if model.peak_vram_mib <= 0:
            return 0.0
        if model.peak_vram_mib > 6144:
            return 10.0 if device == "gpu" else 15.0
        if device == "cpu":
            return 4.0
        return 1.5 if model.peak_vram_mib <= 2048 else 2.5

    def _residency_snapshot(
        self,
        device: DeviceUsed,
        *,
        kinds: Iterable[str],
        with_audio: bool,
    ) -> tuple[bool, ...]:
        """Snapshot residency of every non-trivial model component reachable by a batch."""
        flags: list[bool] = []
        for comp in self._backend_components(kinds):
            if self._component_cold_load_seconds(comp, device) > 0.0:
                flags.append(self._component_resident(comp, device))
        if with_audio:
            for model in iter_gpu_audio_models(
                self.audio_options.asr, self.audio_options.captioner
            ):
                if model.peak_vram_mib > 0:
                    resident = (
                        bool(model.gpu_resident)
                        if device == "gpu"
                        else bool(getattr(model, "cpu_resident", False))
                    )
                    flags.append(resident)
        return tuple(flags)

    @staticmethod
    def _did_cold_load(before: tuple[bool, ...], after: tuple[bool, ...]) -> bool:
        """True iff at least one tracked model transitioned from unloaded to resident."""
        return any((not b) and a for b, a in zip(before, after, strict=True))

    def _is_model_cold_for_batch(
        self,
        device: DeviceUsed,
        *,
        with_audio: bool,
        kinds: Iterable[str] | None = None,
    ) -> bool:
        """True when at least one reachable non-trivial model is currently unloaded."""
        target_kinds = (
            kinds if kinds is not None else (("audio", "video") if with_audio else ("image",))
        )
        return any(
            not resident
            for resident in self._residency_snapshot(
                device, kinds=target_kinds, with_audio=with_audio
            )
        )

    def _cold_load_seconds(
        self,
        pending_kinds: Iterable[str],
        *,
        embed_device: DeviceUsed,
        audio_device: DeviceUsed,
    ) -> float:
        """Total expected cold-load time for models needed by ``pending_kinds`` not yet resident."""
        kinds = set(pending_kinds)
        if not kinds:
            return 0.0
        non_audio_kinds = kinds - {"audio", "video"}
        audio_kinds = kinds & {"audio", "video"}
        load_s = 0.0
        seen_comp_dev: set[tuple[int, DeviceUsed]] = set()
        for kind_group, dev in ((non_audio_kinds, embed_device), (audio_kinds, audio_device)):
            if not kind_group:
                continue
            for comp in self._backend_components(kind_group):
                cd = (id(comp), dev)
                if cd in seen_comp_dev:
                    continue
                seen_comp_dev.add(cd)
                if not self._component_resident(comp, dev):
                    load_s += self._component_cold_load_seconds(comp, dev)
        if audio_kinds:
            for model in iter_gpu_audio_models(
                self.audio_options.asr, self.audio_options.captioner
            ):
                resident = (
                    bool(model.gpu_resident)
                    if audio_device == "gpu"
                    else bool(getattr(model, "cpu_resident", False))
                )
                if not resident:
                    load_s += self._audio_model_cold_load_seconds(model, audio_device)
        return load_s

    def _cold_prior_seconds(
        self,
        kind: str,
        files: int,
        n_bytes: int,
        *,
        device: DeviceUsed,
        deepseek_ocr: bool = False,
    ) -> float:
        """Size-, device-, and pipeline-aware cold-start time estimate for ``kind``."""
        if files <= 0:
            return 0.0
        scale = self._model_compute_scale()
        use_ocr = bool(self.document_options.enable_ocr)
        use_deepseek = self._effective_deepseek(kind, deepseek_ocr)
        asr = self.audio_options.asr
        cap = self.audio_options.captioner
        has_asr = asr is not None and not isinstance(asr, NullAsrBackend)
        has_neural_cap = cap is not None and not isinstance(cap, DeterministicAcousticCaptioner)
        has_heavy_sound_cap = any(m.peak_vram_mib > 4096 for m in iter_gpu_audio_models(cap))

        if kind == "image":
            base_per_file = (0.04 if device == "gpu" else 0.35) * scale
            if not use_ocr:
                base_per_file *= 0.65
            if use_deepseek:
                base_per_file += 0.25 if device == "gpu" else 1.5
            return _ColdPrior(
                sec_per_file=base_per_file,
                bytes_per_sec=200_000_000.0 if device == "gpu" else 100_000_000.0,
            ).estimate(files, n_bytes)

        if kind == "pdf":
            ocr_factor = 1.0 if use_ocr else 0.55
            if use_deepseek:
                ocr_factor *= 2.5
            sec_per_file = (0.10 if device == "gpu" else 0.30) * scale
            bps = (400_000.0 if device == "gpu" else 80_000.0) / (scale * ocr_factor)
            return _ColdPrior(sec_per_file=sec_per_file, bytes_per_sec=bps).estimate(files, n_bytes)

        if kind in ("document", "code"):
            sec_per_file = (0.015 if device == "gpu" else 0.06) * scale
            bps = (250_000.0 if device == "gpu" else 50_000.0) / scale
            return _ColdPrior(sec_per_file=sec_per_file, bytes_per_sec=bps).estimate(files, n_bytes)

        if kind == "audio":
            if has_asr and has_neural_cap:
                sec_per_file, bps = (0.10, 800_000.0) if device == "gpu" else (0.25, 115_000.0)
            elif has_asr:
                sec_per_file, bps = (0.10, 1_000_000.0) if device == "gpu" else (0.25, 150_000.0)
            elif has_neural_cap:
                sec_per_file, bps = (0.10, 2_500_000.0) if device == "gpu" else (0.25, 450_000.0)
            else:
                sec_per_file = (0.05 if device == "gpu" else 0.10) * scale
                bps = (4_000_000.0 if device == "gpu" else 1_500_000.0) / scale
            if has_heavy_sound_cap:
                bps /= 6.0 if device == "gpu" else 12.0
            return _ColdPrior(sec_per_file=sec_per_file, bytes_per_sec=bps).estimate(files, n_bytes)

        if kind == "video":
            has_audio_models = has_asr or has_neural_cap
            sec_per_file = (0.35 if device == "gpu" else 0.80) * scale
            if has_audio_models:
                bps = (4_000_000.0 if device == "gpu" else 650_000.0) / scale
            else:
                bps = (6_000_000.0 if device == "gpu" else 1_000_000.0) / scale
            if has_heavy_sound_cap:
                bps /= 2.0 if device == "gpu" else 4.0
            return _ColdPrior(sec_per_file=sec_per_file, bytes_per_sec=bps).estimate(files, n_bytes)

        return files * ESTIMATED_SECONDS_BY_KIND.get(kind, ESTIMATED_SECONDS_PER_IMAGE)

    def _request_devices(
        self, req: _Request, *, auto_devices: tuple[DeviceUsed, DeviceUsed] | None
    ) -> tuple[DeviceUsed, DeviceUsed]:
        if req.job.device == "cpu" or not self.gpu.supports_gpu:
            return ("cpu", "cpu")
        if req.job.device == "gpu" or not self.gpu.supports_cpu:
            return ("gpu", "gpu")
        if auto_devices is not None:
            return auto_devices
        fallback: DeviceUsed = "cpu" if self.gpu.should_yield_gpu() else "gpu"
        return (fallback, fallback)

    def _request_eta_context(
        self,
        req: _Request,
        *,
        auto_devices: tuple[DeviceUsed, DeviceUsed] | None = None,
    ) -> tuple[
        dict[tuple[str, bool], float],
        dict[tuple[str, bool], float],
        dict[tuple[str, bool], DeviceUsed],
        Callable[[str, bool, int, int], float],
        float,
    ]:
        embed_dev, audio_dev = self._request_devices(req, auto_devices=auto_devices)
        daemon_bps: dict[tuple[str, bool], float] = {}
        daemon_fps: dict[tuple[str, bool], float] = {}
        expected_device_by_slice: dict[tuple[str, bool], DeviceUsed] = {}
        unfinished_kinds: list[str] = []
        for slice_key, ks in req.by_slice.items():
            kind, use_deepseek = slice_key
            expected_dev = audio_dev if kind in ("audio", "video") else embed_dev
            expected_device_by_slice[slice_key] = expected_dev
            rate = self._lookup_rate(kind, expected_dev, deepseek_ocr=use_deepseek)
            if rate is not None:
                if rate.bytes_per_sec is not None:
                    daemon_bps[slice_key] = rate.bytes_per_sec
                if rate.files_per_sec is not None:
                    daemon_fps[slice_key] = rate.files_per_sec
            if ks.total_files > ks.done_files:
                unfinished_kinds.append(kind)
        cold_load_s = (
            self._cold_load_seconds(
                unfinished_kinds, embed_device=embed_dev, audio_device=audio_dev
            )
            if req.state in ("waiting", "running") and unfinished_kinds
            else 0.0
        )

        def _prior(kind: str, use_deepseek: bool, rem_files: int, rem_bytes: int) -> float:
            kind_dev = audio_dev if kind in ("audio", "video") else embed_dev
            return self._cold_prior_seconds(
                kind, rem_files, rem_bytes, device=kind_dev, deepseek_ocr=use_deepseek
            )

        return daemon_bps, daemon_fps, expected_device_by_slice, _prior, cold_load_s

    def add_root(
        self,
        root: str,
        *,
        excludes: Sequence[str] = (),
        include_code: bool = False,
        deepseek_ocr: bool = False,
    ) -> dict[str, Any]:
        """Register or update a folder root with optional excludes and opt-in flags."""
        resolved = str(Path(root).expanduser().resolve())
        self.store.upsert_folder(
            resolved,
            excludes=excludes,
            include_code=include_code,
            deepseek_ocr=deepseek_ocr,
        )
        return {
            "root_path": resolved,
            "excludes": list(excludes),
            "include_code": include_code,
            "deepseek_ocr": deepseek_ocr,
        }

    def remove_root(self, root: str) -> dict[str, Any]:
        """Remove a folder root and delete all its indexed files, units, and vectors.

        Refused while a request indexes the folder, or one paused would: it would write there
        again after the removal.
        """
        resolved = str(Path(root).expanduser().resolve())
        if self._busy_under(Path(resolved)):
            raise ProtocolError("busy", f"{resolved} is being indexed; remove it once that ends")
        removed = self.store.remove_folder(resolved)
        return {"root_path": resolved, **removed}

    def list_roots(self) -> dict[str, Any]:
        """Return all registered folder roots and their configurations."""
        configs = self.store.list_folder_configs()
        return {
            "roots": [
                {
                    "root_path": cfg.root_path,
                    "excludes": list(cfg.excludes),
                    "include_code": cfg.include_code,
                    "deepseek_ocr": cfg.deepseek_ocr,
                }
                for cfg in configs
            ]
        }

    def _busy_under(self, folder: Path) -> bool:
        """Whether a running or paused request indexes ``folder``, inside it, or around it."""
        return _overlap([folder], [root for req in self._unfinished() for root in req.job.roots])

    def _unfinished(self) -> list[_Request]:
        """Requests not ended yet, in id order."""
        return [req for req in self._requests.values() if req.state in _UNFINISHED]

    def _in_state(self, *states: str) -> list[_Request]:
        return [req for req in self._requests.values() if req.state in states]

    @property
    def _queued(self) -> list[_Request]:
        """The queue ``resume`` runs, in order: the paused requests."""
        return self._in_state("paused")

    @property
    def _active_index_runs(self) -> int:
        """Requests waiting their turn or running."""
        return len(self._in_state("waiting", "running"))

    def _effective_excludes(
        self, root: Path, excludes: Sequence[str] | None
    ) -> tuple[str, ...] | None:
        """The exclusions to index ``root`` with: those given, else those registered for it, else
        those of the registered folder it lies in (as absolute paths).

        ``None`` when an inherited exclusion covers ``root`` itself: it is not indexed.
        """
        if excludes is not None:
            return tuple(excludes)
        own = self.store.get_folder_config(str(root))
        if own is not None:
            return own.excludes
        around = [
            cfg for cfg in self.store.list_folder_configs() if root.is_relative_to(cfg.root_path)
        ]
        if not around:
            return ()
        nearest = max(around, key=lambda cfg: len(Path(cfg.root_path).parts))
        base = Path(nearest.root_path)
        if any(root.is_relative_to(ex) for ex in _exclude_paths(base, nearest.excludes)):
            return None
        return tuple(str(base / ex) for ex in nearest.excludes)

    def _indexing_state(self) -> str:
        """``status``'s indexing state: ``paused`` while paused, ``running`` while a request
        waits its turn or runs, ``paused`` while requests wait for ``resume``, else ``idle``."""
        if not self._pause_event.is_set():
            return "paused"
        if self._active_index_runs:
            return "running"
        return "paused" if self._queued else "idle"

    def _pass_turn(self) -> None:
        """Wake the requests waiting their turn, to see whether it has come."""
        self._turn_changed.set()
        self._turn_changed = asyncio.Event()

    def set_control_barrier(self, barrier: Callable[[], Awaitable[None]] | None) -> None:
        """Register an async boundary hook that services pending control RPCs."""
        self._control_barrier = barrier

    def _enqueue_paused_job(self, req: _Request) -> None:
        """Hold ``req``, paused, for ``resume`` at its place in line."""
        req.state = "paused"

    def _end(self, req: _Request, error: str | None) -> None:
        """``req`` ended, ``failed`` with ``error`` or else ``done``; its turn passes on."""
        req.state = "done" if error is None else "failed"
        req.error = error
        req.ended_at = self.clock()
        self._forget_ended()

    def _forget_ended(self) -> None:
        """Forget ended requests after :data:`_ENDED_KEEP_S`, and beyond the latest
        :data:`_ENDED_KEEP_MAX` to end. Unfinished ones stay."""
        ended = sorted(
            (req.ended_at, req.id) for req in self._requests.values() if req.ended_at is not None
        )
        cutoff = self.clock() - _ENDED_KEEP_S
        excess = len(ended) - _ENDED_KEEP_MAX
        for n, (ended_at, req_id) in enumerate(ended):
            if n < excess or ended_at < cutoff:
                del self._requests[req_id]

    def _layout_meta(self, pool: PoolMode) -> dict[str, Any]:
        """Shared layout-space metadata block included on all vector/score replies."""
        return {
            "layout_space_id": self.backend.layout_space_id(pool),
            "model_id": self.backend.model_id,
            "dim": self.backend.dim,
        }

    def pause(self) -> dict[str, Any]:
        """Pause any active indexing loop between items."""
        self._pause_event.clear()
        return {"state": self._indexing_state()}

    async def resume(self, *, wait: bool = True) -> dict[str, Any]:
        """Resume indexing; continues all interrupted jobs from their last committed file."""
        self._admit()
        self._pause_event.set()
        if not self._queued:
            return {"state": self._indexing_state(), "resumed": False}

        if not wait:
            for req in list(self._queued):
                self._start_existing_in_background(req)
            return {
                "state": self._indexing_state(),
                "resumed": True,
                **self._layout_meta(self.default_pool),
            }

        total_indexed = 0
        total_skipped = 0
        total_pruned = 0
        total_remaining = 0
        merged_errors: dict[str, str] = {}
        last_meta = self._layout_meta(self.default_pool)

        try:
            while queue := self._queued:
                self._admit()
                res = await self._index(queue[0])
                last_meta = {
                    "layout_space_id": res["layout_space_id"],
                    "model_id": res["model_id"],
                    "dim": res["dim"],
                }
                total_indexed += int(res["indexed"])
                total_skipped += int(res["skipped"])
                total_pruned += int(res["pruned"])
                merged_errors.update(res["errors"])
                if res["state"] == "paused":
                    total_remaining += int(res["remaining"])
                    break
        except BaseException:
            # What is still queued waits for the next resume, and newer requests behind it.
            if self._queued:
                self.pause()
            raise

        return {
            # A pause taken during the last job's walk stands, though that job ended idle.
            "state": self._indexing_state(),
            "resumed": True,
            **last_meta,
            "indexed": total_indexed,
            "skipped": total_skipped,
            "pruned": total_pruned,
            "failed": len(merged_errors),
            "failed_files": self.store.count_failed_files(last_meta["layout_space_id"]),
            "remaining": total_remaining,
            "errors": merged_errors,
        }

    async def estimate(
        self,
        roots: Sequence[str],
        excludes: Sequence[str] | None = None,
        *,
        include_code: bool | None = None,
        device: DeviceRequest = "auto",
    ) -> dict[str, Any]:
        """Count discoverable files by kind under ``roots``, their bytes, and those still to index.

        ``pending_files``/``pending_bytes`` are what ``index_folders`` would process now: new
        files, changed ones, and ones whose pipeline changed. Unchanged failures are not pending.
        """
        self.gpu.validate_device_capability(device)
        return await self._estimate(
            _resolve_roots(roots),
            excludes,
            include_code=include_code,
            pool=self.default_pool,
            device=device,
        )

    async def _estimate(
        self,
        resolved_roots: Sequence[Path],
        excludes: Sequence[str] | None,
        *,
        include_code: bool | None,
        pool: PoolMode,
        device: DeviceRequest = "auto",
    ) -> dict[str, Any]:
        """:meth:`estimate` of folders already resolved, pending for ``pool``'s layout."""
        layout_id = self.backend.layout_space_id(pool)
        counts: dict[str, int] = {
            "image": 0,
            "pdf": 0,
            "document": 0,
            "audio": 0,
            "video": 0,
        }
        pending_counts: dict[str, int] = {}
        total_bytes_by_kind: dict[str, int] = {}
        pending_bytes_by_kind: dict[str, int] = {}
        pending_slices: dict[tuple[str, bool], list[int]] = {}
        total = 0
        total_bytes = 0
        pending_files = 0
        pending_bytes = 0
        known_stamps = self.store.get_known_file_stamps(layout_id)
        seen_paths: set[str] = set()
        # Walk deeper (more specific) roots first so overlapping [parent, child] and
        # [child, parent] resolve identical per-folder settings regardless of root order.
        walk_roots = sorted(resolved_roots, key=lambda r: -len(r.parts))
        for resolved in walk_roots:
            eff_excludes = self._effective_excludes(resolved, excludes)
            if eff_excludes is None:
                continue
            cfg = self.store.get_folder_config(str(resolved))
            eff_code = (
                include_code
                if include_code is not None
                else (cfg.include_code if cfg is not None else False)
            )
            folder_deepseek = bool(cfg.deepseek_ocr) if cfg is not None else False
            # The walk runs off the event loop so searches keep answering meanwhile.
            found, _ = await _run_in_thread_shielded(
                _discover_with_stats, resolved, eff_excludes, include_code=eff_code
            )
            for n, (path, _rel, kind, size, mtime_ns) in enumerate(found, start=1):
                if n % _YIELD_EVERY == 0:
                    await asyncio.sleep(0)
                path_str = str(path)
                if path_str in seen_paths:
                    continue
                seen_paths.add(path_str)
                counts[kind] = counts.get(kind, 0) + 1
                total_bytes_by_kind[kind] = total_bytes_by_kind.get(kind, 0) + size
                total += 1
                total_bytes += size
                if self._needs_indexing(
                    path_str, kind, size, mtime_ns, layout_id, known_stamps=known_stamps
                ):
                    pending_files += 1
                    pending_bytes += size
                    pending_counts[kind] = pending_counts.get(kind, 0) + 1
                    pending_bytes_by_kind[kind] = pending_bytes_by_kind.get(kind, 0) + size
                    use_ds = self._effective_deepseek(kind, folder_deepseek)
                    s_acc = pending_slices.get((kind, use_ds))
                    if s_acc is None:
                        pending_slices[(kind, use_ds)] = [1, size]
                    else:
                        s_acc[0] += 1
                        s_acc[1] += size
        pending_kinds = set(pending_counts)
        has_non_audio = bool(pending_kinds - {"audio", "video"})
        has_audio_or_video = bool(pending_kinds & {"audio", "video"})
        embed_device, audio_device = await self.gpu.predict_devices(
            device, need_embed=has_non_audio, need_audio=has_audio_or_video
        )
        est_seconds = 0.0
        for (kind, use_ds), (s_count, s_bytes) in pending_slices.items():
            kind_device = audio_device if kind in ("audio", "video") else embed_device
            rate = self._lookup_rate(kind, kind_device, deepseek_ocr=use_ds)
            bps = rate.bytes_per_sec if rate is not None else None
            fps = rate.files_per_sec if rate is not None else None
            if kind in _BYTE_PRIMARY_KINDS:
                if bps is not None and bps > 0.0 and s_bytes > 0:
                    est_seconds += s_bytes / bps
                elif fps is not None and fps > 0.0:
                    est_seconds += s_count / fps
                else:
                    est_seconds += self._cold_prior_seconds(
                        kind,
                        s_count,
                        s_bytes,
                        device=kind_device,
                        deepseek_ocr=use_ds,
                    )
            else:
                if fps is not None and fps > 0.0:
                    est_seconds += s_count / fps
                elif bps is not None and bps > 0.0 and s_bytes > 0:
                    est_seconds += s_bytes / bps
                else:
                    est_seconds += self._cold_prior_seconds(
                        kind,
                        s_count,
                        s_bytes,
                        device=kind_device,
                        deepseek_ocr=use_ds,
                    )
        cold_load_s = self._cold_load_seconds(
            pending_kinds, embed_device=embed_device, audio_device=audio_device
        )
        est_seconds += cold_load_s
        only_audio_video = bool(pending_kinds) and pending_kinds.issubset({"audio", "video"})
        estimated_device: DeviceUsed = audio_device if only_audio_video else embed_device
        self._state.total_estimated = total
        return {
            "roots": [str(root) for root in resolved_roots],
            "counts": counts,
            "total_files": total,
            "total_bytes": total_bytes,
            "total_bytes_by_kind": total_bytes_by_kind,
            "pending_files": pending_files,
            "pending_bytes": pending_bytes,
            "pending_counts": pending_counts,
            "pending_bytes_by_kind": pending_bytes_by_kind,
            "estimated_device": estimated_device,
            "cold_load_seconds": round(cold_load_s, 2),
            "estimated_seconds": round(est_seconds, 2),
        }

    def _needs_indexing(
        self,
        path: str,
        kind: str,
        size: int,
        mtime_ns: int,
        layout_id: str,
        *,
        known_stamps: tuple[
            dict[str, tuple[int, int, str]],
            dict[str, tuple[int, int, str]],
        ]
        | None = None,
    ) -> bool:
        """Whether ``index_folders`` would process this file: new, changed, or re-piped.

        An unchanged file that failed under the same pipeline is not retried.
        """
        expected_sig = self._pipeline_sig(kind)
        if known_stamps is not None:
            stamp = (size, mtime_ns, expected_sig)
            return known_stamps[0].get(path) != stamp and known_stamps[1].get(path) != stamp
        for lookup in (self.store.get_file_meta, self.store.get_file_failure):
            known = lookup(path, layout_id)
            if (
                known is not None
                and known.size == size
                and known.mtime_ns == mtime_ns
                and known.pipeline_sig == expected_sig
            ):
                return False
        return True

    async def _build_non_image_units(
        self,
        *,
        path: Path,
        root_str: str,
        kind: str,
        raw_bytes: bytes,
        use_pool: PoolMode,
        device_used: DeviceUsed,
        deepseek_ocr: bool,
        decode_path: Path | None = None,
        strict_decode: bool = False,
        prepared_video: _PreparedVideoMedia | None = None,
    ) -> _NonImageBuildResult:
        """Extract multimodal units and embed them into layout + unit retrieval vectors.

        Runs inside the GPU slot: ASR and the captioner use the granted ``device_used`` too.
        """
        path_str = str(path)
        safe_name = _safe_utf8_text(path.name)
        decode_target = decode_path or path
        encode_mv_fn = getattr(self.backend, "encode_text_multi_vector", None)

        if kind in ("pdf", "document", "code"):
            doc_opts = (
                replace(self.document_options, deepseek_ocr_enabled=True)
                if deepseek_ocr and not self.document_options.deepseek_ocr_enabled
                else self.document_options
            )
            extracted = await _run_in_thread_shielded(
                extract_document_units, path, raw_bytes, options=doc_opts
            )
            if not extracted:
                # Extractors return a filename placeholder unit for a file with no text.
                raise ValueError(f"Document extraction returned no units for {safe_name}")
            texts = [u.text or safe_name for u in extracted]
            text_vecs = await _run_in_thread_shielded(
                self._encode_documents, texts, pool=use_pool, device=device_used
            )
            page_img_items = [
                (f"{path_str}#page={u.page}", u.page_image_bytes)
                for u in extracted
                if u.page_image_bytes is not None
            ]
            # Rendered pages get the backend's visual multi-vector record when it has one
            # (OmniEVIE indexes document pages as images); text-only units fall back to text.
            page_img_vecs: dict[str, np.ndarray] = {}
            page_mvs: list[MultiVectorRecord | None] = []
            if page_img_items:
                page_img_vecs, _, page_mvs = await _run_in_thread_shielded(
                    _image_vectors_and_records,
                    self.backend,
                    page_img_items,
                    pool=use_pool,
                    device=device_used,
                    records=True,
                )
            page_mv_iter = iter(page_mvs)
            unit_records: list[UnitRecord] = []
            unit_vecs: list[np.ndarray] = []
            for idx, ex in enumerate(extracted):
                t_vec = text_vecs[idx]
                img_key = f"{path_str}#page={ex.page}"
                p_vec = page_img_vecs.get(img_key)
                u_vec = l2_normalize_rows(0.5 * t_vec + 0.5 * p_vec) if p_vec is not None else t_vec
                unit_vecs.append(u_vec)
                mv: MultiVectorRecord | None = (
                    next(page_mv_iter) if ex.page_image_bytes is not None else None
                )
                if mv is None and callable(encode_mv_fn):
                    mv = await _run_in_thread_shielded(
                        encode_mv_fn, ex.text or safe_name, device=device_used
                    )
                uid = (
                    f"{path_str}#page={ex.page}"
                    if ex.page is not None
                    else f"{path_str}#unit={ex.unit_index}"
                )
                unit_records.append(
                    UnitRecord(
                        unit_id=uid,
                        kind=ex.kind,
                        unit_index=ex.unit_index,
                        page=ex.page,
                        box=ex.box,
                        char_start=ex.char_start,
                        char_end=ex.char_end,
                        text=ex.text,
                        vector=u_vec,
                        multi_vector=mv,
                    )
                )
            file_vec = _pool_vectors(unit_vecs, use_pool)
            return _NonImageBuildResult(
                vector=file_vec,
                units=unit_records,
                used_filename_fallback=any(not u.text for u in extracted),
            )

        if kind == "audio":
            audio_units = await _run_in_thread_shielded(
                extract_audio_units, decode_target, options=self.audio_options, device=device_used
            )
            if not audio_units:
                if strict_decode:
                    raise ValueError(f"Failed to decode audio file: {path.name}")
                fallback_mat = await _run_in_thread_shielded(
                    self._encode_documents, [safe_name], pool=use_pool, device=device_used
                )
                return _NonImageBuildResult(
                    vector=fallback_mat[0],
                    units=[
                        UnitRecord(
                            unit_id=f"{path_str}#audio=0",
                            kind="audio",
                            unit_index=0,
                            start_sec=0.0,
                            end_sec=0.0,
                            text="",
                            vector=fallback_mat[0],
                        )
                    ],
                    used_filename_fallback=True,
                    decode_fallback=True,
                )
            docs = [au.document or safe_name for au in audio_units]
            doc_vecs = await _run_in_thread_shielded(
                self._encode_documents, docs, pool=use_pool, device=device_used
            )
            unit_records = []
            for idx, au in enumerate(audio_units):
                mv = None
                if callable(encode_mv_fn):
                    mv = await _run_in_thread_shielded(
                        encode_mv_fn, au.document or safe_name, device=device_used
                    )
                unit_records.append(
                    UnitRecord(
                        unit_id=f"{path_str}#audio={au.unit_index}",
                        kind="audio",
                        unit_index=au.unit_index,
                        start_sec=au.start_sec,
                        end_sec=au.end_sec,
                        text=au.document,
                        transcript=au.transcript,
                        features_json=json.dumps(au.features.to_dict(), sort_keys=True),
                        caption=au.caption,
                        vector=doc_vecs[idx],
                        multi_vector=mv,
                    )
                )
            file_vec = _pool_vectors(list(doc_vecs), use_pool)
            return _NonImageBuildResult(
                vector=file_vec,
                units=unit_records,
                used_filename_fallback=any(not au.document for au in audio_units),
            )

        if kind == "video":
            native_video = bool(getattr(self.backend, "supports_native_video", False))
            video_mv = gives_video_records(self.backend)
            if prepared_video is not None:
                segments = prepared_video.segments
                prepared_segments = prepared_video.prepared_segments
                audio_samples = prepared_video.audio_samples
                sample_rate = prepared_video.sample_rate
            else:
                segments, audio_samples, sample_rate = await _run_in_thread_shielded(
                    extract_video_media_cpu,
                    decode_target,
                    target_sample_rate=self.audio_options.sample_rate,
                    include_jpeg=not native_video,
                )
                prepared_segments = []
            audio_units = (
                await _run_in_thread_shielded(
                    process_audio_samples,
                    audio_samples,
                    sample_rate=sample_rate,
                    options=self.audio_options,
                    device=device_used,
                )
                if audio_samples.size > 0
                else []
            )
            unit_records = []
            visual_inputs: list[np.ndarray] = []
            audio_inputs: list[np.ndarray] = []
            next_idx = 0
            # (position in unit_records, segment) of each segment unit to give a record.
            mv_pending: list[tuple[int, VideoVisualSegment]] = []

            # 1) Native 60 s visual frame segments.
            for seg_i, seg in enumerate(segments):
                if native_video:
                    # One video input per segment (Qwen3-VL), as the #2 bakeoff measured it.
                    prep_tensors = (
                        prepared_segments[seg_i] if seg_i < len(prepared_segments) else None
                    )
                    if prep_tensors is not None:
                        seg_vec = await _run_in_thread_shielded(
                            self.backend.encode_prepared_video_frames,  # type: ignore[attr-defined]
                            prep_tensors,
                            device=device_used,
                        )
                        prepared_segments[seg_i] = None
                    else:
                        native_frames = _segment_frames(seg)
                        if not native_frames:
                            continue
                        seg_vec = await _run_in_thread_shielded(
                            self.backend.encode_video_frames,  # type: ignore[attr-defined]
                            native_frames,
                            duration_sec=max(seg.end_sec - seg.start_sec, 1e-3),
                            device=device_used,
                        )
                else:
                    frame_items = [
                        (f"{path_str}#vseg={seg.unit_index}#f={fi}", img_b)
                        for fi, img_b in enumerate(seg.frame_images)
                    ]
                    frame_vecs_map, _ = await _run_in_thread_shielded(
                        self.backend.encode_image_bytes,
                        frame_items,
                        pool=use_pool,
                        device=device_used,
                    )
                    seg_vecs = [frame_vecs_map[k] for k, _ in frame_items if k in frame_vecs_map]
                    if not seg_vecs:
                        continue
                    seg_vec = _pool_vectors(seg_vecs, use_pool)
                visual_inputs.append(seg_vec)
                if video_mv:
                    mv_pending.append((len(unit_records), seg))
                unit_records.append(
                    UnitRecord(
                        unit_id=f"{path_str}#vseg={seg.unit_index}",
                        kind="video",
                        unit_index=next_idx,
                        start_sec=seg.start_sec,
                        end_sec=seg.end_sec,
                        text="",
                        vector=seg_vec,
                    )
                )
                next_idx += 1

            # Multi-vector records, several segments per call; frames are decoded per call.
            for start in range(0, len(mv_pending), _VIDEO_SEGMENTS_PER_CALL):
                with_frames = [
                    (pos, frames)
                    for pos, seg in mv_pending[start : start + _VIDEO_SEGMENTS_PER_CALL]
                    if (frames := _segment_frames(seg))
                ]
                if not with_frames:
                    continue
                seg_mvs = await _run_in_thread_shielded(
                    encode_video_segment_records,
                    self.backend,
                    [frames for _, frames in with_frames],
                    device=device_used,
                )
                for (pos, _), seg_mv in zip(with_frames, seg_mvs, strict=True):
                    unit_records[pos] = replace(unit_records[pos], multi_vector=seg_mv)

            # 2) Video soundtrack through the 30 s audio-as-described-text pipeline.
            if audio_units:
                docs = [au.document or safe_name for au in audio_units]
                doc_vecs = await _run_in_thread_shielded(
                    self._encode_documents, docs, pool=use_pool, device=device_used
                )
                for idx, au in enumerate(audio_units):
                    audio_inputs.append(doc_vecs[idx])
                    mv = None
                    if callable(encode_mv_fn):
                        mv = await _run_in_thread_shielded(
                            encode_mv_fn, au.document or safe_name, device=device_used
                        )
                    unit_records.append(
                        UnitRecord(
                            unit_id=f"{path_str}#vaudio={au.unit_index}",
                            kind="video",
                            unit_index=next_idx,
                            start_sec=au.start_sec,
                            end_sec=au.end_sec,
                            text=au.document,
                            transcript=au.transcript,
                            features_json=json.dumps(au.features.to_dict(), sort_keys=True),
                            caption=au.caption,
                            vector=doc_vecs[idx],
                            multi_vector=mv,
                        )
                    )
                    next_idx += 1

            # Pool visual segments for the file-level layout vector so audio
            # descriptions do not skew videos into the text cone; fall back to
            # audio units only when no visual frames decoded.
            pooled_inputs = visual_inputs or audio_inputs
            if not pooled_inputs:
                if strict_decode:
                    raise ValueError(f"Failed to decode video file: {path.name}")
                fallback_mat = await _run_in_thread_shielded(
                    self._encode_documents, [safe_name], pool=use_pool, device=device_used
                )
                pooled_inputs.append(fallback_mat[0])
                unit_records.append(
                    UnitRecord(
                        unit_id=f"{path_str}#vseg=0",
                        kind="video",
                        unit_index=0,
                        start_sec=0.0,
                        end_sec=0.0,
                        text="",
                        vector=fallback_mat[0],
                    )
                )
                return _NonImageBuildResult(
                    vector=_pool_vectors(pooled_inputs, use_pool),
                    units=unit_records,
                    used_filename_fallback=True,
                    decode_fallback=True,
                )
            return _NonImageBuildResult(
                vector=_pool_vectors(pooled_inputs, use_pool),
                units=unit_records,
                used_filename_fallback=any(not au.document for au in audio_units),
            )

        _ = root_str
        raise ValueError(f"Unsupported non-image kind: {kind!r}")

    async def index_folders(
        self,
        roots: Sequence[str],
        *,
        excludes: Sequence[str] | None = None,
        steps: int | None = None,
        batch_size: int = 32,
        pool: PoolMode | None = None,
        device: DeviceRequest = "auto",
        include_code: bool | None = None,
        wait: bool = True,
        confirm_above_bytes: int | None = None,
        confirmed_roots: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Incrementally index multimodal folders, committing progress per file.

        Requests run one at a time, in the order they came in: one waits for every older request
        to end, or to be queued, before it reads folder settings or walks.

        With ``wait``, the reply comes once the request ends or pauses. Without, it comes at once
        (see :meth:`_start`) and the request runs in the background the same way; ``status``
        follows it by id. ``confirm_above_bytes`` asks for consent first, which
        ``confirmed_roots`` gives; both need ``wait=False``.
        """
        self._admit()
        self.gpu.validate_device_capability(device)
        if wait and (confirm_above_bytes is not None or confirmed_roots is not None):
            raise ProtocolError(
                "invalid_request", "'confirm' and 'confirmed_roots' need \"wait\": false"
            )
        resolved_roots = _resolve_roots(roots)
        job = _IndexJob(
            roots=resolved_roots,
            excludes=None if excludes is None else tuple(excludes),
            steps=None if steps is None else max(1, int(steps)),
            batch_size=max(1, int(batch_size)),
            pool=pool or self.default_pool,
            device=device,
            include_code=include_code,
        )
        if wait:
            return await self._index(self._new_request(job))
        return await self._start(job, confirm_above_bytes, confirmed_roots)

    def _new_request(self, job: _IndexJob) -> _Request:
        """Record a request for ``job``, last in line."""
        req = _Request(id=self._next_request, job=job, key=job.join_key())
        self._next_request += 1
        self._requests[req.id] = req
        return req

    def _joinable(self, job: _IndexJob) -> _Request | None:
        """An unfinished request that indexes the same as ``job`` would."""
        key = job.join_key()
        return next((req for req in self._unfinished() if req.key == key), None)

    async def _start(
        self,
        job: _IndexJob,
        confirm_above_bytes: int | None,
        confirmed_roots: Sequence[str] | None,
    ) -> dict[str, Any]:
        """A ``wait: false`` request: join an unfinished identical one, or ask for consent, or
        start it in the background and name it at once."""
        if (joined := self._joinable(job)) is not None:
            return self._named(joined, joined=True)
        if confirm_above_bytes is None:
            return self._named(self._run_in_background(job), joined=False)
        resolved = [str(root) for root in job.roots]
        # Taken whenever consent may be asked, as ``estimate`` takes it, off the event loop: of
        # the folders the request resolved, for its pool, so it counts the work it would do.
        estimate = await self._estimate(
            job.roots,
            job.excludes,
            include_code=job.include_code,
            pool=job.pool,
            device=job.device,
        )
        pending = {key: estimate[key] for key in ("pending_files", "pending_bytes")}
        # Shutdown may have begun while it was estimated.
        self._admit()
        # An identical request may have started while this one was estimated.
        if (joined := self._joinable(job)) is not None:
            return self._named(joined, joined=True, **pending)
        if confirmed_roots is None or set(confirmed_roots) != set(resolved):
            why = self._consent_reasons(job.roots, estimate["pending_bytes"], confirm_above_bytes)
            if why:
                return {"state": "needs_consent", "why": why, "roots": resolved, **pending}
        return self._named(self._run_in_background(job), joined=False, **pending)

    def _consent_reasons(
        self, roots: Sequence[Path], pending_bytes: int, above_bytes: int
    ) -> list[str]:
        """Why indexing ``roots`` needs the user's consent: ``root`` (``/``), ``home`` (the
        daemon user's home folder), ``network`` (a network filesystem), ``size`` (more than
        ``above_bytes`` to index). Empty when it does not."""
        home = Path(os.path.realpath(os.path.expanduser("~")))
        mountinfo = _read_mountinfo()
        why = []
        if any(root == Path("/") for root in roots):
            why.append("root")
        if any(root == home for root in roots):
            why.append("home")
        if any(_fstype_of(root, mountinfo) in NETWORK_FSTYPES for root in roots):
            why.append("network")
        if pending_bytes > above_bytes:
            why.append("size")
        return why

    def _start_existing_in_background(self, req: _Request) -> _Request:
        """Schedule an existing request ``req`` onto a tracked background task."""
        req.start()
        started = False

        async def run() -> None:
            nonlocal started
            started = True
            with suppress(Exception):
                await self._index(req)

        def finished(task: asyncio.Task[None]) -> None:
            self._background.discard(task)
            if not started:
                # Cancelled before its first step, so :meth:`_index` never ran to end it.
                self._end(req, "cancelled")
                self._pass_turn()

        task = asyncio.create_task(run())
        self._background.add(task)
        task.add_done_callback(finished)
        return req

    def _run_in_background(self, job: _IndexJob) -> _Request:
        """Record a request for ``job`` and run it as a ``wait: true`` one runs, on a task held
        until it ends. Its outcome, an error too, is in its record."""
        return self._start_existing_in_background(self._new_request(job))

    def _admit(self) -> None:
        """Refuse new indexing once shutdown has begun."""
        if self._closing:
            raise ProtocolError(
                "shutting_down", "media-index is shutting down and admits no new indexing"
            )

    def stop_admitting(self) -> None:
        """Refuse new indexing for the rest of this indexer's life: ``index_folders``,
        ``resume``, and a request whose consent estimate ends after this. Nothing reopens it:
        a daemon serves one listener and exits after stopping, and a listener started anew
        could otherwise admit work while an earlier ``stop()`` still drains."""
        self._closing = True

    async def end_requests(self) -> None:
        """Cancel every task running a request, whatever started it, and every background
        request not yet started, and wait until they have ended, each walk they await too, so
        that once admission is closed nothing reads or writes the index after this returns."""
        tasks = (self._executing | self._background) - {asyncio.current_task()}
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def _named(self, req: _Request, *, joined: bool, **pending: int) -> dict[str, Any]:
        """The reply naming ``req``, as it is now: a new one has yet to take its first step, so
        is ``waiting``. Its ``instance`` is the one ``status`` reports, as ids are unique only
        within one daemon's life."""
        return {
            "request": req.id,
            "instance": self.instance,
            "state": req.state,
            "roots": req.roots,
            "joined": joined,
            **pending,
        }

    def _queue(self, req: _Request) -> dict[str, Any]:
        """Hold ``req`` for ``resume``, untouched, and reply that it is paused. The reply comes
        first: a request it fails for, such as one for a pool the backend lacks, is not held."""
        pool = req.job.pool
        reply = {
            "state": "paused",
            **self._layout_meta(pool),
            "indexed": 0,
            "skipped": 0,
            "pruned": 0,
            "failed": 0,
            "failed_files": self.store.count_failed_files(self.backend.layout_space_id(pool)),
            "remaining": 0,
            "errors": {},
        }
        self._enqueue_paused_job(req)
        return reply

    async def _index(self, req: _Request) -> dict[str, Any]:
        """Run ``req``, new or from the queue, until it ends or pauses, recording which."""
        job = req.job
        excludes = job.excludes
        include_code = job.include_code
        device = job.device
        use_pool = job.pool
        batch_limit = job.batch_size
        max_steps = job.steps

        # Listed from the start, so a client sees its folders taken in hand while they wait their
        # turn and while they are walked.
        req.start()
        pending: list[_PendingItem] = []
        seen_pending: set[str] = set()
        skipped = 0
        pruned = 0
        root_fds: dict[str, int] = {}
        error: str | None = None
        video_prefetch: dict[str, Future[_PreparedVideoMedia]] = {}
        executing = asyncio.current_task()
        if executing is not None:
            self._executing.add(executing)

        # All of it runs under the cleanup that ends its turn: however early it fails, it never
        # holds up newer requests.
        try:
            if not self._pause_event.is_set():
                return self._queue(req)
            layout_id = self.backend.layout_space_id(use_pool)
            while True:
                older = [other for other in self._unfinished() if other.id < req.id]
                # Its turn comes once every older request has ended or been queued; while
                # paused, it then queues behind them, without walking.
                if not self._pause_event.is_set() and all(o.state == "paused" for o in older):
                    return self._queue(req)
                if not older:
                    break
                await self._turn_changed.wait()
            req.state = "running"
            known_stamps = self.store.get_known_file_stamps(layout_id)
            indexed_stamps, failed_stamps = known_stamps
            alpha_unchecked = self.store.get_alpha_unchecked_paths(layout_id)
            alpha_candidates: list[_PendingItem] = []
            seen_alpha: set[str] = set()
            # Walk deeper (more specific) roots first so overlapping [parent, child] and
            # [child, parent] apply identical per-folder settings regardless of root order.
            walk_roots = sorted(job.roots, key=lambda r: -len(r.parts))
            for resolved_root in walk_roots:
                root_str = str(resolved_root)
                eff_excludes = self._effective_excludes(resolved_root, excludes)
                if eff_excludes is None:
                    continue
                # Only rows written before the folder is opened may be pruned after the walk;
                # a folder replaced before it is opened is the one walked. Each ``indexed_at``
                # and ``failed_at`` is read while its writer holds SQLite's write lock, and so
                # is this cutoff. One connection holds that lock at a time: a row committed
                # after the cutoff took the lock after it, so is stamped no earlier and kept;
                # one stamped earlier was committed before it, so before the walk. Should the
                # clock step back during the walk, a row written meanwhile could be pruned,
                # which costs only its re-indexing.
                walk_began = self.store.write_cutoff()
                try:
                    root_fds[root_str] = open_directory_fd(resolved_root)
                except OSError:
                    continue
                self.store.upsert_folder(root_str, excludes=eff_excludes, include_code=include_code)
                folder_cfg = self.store.get_folder_config(root_str)
                eff_code = (
                    include_code
                    if include_code is not None
                    else (folder_cfg.include_code if folder_cfg is not None else False)
                )
                eff_deepseek = folder_cfg.deepseek_ocr if folder_cfg is not None else False
                # The walk runs off the event loop so searches keep answering meanwhile; a
                # cancelled request still waits for it before closing its descriptor.
                discovered, live_set, scan_complete = await _run_in_thread_shielded(
                    _walk_anchored,
                    resolved_root,
                    root_fds[root_str],
                    eff_excludes,
                    include_code=eff_code,
                )
                if scan_complete:
                    still_missing = partial(
                        _still_missing,
                        resolved_root,
                        root_fds[root_str],
                        eff_excludes,
                        include_code=eff_code,
                    )
                    pruned += await self._prune_stale(root_str, live_set, walk_began, still_missing)
                for n, (file_path, rel_path, kind, st_size, st_mtime_ns) in enumerate(
                    discovered, start=1
                ):
                    if n % _YIELD_EVERY == 0:
                        await asyncio.sleep(0)
                    file_path_str = str(file_path)
                    if file_path_str in seen_pending or file_path_str in seen_alpha:
                        continue
                    if not self._needs_indexing(
                        file_path_str,
                        kind,
                        st_size,
                        st_mtime_ns,
                        layout_id,
                        known_stamps=known_stamps,
                    ):
                        expected_sig = self._pipeline_sig(kind)
                        stamp = (st_size, st_mtime_ns, expected_sig)
                        # Check failed_stamps too so unchanged rows that already failed refresh
                        # are not re-probed on every subsequent run.
                        if (
                            kind == "image"
                            and file_path_str in alpha_unchecked
                            and indexed_stamps.get(file_path_str) == stamp
                            and failed_stamps.get(file_path_str) != stamp
                        ):
                            seen_alpha.add(file_path_str)
                            alpha_candidates.append(
                                (
                                    root_str,
                                    file_path,
                                    rel_path,
                                    kind,
                                    st_size,
                                    st_mtime_ns,
                                    eff_deepseek,
                                )
                            )
                            continue
                        skipped += 1
                        continue
                    seen_pending.add(file_path_str)
                    pending.append(
                        (root_str, file_path, rel_path, kind, st_size, st_mtime_ns, eff_deepseek)
                    )

            if alpha_candidates:
                probe_skipped, paused_remaining = await self._probe_alpha_candidates(
                    alpha_candidates,
                    root_fds=root_fds,
                    layout_id=layout_id,
                    pending=pending,
                    seen_pending=seen_pending,
                )
                skipped += probe_skipped
                if paused_remaining is not None:
                    reply = {
                        "state": "paused",
                        **self._layout_meta(use_pool),
                        "indexed": 0,
                        "skipped": skipped,
                        "pruned": pruned,
                        "failed": 0,
                        "failed_files": self.store.count_failed_files(layout_id),
                        "remaining": paused_remaining,
                        "errors": {},
                    }
                    self._enqueue_paused_job(req)
                    return reply

            if batch_limit > 1:
                pending.sort(key=lambda item: _KIND_ORDER.get(item[3], 99))
            self._state.total_estimated = skipped + len(pending)
            req.found(
                (
                    (
                        str(item[1]),
                        item[4],
                        item[3],
                        self._effective_deepseek(item[3], item[6]),
                    )
                    for item in pending
                ),
                now=self.clock(),
            )
            indexed = 0
            errors: dict[str, str] = {}
            steps_done = 0
            cursor = 0
            paused_mid_run = False
            can_prepare = _supports_prepared_encode(self.backend)
            can_prepare_video = _supports_prepared_video_encode(self.backend)
            native_video = bool(getattr(self.backend, "supports_native_video", False))
            can_parallel_ocr = self.document_options.deepseek_stage is None
            has_image_mv = callable(getattr(self.backend, "encode_images_multi_vector", None))

            def _advance_paths(
                paths: Sequence[str],
                *,
                device_used: DeviceUsed | None = None,
                update_rate: bool = True,
                skip_rate_sample: bool = False,
            ) -> None:
                req.advance_batch(
                    paths,
                    now=self.clock(),
                    device_used=device_used,
                    on_rate_sample=self._record_rate_sample,
                    update_rate=update_rate,
                    skip_rate_sample=skip_rate_sample,
                )

            def _record_read_errors(read_errors: Sequence[_ReadErrorItem]) -> list[str]:
                err_paths: list[str] = []
                for (
                    err_root,
                    err_path,
                    err_kind,
                    err_size,
                    err_mtime_ns,
                    err_msg,
                    is_not_found,
                ) in read_errors:
                    errors[err_path] = err_msg
                    if not is_not_found:
                        self.store.record_file_failure(
                            path=err_path,
                            root_path=err_root,
                            size=err_size,
                            mtime_ns=err_mtime_ns,
                            layout_space_id=layout_id,
                            error=err_msg,
                            pipeline_sig=self._pipeline_sig(err_kind),
                        )
                    err_paths.append(err_path)
                return err_paths

            async def _run_image_dataloader(
                windows: Sequence[list[_PendingItem]],
                effective_req: DeviceRequest,
            ) -> bool:
                """Stream pure-image windows through a bounded RAM DataLoader + GPU thread.

                Returns True when interrupted by a GPU yield lease so the caller re-evaluates
                ``_chunk_device`` and continues from the uncommitted ``cursor``.
                """
                nonlocal cursor, indexed, steps_done, paused_mid_run
                if not windows:
                    return False

                loop = asyncio.get_running_loop()
                stop_event = threading.Event()
                ready_cond = threading.Condition()
                ready_q: deque[_ReadyImageBatch | None] = deque()
                ready_batches = 0
                commit_batches = 0
                buffered_bytes = 0
                commit_q: asyncio.Queue[_EncodedImageBatch | None] = asyncio.Queue()
                unconsumed_ready: list[_ReadyImageBatch] = []
                unconsumed_encoded: list[_EncodedImageBatch] = []
                producer_exc: BaseException | None = None
                gpu_exc: BaseException | None = None
                yield_triggered = False

                def _release_budget(
                    byte_delta: int,
                    *,
                    enter_commit: bool = False,
                    finish_commit: bool = False,
                ) -> None:
                    nonlocal commit_batches, buffered_bytes
                    with ready_cond:
                        if enter_commit:
                            commit_batches += 1
                        if finish_commit:
                            commit_batches = max(0, commit_batches - 1)
                        buffered_bytes = max(0, buffered_bytes - byte_delta)
                        ready_cond.notify_all()

                def _producer_main() -> None:
                    nonlocal ready_batches, buffered_bytes, producer_exc
                    io_pool = _get_index_io_pool()
                    ocr_pool = _get_ocr_pool() if can_parallel_ocr else None
                    io_futs: deque[tuple[int, Future[_ReadWindow]]] = deque()
                    io_ahead = 4
                    win_iter = iter(windows)
                    exhausted = False
                    try:
                        while True:
                            while not exhausted and len(io_futs) < io_ahead:
                                with ready_cond:
                                    while (
                                        not stop_event.is_set()
                                        and self._pause_event.is_set()
                                        and (
                                            ready_batches + len(io_futs) >= _MAX_READY_GPU_BATCHES
                                            or commit_batches >= _MAX_COMMIT_BACKLOG
                                            or (
                                                ready_batches + len(io_futs)
                                                >= _MIN_READY_GPU_BATCHES
                                                and buffered_bytes >= _MAX_DATALOADER_BYTES
                                            )
                                        )
                                    ):
                                        ready_cond.wait(timeout=0.05)
                                    if stop_event.is_set() or not self._pause_event.is_set():
                                        exhausted = True
                                        break
                                try:
                                    win = next(win_iter)
                                except StopIteration:
                                    exhausted = True
                                    break
                                chunk = [item for item in win if str(item[1]) in req.left]
                                fut = io_pool.submit(
                                    _read_and_prepare_window,
                                    chunk,
                                    root_fds,
                                    prepare_backend=self.backend if can_prepare else None,
                                    use_pool=use_pool,
                                )
                                io_futs.append((len(win), fut))

                            if not io_futs:
                                break
                            if stop_event.is_set() or not self._pause_event.is_set():
                                break

                            win_len, fut = io_futs.popleft()
                            read_window = fut.result()
                            if stop_event.is_set() or not self._pause_event.is_set():
                                break

                            ocr_futures: dict[str, Future[ExtractedUnit]] = {}
                            if ocr_pool is not None and read_window.read_images:
                                prepared_errs = (
                                    read_window.prepared.errors
                                    if read_window.prepared is not None
                                    else {}
                                )
                                for item in read_window.read_images:
                                    p_str = item[1]
                                    if p_str in prepared_errs:
                                        continue
                                    use_ds = (
                                        item[8] and not self.document_options.deepseek_ocr_enabled
                                    )
                                    img_opts = (
                                        replace(self.document_options, deepseek_ocr_enabled=True)
                                        if use_ds
                                        else self.document_options
                                    )
                                    ocr_futures[p_str] = ocr_pool.submit(
                                        extract_image_ocr_unit, item[4], options=img_opts
                                    )

                            raw_bytes = sum(len(item[4]) for item in read_window.read_images)
                            prepared_bytes = _prepared_nbytes(read_window.prepared)
                            batch = _ReadyImageBatch(
                                window_len=win_len,
                                read_window=read_window,
                                ocr_futures=ocr_futures,
                                raw_bytes=raw_bytes,
                                prepared_bytes=prepared_bytes,
                            )
                            with ready_cond:
                                if stop_event.is_set() or not self._pause_event.is_set():
                                    unconsumed_ready.append(batch)
                                    break
                                ready_q.append(batch)
                                ready_batches += 1
                                buffered_bytes += raw_bytes + prepared_bytes
                                ready_cond.notify_all()
                    except BaseException as exc:
                        producer_exc = exc
                        stop_event.set()
                    finally:
                        while io_futs:
                            _, pending_fut = io_futs.popleft()
                            if not pending_fut.cancel() and not pending_fut.done():
                                with suppress(BaseException):
                                    pending_fut.result()
                        with ready_cond:
                            ready_q.append(None)
                            ready_cond.notify_all()

                def _gpu_consumer_main(device_used: DeviceUsed) -> None:
                    nonlocal gpu_exc, yield_triggered, ready_batches
                    cpu_fallback_batches = 0
                    try:
                        while True:
                            if stop_event.is_set() or not self._pause_event.is_set():
                                break
                            if device_used == "gpu" and self.gpu.should_yield_gpu():
                                yield_triggered = True
                                stop_event.set()
                                with ready_cond:
                                    ready_cond.notify_all()
                                break
                            if (
                                device == "auto"
                                and device_used == "cpu"
                                and (
                                    cpu_fallback_batches >= _CPU_RETRY_GPU_BATCHES
                                    or (
                                        cpu_fallback_batches >= 1
                                        and not self.gpu.should_yield_gpu()
                                    )
                                )
                            ):
                                # Periodically exit CPU fallback so ``device="auto"`` re-checks
                                # GPU admission once a yield lease ends or VRAM clears.
                                yield_triggered = True
                                stop_event.set()
                                with ready_cond:
                                    ready_cond.notify_all()
                                break
                            with ready_cond:
                                while (
                                    not ready_q
                                    and not stop_event.is_set()
                                    and self._pause_event.is_set()
                                ):
                                    ready_cond.wait(timeout=0.05)
                                if not ready_q:
                                    break
                                ready_batch = ready_q.popleft()
                                if ready_batch is not None:
                                    ready_batches = max(0, ready_batches - 1)
                                    ready_cond.notify_all()
                            if ready_batch is None:
                                break
                            active_batch: _ReadyImageBatch | None = ready_batch
                            try:
                                if stop_event.is_set() or not self._pause_event.is_set():
                                    break
                                if device_used == "gpu" and self.gpu.should_yield_gpu():
                                    yield_triggered = True
                                    stop_event.set()
                                    with ready_cond:
                                        ready_cond.notify_all()
                                    break
                                rw = ready_batch.read_window
                                batch_was_cold = False
                                gpu_elapsed_s = 0.0
                                if rw.read_images:
                                    res_before = self._residency_snapshot(
                                        device_used, kinds=("image",), with_audio=False
                                    )
                                    gpu_t0 = self.clock()
                                    if rw.prepared is not None:
                                        vectors, batch_errors = self.backend.encode_prepared_images(  # type: ignore[attr-defined]
                                            rw.prepared,
                                            device=device_used,
                                        )
                                        image_mvs = (
                                            _image_multi_vectors(
                                                self.backend,
                                                [item[4] for item in rw.read_images],
                                                device_used,
                                            )
                                            if has_image_mv
                                            else [None] * len(rw.read_images)
                                        )
                                    else:
                                        vectors, batch_errors, image_mvs = (
                                            _image_vectors_and_records(
                                                self.backend,
                                                [(item[1], item[4]) for item in rw.read_images],
                                                pool=use_pool,
                                                device=device_used,
                                                records=has_image_mv,
                                            )
                                        )
                                    gpu_elapsed_s = max(0.0, self.clock() - gpu_t0)
                                    res_after = self._residency_snapshot(
                                        device_used, kinds=("image",), with_audio=False
                                    )
                                    batch_was_cold = self._did_cold_load(res_before, res_after)
                                else:
                                    vectors, batch_errors = {}, {}
                                    image_mvs = []
                                rw.prepared = None
                                _release_budget(ready_batch.prepared_bytes, enter_commit=True)
                                mv_by_path = {
                                    item[1]: mv
                                    for item, mv in zip(rw.read_images, image_mvs, strict=True)
                                }
                                encoded = _EncodedImageBatch(
                                    window_len=ready_batch.window_len,
                                    read_errors=rw.read_errors,
                                    read_images=rw.read_images,
                                    vectors=vectors,
                                    batch_errors=batch_errors,
                                    mv_by_path=mv_by_path,
                                    ocr_futures=ready_batch.ocr_futures,
                                    raw_bytes=ready_batch.raw_bytes,
                                    device_used=device_used,
                                    included_cold_load=batch_was_cold,
                                    gpu_elapsed_s=gpu_elapsed_s,
                                )
                                active_batch = None
                                if device == "auto" and device_used == "cpu":
                                    cpu_fallback_batches += 1
                                loop.call_soon_threadsafe(commit_q.put_nowait, encoded)
                            finally:
                                if active_batch is not None:
                                    unconsumed_ready.append(active_batch)
                    except ProtocolError as exc:
                        if exc.code == "gpu_yield_blocked":
                            yield_triggered = True
                        else:
                            gpu_exc = exc
                        stop_event.set()
                        with ready_cond:
                            ready_cond.notify_all()
                    except BaseException as exc:
                        gpu_exc = exc
                        stop_event.set()
                        with ready_cond:
                            ready_cond.notify_all()
                    finally:
                        loop.call_soon_threadsafe(commit_q.put_nowait, None)

                async def _run_gpu_slot() -> None:
                    """Hold ``inference_slot`` ONLY while the GPU consumer thread runs,
                    releasing it immediately on yield without waiting for OCR/SQLite commits."""
                    nonlocal yield_triggered
                    try:
                        async with self.gpu.inference_slot(effective_req) as device_used:
                            inner = asyncio.ensure_future(
                                asyncio.to_thread(_gpu_consumer_main, device_used)
                            )
                            try:
                                await asyncio.shield(inner)
                            finally:
                                stop_event.set()
                                with ready_cond:
                                    ready_cond.notify_all()
                                while not inner.done():
                                    with suppress(BaseException):
                                        await asyncio.shield(inner)
                    except ProtocolError as exc:
                        if exc.code == "gpu_yield_blocked":
                            yield_triggered = True
                            stop_event.set()
                            with ready_cond:
                                ready_cond.notify_all()
                            loop.call_soon_threadsafe(commit_q.put_nowait, None)
                        else:
                            stop_event.set()
                            with ready_cond:
                                ready_cond.notify_all()
                            loop.call_soon_threadsafe(commit_q.put_nowait, None)
                            raise
                    except BaseException:
                        stop_event.set()
                        with ready_cond:
                            ready_cond.notify_all()
                        loop.call_soon_threadsafe(commit_q.put_nowait, None)
                        raise

                producer_task = asyncio.ensure_future(asyncio.to_thread(_producer_main))
                gpu_runner_task = asyncio.create_task(_run_gpu_slot())
                try:
                    while True:
                        encoded = await commit_q.get()
                        if encoded is None:
                            break
                        if not self._pause_event.is_set():
                            paused_mid_run = True
                            stop_event.set()
                            with ready_cond:
                                ready_cond.notify_all()
                            unconsumed_encoded.append(encoded)
                            break

                        commit_t0 = self.clock()
                        err_paths = _record_read_errors(encoded.read_errors)
                        if err_paths:
                            req.advance_batch(err_paths, update_rate=False)

                        batch_paused = False
                        batch_slices: set[tuple[str, bool]] = {
                            ("image", self._effective_deepseek("image", item[8]))
                            for item in encoded.read_images
                        }
                        slice_work_dt: dict[tuple[str, bool], float] = {}
                        for (
                            b_root,
                            b_path,
                            b_img_path,
                            b_rel_path,
                            b_raw_bytes,
                            b_digest,
                            b_size,
                            b_mtime_ns,
                            b_use_deepseek,
                        ) in encoded.read_images:
                            if self._control_barrier is not None:
                                await self._control_barrier()
                            else:
                                await asyncio.sleep(0)
                            if not self._pause_event.is_set():
                                paused_mid_run = True
                                batch_paused = True
                                stop_event.set()
                                with ready_cond:
                                    ready_cond.notify_all()
                                unconsumed_encoded.append(encoded)
                                break
                            vec = encoded.vectors.get(b_path)
                            if vec is None:
                                unused_ocr = encoded.ocr_futures.pop(b_path, None)
                                if unused_ocr is not None:
                                    await _drain_background_futures([unused_ocr])
                                err_msg = encoded.batch_errors.get(b_path, "Failed to encode image")
                                errors[b_path] = err_msg
                                self.store.record_file_failure(
                                    path=b_path,
                                    root_path=b_root,
                                    size=b_size,
                                    mtime_ns=b_mtime_ns,
                                    layout_space_id=layout_id,
                                    error=err_msg,
                                )
                                req.advance(b_path, update_rate=False, record_pending_rate=False)
                                continue
                            img_work_t0 = self.clock()
                            ocr_fut = encoded.ocr_futures.pop(b_path, None)
                            if ocr_fut is not None:
                                ocr_unit = await _wait_future_shielded(ocr_fut)
                            else:
                                use_ds = (
                                    b_use_deepseek
                                    and not self.document_options.deepseek_ocr_enabled
                                )
                                img_opts = (
                                    replace(self.document_options, deepseek_ocr_enabled=True)
                                    if use_ds
                                    else self.document_options
                                )
                                ocr_unit = await _run_in_thread_shielded(
                                    extract_image_ocr_unit,
                                    b_raw_bytes,
                                    options=img_opts,
                                )
                            img_units = [
                                UnitRecord(
                                    unit_id=f"{b_path}#image=0",
                                    kind="image",
                                    unit_index=0,
                                    box=ocr_unit.box,
                                    char_start=ocr_unit.char_start,
                                    char_end=ocr_unit.char_end,
                                    text=ocr_unit.text,
                                    vector=vec,
                                    multi_vector=encoded.mv_by_path.get(b_path),
                                )
                            ]
                            wrote = self._commit_indexed_file(
                                path=b_img_path,
                                root_path=b_root,
                                raw_bytes=b_raw_bytes,
                                digest=b_digest,
                                size=b_size,
                                mtime_ns=b_mtime_ns,
                                kind="image",
                                layout_id=layout_id,
                                vec=vec,
                                units=img_units,
                                root_fd=root_fds[b_root],
                                relative_path=b_rel_path,
                                deepseek_ocr=b_use_deepseek,
                            )
                            img_slice = ("image", self._effective_deepseek("image", b_use_deepseek))
                            slice_work_dt[img_slice] = slice_work_dt.get(img_slice, 0.0) + max(
                                0.0, self.clock() - img_work_t0
                            )
                            req.advance(b_path, update_rate=False)
                            if wrote:
                                indexed += 1
                                self._state.processed_in_run += 1

                        commit_done = self.clock()
                        commit_elapsed_s = max(0.0, commit_done - commit_t0)
                        req.flush_rate(
                            now=commit_done,
                            device_used=encoded.device_used,
                            on_rate_sample=self._record_rate_sample,
                            skip_rate_sample=encoded.included_cold_load,
                            min_dt=max(encoded.gpu_elapsed_s, commit_elapsed_s),
                            fallback_slices=batch_slices,
                            slice_durations=slice_work_dt if len(batch_slices) > 1 else None,
                            discarded=bool(encoded.read_errors or encoded.read_images),
                        )
                        _release_budget(encoded.raw_bytes, finish_commit=True)
                        if batch_paused:
                            break
                        cursor += encoded.window_len
                        steps_done += 1
                        if not self._pause_event.is_set():
                            paused_mid_run = True
                            stop_event.set()
                            with ready_cond:
                                ready_cond.notify_all()
                            break
                finally:
                    stop_event.set()
                    with ready_cond:
                        ready_cond.notify_all()
                    while not gpu_runner_task.done():
                        with suppress(BaseException):
                            await asyncio.shield(gpu_runner_task)
                    while not producer_task.done():
                        with suppress(BaseException):
                            await asyncio.shield(producer_task)
                    while True:
                        try:
                            leftover_enc = commit_q.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                        if leftover_enc is not None:
                            unconsumed_encoded.append(leftover_enc)
                    with ready_cond:
                        while ready_q:
                            leftover_ready = ready_q.popleft()
                            if leftover_ready is not None:
                                unconsumed_ready.append(leftover_ready)
                    leftover_ocr: list[Future[Any]] = []
                    for batch_r in unconsumed_ready:
                        leftover_ocr.extend(batch_r.ocr_futures.values())
                    for batch_e in unconsumed_encoded:
                        leftover_ocr.extend(batch_e.ocr_futures.values())
                    if leftover_ocr:
                        await _drain_background_futures(leftover_ocr)

                # Propagate any slot/backend error raised by the GPU runner or producer.
                if not gpu_runner_task.cancelled():
                    runner_exc = gpu_runner_task.exception()
                    if runner_exc is not None:
                        raise runner_exc
                if gpu_exc is not None:
                    raise gpu_exc
                if producer_exc is not None:
                    raise producer_exc
                return yield_triggered

            while cursor < len(pending) and (max_steps is None or steps_done < max_steps):
                if not self._pause_event.is_set():
                    paused_mid_run = True
                    break
                if device != "cpu" and await self.gpu.has_active_yield_block():
                    effective_req = await self._chunk_device(device)
                    if effective_req is None:
                        paused_mid_run = True
                        break
                    req.note_activity(self.clock())
                else:
                    effective_req = device

                # Fast path: contiguous pure-image runs with batch_size > 1 stream through
                # the bounded RAM DataLoader + dedicated GPU consumer + concurrent committer.
                if batch_limit > 1 and pending[cursor][3] == "image":
                    img_end = cursor
                    while img_end < len(pending) and pending[img_end][3] == "image":
                        img_end += 1
                    img_count = img_end - cursor
                    # When a bounded step count is requested and non-images follow, only stream
                    # full batch_limit windows so a short trailing image slice shares its step
                    # window with following non-images. Continuous runs stream all images.
                    if max_steps is not None and img_end < len(pending):
                        img_end = cursor + (img_count // batch_limit) * batch_limit
                    if max_steps is not None:
                        rem_steps = max(0, max_steps - steps_done)
                        img_end = min(img_end, cursor + rem_steps * batch_limit)
                    if img_end > cursor:
                        windows = [
                            pending[pos : min(pos + batch_limit, img_end)]
                            for pos in range(cursor, img_end, batch_limit)
                        ]
                        yielded = await _run_image_dataloader(windows, effective_req)
                        if paused_mid_run:
                            break
                        if yielded:
                            continue
                        continue

                def _schedule_video_prefetch(
                    start_pos: int,
                    *,
                    cur_pos: int,
                    cur_steps: int,
                    current_path: str | None = None,
                ) -> None:
                    """Keep up to ``_VIDEO_PREFETCH_AHEAD`` videos CPU-decoding across window
                    boundaries so GPU video encoding does not starve between files or windows."""
                    video_pool = _get_video_cpu_pool()
                    prefetch_end = (
                        len(pending)
                        if max_steps is None
                        else min(len(pending), cur_pos + (max_steps - cur_steps) * batch_limit)
                    )
                    lookahead_bytes = sum(
                        fut.result().nbytes
                        for p, fut in video_prefetch.items()
                        if p != current_path
                        and fut.done()
                        and not fut.cancelled()
                        and fut.exception() is None
                    )
                    max_lookahead = _VIDEO_PREFETCH_AHEAD if batch_limit > 1 else 1
                    min_lookahead = _MIN_VIDEO_PREFETCH_AHEAD if batch_limit > 1 else 1
                    submitted_ahead = 0
                    for pos in range(start_pos, prefetch_end):
                        ahead_root, ahead_path, ahead_rel, ahead_kind, *_ = pending[pos]
                        if ahead_kind != "video":
                            continue
                        ahead_str = str(ahead_path)
                        if ahead_str not in req.left:
                            continue
                        if ahead_str not in video_prefetch:
                            if (
                                submitted_ahead >= min_lookahead
                                and lookahead_bytes >= _MAX_VIDEO_PREFETCH_BYTES
                            ):
                                break
                            video_prefetch[ahead_str] = video_pool.submit(
                                _prepare_video_item_cpu,
                                ahead_path,
                                root_fd=root_fds[ahead_root],
                                relative_path=ahead_rel,
                                audio_options=self.audio_options,
                                backend=self.backend,
                                can_prepare_video=can_prepare_video,
                                native_video=native_video,
                            )
                        submitted_ahead += 1
                        if submitted_ahead >= max_lookahead:
                            break

                window = pending[cursor : cursor + batch_limit]
                # Start CPU video prefetching immediately if videos are coming up in this window
                # (overlapping PyAV decode with any trailing image reads/GPU forward in the window).
                if any(item[3] == "video" for item in window):
                    _schedule_video_prefetch(cursor, cur_pos=cursor, cur_steps=steps_done)
                # Files that ended already, before a lease held the chunk up, are not redone.
                chunk = [item for item in window if str(item[1]) in req.left]
                read_window = await _wait_future_shielded(
                    _get_index_io_pool().submit(
                        _read_and_prepare_window,
                        chunk,
                        root_fds,
                        prepare_backend=self.backend if can_prepare else None,
                        use_pool=use_pool,
                    )
                )

                read_images = read_window.read_images
                read_others = read_window.read_others
                read_errors = read_window.read_errors

                lease_arrived = False
                if read_images:
                    img_device_used: DeviceUsed = "cpu"
                    img_was_cold = False
                    try:
                        async with self.gpu.inference_slot(effective_req) as device_used:
                            img_device_used = device_used
                            img_res_before = self._residency_snapshot(
                                device_used, kinds=("image",), with_audio=False
                            )
                            if read_window.prepared is not None:
                                vectors, batch_errors = await _run_in_thread_shielded(
                                    self.backend.encode_prepared_images,  # type: ignore[attr-defined]
                                    read_window.prepared,
                                    device=device_used,
                                )
                                image_mvs = (
                                    await _run_in_thread_shielded(
                                        _image_multi_vectors,
                                        self.backend,
                                        [item[4] for item in read_images],
                                        device_used,
                                    )
                                    if has_image_mv
                                    else [None] * len(read_images)
                                )
                            else:
                                (
                                    vectors,
                                    batch_errors,
                                    image_mvs,
                                ) = await _run_in_thread_shielded(
                                    _image_vectors_and_records,
                                    self.backend,
                                    [(item[1], item[4]) for item in read_images],
                                    pool=use_pool,
                                    device=device_used,
                                    records=has_image_mv,
                                )
                            img_res_after = self._residency_snapshot(
                                device_used, kinds=("image",), with_audio=False
                            )
                            img_was_cold = self._did_cold_load(img_res_before, img_res_after)
                    except ProtocolError as exc:
                        if exc.code != "gpu_yield_blocked":
                            raise
                        req.note_activity(self.clock())
                        continue

                    err_paths = _record_read_errors(read_errors)
                    if err_paths:
                        _advance_paths(err_paths, update_rate=False)
                    mv_by_path = {
                        item[1]: mv for item, mv in zip(read_images, image_mvs, strict=True)
                    }
                    img_slices: set[tuple[str, bool]] = {
                        ("image", self._effective_deepseek("image", item[8]))
                        for item in read_images
                    }
                    img_slice_work_dt: dict[tuple[str, bool], float] = {}
                    for (
                        b_root,
                        b_path,
                        b_img_path,
                        b_rel_path,
                        b_raw_bytes,
                        b_digest,
                        b_size,
                        b_mtime_ns,
                        b_use_deepseek,
                    ) in read_images:
                        if self._control_barrier is not None:
                            await self._control_barrier()
                        else:
                            await asyncio.sleep(0)
                        if not self._pause_event.is_set():
                            paused_mid_run = True
                            break
                        vec = vectors.get(b_path)
                        if vec is None:
                            err_msg = batch_errors.get(b_path, "Failed to encode image")
                            errors[b_path] = err_msg
                            self.store.record_file_failure(
                                path=b_path,
                                root_path=b_root,
                                size=b_size,
                                mtime_ns=b_mtime_ns,
                                layout_space_id=layout_id,
                                error=err_msg,
                            )
                            req.advance(b_path, update_rate=False, record_pending_rate=False)
                            continue
                        img_work_t0 = self.clock()
                        img_opts = (
                            replace(self.document_options, deepseek_ocr_enabled=True)
                            if b_use_deepseek and not self.document_options.deepseek_ocr_enabled
                            else self.document_options
                        )
                        ocr_unit = await _run_in_thread_shielded(
                            extract_image_ocr_unit, b_raw_bytes, options=img_opts
                        )
                        img_units = [
                            UnitRecord(
                                unit_id=f"{b_path}#image=0",
                                kind="image",
                                unit_index=0,
                                box=ocr_unit.box,
                                char_start=ocr_unit.char_start,
                                char_end=ocr_unit.char_end,
                                text=ocr_unit.text,
                                vector=vec,
                                multi_vector=mv_by_path.get(b_path),
                            )
                        ]
                        wrote = self._commit_indexed_file(
                            path=b_img_path,
                            root_path=b_root,
                            raw_bytes=b_raw_bytes,
                            digest=b_digest,
                            size=b_size,
                            mtime_ns=b_mtime_ns,
                            kind="image",
                            layout_id=layout_id,
                            vec=vec,
                            units=img_units,
                            root_fd=root_fds[b_root],
                            relative_path=b_rel_path,
                            deepseek_ocr=b_use_deepseek,
                        )
                        img_slice = ("image", self._effective_deepseek("image", b_use_deepseek))
                        img_slice_work_dt[img_slice] = img_slice_work_dt.get(img_slice, 0.0) + max(
                            0.0, self.clock() - img_work_t0
                        )
                        req.advance(b_path, update_rate=False)
                        if wrote:
                            indexed += 1
                            self._state.processed_in_run += 1
                    req.flush_rate(
                        now=self.clock(),
                        device_used=img_device_used,
                        on_rate_sample=self._record_rate_sample,
                        skip_rate_sample=img_was_cold,
                        fallback_slices=img_slices,
                        slice_durations=img_slice_work_dt if len(img_slices) > 1 else None,
                        discarded=bool(read_errors or read_images),
                    )
                elif read_errors:
                    err_paths = _record_read_errors(read_errors)
                    if err_paths:
                        _advance_paths(err_paths, update_rate=False)
                        req.note_activity(self.clock())

                if not paused_mid_run and read_others:
                    for (
                        root_str,
                        path_str,
                        file_path,
                        rel_path,
                        kind,
                        raw_bytes,
                        digest,
                        size,
                        mtime_ns,
                        use_deepseek,
                    ) in read_others:
                        if self._control_barrier is not None:
                            await self._control_barrier()
                        else:
                            await asyncio.sleep(0)
                        if not self._pause_event.is_set():
                            paused_mid_run = True
                            break

                        # Keep upcoming videos CPU-decoding outside gpu.inference_slot across
                        # window boundaries without letting the active video's size stall prefetch.
                        if kind == "video":
                            _schedule_video_prefetch(
                                cursor,
                                cur_pos=cursor,
                                cur_steps=steps_done,
                                current_path=path_str,
                            )

                        media_snap: _FileSnapshot | None = None
                        prepared_video: _PreparedVideoMedia | None = None
                        file_stat_sig: tuple[int, int, int, int, int] | None = None
                        try:
                            if kind == "video":
                                vid_fut = video_prefetch[path_str]
                                prepared_video = await _wait_future_shielded(vid_fut)
                                if prepared_video.error is not None:
                                    video_prefetch.pop(path_str, None)
                                    vid_exc = prepared_video.error
                                    err_msg = str(vid_exc)
                                    errors[path_str] = err_msg
                                    transient_os = isinstance(vid_exc, OSError) and (
                                        isinstance(
                                            vid_exc, (FileNotFoundError, _SnapshotStorageError)
                                        )
                                        or vid_exc.errno in (errno.EMFILE, errno.ENFILE)
                                    )
                                    if not transient_os and not _is_transient_device_error(vid_exc):
                                        self.store.record_file_failure(
                                            path=path_str,
                                            root_path=root_str,
                                            size=size,
                                            mtime_ns=mtime_ns,
                                            layout_space_id=layout_id,
                                            error=err_msg,
                                            pipeline_sig=self._pipeline_sig(kind),
                                        )
                                    _advance_paths((path_str,), update_rate=False)
                                    req.note_activity(self.clock())
                                    continue
                                if not prepared_video.unchanged_during_decode:
                                    video_prefetch.pop(path_str, None)
                                    # Modified in place while decoding; skip without poisoning DB.
                                    _advance_paths((path_str,), update_rate=False)
                                    req.note_activity(self.clock())
                                    continue
                                digest = prepared_video.digest
                                size = prepared_video.size
                                mtime_ns = prepared_video.mtime_ns
                                file_stat_sig = prepared_video.stat_sig
                            elif kind == "audio":
                                try:
                                    media_snap = await _run_in_thread_shielded(
                                        _create_stable_media_snapshot,
                                        file_path,
                                        root_fd=root_fds[root_str],
                                        relative_path=rel_path,
                                    )
                                except OSError as exc:
                                    err_msg = str(exc)
                                    errors[path_str] = err_msg
                                    if not isinstance(
                                        exc, (FileNotFoundError, _SnapshotStorageError)
                                    ) and exc.errno not in (errno.EMFILE, errno.ENFILE):
                                        self.store.record_file_failure(
                                            path=path_str,
                                            root_path=root_str,
                                            size=size,
                                            mtime_ns=mtime_ns,
                                            layout_space_id=layout_id,
                                            error=err_msg,
                                            pipeline_sig=self._pipeline_sig(kind),
                                        )
                                    _advance_paths((path_str,), update_rate=False)
                                    req.note_activity(self.clock())
                                    continue
                                digest = media_snap.sha256
                                size = media_snap.size
                                mtime_ns = media_snap.mtime_ns
                                file_stat_sig = media_snap.commit_stat_sig

                            item_device_used: DeviceUsed = "cpu"
                            item_was_cold = False
                            try:
                                async with self.gpu.inference_slot(
                                    effective_req, with_audio=kind in ("audio", "video")
                                ) as device_used:
                                    item_device_used = device_used
                                    item_with_audio = kind in ("audio", "video")
                                    item_res_before = self._residency_snapshot(
                                        device_used, kinds=(kind,), with_audio=item_with_audio
                                    )
                                    build_res = await self._build_non_image_units(
                                        path=file_path,
                                        root_str=root_str,
                                        kind=kind,
                                        raw_bytes=raw_bytes,
                                        use_pool=use_pool,
                                        device_used=device_used,
                                        deepseek_ocr=use_deepseek,
                                        decode_path=(
                                            media_snap.decode_path
                                            if media_snap is not None
                                            else None
                                        ),
                                        prepared_video=prepared_video,
                                    )
                                    item_res_after = self._residency_snapshot(
                                        device_used, kinds=(kind,), with_audio=item_with_audio
                                    )
                                    item_was_cold = self._did_cold_load(
                                        item_res_before, item_res_after
                                    )
                            except Exception as exc:
                                if (
                                    isinstance(exc, ProtocolError)
                                    and exc.code == "gpu_yield_blocked"
                                ):
                                    # A yield lease arrived mid-chunk: hold, then redo the rest of
                                    # the chunk, instead of recording a failure.
                                    lease_arrived = True
                                    break
                                err_msg = str(exc)
                                errors[path_str] = err_msg
                                if kind == "video":
                                    video_prefetch.pop(path_str, None)
                                _advance_paths((path_str,), update_rate=False)
                                req.note_activity(self.clock())
                                if _is_transient_device_error(exc):
                                    # VRAM is transient, not a property of the file: retry next run.
                                    continue
                                self.store.record_file_failure(
                                    path=path_str,
                                    root_path=root_str,
                                    size=size,
                                    mtime_ns=mtime_ns,
                                    layout_space_id=layout_id,
                                    error=err_msg,
                                    pipeline_sig=self._pipeline_sig(kind),
                                )
                                continue

                            if kind == "video":
                                video_prefetch.pop(path_str, None)

                            if media_snap is not None and not media_snap.still_unchanged():
                                # Modified in place during audio decode; skip without poisoning DB.
                                _advance_paths((path_str,), update_rate=False)
                                req.note_activity(self.clock())
                                continue

                            wrote = self._commit_indexed_file(
                                path=file_path,
                                root_path=root_str,
                                raw_bytes=raw_bytes,
                                digest=digest,
                                size=size,
                                mtime_ns=mtime_ns,
                                kind=kind,
                                layout_id=layout_id,
                                vec=build_res.vector,
                                units=build_res.units,
                                root_fd=root_fds[root_str],
                                relative_path=rel_path,
                                deepseek_ocr=use_deepseek,
                                decode_fallback=build_res.decode_fallback,
                                file_stat_sig=file_stat_sig,
                            )
                            if build_res.decode_fallback:
                                _advance_paths((path_str,), update_rate=False)
                                req.note_activity(self.clock())
                            else:
                                _advance_paths(
                                    (path_str,),
                                    device_used=item_device_used,
                                    skip_rate_sample=item_was_cold,
                                )
                            if wrote:
                                indexed += 1
                                self._state.processed_in_run += 1
                        finally:
                            if media_snap is not None:
                                media_snap.close()

                if paused_mid_run:
                    break
                if lease_arrived:
                    req.note_activity(self.clock())
                    continue

                cursor += len(window)
                steps_done += 1

            # A chunk a lease held up may have ended some of its files already.
            remaining = len(req.left)
            # The reply comes first, as in ``_queue``: should it fail, the request ends failed
            # instead of waiting in the queue.
            reply = {
                "state": "paused" if paused_mid_run else "idle",
                **self._layout_meta(use_pool),
                "indexed": indexed,
                "skipped": skipped,
                "pruned": pruned,
                "failed": len(errors),
                "failed_files": self.store.count_failed_files(layout_id),
                "remaining": remaining,
                "errors": errors,
            }
            if paused_mid_run and remaining > 0:
                req.job = replace(
                    job, steps=None if max_steps is None else max(1, max_steps - steps_done)
                )
                self._enqueue_paused_job(req)
            return reply
        except asyncio.CancelledError:
            error = "cancelled"
            raise
        except BaseException as exc:
            error = str(exc) or type(exc).__name__
            raise
        finally:
            if video_prefetch:
                await _drain_background_futures(list(video_prefetch.values()))
                video_prefetch.clear()
            req.finalize_rates(on_rate_sample=self._record_rate_sample)
            self._persist_dirty_rates(force=True)
            # Its turn ends here unless it waits in the queue, which keeps its place in line.
            if req.state != "paused":
                self._end(req, error)
            # Its counters stay; what it had left is walked again should it resume.
            req.left = {}
            self._pass_turn()
            if not self._in_state("waiting", "running"):
                self.gpu.schedule_idle_unload(delay_s=self.gpu.post_index_unload_s)
            for fd in root_fds.values():
                os.close(fd)
            if executing is not None:
                self._executing.discard(executing)

    async def _prune_stale(
        self,
        root_str: str,
        live: set[str],
        before: float,
        still_missing: Callable[[list[str]], list[str] | None],
    ) -> int:
        """Forget the files indexed and failures recorded under ``root_str`` that the walk did
        not find, that ``still_missing`` finds missing still, and that were last written before
        ``before``. They are read a page at a time, between which searches answer, and each
        page's are looked up again off the loop: the folder may have changed since its walk.
        Once ``still_missing`` answers ``None``, the folder walked is no longer at ``root_str``,
        and nothing more is forgotten. Returns the files forgotten."""
        pruned = 0
        for table in ("files", "file_failures"):
            after = 0
            while page := self.store.paths_page(table, root_str, after, _PRUNE_BATCH):
                after = page[-1][0]
                missed = [path for _, path in page if path not in live]
                if missed:
                    gone = await _run_in_thread_shielded(still_missing, missed)
                    if gone is None:
                        logger.info("Not pruning %s: it names another folder than walked", root_str)
                        return pruned
                    forgotten = self.store.prune_older(table, root_str, gone, before)
                    pruned += forgotten if table == "files" else 0
                await asyncio.sleep(0)
        return pruned

    async def _probe_alpha_candidates(
        self,
        candidates: Sequence[_PendingItem],
        *,
        root_fds: dict[str, int],
        layout_id: str,
        pending: list[_PendingItem],
        seen_pending: set[str],
    ) -> tuple[int, int | None]:
        """Probe legacy images in chunks, clearing opaque marks and queueing transparent rows.

        Returns ``(skipped_delta, paused_remaining)`` where ``paused_remaining`` is ``None`` when
        all candidates were processed, or the remaining file count when paused mid-probe.
        """
        probe_pool = _get_index_io_pool()
        skipped_delta = 0
        alpha_checked = 0
        alpha_refreshed = 0
        for offset in range(0, len(candidates), _ALPHA_PROBE_CHUNK_SIZE):
            if self._control_barrier is not None:
                await self._control_barrier()
            if not self._pause_event.is_set():
                if alpha_checked > 0:
                    logger.info(
                        "Transparency check paused for %s after %d checked (%d queued)",
                        layout_id,
                        alpha_checked,
                        alpha_refreshed,
                    )
                return skipped_delta, len(pending) + (len(candidates) - offset)
            chunk = candidates[offset : offset + _ALPHA_PROBE_CHUNK_SIZE]
            futures = [
                probe_pool.submit(
                    _probe_image_transparency,
                    item[1],
                    root_fds[item[0]],
                    item[2],
                    item[4],
                    item[5],
                )
                for item in chunk
            ]
            outcomes: list[Literal["opaque", "refresh", "skip"]] = []
            try:
                for fut in futures:
                    outcomes.append(await _wait_future_shielded(fut))
            finally:
                await _drain_background_futures(futures)
            verified_opaque: list[tuple[str, int, int]] = []
            for item, outcome in zip(chunk, outcomes, strict=True):
                item_path_str = str(item[1])
                if outcome == "refresh":
                    alpha_checked += 1
                    if item_path_str not in seen_pending:
                        seen_pending.add(item_path_str)
                        pending.append(item)
                        alpha_refreshed += 1
                elif outcome == "opaque":
                    alpha_checked += 1
                    verified_opaque.append((item_path_str, item[4], item[5]))
                    skipped_delta += 1
                else:
                    skipped_delta += 1
            if verified_opaque:
                self.store.clear_alpha_unchecked(layout_id, verified_opaque)
        if alpha_checked > 0:
            logger.info(
                "Checked %d legacy images for transparency in %s (%d queued for refresh)",
                alpha_checked,
                layout_id,
                alpha_refreshed,
            )
        return skipped_delta, None

    async def _chunk_device(self, device: DeviceRequest) -> DeviceRequest | None:
        """The device the next chunk runs on, or ``None`` once indexing is paused. While a GPU
        yield lease is active, ``auto`` runs on the CPU and a ``gpu`` run holds in place,
        checking again about once a second, until the lease ends or indexing is paused. A
        GPU-only backend holds under ``auto`` too, since it cannot run on the CPU."""
        while self._pause_event.is_set():
            if device == "cpu" or not await self.gpu.has_active_yield_block():
                return device
            if device == "auto" and self.gpu.supports_cpu:
                return "cpu"
            await asyncio.sleep(_LEASE_RECHECK_S)
        return None

    def _pipeline_sig(self, kind: str) -> str:
        """Freshness signature beyond size and mtime: the audio pipeline for audio and video.

        A PDF read without a PDF backend is indexed by filename only, so installing one
        changes its signature and re-extracts its pages.
        """
        if kind in ("audio", "video"):
            return audio_pipeline_signature(self.audio_options)
        if kind == "pdf" and not pdf_backend_available():
            return "pdf:no-backend"
        return ""

    def _build_indexed_file_write(
        self,
        *,
        path: Path,
        root_path: str,
        raw_bytes: bytes,
        digest: str,
        size: int,
        mtime_ns: int,
        layout_id: str,
        vec: np.ndarray,
        kind: str = "image",
        units: Sequence[UnitRecord] = (),
        root_fd: int | None = None,
        relative_path: Path | None = None,
        extraction_key: str | None = None,
        deepseek_ocr: bool = False,
        decode_fallback: bool = False,
        file_stat_sig: tuple[int, int, int, int, int] | None = None,
    ) -> IndexedFileWrite:
        """Build an :class:`IndexedFileWrite` with commit-time snapshot validation."""
        width: int | None = None
        height: int | None = None
        if kind == "image":
            with suppress(Exception):
                width, height = image_size(raw_bytes)

        def _validate_snapshot() -> bool:
            if root_fd is not None:
                if not _same_directory(Path(root_path), root_fd):
                    return False
                if file_stat_sig is not None and size > _REHASH_VALIDATE_MAX_BYTES:
                    try:
                        live_fd = open_regular_file_fd(
                            path,
                            root_fd=root_fd,
                            relative_path=relative_path,
                        )
                    except OSError:
                        return False
                    try:
                        cur_st = os.fstat(live_fd)
                    except OSError:
                        return False
                    finally:
                        os.close(live_fd)
                    return (
                        cur_st.st_dev,
                        cur_st.st_ino,
                        cur_st.st_size,
                        cur_st.st_mtime_ns,
                        cur_st.st_ctime_ns,
                    ) == file_stat_sig
                try:
                    cur_digest, cur_size, cur_mtime_ns = hash_regular_file_sha256(
                        path,
                        root_fd=root_fd,
                        relative_path=relative_path,
                    )
                except OSError:
                    return False
            else:
                try:
                    parent_fd = open_directory_fd(path.parent)
                except OSError:
                    return False
                try:
                    if file_stat_sig is not None and size > _REHASH_VALIDATE_MAX_BYTES:
                        live_fd = open_regular_file_fd(
                            path,
                            root_fd=parent_fd,
                            relative_path=Path(path.name),
                        )
                        try:
                            cur_st = os.fstat(live_fd)
                        finally:
                            os.close(live_fd)
                        return (
                            cur_st.st_dev,
                            cur_st.st_ino,
                            cur_st.st_size,
                            cur_st.st_mtime_ns,
                            cur_st.st_ctime_ns,
                        ) == file_stat_sig
                    cur_digest, cur_size, cur_mtime_ns = hash_regular_file_sha256(
                        path,
                        root_fd=parent_fd,
                        relative_path=Path(path.name),
                    )
                except OSError:
                    return False
                finally:
                    os.close(parent_fd)
            return cur_size == size and cur_mtime_ns == mtime_ns and cur_digest == digest

        eff_ext_key = (
            extraction_key
            if extraction_key is not None
            else self._extraction_key(kind, path, file_size=size, deepseek_ocr=deepseek_ocr)
        )
        return IndexedFileWrite(
            path=str(path),
            root_path=root_path,
            size=size,
            mtime_ns=mtime_ns,
            digest=digest,
            kind=kind,
            width=width,
            height=height,
            layout_space_id=layout_id,
            vector=vec,
            units=units,
            model_id=self.backend.model_id,
            representation=self.backend.representation,
            validate_before_write=_validate_snapshot,
            pipeline_sig=self._pipeline_sig(kind),
            extraction_key=eff_ext_key,
            decode_fallback=decode_fallback,
        )

    def _commit_indexed_file(
        self,
        *,
        path: Path,
        root_path: str,
        raw_bytes: bytes,
        digest: str,
        size: int,
        mtime_ns: int,
        layout_id: str,
        vec: np.ndarray,
        kind: str = "image",
        units: Sequence[UnitRecord] = (),
        root_fd: int | None = None,
        relative_path: Path | None = None,
        extraction_key: str | None = None,
        deepseek_ocr: bool = False,
        decode_fallback: bool = False,
        file_stat_sig: tuple[int, int, int, int, int] | None = None,
    ) -> bool:
        """Revalidate live root ownership and file snapshot inside SQLite's write lock.

        Shared by ``index_folders`` and ``embed_images(persist=True)`` so an older encode
        cannot overwrite metadata or evict a newer layout vector, even across multiple
        database connections or when a replacement preserves size and mtime.
        """
        write = self._build_indexed_file_write(
            path=path,
            root_path=root_path,
            raw_bytes=raw_bytes,
            digest=digest,
            size=size,
            mtime_ns=mtime_ns,
            layout_id=layout_id,
            vec=vec,
            kind=kind,
            units=units,
            root_fd=root_fd,
            relative_path=relative_path,
            extraction_key=extraction_key,
            deepseek_ocr=deepseek_ocr,
            decode_fallback=decode_fallback,
            file_stat_sig=file_stat_sig,
        )
        return self.store.upsert_indexed_file(
            path=write.path,
            root_path=write.root_path,
            size=write.size,
            mtime_ns=write.mtime_ns,
            digest=write.digest,
            kind=write.kind,
            width=write.width,
            height=write.height,
            layout_space_id=write.layout_space_id,
            vector=write.vector,
            units=write.units,
            model_id=write.model_id,
            representation=write.representation,
            validate_before_write=write.validate_before_write,
            pipeline_sig=write.pipeline_sig,
            extraction_key=write.extraction_key,
            decode_fallback=write.decode_fallback,
        )

    def _persist_one_file(
        self,
        *,
        path: Path,
        raw_bytes: bytes,
        digest: str,
        size: int,
        mtime_ns: int,
        layout_id: str,
        vec: np.ndarray,
    ) -> bool:
        root_path = self.store.resolve_root_for_path(path)
        return self._commit_indexed_file(
            path=path,
            root_path=root_path,
            raw_bytes=raw_bytes,
            digest=digest,
            size=size,
            mtime_ns=mtime_ns,
            layout_id=layout_id,
            vec=vec,
        )

    async def embed_images(
        self,
        paths: Sequence[str],
        *,
        pool: PoolMode | None = None,
        persist: bool = False,
        device: DeviceRequest = "auto",
    ) -> dict[str, Any]:
        """Embed ad-hoc image paths without polluting permanent roots when persist=False."""
        self.gpu.validate_device_capability(device)
        use_pool = pool or self.default_pool
        layout_id = self.backend.layout_space_id(use_pool)
        hits, misses, errors_out = await _run_in_thread_shielded(
            _read_with_ephemeral_vectors, self.store.read_view, paths, layout_id
        )
        vectors_out: dict[str, list[float]] = {}

        for raw, (path, raw_bytes, digest, size, mtime_ns, vec) in hits.items():
            vectors_out[raw] = vec.astype(float).tolist()
            if persist:
                self._persist_one_file(
                    path=path,
                    raw_bytes=raw_bytes,
                    digest=digest,
                    size=size,
                    mtime_ns=mtime_ns,
                    layout_id=layout_id,
                    vec=vec,
                )

        device_used: DeviceUsed = "cpu"
        if misses:
            async with self.gpu.inference_slot(device) as chosen:
                device_used = chosen
                encoded, encode_errors = await _run_in_thread_shielded(
                    self.backend.encode_image_bytes,
                    [(raw, raw_bytes) for raw, _, raw_bytes, _, _, _ in misses],
                    pool=use_pool,
                    device=chosen,
                )
            for raw, path, raw_bytes, digest, size, mtime_ns in misses:
                if raw in encode_errors:
                    errors_out[raw] = encode_errors[raw]
                    continue
                encoded_vec = encoded.get(raw)
                if encoded_vec is None:
                    errors_out[raw] = "Backend returned no vector"
                    continue
                vectors_out[raw] = encoded_vec.astype(float).tolist()
                self.store.put_ephemeral_vector(
                    digest=digest, layout_space_id=layout_id, vector=encoded_vec
                )
                if persist:
                    self._persist_one_file(
                        path=path,
                        raw_bytes=raw_bytes,
                        digest=digest,
                        size=size,
                        mtime_ns=mtime_ns,
                        layout_id=layout_id,
                        vec=encoded_vec,
                    )

        return {
            **self._layout_meta(use_pool),
            "device_used": device_used,
            "vectors": vectors_out,
            "errors": errors_out,
        }

    def _instruction_kwargs(self, instruction: str | None) -> dict[str, Any]:
        if instruction is not None:
            try:
                inspect.signature(self.backend.encode_texts).bind(
                    [], pool=self.default_pool, device="cpu", instruction=instruction
                )
            except (ValueError, TypeError):
                return {}
            return {"instruction": instruction}
        return {}

    def _encode_documents(
        self, texts: Sequence[str], *, pool: PoolMode, device: DeviceUsed
    ) -> np.ndarray:
        # Preserve stored vectors when the default query prompt changes.
        prompt = getattr(backend_module, "DOCUMENT_TEXT_INSTRUCTION", "Represent the user's input.")
        return self.backend.encode_texts(
            texts, pool=pool, device=device, **self._instruction_kwargs(prompt)
        )

    def _score_queries(
        self,
        vectors: dict[str, np.ndarray],
        queries: Sequence[str],
        *,
        pool: PoolMode,
        device: DeviceUsed,
        instruction: str | None,
    ) -> tuple[str, dict[str, list[float]]]:
        kwargs = self._instruction_kwargs(instruction)
        if not kwargs:
            return self.backend.score_texts_against_vectors(
                vectors, queries, pool=pool, device=device
            )
        texts = self.backend.encode_texts(queries, pool=pool, device=device, **kwargs)
        return "cosine", {
            key: [round(float(v), 6) for v in np.clip((texts @ x + 1) * 0.5, 0, 1)]
            for key, x in vectors.items()
        }

    def _maxsim_text_axes(self) -> bool:
        """Whether text axes score files by gated MaxSim over their stored multi-vectors."""
        return bool(getattr(self.backend, "maxsim_text_axes", False))

    def _encode_gated_queries(
        self, texts: Sequence[str], targets: Sequence[str], device: DeviceUsed
    ) -> list[_GatedQuery]:
        """Gate-weighted query tokens per text and target.

        The tokens are normalized here as the stage-3 index normalizes them before
        ``gated_noise_floor_maxsim``, so scores match ``search``'s bit for bit.
        """
        out: list[_GatedQuery] = []
        for text in texts:
            query: _GatedQuery = {}
            for target in targets:
                enc = self.backend.encode_query_with_weights(  # type: ignore[attr-defined]
                    text, target=target, device=device
                )
                tokens = l2_normalize_rows(np.atleast_2d(np.asarray(enc.vectors, np.float32)))
                query[target] = (tokens, np.asarray(enc.weights, dtype=np.float32))
            out.append(query)
        return out

    async def _maxsim_axis_reply(
        self,
        units_by_path: dict[str, list[tuple[str, MultiVectorRecord]]],
        errors: dict[str, str],
        texts: Sequence[str],
        *,
        pool: PoolMode,
        device: DeviceRequest,
        encoded_on: DeviceUsed = "cpu",
    ) -> dict[str, Any]:
        """Score text axes by gated MaxSim, listing unscorable paths under ``errors``.

        ``encoded_on`` is where the files were encoded, if any were; the reply's
        ``device_used`` is the GPU if they or the prompts were encoded there."""
        errors = errors | {
            path: "No multi-vector record in this layout space"
            for path, units in units_by_path.items()
            if not units
        }
        scorable = {path: units for path, units in units_by_path.items() if units}
        targets = ["general"]
        if any(_VISUAL_VIDEO_UNIT.search(uid) for units in scorable.values() for uid, _ in units):
            targets.append("video")
        queries: list[_GatedQuery] = []
        device_used: DeviceUsed = "cpu"
        if texts and scorable:
            async with self.gpu.inference_slot(device) as chosen:
                device_used = chosen
                queries = await _run_in_thread_shielded(
                    self._encode_gated_queries, texts, targets, chosen
                )
        scores, score_errors = await _run_in_thread_shielded(_gated_axis_scores, queries, scorable)
        return {
            **self._layout_meta(pool),
            "scoring_mode": "maxsim",
            "device_used": "gpu" if "gpu" in (device_used, encoded_on) else "cpu",
            "scores": scores,
            "errors": errors | score_errors,
        }

    async def _ad_hoc_image_records(
        self, reasons: dict[str, str], pool: PoolMode, device: DeviceRequest
    ) -> tuple[dict[str, _UnitRecords], dict[str, str], DeviceUsed]:
        """The multi-vector units of ad-hoc images for a text axis, with errors for the rest.

        ``reasons`` maps each path with no current indexed record to why it has none. Its
        image's units come from the content-addressed v2 variant cache, or are encoded and
        stored there, as ``search_paths`` with ``persist`` does, so the next call reads them.
        Other kinds are not encoded: a video could take minutes."""
        records: dict[str, _UnitRecords] = {}
        errors: dict[str, str] = {}
        device_used: DeviceUsed = "cpu"
        if not reasons:
            return records, errors, device_used
        async with self._ad_hoc_axis_lock:
            checks = await _run_in_thread_shielded(
                _inspect_and_hash_paths, list(reasons), modalities_filter=frozenset({"image"})
            )
            images: list[tuple[int, _PathCheck]] = []
            for idx, chk in enumerate(checks):
                if chk.status == "ok":
                    images.append((idx, chk))
                elif chk.status == "filtered":
                    errors[chk.raw] = (
                        f"{reasons[chk.raw]}, and only images are encoded ad hoc, "
                        "so it has no multi-vector record"
                    )
                else:
                    errors[chk.raw] = chk.error or chk.status
            encoded, failures, device_used = await self._encode_path_checks(
                images,
                specs=self.embedding_space_specs(pool),
                use_pool=pool,
                device=device,
                persist=True,
                need_units=True,
            )
        for idx, chk in images:
            result = encoded.get(idx)
            if idx in failures:
                errors[chk.raw] = failures[idx][1]
            elif result is None or result.units is None:
                errors[chk.raw] = "Backend returned no record"
            else:
                records[chk.raw] = [
                    (unit.unit_id, rec)
                    for unit in result.units
                    if (rec := _unit_multi_vector(unit)) is not None
                ]
        return records, errors, device_used

    def list_spaces(self, roots: Sequence[str] | None = None) -> dict[str, Any]:
        """List stored spaces, dimensions, file counts and text support."""
        active = self.backend.layout_space_id(self.default_pool)
        spaces = []
        for sid, dim, count in self.store.list_layout_spaces(roots):
            name = re.sub("[-_]", "", sid.casefold())
            supports = not any(
                marker in name for marker in ("dinov2", "dinov3", "wdeva02", "wdtagger")
            )
            if sid == active:
                supports = getattr(self.backend, "supports_text", supports)
            spaces.append({"space_id": sid, "dim": dim, "count": count, "supports_text": supports})
        return {"spaces": spaces}

    def _layout_weights(self, weights: dict[str, float] | None) -> dict[str, float]:
        return (
            validate_weights(weights)
            if weights is not None
            else {self.backend.layout_space_id(self.default_pool): 1.0}
        )

    def _catalog(
        self, paths: Sequence[str] | None, roots: Sequence[str] | None, weights: dict[str, float]
    ) -> tuple[dict[str, float], np.ndarray, list[str]]:
        rows = self.store.load_vectors(layout_space_id=list(weights), paths=paths, roots=roots)
        _, vectors = mix_space_vectors(_components(rows), weights)
        if not vectors:
            raise ProtocolError("invalid_request", "No common indexed paths for these spaces")
        stamps = dict.fromkeys(vectors, 0.0)
        kind_by_path: dict[str, str] = {}
        for row in rows:
            if row.path in stamps:
                stamps[row.path] = max(stamps[row.path], row.updated_at)
                kind_by_path.setdefault(row.path, row.kind)
        kinds = [kind_by_path.get(path, "other") for path in stamps]
        return stamps, np.stack(list(vectors.values())), kinds

    async def project_manifold(
        self,
        *,
        paths: Sequence[str] | None = None,
        roots: Sequence[str] | None = None,
        space_weights: dict[str, float] | None = None,
        method: str = "tsne_3d",
        params: dict[str, Any] | None = None,
        device: DeviceRequest = "auto",
        force_refit: bool = False,
        align_modalities: bool = True,
    ) -> dict[str, Any]:
        """Fit or reuse a 2D or 3D layout for the selected catalog."""
        options = projection_params(method, params)
        async with self._layout_lock:
            self._admit()
            generation = self.store.vector_generation()
            weights = self._layout_weights(space_weights)
            weights_json = json.dumps(weights, sort_keys=True)
            base = {"method": method, "space_weights": weights}

            def identity(stamps: dict[str, float], aligned: bool) -> tuple[str, str]:
                # Include full weights, since display IDs round them to four places.
                key_parts: list[Any] = [method, weights, options, list(stamps), device]
                if aligned:
                    key_parts.append("align_modalities:v2")
                key = json.dumps(key_parts, sort_keys=True)
                return hashlib.sha256(key.encode()).hexdigest(), hashlib.sha256(
                    json.dumps(stamps, sort_keys=True).encode()
                ).hexdigest()

            if not force_refit:
                stamps, stamp_kinds = self.store.layout_stamps_with_kinds(
                    list(weights), paths, roots
                )
                effective_align = align_modalities and len(set(stamp_kinds)) > 1
                cached = self.store.get_layout(*identity(stamps, effective_align))
                if cached is not None:
                    coords, scale, seconds, source = cached
                    return {
                        **base,
                        "paths": list(stamps),
                        "coords": coords.tolist(),
                        "device_used": source,
                        "scale_p98": scale,
                        "fit_seconds": seconds,
                        "cache_hit": True,
                    }
            # Derive the stored identity from the same snapshot as the fitted vectors.
            stamps, x, kinds = self._catalog(paths, roots, weights)
            effective_align = align_modalities and len(set(kinds)) > 1
            names = list(stamps)
            key, digest = identity(stamps, effective_align)
            request: DeviceRequest = "cpu"
            if (
                method in ("tsne_3d", "tsne_2d")
                and 3 <= len(x) <= MAX_DENSE_GPU
                and self.gpu.supports_gpu
            ):
                request = device

            def _fit_sync(chosen_device: DeviceUsed) -> tuple[np.ndarray, float, DeviceUsed]:
                mat = align_modality_vectors(x, kinds) if effective_align else x
                return project_manifold(
                    mat,
                    method,
                    options,
                    chosen_device,
                    device_index=getattr(self.backend, "_device_index", 0),
                )

            async with self.gpu.inference_slot(request, embedding=False) as chosen:
                start = time.perf_counter()
                coords, scale, used = await _run_in_thread_shielded(_fit_sync, chosen)
                seconds = time.perf_counter() - start
            self.store.put_layout(
                key,
                method=method,
                weights_json=weights_json,
                params_json=json.dumps({**options, "device_used": used}, sort_keys=True),
                digest=digest,
                paths=names,
                coords=coords,
                scale=scale,
                seconds=seconds,
                generation=generation,
            )
            return {
                **base,
                "paths": names,
                "coords": coords.tolist(),
                "device_used": used,
                "scale_p98": scale,
                "fit_seconds": seconds,
                "cache_hit": False,
            }

    async def exemplar_axis(
        self,
        positive_paths: Sequence[str],
        negative_paths: Sequence[str],
        *,
        paths: Sequence[str] | None = None,
        roots: Sequence[str] | None = None,
        space_weights: dict[str, float] | None = None,
        solver: str = "ridge",
        ridge_lambda: float = 0.08,
        align_modalities: bool = False,
    ) -> dict[str, Any]:
        """Score a catalog along the direction defined by two sets of examples."""
        self._admit()
        weights = self._layout_weights(space_weights)
        stamps, x, kinds = self._catalog(paths, roots, weights)
        names = list(stamps)
        indices = {p: i for i, p in enumerate(names)}
        try:
            pos = [indices[p] for p in positive_paths]
            neg = [indices[p] for p in negative_paths]
        except KeyError as exc:
            raise ProtocolError("invalid_request", "Exemplar outside the selected catalog") from exc

        def _solve_sync() -> tuple[np.ndarray, np.ndarray, float, float]:
            mat = align_modality_vectors(x, kinds) if align_modalities else x
            return compute_exemplar_axis(mat, pos, neg, solver, ridge_lambda)

        scores, direction, mean, scale = await _run_in_thread_shielded(_solve_sync)
        return {
            "solver": solver,
            "space_weights": weights,
            "paths": names,
            "scores": scores.tolist(),
            "direction": direction.tolist(),
            "mean_projection": mean,
            "scale_p98": scale,
        }

    def _selected_vectors(
        self,
        pool: PoolMode,
        roots: Sequence[str] | None,
        since: float | None,
        layout_space_id: str | None,
        space_weights: dict[str, float] | None,
    ) -> tuple[dict[str, Any], list[VectorRow]]:
        # Read before the rows so a concurrent eviction cannot give stale vectors the
        # new generation. The client's next incremental read can detect the eviction.
        generation = self.store.vector_generation()
        active = self.backend.layout_space_id(pool)
        if space_weights is None:
            sid = layout_space_id or active
            rows = self.store.load_vectors(layout_space_id=sid, roots=roots, since_updated_at=since)
            if sid == active:
                return {**self._layout_meta(pool), "generation": generation}, rows
            model_id = self.store.layout_space_model_id(sid)
        else:
            # A mix of spaces has no single model, so it reports none.
            model_id = None
            weights = validate_weights(space_weights)
            components = self.store.load_vectors(layout_space_id=list(weights), roots=roots)
            sid, mixed = mix_space_vectors(_components(components), weights)
            latest: dict[str, VectorRow] = {}
            for row in components:
                if row.path not in latest or row.updated_at > latest[row.path].updated_at:
                    latest[row.path] = row
            rows = [
                replace(latest[path], layout_space_id=sid, vector=vec)
                for path, vec in mixed.items()
                if since is None or latest[path].updated_at > since
            ]
        if rows:
            dim = int(rows[0].vector.size)
        else:
            dims = {s: d for s, d, _ in self.store.list_layout_spaces()}
            selected = list(space_weights or {sid: 1.0})
            dim = sum(dims[s] for s in selected) if all(s in dims for s in selected) else 0
        return {
            "layout_space_id": sid,
            "model_id": model_id,
            "dim": dim,
            "generation": generation,
        }, rows

    async def embed_text(
        self,
        texts: Sequence[str],
        *,
        pool: PoolMode | None = None,
        device: DeviceRequest = "auto",
        instruction: str | None = None,
    ) -> dict[str, Any]:
        """Embed text queries into the layout vector space."""
        use_pool = pool or self.default_pool
        async with self.gpu.inference_slot(device) as chosen:
            mat = await _run_in_thread_shielded(
                self.backend.encode_texts,
                texts,
                pool=use_pool,
                device=chosen,
                **self._instruction_kwargs(instruction),
            )
        return {
            **self._layout_meta(use_pool),
            "device_used": chosen,
            "vectors": [row.astype(float).tolist() for row in mat],
        }

    def vectors(
        self,
        *,
        roots: Sequence[str] | None = None,
        pool: PoolMode | None = None,
        since: float | None = None,
        layout_space_id: str | None = None,
        space_weights: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Return permanently indexed layout vectors for ``roots`` (optionally incremental)."""
        use_pool = pool or self.default_pool
        meta, rows = self._selected_vectors(use_pool, roots, since, layout_space_id, space_weights)
        cursor = max((row.updated_at for row in rows), default=since or 0.0)
        return {
            **meta,
            "cursor": cursor,
            "vectors": {row.path: row.vector.astype(float).tolist() for row in rows},
        }

    async def score_texts(
        self,
        *,
        roots: Sequence[str],
        texts: Sequence[str],
        pool: PoolMode | None = None,
        device: DeviceRequest = "auto",
    ) -> dict[str, Any]:
        """Score permanently indexed files under ``roots`` against text queries.

        A backend with ``maxsim_text_axes`` scores each file by gated MaxSim over its
        multi-vector units; files without one go under ``errors``.
        """
        use_pool = pool or self.default_pool
        layout_id = self.backend.layout_space_id(use_pool)
        if self._maxsim_text_axes():
            units_by_path = await _run_in_thread_shielded(
                _read_index_records, self.store.read_view, layout_id, roots
            )
            return await self._maxsim_axis_reply(
                units_by_path, {}, texts, pool=use_pool, device=device
            )
        vec_map = await _run_in_thread_shielded(
            _read_index_vectors, self.store.read_view, layout_id, roots
        )
        async with self.gpu.inference_slot(device) as chosen:
            mode, scores = await _run_in_thread_shielded(
                self.backend.score_texts_against_vectors,
                vec_map,
                texts,
                pool=use_pool,
                device=chosen,
            )
        return {
            **self._layout_meta(use_pool),
            "scoring_mode": mode,
            "device_used": chosen,
            "scores": scores,
            "errors": {},
        }

    async def score_texts_paths(
        self,
        *,
        paths: Sequence[str],
        texts: Sequence[str],
        pool: PoolMode | None = None,
        device: DeviceRequest = "auto",
    ) -> dict[str, Any]:
        """Score ad-hoc image paths against text queries under one inference slot.

        A backend with ``maxsim_text_axes`` scores each path by gated MaxSim over its
        multi-vector units: an indexed path's stored ones while the file matches its index
        row, as ``score_texts`` scores it. Any other image is encoded once and cached by
        content (#91); any other file goes under ``errors``.
        """
        use_pool = pool or self.default_pool
        layout_id = self.backend.layout_space_id(use_pool)
        if self._maxsim_text_axes():
            found_by_path = await _run_in_thread_shielded(
                _read_indexed_records, self.store.read_view, paths, layout_id
            )
            unindexed = {
                raw: found.reason
                for raw, found in found_by_path.items()
                if isinstance(found, _Unindexed)
            }
            ad_hoc, errors, encoded_on = await self._ad_hoc_image_records(
                unindexed, use_pool, device
            )
            units_by_path: dict[str, _UnitRecords] = {}
            for raw, found in found_by_path.items():
                if isinstance(found, str):
                    errors[raw] = found
                elif isinstance(found, list):
                    units_by_path[raw] = found
                elif raw in ad_hoc:
                    units_by_path[raw] = ad_hoc[raw]
            return await self._maxsim_axis_reply(
                units_by_path, errors, texts, pool=use_pool, device=device, encoded_on=encoded_on
            )
        hits, misses, errors_out = await _run_in_thread_shielded(
            _read_with_ephemeral_vectors, self.store.read_view, paths, layout_id
        )
        vec_map: dict[str, np.ndarray] = {raw: item[5] for raw, item in hits.items()}

        async with self.gpu.inference_slot(device) as chosen:
            if misses:
                encoded, encode_errors = await _run_in_thread_shielded(
                    self.backend.encode_image_bytes,
                    [(raw, raw_bytes) for raw, _, raw_bytes, _, _, _ in misses],
                    pool=use_pool,
                    device=chosen,
                )
                for raw, _path, _raw_bytes, digest, _size, _mtime_ns in misses:
                    if raw in encode_errors:
                        errors_out[raw] = encode_errors[raw]
                        continue
                    encoded_vec = encoded.get(raw)
                    if encoded_vec is None:
                        errors_out[raw] = "Backend returned no vector"
                        continue
                    vec_map[raw] = encoded_vec
                    self.store.put_ephemeral_vector(
                        digest=digest, layout_space_id=layout_id, vector=encoded_vec
                    )

            mode, scores = await _run_in_thread_shielded(
                self.backend.score_texts_against_vectors,
                vec_map,
                texts,
                pool=use_pool,
                device=chosen,
            )

        return {
            **self._layout_meta(use_pool),
            "scoring_mode": mode,
            "device_used": chosen,
            "scores": scores,
            "errors": errors_out,
        }

    async def search(
        self,
        *,
        query: str,
        kinds: Sequence[str] | None = None,
        roots: Sequence[str] | None = None,
        limit: int = 50,
        pool: PoolMode | None = None,
        device: DeviceRequest = "auto",
        mode: SearchMode = "hybrid",
    ) -> dict[str, Any]:
        """Hybrid FTS5 + multi/single-vector search with normalized [0, 1] scores and locations."""
        use_pool = pool or self.default_pool
        layout_id = self.backend.layout_space_id(use_pool)
        max_hits = max(1, min(int(limit), 1000))

        fts_hits = (
            []
            if mode == "semantic"
            else self.store.fts_search_units(query, roots=roots, kinds=kinds, limit=max_hits * 2)
        )
        if mode == "fts":
            ranked_fts = [
                SearchHit(
                    path=h.path,
                    kind=h.kind,
                    score=h.score,
                    page=h.page,
                    box=h.box,
                    time_range=h.time_range,
                    snippet=h.snippet,
                )
                for h in fts_hits
            ]
            ranked_fts.sort(key=lambda hit: (-hit.score, hit.path))
            return {"mode": mode, "hits": [hit.to_dict() for hit in ranked_fts[:max_hits]]}

        unit_rows = self.store.load_unit_scoring_rows(
            layout_space_id=layout_id, roots=roots, kinds=kinds
        )
        file_rows = self.store.load_vectors(layout_space_id=layout_id, roots=roots, kinds=kinds)
        unit_by_id = {row.unit_id: row for row in unit_rows}
        file_paths_with_units = {row.path for row in unit_rows}

        sem_unit_scores: dict[str, float] = {}
        sem_file_scores: dict[str, float] = {}

        if (unit_rows or file_rows) and query.strip():
            mv_rows = [row for row in unit_rows if row.multi_vector_blob is not None]
            sv_unit_rows = [
                row for row in unit_rows if row.multi_vector_blob is None and row.vector is not None
            ]
            encode_query_tokens = getattr(self.backend, "encode_query_tokens", None)
            encode_weighted = getattr(self.backend, "encode_query_with_weights", None)
            # Native video segments are scored with the video-target query (OmniEVIE encodes
            # a different query prefix for video candidates); everything else uses the
            # general query.
            is_visual_video = {
                row.unit_id: bool(_VISUAL_VIDEO_UNIT.search(row.unit_id)) for row in mv_rows
            }
            targets = ["general"] + (["video"] if any(is_visual_video.values()) else [])

            async with self.gpu.inference_slot(device) as chosen:
                q_mat = await _run_in_thread_shielded(
                    self.backend.encode_texts,
                    [query],
                    pool=use_pool,
                    device=chosen,
                )
                q_tokens: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
                if mv_rows and callable(encode_weighted):
                    for target in targets:
                        enc = await _run_in_thread_shielded(
                            encode_weighted, query, target=target, device=chosen
                        )
                        q_tokens[target] = (enc.vectors, enc.weights)
                elif mv_rows and callable(encode_query_tokens):
                    q_tokens["general"] = (
                        await _run_in_thread_shielded(encode_query_tokens, query, device=chosen),
                        None,
                    )
            q_vec = q_mat[0]

            if mv_rows:
                mv_dim = mv_rows[0].dim
                indexes: dict[str, ThreeStageMultiVectorIndex] = {}
                for row in mv_rows:
                    assert row.multi_vector_blob is not None
                    if row.dim != mv_dim:
                        continue
                    target = _query_target(row.unit_id, q_tokens)
                    idx = indexes.setdefault(target, ThreeStageMultiVectorIndex(dim=mv_dim))
                    rec = MultiVectorRecord.from_bytes(row.multi_vector_blob, dim=row.dim)
                    idx.add(row.unit_id, rec)
                for target, mv_index in indexes.items():
                    tokens, weights = q_tokens.get(target, (q_vec[:mv_dim][None, :], None))
                    for uid, mv_score in mv_index.search(
                        tokens, top_k=max(max_hits * 4, len(mv_index)), query_weights=weights
                    ):
                        sem_unit_scores[uid] = mv_score

            for row in sv_unit_rows:
                assert row.vector is not None
                cos = float(np.dot(row.vector, q_vec))
                sem_unit_scores[row.unit_id] = max(0.0, min(1.0, (cos + 1.0) * 0.5))

            for frow in file_rows:
                cos = float(np.dot(frow.vector, q_vec))
                sem_file_scores[frow.path] = max(0.0, min(1.0, (cos + 1.0) * 0.5))

        # Each hit with the unit id of a purely semantic unit hit, whose snippet is read only
        # if it is returned (#92).
        ranked: list[tuple[SearchHit, str | None]] = []
        seen_unit_ids: set[str] = set()
        exact_paths: set[str] = set()

        for fts in fts_hits:
            if fts.unit_id is not None:
                seen_unit_ids.add(fts.unit_id)
                sem = sem_unit_scores.get(fts.unit_id, sem_file_scores.get(fts.path, 0.0))
            else:
                sem = sem_file_scores.get(fts.path, 0.0)
                if fts.score >= 0.999:
                    exact_paths.add(fts.path)
            fused = 1.0 if fts.score >= 0.999 else min(0.99, 0.65 * fts.score + 0.35 * sem)
            ranked.append(
                (
                    SearchHit(
                        path=fts.path,
                        kind=fts.kind,
                        score=fused,
                        page=fts.page,
                        box=fts.box,
                        time_range=fts.time_range,
                        snippet=fts.snippet,
                    ),
                    None,
                )
            )

        # Add purely semantic unit hits (not already emitted via FTS5).
        for uid, sem in sem_unit_scores.items():
            if uid in seen_unit_ids:
                continue
            urow = unit_by_id[uid]
            if urow.path in exact_paths:
                continue
            tr = (
                (urow.start_sec, urow.end_sec)
                if urow.start_sec is not None and urow.end_sec is not None
                else None
            )
            ranked.append(
                (
                    SearchHit(
                        path=urow.path,
                        kind=urow.kind,
                        score=0.85 * sem if mode == "hybrid" else sem,
                        page=urow.page,
                        box=urow.box,
                        time_range=tr,
                    ),
                    uid,
                )
            )

        # Legacy file-level vectors without unit rows.
        fts_paths = {h.path for h in fts_hits}
        kind_by_path = {frow.path: frow.kind for frow in file_rows}
        for path, sem in sem_file_scores.items():
            if path in file_paths_with_units or path in fts_paths:
                continue
            ranked.append(
                (
                    SearchHit(
                        path=path,
                        kind=kind_by_path.get(path, "image"),
                        score=0.85 * sem if mode == "hybrid" else sem,
                        snippet=None,
                    ),
                    None,
                )
            )

        ranked.sort(key=lambda item: _hit_order(item[0]))
        top = ranked[:max_hits]
        # The snippet is read after the query is encoded, which may wait behind indexing: a unit
        # deleted meanwhile keeps its hit without a snippet, and one re-extracted shows its
        # new text until the next search.
        texts = self.store.unit_texts([uid for _, uid in top if uid is not None])
        hits = [
            hit if uid is None else replace(hit, snippet=_unit_snippet(texts.get(uid, "")))
            for hit, uid in top
        ]
        return {"mode": mode, "hits": [hit.to_dict() for hit in hits]}

    async def status(self) -> dict[str, Any]:
        """Return combined indexing, GPU lease, and backend status."""
        self._forget_ended()
        folders = self.store.list_folders()
        default_layout = self.backend.layout_space_id(self.default_pool)
        failed_paths = self.store.list_file_failures(default_layout)
        active_auto = (
            [
                req
                for req in self._in_state("waiting", "running")
                if req.job.device == "auto"
                and not req.scanning
                and req.total_files > req.done_files
            ]
            if self.gpu.supports_gpu
            else []
        )
        auto_devices: tuple[DeviceUsed, DeviceUsed] | None = None
        gpu_status: dict[str, Any] | None = None
        if active_auto:
            unfinished = {
                slice_key[0]
                for req in active_auto
                for slice_key, ks in req.by_slice.items()
                if ks.total_files > ks.done_files
            }
            gpu_status, auto_devices = await self.gpu.status_and_auto_devices(
                predict_auto=True,
                need_embed=bool(unfinished - {"audio", "video"}),
                need_audio=bool(unfinished & {"audio", "video"}),
            )
        indexing_out = {
            "state": self._indexing_state(),
            "indexed_files": self.store.count_indexed_files(),
            "indexed_units": self.store.count_indexed_units(),
            "counts_by_kind": self.store.counts_by_kind(),
            "failed_files": len(failed_paths),
            "failed_paths": failed_paths,
            "total_estimated": self._state.total_estimated,
            "roots": [root for root, _ in folders],
            "runs": [
                req.as_run(
                    daemon_bps=ctx[0],
                    daemon_fps=ctx[1],
                    expected_device_by_slice=ctx[2],
                    prior_seconds=ctx[3],
                    cold_load_seconds=ctx[4],
                )
                for req in self._in_state("waiting", "running")
                for ctx in (self._request_eta_context(req, auto_devices=auto_devices),)
            ],
            "queued": [req.roots for req in self._queued],
            "requests": [
                req.as_dict(
                    daemon_bps=ctx[0],
                    daemon_fps=ctx[1],
                    expected_device_by_slice=ctx[2],
                    prior_seconds=ctx[3],
                    cold_load_seconds=ctx[4],
                )
                for req in self._requests.values()
                for ctx in (self._request_eta_context(req, auto_devices=auto_devices),)
            ],
            "instance": self.instance,
        }
        if gpu_status is None:
            gpu_status = await self.gpu.status_dict()
        return {
            "indexing": indexing_out,
            "gpu": gpu_status,
            "backend": {
                "model_id": self.backend.model_id,
                "representation": self.backend.representation,
                "dim": self.backend.dim,
                "default_layout_space_id": default_layout,
            },
        }

    def embedding_space_specs(self, pool: PoolMode | None = None) -> dict[str, EmbeddingSpaceSpec]:
        """Resolve canonical per-modality embedding spaces for protocol v2.

        Backends may optionally expose ``embedding_spaces(pool)`` mapping modality names
        to ``EmbeddingSpaceSpec`` to declare distinct embedding spaces per modality.
        Any modality not overridden shares the backend's default layout space.
        """
        use_pool = pool or self.default_pool
        default_spec = EmbeddingSpaceSpec(
            space_id=self.backend.layout_space_id(use_pool),
            model_id=self.backend.model_id,
            dimension=self.backend.dim,
            dtype="float32",
        )
        specs: dict[str, EmbeddingSpaceSpec] = {mod: default_spec for mod in MODALITIES}
        custom_fn = getattr(self.backend, "embedding_spaces", None)
        if callable(custom_fn):
            overrides = custom_fn(use_pool)
            for mod, raw_spec in overrides.items():
                if mod not in specs:
                    continue
                if isinstance(raw_spec, EmbeddingSpaceSpec):
                    specs[mod] = raw_spec
                elif isinstance(raw_spec, dict):
                    specs[mod] = EmbeddingSpaceSpec(
                        space_id=str(raw_spec["space_id"]),
                        model_id=str(raw_spec["model_id"]),
                        dimension=int(raw_spec["dimension"]),
                        dtype="float32",
                    )
        return specs

    def hello(
        self,
        *,
        client: str | None = None,
        protocol_version: int | None = None,
        pool: PoolMode | None = None,
    ) -> dict[str, Any]:
        """Protocol v2 handshake advertising capabilities and per-modality embedding spaces."""
        _ = (client, protocol_version)
        specs = self.embedding_space_specs(pool)
        embedding_spaces: dict[str, dict[str, Any]] = {}
        for mod in MODALITIES:
            spec = specs[mod]
            shared_with = [
                other
                for other in MODALITIES
                if other != mod and specs[other].space_id == spec.space_id
            ]
            embedding_spaces[mod] = {
                "space_id": spec.space_id,
                "model_id": spec.model_id,
                "dimension": spec.dimension,
                "dtype": spec.dtype,
                "shared_with": shared_with,
            }
        return {
            "protocol_version": PROTOCOL_VERSION_V2,
            "supported_versions": list(SUPPORTED_PROTOCOL_VERSIONS),
            "capabilities": list(V2_CAPABILITIES),
            "embedding_spaces": embedding_spaces,
        }

    def vectors_binary(
        self,
        *,
        roots: Sequence[str] | None = None,
        pool: PoolMode | None = None,
        since: float | None = None,
        layout_space_id: str | None = None,
        space_weights: dict[str, float] | None = None,
    ) -> BinaryResponse:
        """Return permanently indexed layout vectors as v2 binary float32 streams."""
        use_pool = pool or self.default_pool
        meta, rows = self._selected_vectors(use_pool, roots, since, layout_space_id, space_weights)
        cursor = max((row.updated_at for row in rows), default=since or 0.0)
        builder = BinaryStreamBuilder()
        items: list[dict[str, Any]] = []
        for row in rows:
            dim = int(row.vector.shape[0])
            stream_id, vector_offset = builder.add(row.layout_space_id, row.kind, dim, row.vector)
            items.append(
                {
                    "path": row.path,
                    "modality": row.kind,
                    "space_id": row.layout_space_id,
                    "dim": dim,
                    "stream_id": stream_id,
                    "vector_offset": vector_offset,
                }
            )
        streams, descriptors, total_bytes = builder.build()
        return BinaryResponse(
            payload={
                **meta,
                "cursor": cursor,
                "items": items,
                "binary_streams": descriptors,
                "total_binary_bytes": total_bytes,
            },
            streams=streams,
            total_binary_bytes=total_bytes,
            protocol_version=PROTOCOL_VERSION_V2,
        )

    def _encoder_provenance(self, mode: Literal["default", "custom_batch", "custom_single"]) -> str:
        """Stable encoder provenance tag distinguishing default vs custom modality hooks."""
        if mode == "default":
            return "default"
        cls = type(self.backend)
        return f"{mode}:{cls.__module__}.{cls.__qualname__}"

    def _extraction_key(
        self,
        modality: str,
        path: Path,
        *,
        file_size: int | None = None,
        deepseek_ocr: bool = False,
        include_name: bool = False,
        encoder_tag: str = "default",
    ) -> str:
        """Canonical extraction-pipeline key distinguishing extractors and settings."""
        suffix = path.suffix.lower()
        opts = self.document_options
        eff_ds = int(opts.deepseek_ocr_enabled or deepseek_ocr)
        if modality in ("document", "code"):
            if suffix in (".html", ".htm"):
                extractor = "html"
            elif suffix == ".docx":
                extractor = "docx"
            elif suffix == ".odt":
                extractor = "odt"
            elif suffix == ".rtf":
                extractor = "rtf"
            else:
                extractor = "text"
            base = (
                f"{modality}:{extractor}:{suffix}:{opts.max_chunk_chars}:{opts.chunk_overlap_chars}"
            )
        elif modality == "pdf":
            base = (
                f"pdf:{suffix}:{opts.pdf_render_dpi}:{int(opts.enable_ocr)}:"
                f"{opts.ocr_languages}:{int(opts.ocr_fallback_to_installed)}:"
                f"{opts.min_pdf_page_chars}:{eff_ds}:{opts.deepseek_low_char_threshold}:"
                f"{opts.max_chunk_chars}:{opts.chunk_overlap_chars}"
            )
            if pdf_sig := self._pipeline_sig("pdf"):
                # Filename-only vectors must not be reused once a PDF backend is installed.
                base += f":{pdf_sig}"
        elif modality == "image":
            base = (
                f"image:{suffix}:{int(opts.enable_ocr)}:{opts.ocr_languages}:"
                f"{int(opts.ocr_fallback_to_installed)}:{eff_ds}:{opts.deepseek_low_char_threshold}"
            )
        elif modality in ("audio", "video"):
            sig = self._pipeline_sig(modality)
            base = f"{modality}:{suffix}:{sig}:sr={self.audio_options.sample_rate}"
        else:
            base = f"{modality}:{suffix}"
        tagged = f"{base}|enc={encoder_tag}"
        if include_name or (file_size == 0 and modality in ("document", "code", "pdf")):
            return f"{tagged}|name={json.dumps(path.name, ensure_ascii=True)}"
        return tagged

    def _cache_space_key(
        self,
        space_id: str,
        modality: str,
        *,
        pool: PoolMode,
        extraction_key: str,
    ) -> str:
        return f"{space_id}|pool={pool}|mod={modality}|ext={extraction_key}"

    def _v2_variant_extraction_key(self, extraction_key: str, *, pool: PoolMode) -> str:
        """Variant key scoping persisted v2 vectors and units by extraction pipeline and pool."""
        return f"{extraction_key}|pool={pool}"

    async def _encode_path_checks(
        self,
        indexed_checks: Sequence[tuple[int, _PathCheck]],
        *,
        specs: dict[str, EmbeddingSpaceSpec],
        use_pool: PoolMode,
        device: DeviceRequest,
        persist: bool,
        need_units: bool = False,
        collect_image_bytes: bool = False,
        raw_image_bytes: dict[Path, bytes] | None = None,
        _retry_depth: int = 0,
        _force_name_indices: frozenset[int] = frozenset(),
    ) -> tuple[dict[int, _EncodedPathResult], dict[int, tuple[str, str]], DeviceUsed]:
        """Shared v2 path-encoding pipeline for embed_paths, score_paths, and search_paths.

        Unifies snapshot opening/hashing, extraction-key & cache lookup/deduplication,
        strict non-image decoding, and custom vs default encoder selection.
        """
        results: dict[int, _EncodedPathResult] = {}
        failures: dict[int, tuple[str, str]] = {}
        device_used: DeviceUsed = "cpu"
        if not indexed_checks:
            return results, failures, device_used

        default_layout_id = self.backend.layout_space_id(use_pool)
        encode_modality_batch = getattr(self.backend, "encode_modality_batch", None)
        encode_modality = getattr(self.backend, "encode_modality", None)
        has_custom_encoder = callable(encode_modality_batch) or callable(encode_modality)
        if callable(encode_modality_batch):
            lookup_encoder_tag = self._encoder_provenance("custom_batch")
        elif callable(encode_modality):
            lookup_encoder_tag = self._encoder_provenance("custom_single")
        else:
            lookup_encoder_tag = "default"

        async def _maybe_collect_image_bytes(
            chk: _PathCheck, stored_units: Sequence[UnitVectorRow]
        ) -> None:
            assert chk.resolved is not None and chk.sha256 is not None
            if (
                chk.modality == "image"
                and collect_image_bytes
                and raw_image_bytes is not None
                and chk.resolved not in raw_image_bytes
                and any(u.box is None for u in stored_units)
            ):
                try:
                    img_raw, cur_digest, _, _ = await _run_in_thread_shielded(
                        read_regular_file_bytes, chk.resolved
                    )
                    if cur_digest == chk.sha256:
                        raw_image_bytes[chk.resolved] = img_raw
                except OSError:
                    pass

        # 1) Group by (modality, space_id, extraction_key) for cache lookups & deduplication.
        by_group: dict[tuple[str, str, str], list[tuple[int, _PathCheck]]] = {}
        for idx, chk in indexed_checks:
            assert chk.modality is not None and chk.resolved is not None
            spec = specs[chk.modality]
            ext_key = self._extraction_key(
                chk.modality,
                chk.resolved,
                file_size=chk.size,
                include_name=idx in _force_name_indices,
                encoder_tag=lookup_encoder_tag,
            )
            by_group.setdefault((chk.modality, spec.space_id, ext_key), []).append((idx, chk))

        misses_by_key: dict[tuple[str, str, str, str], list[tuple[int, _PathCheck]]] = {}
        for (modality, space_id, ext_key), group in by_group.items():
            spec = specs[modality]
            pipeline_sig = self._pipeline_sig(modality)
            cache_space = self._cache_space_key(
                space_id, modality, pool=use_pool, extraction_key=ext_key
            )
            ephemeral = (
                {}
                if (persist or need_units)
                else self.store.get_ephemeral_vectors_with_counts(
                    (chk.sha256 for _, chk in group if chk.sha256 is not None),
                    cache_space,
                )
            )
            # Also check basename-qualified ephemeral cache for non-empty docs/PDFs that
            # previously fell back to filename embeddings (e.g. whitespace-only files).
            named_ephemeral: dict[tuple[str, str], tuple[np.ndarray, int]] = {}
            if (
                not persist
                and not need_units
                and modality in ("document", "pdf")
                and "|name=" not in ext_key
            ):
                named_digests_by_space: dict[str, list[str]] = {}
                for _, chk in group:
                    assert chk.resolved is not None and chk.sha256 is not None
                    if chk.sha256 in ephemeral:
                        continue
                    n_ext = self._extraction_key(
                        modality,
                        chk.resolved,
                        file_size=chk.size,
                        include_name=True,
                        encoder_tag=lookup_encoder_tag,
                    )
                    n_space = self._cache_space_key(
                        space_id, modality, pool=use_pool, extraction_key=n_ext
                    )
                    named_digests_by_space.setdefault(n_space, []).append(chk.sha256)
                for n_space, digests in named_digests_by_space.items():
                    for dig, val in self.store.get_ephemeral_vectors_with_counts(
                        digests, n_space
                    ).items():
                        named_ephemeral[(n_space, dig)] = val

            for idx, chk in group:
                assert chk.resolved is not None and chk.sha256 is not None
                resolved_str = str(chk.resolved)

                # 1a) Check v2's dedicated variant-scoped tables first.
                variant_keys = [self._v2_variant_extraction_key(ext_key, pool=use_pool)]
                if modality in ("document", "pdf") and "|name=" not in ext_key:
                    n_ext = self._extraction_key(
                        modality,
                        chk.resolved,
                        file_size=chk.size,
                        include_name=True,
                        encoder_tag=lookup_encoder_tag,
                    )
                    variant_keys.append(self._v2_variant_extraction_key(n_ext, pool=use_pool))

                hit_v2_variant = False
                for v_key in variant_keys:
                    if need_units:
                        loaded = self.store.load_v2_variant_units(
                            sha256=chk.sha256,
                            layout_space_id=space_id,
                            extraction_key=v_key,
                            path=resolved_str,
                            require_real_decode=True,
                        )
                        if (
                            loaded is not None
                            and int(loaded[0].shape[0]) == spec.dimension
                            and all(
                                u.vector is None or int(u.vector.shape[0]) == spec.dimension
                                for u in loaded[1]
                            )
                        ):
                            file_vec, stored_units = loaded
                            await _maybe_collect_image_bytes(chk, stored_units)
                            results[idx] = _EncodedPathResult(
                                vector=file_vec,
                                unit_count=len(stored_units),
                                units=list(stored_units),
                            )
                            hit_v2_variant = True
                            break
                    else:
                        v_perm = self.store.get_v2_variant_vector(
                            sha256=chk.sha256,
                            layout_space_id=space_id,
                            extraction_key=v_key,
                            require_real_decode=True,
                        )
                        if v_perm is not None and int(v_perm[0].shape[0]) == spec.dimension:
                            results[idx] = _EncodedPathResult(
                                vector=v_perm[0], unit_count=v_perm[1]
                            )
                            hit_v2_variant = True
                            break
                if hit_v2_variant:
                    continue

                # 1b) Read-only, path-scoped reuse of a matching default-variant v1 row.
                # Never promote legacy v1 rows into the shared content-addressed v2 cache:
                # v2 extraction populates v2_variant_* with exact filename-fallback provenance.
                can_reuse_v1 = (
                    not persist
                    and not _has_surrogates(resolved_str)
                    and space_id == default_layout_id
                    and lookup_encoder_tag == "default"
                )
                if can_reuse_v1:
                    if need_units:
                        v1_units = self.store.load_units_for_file(
                            path=resolved_str,
                            layout_space_id=space_id,
                            expected_sha256=chk.sha256,
                            pipeline_sig=pipeline_sig,
                            extraction_key=ext_key,
                            require_real_decode=True,
                        )
                        if v1_units and all(
                            u.vector is None or int(u.vector.shape[0]) == spec.dimension
                            for u in v1_units
                        ):
                            await _maybe_collect_image_bytes(chk, v1_units)
                            file_vec = next(
                                (u.vector for u in v1_units if u.vector is not None),
                                np.zeros(spec.dimension, dtype=np.float32),
                            )
                            results[idx] = _EncodedPathResult(
                                vector=file_vec,
                                unit_count=len(v1_units),
                                units=list(v1_units),
                            )
                            continue
                    else:
                        perm = self.store.get_file_vector_by_sha256(
                            path=resolved_str,
                            layout_space_id=space_id,
                            expected_sha256=chk.sha256,
                            pipeline_sig=pipeline_sig,
                            extraction_key=ext_key,
                            require_real_decode=True,
                        )
                        if perm is not None and int(perm[0].shape[0]) == spec.dimension:
                            results[idx] = _EncodedPathResult(vector=perm[0], unit_count=perm[1])
                            continue

                if not persist and not need_units:
                    eph = ephemeral.get(chk.sha256)
                    if eph is None and named_ephemeral:
                        n_ext = self._extraction_key(
                            modality,
                            chk.resolved,
                            file_size=chk.size,
                            include_name=True,
                            encoder_tag=lookup_encoder_tag,
                        )
                        n_space = self._cache_space_key(
                            space_id, modality, pool=use_pool, extraction_key=n_ext
                        )
                        eph = named_ephemeral.get((n_space, chk.sha256))
                    if eph is not None and int(eph[0].shape[0]) == spec.dimension:
                        results[idx] = _EncodedPathResult(vector=eph[0], unit_count=eph[1])
                        continue

                misses_by_key.setdefault((modality, space_id, ext_key, chk.sha256), []).append(
                    (idx, chk)
                )

        if not misses_by_key:
            return results, failures, device_used

        ephemeral_to_store: list[tuple[str, str, np.ndarray, int]] = []
        ephemeral_bytes = 0
        retry_checks: list[tuple[int, _PathCheck]] = []
        retry_force_names: set[int] = set()

        def _stage_ephemeral(
            digest: str, cache_space: str, vec: np.ndarray, unit_count: int
        ) -> None:
            nonlocal ephemeral_bytes
            vec_bytes = int(vec.size) * 4
            if ephemeral_bytes + vec_bytes <= _MAX_EPHEMERAL_CACHE_BATCH_BYTES:
                ephemeral_to_store.append((digest, cache_space, vec, unit_count))
                ephemeral_bytes += vec_bytes

        def _fail_rep_and_requeue_others(
            group: list[tuple[int, _PathCheck]],
            rep_resolved: Path,
            status: str,
            message: str,
        ) -> None:
            for idx, chk in group:
                if chk.resolved == rep_resolved:
                    failures[idx] = (status, message)
                else:
                    retry_checks.append((idx, chk))

        async def _verify_group(
            group: list[tuple[int, _PathCheck]],
            rep_resolved: Path,
            decoded_digest: str,
            decoded_size: int,
            decoded_mtime_ns: int,
        ) -> list[tuple[int, _PathCheck]]:
            if all(chk.resolved == rep_resolved for _, chk in group):
                for _, chk in group:
                    chk.sha256 = decoded_digest
                    chk.size = decoded_size
                    chk.mtime_ns = decoded_mtime_ns
                return list(group)
            matched, mismatched, path_errs = await _run_in_thread_shielded(
                _partition_verified_group,
                group,
                rep_resolved,
                decoded_digest,
                decoded_size,
                decoded_mtime_ns,
            )
            failures.update(path_errs)
            retry_checks.extend(mismatched)
            return matched

        async def _fail_encoded_group(
            group: list[tuple[int, _PathCheck]],
            rep_resolved: Path,
            snap: _FileSnapshot,
            status: str,
            message: str,
        ) -> None:
            matched = await _verify_group(
                group, rep_resolved, snap.sha256, snap.size, snap.mtime_ns
            )
            for idx, _ in matched:
                failures[idx] = (status, message)

        async def _finalize_encoded_group(
            *,
            modality: str,
            space_id: str,
            spec: EmbeddingSpaceSpec,
            group: list[tuple[int, _PathCheck]],
            rep: _PathCheck,
            snap: _FileSnapshot,
            vec: np.ndarray,
            raw_units: Sequence[UnitRecord],
            source_unit_path: Path,
            used_filename_fallback: bool = False,
            store_image_bytes_for_loc: bool = False,
            encoder_tag: str = "default",
        ) -> None:
            assert rep.resolved is not None
            if not snap.still_unchanged():
                for i, c in group:
                    retry_checks.append((i, c))
                return
            vec_f32 = np.asarray(vec, dtype=np.float32)
            if vec_f32.ndim != 1 or int(vec_f32.shape[0]) != spec.dimension:
                await _fail_encoded_group(
                    group,
                    rep.resolved,
                    snap,
                    "error",
                    f"Vector dim mismatch: expected {spec.dimension}, got {vec_f32.shape}",
                )
                return

            if used_filename_fallback:
                rep_name = rep.resolved.name
                target_group = [
                    (i, c)
                    for i, c in group
                    if c.resolved is not None and c.resolved.name == rep_name
                ]
                for i, c in group:
                    if c.resolved is None or c.resolved.name != rep_name:
                        retry_checks.append((i, c))
                        retry_force_names.add(i)
            else:
                target_group = group

            matched = await _verify_group(
                target_group, rep.resolved, snap.sha256, snap.size, snap.mtime_ns
            )
            if not matched:
                return

            unit_count = max(1, len(raw_units))
            if not persist:
                save_ext_key = self._extraction_key(
                    modality,
                    rep.resolved,
                    file_size=snap.size,
                    include_name=used_filename_fallback,
                    encoder_tag=encoder_tag,
                )
                save_cache_space = self._cache_space_key(
                    space_id, modality, pool=use_pool, extraction_key=save_ext_key
                )
                _stage_ephemeral(snap.sha256, save_cache_space, vec_f32, unit_count)

            for idx, chk in matched:
                assert chk.resolved is not None and chk.sha256 is not None
                p_units: list[UnitRecord] = []
                if persist or need_units:
                    p_units = _rebind_units(raw_units, source_unit_path, chk.resolved)
                    if not p_units:
                        p_units = [
                            UnitRecord(
                                unit_id=f"{chk.resolved}#{modality}=0",
                                kind=modality,
                                unit_index=0,
                                vector=vec_f32,
                            )
                        ]
                if persist:
                    self._admit()
                    persist_ext_key = self._extraction_key(
                        modality,
                        chk.resolved,
                        file_size=chk.size,
                        include_name=used_filename_fallback,
                        encoder_tag=encoder_tag,
                    )
                    variant_ext_key = self._v2_variant_extraction_key(
                        persist_ext_key, pool=use_pool
                    )
                    self.store.upsert_v2_variant(
                        sha256=chk.sha256,
                        layout_space_id=space_id,
                        extraction_key=variant_ext_key,
                        vector=vec_f32,
                        units=p_units,
                        source_path=str(chk.resolved),
                        model_id=spec.model_id,
                        representation=self.backend.representation,
                        decode_fallback=False,
                    )
                if store_image_bytes_for_loc and raw_image_bytes is not None:
                    raw_image_bytes[chk.resolved] = snap.raw_bytes
                results[idx] = _EncodedPathResult(
                    vector=vec_f32,
                    unit_count=unit_count,
                    units=list(p_units) if need_units else None,
                )

        # 2) Route unique misses into custom-modality, standard image, or strict non-image queues.
        custom_queues: dict[tuple[str, str, str], list[list[tuple[int, _PathCheck]]]] = {}
        image_queue: list[tuple[str, list[tuple[int, _PathCheck]]]] = []
        non_image_queue: list[tuple[str, list[tuple[int, _PathCheck]]]] = []

        def _handle_unhandled_custom(
            modality: str,
            space_id: str,
            ext_key: str,
            groups_to_route: Sequence[list[tuple[int, _PathCheck]]],
        ) -> None:
            if space_id != default_layout_id:
                for group in groups_to_route:
                    for idx, _ in group:
                        failures[idx] = (
                            "error",
                            f"Custom encoder returned no result for modality "
                            f"{modality!r} in space {space_id!r}",
                        )
            else:
                target_queue = image_queue if modality == "image" else non_image_queue
                target_queue.extend((ext_key, group) for group in groups_to_route)

        for (modality, space_id, ext_key, _digest), group in misses_by_key.items():
            if has_custom_encoder:
                custom_queues.setdefault((modality, space_id, ext_key), []).append(group)
            elif space_id != default_layout_id:
                for idx, _ in group:
                    failures[idx] = (
                        "error",
                        f"No encoder available for modality {modality!r} in space {space_id!r}",
                    )
            elif modality == "image":
                image_queue.append((ext_key, group))
            else:
                non_image_queue.append((ext_key, group))

        # 3) Custom modality encoders (prefer encode_modality_batch, fallback to encode_modality).
        for (modality, space_id, ext_key), groups in custom_queues.items():
            spec = specs[modality]
            single_groups: list[list[tuple[int, _PathCheck]]] = []
            if callable(encode_modality_batch):
                for start in range(0, len(groups), _PATH_ENCODE_BATCH_SIZE):
                    batch_groups = groups[start : start + _PATH_ENCODE_BATCH_SIZE]
                    batch_inputs: list[tuple[str, Path, bytes]] = []
                    active_groups: list[
                        tuple[str, list[tuple[int, _PathCheck]], _FileSnapshot]
                    ] = []
                    batch_snaps: list[_FileSnapshot] = []
                    try:
                        for bi, group in enumerate(batch_groups):
                            _, rep = group[0]
                            assert rep.resolved is not None
                            key = str(bi)
                            try:
                                snap = await _run_in_thread_shielded(
                                    _open_modality_snapshot,
                                    modality,
                                    rep.resolved,
                                    materialize_path=True,
                                )
                            except FileNotFoundError as exc:
                                _fail_rep_and_requeue_others(
                                    group, rep.resolved, "missing", str(exc)
                                )
                                continue
                            except OSError as exc:
                                _fail_rep_and_requeue_others(group, rep.resolved, "error", str(exc))
                                continue
                            batch_snaps.append(snap)
                            batch_inputs.append((key, snap.decode_path, snap.raw_bytes))
                            active_groups.append((key, group, snap))
                        if not batch_inputs:
                            continue
                        try:
                            async with self.gpu.inference_slot(
                                device, with_audio=modality in ("audio", "video")
                            ) as chosen:
                                device_used = chosen
                                batch_result = await _run_in_thread_shielded(
                                    encode_modality_batch,
                                    modality,
                                    batch_inputs,
                                    pool=use_pool,
                                    device=chosen,
                                )
                        except ProtocolError:
                            raise
                        except Exception as exc:
                            for _, group, snap in active_groups:
                                _, rep = group[0]
                                assert rep.resolved is not None
                                await _fail_encoded_group(
                                    group, rep.resolved, snap, "error", str(exc)
                                )
                            continue

                        if batch_result is None:
                            rem_groups = [group for _, group, _ in active_groups]
                            if callable(encode_modality):
                                single_groups.extend(rem_groups)
                            else:
                                _handle_unhandled_custom(modality, space_id, ext_key, rem_groups)
                            continue

                        encoded_map, err_map = batch_result
                        batch_encoder_tag = self._encoder_provenance("custom_batch")
                        for key, group, snap in active_groups:
                            _, rep = group[0]
                            assert rep.resolved is not None
                            if key in err_map:
                                await _fail_encoded_group(
                                    group, rep.resolved, snap, "error", str(err_map[key])
                                )
                                continue
                            entry = encoded_map.get(key)
                            if entry is None:
                                await _fail_encoded_group(
                                    group, rep.resolved, snap, "error", "Backend returned no vector"
                                )
                                continue
                            if isinstance(entry, tuple):
                                vec, units = entry
                            else:
                                vec, units = entry, []
                            await _finalize_encoded_group(
                                modality=modality,
                                space_id=space_id,
                                spec=spec,
                                group=group,
                                rep=rep,
                                snap=snap,
                                vec=vec,
                                raw_units=units,
                                source_unit_path=snap.decode_path,
                                encoder_tag=batch_encoder_tag,
                            )
                    finally:
                        for s in batch_snaps:
                            s.close()
            elif callable(encode_modality):
                single_groups = groups

            if single_groups:
                assert callable(encode_modality)
                single_encoder_tag = self._encoder_provenance("custom_single")
                for group in single_groups:
                    _, rep = group[0]
                    assert rep.resolved is not None
                    single_snap: _FileSnapshot | None = None
                    try:
                        try:
                            single_snap = await _run_in_thread_shielded(
                                _open_modality_snapshot,
                                modality,
                                rep.resolved,
                                materialize_path=True,
                            )
                        except FileNotFoundError as exc:
                            _fail_rep_and_requeue_others(group, rep.resolved, "missing", str(exc))
                            continue
                        except OSError as exc:
                            _fail_rep_and_requeue_others(group, rep.resolved, "error", str(exc))
                            continue
                        try:
                            async with self.gpu.inference_slot(
                                device, with_audio=modality in ("audio", "video")
                            ) as chosen:
                                device_used = chosen
                                out = await _run_in_thread_shielded(
                                    encode_modality,
                                    modality,
                                    single_snap.decode_path,
                                    single_snap.raw_bytes,
                                    pool=use_pool,
                                    device=chosen,
                                )
                        except ProtocolError:
                            raise
                        except Exception as exc:
                            await _fail_encoded_group(
                                group, rep.resolved, single_snap, "error", str(exc)
                            )
                            continue
                        if out is None:
                            _handle_unhandled_custom(modality, space_id, ext_key, [group])
                            continue
                        vec, units = out
                        await _finalize_encoded_group(
                            modality=modality,
                            space_id=space_id,
                            spec=spec,
                            group=group,
                            rep=rep,
                            snap=single_snap,
                            vec=vec,
                            raw_units=units,
                            source_unit_path=single_snap.decode_path,
                            encoder_tag=single_encoder_tag,
                        )
                    finally:
                        if single_snap is not None:
                            single_snap.close()

        # 4) Standard image batch encoding.
        if image_queue:
            img_spec = specs["image"]
            build_image_units = persist or need_units
            for start in range(0, len(image_queue), _PATH_ENCODE_BATCH_SIZE):
                batch_entries = image_queue[start : start + _PATH_ENCODE_BATCH_SIZE]
                batch_items: list[tuple[str, bytes]] = []
                active: list[tuple[str, list[tuple[int, _PathCheck]], _FileSnapshot]] = []
                for bi, (_ext_key, group) in enumerate(batch_entries):
                    _, rep = group[0]
                    assert rep.resolved is not None
                    key = str(bi)
                    try:
                        snap = await _run_in_thread_shielded(
                            _open_modality_snapshot, "image", rep.resolved
                        )
                    except FileNotFoundError as exc:
                        _fail_rep_and_requeue_others(group, rep.resolved, "missing", str(exc))
                        continue
                    except OSError as exc:
                        _fail_rep_and_requeue_others(group, rep.resolved, "error", str(exc))
                        continue
                    batch_items.append((key, snap.raw_bytes))
                    active.append((key, group, snap))
                if not batch_items:
                    continue
                path_ocr_futures: dict[str, Future[ExtractedUnit]] = {}
                if build_image_units and self.document_options.deepseek_stage is None:
                    ocr_pool = _get_ocr_pool()
                    for key, _group, snap in active:
                        path_ocr_futures[key] = ocr_pool.submit(
                            extract_image_ocr_unit,
                            snap.raw_bytes,
                            options=self.document_options,
                        )
                try:
                    async with self.gpu.inference_slot(device) as chosen:
                        device_used = chosen
                        encoded, enc_errors, image_mvs = await _run_in_thread_shielded(
                            _image_vectors_and_records,
                            self.backend,
                            batch_items,
                            pool=use_pool,
                            device=chosen,
                            records=build_image_units,
                        )
                    for (key, group, snap), mv in zip(active, image_mvs, strict=True):
                        _, rep = group[0]
                        assert rep.resolved is not None
                        if key in enc_errors:
                            await _fail_encoded_group(
                                group, rep.resolved, snap, "error", enc_errors[key]
                            )
                            continue
                        vec = encoded.get(key)
                        if vec is None:
                            await _fail_encoded_group(
                                group, rep.resolved, snap, "error", "Backend returned no vector"
                            )
                            continue
                        ocr_unit = None
                        if build_image_units:
                            try:
                                ocr_fut = path_ocr_futures.pop(key, None)
                                if ocr_fut is not None:
                                    ocr_unit = await _wait_future_shielded(ocr_fut)
                                else:
                                    ocr_unit = await _run_in_thread_shielded(
                                        extract_image_ocr_unit,
                                        snap.raw_bytes,
                                        options=self.document_options,
                                    )
                            except Exception as exc:
                                await _fail_encoded_group(
                                    group, rep.resolved, snap, "error", str(exc)
                                )
                                continue
                        rep_units: list[UnitRecord] = []
                        if ocr_unit is not None:
                            rep_units = [
                                UnitRecord(
                                    unit_id=f"{rep.resolved}#image=0",
                                    kind="image",
                                    unit_index=0,
                                    box=ocr_unit.box,
                                    char_start=ocr_unit.char_start,
                                    char_end=ocr_unit.char_end,
                                    text=ocr_unit.text,
                                    vector=np.asarray(vec, dtype=np.float32),
                                    multi_vector=mv,
                                )
                            ]
                        await _finalize_encoded_group(
                            modality="image",
                            space_id=img_spec.space_id,
                            spec=img_spec,
                            group=group,
                            rep=rep,
                            snap=snap,
                            vec=vec,
                            raw_units=rep_units,
                            source_unit_path=rep.resolved,
                            store_image_bytes_for_loc=bool(
                                collect_image_bytes
                                and ocr_unit is not None
                                and ocr_unit.box is None
                            ),
                        )
                finally:
                    if path_ocr_futures:
                        await _drain_background_futures(list(path_ocr_futures.values()))

        # 5) Standard non-image modalities (pdf, document, audio, video) with strict decoding.
        for _ext_key, group in non_image_queue:
            _, rep = group[0]
            assert rep.resolved is not None and rep.modality is not None
            modality = rep.modality
            spec = specs[modality]
            non_img_snap: _FileSnapshot | None = None
            try:
                try:
                    non_img_snap = await _run_in_thread_shielded(
                        _open_modality_snapshot, modality, rep.resolved
                    )
                except FileNotFoundError as exc:
                    _fail_rep_and_requeue_others(group, rep.resolved, "missing", str(exc))
                    continue
                except OSError as exc:
                    _fail_rep_and_requeue_others(group, rep.resolved, "error", str(exc))
                    continue

                root_path = (
                    str(rep.resolved.parent)
                    if _has_surrogates(str(rep.resolved))
                    else self.store.resolve_root_for_path(rep.resolved)
                )
                try:
                    async with self.gpu.inference_slot(
                        device, with_audio=modality in ("audio", "video")
                    ) as chosen:
                        device_used = chosen
                        build_res = await self._build_non_image_units(
                            path=rep.resolved,
                            root_str=root_path,
                            kind=modality,
                            raw_bytes=non_img_snap.raw_bytes,
                            use_pool=use_pool,
                            device_used=chosen,
                            deepseek_ocr=False,
                            decode_path=non_img_snap.decode_path,
                            strict_decode=True,
                        )
                except ProtocolError:
                    raise
                except Exception as exc:
                    await _fail_encoded_group(group, rep.resolved, non_img_snap, "error", str(exc))
                    continue

                await _finalize_encoded_group(
                    modality=modality,
                    space_id=spec.space_id,
                    spec=spec,
                    group=group,
                    rep=rep,
                    snap=non_img_snap,
                    vec=build_res.vector,
                    raw_units=build_res.units,
                    source_unit_path=rep.resolved,
                    used_filename_fallback=build_res.used_filename_fallback,
                )
            finally:
                if non_img_snap is not None:
                    non_img_snap.close()

        if ephemeral_to_store:
            self.store.put_ephemeral_vectors(ephemeral_to_store)

        if retry_checks:
            if _retry_depth < 2:
                retry_res, retry_fail, retry_dev = await self._encode_path_checks(
                    retry_checks,
                    specs=specs,
                    use_pool=use_pool,
                    device=device,
                    persist=persist,
                    need_units=need_units,
                    collect_image_bytes=collect_image_bytes,
                    raw_image_bytes=raw_image_bytes,
                    _retry_depth=_retry_depth + 1,
                    _force_name_indices=_force_name_indices | frozenset(retry_force_names),
                )
                results.update(retry_res)
                failures.update(retry_fail)
                if retry_dev == "gpu":
                    device_used = "gpu"
            else:
                for idx, _ in retry_checks:
                    failures[idx] = ("error", "File changed during encoding")

        return results, failures, device_used

    async def _embed_selected(
        self,
        checks: list[tuple[int, _PathCheck]],
        specs: dict[str, EmbeddingSpaceSpec],
        pool: PoolMode,
        device: DeviceRequest,
        persist: bool,
        layout_space_id: str | None,
        weights: dict[str, float] | None,
    ) -> tuple[
        dict[int, _EncodedPathResult],
        dict[int, tuple[str, str]],
        DeviceUsed,
        dict[str, EmbeddingSpaceSpec],
    ]:
        """Match stored components against the digest verified by the active encoder."""
        if weights is not None:
            weights = validate_weights(weights)
        ids = list(weights) if weights else [layout_space_id] if layout_space_id else []
        pending = [
            (idx, c)
            for idx, c in checks
            if not ids or (c.modality and specs[c.modality].space_id in ids)
        ]
        encoded, errors, used = await self._encode_path_checks(
            pending, specs=specs, use_pool=pool, device=device, persist=persist
        )
        if not ids:
            return encoded, errors, used, specs
        sid = mix_id(weights) if weights else ids[0]
        dims = {s: d for s, d, _ in self.store.list_layout_spaces()}
        dims.update({spec.space_id: spec.dimension for spec in specs.values()})
        dim = sum(dims[s] for s in ids) if all(s in dims for s in ids) else 0
        needed = {
            s for _, c in checks if c.modality for s in ids if s != specs[c.modality].space_id
        }
        stored = (
            self.store.load_vectors(
                layout_space_id=sorted(needed),
                strict_embedding=True,
                paths=[str(c.resolved) for _, c in checks],
            )
            if needed
            else []
        )
        by_key = {(r.path, r.layout_space_id, r.source_sha256): r for r in stored}
        parts: dict[str, dict[str, np.ndarray]] = {s: {} for s in ids}
        counts: dict[str, int] = {}
        for idx, chk in checks:
            if idx in errors:
                continue
            assert chk.modality and chk.sha256
            key = str(idx)
            for s in ids:
                if s == specs[chk.modality].space_id:
                    item = encoded[idx]
                    vector, count = item.vector, item.unit_count
                else:
                    row = by_key.get((str(chk.resolved), s, chk.sha256))
                    if row is None:
                        errors[idx] = (
                            "incompatible_space",
                            "No current vector in the requested space",
                        )
                        break
                    vector, count = row.vector, row.unit_count
                if vector.shape != (dims[s],) or not np.isfinite(vector).all() or not vector.any():
                    errors[idx] = ("error", "Invalid component vector")
                    break
                parts[s][key] = vector
                counts[key] = max(counts.get(key, 0), count)
        vectors = mix_space_vectors(parts, weights)[1] if weights else parts[sid]
        # An active space names its backend's model even before anything is stored in it.
        # A mix of spaces has no single model; '' is the store's "no model recorded".
        if weights:
            model_id = ""
        else:
            active_models = {spec.space_id: spec.model_id for spec in specs.values()}
            model_id = active_models.get(sid) or self.store.layout_space_model_id(sid) or ""
        spec = EmbeddingSpaceSpec(space_id=sid, model_id=model_id, dimension=dim)
        return (
            {int(i): _EncodedPathResult(v, counts[i]) for i, v in vectors.items()},
            errors,
            used,
            dict.fromkeys(specs, spec),
        )

    async def embed_paths(
        self,
        paths: Sequence[str],
        *,
        persist: bool = False,
        device: DeviceRequest = "auto",
        pool: PoolMode | None = None,
        known_digests: KnownDigests | None = None,
        binary: bool = False,
        max_json_bytes: int = MAX_JSON_RESPONSE_BYTES,
        layout_space_id: str | None = None,
        space_weights: dict[str, float] | None = None,
    ) -> dict[str, Any] | BinaryResponse:
        """Embed mixed-modality paths with SHA-256 change detection and optional binary output."""
        self._admit()
        self.gpu.validate_device_capability(device)
        use_pool = pool or self.default_pool
        specs = self.embedding_space_specs(use_pool)
        digests_map = validate_known_digests(known_digests, path_count=len(paths))

        checks = await _run_in_thread_shielded(_inspect_and_hash_paths, list(paths))

        to_encode: list[tuple[int, _PathCheck]] = []
        unchanged_indices: set[int] = set()
        for idx, chk in enumerate(checks):
            if chk.status != "ok":
                continue
            assert chk.resolved is not None and chk.sha256 is not None
            known = _lookup_known_digest(digests_map, idx, chk.raw, chk.resolved)
            if known is not None and known == chk.sha256:
                unchanged_indices.add(idx)
                continue
            to_encode.append((idx, chk))

        encoded_map, encode_failures, device_used, specs = await self._embed_selected(
            to_encode, specs, use_pool, device, persist, layout_space_id, space_weights
        )

        running_json_bytes = 0
        if not binary:
            # Conservative envelope + float text pre-check before allocating Python float lists.
            base_envelope_bytes = (
                _wire_json_len(
                    {
                        "protocol_version": PROTOCOL_VERSION_V2,
                        "ok": True,
                        "device_used": device_used,
                        "items": [],
                        "binary_streams": [],
                        "total_binary_bytes": 0,
                    }
                )
                + 1
            )
            min_meta_bytes = sum(110 + _wire_json_len(chk.raw) for chk in checks)
            min_vec_bytes = sum(int(res.vector.size) * 4 for res in encoded_map.values())
            if base_envelope_bytes + min_meta_bytes + min_vec_bytes > max_json_bytes:
                raise ProtocolError(
                    "response_too_large",
                    f"Inline JSON vector response would exceed {max_json_bytes} bytes; "
                    're-run with "binary": true to stream raw float32 vectors.',
                )
            running_json_bytes = base_envelope_bytes

        def _append_inline_item(item_obj: dict[str, Any]) -> None:
            nonlocal running_json_bytes
            item_bytes = _wire_json_len(item_obj)
            running_json_bytes += item_bytes + (1 if items else 0)
            if running_json_bytes > max_json_bytes:
                raise ProtocolError(
                    "response_too_large",
                    f"Inline JSON vector response exceeded {max_json_bytes} bytes; "
                    're-run with "binary": true to stream raw float32 vectors.',
                )
            items.append(item_obj)

        builder = BinaryStreamBuilder() if binary else None
        items: list[dict[str, Any]] = []
        for idx, chk in enumerate(checks):
            if chk.status != "ok":
                item: dict[str, Any] = {
                    "path": chk.raw,
                    "status": chk.status,
                    "modality": chk.modality,
                    "space_id": specs[chk.modality].space_id if chk.modality in specs else None,
                    "sha256": chk.sha256,
                    "dim": specs[chk.modality].dimension if chk.modality in specs else None,
                    "unit_count": 0,
                    "stream_id": None,
                    "vector_offset": None,
                    "error": chk.error or "Failed to inspect path",
                }
                if binary:
                    items.append(item)
                else:
                    _append_inline_item(item)
                continue

            assert chk.modality is not None
            spec = specs[chk.modality]
            if idx in unchanged_indices:
                unchanged_item = {
                    "path": chk.raw,
                    "status": "unchanged",
                    "modality": chk.modality,
                    "space_id": spec.space_id,
                    "sha256": chk.sha256,
                    "dim": spec.dimension,
                    "unit_count": 0,
                    "stream_id": None,
                    "vector_offset": None,
                }
                if binary:
                    items.append(unchanged_item)
                else:
                    _append_inline_item(unchanged_item)
                continue

            if idx in encode_failures:
                err_status, err_msg = encode_failures[idx]
                err_item = {
                    "path": chk.raw,
                    "status": err_status,
                    "modality": chk.modality,
                    "space_id": spec.space_id,
                    "sha256": chk.sha256,
                    "dim": spec.dimension,
                    "unit_count": 0,
                    "stream_id": None,
                    "vector_offset": None,
                    "error": err_msg,
                }
                if binary:
                    items.append(err_item)
                else:
                    _append_inline_item(err_item)
                continue

            enc_res = encoded_map[idx]
            vec, unit_count = enc_res.vector, enc_res.unit_count
            if binary:
                assert builder is not None
                stream_id, vector_offset = builder.add(
                    spec.space_id, chk.modality, spec.dimension, vec
                )
                items.append(
                    {
                        "path": chk.raw,
                        "status": "ok",
                        "modality": chk.modality,
                        "space_id": spec.space_id,
                        "sha256": chk.sha256,
                        "dim": spec.dimension,
                        "unit_count": unit_count,
                        "stream_id": stream_id,
                        "vector_offset": vector_offset,
                    }
                )
            else:
                if running_json_bytes + int(vec.size) * 4 > max_json_bytes:
                    raise ProtocolError(
                        "response_too_large",
                        f"Inline JSON vector response would exceed {max_json_bytes} bytes; "
                        're-run with "binary": true to stream raw float32 vectors.',
                    )
                _append_inline_item(
                    {
                        "path": chk.raw,
                        "status": "ok",
                        "modality": chk.modality,
                        "space_id": spec.space_id,
                        "sha256": chk.sha256,
                        "dim": spec.dimension,
                        "unit_count": unit_count,
                        "stream_id": None,
                        "vector_offset": None,
                        "vector": vec.astype(float).tolist(),
                    }
                )

        if binary:
            assert builder is not None
            streams, descriptors, total_bytes = builder.build()
            return BinaryResponse(
                payload={
                    "device_used": device_used,
                    "items": items,
                    "binary_streams": descriptors,
                    "total_binary_bytes": total_bytes,
                },
                streams=streams,
                total_binary_bytes=total_bytes,
                protocol_version=PROTOCOL_VERSION_V2,
            )

        return {
            "device_used": device_used,
            "items": items,
            "binary_streams": [],
            "total_binary_bytes": 0,
        }

    async def score_paths(
        self,
        paths: Sequence[str],
        queries: Sequence[str],
        *,
        device: DeviceRequest = "auto",
        pool: PoolMode | None = None,
        known_digests: KnownDigests | None = None,
        persist: bool = False,
        instruction: str | None = None,
    ) -> dict[str, Any]:
        """Score mixed-modality paths against text queries, rejecting incompatible spaces."""
        self._admit()
        self.gpu.validate_device_capability(device)
        use_pool = pool or self.default_pool
        specs = self.embedding_space_specs(use_pool)
        text_spec = specs["text"]
        digests_map = validate_known_digests(known_digests, path_count=len(paths))

        checks = await _run_in_thread_shielded(_inspect_and_hash_paths, list(paths))

        to_encode: list[tuple[int, _PathCheck]] = []
        unchanged_indices: set[int] = set()
        incompatible_reasons: dict[int, str] = {}

        for idx, chk in enumerate(checks):
            if chk.status != "ok":
                continue
            assert chk.modality is not None and chk.resolved is not None and chk.sha256 is not None
            item_spec = specs[chk.modality]
            if item_spec.space_id != text_spec.space_id:
                incompatible_reasons[idx] = (
                    f"Modality {chk.modality!r} uses embedding space {item_spec.space_id!r}, "
                    f"which is incompatible with text query space {text_spec.space_id!r}"
                )
                continue
            known = _lookup_known_digest(digests_map, idx, chk.raw, chk.resolved)
            if known is not None and known == chk.sha256:
                unchanged_indices.add(idx)
                continue
            to_encode.append((idx, chk))

        encoded_map, encode_failures, device_used = await self._encode_path_checks(
            to_encode,
            specs=specs,
            use_pool=use_pool,
            device=device,
            persist=persist,
        )

        scoring_mode = "cosine"
        scores_by_idx: dict[int, list[float]] = {}
        if encoded_map:
            if not queries:
                for idx in encoded_map:
                    scores_by_idx[idx] = []
            else:
                vec_map = {str(idx): res.vector for idx, res in encoded_map.items()}
                async with self.gpu.inference_slot(device) as chosen:
                    device_used = chosen
                    scoring_mode, raw_scores = await _run_in_thread_shielded(
                        self._score_queries,
                        vec_map,
                        list(queries),
                        pool=use_pool,
                        device=chosen,
                        instruction=instruction,
                    )
                for key, vals in raw_scores.items():
                    scores_by_idx[int(key)] = vals

        items: list[dict[str, Any]] = []
        for idx, chk in enumerate(checks):
            if chk.status != "ok":
                items.append(
                    {
                        "path": chk.raw,
                        "modality": chk.modality,
                        "space_id": specs[chk.modality].space_id if chk.modality in specs else None,
                        "status": chk.status,
                        "sha256": chk.sha256,
                        "scores": None,
                        "error": chk.error or "Failed to inspect path",
                    }
                )
                continue

            assert chk.modality is not None
            spec = specs[chk.modality]
            if idx in incompatible_reasons:
                items.append(
                    {
                        "path": chk.raw,
                        "modality": chk.modality,
                        "space_id": spec.space_id,
                        "status": "incompatible_space",
                        "sha256": chk.sha256,
                        "scores": None,
                        "error": incompatible_reasons[idx],
                    }
                )
                continue

            if idx in unchanged_indices:
                items.append(
                    {
                        "path": chk.raw,
                        "modality": chk.modality,
                        "space_id": spec.space_id,
                        "status": "unchanged",
                        "sha256": chk.sha256,
                        "scores": None,
                    }
                )
                continue

            if idx in encode_failures:
                err_status, err_msg = encode_failures[idx]
                items.append(
                    {
                        "path": chk.raw,
                        "modality": chk.modality,
                        "space_id": spec.space_id,
                        "status": err_status,
                        "sha256": chk.sha256,
                        "scores": None,
                        "error": err_msg,
                    }
                )
                continue

            items.append(
                {
                    "path": chk.raw,
                    "modality": chk.modality,
                    "space_id": spec.space_id,
                    "status": "ok",
                    "sha256": chk.sha256,
                    "scores": scores_by_idx.get(idx, []),
                }
            )

        return {
            "query_space_id": text_spec.space_id,
            "model_id": text_spec.model_id,
            "dim": text_spec.dimension,
            "scoring_mode": scoring_mode,
            "device_used": device_used,
            "queries": list(queries),
            "items": items,
        }

    async def search_paths(
        self,
        paths: Sequence[str],
        query: str,
        *,
        top_k: int = 50,
        min_score: float | None = None,
        device: DeviceRequest = "auto",
        pool: PoolMode | None = None,
        modalities: Sequence[str] | None = None,
        persist: bool = False,
        mode: SearchMode = "hybrid",
    ) -> dict[str, Any]:
        """Search an explicit mixed-modality path set and return provenance-tagged hits."""
        self._admit()
        self.gpu.validate_device_capability(device)
        use_pool = pool or self.default_pool
        specs = self.embedding_space_specs(use_pool)
        text_spec = specs["text"]
        max_hits = max(1, min(int(top_k), 1000))
        mod_filter = frozenset(modalities) if modalities is not None else None

        checks = await _run_in_thread_shielded(
            _inspect_and_hash_paths,
            list(paths),
            modalities_filter=mod_filter,
        )

        statuses: list[dict[str, Any]] = []
        searchable: list[tuple[int, _PathCheck]] = []
        for idx, chk in enumerate(checks):
            if chk.status != "ok":
                statuses.append(
                    {
                        "path": chk.raw,
                        "modality": chk.modality,
                        "space_id": specs[chk.modality].space_id if chk.modality in specs else None,
                        "status": chk.status,
                        "sha256": chk.sha256,
                        "error": chk.error or "Skipped",
                    }
                )
                continue
            assert chk.modality is not None
            item_spec = specs[chk.modality]
            if item_spec.space_id != text_spec.space_id:
                statuses.append(
                    {
                        "path": chk.raw,
                        "modality": chk.modality,
                        "space_id": item_spec.space_id,
                        "status": "incompatible_space",
                        "sha256": chk.sha256,
                        "error": (
                            f"Modality {chk.modality!r} uses embedding space "
                            f"{item_spec.space_id!r}, which is incompatible with text query "
                            f"space {text_spec.space_id!r}"
                        ),
                    }
                )
                continue
            searchable.append((idx, chk))

        device_used: DeviceUsed = "cpu"
        if not searchable or not query.strip():
            return {
                "query": query,
                "query_space_id": text_spec.space_id,
                "device_used": device_used,
                "hits": [],
                "statuses": statuses,
            }

        localize_image_fn = getattr(self.backend, "localize_image", None)
        raw_image_bytes: dict[Path, bytes] = {}
        encoded_map, encode_failures, device_used = await self._encode_path_checks(
            searchable,
            specs=specs,
            use_pool=use_pool,
            device=device,
            persist=persist,
            need_units=True,
            collect_image_bytes=callable(localize_image_fn),
            raw_image_bytes=raw_image_bytes,
        )

        # Collect per-file units: (check, list[UnitRecord | UnitVectorRow]).
        extracted_files: list[tuple[_PathCheck, list[UnitRecord | UnitVectorRow]]] = []
        for idx, chk in searchable:
            assert chk.modality is not None
            spec = specs[chk.modality]
            if idx in encode_failures:
                err_status, err_msg = encode_failures[idx]
                statuses.append(
                    {
                        "path": chk.raw,
                        "modality": chk.modality,
                        "space_id": spec.space_id,
                        "status": err_status,
                        "sha256": chk.sha256,
                        "error": err_msg,
                    }
                )
                continue
            enc_res = encoded_map.get(idx)
            if enc_res is None or not enc_res.units:
                continue
            extracted_files.append((chk, list(enc_res.units)))

        if not extracted_files:
            return {
                "query": query,
                "query_space_id": text_spec.space_id,
                "device_used": device_used,
                "hits": [],
                "statuses": statuses,
            }

        has_mv = any(
            (isinstance(u, UnitRecord) and u.multi_vector is not None)
            or (isinstance(u, UnitVectorRow) and u.multi_vector_blob is not None)
            for _, units in extracted_files
            for u in units
        )
        has_visual_video = any(
            bool(_VISUAL_VIDEO_UNIT.search(u.unit_id))
            for _, units in extracted_files
            for u in units
        )
        encode_query_tokens = getattr(self.backend, "encode_query_tokens", None)
        encode_weighted = getattr(self.backend, "encode_query_with_weights", None)
        dynamic_image_boxes: dict[Path, tuple[float, float, float, float] | None] = {}

        async with self.gpu.inference_slot(device) as chosen:
            device_used = chosen
            q_mat = await _run_in_thread_shielded(
                self.backend.encode_texts,
                [query],
                pool=use_pool,
                device=chosen,
            )
            q_tokens: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
            if has_mv and callable(encode_weighted):
                targets = ["general"] + (["video"] if has_visual_video else [])
                for target in targets:
                    enc = await _run_in_thread_shielded(
                        encode_weighted, query, target=target, device=chosen
                    )
                    q_tokens[target] = (enc.vectors, enc.weights)
            elif has_mv and callable(encode_query_tokens):
                q_tokens["general"] = (
                    await _run_in_thread_shielded(encode_query_tokens, query, device=chosen),
                    None,
                )
            if callable(localize_image_fn):
                for img_path, img_raw in raw_image_bytes.items():
                    try:
                        dynamic_image_boxes[img_path] = await _run_in_thread_shielded(
                            localize_image_fn, img_raw, query, device=chosen
                        )
                    except Exception:
                        logger.warning(
                            "Image localization failed for %s; falling back to box=None",
                            img_path,
                            exc_info=True,
                        )
                        dynamic_image_boxes[img_path] = None
        q_vec = q_mat[0]

        hits: list[V2SearchHit] = []
        for chk, units in extracted_files:
            assert chk.resolved is not None and chk.modality is not None and chk.sha256 is not None
            spec = specs[chk.modality]
            filename = chk.resolved.name
            stem = chk.resolved.stem
            for u in units:
                sem_score = 0.0
                mv_rec = _unit_multi_vector(u)

                if mv_rec is not None and q_tokens:
                    target = _query_target(u.unit_id, q_tokens)
                    tokens, weights = q_tokens.get(target, q_tokens["general"])
                    doc_centroids = mv_rec.dequantized_centroids()
                    if weights is not None:
                        sem_score = gated_noise_floor_maxsim(tokens, weights, doc_centroids)
                    else:
                        sem_score = normalized_maxsim(tokens, doc_centroids)
                elif u.vector is not None:
                    cos = float(np.dot(np.asarray(u.vector, dtype=np.float32), q_vec))
                    sem_score = max(0.0, min(1.0, (cos + 1.0) * 0.5))

                if mode == "semantic":
                    lex_score, snippet = (
                        0.0,
                        (u.text or u.transcript or u.caption or "")[:220] or None,
                    )
                else:
                    lex_score, snippet = _lexical_match_and_snippet(
                        query,
                        filename=filename,
                        stem=stem,
                        text=u.text,
                        transcript=u.transcript,
                        caption=u.caption,
                    )
                if mode == "fts":
                    if lex_score <= 0:
                        continue
                    fused = lex_score
                elif lex_score >= 0.999:
                    fused = 1.0
                elif lex_score > 0.0:
                    fused = max(sem_score, min(0.99, 0.65 * lex_score + 0.35 * sem_score))
                else:
                    fused = sem_score

                rounded_score = round(max(0.0, min(1.0, float(fused))), 6)
                if min_score is not None and rounded_score < min_score:
                    continue

                time_range = (
                    (float(u.start_sec), float(u.end_sec))
                    if u.start_sec is not None and u.end_sec is not None
                    else None
                )
                hit_box = u.box if u.box is not None else dynamic_image_boxes.get(chk.resolved)
                hits.append(
                    V2SearchHit(
                        path=chk.raw,
                        modality=chk.modality,
                        space_id=spec.space_id,
                        sha256=chk.sha256,
                        score=rounded_score,
                        page=u.page,
                        box=hit_box,
                        time_range=time_range,
                        snippet=snippet,
                    )
                )

        hits.sort(
            key=lambda h: (
                -h.score,
                h.path,
                h.page if h.page is not None else -1,
                h.time_range[0] if h.time_range is not None else -1.0,
            )
        )
        return {
            "query": query,
            "query_space_id": text_spec.space_id,
            "device_used": device_used,
            "hits": [h.to_dict() for h in hits[:max_hits]],
            "statuses": statuses,
        }
