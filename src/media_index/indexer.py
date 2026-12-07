"""Incremental image-folder indexer and hybrid search coordinator."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import re
import secrets
import stat
import tempfile
import time
from collections.abc import Awaitable, Callable, Iterable, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from media_index.audio import (
    AudioPipelineOptions,
    audio_pipeline_signature,
    extract_audio_units,
    extract_video_segments,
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
    extract_document_units,
    extract_image_ocr_unit,
)
from media_index.gpu_manager import GpuResourceManager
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
    PoolMode,
    ProtocolError,
    SearchHit,
    SearchMode,
    V2SearchHit,
)
from media_index.store import (
    MediaIndexStore,
    UnitRecord,
    UnitVectorRow,
    classify_file_kind,
    is_skipped_dir,
    is_supported_image,
)

ESTIMATED_SECONDS_PER_IMAGE = 0.04
# Files checked against the index between yields to the event loop, so a large folder's
# checks never hold up searches for long.
_YIELD_EVERY = 1000
#: Stale rows forgotten per batch, between which the event loop serves requests.
_PRUNE_BATCH = 500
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


# Visual video segment units end in ``#vseg=<n>``; matching the suffix keeps a ``#vseg=`` in
# a folder or file name from routing photos, pages or soundtracks to the video query.
_VISUAL_VIDEO_UNIT = re.compile(r"#vseg=\d+$")


def _decode_rgb(raw: bytes) -> Image.Image | None:
    """Decode image bytes for multi-vector encoding; ``None`` if PIL cannot read them."""
    try:
        with Image.open(io.BytesIO(raw)) as img:
            return img.convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        return None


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
    #: Each file still to end, by path, at the size discovery found.
    left: dict[str, int] = field(default_factory=dict)

    @property
    def roots(self) -> list[str]:
        return [str(root) for root in self.job.roots]

    def start(self) -> None:
        """Its run begins (again): it waits its turn, then walks."""
        self.state = "waiting"
        self.scanning = True
        self.total_files = self.total_bytes = self.done_files = self.done_bytes = 0
        self.left = {}

    def found(self, files: Iterable[tuple[str, int]]) -> None:
        """The walk ended with ``files`` to index: ``(path, size)``."""
        self.left = dict(files)
        self.total_files = len(self.left)
        self.total_bytes = sum(self.left.values())
        self.scanning = False

    def advance(self, path: str) -> None:
        """``path`` ended, indexed or failed: it counts at its discovered size, once."""
        size = self.left.pop(path, None)
        if size is not None:
            self.done_files += 1
            self.done_bytes += size

    def progress(self) -> dict[str, Any]:
        return {
            "scanning": self.scanning,
            "total_files": self.total_files,
            "total_bytes": self.total_bytes,
            "done_files": self.done_files,
            "done_bytes": self.done_bytes,
        }

    def as_run(self) -> dict[str, Any]:
        """Its ``status`` ``runs`` entry, while it waits or runs."""
        return {"request": self.id, "roots": self.roots, "state": "running", **self.progress()}

    def as_dict(self) -> dict[str, Any]:
        """Its ``status`` ``requests`` entry."""
        return {
            "request": self.id,
            "roots": self.roots,
            "state": self.state,
            **self.progress(),
            "error": self.error,
        }


def _pool_vectors(vectors: Sequence[np.ndarray], pool: PoolMode) -> np.ndarray:
    """Pool multiple unit vectors into one L2-normalized file layout vector."""
    mat = np.stack([np.asarray(v, dtype=np.float32) for v in vectors], axis=0)
    pooled = mat.max(axis=0) if pool == "max" else mat.mean(axis=0)
    return l2_normalize_rows(pooled)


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
    exclude_paths = {
        (resolved_root / ex).resolve() if not Path(ex).is_absolute() else Path(ex).resolve()
        for ex in excludes
    }
    dir_flags = (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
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
                if is_skipped_dir(abs_path) or abs_path in exclude_paths:
                    continue
                subdirs.append((name, rel_path))
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            kind = classify_file_kind(abs_path, include_code=include_code)
            if kind is None:
                continue
            found.append((abs_path, rel_path, kind, st.st_size, st.st_mtime_ns))

        for name, sub_rel in subdirs:
            try:
                sub_fd = os.open(name, dir_flags, dir_fd=cur_fd)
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
#: Max audio/video file size copied into a private temp snapshot before decoding (256 MiB).
_MAX_MEDIA_SNAPSHOT_COPY_BYTES = 256 * 1024 * 1024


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
class _MediaSnapshot:
    """Stable hashed snapshot of a regular audio/video file for race-free decoding."""

    decode_path: Path
    sha256: str
    size: int
    mtime_ns: int
    _tmpdir: tempfile.TemporaryDirectory[str] | None = None
    _verify_meta: tuple[Path, int, int, int, int] | None = None

    def verify_unchanged(self) -> None:
        """Verify large uncopied media files did not change between pre-hash and decode."""
        if self._verify_meta is None:
            return
        orig_path, st_dev, st_ino, st_size, st_mtime_ns = self._verify_meta
        fd = open_regular_file_fd(orig_path)
        try:
            st = os.fstat(fd)
            if (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns) != (
                st_dev,
                st_ino,
                st_size,
                st_mtime_ns,
            ):
                raise OSError(f"File changed during decode: {orig_path}")
            hasher = hashlib.sha256()
            total = 0
            with os.fdopen(fd, "rb", closefd=False) as fh:
                while chunk := fh.read(1024 * 1024):
                    hasher.update(chunk)
                    total += len(chunk)
        finally:
            os.close(fd)
        if total != self.size or hasher.hexdigest() != self.sha256:
            raise OSError(f"File content changed during decode: {orig_path}")

    def close(self) -> None:
        """Delete any private temporary snapshot directory."""
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None


def _create_stable_media_snapshot(
    path: Path,
    *,
    max_copy_bytes: int = _MAX_MEDIA_SNAPSHOT_COPY_BYTES,
) -> _MediaSnapshot:
    """Open ``path`` safely and hash/snapshot the exact bytes to decode."""
    fd = open_regular_file_fd(path)
    tmpdir_obj: tempfile.TemporaryDirectory[str] | None = None
    try:
        st = os.fstat(fd)
        hasher = hashlib.sha256()
        total = 0
        if st.st_size <= max_copy_bytes:
            tmpdir_obj = tempfile.TemporaryDirectory(prefix="mi-snap-")
            snap_path = Path(tmpdir_obj.name) / path.name
            snap_fd = os.open(
                str(snap_path),
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0),
                0o600,
            )
            try:
                with (
                    os.fdopen(fd, "rb", closefd=False) as src_fh,
                    os.fdopen(snap_fd, "wb", closefd=False) as dst_fh,
                ):
                    while chunk := src_fh.read(1024 * 1024):
                        hasher.update(chunk)
                        dst_fh.write(chunk)
                        total += len(chunk)
            finally:
                os.close(snap_fd)
            os.close(fd)
            fd = -1
            snap = _MediaSnapshot(
                decode_path=snap_path,
                sha256=hasher.hexdigest(),
                size=total,
                mtime_ns=st.st_mtime_ns,
                _tmpdir=tmpdir_obj,
            )
            tmpdir_obj = None
            return snap

        with os.fdopen(fd, "rb", closefd=False) as src_fh:
            while chunk := src_fh.read(1024 * 1024):
                hasher.update(chunk)
                total += len(chunk)
        os.close(fd)
        fd = -1
        return _MediaSnapshot(
            decode_path=path,
            sha256=hasher.hexdigest(),
            size=total,
            mtime_ns=st.st_mtime_ns,
            _verify_meta=(path, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns),
        )
    except BaseException:
        if fd >= 0:
            os.close(fd)
        if tmpdir_obj is not None:
            tmpdir_obj.cleanup()
        raise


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
    known_digests: dict[str, str],
    raw: str,
    resolved: Path,
) -> str | None:
    """Look up caller-supplied known digest by raw path first, falling back to resolved path."""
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
        inherited = tuple(str(base / ex) for ex in nearest.excludes)
        if any(root.is_relative_to(Path(ex).resolve()) for ex in inherited):
            return None
        return inherited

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

    async def resume(self) -> dict[str, Any]:
        """Resume indexing; continues all interrupted jobs from their last committed file."""
        self._admit()
        self._pause_event.set()
        if not self._queued:
            return {"state": self._indexing_state(), "resumed": False}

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
    ) -> dict[str, Any]:
        """Count discoverable files by kind under ``roots``, their bytes, and those still to index.

        ``pending_files``/``pending_bytes`` are what ``index_folders`` would process now: new
        files, changed ones, and ones whose pipeline changed. Unchanged failures are not pending.
        """
        return await self._estimate(
            _resolve_roots(roots), excludes, include_code=include_code, pool=self.default_pool
        )

    async def _estimate(
        self,
        resolved_roots: Sequence[Path],
        excludes: Sequence[str] | None,
        *,
        include_code: bool | None,
        pool: PoolMode,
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
        total = 0
        total_bytes = 0
        pending_files = 0
        pending_bytes = 0
        est_seconds = 0.0
        for resolved in resolved_roots:
            eff_excludes = self._effective_excludes(resolved, excludes)
            if eff_excludes is None:
                continue
            cfg = self.store.get_folder_config(str(resolved))
            eff_code = (
                include_code
                if include_code is not None
                else (cfg.include_code if cfg is not None else False)
            )
            # The walk runs off the event loop so searches keep answering meanwhile.
            found, _ = await _run_in_thread_shielded(
                _discover_with_stats, resolved, eff_excludes, include_code=eff_code
            )
            for n, (path, _rel, kind, size, mtime_ns) in enumerate(found, start=1):
                if n % _YIELD_EVERY == 0:
                    await asyncio.sleep(0)
                counts[kind] = counts.get(kind, 0) + 1
                total += 1
                total_bytes += size
                est_seconds += ESTIMATED_SECONDS_BY_KIND.get(kind, ESTIMATED_SECONDS_PER_IMAGE)
                if self._needs_indexing(str(path), kind, size, mtime_ns, layout_id):
                    pending_files += 1
                    pending_bytes += size
        self._state.total_estimated = total
        return {
            "roots": [str(root) for root in resolved_roots],
            "counts": counts,
            "total_files": total,
            "total_bytes": total_bytes,
            "pending_files": pending_files,
            "pending_bytes": pending_bytes,
            "estimated_seconds": round(est_seconds, 2),
        }

    def _needs_indexing(
        self, path: str, kind: str, size: int, mtime_ns: int, layout_id: str
    ) -> bool:
        """Whether ``index_folders`` would process this file: new, changed, or re-piped.

        An unchanged file that failed under the same pipeline is not retried.
        """
        expected_sig = self._pipeline_sig(kind)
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
    ) -> tuple[np.ndarray, list[UnitRecord]]:
        """Extract multimodal units and embed them into layout + unit retrieval vectors.

        Runs inside the GPU slot: ASR and the captioner use the granted ``device_used`` too.
        """
        path_str = str(path)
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
            texts = [u.text or path.name for u in extracted]
            text_vecs = await _run_in_thread_shielded(
                self.backend.encode_texts, texts, pool=use_pool, device=device_used
            )
            page_img_items = [
                (f"{path_str}#page={u.page}", u.page_image_bytes)
                for u in extracted
                if u.page_image_bytes is not None
            ]
            page_img_vecs: dict[str, np.ndarray] = {}
            if page_img_items:
                page_img_vecs, _ = await _run_in_thread_shielded(
                    self.backend.encode_image_bytes,
                    page_img_items,
                    pool=use_pool,
                    device=device_used,
                )

            # Rendered pages get the backend's visual multi-vector record when it has one
            # (OmniEVIE indexes document pages as images); text-only units fall back to text.
            page_mvs = await _run_in_thread_shielded(
                _image_multi_vectors,
                self.backend,
                [u.page_image_bytes for u in extracted if u.page_image_bytes is not None],
                device_used,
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
                        encode_mv_fn, ex.text or path.name, device=device_used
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
            file_vec = _pool_vectors(unit_vecs, use_pool) if unit_vecs else text_vecs[0]
            return file_vec, unit_records

        if kind == "audio":
            audio_units = await _run_in_thread_shielded(
                extract_audio_units, decode_target, options=self.audio_options, device=device_used
            )
            if not audio_units:
                if strict_decode:
                    raise ValueError(f"Failed to decode audio file: {path.name}")
                fallback_mat = await _run_in_thread_shielded(
                    self.backend.encode_texts, [path.name], pool=use_pool, device=device_used
                )
                return fallback_mat[0], [
                    UnitRecord(
                        unit_id=f"{path_str}#audio=0",
                        kind="audio",
                        unit_index=0,
                        start_sec=0.0,
                        end_sec=0.0,
                        text="",
                        vector=fallback_mat[0],
                    )
                ]
            docs = [au.document or path.name for au in audio_units]
            doc_vecs = await _run_in_thread_shielded(
                self.backend.encode_texts, docs, pool=use_pool, device=device_used
            )
            unit_records = []
            for idx, au in enumerate(audio_units):
                mv = None
                if callable(encode_mv_fn):
                    mv = await _run_in_thread_shielded(
                        encode_mv_fn, au.document or path.name, device=device_used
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
            return file_vec, unit_records

        if kind == "video":
            segments = await _run_in_thread_shielded(extract_video_segments, decode_target)
            encode_video_mv_fn = getattr(self.backend, "encode_video_multi_vector", None)
            audio_units = await _run_in_thread_shielded(
                extract_audio_units, decode_target, options=self.audio_options, device=device_used
            )
            unit_records = []
            pooled_inputs: list[np.ndarray] = []
            next_idx = 0

            # 1) Native 60 s visual frame segments.
            native_video = bool(getattr(self.backend, "supports_native_video", False))
            for seg in segments:
                if native_video:
                    # One video input per segment (Qwen3-VL), as the #2 bakeoff measured it.
                    native_frames = [
                        img for img in map(_decode_rgb, seg.frame_images) if img is not None
                    ]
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
                pooled_inputs.append(seg_vec)
                seg_mv: MultiVectorRecord | None = None
                if callable(encode_video_mv_fn):
                    frames = [img for img in map(_decode_rgb, seg.frame_images) if img is not None]
                    if frames:
                        seg_mv = await _run_in_thread_shielded(
                            encode_video_mv_fn, [frames], device=device_used
                        )
                unit_records.append(
                    UnitRecord(
                        unit_id=f"{path_str}#vseg={seg.unit_index}",
                        kind="video",
                        unit_index=next_idx,
                        start_sec=seg.start_sec,
                        end_sec=seg.end_sec,
                        text="",
                        vector=seg_vec,
                        multi_vector=seg_mv,
                    )
                )
                next_idx += 1

            # 2) Video soundtrack through the 30 s audio-as-described-text pipeline.
            if audio_units:
                docs = [au.document or path.name for au in audio_units]
                doc_vecs = await _run_in_thread_shielded(
                    self.backend.encode_texts, docs, pool=use_pool, device=device_used
                )
                for idx, au in enumerate(audio_units):
                    pooled_inputs.append(doc_vecs[idx])
                    mv = None
                    if callable(encode_mv_fn):
                        mv = await _run_in_thread_shielded(
                            encode_mv_fn, au.document or path.name, device=device_used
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

            if not pooled_inputs:
                if strict_decode:
                    raise ValueError(f"Failed to decode video file: {path.name}")
                fallback_mat = await _run_in_thread_shielded(
                    self.backend.encode_texts, [path.name], pool=use_pool, device=device_used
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
            return _pool_vectors(pooled_inputs, use_pool), unit_records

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
            job.roots, job.excludes, include_code=job.include_code, pool=job.pool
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

    def _run_in_background(self, job: _IndexJob) -> _Request:
        """Record a request for ``job`` and run it as a ``wait: true`` one runs, on a task held
        until it ends. Its outcome, an error too, is in its record."""
        req = self._new_request(job)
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

    @staticmethod
    def _named(req: _Request, *, joined: bool, **pending: int) -> dict[str, Any]:
        """The reply naming ``req``, as it is now: a new one has yet to take its first step, so
        is ``waiting``."""
        return {
            "request": req.id,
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
        pending: list[tuple[str, Path, Path, str, int, int, bool]] = []
        skipped = 0
        pruned = 0
        root_fds: dict[str, int] = {}
        error: str | None = None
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
            for resolved_root in job.roots:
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
                    pruned += await self._prune_stale(root_str, live_set, walk_began)
                for n, (file_path, rel_path, kind, st_size, st_mtime_ns) in enumerate(
                    discovered, start=1
                ):
                    if n % _YIELD_EVERY == 0:
                        await asyncio.sleep(0)
                    if not self._needs_indexing(
                        str(file_path), kind, st_size, st_mtime_ns, layout_id
                    ):
                        skipped += 1
                        continue
                    pending.append(
                        (root_str, file_path, rel_path, kind, st_size, st_mtime_ns, eff_deepseek)
                    )

            self._state.total_estimated = skipped + len(pending)
            req.found((str(item[1]), item[4]) for item in pending)
            indexed = 0
            errors: dict[str, str] = {}
            steps_done = 0
            cursor = 0
            paused_mid_run = False

            while cursor < len(pending):
                effective_req = await self._chunk_device(device)
                if effective_req is None:
                    paused_mid_run = True
                    break
                window = pending[cursor : cursor + batch_limit]
                # Files that ended already, before a lease held the chunk up, are not redone.
                chunk = [item for item in window if str(item[1]) in req.left]
                read_images: list[tuple[str, str, Path, Path, bytes, str, int, int, bool]] = []
                read_others: list[tuple[str, str, Path, Path, str, bytes, str, int, int, bool]] = []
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
                    try:
                        raw_bytes, digest, real_size, real_mtime = read_regular_file_bytes(
                            file_path,
                            root_fd=root_fds[root_str],
                            relative_path=rel_path,
                        )
                    except OSError as exc:
                        err_msg = str(exc)
                        errors[path_str] = err_msg
                        if not isinstance(exc, FileNotFoundError):
                            self.store.record_file_failure(
                                path=path_str,
                                root_path=root_str,
                                size=st_size,
                                mtime_ns=st_mtime_ns,
                                layout_space_id=layout_id,
                                error=err_msg,
                                pipeline_sig=self._pipeline_sig(kind),
                            )
                        req.advance(path_str)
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

                lease_arrived = False
                if read_images:
                    async with self.gpu.inference_slot(effective_req) as device_used:
                        vectors, batch_errors = await _run_in_thread_shielded(
                            self.backend.encode_image_bytes,
                            [(item[1], item[4]) for item in read_images],
                            pool=use_pool,
                            device=device_used,
                        )
                        image_mvs = await _run_in_thread_shielded(
                            _image_multi_vectors,
                            self.backend,
                            [item[4] for item in read_images],
                            device_used,
                        )
                    mv_by_path = {
                        item[1]: mv for item, mv in zip(read_images, image_mvs, strict=True)
                    }
                    errors.update(batch_errors)

                    for (
                        root_str,
                        path_str,
                        img_path,
                        rel_path,
                        raw_bytes,
                        digest,
                        size,
                        mtime_ns,
                        use_deepseek,
                    ) in read_images:
                        if self._control_barrier is not None:
                            await self._control_barrier()
                        else:
                            await asyncio.sleep(0)
                        if not self._pause_event.is_set():
                            paused_mid_run = True
                            break
                        vec = vectors.get(path_str)
                        if vec is None:
                            err_msg = batch_errors.get(path_str, "Failed to encode image")
                            errors[path_str] = err_msg
                            self.store.record_file_failure(
                                path=path_str,
                                root_path=root_str,
                                size=size,
                                mtime_ns=mtime_ns,
                                layout_space_id=layout_id,
                                error=err_msg,
                            )
                            req.advance(path_str)
                            continue
                        img_opts = (
                            replace(self.document_options, deepseek_ocr_enabled=True)
                            if use_deepseek and not self.document_options.deepseek_ocr_enabled
                            else self.document_options
                        )
                        ocr_unit = await _run_in_thread_shielded(
                            extract_image_ocr_unit, raw_bytes, options=img_opts
                        )
                        img_units = [
                            UnitRecord(
                                unit_id=f"{path_str}#image=0",
                                kind="image",
                                unit_index=0,
                                box=ocr_unit.box,
                                char_start=ocr_unit.char_start,
                                char_end=ocr_unit.char_end,
                                text=ocr_unit.text,
                                vector=vec,
                                multi_vector=mv_by_path.get(path_str),
                            )
                        ]
                        wrote = self._commit_indexed_file(
                            path=img_path,
                            root_path=root_str,
                            raw_bytes=raw_bytes,
                            digest=digest,
                            size=size,
                            mtime_ns=mtime_ns,
                            kind="image",
                            layout_id=layout_id,
                            vec=vec,
                            units=img_units,
                            root_fd=root_fds[root_str],
                            relative_path=rel_path,
                        )
                        req.advance(path_str)
                        if wrote:
                            indexed += 1
                            self._state.processed_in_run += 1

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
                        try:
                            async with self.gpu.inference_slot(
                                effective_req, with_audio=kind in ("audio", "video")
                            ) as device_used:
                                file_vec, unit_records = await self._build_non_image_units(
                                    path=file_path,
                                    root_str=root_str,
                                    kind=kind,
                                    raw_bytes=raw_bytes,
                                    use_pool=use_pool,
                                    device_used=device_used,
                                    deepseek_ocr=use_deepseek,
                                )
                        except Exception as exc:
                            if isinstance(exc, ProtocolError) and exc.code == "gpu_yield_blocked":
                                # A yield lease arrived mid-chunk: hold, then redo the rest of
                                # the chunk, instead of recording a failure.
                                lease_arrived = True
                                break
                            err_msg = str(exc)
                            errors[path_str] = err_msg
                            req.advance(path_str)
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

                        wrote = self._commit_indexed_file(
                            path=file_path,
                            root_path=root_str,
                            raw_bytes=raw_bytes,
                            digest=digest,
                            size=size,
                            mtime_ns=mtime_ns,
                            kind=kind,
                            layout_id=layout_id,
                            vec=file_vec,
                            units=unit_records,
                            root_fd=root_fds[root_str],
                            relative_path=rel_path,
                        )
                        req.advance(path_str)
                        if wrote:
                            indexed += 1
                            self._state.processed_in_run += 1

                if paused_mid_run:
                    break
                if lease_arrived:
                    continue

                cursor += len(window)
                steps_done += 1
                if max_steps is not None and steps_done >= max_steps:
                    break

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
            # Its turn ends here unless it waits in the queue, which keeps its place in line.
            if req.state != "paused":
                self._end(req, error)
            # Its counters stay; what it had left is walked again should it resume.
            req.left = {}
            self._pass_turn()
            for fd in root_fds.values():
                os.close(fd)
            if executing is not None:
                self._executing.discard(executing)

    async def _prune_stale(self, root_str: str, live: set[str], before: float) -> int:
        """Forget the files indexed and failures recorded under ``root_str`` that the walk did
        not find and that were last written before ``before``, read a page at a time between
        which searches answer. Returns the files forgotten."""
        pruned = 0
        for table in ("files", "file_failures"):
            after = 0
            while page := self.store.paths_page(table, root_str, after, _PRUNE_BATCH):
                after = page[-1][0]
                gone = [path for _, path in page if path not in live]
                forgotten = self.store.prune_older(table, root_str, gone, before)
                pruned += forgotten if table == "files" else 0
                await asyncio.sleep(0)
        return pruned

    async def _chunk_device(self, device: DeviceRequest) -> DeviceRequest | None:
        """The device the next chunk runs on, or ``None`` once indexing is paused. While a GPU
        yield lease is active, ``auto`` runs on the CPU and a ``gpu`` run holds in place,
        checking again about once a second, until the lease ends or indexing is paused."""
        while self._pause_event.is_set():
            if device == "cpu" or not await self.gpu.has_active_yield_block():
                return device
            if device == "auto":
                return "cpu"
            await asyncio.sleep(_LEASE_RECHECK_S)
        return None

    def _read_and_check_ephemeral(
        self,
        paths: Sequence[str],
        layout_id: str,
    ) -> tuple[
        dict[str, tuple[Path, bytes, str, int, int, np.ndarray]],
        list[tuple[str, Path, bytes, str, int, int]],
        dict[str, str],
    ]:
        """Read files once, check ephemeral cache by exact hashed bytes, return hits/misses."""
        entries: list[tuple[str, Path, bytes, str, int, int]] = []
        errors: dict[str, str] = {}
        for raw in paths:
            path = Path(raw).expanduser().resolve()
            try:
                lst = path.lstat()
            except OSError as exc:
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

        cached = self.store.get_ephemeral_vectors((e[3] for e in entries), layout_id)
        hits: dict[str, tuple[Path, bytes, str, int, int, np.ndarray]] = {}
        misses: list[tuple[str, Path, bytes, str, int, int]] = []
        for raw, path, raw_bytes, digest, size, mtime_ns in entries:
            vec = cached.get(digest)
            if vec is not None:
                hits[raw] = (path, raw_bytes, digest, size, mtime_ns, vec)
            else:
                misses.append((raw, path, raw_bytes, digest, size, mtime_ns))
        return hits, misses, errors

    def _pipeline_sig(self, kind: str) -> str:
        """Freshness signature beyond size and mtime: the audio pipeline for audio and video."""
        if kind in ("audio", "video"):
            return audio_pipeline_signature(self.audio_options)
        return ""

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
    ) -> bool:
        """Revalidate live root ownership and file snapshot inside SQLite's write lock.

        Shared by ``index_folders`` and ``embed_images(persist=True)`` so an older
        encode cannot overwrite metadata or evict a newer layout vector, even across
        multiple database connections or when a replacement preserves size and mtime.
        """
        width: int | None = None
        height: int | None = None
        if kind == "image":
            try:
                with Image.open(io.BytesIO(raw_bytes)) as img:
                    width, height = img.size
            except Exception:
                pass

        def _validate_snapshot() -> bool:
            if root_fd is not None:
                try:
                    live_root_fd = open_directory_fd(Path(root_path))
                except OSError:
                    return False
                try:
                    live_st = os.fstat(live_root_fd)
                    anchored_st = os.fstat(root_fd)
                finally:
                    os.close(live_root_fd)
                if (live_st.st_dev, live_st.st_ino) != (anchored_st.st_dev, anchored_st.st_ino):
                    return False
                try:
                    _, cur_digest, cur_size, cur_mtime_ns = read_regular_file_bytes(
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
                    _, cur_digest, cur_size, cur_mtime_ns = read_regular_file_bytes(
                        path,
                        root_fd=parent_fd,
                        relative_path=Path(path.name),
                    )
                except OSError:
                    return False
                finally:
                    os.close(parent_fd)
            return cur_size == size and cur_mtime_ns == mtime_ns and cur_digest == digest

        return self.store.upsert_indexed_file(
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
        hits, misses, errors_out = self._read_and_check_ephemeral(paths, layout_id)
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

    async def embed_text(
        self,
        texts: Sequence[str],
        *,
        pool: PoolMode | None = None,
        device: DeviceRequest = "auto",
    ) -> dict[str, Any]:
        """Embed text queries into the layout vector space."""
        use_pool = pool or self.default_pool
        async with self.gpu.inference_slot(device) as chosen:
            mat = await _run_in_thread_shielded(
                self.backend.encode_texts,
                texts,
                pool=use_pool,
                device=chosen,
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
    ) -> dict[str, Any]:
        """Return permanently indexed layout vectors for ``roots``."""
        use_pool = pool or self.default_pool
        layout_id = self.backend.layout_space_id(use_pool)
        rows = self.store.load_vectors(layout_space_id=layout_id, roots=roots)
        return {
            **self._layout_meta(use_pool),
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
        """Score permanently indexed files under ``roots`` against text queries."""
        use_pool = pool or self.default_pool
        layout_id = self.backend.layout_space_id(use_pool)
        rows = self.store.load_vectors(layout_space_id=layout_id, roots=roots)
        vec_map = {row.path: row.vector for row in rows}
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
        }

    async def score_texts_paths(
        self,
        *,
        paths: Sequence[str],
        texts: Sequence[str],
        pool: PoolMode | None = None,
        device: DeviceRequest = "auto",
    ) -> dict[str, Any]:
        """Score ad-hoc image paths against text queries under one inference slot."""
        use_pool = pool or self.default_pool
        layout_id = self.backend.layout_space_id(use_pool)
        hits, misses, errors_out = self._read_and_check_ephemeral(paths, layout_id)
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

        unit_rows = self.store.load_unit_vectors(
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
                    target = (
                        "video"
                        if is_visual_video[row.unit_id] and "video" in q_tokens
                        else ("general")
                    )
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

        ranked: list[SearchHit] = []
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
                SearchHit(
                    path=fts.path,
                    kind=fts.kind,
                    score=fused,
                    page=fts.page,
                    box=fts.box,
                    time_range=fts.time_range,
                    snippet=fts.snippet,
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
            excerpt = urow.text[:220].strip() if urow.text else None
            ranked.append(
                SearchHit(
                    path=urow.path,
                    kind=urow.kind,
                    score=0.85 * sem if mode == "hybrid" else sem,
                    page=urow.page,
                    box=urow.box,
                    time_range=tr,
                    snippet=excerpt,
                )
            )

        # Legacy file-level vectors without unit rows.
        fts_paths = {h.path for h in fts_hits}
        kind_by_path = {frow.path: frow.kind for frow in file_rows}
        for path, sem in sem_file_scores.items():
            if path in file_paths_with_units or path in fts_paths:
                continue
            ranked.append(
                SearchHit(
                    path=path,
                    kind=kind_by_path.get(path, "image"),
                    score=0.85 * sem if mode == "hybrid" else sem,
                    snippet=None,
                )
            )

        ranked.sort(
            key=lambda hit: (
                -hit.score,
                hit.path,
                hit.page if hit.page is not None else -1,
                hit.time_range[0] if hit.time_range is not None else -1.0,
            )
        )
        return {"mode": mode, "hits": [hit.to_dict() for hit in ranked[:max_hits]]}

    async def status(self) -> dict[str, Any]:
        """Return combined indexing, GPU lease, and backend status."""
        self._forget_ended()
        folders = self.store.list_folders()
        default_layout = self.backend.layout_space_id(self.default_pool)
        failed_paths = self.store.list_file_failures(default_layout)
        return {
            "indexing": {
                "state": self._indexing_state(),
                "indexed_files": self.store.count_indexed_files(),
                "indexed_units": self.store.count_indexed_units(),
                "counts_by_kind": self.store.counts_by_kind(),
                "failed_files": len(failed_paths),
                "failed_paths": failed_paths,
                "total_estimated": self._state.total_estimated,
                "roots": [root for root, _ in folders],
                "runs": [req.as_run() for req in self._in_state("waiting", "running")],
                "queued": [req.roots for req in self._queued],
                "requests": [req.as_dict() for req in self._requests.values()],
                "instance": self.instance,
            },
            "gpu": await self.gpu.status_dict(),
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
    ) -> BinaryResponse:
        """Return permanently indexed layout vectors as v2 binary float32 streams."""
        use_pool = pool or self.default_pool
        layout_id = self.backend.layout_space_id(use_pool)
        rows = self.store.load_vectors(layout_space_id=layout_id, roots=roots)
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
                **self._layout_meta(use_pool),
                "items": items,
                "binary_streams": descriptors,
                "total_binary_bytes": total_bytes,
            },
            streams=streams,
            total_binary_bytes=total_bytes,
            protocol_version=PROTOCOL_VERSION_V2,
        )

    def _extraction_key(self, modality: str, path: Path) -> str:
        """Canonical extraction-pipeline key distinguishing extractors for identical bytes."""
        suffix = path.suffix.lower()
        if modality == "document":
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
            opts = self.document_options
            return f"doc:{extractor}:{suffix}:{opts.max_chunk_chars}:{opts.chunk_overlap_chars}"
        if modality == "pdf":
            opts = self.document_options
            return (
                f"pdf:{suffix}:{opts.pdf_render_dpi}:{int(opts.enable_ocr)}:"
                f"{int(opts.deepseek_ocr_enabled)}:{opts.max_chunk_chars}:{opts.chunk_overlap_chars}"
            )
        if modality in ("audio", "video"):
            sig = self._pipeline_sig(modality)
            return f"{modality}:{suffix}:{sig}"
        return f"{modality}:{suffix}"

    def _cache_space_key(
        self,
        space_id: str,
        modality: str,
        *,
        pool: PoolMode,
        extraction_key: str,
    ) -> str:
        return f"{space_id}|pool={pool}|mod={modality}|ext={extraction_key}"

    async def _encode_path_checks(
        self,
        indexed_checks: Sequence[tuple[int, _PathCheck]],
        *,
        specs: dict[str, EmbeddingSpaceSpec],
        use_pool: PoolMode,
        device: DeviceRequest,
        persist: bool,
        _retry_depth: int = 0,
    ) -> tuple[dict[int, tuple[np.ndarray, int]], dict[int, tuple[str, str]], DeviceUsed]:
        """Encode validated path checks, reusing caches and respecting backend space overrides."""
        results: dict[int, tuple[np.ndarray, int]] = {}
        failures: dict[int, tuple[str, str]] = {}
        device_used: DeviceUsed = "cpu"
        if not indexed_checks:
            return results, failures, device_used

        default_layout_id = self.backend.layout_space_id(use_pool)
        encode_modality_batch = getattr(self.backend, "encode_modality_batch", None)
        encode_modality = getattr(self.backend, "encode_modality", None)

        # Group by (modality, space_id, extraction_key) for batched cache lookups.
        by_group: dict[tuple[str, str, str], list[tuple[int, _PathCheck]]] = {}
        for idx, chk in indexed_checks:
            assert chk.modality is not None and chk.resolved is not None
            spec = specs[chk.modality]
            ext_key = self._extraction_key(chk.modality, chk.resolved)
            by_group.setdefault((chk.modality, spec.space_id, ext_key), []).append((idx, chk))

        # Deduplicate encoding misses by (modality, space_id, extraction_key, sha256).
        misses_by_key: dict[tuple[str, str, str, str], list[tuple[int, _PathCheck]]] = {}
        for (modality, space_id, ext_key), group in by_group.items():
            spec = specs[modality]
            pipeline_sig = self._pipeline_sig(modality)
            cache_space = self._cache_space_key(
                space_id, modality, pool=use_pool, extraction_key=ext_key
            )
            ephemeral = (
                {}
                if persist
                else self.store.get_ephemeral_vectors_with_counts(
                    (chk.sha256 for _, chk in group if chk.sha256 is not None),
                    cache_space,
                )
            )
            for idx, chk in group:
                assert chk.resolved is not None and chk.sha256 is not None
                perm = self.store.get_file_vector_by_sha256(
                    path=str(chk.resolved),
                    layout_space_id=space_id,
                    expected_sha256=chk.sha256,
                    pipeline_sig=pipeline_sig,
                )
                if perm is not None and int(perm[0].shape[0]) == spec.dimension:
                    results[idx] = perm
                    continue
                if not persist:
                    eph = ephemeral.get(chk.sha256)
                    if eph is not None and int(eph[0].shape[0]) == spec.dimension:
                        results[idx] = eph
                        continue
                misses_by_key.setdefault((modality, space_id, ext_key, chk.sha256), []).append(
                    (idx, chk)
                )

        if not misses_by_key:
            return results, failures, device_used

        ephemeral_to_store: list[tuple[str, str, np.ndarray, int]] = []
        ephemeral_bytes = 0
        retry_checks: list[tuple[int, _PathCheck]] = []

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

        # Split unique misses into custom-modality, image, and non-image queues.
        custom_queues: dict[tuple[str, str, str], list[list[tuple[int, _PathCheck]]]] = {}
        image_queue: list[tuple[str, list[tuple[int, _PathCheck]]]] = []
        non_image_queue: list[tuple[str, list[tuple[int, _PathCheck]]]] = []

        for (modality, space_id, ext_key, _digest), group in misses_by_key.items():
            use_custom = (
                space_id != default_layout_id
                or callable(encode_modality_batch)
                or callable(encode_modality)
            )
            if use_custom and (callable(encode_modality_batch) or callable(encode_modality)):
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

        # 1) Custom modality encoders (e.g. distinct-space audio/video encoders or test stubs).
        for (modality, space_id, ext_key), groups in custom_queues.items():
            spec = specs[modality]
            cache_space = self._cache_space_key(
                space_id, modality, pool=use_pool, extraction_key=ext_key
            )
            if callable(encode_modality_batch):
                for start in range(0, len(groups), _PATH_ENCODE_BATCH_SIZE):
                    batch_groups = groups[start : start + _PATH_ENCODE_BATCH_SIZE]
                    batch_inputs: list[tuple[str, Path, bytes]] = []
                    active_groups: list[
                        tuple[
                            str,
                            list[tuple[int, _PathCheck]],
                            bytes,
                            _MediaSnapshot | None,
                            str,
                            int,
                            int,
                        ]
                    ] = []
                    batch_snaps: list[_MediaSnapshot] = []
                    try:
                        for bi, group in enumerate(batch_groups):
                            _, rep = group[0]
                            assert rep.resolved is not None
                            key = str(bi)
                            try:
                                if modality in ("audio", "video"):
                                    snap = await _run_in_thread_shielded(
                                        _create_stable_media_snapshot, rep.resolved
                                    )
                                    batch_snaps.append(snap)
                                    raw_b = b""
                                    decode_path = snap.decode_path
                                    new_digest, new_size, new_mtime = (
                                        snap.sha256,
                                        snap.size,
                                        snap.mtime_ns,
                                    )
                                else:
                                    snap = None
                                    (
                                        raw_b,
                                        new_digest,
                                        new_size,
                                        new_mtime,
                                    ) = await _run_in_thread_shielded(
                                        read_regular_file_bytes, rep.resolved
                                    )
                                    decode_path = rep.resolved
                            except FileNotFoundError as exc:
                                _fail_rep_and_requeue_others(
                                    group, rep.resolved, "missing", str(exc)
                                )
                                continue
                            except OSError as exc:
                                _fail_rep_and_requeue_others(group, rep.resolved, "error", str(exc))
                                continue
                            batch_inputs.append((key, decode_path, raw_b))
                            active_groups.append(
                                (key, group, raw_b, snap, new_digest, new_size, new_mtime)
                            )
                        if not batch_inputs:
                            continue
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
                        if batch_result is None:
                            if space_id != default_layout_id:
                                for _, group, _, _, _, _, _ in active_groups:
                                    for idx, _ in group:
                                        failures[idx] = (
                                            "error",
                                            f"Custom encoder returned no result for modality "
                                            f"{modality!r} in space {space_id!r}",
                                        )
                            else:
                                target_queue = (
                                    image_queue if modality == "image" else non_image_queue
                                )
                                target_queue.extend(
                                    (ext_key, group) for _, group, _, _, _, _, _ in active_groups
                                )
                            continue
                        encoded_map, err_map = batch_result
                        for (
                            key,
                            group,
                            raw_b,
                            snap,
                            new_digest,
                            new_size,
                            new_mtime,
                        ) in active_groups:
                            _, rep = group[0]
                            assert rep.resolved is not None
                            if snap is not None:
                                try:
                                    await _run_in_thread_shielded(snap.verify_unchanged)
                                except OSError as exc:
                                    _fail_rep_and_requeue_others(
                                        group, rep.resolved, "error", str(exc)
                                    )
                                    continue
                            if key in err_map:
                                _fail_rep_and_requeue_others(
                                    group, rep.resolved, "error", str(err_map[key])
                                )
                                continue
                            entry = encoded_map.get(key)
                            if entry is None:
                                _fail_rep_and_requeue_others(
                                    group, rep.resolved, "error", "Backend returned no vector"
                                )
                                continue
                            if isinstance(entry, tuple):
                                vec, units = entry
                                unit_count = max(1, len(units))
                            else:
                                vec = entry
                                units = []
                                unit_count = 1
                            vec_f32 = np.asarray(vec, dtype=np.float32)
                            if vec_f32.ndim != 1 or int(vec_f32.shape[0]) != spec.dimension:
                                _fail_rep_and_requeue_others(
                                    group,
                                    rep.resolved,
                                    "error",
                                    f"Vector dim mismatch: expected {spec.dimension}, "
                                    f"got {vec_f32.shape}",
                                )
                                continue
                            matched = await _verify_group(
                                group, rep.resolved, new_digest, new_size, new_mtime
                            )
                            if not matched:
                                continue
                            _stage_ephemeral(new_digest, cache_space, vec_f32, unit_count)
                            source_unit_path = (
                                snap.decode_path if snap is not None else rep.resolved
                            )
                            for idx, chk in matched:
                                results[idx] = (vec_f32, unit_count)
                                if persist:
                                    self._admit()
                                    assert chk.resolved is not None and chk.sha256 is not None
                                    root_path = self.store.resolve_root_for_path(chk.resolved)
                                    p_units = _rebind_units(units, source_unit_path, chk.resolved)
                                    if not p_units:
                                        p_units = [
                                            UnitRecord(
                                                unit_id=f"{chk.resolved}#{modality}=0",
                                                kind=modality,
                                                unit_index=0,
                                                vector=vec_f32,
                                            )
                                        ]
                                    self._commit_indexed_file(
                                        path=chk.resolved,
                                        root_path=root_path,
                                        raw_bytes=raw_b,
                                        digest=chk.sha256,
                                        size=chk.size,
                                        mtime_ns=chk.mtime_ns,
                                        kind=modality,
                                        layout_id=space_id,
                                        vec=vec_f32,
                                        units=p_units,
                                    )
                    finally:
                        for s in batch_snaps:
                            s.close()
            else:
                assert callable(encode_modality)
                for group in groups:
                    _, rep = group[0]
                    assert rep.resolved is not None
                    snap = None
                    try:
                        try:
                            if modality in ("audio", "video"):
                                snap = await _run_in_thread_shielded(
                                    _create_stable_media_snapshot, rep.resolved
                                )
                                raw_b = b""
                                decode_path = snap.decode_path
                                new_digest, new_size, new_mtime = (
                                    snap.sha256,
                                    snap.size,
                                    snap.mtime_ns,
                                )
                            else:
                                (
                                    raw_b,
                                    new_digest,
                                    new_size,
                                    new_mtime,
                                ) = await _run_in_thread_shielded(
                                    read_regular_file_bytes, rep.resolved
                                )
                                decode_path = rep.resolved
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
                                    decode_path,
                                    raw_b,
                                    pool=use_pool,
                                    device=chosen,
                                )
                        except ProtocolError:
                            raise
                        except Exception as exc:
                            _fail_rep_and_requeue_others(group, rep.resolved, "error", str(exc))
                            continue
                        if out is None:
                            if space_id != default_layout_id:
                                for idx, _ in group:
                                    failures[idx] = (
                                        "error",
                                        f"Custom encoder returned no result for modality "
                                        f"{modality!r} in space {space_id!r}",
                                    )
                            elif modality == "image":
                                image_queue.append((ext_key, group))
                            else:
                                non_image_queue.append((ext_key, group))
                            continue
                        if snap is not None:
                            try:
                                await _run_in_thread_shielded(snap.verify_unchanged)
                            except OSError as exc:
                                _fail_rep_and_requeue_others(group, rep.resolved, "error", str(exc))
                                continue
                        vec, units = out
                        vec_f32 = np.asarray(vec, dtype=np.float32)
                        if vec_f32.ndim != 1 or int(vec_f32.shape[0]) != spec.dimension:
                            _fail_rep_and_requeue_others(
                                group,
                                rep.resolved,
                                "error",
                                f"Vector dim mismatch: expected {spec.dimension}, "
                                f"got {vec_f32.shape}",
                            )
                            continue
                        unit_count = max(1, len(units))
                        matched = await _verify_group(
                            group, rep.resolved, new_digest, new_size, new_mtime
                        )
                        if not matched:
                            continue
                        _stage_ephemeral(new_digest, cache_space, vec_f32, unit_count)
                        for idx, chk in matched:
                            results[idx] = (vec_f32, unit_count)
                            if persist:
                                self._admit()
                                assert chk.resolved is not None and chk.sha256 is not None
                                root_path = self.store.resolve_root_for_path(chk.resolved)
                                p_units = _rebind_units(units, decode_path, chk.resolved)
                                if not p_units:
                                    p_units = [
                                        UnitRecord(
                                            unit_id=f"{chk.resolved}#{modality}=0",
                                            kind=modality,
                                            unit_index=0,
                                            vector=vec_f32,
                                        )
                                    ]
                                self._commit_indexed_file(
                                    path=chk.resolved,
                                    root_path=root_path,
                                    raw_bytes=raw_b,
                                    digest=chk.sha256,
                                    size=chk.size,
                                    mtime_ns=chk.mtime_ns,
                                    kind=modality,
                                    layout_id=space_id,
                                    vec=vec_f32,
                                    units=p_units,
                                )
                    finally:
                        if snap is not None:
                            snap.close()

        # 2) Standard image batch encoding.
        if image_queue:
            img_spec = specs["image"]
            for start in range(0, len(image_queue), _PATH_ENCODE_BATCH_SIZE):
                batch_entries = image_queue[start : start + _PATH_ENCODE_BATCH_SIZE]
                batch_items: list[tuple[str, bytes]] = []
                active: list[
                    tuple[str, str, list[tuple[int, _PathCheck]], bytes, str, int, int]
                ] = []
                for bi, (ext_key, group) in enumerate(batch_entries):
                    _, rep = group[0]
                    assert rep.resolved is not None
                    key = str(bi)
                    try:
                        raw_b, new_digest, new_size, new_mtime = await _run_in_thread_shielded(
                            read_regular_file_bytes, rep.resolved
                        )
                    except FileNotFoundError as exc:
                        _fail_rep_and_requeue_others(group, rep.resolved, "missing", str(exc))
                        continue
                    except OSError as exc:
                        _fail_rep_and_requeue_others(group, rep.resolved, "error", str(exc))
                        continue
                    batch_items.append((key, raw_b))
                    active.append((key, ext_key, group, raw_b, new_digest, new_size, new_mtime))
                if not batch_items:
                    continue
                async with self.gpu.inference_slot(device) as chosen:
                    device_used = chosen
                    encoded, enc_errors = await _run_in_thread_shielded(
                        self.backend.encode_image_bytes,
                        batch_items,
                        pool=use_pool,
                        device=chosen,
                    )
                    image_mvs = (
                        await _run_in_thread_shielded(
                            _image_multi_vectors,
                            self.backend,
                            [raw_b for _, raw_b in batch_items],
                            chosen,
                        )
                        if persist
                        else [None] * len(batch_items)
                    )
                for (
                    key,
                    ext_key,
                    group,
                    raw_b,
                    new_digest,
                    new_size,
                    new_mtime,
                ), mv in zip(active, image_mvs, strict=True):
                    _, rep = group[0]
                    assert rep.resolved is not None
                    if key in enc_errors:
                        _fail_rep_and_requeue_others(group, rep.resolved, "error", enc_errors[key])
                        continue
                    vec = encoded.get(key)
                    if vec is None:
                        _fail_rep_and_requeue_others(
                            group, rep.resolved, "error", "Backend returned no vector"
                        )
                        continue
                    vec_f32 = np.asarray(vec, dtype=np.float32)
                    matched = await _verify_group(
                        group, rep.resolved, new_digest, new_size, new_mtime
                    )
                    if not matched:
                        continue
                    img_cache_space = self._cache_space_key(
                        img_spec.space_id, "image", pool=use_pool, extraction_key=ext_key
                    )
                    _stage_ephemeral(new_digest, img_cache_space, vec_f32, 1)
                    ocr_unit = (
                        await _run_in_thread_shielded(
                            extract_image_ocr_unit, raw_b, options=self.document_options
                        )
                        if persist
                        else None
                    )
                    for idx, chk in matched:
                        results[idx] = (vec_f32, 1)
                        if persist:
                            self._admit()
                            assert chk.resolved is not None and chk.sha256 is not None
                            assert ocr_unit is not None
                            path_str = str(chk.resolved)
                            root_path = self.store.resolve_root_for_path(chk.resolved)
                            units = [
                                UnitRecord(
                                    unit_id=f"{path_str}#image=0",
                                    kind="image",
                                    unit_index=0,
                                    box=ocr_unit.box,
                                    char_start=ocr_unit.char_start,
                                    char_end=ocr_unit.char_end,
                                    text=ocr_unit.text,
                                    vector=vec_f32,
                                    multi_vector=mv,
                                )
                            ]
                            self._commit_indexed_file(
                                path=chk.resolved,
                                root_path=root_path,
                                raw_bytes=raw_b,
                                digest=chk.sha256,
                                size=chk.size,
                                mtime_ns=chk.mtime_ns,
                                kind="image",
                                layout_id=img_spec.space_id,
                                vec=vec_f32,
                                units=units,
                            )

        # 3) Standard non-image modalities (pdf, document, audio, video).
        for ext_key, group in non_image_queue:
            _, rep = group[0]
            assert rep.resolved is not None and rep.modality is not None
            modality = rep.modality
            spec = specs[modality]
            cache_space = self._cache_space_key(
                spec.space_id, modality, pool=use_pool, extraction_key=ext_key
            )
            snap = None
            try:
                try:
                    if modality in ("audio", "video"):
                        snap = await _run_in_thread_shielded(
                            _create_stable_media_snapshot, rep.resolved
                        )
                        raw_b = b""
                        decode_target = snap.decode_path
                        new_digest, new_size, new_mtime = snap.sha256, snap.size, snap.mtime_ns
                    else:
                        raw_b, new_digest, new_size, new_mtime = await _run_in_thread_shielded(
                            read_regular_file_bytes, rep.resolved
                        )
                        decode_target = rep.resolved
                except FileNotFoundError as exc:
                    _fail_rep_and_requeue_others(group, rep.resolved, "missing", str(exc))
                    continue
                except OSError as exc:
                    _fail_rep_and_requeue_others(group, rep.resolved, "error", str(exc))
                    continue

                root_path = self.store.resolve_root_for_path(rep.resolved)
                try:
                    async with self.gpu.inference_slot(
                        device, with_audio=modality in ("audio", "video")
                    ) as chosen:
                        device_used = chosen
                        file_vec, unit_records = await self._build_non_image_units(
                            path=rep.resolved,
                            root_str=root_path,
                            kind=modality,
                            raw_bytes=raw_b,
                            use_pool=use_pool,
                            device_used=chosen,
                            deepseek_ocr=False,
                            decode_path=decode_target,
                            strict_decode=True,
                        )
                except ProtocolError:
                    raise
                except Exception as exc:
                    _fail_rep_and_requeue_others(group, rep.resolved, "error", str(exc))
                    continue

                if snap is not None:
                    try:
                        await _run_in_thread_shielded(snap.verify_unchanged)
                    except OSError as exc:
                        _fail_rep_and_requeue_others(group, rep.resolved, "error", str(exc))
                        continue

                vec_f32 = np.asarray(file_vec, dtype=np.float32)
                unit_count = max(1, len(unit_records))
                matched = await _verify_group(group, rep.resolved, new_digest, new_size, new_mtime)
                if not matched:
                    continue
                _stage_ephemeral(new_digest, cache_space, vec_f32, unit_count)
                for idx, chk in matched:
                    results[idx] = (vec_f32, unit_count)
                    if persist:
                        self._admit()
                        assert chk.resolved is not None and chk.sha256 is not None
                        p_root = self.store.resolve_root_for_path(chk.resolved)
                        p_units = _rebind_units(unit_records, rep.resolved, chk.resolved)
                        self._commit_indexed_file(
                            path=chk.resolved,
                            root_path=p_root,
                            raw_bytes=raw_b,
                            digest=chk.sha256,
                            size=chk.size,
                            mtime_ns=chk.mtime_ns,
                            kind=modality,
                            layout_id=spec.space_id,
                            vec=vec_f32,
                            units=p_units,
                        )
            finally:
                if snap is not None:
                    snap.close()

        if ephemeral_to_store:
            self.store.put_ephemeral_vectors(ephemeral_to_store)

        if retry_checks:
            if _retry_depth < 1:
                retry_res, retry_fail, retry_dev = await self._encode_path_checks(
                    retry_checks,
                    specs=specs,
                    use_pool=use_pool,
                    device=device,
                    persist=persist,
                    _retry_depth=_retry_depth + 1,
                )
                results.update(retry_res)
                failures.update(retry_fail)
                if retry_dev == "gpu":
                    device_used = "gpu"
            else:
                for idx, _ in retry_checks:
                    failures[idx] = ("error", "File changed during encoding")

        return results, failures, device_used

    async def embed_paths(
        self,
        paths: Sequence[str],
        *,
        persist: bool = False,
        device: DeviceRequest = "auto",
        pool: PoolMode | None = None,
        known_digests: dict[str, str] | None = None,
        binary: bool = False,
        max_json_bytes: int = MAX_JSON_RESPONSE_BYTES,
    ) -> dict[str, Any] | BinaryResponse:
        """Embed mixed-modality paths with SHA-256 change detection and optional binary output."""
        self._admit()
        self.gpu.validate_device_capability(device)
        use_pool = pool or self.default_pool
        specs = self.embedding_space_specs(use_pool)
        digests_map = known_digests or {}

        checks = await _run_in_thread_shielded(_inspect_and_hash_paths, list(paths))

        to_encode: list[tuple[int, _PathCheck]] = []
        unchanged_indices: set[int] = set()
        for idx, chk in enumerate(checks):
            if chk.status != "ok":
                continue
            assert chk.resolved is not None and chk.sha256 is not None
            known = _lookup_known_digest(digests_map, chk.raw, chk.resolved)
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

        running_json_bytes = 0
        if not binary:
            # Conservative envelope + float text pre-check before allocating Python float lists.
            base_envelope_bytes = (
                len(
                    json.dumps(
                        {
                            "protocol_version": PROTOCOL_VERSION_V2,
                            "ok": True,
                            "device_used": device_used,
                            "items": [],
                            "binary_streams": [],
                            "total_binary_bytes": 0,
                        },
                        separators=(",", ":"),
                    ).encode("utf-8")
                )
                + 1
            )
            min_meta_bytes = sum(110 + len(chk.raw.encode("utf-8")) for chk in checks)
            min_vec_bytes = sum(int(vec.size) * 4 for vec, _ in encoded_map.values())
            if base_envelope_bytes + min_meta_bytes + min_vec_bytes > max_json_bytes:
                raise ProtocolError(
                    "response_too_large",
                    f"Inline JSON vector response would exceed {max_json_bytes} bytes; "
                    're-run with "binary": true to stream raw float32 vectors.',
                )
            running_json_bytes = base_envelope_bytes

        def _append_inline_item(item_obj: dict[str, Any]) -> None:
            nonlocal running_json_bytes
            item_bytes = len(json.dumps(item_obj, separators=(",", ":")).encode("utf-8"))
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

            vec, unit_count = encoded_map[idx]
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
        known_digests: dict[str, str] | None = None,
        persist: bool = False,
    ) -> dict[str, Any]:
        """Score mixed-modality paths against text queries, rejecting incompatible spaces."""
        self._admit()
        self.gpu.validate_device_capability(device)
        use_pool = pool or self.default_pool
        specs = self.embedding_space_specs(use_pool)
        text_spec = specs["text"]
        digests_map = known_digests or {}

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
            known = _lookup_known_digest(digests_map, chk.raw, chk.resolved)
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
                vec_map = {str(idx): vec for idx, (vec, _) in encoded_map.items()}
                async with self.gpu.inference_slot(device) as chosen:
                    device_used = chosen
                    scoring_mode, raw_scores = await _run_in_thread_shielded(
                        self.backend.score_texts_against_vectors,
                        vec_map,
                        list(queries),
                        pool=use_pool,
                        device=chosen,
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
        searchable: list[_PathCheck] = []
        for chk in checks:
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
            searchable.append(chk)

        device_used: DeviceUsed = "cpu"
        if not searchable or not query.strip():
            return {
                "query": query,
                "query_space_id": text_spec.space_id,
                "device_used": device_used,
                "hits": [],
                "statuses": statuses,
            }

        # Collect per-file units: (check, list[UnitRecord | UnitVectorRow]).
        extracted_files: list[tuple[_PathCheck, list[UnitRecord | UnitVectorRow]]] = []
        raw_image_bytes: dict[Path, bytes] = {}
        default_layout_id = self.backend.layout_space_id(use_pool)
        localize_image_fn = getattr(self.backend, "localize_image", None)
        encode_modality_fn = getattr(self.backend, "encode_modality", None)

        for chk in searchable:
            assert chk.resolved is not None and chk.modality is not None and chk.sha256 is not None
            modality = chk.modality
            spec = specs[modality]
            pipeline_sig = self._pipeline_sig(modality)
            stored_units = self.store.load_units_for_file(
                path=str(chk.resolved),
                layout_space_id=spec.space_id,
                expected_sha256=chk.sha256,
                pipeline_sig=pipeline_sig,
            )
            if stored_units:
                if (
                    modality == "image"
                    and callable(localize_image_fn)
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
                extracted_files.append((chk, list(stored_units)))
                continue

            snap: _MediaSnapshot | None = None
            try:
                try:
                    if modality in ("audio", "video"):
                        snap = await _run_in_thread_shielded(
                            _create_stable_media_snapshot, chk.resolved
                        )
                        raw_b = b""
                        decode_target = snap.decode_path
                        chk.sha256 = snap.sha256
                        chk.size = snap.size
                        chk.mtime_ns = snap.mtime_ns
                    else:
                        raw_b, new_digest, new_size, new_mtime = await _run_in_thread_shielded(
                            read_regular_file_bytes, chk.resolved
                        )
                        decode_target = chk.resolved
                        chk.sha256 = new_digest
                        chk.size = new_size
                        chk.mtime_ns = new_mtime
                except FileNotFoundError as exc:
                    statuses.append(
                        {
                            "path": chk.raw,
                            "modality": modality,
                            "space_id": spec.space_id,
                            "status": "missing",
                            "sha256": chk.sha256,
                            "error": str(exc),
                        }
                    )
                    continue
                except OSError as exc:
                    statuses.append(
                        {
                            "path": chk.raw,
                            "modality": modality,
                            "space_id": spec.space_id,
                            "status": "error",
                            "sha256": chk.sha256,
                            "error": str(exc),
                        }
                    )
                    continue

                custom_handled = False
                if callable(encode_modality_fn):
                    try:
                        async with self.gpu.inference_slot(
                            device, with_audio=modality in ("audio", "video")
                        ) as chosen:
                            device_used = chosen
                            custom_out = await _run_in_thread_shielded(
                                encode_modality_fn,
                                modality,
                                decode_target,
                                raw_b,
                                pool=use_pool,
                                device=chosen,
                            )
                    except ProtocolError:
                        raise
                    except Exception as exc:
                        statuses.append(
                            {
                                "path": chk.raw,
                                "modality": modality,
                                "space_id": spec.space_id,
                                "status": "error",
                                "sha256": chk.sha256,
                                "error": str(exc),
                            }
                        )
                        continue
                    if custom_out is not None:
                        if snap is not None:
                            try:
                                await _run_in_thread_shielded(snap.verify_unchanged)
                            except OSError as exc:
                                statuses.append(
                                    {
                                        "path": chk.raw,
                                        "modality": modality,
                                        "space_id": spec.space_id,
                                        "status": "error",
                                        "sha256": chk.sha256,
                                        "error": str(exc),
                                    }
                                )
                                continue
                        file_vec, custom_units = custom_out
                        rebound = _rebind_units(custom_units, decode_target, chk.resolved)
                        units_list = rebound or [
                            UnitRecord(
                                unit_id=f"{chk.resolved}#{modality}=0",
                                kind=modality,
                                unit_index=0,
                                vector=np.asarray(file_vec, dtype=np.float32),
                            )
                        ]
                        if persist:
                            self._admit()
                            root_path = self.store.resolve_root_for_path(chk.resolved)
                            self._commit_indexed_file(
                                path=chk.resolved,
                                root_path=root_path,
                                raw_bytes=raw_b,
                                digest=chk.sha256,
                                size=chk.size,
                                mtime_ns=chk.mtime_ns,
                                kind=modality,
                                layout_id=spec.space_id,
                                vec=np.asarray(file_vec, dtype=np.float32),
                                units=units_list,
                            )
                        extracted_files.append((chk, list(units_list)))
                        custom_handled = True

                if custom_handled:
                    continue

                if spec.space_id != default_layout_id:
                    statuses.append(
                        {
                            "path": chk.raw,
                            "modality": modality,
                            "space_id": spec.space_id,
                            "status": "error",
                            "sha256": chk.sha256,
                            "error": (
                                f"Custom encoder returned no result for modality {modality!r} "
                                f"in space {spec.space_id!r}"
                            ),
                        }
                    )
                    continue

                if modality == "image":
                    try:
                        async with self.gpu.inference_slot(device) as chosen:
                            device_used = chosen
                            encoded, enc_errors = await _run_in_thread_shielded(
                                self.backend.encode_image_bytes,
                                [(chk.raw, raw_b)],
                                pool=use_pool,
                                device=chosen,
                            )
                            if chk.raw in enc_errors or chk.raw not in encoded:
                                raise RuntimeError(
                                    enc_errors.get(chk.raw, "Failed to encode image")
                                )
                            vec = encoded[chk.raw]
                            mv_list = await _run_in_thread_shielded(
                                _image_multi_vectors, self.backend, [raw_b], chosen
                            )
                            ocr_unit = await _run_in_thread_shielded(
                                extract_image_ocr_unit, raw_b, options=self.document_options
                            )
                    except ProtocolError:
                        raise
                    except Exception as exc:
                        statuses.append(
                            {
                                "path": chk.raw,
                                "modality": modality,
                                "space_id": spec.space_id,
                                "status": "error",
                                "sha256": chk.sha256,
                                "error": str(exc),
                            }
                        )
                        continue

                    # Persist only query-independent provenance (OCR box); dynamic query
                    # localization boxes are computed per search query below.
                    img_unit = UnitRecord(
                        unit_id=f"{chk.resolved}#image=0",
                        kind="image",
                        unit_index=0,
                        box=ocr_unit.box,
                        char_start=ocr_unit.char_start,
                        char_end=ocr_unit.char_end,
                        text=ocr_unit.text,
                        vector=vec,
                        multi_vector=mv_list[0],
                    )
                    if ocr_unit.box is None and callable(localize_image_fn):
                        raw_image_bytes[chk.resolved] = raw_b
                    if persist:
                        self._admit()
                        root_path = self.store.resolve_root_for_path(chk.resolved)
                        self._commit_indexed_file(
                            path=chk.resolved,
                            root_path=root_path,
                            raw_bytes=raw_b,
                            digest=chk.sha256,
                            size=chk.size,
                            mtime_ns=chk.mtime_ns,
                            kind="image",
                            layout_id=spec.space_id,
                            vec=vec,
                            units=[img_unit],
                        )
                    extracted_files.append((chk, [img_unit]))
                else:
                    root_path = self.store.resolve_root_for_path(chk.resolved)
                    try:
                        async with self.gpu.inference_slot(
                            device, with_audio=modality in ("audio", "video")
                        ) as chosen:
                            device_used = chosen
                            file_vec, unit_records = await self._build_non_image_units(
                                path=chk.resolved,
                                root_str=root_path,
                                kind=modality,
                                raw_bytes=raw_b,
                                use_pool=use_pool,
                                device_used=chosen,
                                deepseek_ocr=False,
                                decode_path=decode_target,
                                strict_decode=True,
                            )
                    except ProtocolError:
                        raise
                    except Exception as exc:
                        statuses.append(
                            {
                                "path": chk.raw,
                                "modality": modality,
                                "space_id": spec.space_id,
                                "status": "error",
                                "sha256": chk.sha256,
                                "error": str(exc),
                            }
                        )
                        continue
                    if snap is not None:
                        try:
                            await _run_in_thread_shielded(snap.verify_unchanged)
                        except OSError as exc:
                            statuses.append(
                                {
                                    "path": chk.raw,
                                    "modality": modality,
                                    "space_id": spec.space_id,
                                    "status": "error",
                                    "sha256": chk.sha256,
                                    "error": str(exc),
                                }
                            )
                            continue
                    if persist:
                        self._admit()
                        self._commit_indexed_file(
                            path=chk.resolved,
                            root_path=root_path,
                            raw_bytes=raw_b,
                            digest=chk.sha256,
                            size=chk.size,
                            mtime_ns=chk.mtime_ns,
                            kind=modality,
                            layout_id=spec.space_id,
                            vec=file_vec,
                            units=unit_records,
                        )
                    extracted_files.append((chk, list(unit_records)))
            finally:
                if snap is not None:
                    snap.close()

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
                    dynamic_image_boxes[img_path] = await _run_in_thread_shielded(
                        localize_image_fn, img_raw, query, device=chosen
                    )
        q_vec = q_mat[0]

        hits: list[V2SearchHit] = []
        for chk, units in extracted_files:
            assert chk.resolved is not None and chk.modality is not None and chk.sha256 is not None
            spec = specs[chk.modality]
            filename = chk.resolved.name
            stem = chk.resolved.stem
            for u in units:
                sem_score = 0.0
                mv_rec: MultiVectorRecord | None = None
                if isinstance(u, UnitRecord):
                    mv_rec = u.multi_vector
                elif u.multi_vector_blob is not None:
                    mv_rec = MultiVectorRecord.from_bytes(u.multi_vector_blob, dim=u.dim)

                if mv_rec is not None and q_tokens:
                    target = (
                        "video"
                        if _VISUAL_VIDEO_UNIT.search(u.unit_id) and "video" in q_tokens
                        else "general"
                    )
                    tokens, weights = q_tokens.get(target, q_tokens["general"])
                    doc_centroids = mv_rec.dequantized_centroids()
                    if weights is not None:
                        sem_score = gated_noise_floor_maxsim(tokens, weights, doc_centroids)
                    else:
                        sem_score = normalized_maxsim(tokens, doc_centroids)
                elif u.vector is not None:
                    cos = float(np.dot(np.asarray(u.vector, dtype=np.float32), q_vec))
                    sem_score = max(0.0, min(1.0, (cos + 1.0) * 0.5))

                lex_score, snippet = _lexical_match_and_snippet(
                    query,
                    filename=filename,
                    stem=stem,
                    text=u.text,
                    transcript=u.transcript,
                    caption=u.caption,
                )
                if lex_score >= 0.999:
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
