"""Incremental image-folder indexer and hybrid search coordinator."""

from __future__ import annotations

import asyncio
import io
import os
import stat
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from media_index.backend import EmbeddingBackend, open_directory_fd, read_regular_file_bytes
from media_index.gpu_manager import GpuResourceManager
from media_index.protocol import DeviceRequest, DeviceUsed, PoolMode, SearchHit
from media_index.store import (
    MediaIndexStore,
    is_skipped_dir,
    is_supported_image,
)

ESTIMATED_SECONDS_PER_IMAGE = 0.04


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

    state: str = "idle"  # "idle" | "running" | "paused"
    total_estimated: int = 0
    processed_in_run: int = 0


@dataclass(frozen=True, slots=True)
class _PausedIndexJob:
    """Parameters of an indexing run paused before completion."""

    roots: tuple[str, ...]
    excludes: tuple[str, ...]
    steps: int | None
    batch_size: int
    pool: PoolMode
    device: DeviceRequest


def _discover_images_anchored(
    resolved_root: Path,
    root_fd: int,
    excludes: Sequence[str] = (),
) -> tuple[list[tuple[Path, Path, int, int]], bool]:
    """Walk an already-opened verified root directory descriptor without following symlinks.

    Returns ``([(abs_path, rel_path, size, mtime_ns), ...], scan_complete)``.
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
    found: list[tuple[Path, Path, int, int]] = []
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
            if not is_supported_image(abs_path):
                continue
            found.append((abs_path, rel_path, st.st_size, st.st_mtime_ns))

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


def discover_images(root: Path, excludes: Sequence[str] = ()) -> tuple[list[Path], bool]:
    """Walk ``root`` yielding safe regular images and whether the scan completed cleanly.

    Anchors traversal to a single verified root directory descriptor opened
    without following symlinks, rejecting symlinks and special files.
    """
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


class MediaIndexer:
    """Coordinates incremental image indexing, ad-hoc embedding, and hybrid search."""

    def __init__(
        self,
        *,
        store: MediaIndexStore,
        backend: EmbeddingBackend,
        gpu: GpuResourceManager,
        default_pool: PoolMode = "mean",
    ) -> None:
        self.store = store
        self.backend = backend
        self.gpu = gpu
        self.default_pool: PoolMode = default_pool
        self._state = IndexingState()
        self._pause_event = asyncio.Event()
        self._pause_event.set()
        self._paused_jobs: list[_PausedIndexJob] = []
        self._active_index_runs = 0
        self._control_barrier: Callable[[], Awaitable[None]] | None = None

    def set_control_barrier(self, barrier: Callable[[], Awaitable[None]] | None) -> None:
        """Register an async boundary hook that services pending control RPCs."""
        self._control_barrier = barrier

    def _enqueue_paused_job(self, job: _PausedIndexJob, *, front: bool = False) -> None:
        """Retain a paused indexing continuation without overwriting other jobs."""
        if job in self._paused_jobs:
            if front:
                self._paused_jobs.remove(job)
                self._paused_jobs.insert(0, job)
            return
        if front:
            self._paused_jobs.insert(0, job)
        else:
            self._paused_jobs.append(job)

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
        self._state.state = "paused"
        return {"state": self._state.state}

    async def resume(self) -> dict[str, Any]:
        """Resume indexing; continues all interrupted jobs from their last committed file."""
        self._pause_event.set()
        if self._state.state == "paused":
            self._state.state = "idle"
        if not self._paused_jobs:
            return {"state": self._state.state, "resumed": False}

        total_indexed = 0
        total_skipped = 0
        total_pruned = 0
        total_remaining = 0
        merged_errors: dict[str, str] = {}
        last_meta = self._layout_meta(self.default_pool)
        final_state = "idle"

        while self._paused_jobs:
            job = self._paused_jobs.pop(0)
            res = await self.index_folders(
                job.roots,
                excludes=job.excludes,
                steps=job.steps,
                batch_size=job.batch_size,
                pool=job.pool,
                device=job.device,
                _requeue_front=True,
            )
            last_meta = {
                "layout_space_id": res["layout_space_id"],
                "model_id": res["model_id"],
                "dim": res["dim"],
            }
            total_indexed += int(res["indexed"])
            total_skipped += int(res["skipped"])
            total_pruned += int(res["pruned"])
            merged_errors.update(res["errors"])
            final_state = str(res["state"])
            if final_state == "paused":
                total_remaining += int(res["remaining"])
                break

        return {
            "state": final_state,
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

    def estimate(
        self,
        roots: Sequence[str],
        excludes: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Count discoverable images under ``roots`` and estimate indexing duration."""
        total = 0
        for raw_root in roots:
            found, _ = discover_images(Path(raw_root), excludes=excludes)
            total += len(found)
        self._state.total_estimated = total
        return {
            "counts": {"image": total},
            "total_files": total,
            "estimated_seconds": round(total * ESTIMATED_SECONDS_PER_IMAGE, 2),
        }

    async def index_folders(
        self,
        roots: Sequence[str],
        *,
        excludes: Sequence[str] = (),
        steps: int | None = None,
        batch_size: int = 32,
        pool: PoolMode | None = None,
        device: DeviceRequest = "auto",
        _requeue_front: bool = False,
    ) -> dict[str, Any]:
        """Incrementally index image folders, committing progress per file."""
        use_pool = pool or self.default_pool
        layout_id = self.backend.layout_space_id(use_pool)
        batch_limit = max(1, int(batch_size))
        max_steps = None if steps is None else max(1, int(steps))

        if not self._pause_event.is_set():
            self._state.state = "paused"
            self._enqueue_paused_job(
                _PausedIndexJob(
                    roots=tuple(roots),
                    excludes=tuple(excludes),
                    steps=max_steps,
                    batch_size=batch_limit,
                    pool=use_pool,
                    device=device,
                ),
                front=_requeue_front,
            )
            return {
                "state": "paused",
                **self._layout_meta(use_pool),
                "indexed": 0,
                "skipped": 0,
                "pruned": 0,
                "failed": 0,
                "failed_files": self.store.count_failed_files(layout_id),
                "remaining": 0,
                "errors": {},
            }

        self._active_index_runs += 1
        self._state.state = "running"
        pending: list[tuple[str, Path, Path, int, int]] = []
        skipped = 0
        pruned = 0
        root_fds: dict[str, int] = {}

        try:
            for raw_root in roots:
                resolved_root = Path(raw_root).expanduser().resolve()
                root_str = str(resolved_root)
                if root_str not in root_fds:
                    try:
                        root_fds[root_str] = open_directory_fd(resolved_root)
                    except OSError:
                        continue
                self.store.upsert_folder(root_str, excludes=excludes)
                discovered, scan_complete = _discover_images_anchored(
                    resolved_root, root_fds[root_str], excludes=excludes
                )
                if scan_complete:
                    live_set = {str(abs_path) for abs_path, _, _, _ in discovered}
                    pruned += self.store.prune_missing_under_root(root_str, live_set)
                for img_path, rel_path, st_size, st_mtime_ns in discovered:
                    path_str = str(img_path)
                    existing = self.store.get_file_meta(path_str, layout_id)
                    if (
                        existing is not None
                        and existing.size == st_size
                        and existing.mtime_ns == st_mtime_ns
                    ):
                        skipped += 1
                        continue
                    failed = self.store.get_file_failure(path_str, layout_id)
                    if (
                        failed is not None
                        and failed.size == st_size
                        and failed.mtime_ns == st_mtime_ns
                    ):
                        skipped += 1
                        continue
                    pending.append((root_str, img_path, rel_path, st_size, st_mtime_ns))

            self._state.total_estimated = skipped + len(pending)
            indexed = 0
            errors: dict[str, str] = {}
            steps_done = 0
            cursor = 0
            paused_mid_run = False

            while cursor < len(pending):
                if not self._pause_event.is_set():
                    self._state.state = "paused"
                    paused_mid_run = True
                    break
                if await self.gpu.has_active_yield_block() and device != "cpu":
                    if device == "gpu":
                        self._state.state = "paused"
                        paused_mid_run = True
                        break
                    effective_req: DeviceRequest = "cpu"
                else:
                    effective_req = device

                chunk = pending[cursor : cursor + batch_limit]
                read_items: list[tuple[str, str, Path, Path, bytes, str, int, int]] = []
                read_failures = 0
                for root_str, img_path, rel_path, st_size, st_mtime_ns in chunk:
                    path_str = str(img_path)
                    try:
                        raw_bytes, digest, real_size, real_mtime = read_regular_file_bytes(
                            img_path,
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
                            )
                        read_failures += 1
                        continue
                    read_items.append(
                        (
                            root_str,
                            path_str,
                            img_path,
                            rel_path,
                            raw_bytes,
                            digest,
                            real_size,
                            real_mtime,
                        )
                    )

                committed_in_chunk = read_failures
                if read_items:
                    async with self.gpu.inference_slot(effective_req) as device_used:
                        vectors, batch_errors = await _run_in_thread_shielded(
                            self.backend.encode_image_bytes,
                            [(item[1], item[4]) for item in read_items],
                            pool=use_pool,
                            device=device_used,
                        )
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
                    ) in read_items:
                        if self._control_barrier is not None:
                            await self._control_barrier()
                        else:
                            await asyncio.sleep(0)
                        if not self._pause_event.is_set():
                            self._state.state = "paused"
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
                            committed_in_chunk += 1
                            continue
                        wrote = self._commit_indexed_file(
                            path=img_path,
                            root_path=root_str,
                            raw_bytes=raw_bytes,
                            digest=digest,
                            size=size,
                            mtime_ns=mtime_ns,
                            layout_id=layout_id,
                            vec=vec,
                            root_fd=root_fds[root_str],
                            relative_path=rel_path,
                        )
                        committed_in_chunk += 1
                        if wrote:
                            indexed += 1
                            self._state.processed_in_run += 1

                if paused_mid_run:
                    cursor += committed_in_chunk
                    break

                cursor += len(chunk)
                steps_done += 1
                if max_steps is not None and steps_done >= max_steps:
                    break

            remaining = max(0, len(pending) - cursor)
            if paused_mid_run and remaining > 0:
                self._enqueue_paused_job(
                    _PausedIndexJob(
                        roots=tuple(roots),
                        excludes=tuple(excludes),
                        steps=None if max_steps is None else max(1, max_steps - steps_done),
                        batch_size=batch_limit,
                        pool=use_pool,
                        device=device,
                    ),
                    front=_requeue_front,
                )
            result_state = "paused" if paused_mid_run else "idle"
            if not paused_mid_run and self._active_index_runs == 1 and not self._paused_jobs:
                self._state.state = "idle"

            return {
                "state": result_state,
                **self._layout_meta(use_pool),
                "indexed": indexed,
                "skipped": skipped,
                "pruned": pruned,
                "failed": len(errors),
                "failed_files": self.store.count_failed_files(layout_id),
                "remaining": remaining,
                "errors": errors,
            }
        finally:
            self._active_index_runs = max(0, self._active_index_runs - 1)
            for fd in root_fds.values():
                os.close(fd)
            if self._active_index_runs == 0 and self._state.state == "running":
                self._state.state = "paused" if self._paused_jobs else "idle"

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
            kind="image",
            width=width,
            height=height,
            layout_space_id=layout_id,
            vector=vec,
            validate_before_write=_validate_snapshot,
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
    ) -> dict[str, Any]:
        """Hybrid FTS5 exact filename + semantic vector search with normalized [0, 1] scores."""
        use_pool = pool or self.default_pool
        layout_id = self.backend.layout_space_id(use_pool)
        max_hits = max(1, min(int(limit), 1000))

        fts_hits = self.store.fts_search_paths(query, roots=roots, kinds=kinds, limit=max_hits * 2)
        rows = self.store.load_vectors(layout_space_id=layout_id, roots=roots, kinds=kinds)

        sem_scores: dict[str, float] = {}
        if rows and query.strip():
            async with self.gpu.inference_slot(device) as chosen:
                q_mat = await _run_in_thread_shielded(
                    self.backend.encode_texts,
                    [query],
                    pool=use_pool,
                    device=chosen,
                )
            q_vec = q_mat[0]
            for row in rows:
                cos = float(np.dot(row.vector, q_vec))
                sem_scores[row.path] = max(0.0, min(1.0, (cos + 1.0) * 0.5))

        kind_by_path = {row.path: row.kind for row in rows}
        all_paths = set(fts_hits.keys()) | set(sem_scores.keys())
        ranked: list[SearchHit] = []
        for path in all_paths:
            fts_entry = fts_hits.get(path)
            sem = sem_scores.get(path, 0.0)
            if fts_entry is not None:
                fts_score, snippet = fts_entry
                fused = 1.0 if fts_score >= 0.999 else min(0.99, 0.65 * fts_score + 0.35 * sem)
            else:
                snippet = None
                fused = 0.85 * sem
            ranked.append(
                SearchHit(
                    path=path,
                    kind=kind_by_path.get(path, "image"),
                    score=fused,
                    snippet=snippet,
                )
            )
        ranked.sort(key=lambda hit: (-hit.score, hit.path))
        return {"hits": [hit.to_dict() for hit in ranked[:max_hits]]}

    async def status(self) -> dict[str, Any]:
        """Return combined indexing, GPU lease, and backend status."""
        folders = self.store.list_folders()
        default_layout = self.backend.layout_space_id(self.default_pool)
        failed_paths = self.store.list_file_failures(default_layout)
        return {
            "indexing": {
                "state": self._state.state,
                "indexed_files": self.store.count_indexed_files(),
                "failed_files": len(failed_paths),
                "failed_paths": failed_paths,
                "total_estimated": self._state.total_estimated,
                "roots": [root for root, _ in folders],
            },
            "gpu": await self.gpu.status_dict(),
            "backend": {
                "model_id": self.backend.model_id,
                "representation": self.backend.representation,
                "dim": self.backend.dim,
                "default_layout_space_id": default_layout,
            },
        }
