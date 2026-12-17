"""Pluggable embedding backends for media-index."""

from __future__ import annotations

import hashlib
import os
import stat
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
from PIL import Image

from media_index.imaging import open_image_for_embedding
from media_index.protocol import DeviceUsed, PoolMode, make_layout_space_id
from media_index.transformers_backend import (
    DEFAULT_LAYOUT_MODEL_ID,
    QWEN3_VL_DEFAULT_INSTRUCTION,
    DtypeName,
    TransformersLayoutBackend,
    transformers_available,
)

BackendKind = Literal["transformers", "stub"]

# The media-index#2 bakeoff winner: search and Spatial Renderer layout from one model.
DEFAULT_EMBEDDING_MODEL_ID = "Qwen/Qwen3-VL-Embedding-2B"

# ``encode_texts(..., instruction=DOCUMENT_TEXT_INSTRUCTION)`` embeds text to be stored in the
# index, matching existing vectors; the default instruction is for queries.
DOCUMENT_TEXT_INSTRUCTION = QWEN3_VL_DEFAULT_INSTRUCTION


class EmbeddingBackend(Protocol):
    """Contract shared by deterministic test backends and real VLM encoders."""

    @property
    def model_id(self) -> str: ...

    @property
    def representation(self) -> str: ...

    @property
    def preprocess_version(self) -> str: ...

    @property
    def dim(self) -> int: ...

    @property
    def peak_vram_mib(self) -> int: ...

    @property
    def supports_gpu(self) -> bool: ...

    @property
    def gpu_resident(self) -> bool: ...

    @property
    def supports_text(self) -> bool:
        """Whether :meth:`encode_texts` works; ``False`` for vision-only encoders."""
        ...

    def layout_space_id(self, pool: PoolMode = "mean") -> str: ...

    def encode_image_bytes(
        self,
        items: Sequence[tuple[str, bytes]],
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "cpu",
    ) -> tuple[dict[str, np.ndarray], dict[str, str]]: ...

    def encode_texts(
        self,
        texts: Sequence[str],
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "cpu",
        instruction: str | None = None,
    ) -> np.ndarray:
        """Embed texts as queries, or under ``instruction`` for models that take one."""
        ...

    def score_texts_against_vectors(
        self,
        vectors_by_path: Mapping[str, np.ndarray],
        texts: Sequence[str],
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "cpu",
    ) -> tuple[str, dict[str, list[float]]]: ...

    def unload_gpu(self) -> None: ...


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        return vec.astype(np.float32, copy=False)
    return (vec / norm).astype(np.float32, copy=False)


class StubImageBackend:
    """Deterministic local image/text encoder derived purely from image bytes.

    Produces L2-normalized vectors from downsampled RGB patch statistics so
    visually distinct images separate cleanly in PCA, and renamed copies with
    identical bytes ALWAYS produce bit-identical vectors. Defaults to CPU-only
    for daemon operation; tests may opt into ``simulate_gpu=True``.
    """

    def __init__(
        self,
        *,
        dim: int = 64,
        model_id: str = "stub-visual-v1",
        peak_vram_mib: int = 0,
        simulate_gpu: bool = False,
    ) -> None:
        if dim < 16:
            raise ValueError("StubImageBackend dim must be >= 16")
        self._dim = dim
        self._model_id = model_id
        self._representation = "single_vector"
        self._preprocess_version = "v1"
        self._supports_gpu = simulate_gpu
        self._peak_vram_mib = peak_vram_mib if simulate_gpu else 0
        self._gpu_resident = False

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
        return self._supports_gpu

    @property
    def gpu_resident(self) -> bool:
        return self._gpu_resident

    @property
    def supports_text(self) -> bool:
        return True

    def layout_space_id(self, pool: PoolMode = "mean") -> str:
        return make_layout_space_id(
            self._model_id, self._representation, self._preprocess_version, pool
        )

    def _touch_device(self, device: DeviceUsed) -> None:
        if device == "gpu" and self._supports_gpu:
            self._gpu_resident = True

    def unload_gpu(self) -> None:
        self._gpu_resident = False

    def _embed_single_bytes(self, raw_bytes: bytes, pool: PoolMode) -> np.ndarray:
        with open_image_for_embedding(raw_bytes) as img:
            rgb = img.convert("RGB").resize((8, 8), Image.Resampling.BILINEAR)
            arr = np.asarray(rgb, dtype=np.float32) / 255.0

        quadrants = [
            arr[:4, :4, :],
            arr[:4, 4:, :],
            arr[4:, :4, :],
            arr[4:, 4:, :],
        ]
        feats: list[float] = []
        for q in quadrants:
            if pool == "max":
                feats.extend(q.max(axis=(0, 1)).tolist())
            else:
                feats.extend(q.mean(axis=(0, 1)).tolist())
            feats.extend(q.std(axis=(0, 1)).tolist())

        dx = float(np.abs(np.diff(arr, axis=1)).mean())
        dy = float(np.abs(np.diff(arr, axis=0)).mean())
        feats.extend([dx, dy])

        raw = np.zeros(self._dim, dtype=np.float32)
        n_copy = min(len(feats), self._dim)
        raw[:n_copy] = np.asarray(feats[:n_copy], dtype=np.float32)
        return _l2_normalize(raw)

    def _hash_text_features(self, text: str, *, pool: PoolMode) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        cleaned = f" {text.strip().lower()} "
        tokens = [tok for tok in cleaned.split() if tok]
        color_hints: dict[str, tuple[float, float, float]] = {
            "red": (1.0, 0.0, 0.0),
            "green": (0.0, 1.0, 0.0),
            "blue": (0.0, 0.0, 1.0),
            "white": (1.0, 1.0, 1.0),
            "bright": (1.0, 1.0, 1.0),
            "dark": (0.05, 0.05, 0.05),
            "black": (0.05, 0.05, 0.05),
        }
        for tok in tokens:
            if tok in color_hints:
                r, g, b = color_hints[tok]
                for q in range(4):
                    base = q * 6
                    if base + 2 < self._dim:
                        vec[base] += r
                        vec[base + 1] += g
                        vec[base + 2] += b
        grams: list[str] = list(tokens)
        for i in range(max(0, len(cleaned) - 2)):
            grams.append(cleaned[i : i + 3])
        for gram in grams:
            digest = hashlib.sha256(f"{pool}:{gram}".encode()).digest()
            idx = int.from_bytes(digest[:4], "little") % self._dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * 0.1
        return _l2_normalize(vec)

    def encode_image_bytes(
        self,
        items: Sequence[tuple[str, bytes]],
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "cpu",
    ) -> tuple[dict[str, np.ndarray], dict[str, str]]:
        self._touch_device(device)
        vectors: dict[str, np.ndarray] = {}
        errors: dict[str, str] = {}
        for key, raw_bytes in items:
            try:
                vectors[key] = self._embed_single_bytes(raw_bytes, pool=pool)
            except Exception as exc:
                errors[key] = str(exc)
        return vectors, errors

    def encode_texts(
        self,
        texts: Sequence[str],
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "cpu",
        instruction: str | None = None,
    ) -> np.ndarray:
        _ = instruction
        self._touch_device(device)
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        rows = [self._hash_text_features(t, pool=pool) for t in texts]
        return np.stack(rows, axis=0)

    def score_texts_against_vectors(
        self,
        vectors_by_path: Mapping[str, np.ndarray],
        texts: Sequence[str],
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "cpu",
    ) -> tuple[str, dict[str, list[float]]]:
        text_vecs = self.encode_texts(texts, pool=pool, device=device)
        scores: dict[str, list[float]] = {}
        for path, img_vec in vectors_by_path.items():
            if len(texts) == 0:
                scores[path] = []
                continue
            dots = text_vecs @ img_vec.astype(np.float32, copy=False)
            normed = np.clip((dots + 1.0) * 0.5, 0.0, 1.0)
            scores[path] = [round(float(x), 6) for x in normed.tolist()]
        return "cosine", scores


# Served by the multi-vector OmniEVIE backend instead of the transformers one. Kept equal to
# omnievie_backend.DEFAULT_OMNIEVIE_MODEL_ID, which this module cannot import at load time.
OMNIEVIE_MODEL_ID = "tencent/OmniEVIE-4B"


def create_backend(
    kind: BackendKind = "transformers",
    *,
    model_id: str | None = None,
    peak_vram_mib: int | None = None,
    allow_gpu: bool = True,
    gpu_dtype: DtypeName | None = None,
    cpu_dtype: Literal["float32", "bfloat16"] | None = None,
    batch_size: int | None = None,
    device_index: int = 0,
    local_files_only: bool = False,
) -> EmbeddingBackend:
    """Instantiate the configured image/text layout embedding backend."""
    if kind == "stub":
        return StubImageBackend(
            model_id=model_id or "stub-visual-v1",
            peak_vram_mib=peak_vram_mib or 0,
            simulate_gpu=False,
        )
    if kind == "transformers" and model_id == OMNIEVIE_MODEL_ID:
        # Imported here: omnievie_backend -> multimodal_backends -> this module is a cycle.
        from media_index.omnievie_backend import (
            DEFAULT_OMNIEVIE_BATCH_SIZE,
            DEFAULT_OMNIEVIE_PEAK_VRAM_MIB,
            OmniEVIE4BBackend,
            runtime_unavailable_reason,
        )

        # The official encoder takes neither dtypes nor a device index and loads on the
        # default CUDA device.
        if not allow_gpu:
            raise ValueError(
                f"{OMNIEVIE_MODEL_ID} runs only on CUDA; use a GPU device (enrich-audio: "
                "--device gpu or auto) or index with another model"
            )
        reason = runtime_unavailable_reason()
        if reason is not None:
            raise RuntimeError(f"{OMNIEVIE_MODEL_ID} cannot run here: {reason}")
        return OmniEVIE4BBackend(
            model_id=OMNIEVIE_MODEL_ID,
            peak_vram_mib=DEFAULT_OMNIEVIE_PEAK_VRAM_MIB
            if peak_vram_mib is None
            else peak_vram_mib,
            max_batch_size=DEFAULT_OMNIEVIE_BATCH_SIZE if batch_size is None else batch_size,
            local_files_only=local_files_only,
        )
    if kind == "transformers":
        return TransformersLayoutBackend(
            model_id=model_id or DEFAULT_EMBEDDING_MODEL_ID,
            peak_vram_mib=peak_vram_mib,
            gpu_dtype=gpu_dtype,
            cpu_dtype=cpu_dtype,
            batch_size=batch_size,
            allow_gpu=allow_gpu,
            device_index=device_index,
            local_files_only=local_files_only,
        )
    raise ValueError(f"Unsupported backend kind: {kind!r}")


__all__ = [
    "DEFAULT_EMBEDDING_MODEL_ID",
    "DEFAULT_LAYOUT_MODEL_ID",
    "DOCUMENT_TEXT_INSTRUCTION",
    "BackendKind",
    "EmbeddingBackend",
    "StubImageBackend",
    "TransformersLayoutBackend",
    "create_backend",
    "hash_regular_file_sha256",
    "open_directory_fd",
    "open_regular_file_fd",
    "read_regular_file_bytes",
    "transformers_available",
]


def open_directory_fd(root: Path) -> int:
    """Open an already-resolved directory path as an fd without following symlinks."""
    if not root.is_absolute():
        raise OSError(f"Root directory must be absolute and resolved: {root}")
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    parts = root.parts
    if not parts:
        raise OSError(f"Invalid directory path: {root}")
    cur_fd = os.open(parts[0], dir_flags)
    altsep = os.altsep
    try:
        for part in parts[1:]:
            if (
                part in ("", ".", "..")
                or os.sep in part
                or (altsep is not None and altsep in part)
                or "\x00" in part
            ):
                raise OSError(f"Unnormalized directory component in {root}")
            next_fd = os.open(part, dir_flags | nofollow, dir_fd=cur_fd)
            os.close(cur_fd)
            cur_fd = next_fd
    except BaseException:
        os.close(cur_fd)
        raise
    return cur_fd


def open_regular_file_fd(
    path: Path,
    *,
    root_fd: int | None = None,
    relative_path: Path | None = None,
) -> int:
    """Safely open a regular file descriptor without following symlinks or blocking on FIFOs.

    In anchored mode (``root_fd`` and ``relative_path``), rejects absolute or unnormalized
    relative paths and traverses every component relative to ``root_fd`` with
    ``O_DIRECTORY | O_NOFOLLOW``. In unanchored mode, walks ancestor directories with
    ``O_DIRECTORY | O_NOFOLLOW`` so ancestor symlinks are never followed.
    """
    open_flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    nonblock = getattr(os, "O_NONBLOCK", 0)
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)

    if (root_fd is None) != (relative_path is None):
        raise OSError("root_fd and relative_path must be supplied together")

    altsep = os.altsep
    if root_fd is not None and relative_path is not None:
        raw_rel = os.fspath(relative_path)
        if "\x00" in raw_rel or raw_rel.startswith(os.sep) or relative_path.is_absolute():
            raise OSError(f"Relative path must not be absolute: {relative_path}")
        parts = relative_path.parts
        if not parts or any(
            p in ("", ".", "..")
            or os.sep in p
            or (altsep is not None and altsep in p)
            or "\x00" in p
            for p in parts
        ):
            raise OSError(f"Invalid relative path: {relative_path}")
        if hasattr(os, "O_DIRECTORY"):
            cur_fd = root_fd
            owns_cur = False
            try:
                for part in parts[:-1]:
                    next_fd = os.open(part, dir_flags | nofollow, dir_fd=cur_fd)
                    if owns_cur:
                        os.close(cur_fd)
                    cur_fd = next_fd
                    owns_cur = True
                fd = os.open(parts[-1], open_flags | nofollow | nonblock, dir_fd=cur_fd)
            finally:
                if owns_cur:
                    os.close(cur_fd)
        else:
            fd = os.open(str(path), open_flags | nofollow | nonblock)
    elif hasattr(os, "O_DIRECTORY"):
        if path.is_absolute():
            name = path.name
            if (
                not name
                or name in (".", "..")
                or os.sep in name
                or (altsep is not None and altsep in name)
                or "\x00" in name
            ):
                raise OSError(f"Invalid file path: {path}")
            parent_fd = open_directory_fd(path.parent)
            try:
                fd = os.open(name, open_flags | nofollow | nonblock, dir_fd=parent_fd)
            finally:
                os.close(parent_fd)
        else:
            parts = path.parts
            if not parts or any(p in ("", ".", "..") for p in parts):
                raise OSError(f"Invalid relative file path: {path}")
            cwd_fd = os.open(".", dir_flags)
            try:
                fd = open_regular_file_fd(path, root_fd=cwd_fd, relative_path=path)
            finally:
                os.close(cwd_fd)
            return fd
    else:
        fd = os.open(str(path), open_flags | nofollow | nonblock)

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(f"Not a regular file: {path}")
    except BaseException:
        os.close(fd)
        raise
    return fd


def read_regular_file_bytes(
    path: Path,
    *,
    contained_under: Path | None = None,
    root_fd: int | None = None,
    relative_path: Path | None = None,
) -> tuple[bytes, str, int, int]:
    """Safely open a regular file without following symlinks or blocking on FIFOs.

    When ``root_fd`` and ``relative_path`` are supplied, traversal starts directly
    from the caller's verified root directory descriptor using ``O_NOFOLLOW`` on
    every component so concurrent changes to the root pathname cannot invalidate
    containment. When only ``contained_under`` is supplied, opens the root via
    ``open_directory_fd`` and traverses relative components with ``O_NOFOLLOW``.
    """
    if root_fd is None and contained_under is not None and hasattr(os, "O_DIRECTORY"):
        root = contained_under.expanduser().resolve()
        rel = path.relative_to(root)
        opened_root_fd = open_directory_fd(root)
        try:
            return read_regular_file_bytes(
                path,
                root_fd=opened_root_fd,
                relative_path=rel,
            )
        finally:
            os.close(opened_root_fd)

    fd = open_regular_file_fd(path, root_fd=root_fd, relative_path=relative_path)
    try:
        st = os.fstat(fd)
        with os.fdopen(fd, "rb", closefd=False) as fh:
            raw = fh.read()
    finally:
        os.close(fd)

    digest = hashlib.sha256(raw).hexdigest()
    return raw, digest, len(raw), st.st_mtime_ns


def hash_regular_file_sha256(
    path: Path,
    *,
    root_fd: int | None = None,
    relative_path: Path | None = None,
    chunk_size: int = 1024 * 1024,
) -> tuple[str, int, int]:
    """Stream-compute SHA-256 of a regular file without following symlinks or buffering it whole.

    Returns ``(sha256_hex, size_bytes, mtime_ns)``. Safe against ancestor/leaf symlink swaps
    and FIFO blocks via component-wise ``O_DIRECTORY | O_NOFOLLOW`` + ``O_NONBLOCK`` and
    ``fstat`` regular-file validation.
    """
    fd = open_regular_file_fd(path, root_fd=root_fd, relative_path=relative_path)
    try:
        st = os.fstat(fd)
        hasher = hashlib.sha256()
        total = 0
        with os.fdopen(fd, "rb", closefd=False) as fh:
            while chunk := fh.read(chunk_size):
                hasher.update(chunk)
                total += len(chunk)
    finally:
        os.close(fd)

    return hasher.hexdigest(), total, st.st_mtime_ns
