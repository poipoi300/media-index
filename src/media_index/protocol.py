"""Versioned v1/v2 Unix socket protocol schemas, binary framing, and validation helpers.

Protocol v1 uses newline-delimited JSON (NDJSON) for every request and response.
Protocol v2 is negotiated explicitly via the ``hello`` handshake (v1 daemons reply
with ``unknown_command``) and adds:

- Explicit per-modality embedding-space metadata (shared vs distinct spaces).
- Mixed-modality path-set commands (``embed_paths``, ``score_paths``, ``search_paths``)
  with streaming SHA-256 change detection.
- Chunked raw IEEE-754 little-endian ``float32`` binary vector streaming following
  a compact JSON metadata header line, removing the 256 MiB JSON response ceiling.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

PROTOCOL_VERSION = 1
PROTOCOL_VERSION_V2 = 2
SUPPORTED_PROTOCOL_VERSIONS: tuple[int, ...] = (1, 2)

V2_CAPABILITIES: tuple[str, ...] = (
    "binary_vectors_v2",
    "embed_paths",
    "score_paths",
    "search_paths",
    "sha256_change_detection",
    "known_digests_list",
    "manifold_project",
    "manifold_2d",
    "modality_alignment",
    "weighted_mix",
    "exemplar_axis",
    "list_spaces",
)

MODALITIES: tuple[str, ...] = ("image", "video", "audio", "pdf", "document", "text")
FILE_MODALITIES: tuple[str, ...] = ("image", "video", "audio", "pdf", "document")

#: Bounded chunk size (2 MiB) used when writing/reading v2 binary vector streams.
BINARY_CHUNK_BYTES = 2 * 1024 * 1024
#: Default maximum byte length of a single JSON response line (256 MiB).
MAX_JSON_RESPONSE_BYTES = 256 * 1024 * 1024

_FLOAT32_LE = np.dtype("<f4")
_FLOAT32_BYTES = 4

PoolMode = Literal["mean", "max"]
DeviceRequest = Literal["auto", "cpu", "gpu"]
DeviceUsed = Literal["cpu", "gpu"]
SearchMode = Literal["hybrid", "fts", "semantic"]
Modality = Literal["image", "video", "audio", "pdf", "document", "text"]
FileModality = Literal["image", "video", "audio", "pdf", "document"]

VALID_POOLS: frozenset[str] = frozenset({"mean", "max"})
VALID_DEVICES: frozenset[str] = frozenset({"auto", "cpu", "gpu"})
VALID_SEARCH_MODES: frozenset[str] = frozenset({"hybrid", "fts", "semantic"})
VALID_FILE_MODALITIES: frozenset[str] = frozenset(FILE_MODALITIES)

MISSING: Any = object()


class ProtocolError(ValueError):
    """Raised when a socket request violates the protocol contract."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def make_layout_space_id(
    model_id: str,
    representation: str,
    preprocess_version: str,
    pool: str,
) -> str:
    """Build the canonical versioned layout-space identifier."""
    if pool not in VALID_POOLS:
        raise ProtocolError("invalid_pool", f"Unsupported pool mode: {pool!r}")
    return f"{model_id}:{representation}:{preprocess_version}:{pool}"


def ok_response(
    payload: dict[str, Any],
    *,
    protocol_version: int = PROTOCOL_VERSION,
) -> dict[str, Any]:
    """Wrap a successful response payload in the versioned envelope."""
    return {"protocol_version": protocol_version, "ok": True, **payload}


def error_response(
    code: str,
    message: str,
    *,
    protocol_version: int = PROTOCOL_VERSION,
) -> dict[str, Any]:
    """Wrap an error in the versioned envelope."""
    return {
        "protocol_version": protocol_version,
        "ok": False,
        "error": {"code": code, "message": message},
    }


def validate_pool(value: Any, default: PoolMode = "mean") -> PoolMode:
    """Validate and normalize a pooling mode field."""
    if value is MISSING:
        return default
    if not isinstance(value, str) or value not in VALID_POOLS:
        raise ProtocolError(
            "invalid_pool", f"Expected pool in {sorted(VALID_POOLS)}, got {value!r}"
        )
    return value  # type: ignore[return-value]


def validate_device(value: Any, default: DeviceRequest = "auto") -> DeviceRequest:
    """Validate and normalize a device request field."""
    if value is MISSING:
        return default
    if not isinstance(value, str) or value not in VALID_DEVICES:
        raise ProtocolError(
            "invalid_device", f"Expected device in {sorted(VALID_DEVICES)}, got {value!r}"
        )
    return value  # type: ignore[return-value]


def validate_search_mode(value: Any, default: SearchMode = "hybrid") -> SearchMode:
    """Validate and normalize a search mode field (``hybrid``, ``fts``, or ``semantic``)."""
    if value is MISSING:
        return default
    if not isinstance(value, str) or value not in VALID_SEARCH_MODES:
        raise ProtocolError(
            "invalid_search_mode",
            f"Expected mode in {sorted(VALID_SEARCH_MODES)}, got {value!r}",
        )
    return value  # type: ignore[return-value]


def optional_string(value: Any, field: str) -> str | None:
    if value is not None and not isinstance(value, str):
        raise ProtocolError("invalid_request", f"Expected string or null for {field}")
    return value


def optional_paths(value: Any, field: str) -> list[str] | None:
    if value is None:
        return None
    result = validate_str_list(value, field)
    if any(not path or "\x00" in path for path in result):
        raise ProtocolError("invalid_request", f"Invalid path in {field}")
    return result


def validate_str_list(value: Any, field: str, *, allow_empty: bool = True) -> list[str]:
    """Validate a JSON list of strings."""
    if (
        value is MISSING
        or not isinstance(value, list)
        or not all(isinstance(item, str) for item in value)
    ):
        raise ProtocolError("invalid_request", f"Field {field!r} must be a list of strings")
    if not allow_empty and not value:
        raise ProtocolError("invalid_request", f"Field {field!r} must not be empty")
    return list(value)


def validate_bool(value: Any, field: str, *, default: bool | None = None) -> bool:
    """Validate a strict JSON boolean (distinguishing omitted from explicit null)."""
    if value is MISSING and default is not None:
        return default
    if not isinstance(value, bool):
        raise ProtocolError("invalid_request", f"Field {field!r} must be a boolean")
    return value


def validate_non_negative_float(
    value: Any,
    field: str,
    *,
    default: float | None = None,
) -> float:
    """Validate a finite non-negative number (rejecting booleans, null, NaN, Inf, overflow)."""
    if value is MISSING and default is not None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProtocolError("invalid_request", f"Field {field!r} must be a finite number")
    try:
        num = float(value)
    except OverflowError as exc:
        raise ProtocolError(
            "invalid_request", f"Field {field!r} exceeds finite float range"
        ) from exc
    if not math.isfinite(num) or num < 0.0:
        raise ProtocolError("invalid_request", f"Field {field!r} must be finite and >= 0")
    return num


def validate_positive_int(
    value: Any,
    field: str,
    *,
    default: int | None = None,
) -> int:
    """Validate a strict positive integer (rejecting booleans and explicit null)."""
    if value is MISSING and default is not None:
        return default
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ProtocolError("invalid_request", f"Field {field!r} must be a positive integer")
    return value


def validate_non_negative_int(value: Any, field: str) -> int:
    """Validate a strict non-negative integer (rejecting booleans, floats and null)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ProtocolError("invalid_request", f"Field {field!r} must be a non-negative integer")
    return value


#: Digests a caller already holds: by path, or one entry (or ``None``) per requested path.
KnownDigests = dict[str, str] | list[str | None]


def validate_known_digests(
    value: Any, *, path_count: int, field: str = "known_digests"
) -> KnownDigests:
    """Validate optional known digests: a ``path -> sha256_hex`` object, or a list aligned
    with ``paths`` holding a digest string or ``null`` per path.

    The list form names each path once, so a request with many paths stays well under the
    request frame cap.
    """
    if value is MISSING or value is None:
        return {}
    if isinstance(value, list):
        if len(value) != path_count:
            raise ProtocolError(
                "invalid_request",
                f"Field {field!r} as a list needs one entry per path: "
                f"got {len(value)} for {path_count} paths",
            )
        if not all(digest is None or isinstance(digest, str) for digest in value):
            raise ProtocolError(
                "invalid_request",
                f"Field {field!r} list entries must be sha256 digest strings or null",
            )
        return list(value)
    if not isinstance(value, dict):
        raise ProtocolError("invalid_request", f"Field {field!r} must be a JSON object or a list")
    out: dict[str, str] = {}
    for key, digest in value.items():
        if not isinstance(key, str) or not isinstance(digest, str):
            raise ProtocolError(
                "invalid_request",
                f"Field {field!r} must map string paths to string sha256 digests",
            )
        out[key] = digest
    return out


def validate_optional_finite_float(
    value: Any,
    field: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float | None:
    """Validate an optional finite float (rejecting booleans, NaN, Inf, overflow, out-of-range)."""
    if value is MISSING or value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProtocolError("invalid_request", f"Field {field!r} must be a finite number")
    try:
        num = float(value)
    except OverflowError as exc:
        raise ProtocolError(
            "invalid_request", f"Field {field!r} exceeds finite float range"
        ) from exc
    if not math.isfinite(num):
        raise ProtocolError("invalid_request", f"Field {field!r} must be finite")
    if min_value is not None and num < min_value:
        raise ProtocolError(
            "invalid_request",
            f"Field {field!r} must be >= {min_value}, got {num!r}",
        )
    if max_value is not None and num > max_value:
        raise ProtocolError(
            "invalid_request",
            f"Field {field!r} must be <= {max_value}, got {num!r}",
        )
    return num


def validate_modalities(value: Any, field: str = "modalities") -> list[str] | None:
    """Validate an optional list of supported file modality names."""
    if value is MISSING or value is None:
        return None
    mods = validate_str_list(value, field, allow_empty=True)
    invalid = [m for m in mods if m not in VALID_FILE_MODALITIES]
    if invalid:
        raise ProtocolError(
            "invalid_request",
            f"Unsupported modalities in {field!r}: {invalid!r}; "
            f"expected subset of {list(FILE_MODALITIES)}",
        )
    return mods


@dataclass(frozen=True, slots=True)
class EmbeddingSpaceSpec:
    """Canonical description of one modality's embedding space in v2 ``hello``."""

    space_id: str
    model_id: str
    dimension: int
    dtype: Literal["float32"] = "float32"


@dataclass(frozen=True, slots=True)
class BinaryStreamData:
    """One homogeneous raw little-endian IEEE-754 ``float32`` vector stream.

    Vectors in a stream share one ``space_id``, ``modality``, and ``dim``. On the wire,
    bytes are emitted row-major as ``count * dim * 4`` raw little-endian float32 bytes
    immediately after the JSON header line, in ``binary_streams`` order, with no framing
    delimiters between streams and no trailing newline.
    """

    stream_id: str
    space_id: str
    modality: str
    dim: int
    vectors: Sequence[np.ndarray]
    byte_offset: int
    dtype: Literal["float32"] = "float32"
    endianness: Literal["little"] = "little"

    @property
    def count(self) -> int:
        return len(self.vectors)

    @property
    def byte_length(self) -> int:
        return self.count * self.dim * _FLOAT32_BYTES

    def descriptor(self) -> dict[str, Any]:
        """Serialize stream metadata for the JSON header's ``binary_streams`` array."""
        return {
            "stream_id": self.stream_id,
            "space_id": self.space_id,
            "modality": self.modality,
            "dtype": self.dtype,
            "endianness": self.endianness,
            "dim": self.dim,
            "count": self.count,
            "byte_offset": self.byte_offset,
            "byte_length": self.byte_length,
        }

    def iter_bytes(self, chunk_bytes: int = BINARY_CHUNK_BYTES) -> Iterator[bytes]:
        """Yield raw little-endian float32 bytes in bounded chunks of at most ``chunk_bytes``."""
        if not self.vectors or self.dim == 0:
            return
        row_bytes = self.dim * _FLOAT32_BYTES
        max_chunk = max(row_bytes, chunk_bytes)
        rows_per_chunk = max(1, max_chunk // row_bytes)
        total = len(self.vectors)
        for start in range(0, total, rows_per_chunk):
            batch = self.vectors[start : start + rows_per_chunk]
            mat = np.ascontiguousarray(np.stack(batch, axis=0), dtype=_FLOAT32_LE)
            raw = memoryview(mat).cast("B")
            if len(raw) <= chunk_bytes:
                yield raw.tobytes()
            else:
                for offset in range(0, len(raw), chunk_bytes):
                    yield raw[offset : offset + chunk_bytes].tobytes()


@dataclass(frozen=True, slots=True, weakref_slot=True)
class BinaryResponse:
    """Server-side representation of a v2 JSON header line plus raw binary vector streams."""

    payload: dict[str, Any]
    streams: tuple[BinaryStreamData, ...]
    total_binary_bytes: int
    protocol_version: int = PROTOCOL_VERSION_V2


class BinaryStreamBuilder:
    """Accumulates vectors into typed per-``(space_id, modality)`` little-endian streams.

    Distinct embedding spaces are never mixed into the same stream: each unique
    ``(space_id, modality)`` pair gets its own deterministic ``stream_id`` in first-seen
    order, and each added vector receives its 0-based ``vector_offset`` within that stream.
    """

    def __init__(self) -> None:
        self._keys: list[tuple[str, str]] = []
        self._dims: dict[tuple[str, str], int] = {}
        self._stream_ids: dict[tuple[str, str], str] = {}
        self._vectors: dict[tuple[str, str], list[np.ndarray]] = {}

    def add(self, space_id: str, modality: str, dim: int, vector: np.ndarray) -> tuple[str, int]:
        """Append one 1D vector and return ``(stream_id, vector_offset)``."""
        arr = np.asarray(vector, dtype=_FLOAT32_LE)
        if arr.ndim != 1 or int(arr.shape[0]) != dim:
            raise ProtocolError(
                "internal_error",
                f"Vector shape mismatch for space {space_id!r}: expected ({dim},), got {arr.shape}",
            )
        key = (space_id, modality)
        if key not in self._vectors:
            sid = f"s{len(self._keys)}"
            self._keys.append(key)
            self._dims[key] = dim
            self._stream_ids[key] = sid
            self._vectors[key] = []
        elif self._dims[key] != dim:
            raise ProtocolError(
                "internal_error",
                f"Inconsistent dimension for stream {key!r}: {self._dims[key]} vs {dim}",
            )
        bucket = self._vectors[key]
        offset = len(bucket)
        bucket.append(arr)
        return self._stream_ids[key], offset

    def build(self) -> tuple[tuple[BinaryStreamData, ...], list[dict[str, Any]], int]:
        """Finalize streams and return ``(streams, binary_streams_json, total_binary_bytes)``."""
        streams: list[BinaryStreamData] = []
        descriptors: list[dict[str, Any]] = []
        byte_offset = 0
        for key in self._keys:
            space_id, modality = key
            stream = BinaryStreamData(
                stream_id=self._stream_ids[key],
                space_id=space_id,
                modality=modality,
                dim=self._dims[key],
                vectors=self._vectors[key],
                byte_offset=byte_offset,
            )
            streams.append(stream)
            descriptors.append(stream.descriptor())
            byte_offset += stream.byte_length
        return tuple(streams), descriptors, byte_offset


@dataclass(frozen=True, slots=True)
class SearchHit:
    """One hybrid search hit matching the v1 protocol (Strata-compatible)."""

    path: str
    kind: str
    score: float
    page: int | None = None
    box: tuple[float, float, float, float] | None = None
    time_range: tuple[float, float] | None = None
    snippet: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to v1 JSON dictionary."""
        return {
            "path": self.path,
            "kind": self.kind,
            "score": round(max(0.0, min(1.0, float(self.score))), 6),
            "page": self.page,
            "box": list(self.box) if self.box is not None else None,
            "time_range": list(self.time_range) if self.time_range is not None else None,
            "snippet": self.snippet,
        }


@dataclass(frozen=True, slots=True)
class V2SearchHit:
    """One ranked v2 ``search_paths`` hit with explicit space_id and unit provenance."""

    path: str
    modality: str
    space_id: str
    sha256: str
    score: float
    page: int | None = None
    box: tuple[float, float, float, float] | None = None
    time_range: tuple[float, float] | None = None
    snippet: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to v2 JSON dictionary."""
        return {
            "path": self.path,
            "modality": self.modality,
            "space_id": self.space_id,
            "sha256": self.sha256,
            "score": round(max(0.0, min(1.0, float(self.score))), 6),
            "page": self.page,
            "box": list(self.box) if self.box is not None else None,
            "time_range": list(self.time_range) if self.time_range is not None else None,
            "snippet": self.snippet,
        }
