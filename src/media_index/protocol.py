"""Versioned v1 NDJSON socket protocol schemas and validation helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

PROTOCOL_VERSION = 1

PoolMode = Literal["mean", "max"]
DeviceRequest = Literal["auto", "cpu", "gpu"]
DeviceUsed = Literal["cpu", "gpu"]
SearchMode = Literal["hybrid", "fts", "semantic"]

VALID_POOLS: frozenset[str] = frozenset({"mean", "max"})
VALID_DEVICES: frozenset[str] = frozenset({"auto", "cpu", "gpu"})
VALID_SEARCH_MODES: frozenset[str] = frozenset({"hybrid", "fts", "semantic"})

MISSING: Any = object()


class ProtocolError(ValueError):
    """Raised when a socket request violates the v1 protocol contract."""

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


def ok_response(payload: dict[str, Any]) -> dict[str, Any]:
    """Wrap a successful response payload in the v1 envelope."""
    return {"protocol_version": PROTOCOL_VERSION, "ok": True, **payload}


def error_response(code: str, message: str) -> dict[str, Any]:
    """Wrap an error in the v1 envelope."""
    return {
        "protocol_version": PROTOCOL_VERSION,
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
