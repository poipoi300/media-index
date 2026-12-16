"""Synchronous and asynchronous Unix socket clients for media-index v1 and v2."""

from __future__ import annotations

import asyncio
import json
import socket
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, overload

import numpy as np

from media_index.protocol import (
    BINARY_CHUNK_BYTES,
    MAX_JSON_RESPONSE_BYTES,
    DeviceRequest,
    PoolMode,
    SearchMode,
)
from media_index.server import MAX_REQUEST_BYTES, default_socket_path

# Allow large catalog vector/score JSON responses without clipping at the 16 MiB request cap.
# Binary v2 vector payloads bypass this ceiling completely via chunked raw float32 streaming.
MAX_RESPONSE_BYTES = MAX_JSON_RESPONSE_BYTES
_FLOAT32_LE = np.dtype("<f4")
#: Known digests by path, or one digest (or ``None``) per requested path, in path order.
KnownDigestsArg = Mapping[str, str] | Sequence[str | None]


class MediaIndexClientError(RuntimeError):
    """Raised when the media-index daemon returns an error envelope or malformed frame."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True, slots=True)
class BinaryVectorResponse:
    """Decoded v2 binary response combining the JSON metadata header and per-stream arrays.

    Attributes:
        header: Parsed JSON metadata line (``items``, ``binary_streams``, ``total_binary_bytes``,
            ``protocol_version``, etc.).
        streams: Mapping from ``stream_id`` to a contiguous little-endian ``float32`` array of
            shape ``(count, dim)``.
    """

    header: dict[str, Any]
    streams: dict[str, np.ndarray]

    def vector_for(self, item: Mapping[str, Any]) -> np.ndarray | None:
        """Return the 1D float32 vector for an item dict, or ``None`` if no vector was emitted."""
        stream_id = item.get("stream_id")
        offset = item.get("vector_offset")
        if not isinstance(stream_id, str) or not isinstance(offset, int):
            return None
        stream = self.streams.get(stream_id)
        if stream is None or offset < 0 or offset >= int(stream.shape[0]):
            return None
        vec: np.ndarray = stream[offset]
        return vec


def _prepare_binary_buffers(
    header: dict[str, Any],
) -> tuple[list[tuple[str, np.ndarray, int]], int]:
    """Validate v2 ``binary_streams`` metadata and preallocate per-stream float32 arrays."""
    raw_streams = header.get("binary_streams")
    raw_total = header.get("total_binary_bytes")
    if (
        not isinstance(raw_streams, list)
        or isinstance(raw_total, bool)
        or not isinstance(raw_total, int)
    ):
        raise MediaIndexClientError(
            "invalid_response", "Binary response missing valid 'binary_streams' metadata"
        )
    if raw_total < 0:
        raise MediaIndexClientError("invalid_response", "Negative 'total_binary_bytes'")

    validated: list[tuple[str, int, int, int]] = []
    seen_ids: set[str] = set()
    running_offset = 0
    for desc in raw_streams:
        if not isinstance(desc, dict):
            raise MediaIndexClientError("invalid_response", "Stream descriptor must be an object")
        stream_id = desc.get("stream_id")
        dtype = desc.get("dtype")
        endianness = desc.get("endianness")
        byte_order = desc.get("byte_order")
        dim = desc.get("dim")
        count = desc.get("count")
        byte_length = desc.get("byte_length")
        byte_offset = desc.get("byte_offset")
        if (
            not isinstance(stream_id, str)
            or not stream_id
            or dtype != "float32"
            or endianness != "little"
            or (byte_order is not None and byte_order != "little")
            or isinstance(dim, bool)
            or not isinstance(dim, int)
            or dim < 0
            or isinstance(count, bool)
            or not isinstance(count, int)
            or count < 0
            or isinstance(byte_length, bool)
            or not isinstance(byte_length, int)
            or byte_length != count * dim * 4
            or isinstance(byte_offset, bool)
            or not isinstance(byte_offset, int)
        ):
            raise MediaIndexClientError(
                "invalid_response", f"Invalid binary stream descriptor: {desc!r}"
            )
        if stream_id in seen_ids:
            raise MediaIndexClientError(
                "invalid_response", f"Duplicate binary stream_id: {stream_id!r}"
            )
        if byte_offset != running_offset:
            raise MediaIndexClientError(
                "invalid_response",
                f"Stream {stream_id!r} byte_offset {byte_offset} != expected {running_offset}",
            )
        seen_ids.add(stream_id)
        validated.append((stream_id, count, dim, byte_length))
        running_offset += byte_length

    if running_offset != raw_total:
        raise MediaIndexClientError(
            "invalid_response",
            f"Stream byte lengths sum to {running_offset}, header claims {raw_total}",
        )

    buffers = [
        (stream_id, np.empty((count, dim), dtype=_FLOAT32_LE), byte_length)
        for stream_id, count, dim, byte_length in validated
    ]
    return buffers, raw_total


def _known_digests_payload(known_digests: KnownDigestsArg) -> dict[str, str] | list[str | None]:
    """A mapping goes out as a JSON object; a sequence as a list aligned with ``paths``."""
    if isinstance(known_digests, Mapping):
        return dict(known_digests)
    if not isinstance(known_digests, Sequence) or isinstance(
        known_digests, (str, bytes, bytearray, memoryview)
    ):
        raise TypeError(
            "known_digests must be a mapping or an ordered sequence of digest strings or None"
        )
    return list(known_digests)


def _encode_request(payload: Mapping[str, Any]) -> bytes:
    """Encode one request line, refusing it locally if the daemon would refuse its size.

    The daemon answers an over-cap line with ``frame_too_large`` and hangs up while the client
    may still be sending, which surfaces as a broken pipe or reset instead of that reply.
    """
    encoded = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
    if len(encoded) > MAX_REQUEST_BYTES:
        hint = (
            "Send known_digests as a list aligned with paths, or split the paths over several "
            "requests."
            if isinstance(payload.get("known_digests"), Mapping)
            else "Split large path or item sets over several requests."
        )
        raise MediaIndexClientError(
            "frame_too_large",
            f"Request is {len(encoded)} bytes; the daemon accepts at most {MAX_REQUEST_BYTES} "
            f"bytes per request line. {hint}",
        )
    return encoded


def _catalog_payload(
    paths: Sequence[str] | None, roots: Sequence[str] | None, weights: Mapping[str, float] | None
) -> dict[str, Any]:
    return {
        "paths": list(paths) if paths is not None else None,
        "roots": list(roots) if roots is not None else None,
        "space_weights": dict(weights) if weights is not None else None,
    }


def _select_space(
    payload: dict[str, Any], layout_space_id: str | None, space_weights: Mapping[str, float] | None
) -> None:
    if layout_space_id is not None:
        payload["layout_space_id"] = layout_space_id
    if space_weights is not None:
        payload["space_weights"] = dict(space_weights)


def _build_embed_paths_payload(
    paths: Sequence[str],
    *,
    persist: bool,
    device: DeviceRequest,
    pool: PoolMode | None,
    known_digests: KnownDigestsArg | None,
    binary: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "cmd": "embed_paths",
        "paths": list(paths),
        "persist": persist,
        "device": device,
        "binary": binary,
    }
    if pool is not None:
        payload["pool"] = pool
    if known_digests is not None:
        payload["known_digests"] = _known_digests_payload(known_digests)
    return payload


def _build_score_paths_payload(
    paths: Sequence[str],
    queries: str | Sequence[str],
    *,
    instruction: str | None,
    device: DeviceRequest,
    pool: PoolMode | None,
    known_digests: KnownDigestsArg | None,
    persist: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "cmd": "score_paths",
        "paths": list(paths),
        "device": device,
        "persist": persist,
    }
    if instruction is not None:
        payload["instruction"] = instruction
    if isinstance(queries, str):
        payload["query"] = queries
    else:
        payload["queries"] = list(queries)
    if pool is not None:
        payload["pool"] = pool
    if known_digests is not None:
        payload["known_digests"] = _known_digests_payload(known_digests)
    return payload


def _build_search_paths_payload(
    paths: Sequence[str],
    query: str,
    *,
    top_k: int,
    mode: SearchMode,
    min_score: float | None,
    device: DeviceRequest,
    pool: PoolMode | None,
    modalities: Sequence[str] | None,
    persist: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "cmd": "search_paths",
        "paths": list(paths),
        "query": query,
        "top_k": top_k,
        "mode": mode,
        "device": device,
        "persist": persist,
    }
    if min_score is not None:
        payload["min_score"] = min_score
    if pool is not None:
        payload["pool"] = pool
    if modalities is not None:
        payload["modalities"] = list(modalities)
    return payload


class MediaIndexClient:
    """Synchronous NDJSON client over a Unix domain socket."""

    def __init__(self, socket_path: Path | None = None, *, timeout_s: float = 30.0) -> None:
        self.socket_path = socket_path or default_socket_path()
        self.timeout_s = timeout_s

    def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Send one v1 JSON request and return the decoded response dictionary."""
        encoded = _encode_request(payload)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(self.timeout_s)
            sock.connect(str(self.socket_path))
            sock.sendall(encoded)
            chunks: list[bytes] = []
            total = 0
            while True:
                data = sock.recv(65536)
                if not data:
                    break
                total += len(data)
                if total > MAX_RESPONSE_BYTES:
                    raise MediaIndexClientError(
                        "response_too_large",
                        f"Response exceeded {MAX_RESPONSE_BYTES} bytes",
                    )
                chunks.append(data)
                if b"\n" in data:
                    break
        raw = b"".join(chunks).split(b"\n", 1)[0]
        if not raw:
            raise MediaIndexClientError("eof", "Server closed socket without a response")
        resp: dict[str, Any] = json.loads(raw.decode("utf-8"))
        if not resp.get("ok"):
            err = resp.get("error") or {}
            raise MediaIndexClientError(
                str(err.get("code", "unknown")),
                str(err.get("message", "Unknown server error")),
            )
        return resp

    def request_binary(self, payload: dict[str, Any]) -> BinaryVectorResponse:
        """Send one v2 binary-vector request and stream-read all raw little-endian float32 data."""
        encoded = _encode_request(payload)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(self.timeout_s)
            sock.connect(str(self.socket_path))
            sock.sendall(encoded)

            header_chunks: list[bytes] = []
            header_total = 0
            leftover = b""
            while True:
                data = sock.recv(65536)
                if not data:
                    break
                nl_idx = data.find(b"\n")
                if nl_idx != -1:
                    header_part = data[:nl_idx]
                    header_total += len(header_part) + 1
                    if header_total > MAX_RESPONSE_BYTES:
                        raise MediaIndexClientError(
                            "response_too_large",
                            f"Response header exceeded {MAX_RESPONSE_BYTES} bytes",
                        )
                    header_chunks.append(header_part)
                    leftover = data[nl_idx + 1 :]
                    break
                header_total += len(data)
                if header_total > MAX_RESPONSE_BYTES:
                    raise MediaIndexClientError(
                        "response_too_large",
                        f"Response header exceeded {MAX_RESPONSE_BYTES} bytes",
                    )
                header_chunks.append(data)

            raw_header = b"".join(header_chunks)
            if not raw_header:
                raise MediaIndexClientError("eof", "Server closed socket without a response")
            resp: dict[str, Any] = json.loads(raw_header.decode("utf-8"))
            if not resp.get("ok"):
                err = resp.get("error") or {}
                raise MediaIndexClientError(
                    str(err.get("code", "unknown")),
                    str(err.get("message", "Unknown server error")),
                )

            buffers, _ = _prepare_binary_buffers(resp)
            leftover_view = memoryview(leftover)
            leftover_pos = 0
            streams_out: dict[str, np.ndarray] = {}

            for stream_id, arr, byte_length in buffers:
                dst = memoryview(arr).cast("B")
                pos = 0
                if leftover_pos < len(leftover_view):
                    take = min(byte_length, len(leftover_view) - leftover_pos)
                    dst[0:take] = leftover_view[leftover_pos : leftover_pos + take]
                    leftover_pos += take
                    pos = take
                while pos < byte_length:
                    want = min(BINARY_CHUNK_BYTES, byte_length - pos)
                    nread = sock.recv_into(dst[pos : pos + want], want)
                    if nread == 0:
                        raise MediaIndexClientError(
                            "eof",
                            f"Server closed socket mid-stream for {stream_id!r} "
                            f"({pos}/{byte_length} bytes received)",
                        )
                    pos += nread
                streams_out[stream_id] = arr

        return BinaryVectorResponse(header=resp, streams=streams_out)

    def list_spaces(self, roots: Sequence[str] | None = None) -> dict[str, Any]:
        """List stored spaces, dimensions, file counts and text support."""
        return self.request(
            {"cmd": "list_spaces", "roots": list(roots) if roots is not None else None}
        )

    def project_manifold(
        self,
        paths: Sequence[str] | None = None,
        *,
        roots: Sequence[str] | None = None,
        space_weights: Mapping[str, float] | None = None,
        method: str = "tsne_3d",
        params: Mapping[str, Any] | None = None,
        device: DeviceRequest = "auto",
        force_refit: bool = False,
        align_modalities: bool = True,
    ) -> dict[str, Any]:
        """Fit or reuse a 2D or 3D layout for the selected catalog."""
        return self.request(
            {
                "cmd": "project_manifold",
                **_catalog_payload(paths, roots, space_weights),
                "method": method,
                "params": dict(params) if params is not None else None,
                "device": device,
                "force_refit": force_refit,
                "align_modalities": align_modalities,
            }
        )

    def exemplar_axis(
        self,
        positive_paths: Sequence[str],
        negative_paths: Sequence[str],
        *,
        paths: Sequence[str] | None = None,
        roots: Sequence[str] | None = None,
        space_weights: Mapping[str, float] | None = None,
        solver: str = "ridge",
        ridge_lambda: float = 0.08,
        align_modalities: bool = False,
    ) -> dict[str, Any]:
        """Score a catalog along the direction defined by two sets of examples."""
        return self.request(
            {
                "cmd": "exemplar_axis",
                **_catalog_payload(paths, roots, space_weights),
                "positive_paths": list(positive_paths),
                "negative_paths": list(negative_paths),
                "solver": solver,
                "ridge_lambda": ridge_lambda,
                "align_modalities": align_modalities,
            }
        )

    def hello(
        self,
        *,
        client: str | None = None,
        protocol_version: int | None = None,
        pool: PoolMode | None = None,
    ) -> dict[str, Any]:
        """Negotiate protocol v2 capabilities and inspect per-modality embedding spaces."""
        payload: dict[str, Any] = {"cmd": "hello"}
        if client is not None:
            payload["client"] = client
        if protocol_version is not None:
            payload["protocol_version"] = protocol_version
        if pool is not None:
            payload["pool"] = pool
        return self.request(payload)

    @overload
    def embed_paths(
        self,
        paths: Sequence[str],
        *,
        persist: bool = False,
        device: DeviceRequest = "auto",
        pool: PoolMode | None = None,
        known_digests: KnownDigestsArg | None = None,
        layout_space_id: str | None = None,
        space_weights: Mapping[str, float] | None = None,
        binary: Literal[True],
    ) -> BinaryVectorResponse: ...

    @overload
    def embed_paths(
        self,
        paths: Sequence[str],
        *,
        persist: bool = False,
        device: DeviceRequest = "auto",
        pool: PoolMode | None = None,
        known_digests: KnownDigestsArg | None = None,
        layout_space_id: str | None = None,
        space_weights: Mapping[str, float] | None = None,
        binary: Literal[False] = False,
    ) -> dict[str, Any]: ...

    def embed_paths(
        self,
        paths: Sequence[str],
        *,
        persist: bool = False,
        device: DeviceRequest = "auto",
        pool: PoolMode | None = None,
        known_digests: KnownDigestsArg | None = None,
        layout_space_id: str | None = None,
        space_weights: Mapping[str, float] | None = None,
        binary: bool = False,
    ) -> dict[str, Any] | BinaryVectorResponse:
        """Embed mixed-modality paths with SHA-256 change detection and optional binary output."""
        payload = _build_embed_paths_payload(
            paths,
            persist=persist,
            device=device,
            pool=pool,
            known_digests=known_digests,
            binary=binary,
        )
        _select_space(payload, layout_space_id, space_weights)
        if binary:
            return self.request_binary(payload)
        return self.request(payload)

    def vectors_binary(
        self,
        roots: Sequence[str] | None = None,
        *,
        layout_space_id: str | None = None,
        space_weights: Mapping[str, float] | None = None,
        pool: PoolMode = "mean",
        since: float | None = None,
    ) -> BinaryVectorResponse:
        """Fetch permanently indexed vectors using v2 binary float32 streaming."""
        payload: dict[str, Any] = {"cmd": "vectors", "pool": pool, "binary": True}
        _select_space(payload, layout_space_id, space_weights)
        if since is not None:
            payload["since"] = since
        if roots is not None:
            payload["roots"] = list(roots)
        return self.request_binary(payload)

    def score_paths(
        self,
        paths: Sequence[str],
        queries: str | Sequence[str],
        *,
        instruction: str | None = None,
        device: DeviceRequest = "auto",
        pool: PoolMode | None = None,
        known_digests: KnownDigestsArg | None = None,
        persist: bool = False,
    ) -> dict[str, Any]:
        """Score mixed-modality paths against one or more text queries."""
        return self.request(
            _build_score_paths_payload(
                paths,
                queries,
                instruction=instruction,
                device=device,
                pool=pool,
                known_digests=known_digests,
                persist=persist,
            )
        )

    def search_paths(
        self,
        paths: Sequence[str],
        query: str,
        *,
        top_k: int = 50,
        mode: SearchMode = "hybrid",
        min_score: float | None = None,
        device: DeviceRequest = "auto",
        pool: PoolMode | None = None,
        modalities: Sequence[str] | None = None,
        persist: bool = False,
    ) -> dict[str, Any]:
        """Search an explicit mixed-modality path set and return provenance-tagged hits."""
        return self.request(
            _build_search_paths_payload(
                paths,
                query,
                top_k=top_k,
                mode=mode,
                min_score=min_score,
                device=device,
                pool=pool,
                modalities=modalities,
                persist=persist,
            )
        )

    def status(self) -> dict[str, Any]:
        return self.request({"cmd": "status"})

    def add_root(
        self,
        root: str,
        *,
        excludes: Sequence[str] = (),
        include_code: bool = False,
        deepseek_ocr: bool = False,
    ) -> dict[str, Any]:
        return self.request(
            {
                "cmd": "add_root",
                "root": root,
                "excludes": list(excludes),
                "include_code": include_code,
                "deepseek_ocr": deepseek_ocr,
            }
        )

    def remove_root(self, root: str) -> dict[str, Any]:
        return self.request({"cmd": "remove_root", "root": root})

    def list_roots(self) -> dict[str, Any]:
        return self.request({"cmd": "list_roots"})

    def index_folders(
        self,
        roots: Sequence[str],
        *,
        excludes: Sequence[str] | None = None,
        steps: int | None = None,
        batch_size: int = 32,
        pool: PoolMode = "mean",
        device: DeviceRequest = "auto",
        wait: bool = True,
        confirm_above_bytes: int | None = None,
        confirmed_roots: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Index ``roots``; without ``excludes``, each folder keeps its registered exclusions.

        With ``wait=False`` the reply names the request and the daemon ``instance`` its id belongs
        to (``status`` follows it while it reports that instance) and comes at once;
        ``confirm_above_bytes`` then asks for consent first, which ``confirmed_roots`` gives.
        """
        payload: dict[str, Any] = {
            "cmd": "index_folders",
            "roots": list(roots),
            "steps": steps,
            "batch_size": batch_size,
            "pool": pool,
            "device": device,
        }
        if excludes is not None:
            payload["excludes"] = list(excludes)
        if not wait:
            payload["wait"] = False
        if confirm_above_bytes is not None:
            payload["confirm"] = {"above_bytes": confirm_above_bytes}
        if confirmed_roots is not None:
            payload["confirmed_roots"] = list(confirmed_roots)
        return self.request(payload)

    def vectors(
        self,
        roots: Sequence[str] | None = None,
        *,
        layout_space_id: str | None = None,
        space_weights: Mapping[str, float] | None = None,
        since: float | None = None,
        pool: PoolMode = "mean",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"cmd": "vectors", "pool": pool}
        _select_space(payload, layout_space_id, space_weights)
        if since is not None:
            payload["since"] = since
        if roots is not None:
            payload["roots"] = list(roots)
        return self.request(payload)

    def embed_images(
        self,
        paths: Sequence[str],
        *,
        pool: PoolMode = "mean",
        persist: bool = False,
        device: DeviceRequest = "auto",
    ) -> dict[str, Any]:
        return self.request(
            {
                "cmd": "embed_images",
                "paths": list(paths),
                "pool": pool,
                "persist": persist,
                "device": device,
            }
        )

    def embed_text(
        self,
        texts: Sequence[str],
        *,
        instruction: str | None = None,
        pool: PoolMode = "mean",
        device: DeviceRequest = "auto",
    ) -> dict[str, Any]:
        return self.request(
            {
                "cmd": "embed_text",
                "texts": list(texts),
                "pool": pool,
                "device": device,
                "instruction": instruction,
            }
        )

    def score_texts(
        self,
        roots: Sequence[str],
        texts: Sequence[str],
        *,
        pool: PoolMode = "mean",
        device: DeviceRequest = "auto",
    ) -> dict[str, Any]:
        return self.request(
            {
                "cmd": "score_texts",
                "roots": list(roots),
                "texts": list(texts),
                "pool": pool,
                "device": device,
            }
        )

    def score_texts_paths(
        self,
        paths: Sequence[str],
        texts: Sequence[str],
        *,
        pool: PoolMode = "mean",
        device: DeviceRequest = "auto",
    ) -> dict[str, Any]:
        return self.request(
            {
                "cmd": "score_texts_paths",
                "paths": list(paths),
                "texts": list(texts),
                "pool": pool,
                "device": device,
            }
        )

    def search(
        self,
        query: str,
        *,
        kinds: Sequence[str] | None = None,
        roots: Sequence[str] | None = None,
        limit: int = 50,
        mode: SearchMode = "hybrid",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "cmd": "search",
            "query": query,
            "limit": limit,
            "mode": mode,
        }
        if kinds is not None:
            payload["kinds"] = list(kinds)
        if roots is not None:
            payload["roots"] = list(roots)
        return self.request(payload)

    def gpu_evict_if_idle(
        self,
        client: str,
        *,
        wait_s: float = 5.0,
        ttl_s: float = 30.0,
        active_job: bool = True,
    ) -> dict[str, Any]:
        return self.request(
            {
                "cmd": "gpu_evict_if_idle",
                "client": client,
                "wait_s": wait_s,
                "ttl_s": ttl_s,
                "active_job": active_job,
            }
        )

    def gpu_renew(
        self,
        lease_id: str,
        *,
        ttl_s: float = 30.0,
        active_job: bool = True,
    ) -> dict[str, Any]:
        return self.request(
            {
                "cmd": "gpu_renew",
                "lease_id": lease_id,
                "ttl_s": ttl_s,
                "active_job": active_job,
            }
        )

    def gpu_release(self, lease_id: str) -> dict[str, Any]:
        return self.request({"cmd": "gpu_release", "lease_id": lease_id})


class AsyncMediaIndexClient:
    """Asyncio NDJSON client for concurrent tests and async spatial servers."""

    def __init__(self, socket_path: Path | None = None) -> None:
        self.socket_path = socket_path or default_socket_path()

    async def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        encoded = _encode_request(payload)
        reader, writer = await asyncio.open_unix_connection(
            str(self.socket_path), limit=MAX_RESPONSE_BYTES
        )
        try:
            writer.write(encoded)
            await writer.drain()
            raw = await reader.readline()
        finally:
            writer.close()
            await writer.wait_closed()
        if not raw:
            raise MediaIndexClientError("eof", "Server closed socket without a response")
        resp: dict[str, Any] = json.loads(raw.decode("utf-8"))
        if not resp.get("ok"):
            err = resp.get("error") or {}
            raise MediaIndexClientError(
                str(err.get("code", "unknown")),
                str(err.get("message", "Unknown server error")),
            )
        return resp

    async def request_binary(self, payload: dict[str, Any]) -> BinaryVectorResponse:
        """Send one v2 binary-vector request and stream-read raw little-endian float32 data."""
        encoded = _encode_request(payload)
        reader, writer = await asyncio.open_unix_connection(
            str(self.socket_path), limit=MAX_RESPONSE_BYTES
        )
        try:
            writer.write(encoded)
            await writer.drain()
            raw_header = await reader.readline()
            if not raw_header:
                raise MediaIndexClientError("eof", "Server closed socket without a response")
            resp: dict[str, Any] = json.loads(raw_header.decode("utf-8"))
            if not resp.get("ok"):
                err = resp.get("error") or {}
                raise MediaIndexClientError(
                    str(err.get("code", "unknown")),
                    str(err.get("message", "Unknown server error")),
                )

            buffers, _ = _prepare_binary_buffers(resp)
            streams_out: dict[str, np.ndarray] = {}
            for stream_id, arr, byte_length in buffers:
                dst = memoryview(arr).cast("B")
                pos = 0
                while pos < byte_length:
                    want = min(BINARY_CHUNK_BYTES, byte_length - pos)
                    chunk = await reader.read(want)
                    if not chunk:
                        raise MediaIndexClientError(
                            "eof",
                            f"Server closed socket mid-stream for {stream_id!r} "
                            f"({pos}/{byte_length} bytes received)",
                        )
                    end = pos + len(chunk)
                    dst[pos:end] = chunk
                    pos = end
                streams_out[stream_id] = arr
        finally:
            writer.close()
            await writer.wait_closed()
        return BinaryVectorResponse(header=resp, streams=streams_out)

    async def list_spaces(self, roots: Sequence[str] | None = None) -> dict[str, Any]:
        """List stored spaces, dimensions, file counts and text support."""
        return await self.request(
            {"cmd": "list_spaces", "roots": list(roots) if roots is not None else None}
        )

    async def project_manifold(
        self,
        paths: Sequence[str] | None = None,
        *,
        roots: Sequence[str] | None = None,
        space_weights: Mapping[str, float] | None = None,
        method: str = "tsne_3d",
        params: Mapping[str, Any] | None = None,
        device: DeviceRequest = "auto",
        force_refit: bool = False,
        align_modalities: bool = True,
    ) -> dict[str, Any]:
        """Fit or reuse a 2D or 3D layout for the selected catalog."""
        return await self.request(
            {
                "cmd": "project_manifold",
                **_catalog_payload(paths, roots, space_weights),
                "method": method,
                "params": dict(params) if params is not None else None,
                "device": device,
                "force_refit": force_refit,
                "align_modalities": align_modalities,
            }
        )

    async def exemplar_axis(
        self,
        positive_paths: Sequence[str],
        negative_paths: Sequence[str],
        *,
        paths: Sequence[str] | None = None,
        roots: Sequence[str] | None = None,
        space_weights: Mapping[str, float] | None = None,
        solver: str = "ridge",
        ridge_lambda: float = 0.08,
        align_modalities: bool = False,
    ) -> dict[str, Any]:
        """Score a catalog along the direction defined by two sets of examples."""
        return await self.request(
            {
                "cmd": "exemplar_axis",
                **_catalog_payload(paths, roots, space_weights),
                "positive_paths": list(positive_paths),
                "negative_paths": list(negative_paths),
                "solver": solver,
                "ridge_lambda": ridge_lambda,
                "align_modalities": align_modalities,
            }
        )

    async def vectors(
        self,
        roots: Sequence[str] | None = None,
        *,
        layout_space_id: str | None = None,
        space_weights: Mapping[str, float] | None = None,
        since: float | None = None,
        pool: PoolMode = "mean",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"cmd": "vectors", "pool": pool}
        _select_space(payload, layout_space_id, space_weights)
        if since is not None:
            payload["since"] = since
        if roots is not None:
            payload["roots"] = list(roots)
        return await self.request(payload)

    async def embed_text(
        self,
        texts: Sequence[str],
        *,
        instruction: str | None = None,
        pool: PoolMode = "mean",
        device: DeviceRequest = "auto",
    ) -> dict[str, Any]:
        return await self.request(
            {
                "cmd": "embed_text",
                "texts": list(texts),
                "pool": pool,
                "device": device,
                "instruction": instruction,
            }
        )

    async def hello(
        self,
        *,
        client: str | None = None,
        protocol_version: int | None = None,
        pool: PoolMode | None = None,
    ) -> dict[str, Any]:
        """Negotiate protocol v2 capabilities and inspect per-modality embedding spaces."""
        payload: dict[str, Any] = {"cmd": "hello"}
        if client is not None:
            payload["client"] = client
        if protocol_version is not None:
            payload["protocol_version"] = protocol_version
        if pool is not None:
            payload["pool"] = pool
        return await self.request(payload)

    @overload
    async def embed_paths(
        self,
        paths: Sequence[str],
        *,
        persist: bool = False,
        device: DeviceRequest = "auto",
        pool: PoolMode | None = None,
        known_digests: KnownDigestsArg | None = None,
        layout_space_id: str | None = None,
        space_weights: Mapping[str, float] | None = None,
        binary: Literal[True],
    ) -> BinaryVectorResponse: ...

    @overload
    async def embed_paths(
        self,
        paths: Sequence[str],
        *,
        persist: bool = False,
        device: DeviceRequest = "auto",
        pool: PoolMode | None = None,
        known_digests: KnownDigestsArg | None = None,
        layout_space_id: str | None = None,
        space_weights: Mapping[str, float] | None = None,
        binary: Literal[False] = False,
    ) -> dict[str, Any]: ...

    async def embed_paths(
        self,
        paths: Sequence[str],
        *,
        persist: bool = False,
        device: DeviceRequest = "auto",
        pool: PoolMode | None = None,
        known_digests: KnownDigestsArg | None = None,
        layout_space_id: str | None = None,
        space_weights: Mapping[str, float] | None = None,
        binary: bool = False,
    ) -> dict[str, Any] | BinaryVectorResponse:
        """Embed mixed-modality paths with SHA-256 change detection and optional binary output."""
        payload = _build_embed_paths_payload(
            paths,
            persist=persist,
            device=device,
            pool=pool,
            known_digests=known_digests,
            binary=binary,
        )
        _select_space(payload, layout_space_id, space_weights)
        if binary:
            return await self.request_binary(payload)
        return await self.request(payload)

    async def vectors_binary(
        self,
        roots: Sequence[str] | None = None,
        *,
        layout_space_id: str | None = None,
        space_weights: Mapping[str, float] | None = None,
        pool: PoolMode = "mean",
        since: float | None = None,
    ) -> BinaryVectorResponse:
        """Fetch permanently indexed vectors using v2 binary float32 streaming."""
        payload: dict[str, Any] = {"cmd": "vectors", "pool": pool, "binary": True}
        _select_space(payload, layout_space_id, space_weights)
        if since is not None:
            payload["since"] = since
        if roots is not None:
            payload["roots"] = list(roots)
        return await self.request_binary(payload)

    async def score_paths(
        self,
        paths: Sequence[str],
        queries: str | Sequence[str],
        *,
        instruction: str | None = None,
        device: DeviceRequest = "auto",
        pool: PoolMode | None = None,
        known_digests: KnownDigestsArg | None = None,
        persist: bool = False,
    ) -> dict[str, Any]:
        """Score mixed-modality paths against one or more text queries."""
        return await self.request(
            _build_score_paths_payload(
                paths,
                queries,
                instruction=instruction,
                device=device,
                pool=pool,
                known_digests=known_digests,
                persist=persist,
            )
        )

    async def search_paths(
        self,
        paths: Sequence[str],
        query: str,
        *,
        top_k: int = 50,
        mode: SearchMode = "hybrid",
        min_score: float | None = None,
        device: DeviceRequest = "auto",
        pool: PoolMode | None = None,
        modalities: Sequence[str] | None = None,
        persist: bool = False,
    ) -> dict[str, Any]:
        """Search an explicit mixed-modality path set and return provenance-tagged hits."""
        return await self.request(
            _build_search_paths_payload(
                paths,
                query,
                top_k=top_k,
                mode=mode,
                min_score=min_score,
                device=device,
                pool=pool,
                modalities=modalities,
                persist=persist,
            )
        )
