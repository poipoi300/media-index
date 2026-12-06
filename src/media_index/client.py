"""Minimal synchronous and asynchronous Unix socket client for media-index v1."""

from __future__ import annotations

import asyncio
import json
import socket
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from media_index.protocol import DeviceRequest, PoolMode, SearchMode
from media_index.server import default_socket_path

# Allow large catalog vector/score responses without clipping at the 16 MiB request cap.
MAX_RESPONSE_BYTES = 256 * 1024 * 1024


class MediaIndexClientError(RuntimeError):
    """Raised when the media-index daemon returns an error envelope."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


class MediaIndexClient:
    """Synchronous NDJSON client over a Unix domain socket."""

    def __init__(self, socket_path: Path | None = None, *, timeout_s: float = 30.0) -> None:
        self.socket_path = socket_path or default_socket_path()
        self.timeout_s = timeout_s

    def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Send one v1 JSON request and return the decoded response dictionary."""
        encoded = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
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

        With ``wait=False`` the reply names the request (``status`` follows it) and comes at once;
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
        pool: PoolMode = "mean",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"cmd": "vectors", "pool": pool}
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
        pool: PoolMode = "mean",
        device: DeviceRequest = "auto",
    ) -> dict[str, Any]:
        return self.request(
            {"cmd": "embed_text", "texts": list(texts), "pool": pool, "device": device}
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
        reader, writer = await asyncio.open_unix_connection(
            str(self.socket_path), limit=MAX_RESPONSE_BYTES
        )
        try:
            encoded = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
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
