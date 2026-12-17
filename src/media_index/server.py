"""Asyncio Unix domain socket server implementing media-index protocol v1 and v2.

Protocol v1 uses newline-delimited JSON (NDJSON) for both requests and responses.
Protocol v2 extends the same Unix socket backwards-compatibly via ``hello`` negotiation,
mixed-modality path-set commands (``embed_paths``, ``score_paths``, ``search_paths``),
and chunked binary vector streaming (a single UTF-8 JSON metadata line followed
immediately by ``total_binary_bytes`` of raw little-endian IEEE-754 ``float32`` bytes).
"""

from __future__ import annotations

import asyncio
import json
import os
import select
import socket
import stat
from contextlib import suppress
from pathlib import Path
from typing import Any

from media_index.indexer import MediaIndexer
from media_index.manifold import validate_weights
from media_index.protocol import (
    BINARY_CHUNK_BYTES,
    MAX_JSON_RESPONSE_BYTES,
    MISSING,
    PROTOCOL_VERSION,
    PROTOCOL_VERSION_V2,
    BinaryResponse,
    PoolMode,
    ProtocolError,
    error_response,
    ok_response,
    optional_paths,
    optional_string,
    validate_bool,
    validate_device,
    validate_known_digests,
    validate_modalities,
    validate_non_negative_float,
    validate_non_negative_int,
    validate_optional_finite_float,
    validate_pool,
    validate_positive_int,
    validate_search_mode,
    validate_str_list,
)

MAX_REQUEST_BYTES = 16 * 1024 * 1024
V2_COMMANDS: frozenset[str] = frozenset(
    {
        "hello",
        "embed_paths",
        "score_paths",
        "search_paths",
        "list_spaces",
        "project_manifold",
        "exemplar_axis",
    }
)


def default_socket_path() -> Path:
    """Resolve the default Unix socket path under $XDG_RUNTIME_DIR."""
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    if runtime:
        return Path(runtime) / "media-index.sock"
    return Path.home() / ".cache" / "media-index" / "media-index.sock"


def default_db_path() -> Path:
    """Resolve the default SQLite database path under $XDG_DATA_HOME."""
    data_home = os.environ.get("XDG_DATA_HOME")
    base = Path(data_home) if data_home else Path.home() / ".local" / "share"
    return base / "media-index" / "index.db"


def _bind_private_unix_socket(socket_path: Path) -> socket.socket:
    """Validate and bind a private 0600 Unix socket synchronously before yielding."""
    socket_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        st = socket_path.lstat()
    except FileNotFoundError:
        st = None

    if st is not None:
        if not stat.S_ISSOCK(st.st_mode):
            raise RuntimeError(f"Refusing to overwrite non-socket path: {socket_path}")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
            probe.settimeout(0.5)
            try:
                probe.connect(str(socket_path))
            except (ConnectionRefusedError, FileNotFoundError):
                socket_path.unlink()
            except OSError as exc:
                raise RuntimeError(f"Socket path is already occupied: {socket_path}") from exc
            else:
                raise RuntimeError(
                    f"Another media-index daemon is already listening on {socket_path}"
                )

    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    old_umask = os.umask(0o177)
    bound = False
    try:
        sock.bind(str(socket_path))
        bound = True
        os.chmod(socket_path, 0o600)
        sock.setblocking(False)
    except BaseException:
        sock.close()
        if bound:
            with suppress(OSError):
                socket_path.unlink()
        raise
    finally:
        os.umask(old_umask)
    return sock


class MediaIndexServer:
    """Unix domain socket server serving v1 NDJSON and v2 binary-streaming responses."""

    def __init__(
        self,
        indexer: MediaIndexer,
        socket_path: Path,
        *,
        max_response_bytes: int = MAX_JSON_RESPONSE_BYTES,
        binary_chunk_bytes: int = BINARY_CHUNK_BYTES,
    ) -> None:
        self.indexer = indexer
        self.socket_path = socket_path
        self.max_response_bytes = max_response_bytes
        self.binary_chunk_bytes = binary_chunk_bytes
        self._server: asyncio.AbstractServer | None = None
        self._listen_sock: socket.socket | None = None
        self._owned_socket = False
        self._client_tasks: set[asyncio.Task[None]] = set()
        self._client_writers: set[asyncio.StreamWriter] = set()
        self._client_socks: set[Any] = set()
        self._pending_handshakes: set[asyncio.StreamReaderProtocol] = set()
        self._newly_accepted: set[asyncio.Task[None]] = set()
        self._stopping = False
        self._stop_event = asyncio.Event()
        self.indexer.set_control_barrier(self._drain_control_boundary)

    def _make_client_protocol(self) -> asyncio.StreamReaderProtocol:
        loop = asyncio.get_running_loop()
        # readline() checks bytes before '\n', so limit=MAX_REQUEST_BYTES - 1 caps the full line.
        reader = asyncio.StreamReader(limit=MAX_REQUEST_BYTES - 1, loop=loop)

        def _on_connected(
            r: asyncio.StreamReader,
            w: asyncio.StreamWriter,
        ) -> None:
            self._pending_handshakes.discard(protocol)
            self._accept_client(r, w)

        protocol = asyncio.StreamReaderProtocol(reader, _on_connected, loop=loop)
        self._pending_handshakes.add(protocol)
        return protocol

    async def start(self) -> None:
        """Bind privately (no umask across await) and start listening."""
        sock = _bind_private_unix_socket(self.socket_path)
        self._listen_sock = sock
        self._owned_socket = True
        self._stopping = False
        self._stop_event = asyncio.Event()
        try:
            # Retain the asyncio Server before registering the listener with the
            # event-loop selector so cancellation during start_serving() can
            # unregister the listener cleanly via server.close().
            loop = asyncio.get_running_loop()
            self._server = await loop.create_unix_server(
                self._make_client_protocol,
                sock=sock,
                start_serving=False,
            )
            await self._server.start_serving()
            if self._stopping:
                await self.stop()
        except BaseException:
            if self._server is not None:
                self._server.close()
                self._server = None
            else:
                with suppress(OSError):
                    sock.close()
            self._listen_sock = None
            self._pending_handshakes.clear()
            self._unlink_owned_socket()
            self._stop_event.set()
            raise

    def _unlink_owned_socket(self) -> None:
        """Remove the socket path if owned by this server instance."""
        if not self._owned_socket:
            return
        with suppress(OSError):
            st = self.socket_path.lstat()
            if stat.S_ISSOCK(st.st_mode):
                self.socket_path.unlink()
        self._owned_socket = False

    async def stop(self) -> None:
        """Close admission and the listener, end every indexing request, disconnect idle
        clients, drain in-flight RPCs, and unlink the socket."""
        # Admission closes first, and every task running a request ends, whatever started it,
        # before clients drain and before whoever owns the store closes it.
        self.indexer.stop_admitting()
        self.indexer.gpu.close_idle_unload()
        self._stopping = True
        self._stop_event.set()
        if self._server is not None:
            self._server.close()
        self._listen_sock = None
        for writer in list(self._client_writers):
            with suppress(Exception):
                writer.transport.abort()
        await self.indexer.end_requests()
        if self._client_tasks:
            await asyncio.gather(*list(self._client_tasks), return_exceptions=True)
        self.indexer.gpu.close_idle_unload()
        if self._server is not None:
            with suppress(Exception):
                await self._server.wait_closed()
            self._server = None
        self._unlink_owned_socket()

    async def serve_forever(self) -> None:
        """Run the socket server until ``stop()`` or cancellation."""
        await self.start()
        try:
            await self._stop_event.wait()
        finally:
            await self.stop()

    async def _drain_control_boundary(self) -> None:
        """Service pending socket accepts and queued control requests before committing."""
        loop = asyncio.get_running_loop()
        await asyncio.sleep(0)
        deadline = loop.time() + 0.05
        quiet_ticks = 0
        while loop.time() < deadline:
            watch_fds: list[int] = []
            if self._listen_sock is not None:
                fd = self._listen_sock.fileno()
                if fd >= 0:
                    watch_fds.append(fd)
            for sock in list(self._client_socks):
                try:
                    fd = int(sock.fileno())
                except (OSError, ValueError):
                    continue
                if fd >= 0:
                    watch_fds.append(fd)
            readable: list[int] = []
            if watch_fds:
                try:
                    readable, _, _ = select.select(watch_fds, [], [], 0.0)
                except OSError:
                    readable = []
            if readable or self._pending_handshakes or self._newly_accepted:
                # Keep yielding a few turns after kernel-level activity so asyncio's
                # accept -> transport -> protocol -> readline chain completes.
                quiet_ticks = 3
                await asyncio.sleep(0)
                continue
            if quiet_ticks > 0:
                quiet_ticks -= 1
                await asyncio.sleep(0)
                continue
            break

    def _accept_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        task = asyncio.create_task(self._handle_client(reader, writer))
        self._client_tasks.add(task)
        self._client_writers.add(writer)
        self._newly_accepted.add(task)
        sock = writer.get_extra_info("socket")
        has_fileno = sock is not None and callable(getattr(sock, "fileno", None))
        if has_fileno:
            self._client_socks.add(sock)

        def _cleanup(done: asyncio.Task[None]) -> None:
            self._client_tasks.discard(done)
            self._client_writers.discard(writer)
            self._newly_accepted.discard(done)
            if has_fileno:
                self._client_socks.discard(sock)

        task.add_done_callback(_cleanup)

    async def _send_json(self, writer: asyncio.StreamWriter, payload: dict[str, Any]) -> None:
        encoded = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        if len(encoded) > self.max_response_bytes:
            ver = int(payload.get("protocol_version", PROTOCOL_VERSION))
            err = error_response(
                "response_too_large",
                f"JSON response exceeded {self.max_response_bytes} bytes; "
                're-run with "binary": true to stream raw float32 vectors.',
                protocol_version=ver,
            )
            encoded = (json.dumps(err, separators=(",", ":")) + "\n").encode("utf-8")
        writer.write(encoded)
        await writer.drain()

    async def _send_response(
        self,
        writer: asyncio.StreamWriter,
        response: dict[str, Any] | BinaryResponse,
    ) -> None:
        if isinstance(response, BinaryResponse):
            header = ok_response(response.payload, protocol_version=response.protocol_version)
            header_bytes = (json.dumps(header, separators=(",", ":")) + "\n").encode("utf-8")
            if len(header_bytes) > self.max_response_bytes:
                await self._send_json(
                    writer,
                    error_response(
                        "response_too_large",
                        f"Binary response header exceeded {self.max_response_bytes} bytes",
                        protocol_version=response.protocol_version,
                    ),
                )
                return
            writer.write(header_bytes)
            await writer.drain()
            for stream in response.streams:
                for chunk in stream.iter_bytes(self.binary_chunk_bytes):
                    if self._stopping:
                        return
                    writer.write(chunk)
                    await writer.drain()
            return
        await self._send_json(writer, response)

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        current_task = asyncio.current_task()
        try:
            while not self._stopping:
                try:
                    raw_line = await reader.readline()
                except ValueError:
                    if current_task is not None:
                        self._newly_accepted.discard(current_task)
                    await self._send_json(
                        writer,
                        error_response(
                            "frame_too_large",
                            f"Request frame exceeded {MAX_REQUEST_BYTES} bytes",
                        ),
                    )
                    break
                if not raw_line:
                    if current_task is not None:
                        self._newly_accepted.discard(current_task)
                    break
                response: dict[str, Any] | BinaryResponse | None = await self._dispatch_frame(
                    raw_line
                )
                raw_line = b""
                if current_task is not None:
                    self._newly_accepted.discard(current_task)
                try:
                    if not self._stopping and response is not None:
                        await self._send_response(writer, response)
                finally:
                    response = None
        except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
            pass
        finally:
            if current_task is not None:
                self._newly_accepted.discard(current_task)
            if self._stopping:
                with suppress(Exception):
                    writer.transport.abort()
            else:
                writer.close()
                with suppress(Exception):
                    await writer.wait_closed()

    async def _dispatch_frame(self, raw_line: bytes) -> dict[str, Any] | BinaryResponse:
        """Parse and dispatch one NDJSON request line to a JSON or binary response."""
        current_task = asyncio.current_task()
        try:
            payload = json.loads(raw_line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
            if current_task is not None:
                self._newly_accepted.discard(current_task)
            return error_response("invalid_json", f"Malformed JSON request: {exc}")
        if not isinstance(payload, dict):
            if current_task is not None:
                self._newly_accepted.discard(current_task)
            return error_response("invalid_request", "Request body must be a JSON object")
        cmd = payload.get("cmd")
        is_v2 = isinstance(cmd, str) and (
            cmd in V2_COMMANDS
            or (
                cmd == "vectors"
                and (
                    payload.get("binary") is True
                    or payload.get("space_weights") is not None
                    or payload.get("layout_space_id") is not None
                )
            )
        )
        proto_ver = PROTOCOL_VERSION_V2 if is_v2 else PROTOCOL_VERSION
        try:
            result = await self._dispatch(payload)
            if isinstance(result, BinaryResponse):
                return result
            return ok_response(result, protocol_version=proto_ver)
        except ProtocolError as exc:
            return error_response(exc.code, exc.message, protocol_version=proto_ver)
        except Exception as exc:
            return error_response("internal_error", str(exc), protocol_version=proto_ver)

    async def dispatch_raw(self, raw_line: bytes) -> dict[str, Any]:
        """Parse and dispatch one NDJSON request line, returning the JSON envelope."""
        frame = await self._dispatch_frame(raw_line)
        if isinstance(frame, BinaryResponse):
            return ok_response(frame.payload, protocol_version=frame.protocol_version)
        return frame

    async def dispatch(self, req: dict[str, Any]) -> dict[str, Any]:
        """Dispatch a parsed v1 or v2 request object and return its JSON payload dictionary."""
        result = await self._dispatch(req)
        if isinstance(result, BinaryResponse):
            return result.payload
        return result

    async def _dispatch(self, req: dict[str, Any]) -> dict[str, Any] | BinaryResponse:
        """Dispatch a parsed v1 or v2 request object (preserving binary stream payloads)."""
        cmd = req.get("cmd")
        current_task = asyncio.current_task()
        if not isinstance(cmd, str) or not cmd:
            if current_task is not None:
                self._newly_accepted.discard(current_task)
            raise ProtocolError("invalid_request", "Missing string 'cmd' field")

        if cmd == "pause":
            res = self.indexer.pause()
            if current_task is not None:
                self._newly_accepted.discard(current_task)
            return res

        # Non-pause commands may await long work (indexing, inference, lease waits);
        # release the control-boundary handshake marker before suspending.
        if current_task is not None:
            self._newly_accepted.discard(current_task)

        if cmd == "hello":
            raw_client = req.get("client", MISSING)
            client_name: str | None = None
            if raw_client is not MISSING and raw_client is not None:
                if not isinstance(raw_client, str):
                    raise ProtocolError("invalid_request", "Field 'client' must be a string")
                client_name = raw_client
            raw_ver = req.get("protocol_version", MISSING)
            req_ver: int | None = (
                None
                if raw_ver is MISSING or raw_ver is None
                else validate_positive_int(raw_ver, "protocol_version")
            )
            raw_pool = req.get("pool", MISSING)
            hello_pool: PoolMode | None = (
                None if raw_pool is MISSING or raw_pool is None else validate_pool(raw_pool)
            )
            return self.indexer.hello(
                client=client_name,
                protocol_version=req_ver,
                pool=hello_pool,
            )

        if cmd == "status":
            return await self.indexer.status()

        if cmd == "resume":
            wait_resume = validate_bool(req.get("wait", MISSING), "wait", default=True)
            return await self.indexer.resume(wait=wait_resume)

        if cmd == "add_root":
            root = req.get("root")
            if not isinstance(root, str) or not root.strip():
                raise ProtocolError("invalid_request", "'root' must be a non-empty string")
            excludes = validate_str_list(req.get("excludes", []), "excludes")
            include_code = validate_bool(
                req.get("include_code", MISSING), "include_code", default=False
            )
            deepseek_ocr = validate_bool(
                req.get("deepseek_ocr", MISSING), "deepseek_ocr", default=False
            )
            return self.indexer.add_root(
                root,
                excludes=excludes,
                include_code=include_code,
                deepseek_ocr=deepseek_ocr,
            )

        if cmd == "remove_root":
            root = req.get("root")
            if not isinstance(root, str) or not root.strip():
                raise ProtocolError("invalid_request", "'root' must be a non-empty string")
            return self.indexer.remove_root(root)

        if cmd == "list_roots":
            return self.indexer.list_roots()

        if cmd == "estimate":
            roots = validate_str_list(req.get("roots", MISSING), "roots", allow_empty=False)
            # Absent: each folder keeps its registered (or inherited) exclusions.
            raw_excludes = req.get("excludes", MISSING)
            kept_excludes = (
                None
                if raw_excludes is MISSING or raw_excludes is None
                else validate_str_list(raw_excludes, "excludes")
            )
            raw_code = req.get("include_code", MISSING)
            est_include_code: bool | None = (
                None
                if raw_code is MISSING or raw_code is None
                else validate_bool(raw_code, "include_code")
            )
            est_device = validate_device(req.get("device", MISSING))
            return await self.indexer.estimate(
                roots,
                excludes=kept_excludes,
                include_code=est_include_code,
                device=est_device,
            )

        if cmd == "index_folders":
            roots = validate_str_list(req.get("roots", MISSING), "roots", allow_empty=False)
            # Absent: each folder keeps its registered (or inherited) exclusions.
            raw_excludes = req.get("excludes", MISSING)
            kept_excludes = (
                None
                if raw_excludes is MISSING or raw_excludes is None
                else validate_str_list(raw_excludes, "excludes")
            )
            raw_steps = req.get("steps", MISSING)
            steps = (
                None
                if raw_steps is MISSING or raw_steps is None
                else validate_positive_int(raw_steps, "steps")
            )
            batch_size = validate_positive_int(
                req.get("batch_size", MISSING), "batch_size", default=32
            )
            pool = validate_pool(req.get("pool", MISSING))
            device = validate_device(req.get("device", MISSING))
            raw_code = req.get("include_code", MISSING)
            idx_include_code: bool | None = (
                None
                if raw_code is MISSING or raw_code is None
                else validate_bool(raw_code, "include_code")
            )
            wait = validate_bool(req.get("wait", MISSING), "wait", default=True)
            raw_confirm = req.get("confirm", MISSING)
            confirm_above_bytes: int | None = None
            if raw_confirm is not MISSING:
                if not isinstance(raw_confirm, dict):
                    raise ProtocolError("invalid_request", "Field 'confirm' must be an object")
                confirm_above_bytes = validate_non_negative_int(
                    raw_confirm.get("above_bytes", MISSING), "confirm.above_bytes"
                )
            raw_confirmed = req.get("confirmed_roots", MISSING)
            confirmed_roots = (
                None
                if raw_confirmed is MISSING
                else validate_str_list(raw_confirmed, "confirmed_roots")
            )
            return await self.indexer.index_folders(
                roots,
                excludes=kept_excludes,
                steps=steps,
                batch_size=batch_size,
                pool=pool,
                device=device,
                include_code=idx_include_code,
                wait=wait,
                confirm_above_bytes=confirm_above_bytes,
                confirmed_roots=confirmed_roots,
            )

        if cmd == "list_spaces":
            return self.indexer.list_spaces(roots=optional_paths(req.get("roots"), "roots"))

        if cmd in ("vectors", "embed_paths", "project_manifold", "exemplar_axis"):
            raw_weights = req.get("space_weights")
            weights = None if raw_weights is None else validate_weights(raw_weights)
            layout_id = optional_string(req.get("layout_space_id"), "layout_space_id")
            if layout_id is not None and (
                not layout_id.strip()
                or weights is not None
                or cmd not in ("vectors", "embed_paths")
            ):
                raise ProtocolError(
                    "invalid_request", "Select one layout_space_id or space_weights"
                )

        if cmd in ("project_manifold", "exemplar_axis"):
            selected_paths = optional_paths(req.get("paths"), "paths")
            selected_roots = optional_paths(req.get("roots"), "roots")
            if cmd == "project_manifold":
                return await self.indexer.project_manifold(
                    paths=selected_paths,
                    roots=selected_roots,
                    space_weights=weights,
                    method=req.get("method", "tsne_3d"),
                    params=req.get("params"),
                    device=validate_device(req.get("device", MISSING)),
                    force_refit=validate_bool(
                        req.get("force_refit", MISSING), "force_refit", default=False
                    ),
                    align_modalities=validate_bool(
                        req.get("align_modalities", MISSING), "align_modalities", default=True
                    ),
                )
            return await self.indexer.exemplar_axis(
                validate_str_list(req.get("positive_paths"), "positive_paths", allow_empty=False),
                validate_str_list(req.get("negative_paths"), "negative_paths", allow_empty=False),
                paths=selected_paths,
                roots=selected_roots,
                space_weights=weights,
                solver=req.get("solver", "ridge"),
                ridge_lambda=req.get("ridge_lambda", 0.08),
                align_modalities=validate_bool(
                    req.get("align_modalities", MISSING), "align_modalities", default=False
                ),
            )

        if cmd == "vectors":
            raw_roots = req.get("roots", MISSING)
            vec_roots: list[str] | None = (
                None
                if raw_roots is MISSING or raw_roots is None
                else validate_str_list(raw_roots, "roots")
            )
            since = validate_optional_finite_float(req.get("since", MISSING), "since")
            if since is not None and since < 0.0:
                raise ProtocolError("invalid_request", "Field 'since' must be >= 0")
            binary = validate_bool(req.get("binary", MISSING), "binary", default=False)
            if binary:
                raw_pool = req.get("pool", MISSING)
                bin_pool: PoolMode | None = (
                    None if raw_pool is MISSING or raw_pool is None else validate_pool(raw_pool)
                )
                return self.indexer.vectors_binary(
                    roots=vec_roots,
                    pool=bin_pool,
                    since=since,
                    layout_space_id=layout_id,
                    space_weights=weights,
                )
            pool = validate_pool(req.get("pool", MISSING))
            return self.indexer.vectors(
                roots=vec_roots,
                pool=pool,
                since=since,
                layout_space_id=layout_id,
                space_weights=weights,
            )

        if cmd == "embed_paths":
            paths = validate_str_list(req.get("paths", MISSING), "paths", allow_empty=True)
            persist = validate_bool(req.get("persist", MISSING), "persist", default=False)
            device = validate_device(req.get("device", MISSING))
            raw_pool = req.get("pool", MISSING)
            v2_pool: PoolMode | None = (
                None if raw_pool is MISSING or raw_pool is None else validate_pool(raw_pool)
            )
            known_digests = validate_known_digests(
                req.get("known_digests", MISSING), path_count=len(paths)
            )
            binary = validate_bool(req.get("binary", MISSING), "binary", default=False)
            return await self.indexer.embed_paths(
                paths,
                persist=persist,
                device=device,
                pool=v2_pool,
                known_digests=known_digests,
                binary=binary,
                max_json_bytes=self.max_response_bytes,
                layout_space_id=layout_id,
                space_weights=weights,
            )

        if cmd == "score_paths":
            paths = validate_str_list(req.get("paths", MISSING), "paths", allow_empty=True)
            has_queries = "queries" in req
            has_query = "query" in req
            if has_queries and has_query:
                raise ProtocolError(
                    "invalid_request", "Specify either 'queries' or 'query', not both"
                )
            if has_queries:
                queries = validate_str_list(req["queries"], "queries", allow_empty=True)
            elif has_query:
                single = req["query"]
                if not isinstance(single, str):
                    raise ProtocolError("invalid_request", "Field 'query' must be a string")
                queries = [single]
            else:
                raise ProtocolError(
                    "invalid_request", "Missing 'queries' (list of strings) or 'query' (string)"
                )
            device = validate_device(req.get("device", MISSING))
            raw_pool = req.get("pool", MISSING)
            score_pool: PoolMode | None = (
                None if raw_pool is MISSING or raw_pool is None else validate_pool(raw_pool)
            )
            known_digests = validate_known_digests(
                req.get("known_digests", MISSING), path_count=len(paths)
            )
            persist = validate_bool(req.get("persist", MISSING), "persist", default=False)
            return await self.indexer.score_paths(
                paths,
                queries,
                device=device,
                pool=score_pool,
                instruction=optional_string(req.get("instruction"), "instruction"),
                known_digests=known_digests,
                persist=persist,
            )

        if cmd == "search_paths":
            paths = validate_str_list(req.get("paths", MISSING), "paths", allow_empty=True)
            query = req.get("query")
            if not isinstance(query, str):
                raise ProtocolError("invalid_request", "'query' must be a string")
            raw_top_k = req.get("top_k", MISSING)
            top_k = 50 if raw_top_k is MISSING else validate_non_negative_int(raw_top_k, "top_k")
            min_score = validate_optional_finite_float(
                req.get("min_score", MISSING),
                "min_score",
                min_value=0.0,
                max_value=1.0,
            )
            device = validate_device(req.get("device", MISSING))
            raw_pool = req.get("pool", MISSING)
            search_pool: PoolMode | None = (
                None if raw_pool is MISSING or raw_pool is None else validate_pool(raw_pool)
            )
            modalities = validate_modalities(req.get("modalities", MISSING), "modalities")
            persist = validate_bool(req.get("persist", MISSING), "persist", default=False)
            return await self.indexer.search_paths(
                paths,
                query,
                top_k=top_k,
                min_score=min_score,
                device=device,
                pool=search_pool,
                mode=validate_search_mode(req.get("mode", MISSING)),
                modalities=modalities,
                persist=persist,
            )

        if cmd == "embed_text":
            texts = validate_str_list(req.get("texts", MISSING), "texts", allow_empty=True)
            pool = validate_pool(req.get("pool", MISSING))
            device = validate_device(req.get("device", MISSING))
            return await self.indexer.embed_text(
                texts,
                pool=pool,
                device=device,
                instruction=optional_string(req.get("instruction"), "instruction"),
            )

        if cmd == "embed_images":
            paths = validate_str_list(req.get("paths", MISSING), "paths", allow_empty=True)
            pool = validate_pool(req.get("pool", MISSING))
            persist = validate_bool(req.get("persist", MISSING), "persist", default=False)
            device = validate_device(req.get("device", MISSING))
            return await self.indexer.embed_images(paths, pool=pool, persist=persist, device=device)

        if cmd == "score_texts":
            roots = validate_str_list(req.get("roots", MISSING), "roots", allow_empty=False)
            texts = validate_str_list(req.get("texts", MISSING), "texts", allow_empty=True)
            pool = validate_pool(req.get("pool", MISSING))
            device = validate_device(req.get("device", MISSING))
            return await self.indexer.score_texts(
                roots=roots, texts=texts, pool=pool, device=device
            )

        if cmd == "score_texts_paths":
            paths = validate_str_list(req.get("paths", MISSING), "paths", allow_empty=True)
            texts = validate_str_list(req.get("texts", MISSING), "texts", allow_empty=True)
            pool = validate_pool(req.get("pool", MISSING))
            device = validate_device(req.get("device", MISSING))
            return await self.indexer.score_texts_paths(
                paths=paths, texts=texts, pool=pool, device=device
            )

        if cmd == "search":
            query = req.get("query")
            if not isinstance(query, str):
                raise ProtocolError("invalid_request", "'query' must be a string")
            raw_kinds = req.get("kinds", MISSING)
            kinds = (
                None
                if raw_kinds is MISSING or raw_kinds is None
                else validate_str_list(raw_kinds, "kinds")
            )
            raw_roots = req.get("roots", MISSING)
            search_roots: list[str] | None = (
                None
                if raw_roots is MISSING or raw_roots is None
                else validate_str_list(raw_roots, "roots")
            )
            limit = validate_positive_int(req.get("limit", MISSING), "limit", default=50)
            pool = validate_pool(req.get("pool", MISSING))
            device = validate_device(req.get("device", MISSING))
            mode = validate_search_mode(req.get("mode", MISSING))
            return await self.indexer.search(
                query=query,
                kinds=kinds,
                roots=search_roots,
                limit=limit,
                pool=pool,
                device=device,
                mode=mode,
            )

        if cmd == "gpu_evict_if_idle":
            client = req.get("client")
            if not isinstance(client, str) or not client.strip():
                raise ProtocolError("invalid_request", "'client' must be a non-empty string")
            wait_s = validate_non_negative_float(req.get("wait_s", MISSING), "wait_s", default=5.0)
            ttl_s = validate_non_negative_float(req.get("ttl_s", MISSING), "ttl_s", default=30.0)
            active_job = validate_bool(req.get("active_job", MISSING), "active_job", default=True)
            return await self.indexer.gpu.evict_if_idle(
                client=client, wait_s=wait_s, ttl_s=ttl_s, active_job=active_job
            )

        if cmd == "gpu_renew":
            lease_id = req.get("lease_id")
            if not isinstance(lease_id, str) or not lease_id:
                raise ProtocolError("invalid_request", "'lease_id' must be a non-empty string")
            ttl_s = validate_non_negative_float(req.get("ttl_s", MISSING), "ttl_s", default=30.0)
            active_job = validate_bool(req.get("active_job", MISSING), "active_job", default=True)
            return await self.indexer.gpu.renew_lease(
                lease_id=lease_id, ttl_s=ttl_s, active_job=active_job
            )

        if cmd == "gpu_release":
            lease_id = req.get("lease_id")
            if not isinstance(lease_id, str) or not lease_id:
                raise ProtocolError("invalid_request", "'lease_id' must be a non-empty string")
            return await self.indexer.gpu.release_lease(lease_id)

        raise ProtocolError("unknown_command", f"Unknown command: {cmd!r}")
