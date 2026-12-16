"""End-to-end acceptance harness for socket protocol v2 (`poipoi300/media-index#18`).

Proves the issue's three "done when" criteria against the real daemon code, with no models
and no private files:

1. **50k mixed-modality items stream cleanly past the JSON ceiling.** Writes ``--items``
   distinct synthetic files spread evenly over ``image``, ``video``, ``audio``, ``pdf`` and
   ``document``, starts :class:`media_index.server.MediaIndexServer` in a separate process with
   a deterministic CPU encoder, and reads one ``embed_paths(binary=True)`` response through
   :class:`media_index.client.MediaIndexClient`. At the default dimensions the raw float32
   payload is larger than the old 256 MiB JSON line limit on its own. Every returned vector is
   checked bit for bit against the encoder, and the same request with ``binary: false`` must
   fail with ``response_too_large``.
2. **Replaced files are re-embedded through their SHA-256.** Replaces 1% of the files at the
   same path (half by rename, half by overwriting the same inode with the same size and the
   old mtime, so only the digest can tell) and resends every digest as ``known_digests``:
   exactly the replaced files come back ``ok`` with new vectors, the rest ``unchanged`` with
   no bytes, and the daemon encodes only the replaced files.
3. **v1 keeps working.** v1 commands on the v2 daemon keep their v1 envelopes, and a real
   pre-v2 daemon (``--v1-ref``, extracted with ``git archive``) answers ``hello`` with
   ``unknown_command``, which is the signal clients use to fall back to v1.

Both processes inherit the caller's CPU affinity and run numeric libraries single-threaded;
peak resident memory of the daemon and of the client is measured and must stay under
``--max-rss-mib``. Run the full proof under an outside cap as well, for example::

    systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=0 -p CPUQuota=200% -- \\
        taskset -c 0,1 uv run python evals/protocol_v2_acceptance.py \\
        --workdir /var/tmp/mi-v2-accept \\
        --report evals/results/protocol_v2_acceptance_v1.json

The report keeps every count, byte total, timing and peak RSS the run measured.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import os
import resource
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import wave
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

FILE_MODALITIES: tuple[str, ...] = ("image", "video", "audio", "pdf", "document")
EXTENSIONS: dict[str, str] = {
    "image": ".png",
    "video": ".mp4",
    "audio": ".wav",
    "pdf": ".pdf",
    "document": ".txt",
}
#: The protocol v1 JSON response line cap that v2 binary responses must get past.
OLD_JSON_CEILING_BYTES = 256 * 1024 * 1024
#: Last daemon commit before protocol v2 (parent of df8626f "Add protocol v2 schemas ...").
DEFAULT_V1_REF = "7719f24"
_FLOAT32_LE = np.dtype("<f4")
_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "RAYON_NUM_THREADS": "1",
}
REPO_ROOT = Path(__file__).resolve().parents[1]


class AcceptanceError(AssertionError):
    """One acceptance criterion failed; the message says which and with what values."""


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise AcceptanceError(message)


# --------------------------------------------------------------------------------------------
# Deterministic encoder (shared by the daemon process and the verifying client)
# --------------------------------------------------------------------------------------------


def expected_vector(modality: str, data: bytes, dim: int) -> np.ndarray:
    """The vector the acceptance encoder returns for ``data``: unit-norm, seeded by its digest."""
    digest = hashlib.sha256(modality.encode("utf-8") + b"\0" + data).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:16], "little"))
    vec = rng.standard_normal(dim, dtype=np.float32)
    vec /= np.float32(np.linalg.norm(vec))
    return vec.astype(_FLOAT32_LE, copy=False)


def _make_backend(visual_dim: int, audio_dim: int, stats_path: Path) -> Any:
    """Build the daemon backend: stub text/image encoder plus a deterministic path encoder.

    Image, video, PDF and document vectors share the visual space; audio is declared as a
    distinct space so the response mixes two spaces and several streams.
    """
    from media_index.backend import StubImageBackend
    from media_index.protocol import EmbeddingSpaceSpec

    class AcceptanceBackend(StubImageBackend):
        def __init__(self) -> None:
            super().__init__(dim=visual_dim, model_id="acceptance-visual-v1", simulate_gpu=False)
            self.audio_dim = audio_dim
            self.encoded: Counter[str] = Counter()
            self.batches = 0

        def audio_space_id(self, pool: str = "mean") -> str:
            return f"acceptance-audio-v1:single_vector:v1:{pool}"

        def embedding_spaces(self, pool: str = "mean") -> Mapping[str, EmbeddingSpaceSpec]:
            return {
                "audio": EmbeddingSpaceSpec(
                    space_id=self.audio_space_id(pool),
                    model_id="acceptance-audio-v1",
                    dimension=self.audio_dim,
                    dtype="float32",
                )
            }

        def encode_modality_batch(
            self,
            modality: str,
            items: Sequence[tuple[str, Path, bytes]],
            *,
            pool: str = "mean",
            device: str = "cpu",
        ) -> tuple[dict[str, np.ndarray], dict[str, str]]:
            _ = (pool, device)
            dim = self.audio_dim if modality == "audio" else self.dim
            out: dict[str, np.ndarray] = {}
            for key, decode_path, _raw in items:
                # Audio and video snapshots carry no bytes; read the pinned descriptor.
                out[key] = expected_vector(modality, Path(decode_path).read_bytes(), dim)
            self.encoded[modality] += len(items)
            self.batches += 1
            self.write_stats()
            return out, {}

        def write_stats(self, **extra: Any) -> None:
            # Rewritten after every batch so the harness can count encodes per request.
            stats = {
                "encoded_by_modality": dict(sorted(self.encoded.items())),
                "encoded_total": sum(self.encoded.values()),
                "encode_batches": self.batches,
                **extra,
            }
            tmp = stats_path.with_name(stats_path.name + ".tmp")
            tmp.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, stats_path)

    return AcceptanceBackend()


# --------------------------------------------------------------------------------------------
# Synthetic corpus
# --------------------------------------------------------------------------------------------


def _png_bytes(index: int, generation: int) -> bytes:
    from PIL import Image

    rgb = ((index * 2654435761 + generation * 97) & 0xFFFFFF).to_bytes(3, "big")
    img = Image.new("RGB", (4, 4), (rgb[0], rgb[1], rgb[2]))
    img.putpixel((index % 4, (index // 4) % 4), (generation & 0xFF, index & 0xFF, 7))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _wav_bytes(index: int, generation: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(8000)
        frames = np.full(64, (index * 31 + generation * 7) % 30000, dtype="<i2")
        # Encode generation and the full index into leading samples so every item is distinct.
        frames[0] = generation & 0x7FFF
        frames[1] = index & 0x7FFF
        frames[2] = (index >> 15) & 0x7FFF
        frames[3] = (index >> 30) & 0x7FFF
        wav.writeframes(frames.tobytes())
    return buf.getvalue()


def synthetic_bytes(modality: str, index: int, generation: int = 0) -> bytes:
    """Distinct, deterministic file bytes; images and audio are valid PNG and WAV files.

    The acceptance encoder hashes bytes and decodes nothing, so video, PDF and document files
    only carry their usual leading signature.
    """
    if modality == "image":
        return _png_bytes(index, generation)
    if modality == "audio":
        return _wav_bytes(index, generation)
    tag = f"acceptance {modality} {index} gen {generation}\n".encode()
    if modality == "video":
        return b"\x00\x00\x00\x18ftypisom" + tag
    if modality == "pdf":
        return b"%PDF-1.4\n%" + tag + b"%%EOF\n"
    return tag


def write_corpus(root: Path, items: int) -> list[Path]:
    """Write ``items`` distinct files, modalities interleaved in request order."""
    paths: list[Path] = []
    for i in range(items):
        modality = FILE_MODALITIES[i % len(FILE_MODALITIES)]
        sub = root / modality / f"{i // 1000:03d}"
        sub.mkdir(parents=True, exist_ok=True)
        path = sub / f"{i:06d}{EXTENSIONS[modality]}"
        path.write_bytes(synthetic_bytes(modality, i))
        paths.append(path)
    return paths


def modality_of(path: Path) -> str:
    return {ext: mod for mod, ext in EXTENSIONS.items()}[path.suffix]


# --------------------------------------------------------------------------------------------
# Daemon process
# --------------------------------------------------------------------------------------------


async def _serve(args: argparse.Namespace) -> None:
    from media_index.gpu_manager import GpuResourceManager
    from media_index.indexer import MediaIndexer
    from media_index.server import MediaIndexServer
    from media_index.store import MediaIndexStore

    backend = _make_backend(args.visual_dim, args.audio_dim, Path(args.stats))
    store = MediaIndexStore(Path(args.db))
    gpu = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: False,
        supports_gpu=False,
    )
    indexer = MediaIndexer(store=store, backend=backend, gpu=gpu)
    server = MediaIndexServer(
        indexer, Path(args.socket), max_response_bytes=args.max_response_bytes
    )
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    loop.add_signal_handler(signal.SIGTERM, stop.set)
    loop.add_signal_handler(signal.SIGINT, stop.set)
    await server.start()
    try:
        await stop.wait()
    finally:
        await server.stop()
        store.close()
    backend.write_stats(peak_rss_mib=_peak_rss_mib(resource.RUSAGE_SELF))


def _peak_rss_mib(who: int) -> float:
    # Linux reports ru_maxrss in KiB.
    return round(resource.getrusage(who).ru_maxrss / 1024.0, 1)


def _encoded_total(stats_path: Path) -> int:
    if not stats_path.exists():
        return 0
    return int(json.loads(stats_path.read_text(encoding="utf-8"))["encoded_total"])


def _child_env(extra_pythonpath: Path | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env.update(_THREAD_ENV)
    if extra_pythonpath is not None:
        env["PYTHONPATH"] = str(extra_pythonpath)
    else:
        env.pop("PYTHONPATH", None)
    return env


def _wait_for_socket(sock_path: Path, proc: subprocess.Popen[bytes], timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise AcceptanceError(f"daemon exited early with code {proc.returncode}")
        if sock_path.exists():
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
                try:
                    probe.connect(str(sock_path))
                    return
                except OSError:
                    pass
        time.sleep(0.05)
    raise AcceptanceError(f"daemon socket {sock_path} not ready after {timeout_s}s")


def _stop(proc: subprocess.Popen[bytes], timeout_s: float = 60.0) -> int:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
    try:
        return proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        raise AcceptanceError("daemon did not stop within the timeout") from None


# --------------------------------------------------------------------------------------------
# Raw v1 framing helpers
# --------------------------------------------------------------------------------------------


def raw_ndjson(sock_path: Path, requests: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Send v1 NDJSON requests on one connection, as an unmodified v1 client does."""
    replies: list[dict[str, Any]] = []
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(60.0)
        sock.connect(str(sock_path))
        reader = sock.makefile("rb")
        for req in requests:
            sock.sendall((json.dumps(req) + "\n").encode("utf-8"))
            line = reader.readline()
            _check(line.endswith(b"\n"), f"v1 reply to {req['cmd']!r} is not one NDJSON line")
            replies.append(json.loads(line))
    return replies


# --------------------------------------------------------------------------------------------
# Acceptance steps
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Config:
    workdir: Path
    items: int
    visual_dim: int
    audio_dim: int
    replace_fraction: float
    max_rss_mib: float
    max_response_bytes: int
    v1_ref: str | None
    timeout_s: float


def _dims(cfg: Config) -> dict[str, int]:
    return {m: cfg.audio_dim if m == "audio" else cfg.visual_dim for m in FILE_MODALITIES}


def _check_hello(hello: Mapping[str, Any], cfg: Config) -> dict[str, Any]:
    _check(hello.get("protocol_version") == 2, f"hello protocol_version: {hello}")
    _check(1 in hello["supported_versions"], "hello must keep advertising v1")
    for capability in ("binary_vectors_v2", "sha256_change_detection", "known_digests_list"):
        _check(capability in hello["capabilities"], f"{capability} not advertised")
    spaces = hello["embedding_spaces"]
    visual = spaces["image"]["space_id"]
    for mod in ("video", "pdf", "document", "text"):
        _check(spaces[mod]["space_id"] == visual, f"{mod} should share the visual space")
        _check("audio" not in spaces[mod]["shared_with"], f"{mod} claims to share audio")
    _check(spaces["audio"]["space_id"] != visual, "audio space should be distinct")
    _check(spaces["audio"]["shared_with"] == [], "distinct audio space must share nothing")
    _check(spaces["audio"]["dimension"] == cfg.audio_dim, "audio dimension")
    _check(spaces["image"]["dimension"] == cfg.visual_dim, "visual dimension")
    return {mod: spaces[mod]["space_id"] for mod in spaces}


def _check_v1_on_v2_daemon(sock_path: Path, sample_images: Sequence[Path]) -> dict[str, Any]:
    """v1 commands keep their v1 envelopes and inline vectors on the v2 daemon."""
    status, embedded, vectors, unknown = raw_ndjson(
        sock_path,
        [
            {"cmd": "status"},
            {"cmd": "embed_images", "paths": [str(p) for p in sample_images]},
            {"cmd": "vectors"},
            {"cmd": "no_such_command"},
        ],
    )
    for name, reply in (("status", status), ("embed_images", embedded), ("vectors", vectors)):
        _check(reply.get("ok") is True, f"v1 {name} failed: {reply.get('error')}")
        _check(reply.get("protocol_version") == 1, f"v1 {name} lost its v1 envelope")
    inline = embedded["vectors"]
    _check(sorted(inline) == sorted(str(p) for p in sample_images), "embed_images paths")
    for vec in inline.values():
        _check(isinstance(vec, list) and len(vec) > 0, "embed_images must keep inline vectors")
    _check("binary_streams" not in vectors, "v1 vectors must not carry v2 binary metadata")
    _check(
        unknown.get("ok") is False and unknown["error"]["code"] == "unknown_command",
        "unknown commands still answer unknown_command",
    )
    return {
        "commands": ["status", "embed_images", "vectors", "no_such_command"],
        "embed_images_vectors": len(inline),
        "protocol_versions": sorted({r["protocol_version"] for r in (status, embedded, vectors)}),
    }


def _iter_items_with_vectors(
    resp: Any, paths: Sequence[Path]
) -> Iterator[tuple[int, dict[str, Any], np.ndarray | None]]:
    for idx, item in enumerate(resp.header["items"]):
        _check(item["path"] == str(paths[idx]), f"item {idx} out of request order")
        yield idx, item, resp.vector_for(item)


def _request_bytes(payload: Mapping[str, Any]) -> int:
    return len(json.dumps(payload, separators=(",", ":")).encode("utf-8")) + 1


def _check_streams(header: Mapping[str, Any], dims: Mapping[str, int]) -> list[dict[str, Any]]:
    streams: list[dict[str, Any]] = header["binary_streams"]
    offset = 0
    seen: set[tuple[str, str]] = set()
    for desc in streams:
        key = (desc["space_id"], desc["modality"])
        _check(key not in seen, f"stream key {key} repeated")
        seen.add(key)
        _check(desc["dtype"] == "float32" and desc["endianness"] == "little", "stream dtype")
        _check(desc["dim"] == dims[desc["modality"]], f"stream dim for {desc['modality']}")
        _check(desc["byte_offset"] == offset, f"stream {desc['stream_id']} not contiguous")
        _check(desc["byte_length"] == desc["count"] * desc["dim"] * 4, "stream byte_length")
        offset += desc["byte_length"]
    _check(offset == header["total_binary_bytes"], "streams do not sum to total_binary_bytes")
    return streams


def _embed_all(
    client: Any, paths: Sequence[Path], cfg: Config, spaces: Mapping[str, str]
) -> tuple[dict[str, str], dict[str, Any]]:
    dims = _dims(cfg)
    path_strs = [str(p) for p in paths]
    request_bytes = _request_bytes(
        {
            "cmd": "embed_paths",
            "paths": path_strs,
            "persist": False,
            "device": "auto",
            "binary": True,
        }
    )
    started = time.monotonic()
    resp = client.embed_paths(path_strs, binary=True)
    elapsed = time.monotonic() - started
    header = resp.header
    _check(header["protocol_version"] == 2, "embed_paths reply is not v2")
    _check(len(header["items"]) == len(paths), "item count")
    streams = _check_streams(header, dims)
    stream_by_id = {d["stream_id"]: d for d in streams}

    digests: dict[str, str] = {}
    statuses: Counter[str] = Counter()
    per_modality: Counter[str] = Counter()
    verified = 0
    expected_bytes = 0
    for idx, item, vec in _iter_items_with_vectors(resp, paths):
        statuses[item["status"]] += 1
        _check(item["status"] == "ok", f"{item['path']}: {item.get('error')}")
        mod = modality_of(paths[idx])
        _check(item["modality"] == mod, f"{item['path']} classified as {item['modality']}")
        _check(item["space_id"] == spaces[mod], f"{item['path']} in wrong space")
        _check(item["dim"] == dims[mod], f"{item['path']} dim {item['dim']} != {dims[mod]}")
        stream_desc = stream_by_id.get(item["stream_id"])
        _check(
            stream_desc is not None
            and stream_desc["modality"] == mod
            and stream_desc["space_id"] == spaces[mod],
            f"{item['path']}: stream {item['stream_id']!r} does not match ({mod}, {spaces[mod]})",
        )
        _check("vector" not in item, "binary reply must not inline vectors")
        data = paths[idx].read_bytes()
        _check(item["sha256"] == hashlib.sha256(data).hexdigest(), f"{item['path']} sha256")
        _check(vec is not None, f"{item['path']} has no vector")
        assert vec is not None
        expected = expected_vector(mod, data, dims[mod])
        _check(
            vec.dtype == _FLOAT32_LE and vec.tobytes() == expected.tobytes(),
            f"{item['path']}: vector bytes differ from the encoder",
        )
        digests[str(paths[idx])] = item["sha256"]
        per_modality[mod] += 1
        verified += 1
        expected_bytes += dims[mod] * 4
    total = int(header["total_binary_bytes"])
    _check(total == expected_bytes, f"raw payload {total} B != expected {expected_bytes} B")
    _check(
        total > cfg.max_response_bytes,
        f"raw payload {total} B does not cross the daemon's {cfg.max_response_bytes} B JSON cap",
    )
    header_bytes = len(json.dumps(header, separators=(",", ":")).encode("utf-8")) + 1
    stats = {
        "seconds": round(elapsed, 2),
        "request_bytes": request_bytes,
        "items": len(header["items"]),
        "items_by_modality": dict(sorted(per_modality.items())),
        "statuses": dict(statuses),
        "vectors_verified_bit_exact": verified,
        "header_bytes": header_bytes,
        "total_binary_bytes": total,
        "total_binary_mib": round(total / 2**20, 2),
        "crosses_daemon_json_cap": total > cfg.max_response_bytes,
        "crosses_old_256_mib_json_ceiling": total > OLD_JSON_CEILING_BYTES,
        "streams": [
            {k: d[k] for k in ("stream_id", "modality", "space_id", "dim", "count", "byte_length")}
            for d in streams
        ],
    }
    del resp
    return digests, stats


def _check_inline_refused(client: Any, paths: Sequence[Path]) -> dict[str, Any]:
    from media_index.client import MediaIndexClientError

    started = time.monotonic()
    try:
        client.embed_paths([str(p) for p in paths], binary=False)
    except MediaIndexClientError as exc:
        _check(exc.code == "response_too_large", f"inline JSON failed with {exc.code}")
        _check('"binary": true' in exc.message, "error must point callers at binary mode")
        return {"error_code": exc.code, "seconds": round(time.monotonic() - started, 2)}
    raise AcceptanceError("inline JSON reply for the full set should exceed the JSON cap")


def _replace_files(paths: Sequence[Path], fraction: float) -> list[tuple[int, str]]:
    """Replace a spread of files at their own path; return (index, how) pairs."""
    count = min(len(paths), max(len(FILE_MODALITIES) * 2, int(len(paths) * fraction)))
    # Pick evenly within each modality's own indices so every modality is covered for any count.
    by_mod: dict[str, list[int]] = {m: [] for m in FILE_MODALITIES}
    for idx, path in enumerate(paths):
        by_mod[modality_of(path)].append(idx)
    picked_set: set[int] = set()
    base_per_mod, extra = divmod(count, len(FILE_MODALITIES))
    for mod_idx, mod in enumerate(FILE_MODALITIES):
        indices = by_mod[mod]
        want = min(len(indices), base_per_mod + (1 if mod_idx < extra else 0))
        if want <= 0:
            continue
        step = max(1, len(indices) // want)
        for k in range(want):
            picked_set.add(indices[k * step])
    picks = sorted(picked_set)
    replaced: list[tuple[int, str]] = []
    for n, idx in enumerate(picks):
        path = paths[idx]
        mod = modality_of(path)
        old = path.stat()
        if n % 2 == 0:
            # A new inode renamed over the path, as editors and downloads do.
            tmp = path.with_name(path.name + ".new")
            tmp.write_bytes(synthetic_bytes(mod, idx, generation=1))
            os.replace(tmp, path)
            replaced.append((idx, "rename"))
        else:
            # Same inode, same size, old mtime restored: only the digest can notice.
            data = bytearray(path.read_bytes())
            data[-2] ^= 0x01
            with path.open("r+b") as fh:
                fh.write(bytes(data))
            os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))
            new = path.stat()
            _check(
                (new.st_ino, new.st_size, new.st_mtime_ns)
                == (old.st_ino, old.st_size, old.st_mtime_ns),
                f"{path}: in-place rewrite changed inode, size or mtime",
            )
            replaced.append((idx, "in_place_same_size_same_mtime"))
    return replaced


def _check_replacements(
    client: Any,
    paths: Sequence[Path],
    digests: Mapping[str, str],
    replaced: Sequence[tuple[int, str]],
    cfg: Config,
    spaces: Mapping[str, str],
) -> dict[str, Any]:
    from media_index.server import MAX_REQUEST_BYTES

    dims = _dims(cfg)
    replaced_idx = {idx for idx, _ in replaced}
    path_strs = [str(p) for p in paths]
    # Digests go as a list aligned with the paths; an object keyed by path repeats every path.
    aligned = [digests[p] for p in path_strs]
    request_bytes = _request_bytes(
        {
            "cmd": "embed_paths",
            "paths": path_strs,
            "persist": False,
            "device": "auto",
            "binary": True,
            "known_digests": aligned,
        }
    )
    object_form_bytes = _request_bytes(
        {
            "cmd": "embed_paths",
            "paths": path_strs,
            "persist": False,
            "device": "auto",
            "binary": True,
            "known_digests": digests,
        }
    )
    started = time.monotonic()
    resp = client.embed_paths(path_strs, known_digests=aligned, binary=True)
    elapsed = time.monotonic() - started
    header = resp.header
    streams = _check_streams(header, dims)
    stream_by_id = {d["stream_id"]: d for d in streams}
    statuses: Counter[str] = Counter()
    expected_bytes = 0
    for idx, item, vec in _iter_items_with_vectors(resp, paths):
        statuses[item["status"]] += 1
        path = paths[idx]
        if idx not in replaced_idx:
            _check(item["status"] == "unchanged", f"{path}: {item['status']} but not replaced")
            _check(item["sha256"] == digests[str(path)], f"{path}: digest moved")
            _check(
                vec is None
                and item["stream_id"] is None
                and item["vector_offset"] is None
                and item["unit_count"] == 0
                and "vector" not in item,
                f"{path}: unchanged item sent vector data",
            )
            continue
        data = path.read_bytes()
        mod = modality_of(path)
        _check(item["status"] == "ok", f"replaced {path} came back {item['status']}")
        _check(item["dim"] == dims[mod], f"replaced {path} dim {item['dim']} != {dims[mod]}")
        stream_desc = stream_by_id.get(item["stream_id"])
        _check(
            stream_desc is not None
            and stream_desc["modality"] == mod
            and stream_desc["space_id"] == spaces[mod],
            f"replaced {path}: stream {item['stream_id']!r} does not match ({mod}, {spaces[mod]})",
        )
        _check(item["sha256"] != digests[str(path)], f"replaced {path} kept its old digest")
        _check(item["sha256"] == hashlib.sha256(data).hexdigest(), f"replaced {path} digest")
        _check(vec is not None, f"replaced {path} has no vector")
        assert vec is not None
        expected = expected_vector(mod, data, dims[mod])
        _check(
            vec.dtype == _FLOAT32_LE and vec.tobytes() == expected.tobytes(),
            f"replaced {path}: vector is not the new file's",
        )
        expected_bytes += dims[mod] * 4
    _check(header["total_binary_bytes"] == expected_bytes, "replacement payload size")
    return {
        "seconds": round(elapsed, 2),
        "request_bytes": request_bytes,
        "object_form_request_bytes": object_form_bytes,
        "request_cap_bytes": MAX_REQUEST_BYTES,
        "replaced": len(replaced),
        "replaced_by": dict(Counter(how for _, how in replaced)),
        "replaced_by_modality": dict(Counter(modality_of(paths[i]) for i, _ in replaced)),
        "statuses": dict(statuses),
        "total_binary_bytes": int(header["total_binary_bytes"]),
    }


def _check_v1_daemon_fallback(cfg: Config, sample_images: Sequence[Path]) -> dict[str, Any]:
    """Run the last pre-v2 daemon and show ``hello`` is the v1/v2 switch."""
    from media_index.client import MediaIndexClient, MediaIndexClientError

    assert cfg.v1_ref is not None
    v1_src = cfg.workdir / "v1-daemon"
    shutil.rmtree(v1_src, ignore_errors=True)
    v1_src.mkdir(parents=True)
    commit = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "--verify", f"{cfg.v1_ref}^{{commit}}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    archive = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "archive", commit, "src/media_index"],
        check=True,
        capture_output=True,
    ).stdout
    subprocess.run(["tar", "-x", "-C", str(v1_src)], input=archive, check=True)

    v1_db = cfg.workdir / "v1.db"
    for suffix in ("", "-wal", "-shm"):
        Path(f"{v1_db}{suffix}").unlink(missing_ok=True)
    sock_dir = Path(tempfile.mkdtemp(prefix="mi-v1-"))
    sock_path = sock_dir / "v1.sock"
    cmd = [
        sys.executable,
        "-c",
        "import sys; from media_index.cli import main; sys.exit(main(sys.argv[1:]))",
        "--socket",
        str(sock_path),
        "--db",
        str(v1_db),
        "daemon",
        "--backend",
        "stub",
    ]
    try:
        with (cfg.workdir / "v1-daemon.log").open("wb") as log:
            proc = subprocess.Popen(
                cmd,
                env=_child_env(v1_src / "src"),
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=v1_src,
            )
            try:
                _wait_for_socket(sock_path, proc, 60.0)
                client = MediaIndexClient(sock_path, timeout_s=cfg.timeout_s)
                try:
                    client.hello(client="acceptance", protocol_version=2)
                except MediaIndexClientError as exc:
                    hello_code = exc.code
                else:
                    raise AcceptanceError(f"pre-v2 daemon at {commit} accepted hello")
                _check(
                    hello_code == "unknown_command",
                    f"pre-v2 hello failed with {hello_code}",
                )
                sample_strs = [str(p) for p in sample_images]
                status, embedded = raw_ndjson(
                    sock_path,
                    [{"cmd": "status"}, {"cmd": "embed_images", "paths": sample_strs}],
                )
                _check(
                    status.get("ok") is True and status.get("protocol_version") == 1,
                    f"v1 status after fallback: {status}",
                )
                _check(
                    embedded.get("ok") is True and embedded.get("protocol_version") == 1,
                    f"v1 embed_images after fallback: {embedded}",
                )
                _check(len(embedded["vectors"]) == len(sample_images), "v1 fallback vector count")
                # Also verify the current MediaIndexClient falls back cleanly to v1 calls.
                client_status = client.status()
                client_embedded = client.embed_images(sample_strs)
                _check(client_status.get("ok") is True, f"client v1 status: {client_status}")
                _check(
                    len(client_embedded["vectors"]) == len(sample_images),
                    "client v1 embed_images vector count",
                )
            finally:
                code = _stop(proc)
    finally:
        shutil.rmtree(sock_dir, ignore_errors=True)
    return {
        "v1_commit": commit,
        "hello_error_code": hello_code,
        "fallback_commands": ["status", "embed_images"],
        "daemon_exit_code": code,
    }


def run_acceptance(cfg: Config) -> dict[str, Any]:
    """Run every acceptance step and return the report; raise AcceptanceError on failure."""
    from media_index.client import MediaIndexClient

    cfg.workdir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "issue": "poipoi300/media-index#18",
        "config": {
            "items": cfg.items,
            "visual_dim": cfg.visual_dim,
            "audio_dim": cfg.audio_dim,
            "replace_fraction": cfg.replace_fraction,
            "max_rss_mib": cfg.max_rss_mib,
            "daemon_max_response_bytes": cfg.max_response_bytes,
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "thread_env": _THREAD_ENV,
            "python": sys.version.split()[0],
            "numpy": np.__version__,
        },
    }
    started = time.monotonic()
    corpus = cfg.workdir / "corpus"
    shutil.rmtree(corpus, ignore_errors=True)
    paths = write_corpus(corpus, cfg.items)
    report["corpus"] = {
        "files": len(paths),
        "bytes": sum(p.stat().st_size for p in paths),
        "seconds": round(time.monotonic() - started, 2),
    }
    sample_images = [p for p in paths if p.suffix == ".png"][:3]

    db = cfg.workdir / "v2.db"
    for suffix in ("", "-wal", "-shm"):
        Path(f"{db}{suffix}").unlink(missing_ok=True)
    sock_dir = Path(tempfile.mkdtemp(prefix="mi-v2-"))
    sock_path = sock_dir / "v2.sock"
    stats_path = cfg.workdir / "daemon-stats.json"
    stats_path.unlink(missing_ok=True)
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "serve",
        "--socket",
        str(sock_path),
        "--db",
        str(db),
        "--stats",
        str(stats_path),
        "--visual-dim",
        str(cfg.visual_dim),
        "--audio-dim",
        str(cfg.audio_dim),
        "--max-response-bytes",
        str(cfg.max_response_bytes),
    ]
    try:
        with (cfg.workdir / "v2-daemon.log").open("wb") as log:
            proc = subprocess.Popen(cmd, env=_child_env(), stdout=log, stderr=subprocess.STDOUT)
            try:
                _wait_for_socket(sock_path, proc, 60.0)
                client = MediaIndexClient(sock_path, timeout_s=cfg.timeout_s)
                spaces = _check_hello(client.hello(client="acceptance", protocol_version=2), cfg)
                report["hello"] = {"spaces": spaces}
                report["v1_on_v2_daemon"] = _check_v1_on_v2_daemon(sock_path, sample_images)
                before = _encoded_total(stats_path)
                digests, report["embed_binary"] = _embed_all(client, paths, cfg, spaces)
                encoded = _encoded_total(stats_path) - before
                report["embed_binary"]["files_encoded"] = encoded
                _check(
                    encoded == cfg.items, f"binary pass encoded {encoded} files, not {cfg.items}"
                )

                before = _encoded_total(stats_path)
                report["embed_inline_json"] = _check_inline_refused(client, paths)
                # Each request caches at most 32 MiB of vectors, so this pass re-encodes the rest.
                report["embed_inline_json"]["files_encoded"] = _encoded_total(stats_path) - before

                replaced = _replace_files(paths, cfg.replace_fraction)
                before = _encoded_total(stats_path)
                report["replacement"] = _check_replacements(
                    client, paths, digests, replaced, cfg, spaces
                )
                encoded = _encoded_total(stats_path) - before
                report["replacement"]["files_encoded"] = encoded
                _check(
                    encoded == len(replaced),
                    f"replacement pass encoded {encoded} files, not the {len(replaced)} replaced",
                )
            finally:
                report["daemon_exit_code"] = _stop(proc)
    finally:
        shutil.rmtree(sock_dir, ignore_errors=True)
    daemon = json.loads(stats_path.read_text(encoding="utf-8"))
    report["daemon"] = daemon
    _check("peak_rss_mib" in daemon, "daemon did not record its peak RSS on shutdown")

    if cfg.v1_ref is not None:
        report["v1_daemon_fallback"] = _check_v1_daemon_fallback(cfg, sample_images)
    else:
        report["v1_daemon_fallback"] = {"skipped": "--v1-ref none"}

    client_rss = _peak_rss_mib(resource.RUSAGE_SELF)
    report["resources"] = {
        "client_peak_rss_mib": client_rss,
        "daemon_peak_rss_mib": daemon["peak_rss_mib"],
        "sum_peak_rss_mib": round(client_rss + daemon["peak_rss_mib"], 1),
        "budget_mib": cfg.max_rss_mib,
    }
    _check(
        client_rss + daemon["peak_rss_mib"] <= cfg.max_rss_mib,
        f"peak RSS {client_rss} + {daemon['peak_rss_mib']} MiB exceeds {cfg.max_rss_mib} MiB",
    )
    report["seconds_total"] = round(time.monotonic() - started, 2)
    report["passed"] = True
    return report


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command")
    serve = sub.add_parser("serve", help="(internal) run the acceptance daemon")
    serve.add_argument("--socket", required=True)
    serve.add_argument("--db", required=True)
    serve.add_argument("--stats", required=True)
    serve.add_argument("--visual-dim", type=int, required=True)
    serve.add_argument("--audio-dim", type=int, required=True)
    serve.add_argument("--max-response-bytes", type=int, required=True)

    parser.add_argument("--workdir", type=Path, help="scratch dir (default: a new temp dir)")
    parser.add_argument("--keep", action="store_true", help="keep --workdir afterwards")
    parser.add_argument("--items", type=int, default=50_000)
    parser.add_argument("--visual-dim", type=int, default=1536)
    parser.add_argument("--audio-dim", type=int, default=1152)
    parser.add_argument("--replace-fraction", type=float, default=0.01)
    parser.add_argument("--max-rss-mib", type=float, default=4096.0)
    parser.add_argument("--max-response-bytes", type=int, default=OLD_JSON_CEILING_BYTES)
    parser.add_argument("--timeout-s", type=float, default=1800.0)
    parser.add_argument(
        "--v1-ref",
        default=DEFAULT_V1_REF,
        help="git ref of a pre-v2 daemon for the fallback check, or 'none' to skip",
    )
    parser.add_argument("--report", type=Path, help="write the JSON report here")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse(argv)
    if args.command == "serve":
        asyncio.run(_serve(args))
        return 0
    os.environ.update(_THREAD_ENV)
    own_workdir = args.workdir is None
    workdir = Path(tempfile.mkdtemp(prefix="mi-v2-accept-")) if own_workdir else args.workdir
    cfg = Config(
        workdir=workdir,
        items=args.items,
        visual_dim=args.visual_dim,
        audio_dim=args.audio_dim,
        replace_fraction=args.replace_fraction,
        max_rss_mib=args.max_rss_mib,
        max_response_bytes=args.max_response_bytes,
        v1_ref=None if args.v1_ref == "none" else args.v1_ref,
        timeout_s=args.timeout_s,
    )
    try:
        report = run_acceptance(cfg)
    finally:
        if not args.keep:
            if own_workdir:
                shutil.rmtree(workdir, ignore_errors=True)
            else:
                for name in ("corpus", "v1-daemon"):
                    shutil.rmtree(workdir / name, ignore_errors=True)
                for name in (
                    "v2.db",
                    "v2.db-wal",
                    "v2.db-shm",
                    "daemon-stats.json",
                    "v2-daemon.log",
                    "v1.db",
                    "v1.db-wal",
                    "v1.db-shm",
                    "v1-daemon.log",
                ):
                    (workdir / name).unlink(missing_ok=True)
    text = json.dumps(report, indent=2) + "\n"
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
