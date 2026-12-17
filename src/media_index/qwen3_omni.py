"""Run the offline Qwen3-Omni audio pass against an existing media index.

Load vLLM in a separate process, shut it down before re-embedding, and retain each
indexed window's voice tags, transcript, and acoustic features.
"""

from __future__ import annotations

import collections
import json
import math
import os
import re
import select
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

from media_index.audio import (
    TARGET_SAMPLE_RATE,
    decode_audio_mono_16k,
)
from media_index.backend import (
    DOCUMENT_TEXT_INSTRUCTION,
    EmbeddingBackend,
    hash_regular_file_sha256,
    open_regular_file_fd,
)
from media_index.gpu_manager import DEFAULT_HEADROOM_MIB, VramProbe
from media_index.indexer import (
    _REHASH_VALIDATE_MAX_BYTES,
    _create_stable_media_snapshot,
    _exclude_paths,
    _pool_vectors,
    _resolve_roots,
)
from media_index.protocol import DeviceRequest, DeviceUsed, PoolMode
from media_index.sound_captioners import (
    combine_voice_and_sound_caption,
    strip_sound_description,
)
from media_index.store import IndexedFileWrite, IndexedMediaFileRow, MediaIndexStore, UnitRecord

QWEN3_OMNI_MODEL_ID = "cyankiwi/Qwen3-Omni-30B-A3B-Captioner-AWQ-4bit"

# The RTX 5090 bakeoff reached a 28,667 MiB increase over baseline at batch 16.
# Require that amount plus roughly 2 GiB of free headroom.
QWEN3_OMNI_MIN_FREE_VRAM_MIB = 30720

DEFAULT_QWEN3_OMNI_PYTHON = (
    Path.home() / ".cache" / "media-index" / "venvs" / "vllm-audio" / "bin" / "python"
)
DEFAULT_QWEN3_OMNI_BATCH_SIZE = 8
MAX_QWEN3_OMNI_BATCH_SIZE = 16
DEFAULT_QWEN3_OMNI_GPU_MEMORY_UTILIZATION = 0.80
DEFAULT_QWEN3_OMNI_MAX_TOKENS = 512
DEFAULT_QWEN3_OMNI_SEED = 20261204
# Cold load measured at 231.81 s on RTX 5090; allow generous margin for cold weights/compilation.
DEFAULT_QWEN3_OMNI_STARTUP_TIMEOUT_S = 600.0
DEFAULT_QWEN3_OMNI_REQUEST_TIMEOUT_S = 300.0
_DEFAULT_SHUTDOWN_GRACE_S = 5.0
_MAX_REPLY_LINE_BYTES = 16 * 1024 * 1024
_LOG_TAIL_MAX_BYTES = 64 * 1024
_WINDOW_TIME_ROUNDING_SEC = 0.001
_MIN_AUDIO_SAMPLES = TARGET_SAMPLE_RATE // 10

_SOUND_ONLY_CAPTIONER_PREFIXES = ("MossAudio4BCaptioner(", "Qwen3OmniCaptioner(")
_AUDIO_UNIT_RE = re.compile(r"#(?:v?audio)=(\d+)$")
_VISUAL_UNIT_RE = re.compile(r"#vseg=\d+$")
_LANGUAGE_SUFFIX_RE = re.compile(r" Language: [^\s.]+\.$")


class Qwen3OmniError(RuntimeError):
    """Base error for Qwen3-Omni worker/environment failures."""


class Qwen3OmniCancelledError(Qwen3OmniError):
    """Raised when an in-flight Qwen3-Omni startup or caption batch is cancelled."""


class Qwen3OmniTimeoutError(Qwen3OmniError, TimeoutError):
    """Raised when Qwen3-Omni startup or inference exceeds its configured timeout."""


def default_worker_script_path() -> Path:
    """Return the path to the standalone ``qwen3_omni_worker.py`` script."""
    return Path(__file__).resolve().with_name("qwen3_omni_worker.py")


def _hf_hub_cache_dir() -> Path:
    hub_cache = os.environ.get("HF_HUB_CACHE", "").strip()
    if hub_cache:
        return Path(hub_cache).expanduser()
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        return Path(hf_home).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _validate_local_snapshot_dir(snapshot_dir: Path) -> str | None:
    """Return an error reason if ``snapshot_dir`` lacks required config, processor, or weights."""
    if not snapshot_dir.is_dir():
        return f"snapshot directory does not exist: {snapshot_dir}"
    for req_file in ("config.json", "preprocessor_config.json", "tokenizer_config.json"):
        if not (snapshot_dir / req_file).is_file():
            return f"missing {req_file} in {snapshot_dir}"
    index_path = snapshot_dir / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            index_data = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return f"unreadable {index_path}: {exc}"
        weight_map = index_data.get("weight_map") if isinstance(index_data, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            return f"empty weight_map in {index_path}"
        shards = sorted({str(v) for v in weight_map.values()})
        missing = [s for s in shards if not (snapshot_dir / s).is_file()]
        if missing:
            return (
                f"incomplete local snapshot {snapshot_dir}: missing {len(missing)}/{len(shards)} "
                f"weight shards (first: {missing[0]})"
            )
        return None
    has_weights = any(snapshot_dir.glob("*.safetensors")) or any(snapshot_dir.glob("*.bin"))
    if not has_weights:
        return f"no *.safetensors or *.bin weight files found in {snapshot_dir}"
    return None


def resolve_local_hf_snapshot(model_id: str) -> Path:
    """Locate and validate a complete local directory or Hugging Face hub cache snapshot.

    Raises :class:`Qwen3OmniError` without touching the network if the checkpoint is absent
    or incomplete.
    """
    cleaned = model_id.strip()
    if not cleaned:
        raise Qwen3OmniError("Qwen3-Omni model ID must be a non-empty string.")

    direct = Path(cleaned).expanduser()
    if direct.exists():
        err = _validate_local_snapshot_dir(direct)
        if err is not None:
            raise Qwen3OmniError(f"Local Qwen3-Omni model path is incomplete: {err}")
        return direct.resolve()

    if "/" not in cleaned:
        raise Qwen3OmniError(
            f"Qwen3-Omni model {cleaned!r} not found locally (no automatic downloads). "
            "Provide an existing local directory or pre-download the Hugging Face repo."
        )

    repo_cache = _hf_hub_cache_dir() / ("models--" + cleaned.replace("/", "--"))
    snapshots_dir = repo_cache / "snapshots"
    candidates: list[Path] = []
    ref_main = repo_cache / "refs" / "main"
    if ref_main.is_file():
        rev = ref_main.read_text(encoding="utf-8").strip()
        if rev:
            candidates.append(snapshots_dir / rev)
    if snapshots_dir.is_dir():
        for entry in sorted(snapshots_dir.iterdir(), reverse=True):
            if entry.is_dir() and entry not in candidates:
                candidates.append(entry)

    last_err: str | None = None
    for cand in candidates:
        err = _validate_local_snapshot_dir(cand)
        if err is None:
            return cand.resolve()
        last_err = err

    detail = f" ({last_err})" if last_err else ""
    raise Qwen3OmniError(
        f"Qwen3-Omni weights for {cleaned!r} are not cached locally{detail}. "
        "Automatic downloads are disabled; pre-download the checkpoint with "
        f"`hf download {cleaned}` or pass --qwen3-omni-model <local-dir>."
    )


def _split_pipeline_sig_parts(pipeline_sig: str) -> list[str]:
    return [part for part in pipeline_sig.split(";") if part]


def _extract_sig_captioner(pipeline_sig: str) -> str | None:
    for part in _split_pipeline_sig_parts(pipeline_sig):
        if part.startswith("captioner="):
            return part[len("captioner=") :]
    return None


def is_bare_sound_pipeline_sig(pipeline_sig: str) -> bool:
    """True when ``pipeline_sig`` records a standalone sound captioner with no voice prefix."""
    cap = _extract_sig_captioner(pipeline_sig)
    if not cap or "+" in cap:
        return False
    return cap.startswith(_SOUND_ONLY_CAPTIONER_PREFIXES)


def rewrite_audio_pipeline_sig_sound(base_sig: str, sound_sig: str) -> str:
    """Return ``base_sig`` with its ``captioner=`` segment upgraded to include ``sound_sig``.

    Preserves every non-captioner segment (``audio-v1``, ``asr=...``, ``window=...``,
    ``pause=...``) verbatim. Standalone sound captioners (e.g. ``MossAudio4BCaptioner(...)``
    without ``+``) are replaced cleanly instead of concatenated.
    """
    if ";" in sound_sig or "|" in sound_sig or "+" in sound_sig:
        raise ValueError(f"sound_sig must not contain ';', '|', or '+': {sound_sig!r}")
    parts = _split_pipeline_sig_parts(base_sig)
    if not parts:
        raise ValueError("Cannot rewrite empty audio pipeline_sig.")
    found = False
    out: list[str] = []
    for part in parts:
        if part.startswith("captioner="):
            found = True
            cur = part[len("captioner=") :]
            if "+" in cur:
                voice_part = cur.split("+", 1)[0]
                new_cap = f"{voice_part}+{sound_sig}" if voice_part else sound_sig
            elif cur.startswith(_SOUND_ONLY_CAPTIONER_PREFIXES) or not cur:
                new_cap = sound_sig
            else:
                new_cap = f"{cur}+{sound_sig}"
            out.append(f"captioner={new_cap}")
        else:
            out.append(part)
    if not found:
        raise ValueError(f"Audio pipeline_sig missing 'captioner=' segment: {base_sig!r}")
    return ";".join(out)


def _rewrite_extraction_key(
    old_extraction_key: str,
    *,
    kind: str,
    path: Path,
    old_sig: str,
    new_sig: str,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> str:
    """Update ``extraction_key`` to match ``MediaIndexer._extraction_key`` verbatim."""
    if old_extraction_key and old_sig and old_sig in old_extraction_key:
        return old_extraction_key.replace(old_sig, new_sig, 1)
    suffix = path.suffix.lower()
    return f"{kind}:{suffix}:{new_sig}:sr={sample_rate}|enc=default"


def _document_caption_parts(unit: UnitRecord) -> tuple[str, str]:
    """Locate the caption while keeping the indexed acoustics, language and transcript exact."""
    transcript = unit.transcript.strip()
    suffix = f" Transcript: {transcript}" if transcript else ""
    if not unit.text.endswith(suffix):
        raise ValueError("Stored document does not end with its transcript.")
    before = unit.text.removesuffix(suffix)
    old_caption = f" {unit.caption.strip()}" if unit.caption.strip() else ""
    lang = _LANGUAGE_SUFFIX_RE.search(before)
    if lang is not None and before[: lang.start()].endswith(old_caption):
        suffix = lang.group() + suffix
        before = before[: lang.start()]
    if not before.endswith(old_caption):
        raise ValueError("Stored document does not contain its expected caption.")
    return before.removesuffix(old_caption), suffix


class _BoundedLogTail:
    """Thread-safe bounded ring buffer capturing the trailing bytes of worker stdout/stderr."""

    def __init__(self, max_bytes: int = _LOG_TAIL_MAX_BYTES) -> None:
        self._max_bytes = max(1024, int(max_bytes))
        self._chunks: collections.deque[bytes] = collections.deque()
        self._size = 0
        self._lock = threading.Lock()

    def append(self, chunk: bytes) -> None:
        if not chunk:
            return
        with self._lock:
            if len(chunk) >= self._max_bytes:
                self._chunks.clear()
                self._chunks.append(chunk[-self._max_bytes :])
                self._size = self._max_bytes
                return
            self._chunks.append(chunk)
            self._size += len(chunk)
            while self._size > self._max_bytes and self._chunks:
                dropped = self._chunks.popleft()
                self._size -= len(dropped)

    def text(self, max_chars: int = 2000) -> str:
        with self._lock:
            raw = b"".join(self._chunks)
        decoded = raw.decode("utf-8", errors="replace").strip()
        if len(decoded) > max_chars:
            return decoded[-max_chars:]
        return decoded


def _selected_gpu_memory() -> tuple[str, int]:
    """Measure CUDA's selected device without initializing a CUDA context."""
    try:
        probe = subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        )
        devices = [
            tuple(part.strip() for part in line.split(",")) for line in probe.stdout.splitlines()
        ]
        mask = os.environ.get("CUDA_VISIBLE_DEVICES")
        if mask in (None, "0") and len(devices) == 1:
            gpu_uuid, free = devices[0]
        else:
            gpu_uuid, free = next(row for row in devices if row[0] == mask)
        return gpu_uuid, int(free)
    except (OSError, subprocess.SubprocessError, StopIteration, ValueError) as exc:
        raise Qwen3OmniError(
            "Could not measure the target CUDA GPU with nvidia-smi. On multi-GPU "
            "hosts, select one device by its GPU UUID in CUDA_VISIBLE_DEVICES."
        ) from exc


class Qwen3OmniCaptioner:
    """Subprocess client for Qwen3-Omni-30B-A3B-Captioner AWQ in an isolated vLLM venv.

    Checks the local checkpoint and driver-free VRAM before spawning vLLM, and tears down
    its worker process group on unload, timeout, or cancellation.
    """

    def __init__(
        self,
        *,
        python_executable: Path | str | None = None,
        model_id: str = QWEN3_OMNI_MODEL_ID,
        batch_size: int = DEFAULT_QWEN3_OMNI_BATCH_SIZE,
        startup_timeout_s: float = DEFAULT_QWEN3_OMNI_STARTUP_TIMEOUT_S,
        request_timeout_s: float = DEFAULT_QWEN3_OMNI_REQUEST_TIMEOUT_S,
        shutdown_grace_s: float = _DEFAULT_SHUTDOWN_GRACE_S,
        vram_probe: VramProbe | None = None,
        worker_script: Path | str | None = None,
    ) -> None:
        if batch_size < 1 or batch_size > MAX_QWEN3_OMNI_BATCH_SIZE:
            raise ValueError(
                f"batch_size must be between 1 and {MAX_QWEN3_OMNI_BATCH_SIZE}, got {batch_size}"
            )
        if not math.isfinite(startup_timeout_s) or startup_timeout_s <= 0.0:
            raise ValueError(f"startup_timeout_s must be finite and > 0, got {startup_timeout_s}")
        if not math.isfinite(request_timeout_s) or request_timeout_s <= 0.0:
            raise ValueError(f"request_timeout_s must be finite and > 0, got {request_timeout_s}")

        self.python_executable = (
            Path(python_executable).expanduser().absolute()
            if python_executable is not None
            else DEFAULT_QWEN3_OMNI_PYTHON
        )
        self.model_id = model_id.strip()
        self.batch_size = int(batch_size)
        self.startup_timeout_s = float(startup_timeout_s)
        self.request_timeout_s = float(request_timeout_s)
        self.shutdown_grace_s = max(0.1, float(shutdown_grace_s))
        self._vram_probe = vram_probe
        self._snapshot: Path | None = None
        self._worker_script = (
            Path(worker_script).expanduser()
            if worker_script is not None
            else default_worker_script_path()
        )

        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._proc: subprocess.Popen[bytes] | None = None
        self._reply_r_fd: int | None = None
        self._reply_buf = bytearray()
        self._log_tail = _BoundedLogTail()
        self._log_thread: threading.Thread | None = None

    @property
    def pipeline_signature(self) -> str:
        snapshot_id = sha256(os.fsencode(self.preflight())).hexdigest()
        return (
            f"Qwen3OmniCaptioner({snapshot_id},tok={DEFAULT_QWEN3_OMNI_MAX_TOKENS},"
            f"seed={DEFAULT_QWEN3_OMNI_SEED})"
        )

    def cancel(self) -> None:
        """Request cancellation of the pending worker startup or caption batch."""
        self._cancel_event.set()

    def preflight(self) -> Path:
        """Pin the worker's local checkpoint without initializing CUDA."""
        if self._snapshot is not None:
            return self._snapshot
        if not sys.platform.startswith("linux"):
            raise Qwen3OmniError("Qwen3-Omni offline enrichment requires Linux.")
        if not self.python_executable.exists():
            raise Qwen3OmniError(
                f"Qwen3-Omni Python executable not found: {self.python_executable}. "
                "Install the isolated vllm-audio environment or set "
                "MEDIA_INDEX_QWEN3_OMNI_PYTHON / --qwen3-omni-python."
            )
        if not self.python_executable.is_file() or not os.access(self.python_executable, os.X_OK):
            raise Qwen3OmniError(
                f"Qwen3-Omni Python path is not an executable file: {self.python_executable}"
            )
        if not self._worker_script.is_file():
            raise Qwen3OmniError(f"Qwen3-Omni worker script not found: {self._worker_script}")
        self._snapshot = resolve_local_hf_snapshot(self.model_id)
        return self._snapshot

    def _admit_worker_gpu(self) -> str | None:
        """Pin CUDA to the physical GPU measured by the admission probe."""
        if self._vram_probe is None:
            gpu_uuid, free_mib = _selected_gpu_memory()
        else:
            gpu_uuid = None
            free_bytes = self._vram_probe.driver_vram_free_bytes()
            free_mib = free_bytes // (1024 * 1024) if free_bytes is not None else 0
        if free_mib < QWEN3_OMNI_MIN_FREE_VRAM_MIB:
            raise Qwen3OmniError(
                f"Qwen3-Omni requires 30.0 GiB (30,720 MiB) free VRAM. "
                f"The driver reported {free_mib:,} MiB free."
            )
        return gpu_uuid

    def _drain_logs(self, stream: Any) -> None:
        try:
            while True:
                chunk = stream.read(4096)
                if not chunk:
                    break
                self._log_tail.append(chunk)
        except OSError:
            pass
        finally:
            with suppress(OSError):
                stream.close()

    def _format_worker_error(self, message: str) -> str:
        tail = self._log_tail.text(max_chars=1500)
        if tail:
            return f"{message}\nWorker log tail:\n{tail}"
        return message

    def _read_reply_line(self, timeout_s: float) -> dict[str, Any]:
        """Read one NDJSON reply using raw ``os.read`` + ``select.select`` with timeout/cancel."""
        if self._reply_r_fd is None:
            raise Qwen3OmniError("Qwen3-Omni worker reply pipe is closed.")
        fd = self._reply_r_fd
        deadline = time.monotonic() + timeout_s
        while True:
            nl = self._reply_buf.find(b"\n")
            if nl != -1:
                raw_line = bytes(self._reply_buf[:nl])
                del self._reply_buf[: nl + 1]
                try:
                    parsed = json.loads(raw_line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise Qwen3OmniError(
                        self._format_worker_error(
                            f"Malformed JSON reply from Qwen3-Omni worker: {exc}"
                        )
                    ) from exc
                if not isinstance(parsed, dict):
                    raise Qwen3OmniError(
                        self._format_worker_error("Non-object JSON reply from Qwen3-Omni worker.")
                    )
                return parsed

            if self._cancel_event.is_set():
                raise Qwen3OmniCancelledError("Qwen3-Omni operation cancelled.")

            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise Qwen3OmniTimeoutError(
                    self._format_worker_error(
                        f"Timed out after {timeout_s:.1f} s waiting for Qwen3-Omni worker reply."
                    )
                )

            ready, _, _ = select.select([fd], [], [], min(0.1, remaining))
            if not ready:
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                raise Qwen3OmniError(
                    self._format_worker_error("Qwen3-Omni worker exited before replying.")
                )
            self._reply_buf.extend(chunk)
            if len(self._reply_buf) > _MAX_REPLY_LINE_BYTES:
                raise Qwen3OmniError(
                    f"Qwen3-Omni worker reply exceeded {_MAX_REPLY_LINE_BYTES} bytes."
                )

    def _send_command(self, payload: dict[str, Any], deadline: float) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise Qwen3OmniError("Qwen3-Omni worker stdin is not open.")
        pending = memoryview((json.dumps(payload, separators=(",", ":")) + "\n").encode())
        fd = self._proc.stdin.fileno()
        try:
            while pending:
                if self._cancel_event.is_set():
                    raise Qwen3OmniCancelledError("Qwen3-Omni operation cancelled.")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise Qwen3OmniTimeoutError("Timed out sending audio paths to Qwen3-Omni.")
                _, writable, _ = select.select([], [fd], [], min(0.1, remaining))
                if writable:
                    try:
                        pending = pending[os.write(fd, pending) :]
                    except BlockingIOError:
                        continue
        except Qwen3OmniTimeoutError:
            raise
        except OSError as exc:
            raise Qwen3OmniError(
                self._format_worker_error(f"Failed sending command to Qwen3-Omni worker: {exc}")
            ) from exc

    def _teardown_locked(self, *, graceful: bool) -> None:
        proc = self._proc
        r_fd = self._reply_r_fd
        log_thread = self._log_thread

        try:
            if proc is not None:
                try:
                    if proc.stdin is not None:
                        proc.stdin.close()
                    if graceful:
                        deadline = time.monotonic() + self.shutdown_grace_s
                        while time.monotonic() < deadline and not self._cancel_event.is_set():
                            if os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT | os.WNOHANG):
                                break
                            time.sleep(0.05)
                finally:
                    # Reap only after signalling the group. EngineCore can outlive its
                    # leader, and a reaped PID can be reused.
                    with suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGKILL)
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired as exc:
                        raise Qwen3OmniError("Qwen3-Omni worker could not be stopped.") from exc
        finally:
            self._proc = None
            self._reply_r_fd = None
            self._reply_buf.clear()
            self._log_thread = None
            if r_fd is not None:
                with suppress(OSError):
                    os.close(r_fd)
            if log_thread is not None and log_thread.is_alive():
                log_thread.join(timeout=5)
            elif proc is not None and proc.stdout is not None:
                proc.stdout.close()
        if log_thread is not None and log_thread.is_alive():
            raise Qwen3OmniError("Qwen3-Omni worker did not release its log pipe during teardown.")

    def unload_gpu(self) -> None:
        """Shut down the isolated vLLM worker process group."""
        with self._lock:
            self._teardown_locked(graceful=not self._cancel_event.is_set())

    def _ensure_started_locked(self) -> None:
        if self._proc is not None:
            return

        if self._cancel_event.is_set():
            raise Qwen3OmniCancelledError("Qwen3-Omni startup cancelled.")

        resolved_model = self.preflight()
        uuid = self._admit_worker_gpu()
        self._log_tail = _BoundedLogTail()
        self._reply_buf.clear()

        r_fd, w_fd = os.pipe()

        cmd = [
            str(self.python_executable),
            "-IBu",
            str(self._worker_script),
            "--reply-fd",
            str(w_fd),
            "--parent-pid",
            str(os.getpid()),
            "--model",
            str(resolved_model),
            "--batch-size",
            str(self.batch_size),
            "--gpu-memory-utilization",
            str(DEFAULT_QWEN3_OMNI_GPU_MEMORY_UTILIZATION),
            "--max-tokens",
            str(DEFAULT_QWEN3_OMNI_MAX_TOKENS),
            "--seed",
            str(DEFAULT_QWEN3_OMNI_SEED),
        ]
        env = {
            **os.environ,
            "VLLM_NO_USAGE_STATS": "1",
            "VLLM_DO_NOT_TRACK": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "VLLM_HOST_IP": "127.0.0.1",
            "VLLM_LOOPBACK_IP": "127.0.0.1",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        }
        if uuid is not None:
            env["CUDA_VISIBLE_DEVICES"] = uuid
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                pass_fds=(w_fd,),
                start_new_session=True,
                env=env,
            )
        except BaseException:
            with suppress(OSError):
                os.close(w_fd)
            with suppress(OSError):
                os.close(r_fd)
            raise
        else:
            # Close the parent's copy of the write end immediately so child death triggers EOF.
            with suppress(OSError):
                os.close(w_fd)

        self._proc = proc
        self._reply_r_fd = r_fd
        try:
            assert proc.stdin is not None and proc.stdout is not None
            os.set_blocking(proc.stdin.fileno(), False)
            self._log_thread = threading.Thread(
                target=self._drain_logs,
                args=(proc.stdout,),
                name="mi-qwen3-worker-log",
                daemon=True,
            )
            self._log_thread.start()
            ready = self._read_reply_line(self.startup_timeout_s)
            if ready.get("ok") is not True or ready.get("ready") is not True:
                raise Qwen3OmniError(
                    self._format_worker_error(
                        f"Qwen3-Omni worker failed to initialize: {ready.get('error', 'unknown')}"
                    )
                )
        except BaseException:
            self._teardown_locked(graceful=False)
            raise

    def caption_batch(
        self,
        chunks: Sequence[np.ndarray],
    ) -> list[str]:
        """Caption a batch of 16 kHz mono audio windows through the isolated vLLM worker."""
        if not chunks:
            return []

        prepared: list[np.ndarray] = []
        for idx, chunk in enumerate(chunks):
            arr = np.asarray(chunk, dtype=np.float32)
            if arr.ndim != 1 or not arr.size or not np.all(np.isfinite(arr)):
                raise ValueError(f"Audio window {idx} must contain finite mono 16 kHz samples.")
            # The feature extractor needs at least 100 ms, including at the tail of a file.
            if arr.size < _MIN_AUDIO_SAMPLES:
                padded = np.zeros(_MIN_AUDIO_SAMPLES, dtype=np.float32)
                padded[: arr.size] = arr
                arr = padded
            prepared.append(arr)

        captions_out: list[str] = []
        with self._lock:
            self._ensure_started_locked()
            for start in range(0, len(prepared), self.batch_size):
                sub_arrays = prepared[start : start + self.batch_size]
                try:
                    with tempfile.TemporaryDirectory(prefix="mi-qwen3-omni-") as temp_dir:
                        batch_paths = []
                        for bi, arr in enumerate(sub_arrays):
                            npy_path = Path(temp_dir) / f"w_{start + bi}.npy"
                            np.save(npy_path, arr, allow_pickle=False)
                            batch_paths.append(npy_path)
                        deadline = time.monotonic() + self.request_timeout_s
                        self._send_command({"audio_paths": [str(p) for p in batch_paths]}, deadline)
                        reply = self._read_reply_line(deadline - time.monotonic())
                        if not reply.get("ok"):
                            error = reply.get("error", "unknown")
                            raise Qwen3OmniError(
                                self._format_worker_error(
                                    f"Qwen3-Omni worker caption error: {error}"
                                )
                            )
                        captions = reply.get("captions")
                        if (
                            not isinstance(captions, list)
                            or len(captions) != len(sub_arrays)
                            or not all(isinstance(c, str) for c in captions)
                        ):
                            raise Qwen3OmniError(
                                self._format_worker_error(
                                    "Qwen3-Omni worker returned mismatched caption count."
                                )
                            )
                        captions_out.extend(caption.strip() for caption in captions)
                except BaseException:
                    self._teardown_locked(graceful=False)
                    raise
        return captions_out


# --------------------------------------------------------------------------- Offline enrichment


@dataclass(slots=True)
class _PreparedEnrichFile:
    row: IndexedMediaFileRow
    target_sig: str
    target_extraction_key: str
    visual_units: list[UnitRecord]
    audio_units: list[UnitRecord]
    file_stat_sig: tuple[int, int, int, int, int]
    is_bare_sound: bool
    document_parts: list[tuple[str, str]]
    window_captions: dict[int, str]


def _select_embed_device(
    backend: EmbeddingBackend,
    requested: DeviceRequest,
    vram_probe: VramProbe | None,
) -> DeviceUsed:
    if requested == "cpu" or not backend.supports_gpu:
        if requested == "gpu" and not backend.supports_gpu:
            raise RuntimeError("Active embedding backend does not support GPU inference.")
        if not getattr(backend, "supports_cpu", True):
            if not backend.supports_gpu:
                raise RuntimeError(
                    "Active embedding backend runs only on the GPU, and CUDA is unavailable."
                )
            raise RuntimeError("Active embedding backend runs only on the GPU; use --device gpu.")
        return "cpu"
    if not getattr(backend, "supports_cpu", True):
        return "gpu"  # it cannot fall back to the CPU; loading reports a real shortage
    need_mib = (
        DEFAULT_HEADROOM_MIB
        if backend.gpu_resident
        else backend.peak_vram_mib + DEFAULT_HEADROOM_MIB
    )
    if vram_probe is not None:
        free_bytes = vram_probe.driver_vram_free_bytes()
        free_mib = free_bytes // (1024 * 1024) if free_bytes is not None else None
    else:
        try:
            _, free_mib = _selected_gpu_memory()
        except Qwen3OmniError:
            if requested == "gpu":
                raise
            return "cpu"
    admitted = free_mib is not None and free_mib >= need_mib
    if admitted:
        return "gpu"
    if requested == "gpu":
        raise RuntimeError(
            f"Insufficient driver-free VRAM for Stage 3 embedding "
            f"(free={free_mib} MiB, need={need_mib} MiB)."
        )
    return "cpu"


def _is_path_excluded(file_path: Path, excluded_dirs: frozenset[Path]) -> bool:
    return any(file_path == ex or file_path.is_relative_to(ex) for ex in excluded_dirs)


def _make_commit_validator(
    store: MediaIndexStore,
    row: IndexedMediaFileRow,
    file_stat_sig: tuple[int, int, int, int, int],
) -> Callable[[], bool]:
    file_path = Path(row.path)

    def _validate() -> bool:
        if not store.check_file_vector_snapshot(row):
            return False
        try:
            if row.size <= _REHASH_VALIDATE_MAX_BYTES:
                live = hash_regular_file_sha256(file_path)
                return live == (row.file_sha256, row.size, row.mtime_ns)
            fd = open_regular_file_fd(file_path)
        except OSError:
            return False
        try:
            st = os.fstat(fd)
            live_sig = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
            return live_sig == file_stat_sig
        except OSError:
            return False
        finally:
            os.close(fd)

    return _validate


def _verify_and_decode_file(
    row: IndexedMediaFileRow,
    audio_units: Sequence[UnitRecord],
) -> tuple[list[np.ndarray], tuple[int, int, int, int, int]] | str:
    """Pin regular file via fd, verify snapshot, decode 16 kHz mono audio, and align windows."""
    file_path = Path(row.path)
    try:
        snapshot = _create_stable_media_snapshot(file_path)
    except OSError as exc:
        return f"unreadable: {exc}"
    try:
        if (snapshot.size, snapshot.mtime_ns, snapshot.sha256) != (
            row.size,
            row.mtime_ns,
            row.file_sha256,
        ):
            return "modified"
        samples, sr = decode_audio_mono_16k(snapshot.decode_path)
        if not snapshot.still_unchanged():
            return "modified"
        stat_sig = snapshot.commit_stat_sig
        assert stat_sig is not None
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"decode error: {exc}"
    finally:
        snapshot.close()

    if not samples.size:
        return "window_mismatch"
    duration = samples.size / sr
    windows: list[np.ndarray] = []
    for unit in audio_units:
        start, end = unit.start_sec, unit.end_sec
        if (
            start is None
            or end is None
            or not 0 <= start <= end <= duration + _WINDOW_TIME_ROUNDING_SEC
        ):
            return "window_mismatch"
        # Indexing records millisecond timestamps. Honor those boundaries even if
        # its sample rate rounded the original window differently from 16 kHz.
        first = min(round(start * sr), samples.size - 1)
        last = min(max(first + 1, round(end * sr)), samples.size)
        windows.append(samples[first:last])
    return (windows, stat_sig)


def _split_file_units(units: Sequence[UnitRecord]) -> tuple[list[UnitRecord], list[UnitRecord]]:
    visual: list[UnitRecord] = []
    audio: list[UnitRecord] = []
    for unit in units:
        if _VISUAL_UNIT_RE.search(unit.unit_id):
            visual.append(unit)
        elif _AUDIO_UNIT_RE.search(unit.unit_id):
            audio.append(unit)
    audio.sort(
        key=lambda u: (
            int(m.group(1)) if (m := _AUDIO_UNIT_RE.search(u.unit_id)) else u.unit_index,
            u.unit_index,
        )
    )
    return visual, audio


def enrich_audio_store(
    store: MediaIndexStore,
    backend: EmbeddingBackend,
    qwen_captioner: Qwen3OmniCaptioner,
    *,
    roots: Sequence[str] | None = None,
    excludes: Sequence[str] | None = None,
    pool: PoolMode = "mean",
    embed_device: DeviceRequest = "auto",
    max_files: int | None = None,
    vram_probe: VramProbe | None = None,
) -> dict[str, Any]:
    """Run the 3-stage offline Qwen3-Omni sound-description enrichment pass on ``store``.

    Stage 0: Preflight Qwen3-Omni environment/cache and discover eligible indexed audio/video rows.
    Stage 1+2: Stream CPU verification & window decoding in bounded batches directly into
        ``qwen_captioner`` (sole GPU occupant), then unconditionally unload the vLLM process group.
    Stage 3: Merge preserved voice tags + sound descriptions, re-render canonical window documents,
        re-embed with ``DOCUMENT_TEXT_INSTRUCTION``, preserve video ``#vseg=*`` units/vectors,
        and commit atomically with commit-time TOCTOU validation.
    """
    if not backend.supports_text:
        raise Qwen3OmniError("Audio enrichment needs an embedding backend with text support.")
    layout_space_id = backend.layout_space_id(pool)
    resolved_roots = _resolve_roots(roots) if roots else ()
    root_strs = [str(r) for r in resolved_roots] if resolved_roots else None

    excluded_dirs: frozenset[Path] = frozenset()
    if excludes and resolved_roots:
        ex_set: set[Path] = set()
        for r in resolved_roots:
            ex_set.update(_exclude_paths(r, excludes))
        excluded_dirs = frozenset(ex_set)
    elif excludes:
        excluded_dirs = frozenset(Path(os.path.realpath(os.path.expanduser(e))) for e in excludes)

    rows = store.list_indexed_files_by_kind(layout_space_id, ("audio", "video"), roots=root_strs)
    sound_sig = qwen_captioner.pipeline_signature

    candidates: list[tuple[IndexedMediaFileRow, str]] = []
    skipped = 0
    modified = 0
    errors: dict[str, str] = {}

    for row in rows:
        if excluded_dirs and _is_path_excluded(Path(row.path), excluded_dirs):
            skipped += 1
            continue
        if row.decode_fallback or not row.pipeline_sig:
            skipped += 1
            continue
        try:
            target_sig = rewrite_audio_pipeline_sig_sound(row.pipeline_sig, sound_sig)
        except ValueError:
            skipped += 1
            continue
        if row.pipeline_sig == target_sig:
            skipped += 1
            continue
        candidates.append((row, target_sig))

    if not candidates or max_files == 0:
        return {
            "layout_space_id": layout_space_id,
            "pipeline_sig_sound": sound_sig,
            "enriched": 0,
            "skipped": skipped,
            "modified": 0,
            "windows_captioned": 0,
            "errors": errors,
        }

    # Ensure our own embedding backend is not holding GPU tensors before Stage 2.
    backend.unload_gpu()

    ready_files: list[_PreparedEnrichFile] = []
    windows_captioned = 0

    pending_refs: list[tuple[_PreparedEnrichFile, int]] = []
    pending_arrays: list[np.ndarray] = []

    def _flush_vllm_batch() -> None:
        nonlocal windows_captioned
        if not pending_arrays:
            return
        caps = qwen_captioner.caption_batch(pending_arrays)
        if any(not caption for caption in caps):
            raise Qwen3OmniError("Qwen3-Omni returned an empty caption; index was not changed.")
        for (prep_file, win_idx), cap_text in zip(pending_refs, caps, strict=True):
            prep_file.window_captions[win_idx] = cap_text
        windows_captioned += len(caps)
        pending_refs.clear()
        pending_arrays.clear()

    checked_files = 0
    encode_mv_fn = getattr(backend, "encode_text_multi_vector", None)
    try:
        for row, target_sig in candidates:
            if max_files is not None and checked_files >= max_files:
                break
            stored_units = store.get_file_units_with_vectors(row.path, layout_space_id)
            visual_units, audio_units = _split_file_units(stored_units)
            if not audio_units:
                skipped += 1
                continue
            if len(visual_units) + len(audio_units) != len(stored_units):
                errors[row.path] = "Unrecognized indexed media units."
                continue
            if not callable(encode_mv_fn) and any(
                unit.multi_vector is not None for unit in audio_units
            ):
                errors[row.path] = (
                    "Select an embedding backend that can regenerate the stored multi-vectors."
                )
                continue
            try:
                document_parts = [_document_caption_parts(unit) for unit in audio_units]
            except ValueError as exc:
                errors[row.path] = str(exc)
                continue

            checked_files += 1
            decoded = _verify_and_decode_file(row, audio_units)
            if isinstance(decoded, str):
                if decoded == "modified":
                    modified += 1
                else:
                    errors[row.path] = decoded
                continue
            windows, stat_sig = decoded

            target_ext_key = _rewrite_extraction_key(
                row.extraction_key,
                kind=row.kind,
                path=Path(row.path),
                old_sig=row.pipeline_sig,
                new_sig=target_sig,
            )
            prep = _PreparedEnrichFile(
                row=row,
                target_sig=target_sig,
                target_extraction_key=target_ext_key,
                visual_units=visual_units,
                audio_units=audio_units,
                file_stat_sig=stat_sig,
                is_bare_sound=is_bare_sound_pipeline_sig(row.pipeline_sig),
                document_parts=document_parts,
                window_captions={},
            )
            ready_files.append(prep)

            for win_idx, chunk in enumerate(windows):
                pending_refs.append((prep, win_idx))
                pending_arrays.append(chunk.copy())
                if len(pending_arrays) >= qwen_captioner.batch_size:
                    _flush_vllm_batch()
            del windows, decoded, chunk

        _flush_vllm_batch()
    finally:
        # Stop the vLLM process group before loading the embedding model.
        qwen_captioner.unload_gpu()

    if not ready_files:
        return {
            "layout_space_id": layout_space_id,
            "pipeline_sig_sound": sound_sig,
            "enriched": 0,
            "skipped": skipped,
            "modified": modified,
            "windows_captioned": windows_captioned,
            "errors": errors,
        }

    # Stage 3: merge preserved voice tags + sound descriptions, re-embed, and commit per file.
    effective_embed_device = _select_embed_device(backend, embed_device, vram_probe)
    enriched = 0

    try:
        for prep in ready_files:
            row = prep.row
            if not store.check_file_vector_snapshot(row):
                modified += 1
                continue
            previous_captioner = _extract_sig_captioner(row.pipeline_sig) or ""
            changed_units: list[UnitRecord] = []
            for idx, sound_caption in prep.window_captions.items():
                unit = prep.audio_units[idx]
                voice = "" if prep.is_bare_sound else unit.caption
                if "+" in previous_captioner:
                    voice = strip_sound_description(voice)
                caption = combine_voice_and_sound_caption(voice, sound_caption)
                prefix, suffix = prep.document_parts[idx]
                document = f"{prefix} {caption}{suffix}"
                changed_units.append(replace(unit, caption=caption, text=document))

            vectors = backend.encode_texts(
                [unit.text for unit in changed_units],
                pool=pool,
                device=effective_embed_device,
                instruction=DOCUMENT_TEXT_INSTRUCTION,
            )
            audio_units = prep.audio_units.copy()
            for idx, unit, vector in zip(prep.window_captions, changed_units, vectors, strict=True):
                mv = (
                    encode_mv_fn(unit.text, device=effective_embed_device)
                    if callable(encode_mv_fn)
                    else None
                )
                audio_units[idx] = replace(unit, vector=vector, multi_vector=mv)
            all_units = sorted(
                [*prep.visual_units, *audio_units], key=lambda u: (u.unit_index, u.unit_id)
            )
            if prep.visual_units:
                stored_vectors = store.get_vectors_for_space(layout_space_id, paths=[row.path])
                if row.path not in stored_vectors:
                    modified += 1
                    continue
                file_vec = stored_vectors[row.path]
            else:
                pooled = [unit.vector for unit in audio_units if unit.vector is not None]
                if len(pooled) != len(audio_units):
                    errors[row.path] = "Stored audio windows are missing embedding vectors."
                    continue
                file_vec = _pool_vectors(pooled, pool)

            write = IndexedFileWrite(
                path=row.path,
                root_path=row.root_path,
                size=row.size,
                mtime_ns=row.mtime_ns,
                digest=row.file_sha256,
                kind=row.kind,
                width=row.width,
                height=row.height,
                layout_space_id=row.layout_space_id,
                vector=file_vec,
                units=all_units,
                model_id=backend.model_id,
                representation=getattr(backend, "representation", "single_vector"),
                validate_before_write=_make_commit_validator(store, row, prep.file_stat_sig),
                pipeline_sig=prep.target_sig,
                extraction_key=prep.target_extraction_key,
                decode_fallback=False,
            )
            committed = store.upsert_indexed_files_batch([write])[0]
            if committed:
                enriched += 1
            else:
                modified += 1
    finally:
        backend.unload_gpu()

    return {
        "layout_space_id": layout_space_id,
        "pipeline_sig_sound": sound_sig,
        "enriched": enriched,
        "skipped": skipped,
        "modified": modified,
        "windows_captioned": windows_captioned,
        "errors": errors,
    }
