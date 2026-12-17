"""Mixed-size document page VRAM and throughput evaluation for OmniEVIE-4B (``media-index#15``).

Measures peak VRAM (``torch.cuda.max_memory_allocated``, ``torch.cuda.max_memory_reserved``, and
background-polled NVML per-process VRAM) across the 2,470 mixed-size ViDoRe V3 pages from
``public-bakeoff-v1`` through the production ``OmniEVIE4BBackend``.

Pure NumPy/stdlib helpers live at module scope so ``uv run pytest`` and strict ``mypy`` cover
them without requiring ``torch``, ``omnievie``, or ``scipy``. GPU runs keep VRAM conditions in
separate clean processes (zero ``torch.cuda.empty_cache()`` calls during a pass) and decouple
shared-model ABBA throughput benchmarking into its own subcommand.

Typical usage (from ``~/.cache/media-index/venvs/gpu-eval``, serialized on the GPU lock)::

    HF_HUB_OFFLINE=1 python evals/omnievie_page_vram.py run-pages --condition full-12g
    HF_HUB_OFFLINE=1 python evals/omnievie_page_vram.py run-pages --condition mixed-16g
    HF_HUB_OFFLINE=1 python evals/omnievie_page_vram.py run-pages --condition mixed-legacy-16k
    HF_HUB_OFFLINE=1 python evals/omnievie_page_vram.py run-abba --runs 6 --warmup 2
    python evals/omnievie_page_vram.py report --out evals/results/omnievie_page_vram_v1
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import hashlib
import itertools
import json
import os
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
for _p in (str(_REPO), str(_REPO / "src"), str(_REPO / "evals")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from media_index.multivector import DEFAULT_MAX_CENTROIDS, DEFAULT_MV_DIM  # noqa: E402
from media_index.omnievie_backend import (  # noqa: E402
    OmniEVIE4BBackend,
    image_batch_token_budget,
)


def _write_json(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _save_reps(path: Path, reps: Mapping[str, np.ndarray]) -> None:
    """Atomic ``.npz`` of variable-length 2D representations (ids, concat rows, offsets)."""
    ids = list(reps)
    mats = [np.atleast_2d(reps[i]) for i in ids]
    offsets = np.cumsum([0, *(m.shape[0] for m in mats)])
    data = np.concatenate(mats) if mats else np.zeros((0, 1), dtype=np.int8)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, ids=np.asarray(ids, dtype=np.str_), data=data, offsets=offsets)
    os.replace(tmp, path)


def _load_reps(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    with np.load(path) as z:
        ids, data, off = z["ids"], z["data"], z["offsets"]
    rows = [data[off[i] : off[i + 1]] for i in range(len(ids))]
    return {str(i): r for i, r in zip(ids, rows, strict=True)}


def _runtime_info() -> dict[str, Any]:
    import importlib.metadata as md
    import platform

    import torch  # type: ignore[import-not-found]

    def ver(pkg: str) -> str | None:
        try:
            return md.version(pkg)
        except md.PackageNotFoundError:
            return None

    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "compute_capability": ".".join(map(str, torch.cuda.get_device_capability(0)))
        if torch.cuda.is_available()
        else None,
        "nvidia_smi": smi,
        "packages": {
            p: ver(p)
            for p in (
                "transformers",
                "sentence-transformers",
                "flash-attn",
                "flash-linear-attention",
                "triton",
                "omnievie",
                "accelerate",
                "faster-whisper",
            )
        },
        "git_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=_REPO, check=False
        ).stdout.strip(),
        "load_average": list(os.getloadavg()),
        "gdn_kernel": "torch" if "fla" in sys.modules and sys.modules["fla"] is None else "fla",
    }


DEFAULT_DATASET = Path.home() / ".cache/media-index/evals/public-bakeoff-v1/dataset.json"
DEFAULT_FROZEN_PAGE_REPS = (
    Path.home() / ".cache/media-index/evals/runs/public-bakeoff-v1/omnievie-4b/reps-page.npz"
)
DEFAULT_RUN_DIR = Path.home() / ".cache/media-index/evals/runs/omnievie-page-vram-v1"

COEXISTENCE_VRAM_LIMIT_MIB = 16384.0
DEFAULT_BACKEND_VRAM_LIMIT_MIB = 12288.0
CHUNK_SIZE = 16
MIN_ABBA_EFFECT = 0.10


@dataclass(frozen=True, slots=True)
class ConditionSpec:
    """Named evaluation condition for fresh-process VRAM runs."""

    name: str
    peak_vram_mib: int
    max_batch_size: int = 8
    max_batch_tokens: int = 16384
    subset_mode: str = "all"  # "all" (2,470 pages) | "mixed_10_chunks" (160 pages)


CONDITIONS: dict[str, ConditionSpec] = {
    "full-12g": ConditionSpec(
        name="full-12g",
        peak_vram_mib=12288,
        subset_mode="all",
    ),
    "mixed-16g": ConditionSpec(
        name="mixed-16g",
        peak_vram_mib=16384,
        subset_mode="mixed_10_chunks",
    ),
    "mixed-legacy-16k": ConditionSpec(
        name="mixed-legacy-16k",
        peak_vram_mib=32768,
        subset_mode="mixed_10_chunks",
    ),
}


def _portable_path(path: Path | str) -> str:
    """Replace the local home directory prefix with ``~`` so reports never leak local usernames."""
    p = Path(path)
    home = Path.home()
    try:
        return "~/" + str(p.relative_to(home))
    except ValueError:
        return str(p)


def sha256_file(path: Path) -> str:
    """Return lowercase hex SHA-256 of ``path``."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- statistics & parity


def exact_mannwhitney_u_pvalue(a: Sequence[float], b: Sequence[float]) -> float:
    """Exact two-sided permutation Mann-Whitney U p-value (handles ties identically to SciPy)."""
    xs = np.asarray(a, dtype=np.float64)
    ys = np.asarray(b, dtype=np.float64)
    na, nb = int(xs.size), int(ys.size)
    if na == 0 or nb == 0:
        raise ValueError("Mann-Whitney U requires non-empty samples")
    pooled = np.concatenate([xs, ys])
    # Average ranks (1-based) for ties.
    order = np.argsort(pooled, kind="mergesort")
    sorted_vals = pooled[order]
    ranks = np.empty_like(sorted_vals, dtype=np.float64)
    i = 0
    n = int(pooled.size)
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j

    obs_r = float(ranks[:na].sum())
    mean_r = na * (n + 1) / 2.0
    obs_dev = abs(obs_r - mean_r)

    total = 0
    extreme = 0
    tol = 1e-12
    for comb in itertools.combinations(range(n), na):
        total += 1
        r_sum = float(ranks[list(comb)].sum())
        if abs(r_sum - mean_r) >= obs_dev - tol:
            extreme += 1
    return float(extreme / total)


def check_record_invariants(arr: np.ndarray, *, expected_dim: int = DEFAULT_MV_DIM) -> list[str]:
    """Return a list of structural invariant failures for one ``centroids_i8`` matrix."""
    errs: list[str] = []
    if arr.dtype != np.int8:
        errs.append(f"dtype={arr.dtype}")
    if arr.ndim != 2:
        errs.append(f"ndim={arr.ndim}")
        return errs
    k, d = int(arr.shape[0]), int(arr.shape[1])
    if d != expected_dim:
        errs.append(f"dim={d}")
    if not (1 <= k <= DEFAULT_MAX_CENTROIDS):
        errs.append(f"centroids={k}")
    f32 = arr.astype(np.float32) / 127.0
    if not np.all(np.isfinite(f32)):
        errs.append("non_finite")
    row_norms = np.linalg.norm(f32, axis=1)
    if float(row_norms.min()) <= 1e-6:
        errs.append("zero_row_norm")
    mean = f32.mean(axis=0)
    if float(np.linalg.norm(mean)) <= 1e-6:
        errs.append("zero_mean_norm")
    return errs


def compare_page_centroids(new_i8: np.ndarray, ref_i8: np.ndarray) -> dict[str, float]:
    """Compare a newly encoded ``(K, d)`` int8 centroid matrix against a frozen reference."""
    a = new_i8.astype(np.float32) / 127.0
    b = ref_i8.astype(np.float32) / 127.0
    a_norm = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b_norm = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    ma = a_norm.mean(axis=0)
    mb = b_norm.mean(axis=0)
    ma /= max(float(np.linalg.norm(ma)), 1e-12)
    mb /= max(float(np.linalg.norm(mb)), 1e-12)
    mean_cos = float(np.clip(float(ma @ mb), -1.0, 1.0))
    mean_max_abs = float(np.max(np.abs(ma - mb)))
    sim = a_norm @ b_norm.T
    sym_maxsim = 0.5 * (float(sim.max(axis=1).mean()) + float(sim.max(axis=0).mean()))
    return {
        "mean_cosine": mean_cos,
        "mean_max_abs_diff": mean_max_abs,
        "sym_centroid_maxsim": sym_maxsim,
    }


def summarize_parity(
    new_reps: Mapping[str, np.ndarray], ref_reps: Mapping[str, np.ndarray]
) -> dict[str, Any]:
    """Summarize structural invariants and vector parity across all encoded pages."""
    structural_errors: list[str] = []
    missing_in_ref: list[str] = []
    mean_cosines: list[float] = []
    max_abs_diffs: list[float] = []
    sym_maxsims: list[float] = []

    for item_id in sorted(new_reps):
        arr = new_reps[item_id]
        inv_errs = check_record_invariants(arr)
        if inv_errs:
            structural_errors.append(f"{item_id}: {','.join(inv_errs)}")
            continue
        ref = ref_reps.get(item_id)
        if ref is None:
            missing_in_ref.append(item_id)
            continue
        cmp = compare_page_centroids(arr, ref)
        mean_cosines.append(cmp["mean_cosine"])
        max_abs_diffs.append(cmp["mean_max_abs_diff"])
        sym_maxsims.append(cmp["sym_centroid_maxsim"])

    def _stats(vals: list[float]) -> dict[str, float] | None:
        if not vals:
            return None
        v = np.asarray(vals, dtype=np.float64)
        return {
            "min": round(float(v.min()), 6),
            "p01": round(float(np.percentile(v, 1)), 6),
            "median": round(float(np.median(v)), 6),
            "mean": round(float(v.mean()), 6),
            "max": round(float(v.max()), 6),
        }

    return {
        "items_checked": len(new_reps),
        "items_matched_ref": len(mean_cosines),
        "structural_errors": structural_errors[:20],
        "structural_error_count": len(structural_errors),
        "missing_in_ref_count": len(missing_in_ref),
        "mean_cosine": _stats(mean_cosines),
        "mean_max_abs_diff": _stats(max_abs_diffs),
        "sym_centroid_maxsim": _stats(sym_maxsims),
    }


# --------------------------------------------------------------------------- subset selection


def select_mixed_chunk_starts(
    page_sizes: Sequence[tuple[int, int]], *, chunk_size: int = CHUNK_SIZE, max_chunks: int = 10
) -> list[int]:
    """Deterministically select chunk start offsets covering distinct mixed-size chunk patterns."""
    selected: list[int] = []
    seen_patterns: set[tuple[tuple[tuple[int, int], int], ...]] = set()
    for start in range(0, len(page_sizes), chunk_size):
        chunk = page_sizes[start : start + chunk_size]
        counts = Counter(chunk)
        pattern = tuple(sorted((sz, min(c, 8)) for sz, c in counts.items()))
        if pattern not in seen_patterns:
            seen_patterns.add(pattern)
            selected.append(start)
    # Always prioritize chunks that introduce the rare smaller/landscape sizes alongside majors.
    if len(selected) <= max_chunks:
        return selected
    priority = [
        st
        for st in selected
        if any(w in (1386, 1387, 2339, 1653) for (w, _) in page_sizes[st : st + chunk_size])
    ]
    out: list[int] = []
    for st in selected[:2] + priority + selected:
        if st not in out:
            out.append(st)
        if len(out) >= max_chunks:
            break
    return sorted(out)


def select_abba_mixed_indices(
    page_sizes: Sequence[tuple[int, int]], *, chunk_size: int = CHUNK_SIZE
) -> list[int]:
    """Pick 2 real mixed-size 16-page chunks (32 pages) spanning the corpus's size regimes.

    Selects the first chunk of ``(1700, 2200)`` (16 pages) plus the first chunk containing
    ``(1654, 2339)`` mixed with ``(1386, 1970)``/``(1386, 1969)`` (16 pages) so legacy 16k
    exercises both ``bs=4`` and ``bs=6`` across shape transitions.
    """
    starts: list[int] = []
    # First pure 1700x2200 chunk (or chunk 0 fallback).
    for st in range(0, len(page_sizes), chunk_size):
        chunk = page_sizes[st : st + chunk_size]
        if len(chunk) == chunk_size and set(chunk) == {(1700, 2200)}:
            starts.append(st)
            break
    # First mixed chunk combining 1654x2339 with 1386/1387 pages.
    for st in range(0, len(page_sizes), chunk_size):
        if st in starts:
            continue
        chunk = page_sizes[st : st + chunk_size]
        widths = {w for w, _ in chunk}
        if len(chunk) == chunk_size and 1654 in widths and (1386 in widths or 1387 in widths):
            starts.append(st)
            break
    if len(starts) < 2:
        for st in range(0, len(page_sizes), chunk_size):
            if st not in starts and len(page_sizes[st : st + chunk_size]) == chunk_size:
                starts.append(st)
            if len(starts) == 2:
                break
    indices: list[int] = []
    for st in starts:
        indices.extend(range(st, min(len(page_sizes), st + chunk_size)))
    return indices


# --------------------------------------------------------------------------- NVML & GPU polling


def _pid_comm(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/comm").read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return "unknown"


def is_competing_compute_process(pid: int, peak_mib: int, *, baseline_small_pids: set[int]) -> bool:
    """Return True when a foreign compute PID represents real competing GPU load.

    Desktop/harness Chromium/Electron GPU processes (e.g. ``t3code``) register as ``C+G``
    with ~200-350 MiB throughout the session; ignore baseline processes that stay < 512 MiB
    while still reporting them transparently in ``foreign_compute_pids``.
    """
    if peak_mib >= 512:
        return True
    return pid not in baseline_small_pids


def parse_nvidia_smi_compute_apps(stdout: str, *, my_pid: int) -> tuple[int | None, dict[int, int]]:
    """Parse ``nvidia-smi --query-compute-apps=pid,used_gpu_memory`` CSV into (mine, foreign)."""
    my_mib: int | None = None
    foreign: dict[int, int] = {}
    for raw in stdout.splitlines():
        parts = [p.strip() for p in raw.split(",")]
        if len(parts) < 2:
            continue
        try:
            pid = int(parts[0])
            mem = int(parts[1])
        except ValueError:
            continue
        if pid == my_pid:
            my_mib = mem
        else:
            foreign[pid] = mem
    return my_mib, foreign


class _NvmlMemInfo(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NvmlUtilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _NvmlProcessInfoV2(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("usedGpuMemory", ctypes.c_ulonglong),
        ("gpuInstanceId", ctypes.c_uint),
        ("computeInstanceId", ctypes.c_uint),
    ]


class _CtypesNvml:
    """Minimal zero-subprocess NVML client via ``libnvidia-ml.so.1``."""

    def __init__(self, device_index: int = 0) -> None:
        self._lib = ctypes.CDLL("libnvidia-ml.so.1")
        if self._lib.nvmlInit_v2() != 0:
            raise OSError("nvmlInit_v2 failed")
        self._handle = ctypes.c_void_p()
        if (
            self._lib.nvmlDeviceGetHandleByIndex_v2(
                ctypes.c_uint(device_index), ctypes.byref(self._handle)
            )
            != 0
        ):
            self._lib.nvmlShutdown()
            raise OSError("nvmlDeviceGetHandleByIndex_v2 failed")
        self._closed = False
        self._proc_fn = getattr(
            self._lib,
            "nvmlDeviceGetComputeRunningProcesses_v3",
            getattr(self._lib, "nvmlDeviceGetComputeRunningProcesses_v2", None),
        )

    def sample(self, *, my_pid: int) -> dict[str, Any]:
        mem = _NvmlMemInfo()
        if self._lib.nvmlDeviceGetMemoryInfo(self._handle, ctypes.byref(mem)) != 0:
            raise OSError("nvmlDeviceGetMemoryInfo failed")
        util = _NvmlUtilization()
        gpu_util: int | None = None
        if self._lib.nvmlDeviceGetUtilizationRates(self._handle, ctypes.byref(util)) == 0:
            gpu_util = int(util.gpu)

        my_mib: int | None = None
        foreign: dict[int, int] = {}
        if self._proc_fn is not None:
            count = ctypes.c_uint(64)
            buf = (_NvmlProcessInfoV2 * 64)()
            rc = self._proc_fn(self._handle, ctypes.byref(count), buf)
            if rc == 0:
                for i in range(int(count.value)):
                    pid = int(buf[i].pid)
                    used = int(buf[i].usedGpuMemory)
                    # NVML_VALUE_NOT_AVAILABLE is 0xFFFFFFFFFFFFFFFF.
                    if used >= (1 << 60):
                        continue
                    mib = used // (1024 * 1024)
                    if pid == my_pid:
                        my_mib = mib
                    else:
                        foreign[pid] = mib
        return {
            "gpu_used_mib": mem.used / (1024.0 * 1024.0),
            "gpu_free_mib": mem.free / (1024.0 * 1024.0),
            "gpu_util": gpu_util,
            "my_process_mib": my_mib,
            "foreign_compute_pids": foreign,
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(Exception):
            self._lib.nvmlShutdown()


def _nvidia_smi_sample(*, my_pid: int) -> dict[str, Any]:
    gpu_out = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=memory.used,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=3.0,
    ).stdout.strip()
    gpu_used = None
    gpu_free = None
    gpu_util = None
    if gpu_out:
        parts = [p.strip() for p in gpu_out.splitlines()[0].split(",")]
        if len(parts) >= 3:
            try:
                gpu_used = float(parts[0])
                gpu_free = float(parts[1])
                gpu_util = int(parts[2])
            except ValueError:
                pass
    app_out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
        timeout=3.0,
    ).stdout
    my_mib, foreign = parse_nvidia_smi_compute_apps(app_out, my_pid=my_pid)
    return {
        "gpu_used_mib": gpu_used,
        "gpu_free_mib": gpu_free,
        "gpu_util": gpu_util,
        "my_process_mib": my_mib,
        "foreign_compute_pids": foreign,
    }


class GpuMonitor:
    """Background NVML poller tracking per-process peak VRAM, GPU utilization, and foreign jobs."""

    def __init__(self, *, interval_s: float = 0.2, min_free_mib: float = 4096.0) -> None:
        self._interval_s = interval_s
        self._min_free_mib = min_free_mib
        self._pid = os.getpid()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._nvml: _CtypesNvml | None = None
        self.backend_used = "nvidia-smi"
        self.samples = 0
        self.peak_process_mib: int | None = None
        self.peak_gpu_used_mib: float | None = None
        self.min_gpu_free_mib: float | None = None
        self.gpu_util_samples: list[int] = []
        self.foreign_compute_max_mib: dict[int, int] = {}
        self.free_floor_breached = False

    def _poll_once(self) -> None:
        try:
            snap = (
                self._nvml.sample(my_pid=self._pid)
                if self._nvml is not None
                else _nvidia_smi_sample(my_pid=self._pid)
            )
        except Exception:
            return
        self.samples += 1
        my_mib = snap["my_process_mib"]
        if my_mib is not None:
            self.peak_process_mib = (
                my_mib if self.peak_process_mib is None else max(self.peak_process_mib, my_mib)
            )
        used = snap["gpu_used_mib"]
        if used is not None:
            self.peak_gpu_used_mib = (
                used if self.peak_gpu_used_mib is None else max(self.peak_gpu_used_mib, used)
            )
        free = snap["gpu_free_mib"]
        if free is not None:
            self.min_gpu_free_mib = (
                free if self.min_gpu_free_mib is None else min(self.min_gpu_free_mib, free)
            )
            if free < self._min_free_mib:
                self.free_floor_breached = True
        util = snap["gpu_util"]
        if util is not None:
            self.gpu_util_samples.append(int(util))
        for fpid, fmib in snap["foreign_compute_pids"].items():
            prev = self.foreign_compute_max_mib.get(fpid, 0)
            self.foreign_compute_max_mib[fpid] = max(prev, int(fmib))

    def _loop(self) -> None:
        self._poll_once()
        while not self._stop.wait(self._interval_s):
            self._poll_once()
        self._poll_once()

    def __enter__(self) -> GpuMonitor:
        try:
            self._nvml = _CtypesNvml()
            self.backend_used = "libnvidia-ml.so.1"
        except Exception:
            self._nvml = None
            self.backend_used = "nvidia-smi"
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        if self._nvml is not None and (self._thread is None or not self._thread.is_alive()):
            self._nvml.close()
            self._nvml = None

    def summary(self) -> dict[str, Any]:
        return {
            "poller_backend": self.backend_used,
            "samples": self.samples,
            "peak_process_vram_mib": self.peak_process_mib,
            "peak_gpu_used_mib": round(self.peak_gpu_used_mib, 1)
            if self.peak_gpu_used_mib is not None
            else None,
            "min_gpu_free_mib": round(self.min_gpu_free_mib, 1)
            if self.min_gpu_free_mib is not None
            else None,
            "gpu_util_mean": round(float(np.mean(self.gpu_util_samples)), 2)
            if self.gpu_util_samples
            else None,
            "foreign_compute_pids": {
                str(k): v for k, v in sorted(self.foreign_compute_max_mib.items())
            },
            "free_floor_breached": self.free_floor_breached,
        }


# --------------------------------------------------------------------------- checkpoint merge


def merge_peak(prev: float | int | None, cur: float | int | None) -> float | None:
    """Preserve the maximum peak VRAM across checkpointed runs."""
    vals = [float(v) for v in (prev, cur) if v is not None]
    return max(vals) if vals else None


def build_checkpoint_payload(
    *,
    condition: str,
    items_done: int,
    items_total: int,
    items_timed: int,
    resumed_from: int,
    wall_seconds: float,
    decode_seconds: float,
    forward_seconds: float,
    pooling_seconds: float,
    peak_allocated_mib: float | None,
    peak_reserved_mib: float | None,
    peak_process_vram_mib: float | None,
    forward_batch_size_counts: Mapping[int, int],
    actual_grid_by_size: Mapping[str, Any],
    max_visual_tokens_per_forward: int,
    errors: Sequence[str],
) -> dict[str, Any]:
    """Build the flat ``checkpoint.json`` schema read consistently on resume."""
    return {
        "condition": condition,
        "items_done": int(items_done),
        "items_total": int(items_total),
        "items_timed": int(items_timed),
        "resumed_from": int(resumed_from),
        "wall_seconds": round(float(wall_seconds), 3),
        "decode_seconds": round(float(decode_seconds), 3),
        "forward_seconds": round(float(forward_seconds), 3),
        "pooling_seconds": round(float(pooling_seconds), 3),
        "peak_allocated_mib": round(float(peak_allocated_mib), 1)
        if peak_allocated_mib is not None
        else None,
        "peak_reserved_mib": round(float(peak_reserved_mib), 1)
        if peak_reserved_mib is not None
        else None,
        "peak_process_vram_mib": round(float(peak_process_vram_mib), 1)
        if peak_process_vram_mib is not None
        else None,
        "forward_batch_size_counts": {
            str(k): int(v) for k, v in sorted(forward_batch_size_counts.items())
        },
        "actual_grid_by_size": dict(actual_grid_by_size),
        "max_visual_tokens_per_forward": int(max_visual_tokens_per_forward),
        "errors": list(errors),
    }


def load_checkpoint_state(path: Path) -> dict[str, Any]:
    """Load a flat checkpoint JSON (tolerating empty/missing files)."""
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return {}
    return json.loads(text)  # type: ignore[no-any-return]


# --------------------------------------------------------------------------- GPU subcommands


def _load_page_items_with_sizes(
    dataset_path: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[tuple[int, int]]]:
    from PIL import Image

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    pages = [it for it in dataset["items"] if it["kind"] == "page"]
    sizes: list[tuple[int, int]] = []
    for it in pages:
        with Image.open(it["path"]) as im:
            sizes.append(im.size)
    return dataset, pages, sizes


def run_pages_condition(
    spec: ConditionSpec,
    *,
    dataset_path: Path,
    frozen_reps_path: Path,
    run_dir: Path,
    checkpoint_every_s: float = 120.0,
    min_free_mib: float = 4096.0,
) -> dict[str, Any]:
    """Run one clean-process VRAM and shape evaluation on the bakeoff pages."""
    import gc

    import torch
    from omnievie import pooling  # type: ignore[import-not-found]
    from PIL import Image

    _, all_pages, all_sizes = _load_page_items_with_sizes(dataset_path)
    if spec.subset_mode == "all":
        selected_indices = list(range(len(all_pages)))
    elif spec.subset_mode == "mixed_10_chunks":
        starts = select_mixed_chunk_starts(all_sizes, chunk_size=CHUNK_SIZE, max_chunks=10)
        selected_indices = [
            i for st in starts for i in range(st, min(len(all_pages), st + CHUNK_SIZE))
        ]
    else:
        raise ValueError(f"unknown subset_mode {spec.subset_mode!r}")

    items = [all_pages[i] for i in selected_indices]
    item_sizes = [all_sizes[i] for i in selected_indices]

    cdir = run_dir / spec.name
    cdir.mkdir(parents=True, exist_ok=True)
    ckpt_reps = cdir / "reps-page.npz"
    ckpt_state = cdir / "checkpoint.json"
    result_path = cdir / "result.json"

    done: dict[str, np.ndarray] = _load_reps(ckpt_reps)
    prev_state: dict[str, Any] = load_checkpoint_state(ckpt_state)
    resumed_from = len(done)

    # If the condition is already complete, preserve result.json instead of overwriting it
    # with idle-load VRAM and empty counters.
    todo_preview = [it for it in items if it["item_id"] not in done]
    if not todo_preview and result_path.is_file():
        return json.loads(result_path.read_text(encoding="utf-8"))  # type: ignore[no-any-return]

    # Check free VRAM before loading model so we never collide with sibling jobs.
    pre_snap = _nvidia_smi_sample(my_pid=os.getpid())
    if pre_snap["gpu_free_mib"] is not None and pre_snap["gpu_free_mib"] < max(
        min_free_mib, 18000.0
    ):
        raise RuntimeError(
            f"Refusing to start {spec.name}: only {pre_snap['gpu_free_mib']} MiB free VRAM "
            f"(foreign compute PIDs: {pre_snap['foreign_compute_pids']})"
        )

    backend = OmniEVIE4BBackend(
        head_dim=DEFAULT_MV_DIM,
        max_batch_size=spec.max_batch_size,
        max_batch_tokens=spec.max_batch_tokens,
        peak_vram_mib=spec.peak_vram_mib,
    )

    # Track stage timings and exact forward-pass geometry/batch statistics.
    forward_batches: Counter[int] = Counter(
        {int(k): int(v) for k, v in prev_state.get("forward_batch_size_counts", {}).items()}
    )
    grid_by_size: dict[str, dict[str, Any]] = dict(prev_state.get("actual_grid_by_size", {}))
    forward_tokens_max = int(prev_state.get("max_visual_tokens_per_forward", 0))
    decode_s = float(prev_state.get("decode_seconds", 0.0))
    forward_s = float(prev_state.get("forward_seconds", 0.0))
    pooling_s = float(prev_state.get("pooling_seconds", 0.0))
    errors: list[str] = list(prev_state.get("errors", []))
    total_wall_s = float(prev_state.get("wall_seconds", 0.0))
    items_timed = int(prev_state.get("items_timed", 0))

    with GpuMonitor(interval_s=0.2, min_free_mib=min_free_mib) as mon:
        t_load = time.perf_counter()
        model = backend._ensure_loaded("gpu")
        torch.cuda.synchronize()
        load_s = round(time.perf_counter() - t_load, 2)
        resident_alloc_mib = round(torch.cuda.memory_allocated() / 2**20, 1)
        resident_res_mib = round(torch.cuda.memory_reserved() / 2**20, 1)

        orig_doc_images = model.processor.document_images
        orig_run = model._run
        orig_pool_image = pooling.image

        def wrapped_doc_images(imgs: Sequence[Any]) -> Any:
            nonlocal forward_tokens_max
            enc = orig_doc_images(imgs)
            bs = len(imgs)
            forward_batches[bs] += 1
            grid = enc["image_grid_thw"][0].tolist()
            vis_tok = int((grid[1] // 2) * (grid[2] // 2))
            seq_len = int(enc["input_ids"].shape[1])
            forward_tokens_max = max(forward_tokens_max, bs * vis_tok)
            w, h = imgs[0].size
            key = f"{w}x{h}"
            if key not in grid_by_size:
                grid_by_size[key] = {
                    "width": w,
                    "height": h,
                    "grid_thw": [int(x) for x in grid],
                    "actual_visual_tokens": vis_tok,
                    "estimated_visual_tokens": min(4096, -(-w // 32) * -(-h // 32)),
                    "seq_len": seq_len,
                    "effective_batch_limit": backend._image_batch_limit(w, h),
                }
            return enc

        def wrapped_run(enc: Any) -> Any:
            nonlocal forward_s
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = orig_run(enc)
            torch.cuda.synchronize()
            forward_s += time.perf_counter() - t0
            return out

        def wrapped_pool_image(*args: Any, **kwargs: Any) -> Any:
            nonlocal pooling_s
            t0 = time.perf_counter()
            out = orig_pool_image(*args, **kwargs)
            pooling_s += time.perf_counter() - t0
            return out

        model.processor.document_images = wrapped_doc_images
        model._run = wrapped_run
        pooling.image = wrapped_pool_image

        torch.cuda.reset_peak_memory_stats()
        todo = [it for it in items if it["item_id"] not in done]
        last_save = time.monotonic()
        aborted_low_vram = False

        try:
            for start in range(0, len(todo), CHUNK_SIZE):
                if mon.free_floor_breached:
                    aborted_low_vram = True
                    break
                chunk = todo[start : start + CHUNK_SIZE]
                torch.cuda.synchronize()
                t_chunk = time.perf_counter()
                t_dec = time.perf_counter()
                imgs: list[Image.Image] = []
                ok: list[dict[str, Any]] = []
                for it in chunk:
                    try:
                        with Image.open(it["path"]) as raw:
                            imgs.append(raw.convert("RGB"))
                        ok.append(it)
                    except Exception as exc:
                        errors.append(f"{it['item_id']}: {type(exc).__name__}: {exc}")
                decode_s += time.perf_counter() - t_dec
                recs = backend.encode_images_multi_vector(imgs) if imgs else []
                torch.cuda.synchronize()
                total_wall_s += time.perf_counter() - t_chunk
                items_timed += len(ok)
                for it, rec in zip(ok, recs, strict=True):
                    done[it["item_id"]] = rec.centroids_i8

                now = time.monotonic()
                if now - last_save >= checkpoint_every_s:
                    cur_alloc = torch.cuda.max_memory_allocated() / 2**20
                    cur_res = torch.cuda.max_memory_reserved() / 2**20
                    _save_reps(ckpt_reps, done)
                    _write_json(
                        ckpt_state,
                        build_checkpoint_payload(
                            condition=spec.name,
                            items_done=len(done),
                            items_total=len(items),
                            items_timed=items_timed,
                            resumed_from=resumed_from,
                            wall_seconds=total_wall_s,
                            decode_seconds=decode_s,
                            forward_seconds=forward_s,
                            pooling_seconds=pooling_s,
                            peak_allocated_mib=merge_peak(
                                prev_state.get("peak_allocated_mib"), cur_alloc
                            ),
                            peak_reserved_mib=merge_peak(
                                prev_state.get("peak_reserved_mib"), cur_res
                            ),
                            peak_process_vram_mib=merge_peak(
                                prev_state.get("peak_process_vram_mib"), mon.peak_process_mib
                            ),
                            forward_batch_size_counts=forward_batches,
                            actual_grid_by_size=grid_by_size,
                            max_visual_tokens_per_forward=forward_tokens_max,
                            errors=errors,
                        ),
                    )
                    print(
                        f"[{spec.name}] checkpoint {len(done)}/{len(items)} "
                        f"({items_timed / max(total_wall_s, 1e-9):.3f} p/s) "
                        f"alloc={cur_alloc:.1f} res={cur_res:.1f} proc={mon.peak_process_mib} MiB",
                        flush=True,
                    )
                    last_save = now
        finally:
            pooling.image = orig_pool_image
            model.processor.document_images = orig_doc_images
            model._run = orig_run

        cur_alloc_mib = torch.cuda.max_memory_allocated() / 2**20
        cur_res_mib = torch.cuda.max_memory_reserved() / 2**20
        backend.unload_gpu()
        gc.collect()
        torch.cuda.empty_cache()

    mon_summary = mon.summary()
    _save_reps(ckpt_reps, done)

    peak_alloc = round(merge_peak(prev_state.get("peak_allocated_mib"), cur_alloc_mib) or 0.0, 1)
    peak_res = round(merge_peak(prev_state.get("peak_reserved_mib"), cur_res_mib) or 0.0, 1)
    peak_proc = merge_peak(
        prev_state.get("peak_process_vram_mib"), mon_summary["peak_process_vram_mib"]
    )

    # Vector parity against frozen public-bakeoff-v1 page representations (read-only).
    parity: dict[str, Any] | None = None
    if frozen_reps_path.is_file():
        frozen = _load_reps(frozen_reps_path)
        parity = summarize_parity(done, frozen)

    size_hist = Counter(f"{w}x{h}" for (w, h) in item_sizes)
    result: dict[str, Any] = {
        "condition": spec.name,
        "dataset_path": _portable_path(dataset_path),
        "dataset_sha256": sha256_file(dataset_path),
        "subset_mode": spec.subset_mode,
        "chunk_size": CHUNK_SIZE,
        "config": {
            "peak_vram_mib": spec.peak_vram_mib,
            "max_batch_size": spec.max_batch_size,
            "max_batch_tokens": spec.max_batch_tokens,
            "image_batch_token_budget": image_batch_token_budget(
                spec.peak_vram_mib, max_batch_tokens=spec.max_batch_tokens
            ),
        },
        "load_seconds": load_s,
        "resident_allocated_mib": resident_alloc_mib,
        "resident_reserved_mib": resident_res_mib,
        "items_total": len(items),
        "items_encoded": len(done),
        "items_timed": items_timed,
        "resumed_from": resumed_from,
        "aborted_low_vram": aborted_low_vram,
        "wall_seconds": round(total_wall_s, 2),
        "pages_per_sec": round(items_timed / max(total_wall_s, 1e-9), 3),
        "stage_seconds": {
            "decode": round(decode_s, 2),
            "forward_gpu": round(forward_s, 2),
            "sthac_pooling_cpu": round(pooling_s, 2),
        },
        "vram_mib": {
            "peak_allocated": peak_alloc,
            "peak_reserved": peak_res,
            "peak_process_nvml": round(peak_proc, 1) if peak_proc is not None else None,
            "peak_gpu_used": mon_summary["peak_gpu_used_mib"],
            "min_gpu_free": mon_summary["min_gpu_free_mib"],
        },
        "gpu_monitor": mon_summary,
        "shape_stats": {
            "unique_sizes": len(size_hist),
            "size_counts": dict(size_hist.most_common()),
            "actual_grid_by_size": grid_by_size,
            "forward_batch_size_counts": {str(k): v for k, v in sorted(forward_batches.items())},
            "total_forward_passes": int(sum(forward_batches.values())),
            "max_batch_size_executed": max(forward_batches) if forward_batches else 0,
            "max_visual_tokens_per_forward": forward_tokens_max,
        },
        "errors": errors,
        "error_count": len(errors),
        "parity_vs_frozen_bakeoff_v1": parity,
        "runtime": _runtime_info(),
    }
    _write_json(
        ckpt_state,
        build_checkpoint_payload(
            condition=spec.name,
            items_done=len(done),
            items_total=len(items),
            items_timed=items_timed,
            resumed_from=resumed_from,
            wall_seconds=total_wall_s,
            decode_seconds=decode_s,
            forward_seconds=forward_s,
            pooling_seconds=pooling_s,
            peak_allocated_mib=peak_alloc,
            peak_reserved_mib=peak_res,
            peak_process_vram_mib=peak_proc,
            forward_batch_size_counts=forward_batches,
            actual_grid_by_size=grid_by_size,
            max_visual_tokens_per_forward=forward_tokens_max,
            errors=errors,
        ),
    )
    if not aborted_low_vram:
        _write_json(result_path, result)
    print(
        f"[{spec.name}] DONE {len(done)}/{len(items)} pages, {result['pages_per_sec']} p/s, "
        f"alloc={peak_alloc} res={peak_res} proc={peak_proc} MiB, errors={len(errors)}",
        flush=True,
    )
    return result


def run_abba_throughput(
    *,
    dataset_path: Path,
    run_dir: Path,
    runs_per_side: int = 6,
    warmup_per_side: int = 2,
    min_free_mib: float = 4096.0,
) -> dict[str, Any]:
    """Decoupled in-process ABBA throughput comparison (no VRAM claims from shared allocator)."""
    import gc

    import torch
    from PIL import Image

    if runs_per_side < 5 or runs_per_side % 2 != 0:
        raise ValueError("runs_per_side must be an even integer >= 6 for balanced ABBA blocks")

    dataset, all_pages, all_sizes = _load_page_items_with_sizes(dataset_path)
    abba_indices = select_abba_mixed_indices(all_sizes, chunk_size=CHUNK_SIZE)
    page_items = [all_pages[i] for i in abba_indices]
    # Preload RGB images outside the timed windows (matching evals/omnievie_throughput.py).
    page_chunks: list[list[Image.Image]] = []
    for start in range(0, len(page_items), CHUNK_SIZE):
        chunk_imgs = []
        for it in page_items[start : start + CHUNK_SIZE]:
            with Image.open(it["path"]) as im:
                chunk_imgs.append(im.convert("RGB"))
        page_chunks.append(chunk_imgs)

    photo_items = [it for it in dataset["items"] if it["kind"] == "image"][:64]
    photos: list[Image.Image] = []
    for it in photo_items:
        with Image.open(it["path"]) as im:
            photos.append(im.convert("RGB"))

    vram_budgeted = OmniEVIE4BBackend(
        head_dim=DEFAULT_MV_DIM, max_batch_size=8, max_batch_tokens=16384, peak_vram_mib=12288
    )
    model = vram_budgeted._ensure_loaded("gpu")
    legacy_16k = OmniEVIE4BBackend(
        head_dim=DEFAULT_MV_DIM, max_batch_size=8, max_batch_tokens=16384, peak_vram_mib=32768
    )
    legacy_16k._model = model
    legacy_16k._gate = vram_budgeted._gate
    legacy_16k._device_loaded = "gpu"

    sides = {"vram_budgeted": vram_budgeted, "legacy_16k": legacy_16k}

    # Verify batching histograms for both sides on pages and photos.
    orig_doc_images = model.processor.document_images
    active_counter: Counter[int] = Counter()

    def counting_doc_images(imgs: Sequence[Any]) -> Any:
        active_counter[len(imgs)] += 1
        return orig_doc_images(imgs)

    model.processor.document_images = counting_doc_images

    order = ["vram_budgeted", "legacy_16k"] * warmup_per_side
    abba = ["vram_budgeted", "legacy_16k", "legacy_16k", "vram_budgeted"]
    order += [abba[i % 4] for i in range(2 * runs_per_side)]

    times: dict[str, list[float]] = {s: [] for s in sides}
    cpu_per_wall: dict[str, list[float]] = {s: [] for s in sides}
    gpu_utils: dict[str, list[int]] = {s: [] for s in sides}
    # Record baseline small (<512 MiB) desktop C+G processes (e.g. compositor/Electron GPU)
    # before timed windows so we only flag genuine competing compute loads as contamination.
    pre_abba = _nvidia_smi_sample(my_pid=os.getpid())
    baseline_small_pids = {
        pid for pid, mib in pre_abba["foreign_compute_pids"].items() if int(mib) < 512
    }
    foreign_pids_seen: dict[int, int] = {}
    batch_hist: dict[str, Counter[int]] = {s: Counter() for s in sides}
    diffs: list[float] = []
    errors = 0
    last_vecs: dict[str, np.ndarray] = {}

    load_start = os.getloadavg()
    try:
        for step_idx, side in enumerate(order):
            timed = step_idx >= 2 * warmup_per_side
            active_counter = Counter()
            torch.cuda.synchronize()
            c0, t0 = time.process_time(), time.perf_counter()
            with GpuMonitor(interval_s=0.2, min_free_mib=min_free_mib) as mon:
                try:
                    recs = []
                    for chunk in page_chunks:
                        recs.extend(sides[side].encode_images_multi_vector(chunk))
                except Exception:
                    errors += 1
                    continue
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            dc = time.process_time() - c0
            if len(recs) != len(page_items):
                errors += 1
                continue
            last_vecs[side] = np.stack([r.mean_f32 for r in recs])
            if len(last_vecs) == 2:
                diffs.append(
                    float(np.abs(last_vecs["vram_budgeted"] - last_vecs["legacy_16k"]).max())
                )
            if timed:
                times[side].append(dt)
                cpu_per_wall[side].append(dc / dt)
                gpu_utils[side].extend(mon.gpu_util_samples)
                batch_hist[side] += active_counter
                for fpid, fmib in mon.foreign_compute_max_mib.items():
                    foreign_pids_seen[fpid] = max(foreign_pids_seen.get(fpid, 0), fmib)

        # 64-photo non-regression check: confirm vram_budgeted still runs bs=8 batches.
        photo_check: dict[str, Any] = {}
        for side in ("vram_budgeted", "legacy_16k"):
            active_counter = Counter()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            precs = sides[side].encode_images_multi_vector(photos)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            photo_check[side] = {
                "items": len(precs),
                "seconds": round(dt, 3),
                "items_per_sec": round(len(precs) / max(dt, 1e-9), 2),
                "batch_size_counts": {str(k): v for k, v in sorted(active_counter.items())},
                "max_batch_size_executed": max(active_counter) if active_counter else 0,
            }
    finally:
        model.processor.document_images = orig_doc_images
        vram_budgeted.unload_gpu()
        gc.collect()
        torch.cuda.empty_cache()

    load_end = os.getloadavg()
    a = np.asarray(times["vram_budgeted"], dtype=np.float64)
    b = np.asarray(times["legacy_16k"], dtype=np.float64)
    p_val = exact_mannwhitney_u_pvalue(a.tolist(), b.tolist())
    # ratio > 1 means vram_budgeted is faster (smaller seconds); < 1 means slower.
    speed_ratio = float(np.median(b) / np.median(a))
    rel_gap = abs(speed_ratio - 1.0)
    if p_val < 0.05 and rel_gap >= MIN_ABBA_EFFECT:
        verdict = "vram_budgeted faster" if speed_ratio > 1.0 else "vram_budgeted slower"
    elif p_val < 0.05:
        verdict = "difference below 10%"
    else:
        verdict = "no measurable difference"

    n_pages = len(page_items)
    abba_dir = run_dir / "abba-mixed"
    abba_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "note": (
            "Shared-model in-process ABBA measures throughput and output parity only; "
            "VRAM peaks are measured in separate clean-process runs."
        ),
        "dataset_path": _portable_path(dataset_path),
        "dataset_sha256": sha256_file(dataset_path),
        "runs_per_side": runs_per_side,
        "warmup_per_side": warmup_per_side,
        "min_effect": MIN_ABBA_EFFECT,
        "chunk_size": CHUNK_SIZE,
        "page_items": n_pages,
        "page_size_counts": dict(
            Counter(f"{all_sizes[i][0]}x{all_sizes[i][1]}" for i in abba_indices)
        ),
        "seconds": {s: [round(x, 4) for x in v] for s, v in times.items()},
        "pages_per_sec_median": {
            s: round(n_pages / float(np.median(v)), 3) for s, v in times.items()
        },
        "pages_per_sec_range": {
            s: [round(n_pages / max(v), 3), round(n_pages / min(v), 3)] for s, v in times.items()
        },
        "median_speed_ratio_budgeted_over_legacy": round(speed_ratio, 4),
        "p_value": round(p_val, 6),
        "verdict": verdict,
        "process_cpu_per_wall_median": {
            s: round(float(np.median(v)), 3) for s, v in cpu_per_wall.items()
        },
        "gpu_util_mean": {
            s: round(float(np.mean(v)), 2) if v else None for s, v in gpu_utils.items()
        },
        "batch_size_counts_timed": {
            s: {str(k): v for k, v in sorted(c.items())} for s, c in batch_hist.items()
        },
        "foreign_compute_pids_during_timed": {
            str(pid): {"comm": _pid_comm(pid), "peak_mib": mib}
            for pid, mib in sorted(foreign_pids_seen.items())
        },
        "competing_compute_pids_during_timed": {
            str(pid): {"comm": _pid_comm(pid), "peak_mib": mib}
            for pid, mib in sorted(foreign_pids_seen.items())
            if is_competing_compute_process(pid, mib, baseline_small_pids=baseline_small_pids)
        },
        "errors": errors,
        "max_mean_vector_diff": round(max(diffs), 6) if diffs else None,
        "photo_non_regression_64": photo_check,
        "load_average_start": list(load_start),
        "load_average_end": list(load_end),
        "runtime": _runtime_info(),
    }
    _write_json(abba_dir / "result.json", result)
    print(
        f"[abba-mixed] pages/s={result['pages_per_sec_median']} ratio={speed_ratio:.3f}x "
        f"p={p_val:.4f} ({verdict}), photo_max_bs="
        f"{photo_check['vram_budgeted']['max_batch_size_executed']}",
        flush=True,
    )
    return result


# --------------------------------------------------------------------------- report rendering


def evaluate_gates(
    full_12g: Mapping[str, Any] | None,
    mixed_16g: Mapping[str, Any] | None,
    abba: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Evaluate all pre-registered pass criteria against recorded JSON artifacts."""
    checks: dict[str, bool | None] = {}
    if full_12g is not None:
        v = full_12g["vram_mib"]
        checks["full_12g_zero_errors"] = int(full_12g["error_count"]) == 0
        checks["full_12g_complete_2470"] = int(full_12g["items_encoded"]) == int(
            full_12g["items_total"]
        )
        checks["full_12g_unbroken_run"] = int(full_12g["resumed_from"]) == 0
        checks["full_12g_alloc_under_16gib"] = (
            float(v["peak_allocated"]) < COEXISTENCE_VRAM_LIMIT_MIB
        )
        checks["full_12g_reserved_under_16gib"] = (
            float(v["peak_reserved"]) < COEXISTENCE_VRAM_LIMIT_MIB
        )
        checks["full_12g_nvml_under_16gib"] = (
            v["peak_process_nvml"] is not None
            and float(v["peak_process_nvml"]) < COEXISTENCE_VRAM_LIMIT_MIB
        )
        checks["full_12g_all_under_declared_12gib"] = (
            float(v["peak_allocated"]) <= DEFAULT_BACKEND_VRAM_LIMIT_MIB
            and float(v["peak_reserved"]) <= DEFAULT_BACKEND_VRAM_LIMIT_MIB
            and v["peak_process_nvml"] is not None
            and float(v["peak_process_nvml"]) <= DEFAULT_BACKEND_VRAM_LIMIT_MIB
        )
        parity = full_12g.get("parity_vs_frozen_bakeoff_v1")
        if parity is not None and parity.get("mean_cosine") is not None:
            checks["full_12g_structural_invariants"] = int(parity["structural_error_count"]) == 0
            checks["full_12g_parity_mean_cos_ge_0995"] = (
                float(parity["mean_cosine"]["mean"]) >= 0.995
            )
            checks["full_12g_parity_p01_cos_ge_099"] = float(parity["mean_cosine"]["p01"]) >= 0.99
        else:
            checks["full_12g_structural_invariants"] = None
            checks["full_12g_parity_mean_cos_ge_0995"] = None
            checks["full_12g_parity_p01_cos_ge_099"] = None

    if mixed_16g is not None:
        v16 = mixed_16g["vram_mib"]
        checks["mixed_16g_zero_errors"] = int(mixed_16g["error_count"]) == 0
        checks["mixed_16g_complete"] = int(mixed_16g["items_encoded"]) == int(
            mixed_16g["items_total"]
        ) and not bool(mixed_16g.get("aborted_low_vram"))
        checks["mixed_16g_all_under_16gib"] = (
            float(v16["peak_allocated"]) < COEXISTENCE_VRAM_LIMIT_MIB
            and float(v16["peak_reserved"]) < COEXISTENCE_VRAM_LIMIT_MIB
            and v16["peak_process_nvml"] is not None
            and float(v16["peak_process_nvml"]) < COEXISTENCE_VRAM_LIMIT_MIB
        )
        checks["mixed_16g_exercises_multi_page_batches"] = (
            int(mixed_16g["shape_stats"]["max_batch_size_executed"]) >= 2
        )

    if abba is not None:
        checks["abba_zero_errors"] = int(abba["errors"]) == 0
        checks["abba_no_foreign_gpu_contamination"] = not bool(
            abba.get("competing_compute_pids_during_timed")
        )
        checks["photo_bs8_preserved"] = (
            int(abba["photo_non_regression_64"]["vram_budgeted"]["max_batch_size_executed"]) == 8
        )

    passed = bool(checks) and all(val is True for val in checks.values())
    return {"passed": passed, "checks": checks}


def _fmt_mib_gib(val: float | None) -> str:
    if val is None:
        return "n/a"
    return f"{val:.1f} MiB ({val / 1024.0:.2f} GiB)"


def build_report(run_dir: Path) -> dict[str, Any]:
    """Load condition JSONs from ``run_dir`` and assemble the consolidated report."""
    loaded: dict[str, Any] = {}
    for name in ("full-12g", "mixed-16g", "mixed-legacy-16k", "abba-mixed"):
        p = run_dir / name / "result.json"
        if p.is_file():
            entry = json.loads(p.read_text(encoding="utf-8"))
            if "dataset_path" in entry:
                entry["dataset_path"] = _portable_path(entry["dataset_path"])
            loaded[name] = entry
    gates = evaluate_gates(
        loaded.get("full-12g"), loaded.get("mixed-16g"), loaded.get("abba-mixed")
    )
    return {
        "issue": "poipoi300/media-index#15",
        "coexistence_vram_limit_mib": COEXISTENCE_VRAM_LIMIT_MIB,
        "gates": gates,
        "conditions": {k: v for k, v in loaded.items() if k != "abba-mixed"},
        "abba_mixed": loaded.get("abba-mixed"),
    }


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render ``evals/results/omnievie_page_vram_v1.md``."""
    gates = report["gates"]
    conds = report["conditions"]
    abba = report.get("abba_mixed")
    verdict = "PASS" if gates["passed"] else "FAIL / INCOMPLETE"

    lines = [
        "# OmniEVIE-4B Mixed-Size Page Indexing VRAM Evaluation (`media-index#15`)",
        "",
        (
            f"- **Pre-registered gate verdict:** **{verdict}** "
            "(threshold: `< 16,384 MiB` / `16.00 GiB` across allocated, reserved, and NVML VRAM)"
        ),
        (
            "- **Dataset:** offline `public-bakeoff-v1` ViDoRe V3 pages (`2,470` mixed-size pages "
            "across `7` distinct dimensions); original `public-bakeoff-v1` run caches and "
            "`bakeoff_public_v1.{json,md}` are preserved untouched."
        ),
        "",
        "## 1. Clean-Process VRAM & Throughput Runs",
        "",
        (
            "| Condition | Pages | `peak_vram_mib` | Token budget | Max batch | "
            "Peak allocated | Peak reserved | Peak NVML process | Pages/s | Errors | Resumed |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("full-12g", "mixed-16g", "mixed-legacy-16k"):
        c = conds.get(name)
        if not c:
            continue
        cfg = c["config"]
        v = c["vram_mib"]
        sh = c["shape_stats"]
        lines.append(
            f"| `{name}` | {c['items_encoded']}/{c['items_total']} | {cfg['peak_vram_mib']} | "
            f"{cfg['image_batch_token_budget']} | {sh['max_batch_size_executed']} | "
            f"{_fmt_mib_gib(v['peak_allocated'])} | {_fmt_mib_gib(v['peak_reserved'])} | "
            f"{_fmt_mib_gib(v['peak_process_nvml'])} | {c['pages_per_sec']:.3f} | "
            f"{c['error_count']} | {c['resumed_from']} |"
        )

    full = conds.get("full-12g")
    if full:
        st = full["stage_seconds"]
        wall = max(float(full["wall_seconds"]), 1e-9)
        overhead_s = max(0.0, wall - (st["decode"] + st["forward_gpu"] + st["sthac_pooling_cpu"]))
        dec_pct = 100.0 * st["decode"] / wall
        fwd_pct = 100.0 * st["forward_gpu"] / wall
        pool_pct = 100.0 * st["sthac_pooling_cpu"] / wall
        ovh_pct = 100.0 * overhead_s / wall
        foreign_map = full["gpu_monitor"].get("foreign_compute_pids") or {}
        large_foreign = {pid: mib for pid, mib in foreign_map.items() if int(mib) >= 512}
        shared_note = (
            f" (shared-host figure: {len(large_foreign)} foreign compute PIDs up to "
            f"{max(large_foreign.values())} MiB overlapped during the {wall / 60.0:.0f} min pass; "
            "per-process VRAM is isolated and clean throughput comes from `abba-mixed`)"
            if large_foreign
            else ""
        )
        lines += [
            "",
            "### Stage Timing Breakdown (`full-12g`, limiter evidence)",
            "",
            (
                f"- Wall time: **{full['wall_seconds']:.1f} s** "
                f"({full['pages_per_sec']:.3f} pages/s across {full['items_encoded']} pages, "
                f"`chunk_size={full['chunk_size']}`){shared_note}"
            ),
            f"- PIL decode: `{st['decode']:.1f} s` ({dec_pct:.1f}% of wall time)",
            (
                f"- GPU forward (`model._run`): `{st['forward_gpu']:.1f} s` "
                f"({fwd_pct:.1f}% of wall time)"
            ),
            (
                f"- CPU ST-HAC pooling (`pooling.image`): `{st['sthac_pooling_cpu']:.1f} s` "
                f"({pool_pct:.1f}% of wall time)"
            ),
            (
                f"- Processor + host overhead (`wall - stages`): `{overhead_s:.1f} s` "
                f"({ovh_pct:.1f}% of wall time)"
            ),
            f"- Mean device GPU utilization: `{full['gpu_monitor']['gpu_util_mean']}%`",
            "",
            "### Actual Shape & Token Statistics (`full-12g`)",
            "",
            (
                "| Page size (WxH) | Count | `image_grid_thw` | Actual visual tokens | "
                "Est. tokens (`ceil/32`) | Seq len | Limit @ 12 GiB |"
            ),
            "|---|---:|---|---:|---:|---:|---:|",
        ]
        counts = full["shape_stats"]["size_counts"]
        grids = full["shape_stats"]["actual_grid_by_size"]
        for sz, cnt in counts.items():
            g = grids.get(sz, {})
            lines.append(
                f"| `{sz}` | {cnt} | `{g.get('grid_thw')}` | {g.get('actual_visual_tokens')} | "
                f"{g.get('estimated_visual_tokens')} | {g.get('seq_len')} | "
                f"{g.get('effective_batch_limit')} |"
            )

        parity = full.get("parity_vs_frozen_bakeoff_v1")
        if parity and parity.get("mean_cosine"):
            mc = parity["mean_cosine"]
            sm = parity["sym_centroid_maxsim"]
            md = parity["mean_max_abs_diff"]
            lines += [
                "",
                "### Output Parity vs Frozen `public-bakeoff-v1` Page Centroids",
                "",
                (
                    f"- Checked `{parity['items_matched_ref']}/{parity['items_checked']}` pages, "
                    f"structural invariant errors: `{parity['structural_error_count']}`"
                ),
                (
                    f"- Reconstructed 64D mean cosine: mean **{mc['mean']:.5f}**, "
                    f"median `{mc['median']:.5f}`, p01 `{mc['p01']:.5f}`, min `{mc['min']:.5f}`"
                ),
                (
                    f"- Reconstructed 64D mean max abs diff: median `{md['median']:.5f}`, "
                    f"max `{md['max']:.5f}`"
                ),
                (
                    f"- Symmetric centroid self-MaxSim: mean **{sm['mean']:.5f}**, "
                    f"median `{sm['median']:.5f}`, p01 `{sm['p01']:.5f}`, min `{sm['min']:.5f}`"
                ),
            ]

    if abba:
        vb_med = abba["pages_per_sec_median"]["vram_budgeted"]
        vb_rng = abba["pages_per_sec_range"]["vram_budgeted"]
        lg_med = abba["pages_per_sec_median"]["legacy_16k"]
        lg_rng = abba["pages_per_sec_range"]["legacy_16k"]
        cpu_vb = abba["process_cpu_per_wall_median"]["vram_budgeted"]
        cpu_lg = abba["process_cpu_per_wall_median"]["legacy_16k"]
        util_vb = abba["gpu_util_mean"]["vram_budgeted"]
        util_lg = abba["gpu_util_mean"]["legacy_16k"]
        ph_vb = abba["photo_non_regression_64"]["vram_budgeted"]
        ph_lg = abba["photo_non_regression_64"]["legacy_16k"]
        ratio = abba["median_speed_ratio_budgeted_over_legacy"]
        lines += [
            "",
            "## 2. Paired ABBA Mixed-Page Throughput & Photo Non-Regression",
            "",
            (
                f"- Workload: `{abba['page_items']}` mixed-size pages "
                f"(`{abba['page_size_counts']}`), `{abba['runs_per_side']}` timed runs/side "
                f"({abba['runs_per_side'] // 2} balanced ABBA blocks) after "
                f"`{abba['warmup_per_side']}` warmups, `chunk_size={abba['chunk_size']}`."
            ),
            (
                f"- `vram_budgeted` (`12288 MiB`, `bs=1`): median **{vb_med:.3f} pages/s** "
                f"(range `{vb_rng[0]:.3f}`-`{vb_rng[1]:.3f}`), CPU/wall `{cpu_vb:.2f}`, "
                f"GPU util `{util_vb}%`"
            ),
            (
                f"- `legacy_16k` (`32768 MiB`, `bs=4/6`): median **{lg_med:.3f} pages/s** "
                f"(range `{lg_rng[0]:.3f}`-`{lg_rng[1]:.3f}`), CPU/wall `{cpu_lg:.2f}`, "
                f"GPU util `{util_lg}%`"
            ),
            (
                f"- Ratio (`vram_budgeted / legacy_16k`): **{ratio:.3f}x**, exact two-sided "
                f"Mann-Whitney U `p = {abba['p_value']:.4f}` -> **{abba['verdict']}** "
                "(min effect `10%`)."
            ),
            (
                f"- Output max mean-vector diff: `{abba['max_mean_vector_diff']}`, "
                f"errors: `{abba['errors']}`, foreign GPU PIDs: "
                f"`{abba['foreign_compute_pids_during_timed']}`."
            ),
            (
                f"- 64-photo non-regression: `vram_budgeted` max batch size "
                f"**`{ph_vb['max_batch_size_executed']}`** (`{ph_vb['items_per_sec']:.2f}` "
                f"photos/s) vs `legacy_16k` max batch size `{ph_lg['max_batch_size_executed']}` "
                f"(`{ph_lg['items_per_sec']:.2f}` photos/s)."
            ),
        ]

    lines += ["", "## 3. Pre-Registered Gate Checks", ""]
    for k, val in gates["checks"].items():
        status = "PASS" if val is True else ("N/A" if val is None else "FAIL")
        lines.append(f"- `{k}`: **{status}**")

    first_cond: Mapping[str, Any] = full or next(iter(conds.values()), {})
    rt = first_cond.get("runtime")
    if rt:
        pkgs = ", ".join(f"{k} `{v}`" for k, v in rt.get("packages", {}).items() if v)
        lines += [
            "",
            "## 4. Runtime & Provenance",
            "",
            f"- GPU: `{rt.get('nvidia_smi')}` (SM `{rt.get('compute_capability')}`)",
            (
                f"- Python `{rt.get('python')}`, torch `{rt.get('torch')}` "
                f"(CUDA `{rt.get('cuda_runtime')}`), `gdn_kernel={rt.get('gdn_kernel')}`"
            ),
            f"- Packages: {pkgs}",
            f"- Commit: `{rt.get('git_commit')}`",
        ]
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gdn-kernel", choices=("torch", "fla"), default="torch")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pages = sub.add_parser("run-pages", help="Run a clean-process page VRAM condition")
    p_pages.add_argument("--condition", choices=tuple(CONDITIONS), required=True)
    p_pages.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p_pages.add_argument("--frozen-reps", type=Path, default=DEFAULT_FROZEN_PAGE_REPS)
    p_pages.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    p_pages.add_argument("--checkpoint-every", type=float, default=120.0)
    p_pages.add_argument("--min-free-mib", type=float, default=4096.0)

    p_abba = sub.add_parser("run-abba", help="Run decoupled ABBA mixed-page throughput comparison")
    p_abba.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p_abba.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    p_abba.add_argument("--runs", type=int, default=6)
    p_abba.add_argument("--warmup", type=int, default=2)
    p_abba.add_argument("--min-free-mib", type=float, default=4096.0)

    p_rep = sub.add_parser("report", help="Render consolidated JSON and Markdown report")
    p_rep.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    p_rep.add_argument("--out", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.gdn_kernel == "torch":
        sys.modules["fla"] = None  # type: ignore[assignment]

    if args.cmd == "run-pages":
        run_pages_condition(
            CONDITIONS[args.condition],
            dataset_path=args.dataset,
            frozen_reps_path=args.frozen_reps,
            run_dir=args.run_dir,
            checkpoint_every_s=args.checkpoint_every,
            min_free_mib=args.min_free_mib,
        )
        return 0
    if args.cmd == "run-abba":
        run_abba_throughput(
            dataset_path=args.dataset,
            run_dir=args.run_dir,
            runs_per_side=args.runs,
            warmup_per_side=args.warmup,
            min_free_mib=args.min_free_mib,
        )
        return 0
    if args.cmd == "report":
        report = build_report(args.run_dir)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        _write_json(args.out.with_suffix(".json"), report)
        args.out.with_suffix(".md").write_text(render_markdown(report), encoding="utf-8")
        print(
            f"Wrote {args.out.with_suffix('.json')} and {args.out.with_suffix('.md')}", flush=True
        )
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
