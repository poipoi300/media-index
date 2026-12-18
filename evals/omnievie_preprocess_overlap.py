"""OmniEVIE-4B image indexing with preprocessing and decode beside the GPU (media-index#77,
media-index#83).

Protocol (``benchmark-checklist``), the #65 one with these sides on one loaded model:

- ``before``: the backend module as it was at ``--before-ref``, ``pool_workers=N``, loaded from
  git under its own module name. For v1 (#77) that was the #65 path: decode finished before the
  first forward, and preprocessing ran on the GPU thread. For v2 (#83) it is #77's path:
  decode, preprocessing and Ward pooling on threads of the GPU's process.
- ``after``: this tree's backend, ``pool_workers=N``. For v2, ``N`` worker processes decode,
  preprocess and pool each image, and one thread stacks the next batch's inputs.
- ``reference``: the ``--before-ref`` module with ``pool_workers=0``, the serial path. Its first
  run is the byte reference every other run's records are compared with; its second bounds the
  forward pass's own run-to-run noise. ``serial`` is this tree's ``pool_workers=0``, run once.

Each run times ``encode_image_bytes_with_records`` on raw bytes, the indexer's GPU consumer
call, between ``torch.cuda.synchronize()`` calls; file reads happen before. Two warm-ups per
timed side are discarded (the first ``after`` call also starts its workers, timed apart),
then ``--runs`` per side in ABBA blocks. A forward-only pass runs before the first block and
after each one: this tree's batches of the window one after another, with the inputs
preprocessed beforehand and nothing else running, the GPU-bound ceiling at that load. A run's
ceiling is the mean of the two passes around its block. The done bar of #83 is ``after`` at a
median 95% or more of its ceiling, ahead of ``before`` at p < 0.05, with every record equal
to the reference. A side is called faster when an exact permutation test of the side labels
within each block rejects at 0.05 and the median gap is at least 10%.

Every run also sums the wall time spent inside the model's forward passes, so a shortfall
splits into forward passes slowed by the CPU work beside them and GPU idle time, and records
the CPU time and memory (PSS) of this process and of the worker processes.

    python evals/omnievie_preprocess_overlap.py --image-dir /path/to/photos --count 24 --seed 65 \\
        --out evals/results/omnievie_preprocess_overlap_v2

Only counts, pixel sizes and hashes are recorded, never file names.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import itertools
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (str(_HERE), str(_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from omnievie_throughput import MIN_EFFECT  # noqa: E402
from omnievie_ward_overlap import (  # noqa: E402
    FOREIGN_HEAVY_MIB,
    GpuSampler,
    manifest,
    mean_or_none,
    select_images,
)

BACKEND = "src/media_index/omnievie_backend.py"
EXACT_LABELINGS = 200_000  # past this many, the permutation test samples them
DONE_SHARE = 0.95  # media-index#83: after's median share of its block ceiling
# Modules the old backend imports from this tree: they must not have changed since then.
SHARED = (
    "src/media_index/multimodal_backends.py",
    "src/media_index/multivector.py",
    "src/media_index/protocol.py",
    "src/media_index/transformers_backend.py",
    "src/media_index/imaging.py",
)


def git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(_ROOT), *args], capture_output=True, text=True, check=True
    ).stdout


def load_before(ref: str, shared: tuple[str, ...] = SHARED) -> tuple[ModuleType, str]:
    """The backend module at ``ref``, under its own name, and that commit's full SHA. The
    ``shared`` modules it imports from this tree must not have changed since ``ref``."""
    sha = git("rev-parse", f"{ref}^{{commit}}").strip()
    drift = git("diff", "--stat", sha, "--", *shared).strip()
    if drift:
        raise SystemExit(f"modules the old backend imports changed since {sha}:\n{drift}")
    source = git("show", f"{sha}:{BACKEND}")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "omnievie_backend_before.py"
        path.write_text(source, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("omnievie_backend_before", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return module, sha


class ForwardClock:
    """Wall seconds spent inside ``model._run``, which ends with a copy to the CPU and so
    waits for the GPU."""

    def __init__(self, model: Any) -> None:
        self.seconds = 0.0
        run = model._run

        def timed(enc: Any) -> Any:
            t = time.perf_counter()
            try:
                return run(enc)
            finally:
                self.seconds += time.perf_counter() - t

        model._run = timed


def forward_only(backend: Any, raws: list[bytes], clock: ForwardClock) -> float:
    """Seconds of this tree's forward passes over the window, back to back, nothing else
    running: the GPU-bound ceiling."""
    from media_index.omnievie_backend import _done
    from media_index.transformers_backend import decode_upright_rgb

    model = backend._ensure_loaded("gpu")
    batches = backend._image_batches(_done([decode_upright_rgb(raw) for raw in raws]), {})
    encs = [model.processor.document_images([img for _, img in batch]) for batch in batches]
    before = clock.seconds
    for enc in encs:
        model._run(enc)
    return clock.seconds - before


def worker_pids(backend: Any) -> list[int]:
    """The worker processes of this tree's backend (none on the serial path or the old one)."""
    pool = getattr(backend, "_workers", None)
    return sorted(pool.executor._processes) if pool is not None else []


def cpu_seconds(pid: int) -> float:
    """User plus system CPU seconds of ``pid`` so far."""
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")


def pss_mib(pid: int | str = "self") -> float:
    """Proportional set size: shared library pages count once across the processes."""
    for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
        if line.startswith("Pss:"):
            return int(line.split()[1]) / 1024
    raise ValueError(f"no Pss in /proc/{pid}/smaps_rollup")


def mean_block_log_speedup(
    timed: list[dict[str, Any]], slow: str = "before", fast: str = "after"
) -> float:
    """Mean over blocks of mean log seconds of ``slow`` minus ``fast``: positive when ``fast``
    is faster, the statistic :func:`blocked_permutation_p` tests."""
    gaps = []
    for block in sorted({r["block"] for r in timed}):
        logs = {
            s: [np.log(r["seconds"]) for r in timed if r["block"] == block and r["side"] == s]
            for s in (slow, fast)
        }
        gaps.append(np.mean(logs[slow]) - np.mean(logs[fast]))
    return float(np.mean(gaps))


def blocked_permutation_p(
    timed: list[dict[str, Any]], slow: str = "before", fast: str = "after"
) -> float:
    """Two-sided exact p-value of the mean per-block log speedup, ``slow`` over ``fast``,
    permuting the side labels within each ABBA block only, so slow drift in the machine's
    load between blocks cannot count as a difference between sides."""
    blocks: dict[int, list[tuple[str, float]]] = {}
    for r in timed:
        if r["side"] in (slow, fast):
            blocks.setdefault(r["block"], []).append((r["side"], float(np.log(r["seconds"]))))

    def statistic(labels: list[tuple[str, ...]]) -> float:
        gaps = []
        for runs_in_block, sides in zip(blocks.values(), labels, strict=True):
            logs = [t for _, t in runs_in_block]
            a = [t for t, s in zip(logs, sides, strict=True) if s == slow]
            b = [t for t, s in zip(logs, sides, strict=True) if s == fast]
            gaps.append(np.mean(a) - np.mean(b))
        return float(np.mean(gaps))

    for block, runs_in_block in blocks.items():
        if {s for s, _ in runs_in_block} != {slow, fast}:
            raise ValueError(f"block {block} lacks a completed run of {slow!r} or {fast!r}")
    observed = statistic([tuple(s for s, _ in runs_in_block) for runs_in_block in blocks.values()])
    options = [
        sorted(set(itertools.permutations(s for s, _ in runs_in_block)))
        for runs_in_block in blocks.values()
    ]
    if math.prod(map(len, options)) <= EXACT_LABELINGS:
        values = [statistic(list(labels)) for labels in itertools.product(*options)]
        return sum(abs(v) >= abs(observed) - 1e-12 for v in values) / len(values)
    # Too many labelings to list: a seeded Monte Carlo over the same within-block shuffles.
    rng = random.Random(0)
    hits = sum(
        abs(statistic([rng.choice(o) for o in options])) >= abs(observed) - 1e-12
        for _ in range(EXACT_LABELINGS)
    )
    return (hits + 1) / (EXACT_LABELINGS + 1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image-dir", type=Path)
    source.add_argument("--dataset", type=Path)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--seed", type=int, default=65)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=8, help="timed runs per side (even)")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--pool-workers", type=int, default=4)
    parser.add_argument("--before-ref", default="ac57fd6")
    parser.add_argument("--gdn-kernel", choices=("torch", "fla"), default="torch")
    args = parser.parse_args(argv)
    if args.runs % 2:
        parser.error("--runs must be even: each ABBA block times each side twice")
    if args.warmup < 1:
        parser.error("--warmup must be at least 1: the first after call starts its workers")
    if args.gdn_kernel == "torch":
        sys.modules["fla"] = None  # type: ignore[assignment]

    import torch

    from media_index.omnievie_backend import OmniEVIE4BBackend

    before_module, before_sha = load_before(args.before_ref)
    paths = select_images(args)
    raws = [p.read_bytes() for p in paths]
    selection = "\n".join(sorted(hashlib.sha256(raw).hexdigest() for raw in raws))
    sides: dict[str, Any] = {
        "reference": before_module.OmniEVIE4BBackend(pool_workers=0, local_files_only=True),
        "before": before_module.OmniEVIE4BBackend(
            pool_workers=args.pool_workers, local_files_only=True
        ),
        "after": OmniEVIE4BBackend(pool_workers=args.pool_workers, local_files_only=True),
        "serial": OmniEVIE4BBackend(pool_workers=0, local_files_only=True),
    }
    model = sides["reference"]._ensure_loaded("gpu")
    for side in sides.values():
        side._model, side._gate, side._device_loaded = model, sides["reference"]._gate, "gpu"
    clock = ForwardClock(model)

    report: dict[str, Any] = {
        "issue": "media-index#83",
        "images": len(raws),
        "selection_seed": args.seed,
        # SHA-256 of the sorted per-file SHA-256s: the same bytes, wherever they live.
        "selection_sha256": hashlib.sha256(selection.encode()).hexdigest(),
        "megabytes_read": round(sum(map(len, raws)) / 2**20, 1),
        "before_ref": before_sha,
        "runs_per_side": args.runs,
        "warmup_per_side": args.warmup,
        "min_effect": MIN_EFFECT,
        "pool_workers": args.pool_workers,
        "gdn_kernel": args.gdn_kernel,
        "nproc": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "load_average_start": os.getloadavg(),
        "manifest": manifest(),
    }
    items = [(str(i), raw) for i, raw in enumerate(raws)]
    runs: list[dict[str, Any]] = []
    outputs: list[dict[str, bytes]] = []
    ceilings: list[dict[str, Any]] = []

    def run(side: str, *, warmup: bool, block: int | None) -> None:
        load_start = os.getloadavg()[0]
        torch.cuda.synchronize()
        forward_before = clock.seconds
        w0 = {pid: cpu_seconds(pid) for pid in worker_pids(sides[side])}
        c0, t0 = time.process_time(), time.perf_counter()
        with GpuSampler() as gpu:
            try:
                records, _ = sides[side].encode_image_bytes_with_records(items)
            except Exception as exc:  # counted; the run is excluded from the timings
                runs.append({"side": side, "warmup": warmup, "error": repr(exc)})
                outputs.append({})
                return
            torch.cuda.synchronize()
            seconds = time.perf_counter() - t0
            process_cpu = time.process_time() - c0
        # Per worker; one that started during the call counts from zero.
        after_pids = worker_pids(sides[side])
        worker_cpu = sum(cpu_seconds(pid) - w0.get(pid, 0.0) for pid in after_pids)
        outputs.append({key: rec.to_bytes() for key, rec in records.items()})
        entry = {
            "side": side,
            "warmup": warmup,
            "block": block,
            "seconds": seconds,
            "forward_seconds": clock.seconds - forward_before,
            "errors": len(items) - len(records),
            "process_cpu_per_wall": process_cpu / seconds,
            "workers": len(after_pids),
            "worker_cpu_per_wall": worker_cpu / seconds,
            "pss_mib": {"main": pss_mib(), "workers": [pss_mib(p) for p in after_pids]},
            "load_1min": [load_start, os.getloadavg()[0]],
            "gpu_util_mean": float(np.mean(gpu.util)) if gpu.util else None,
            "foreign_vram_mib_max": max(gpu.foreign_mib, default=None),
        }
        runs.append(entry)
        print(json.dumps(entry), flush=True)

    def ceiling(block: int) -> None:
        load_start = os.getloadavg()[0]
        with GpuSampler() as gpu:
            seconds = forward_only(sides["after"], raws, clock)
        entry = {
            "block": block,
            "forward_seconds": seconds,
            "images_per_sec": len(raws) / seconds,
            "load_1min": [load_start, os.getloadavg()[0]],
            "foreign_vram_mib_max": max(gpu.foreign_mib, default=None),
        }
        ceilings.append(entry)
        print(json.dumps({"ceiling": entry}), flush=True)

    run("reference", warmup=False, block=None)
    for _ in range(args.warmup):
        run("before", warmup=True, block=None)
        run("after", warmup=True, block=None)
    ceiling(-1)
    for block in range(args.runs // 2):
        for side in ("before", "after", "after", "before"):
            run(side, warmup=False, block=block)
        ceiling(block)
    run("serial", warmup=False, block=None)
    run("reference", warmup=False, block=None)
    sides["after"]._stop_workers()

    reference = outputs[0]
    for r, out in zip(runs, outputs, strict=True):
        if "seconds" in r:
            r["records_differing_from_reference"] = sum(
                out.get(key) != ref for key, ref in reference.items()
            ) + len(set(out) - set(reference))

    n = len(items)
    timed = [r for r in runs if not r["warmup"] and "seconds" in r and r["block"] is not None]
    times = {
        s: np.array([r["seconds"] for r in timed if r["side"] == s]) for s in ("before", "after")
    }
    a, b = times["before"], times["after"]
    p_value = blocked_permutation_p(timed)
    gap = 1.0 - float(np.median(b) / np.median(a))
    verdict = (
        ("after faster" if gap > 0 else "after slower")
        if p_value < 0.05 and abs(gap) >= MIN_EFFECT
        else (
            f"difference below {MIN_EFFECT:.0%}" if p_value < 0.05 else "no measurable difference"
        )
    )
    # Each block's ceiling: the mean of the forward-only passes just before and after it.
    passes = {c["block"]: c["forward_seconds"] for c in ceilings}
    ceiling_forward = {b: (passes[b - 1] + passes[b]) / 2 for b in passes if b >= 0}
    by_block = {b: n / s for b, s in ceiling_forward.items()}
    runs_with_foreign_heavy = sum(
        (r.get("foreign_vram_mib_max") or 0) > FOREIGN_HEAVY_MIB for r in runs
    ) + sum((c.get("foreign_vram_mib_max") or 0) > FOREIGN_HEAVY_MIB for c in ceilings)
    share = {
        s: [n / r["seconds"] / by_block[r["block"]] for r in timed if r["side"] == s]
        for s in ("before", "after")
    }
    forward_inflation = {
        s: [r["forward_seconds"] / ceiling_forward[r["block"]] for r in timed if r["side"] == s]
        for s in ("before", "after")
    }
    report["runs"] = runs
    report["ceilings"] = ceilings
    report["summary"] = {
        "images_per_sec_median": {s: n / float(np.median(v)) for s, v in times.items()},
        "images_per_sec_range": {
            s: [n / float(v.max()), n / float(v.min())] for s, v in times.items()
        },
        "ceiling_images_per_sec_median": float(np.median(list(by_block.values()))),
        "ceiling_images_per_sec_range": [min(by_block.values()), max(by_block.values())],
        # Each run against the ceiling measured in its own block, under the same load.
        "share_of_block_ceiling_median": {s: float(np.median(v)) for s, v in share.items()},
        "share_of_block_ceiling_range": {s: [min(v), max(v)] for s, v in share.items()},
        # Forward-pass seconds in a run over the same batches' seconds with nothing beside them.
        "forward_inflation_median": {s: float(np.median(v)) for s, v in forward_inflation.items()},
        # Wall time outside the forward passes: GPU idle time, less any stall inside them.
        "seconds_outside_forward_median": {
            s: float(
                np.median([r["seconds"] - r["forward_seconds"] for r in timed if r["side"] == s])
            )
            for s in ("before", "after")
        },
        "median_speedup": float(np.median(a) / np.median(b)),
        "p_value": p_value,
        "verdict": verdict,
        "done": bool(
            np.median(share["after"]) >= DONE_SHARE
            and p_value < 0.05
            and gap > 0
            and mean_block_log_speedup(timed) > 0  # the statistic the p-value tests
            and runs_with_foreign_heavy == 0
            and sum(r.get("errors", 1) for r in runs) == 0
            and all(r.get("records_differing_from_reference", 1) == 0 for r in runs)
        ),
        "worker_cpu_per_wall_median": {
            s: float(np.median([r["worker_cpu_per_wall"] for r in timed if r["side"] == s]))
            for s in ("before", "after")
        },
        # PSS sampled after each call, the largest per side (not a peak within a call).
        "pss_mib_after_call_max": {
            s: {
                "main": max(r["pss_mib"]["main"] for r in timed if r["side"] == s),
                "workers_total": max(sum(r["pss_mib"]["workers"]) for r in timed if r["side"] == s),
            }
            for s in ("before", "after")
        },
        "first_after_call_seconds": next(r["seconds"] for r in runs if r["side"] == "after"),
        "gpu_util_mean": {
            s: mean_or_none([r["gpu_util_mean"] for r in timed if r["side"] == s])
            for s in ("before", "after")
        },
        "errors": sum(r.get("errors", 1) for r in runs),
        "records_differing_from_reference": {
            s: sum(
                r["records_differing_from_reference"]
                for r in runs
                if r["side"] == s and "seconds" in r
            )
            for s in sides
        },
        "process_cpu_per_wall_median": {
            s: float(np.median([r["process_cpu_per_wall"] for r in timed if r["side"] == s]))
            for s in ("before", "after")
        },
        "runs_with_foreign_heavy_gpu_use": runs_with_foreign_heavy,
        "load_1min_range": [
            min(min(r["load_1min"]) for r in timed),
            max(max(r["load_1min"]) for r in timed),
        ],
    }
    report["load_average_end"] = os.getloadavg()
    report["peak_vram_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    print(json.dumps(report["summary"], indent=1), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
