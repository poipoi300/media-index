"""OmniEVIE-4B image indexing throughput with ST-HAC Ward pooling overlapped (media-index#65).

Protocol (``benchmark-checklist``): the call the indexer's GPU consumer makes for a window of
images, ``encode_image_bytes_with_records`` on raw file bytes (decode + preprocessing + GPU
forward + Ward pooling + int8 packing), timed between ``torch.cuda.synchronize()`` calls.
File reads happen before the timed region, as the indexer's DataLoader does them ahead.

Sides share one loaded model: ``serial`` (``pool_workers=0``: decode and pooling on the
calling thread: the pre-#65 serial path) and ``pipelined`` (``pool_workers=N``: decode on worker
threads, then each batch's Ward pooling on them while the next batch runs on the GPU). Two
warm-up runs per side are discarded, then ``--runs`` timed runs per side in ABBA order. A side
is called faster when a two-sided Mann-Whitney U permutation test rejects at 0.05 and the
median gap is at least 10%. Every run's records are compared byte for byte with the first
serial run, and errors are counted, so a fast no-op cannot pass.

A separate instrumented pass after the timed runs splits one serial run into decode,
preprocessing, forward and Ward seconds: the forward-only rate is the GPU-bound ceiling.

Load evidence: the 1-minute load average around every run, plus GPU utilization and the VRAM
held by other processes, sampled every 0.5 s during it.

    python evals/omnievie_ward_overlap.py --image-dir /path/to/photos --count 24 --seed 65 \\
        --out evals/results/omnievie_ward_overlap_v1

``--dataset`` takes a ``dataset.json`` (its ``image`` items) instead of ``--image-dir``. Only
counts, pixel sizes and a hash of the selection are recorded, never file names.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parent / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from omnievie_throughput import MIN_EFFECT  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
FOREIGN_HEAVY_MIB = 4096


class GpuSampler:
    """GPU utilization and VRAM held by other processes, sampled while a run is timed."""

    def __init__(self) -> None:
        self.util: list[int] = []
        self.foreign_mib: list[int] = []
        self._stop = threading.Event()

    def _sample(self) -> None:
        util = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        if util.isdigit():
            self.util.append(int(util.splitlines()[0]))
        apps = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout
        foreign = 0
        for line in apps.splitlines():
            pid, _, mib = line.partition(",")
            if pid.strip().isdigit() and int(pid) != os.getpid() and mib.strip().isdigit():
                foreign += int(mib)
        self.foreign_mib.append(foreign)

    def _run(self) -> None:
        while not self._stop.wait(0.5):
            self._sample()

    def __enter__(self) -> GpuSampler:
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._t.join()


def select_images(args: argparse.Namespace) -> list[Path]:
    if args.dataset is not None:
        dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
        pool = sorted(Path(i["path"]) for i in dataset["items"] if i["kind"] == "image")
    else:
        pool = sorted(
            p
            for p in args.image_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        )
    if len(pool) < args.count:
        raise SystemExit(f"only {len(pool)} images to choose from, need {args.count}")
    return random.Random(args.seed).sample(pool, args.count)


def mean_or_none(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return float(np.mean(present)) if present else None


def manifest() -> dict[str, Any]:
    """Versions the result depends on: Ward's GIL release comes from scipy and scikit-learn."""
    import importlib.metadata as md

    import torch  # type: ignore[import-not-found]

    head = subprocess.run(
        ["git", "-C", str(_HERE), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    # Uncommitted edits to tracked files: then git_head alone does not name the code that ran.
    dirty = subprocess.run(
        ["git", "-C", str(_HERE), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return {
        "git_head": head,
        "git_dirty": bool(dirty),
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        **{pkg: md.version(pkg) for pkg in ("scipy", "scikit-learn", "omnievie", "transformers")},
    }


def stage_profile(backend: Any, raws: list[bytes]) -> dict[str, Any]:
    """Seconds per stage of one serial pass, one image per forward. Instrumented, so it is
    limiter evidence, not a timing. The timed runs batch same-size images (``distinct sizes``
    below); with many repeats the forward-only rate understates the batched ceiling."""
    import torch  # type: ignore[import-not-found]
    from omnievie import pooling  # type: ignore[import-not-found]

    from media_index.multivector import record_from_unit_vectors
    from media_index.transformers_backend import decode_upright_rgb

    model = backend._ensure_loaded("gpu")
    stages = dict.fromkeys(("decode", "preprocess", "forward", "ward"), 0.0)
    t = time.perf_counter()
    images = [decode_upright_rgb(raw) for raw in raws]
    stages["decode"] = time.perf_counter() - t
    tokens = []
    for img in images:
        t = time.perf_counter()
        enc = model.processor.document_images([img])
        stages["preprocess"] += time.perf_counter() - t
        torch.cuda.synchronize()
        t = time.perf_counter()
        emb = model._run(enc)
        torch.cuda.synchronize()
        stages["forward"] += time.perf_counter() - t
        keep = enc["attention_mask"][0].bool()
        ids = enc["input_ids"][0][keep]
        grid = [int(v) for v in enc["image_grid_thw"][0].tolist()]
        tokens.append((emb[0][keep][ids == model.processor.image_token_id].contiguous(), grid))
    t = time.perf_counter()
    for tok, grid in tokens:
        record_from_unit_vectors(pooling.image(tok, grid).numpy())
    stages["ward"] = time.perf_counter() - t
    n = len(raws)
    return {
        "seconds_per_image": {k: v / n for k, v in stages.items()},
        "serial_images_per_sec": n / sum(stages.values()),
        "forward_only_images_per_sec": n / stages["forward"],
        "visual_tokens": sorted(int(tok.shape[0]) for tok, _ in tokens),
        "pixel_sizes": sorted(list(img.size) for img in images),
        "distinct_pixel_sizes": len({img.size for img in images}),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image-dir", type=Path)
    source.add_argument("--dataset", type=Path)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--seed", type=int, default=65)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--pool-workers", type=int, default=4)
    parser.add_argument("--gdn-kernel", choices=("torch", "fla"), default="torch")
    args = parser.parse_args(argv)
    if args.gdn_kernel == "torch":
        sys.modules["fla"] = None  # type: ignore[assignment]

    import scipy.stats as st  # type: ignore[import-untyped]
    import torch

    from media_index.omnievie_backend import OmniEVIE4BBackend

    paths = select_images(args)
    raws = [p.read_bytes() for p in paths]
    selection = "\n".join(sorted(hashlib.sha256(raw).hexdigest() for raw in raws))
    sides = {
        "serial": OmniEVIE4BBackend(pool_workers=0, local_files_only=True),
        "pipelined": OmniEVIE4BBackend(pool_workers=args.pool_workers, local_files_only=True),
    }
    model = sides["serial"]._ensure_loaded("gpu")
    pipe = sides["pipelined"]
    pipe._model, pipe._gate, pipe._device_loaded = model, sides["serial"]._gate, "gpu"

    report: dict[str, Any] = {
        "issue": "media-index#65",
        "images": len(raws),
        "selection_seed": args.seed,
        # SHA-256 of the sorted per-file SHA-256s: the same bytes, wherever they live.
        "selection_sha256": hashlib.sha256(selection.encode()).hexdigest(),
        "megabytes_read": round(sum(map(len, raws)) / 2**20, 1),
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
    runs: list[dict[str, Any]] = []
    outputs: list[dict[str, bytes]] = []  # records of each completed run, by key
    order = ["serial", "pipelined"] * args.warmup
    abba = ["serial", "pipelined", "pipelined", "serial"]
    order += [abba[i % 4] for i in range(2 * args.runs)]
    items = [(str(i), raw) for i, raw in enumerate(raws)]
    for i, side in enumerate(order):
        load_before = os.getloadavg()[0]
        torch.cuda.synchronize()
        c0, t0 = time.process_time(), time.perf_counter()
        with GpuSampler() as gpu:
            try:
                records, _ = sides[side].encode_image_bytes_with_records(items)
            except Exception as exc:  # counted; the run is excluded from the timings
                runs.append({"side": side, "warmup": i < 2 * args.warmup, "error": repr(exc)})
                outputs.append({})
                continue
            torch.cuda.synchronize()
            seconds = time.perf_counter() - t0  # before the sampler thread is joined
            cpu_seconds = time.process_time() - c0
        got = {key: rec.to_bytes() for key, rec in records.items()}
        outputs.append(got)
        run = {
            "side": side,
            "warmup": i < 2 * args.warmup,
            "seconds": seconds,
            "errors": len(items) - len(got),
            "process_cpu_per_wall": cpu_seconds / seconds,
            "load_1min": [load_before, os.getloadavg()[0]],
            "gpu_util_mean": float(np.mean(gpu.util)) if gpu.util else None,
            "foreign_vram_mib_max": max(gpu.foreign_mib, default=None),
        }
        runs.append(run)
        print(json.dumps(run), flush=True)

    # Warm, after the timed runs: the forward-only rate is the GPU-bound ceiling.
    report["stage_profile"] = stage_profile(sides["serial"], raws)
    print(json.dumps(report["stage_profile"]["seconds_per_image"]), flush=True)

    # Every run against the first serial run that completed, record by record.
    reference = next(
        (out for r, out in zip(runs, outputs, strict=True) if r["side"] == "serial" and out), {}
    )
    for r, out in zip(runs, outputs, strict=True):
        if "seconds" in r:
            r["records_differing_from_serial"] = sum(
                out.get(key) != ref for key, ref in reference.items()
            )

    timed = [r for r in runs if not r["warmup"] and "seconds" in r]
    times = {s: np.array([r["seconds"] for r in timed if r["side"] == s]) for s in sides}
    a, b = times["serial"], times["pipelined"]
    test = st.mannwhitneyu(a, b, method=st.PermutationMethod())
    gap = 1.0 - float(np.median(b) / np.median(a))
    verdict = (
        ("pipelined faster" if gap > 0 else "pipelined slower")
        if test.pvalue < 0.05 and abs(gap) >= MIN_EFFECT
        else (
            f"difference below {MIN_EFFECT:.0%}"
            if test.pvalue < 0.05
            else "no measurable difference"
        )
    )
    n = len(items)
    ceiling = report["stage_profile"]["forward_only_images_per_sec"]
    report["runs"] = runs
    report["summary"] = {
        "images_per_sec_median": {s: n / float(np.median(v)) for s, v in times.items()},
        "images_per_sec_range": {
            s: [n / float(v.max()), n / float(v.min())] for s, v in times.items()
        },
        "share_of_forward_only_ceiling": {
            s: n / float(np.median(v)) / ceiling for s, v in times.items()
        },
        "median_speedup": float(np.median(a) / np.median(b)),
        "p_value": float(test.pvalue),
        "verdict": verdict,
        "gpu_util_mean": {
            s: mean_or_none([r["gpu_util_mean"] for r in timed if r["side"] == s]) for s in sides
        },
        "errors": sum(r.get("errors", 1) for r in runs),
        # Serial against serial bounds the forward pass's own run-to-run noise.
        "records_differing_from_first_serial_run": {
            s: sum(
                r["records_differing_from_serial"]
                for r in runs
                if r["side"] == s and "seconds" in r
            )
            for s in sides
        },
        "process_cpu_per_wall_median": {
            s: float(np.median([r["process_cpu_per_wall"] for r in timed if r["side"] == s]))
            for s in sides
        },
        "runs_with_foreign_heavy_gpu_use": sum(
            (r.get("foreign_vram_mib_max") or 0) > FOREIGN_HEAVY_MIB for r in runs
        ),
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
