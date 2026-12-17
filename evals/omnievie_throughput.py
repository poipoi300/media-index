"""OmniEVIE-4B indexing throughput: official ``batch_size=1`` vs bucketed / right-padded batches.

Protocol (``benchmark-checklist``): the same preloaded inputs go through
``OmniEVIE4BBackend`` with ``max_batch_size=1`` (the official per-item forward) and
``max_batch_size=8`` (same-geometry image buckets, length-sorted right-padded text). Each
timed run is the full indexing call (forward + ST-HAC pooling + int8 packing) between
``torch.cuda.synchronize()`` calls; image decode is outside the timed region. Two warm-up runs
per side are discarded, then ``--runs`` timed runs per side in ABBA order. A side is called
faster when a two-sided Mann-Whitney U permutation test rejects at 0.05 and the median gap is
at least 10%. Outputs of both sides are compared every run (error count + max mean-vector
difference), so a fast no-op cannot pass.

    python evals/omnievie_throughput.py --dataset .../public-bakeoff-v1/dataset.json \\
        --out evals/results/omnievie_throughput_v1
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parent / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

MIN_EFFECT = 0.10
WORKLOADS = {"page": 32, "image": 64, "text": 64}


class GpuUtil:
    """Mean GPU utilization sampled by nvidia-smi while a side runs (limiter evidence)."""

    def __init__(self) -> None:
        self.samples: list[int] = []
        self._stop = threading.Event()

    def _run(self) -> None:
        while not self._stop.wait(0.2):
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip()
            if out:
                self.samples.append(int(out.splitlines()[0]))

    def __enter__(self) -> GpuUtil:
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._t.join()


def workload_items(
    dataset: dict[str, Any], *, counts: Mapping[str, int] = WORKLOADS
) -> dict[str, list[dict[str, Any]]]:
    from PIL import Image

    sizes: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for item in dataset["items"]:
        if item["kind"] == "page":
            with Image.open(item["path"]) as img:
                sizes.setdefault(img.size, []).append(item)
    # Uniform-geometry document pages: the most common page size in the corpus.
    return {
        "page": max(sizes.values(), key=len)[: counts["page"]],
        "image": [item for item in dataset["items"] if item["kind"] == "image"][: counts["image"]],
        "text": [item for item in dataset["items"] if item["kind"] == "text"][: counts["text"]],
    }


def load_workloads(dataset: dict[str, Any]) -> dict[str, list[Any]]:
    from PIL import Image

    return {
        kind: [
            item["text"] if kind == "text" else Image.open(item["path"]).convert("RGB")
            for item in items
        ]
        for kind, items in workload_items(dataset).items()
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--peak-vram-mib", type=int, default=None)
    parser.add_argument("--gdn-kernel", choices=("torch", "fla"), default="torch")
    args = parser.parse_args(argv)
    if args.gdn_kernel == "torch":
        sys.modules["fla"] = None  # type: ignore[assignment]

    import scipy.stats as st  # type: ignore[import-untyped]
    import torch  # type: ignore[import-not-found]

    from media_index.omnievie_backend import OmniEVIE4BBackend

    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    work = load_workloads(dataset)
    base = OmniEVIE4BBackend(max_batch_size=1)
    model = base._ensure_loaded("gpu")
    bucketed_kwargs: dict[str, Any] = {"max_batch_size": 8}
    if args.peak_vram_mib is not None:
        bucketed_kwargs["peak_vram_mib"] = args.peak_vram_mib
    sides = {"bs1": base, "bucketed8": OmniEVIE4BBackend(**bucketed_kwargs)}
    sides["bucketed8"]._model = model
    sides["bucketed8"]._gate = base._gate
    sides["bucketed8"]._device_loaded = "gpu"

    def call(backend: OmniEVIE4BBackend, kind: str) -> list[Any]:
        if kind == "text":
            return backend.encode_texts_multi_vector(work["text"])
        return backend.encode_images_multi_vector(work[kind])

    report: dict[str, Any] = {
        "runs_per_side": args.runs,
        "warmup_per_side": args.warmup,
        "min_effect": MIN_EFFECT,
        "gdn_kernel": args.gdn_kernel,
        "peak_vram_mib_config": sides["bucketed8"].peak_vram_mib,
        "effective_batch_limits": {
            kind: {
                side: (
                    sides[side]._image_batch_limit(*work[kind][0].size)
                    if kind in ("page", "image") and work[kind]
                    else None
                )
                for side in sides
            }
            for kind in ("page", "image")
        },
        "load_average_start": os.getloadavg(),
        "nproc": os.cpu_count(),
        "workloads": {k: len(v) for k, v in work.items()},
        "kinds": {},
    }
    if work["page"]:
        report["page_size"] = list(work["page"][0].size)
    for kind in WORKLOADS:
        times: dict[str, list[float]] = {s: [] for s in sides}
        cpu: dict[str, list[float]] = {s: [] for s in sides}
        util: dict[str, list[int]] = {s: [] for s in sides}
        diffs: list[float] = []
        errors = 0
        order = ["bs1", "bucketed8"] * args.warmup
        abba = ["bs1", "bucketed8", "bucketed8", "bs1"]
        order += [abba[i % 4] for i in range(2 * args.runs)]
        last: dict[str, Any] = {}
        for i, side in enumerate(order):
            timed = i >= 2 * args.warmup
            torch.cuda.synchronize()
            c0, t0 = time.process_time(), time.perf_counter()
            with GpuUtil() as gu:
                try:
                    recs = call(sides[side], kind)
                except Exception:  # counted; the run is excluded from the timings
                    errors += 1
                    continue
                torch.cuda.synchronize()
            dt, dc = time.perf_counter() - t0, time.process_time() - c0
            if len(recs) != len(work[kind]):
                errors += 1
                continue
            last[side] = np.stack([r.mean_f32 for r in recs])
            if len(last) == 2:
                diffs.append(float(np.abs(last["bs1"] - last["bucketed8"]).max()))
            if timed:
                times[side].append(dt)
                cpu[side].append(dc / dt)
                util[side] += gu.samples
        a, b = np.array(times["bs1"]), np.array(times["bucketed8"])
        test = st.mannwhitneyu(a, b, method=st.PermutationMethod())
        gap = 1.0 - np.median(b) / np.median(a)
        verdict = (
            ("bucketed faster" if gap > 0 else "bucketed slower")
            if test.pvalue < 0.05 and abs(gap) >= MIN_EFFECT
            else ("difference below 10%" if test.pvalue < 0.05 else "no measurable difference")
        )
        n = len(work[kind])
        report["kinds"][kind] = {
            "items": n,
            "seconds": {s: v for s, v in times.items()},
            "items_per_sec_median": {s: n / float(np.median(v)) for s, v in times.items()},
            "range_items_per_sec": {s: [n / max(v), n / min(v)] for s, v in times.items()},
            "median_speedup": float(np.median(a) / np.median(b)),
            "p_value": float(test.pvalue),
            "verdict": verdict,
            "process_cpu_per_wall": {s: float(np.median(v)) for s, v in cpu.items()},
            "gpu_util_mean": {s: float(np.mean(v)) if v else None for s, v in util.items()},
            "errors": errors,
            "max_mean_vector_diff": max(diffs) if diffs else None,
        }
        r = report["kinds"][kind]
        print(
            f"{kind}: {r['items_per_sec_median']} speedup {r['median_speedup']:.2f}x "
            f"p={r['p_value']:.4f} {verdict}; gpu util {r['gpu_util_mean']}, "
            f"cpu/wall {r['process_cpu_per_wall']}, max diff {r['max_mean_vector_diff']}",
            flush=True,
        )
    report["load_average_end"] = os.getloadavg()
    report["peak_vram_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
