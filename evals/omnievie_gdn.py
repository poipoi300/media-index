"""Compare local Gated DeltaNet kernels on matched OmniEVIE indexing workloads.

Run one ABBA block at a time in the isolated GPU environment under the host
GPU lock. Use a new run directory for each environment, snapshot, or workload.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import io
import itertools
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_REPO), str(_REPO / "src")]

from evals.gdn_kernels import (  # noqa: E402
    GDN_PRECISION_ENV,
    GdnKernel,
    check_gdn_launches,
    select_gdn_kernel,
    verify_gdn_launches,
)
from evals.omnievie_page_vram import (  # noqa: E402
    GpuMonitor,
    _write_json,
    is_competing_compute_process,
)
from evals.omnievie_throughput import workload_items  # noqa: E402

COUNTS = {"page": 8, "image": 16, "text": 16}
SEED = 20261216
BLOCKS = 8
WARMUPS = 2
PEAK_VRAM_MIB = 16384
MIN_COSINE = 0.999
SAMPLE_INTERVAL_S = 0.2


def orders() -> list[tuple[GdnKernel, ...]]:
    schedules: list[tuple[GdnKernel, ...]] = [("torch", "fla", "fla", "torch")] * (BLOCKS // 2)
    schedules += [("fla", "torch", "torch", "fla")] * (BLOCKS // 2)
    random.Random(SEED).shuffle(schedules)
    return schedules


def paired_ratio(log_rate_gaps: list[float], first_fla: set[int]) -> dict[str, float]:
    """Use the exact randomization distribution of balanced ABBA/BAAB assignments."""
    observed = statistics.mean(log_rate_gaps)
    outer_minus_inner = [gap if i in first_fla else -gap for i, gap in enumerate(log_rate_gaps)]
    alternatives = [
        statistics.mean(gap if i in outer_fla else -gap for i, gap in enumerate(outer_minus_inner))
        for outer_fla in itertools.combinations(range(len(log_rate_gaps)), len(first_fla))
    ]
    at_least_as_extreme = sum(abs(gap) >= abs(observed) - 1e-12 for gap in alternatives)
    return {
        "throughput_ratio": math.exp(observed),
        "p_value": at_least_as_extreme / len(alternatives),
        "min_block_ratio": math.exp(min(log_rate_gaps)),
        "max_block_ratio": math.exp(max(log_rate_gaps)),
    }


def _vectors(records: list[Any], *, kind: str) -> np.ndarray:
    if len(records) != COUNTS[kind]:
        raise RuntimeError(f"Expected {COUNTS[kind]} {kind} records, received {len(records)}")
    means = np.stack([record.mean_f32 for record in records])
    if (
        means.shape != (len(records), 64)
        or not np.all(np.isfinite(means))
        or not np.allclose(np.linalg.norm(means, axis=1), 1, atol=1e-4)
        or np.allclose(means, means[0])
    ):
        raise RuntimeError(f"Invalid or degenerate {kind} embeddings")
    return means


def load_trial_inputs(dataset: dict[str, Any]) -> tuple[dict[str, list[Any]], dict[str, list[str]]]:
    from PIL import Image

    work: dict[str, list[Any]] = {}
    fingerprints: dict[str, list[str]] = {}
    for kind, items in workload_items(dataset, counts=COUNTS).items():
        if len(items) != COUNTS[kind]:
            raise ValueError(f"Expected {COUNTS[kind]} public {kind} inputs, found {len(items)}")
        work[kind], fingerprints[kind] = [], []
        for item in items:
            data = item["text"].encode() if kind == "text" else Path(item["path"]).read_bytes()
            fingerprints[kind].append(f"{item['item_id']} {hashlib.sha256(data).hexdigest()}")
            if kind == "text":
                work[kind].append(item["text"])
            else:
                with Image.open(io.BytesIO(data)) as image:
                    work[kind].append(image.convert("RGB"))
    return work, fingerprints


def snapshot_digest(snapshot: Path) -> str:
    if not (snapshot / "model.safetensors").is_file():
        raise ValueError("Pass the local OmniEVIE safetensors snapshot directory")
    files = {}
    for path in sorted(snapshot.rglob("*")):
        if path.is_file():
            with path.open("rb") as source:
                files[str(path.relative_to(snapshot))] = hashlib.file_digest(
                    source, "sha256"
                ).hexdigest()
    return hashlib.sha256(json.dumps(files).encode()).hexdigest()


def verify_forward_shapes(
    kind: str, shapes: list[tuple[int, int]] | list[list[int]], expected_rows: int
) -> None:
    rows = sum(batch_size for batch_size, _ in shapes)
    if rows != expected_rows:
        raise RuntimeError(f"Expected {expected_rows} rows for {kind}, got {rows} in {shapes}")


def run_leg(dataset: Path, snapshot: Path, mode: GdnKernel) -> dict[str, Any]:
    import torch  # type: ignore[import-not-found]

    from media_index.omnievie_backend import TEXT_WINDOW_CHUNKS, OmniEVIE4BBackend

    model_sha256 = snapshot_digest(snapshot)
    inputs = dataset.read_bytes()
    work, fingerprints = load_trial_inputs(json.loads(inputs))
    with GpuMonitor(interval_s=SAMPLE_INTERVAL_S) as baseline:
        pass
    if baseline.min_gpu_free_mib is None or baseline.min_gpu_free_mib < 20480:
        raise RuntimeError(f"Need at least 20 GiB free VRAM: {baseline.summary()}")
    desktop = {pid for pid, mib in baseline.foreign_compute_max_mib.items() if mib < 512}
    if set(baseline.foreign_compute_max_mib) - desktop:
        raise RuntimeError(f"Competing GPU compute before the trial: {baseline.summary()}")

    precision = {
        name: os.environ.setdefault(name, value) for name, value in GDN_PRECISION_ENV.items()
    }
    select_gdn_kernel(mode)
    from omnievie import media  # type: ignore[import-not-found]

    if torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("This comparison requires an SM 12.0 GPU")
    backend = OmniEVIE4BBackend(
        model_id=str(snapshot), max_batch_size=8, peak_vram_mib=PEAK_VRAM_MIB
    )
    model = backend._ensure_loaded("gpu")
    forward = model._run
    batches: list[tuple[int, int]] = []

    def track_batch(batch: Any) -> Any:
        rows, tokens = batch["input_ids"].shape
        batches.append((int(rows), int(tokens)))
        return forward(batch)

    model._run = track_batch

    def encode(kind: str, values: list[Any]) -> list[Any]:
        if kind == "text":
            return backend.encode_texts_multi_vector(values)
        return backend.encode_images_multi_vector(values)

    try:
        dispatch = {}
        report: dict[str, Any] = {}
        for kind, values in work.items():
            expected_rows = len(values)
            if kind == "text":
                expected_rows = sum(
                    math.ceil(len(media.chunk_text(text, model.tokenizer)) / TEXT_WINDOW_CHUNKS)
                    for text in values
                )
            for _ in range(WARMUPS - 1):
                _vectors(encode(kind, values), kind=kind)
            batches.clear()
            probe, dispatch[kind] = verify_gdn_launches(mode, partial(encode, kind, values))
            _vectors(probe, kind=kind)
            verify_forward_shapes(kind, batches, expected_rows)
            expected_batches = batches.copy()
            batches.clear()
            torch.cuda.synchronize()
            resident = torch.cuda.memory_reserved() / 2**20
            torch.cuda.reset_peak_memory_stats()
            with GpuMonitor(interval_s=SAMPLE_INTERVAL_S) as monitor:
                cpu_start, wall_start = time.process_time(), time.perf_counter()
                records = encode(kind, values)
                torch.cuda.synchronize()
                seconds = time.perf_counter() - wall_start
                cpu_seconds = time.process_time() - cpu_start
            telemetry = monitor.summary()
            competing = any(
                is_competing_compute_process(pid, peak, baseline_small_pids=desktop)
                for pid, peak in monitor.foreign_compute_max_mib.items()
            )
            report[kind] = {
                "items": len(records),
                "seconds": seconds,
                "cpu_seconds": cpu_seconds,
                "batches": batches.copy(),
                "expected_forward_rows": expected_rows,
                "pre_run_reserved_mib": resident,
                "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                "telemetry": telemetry,
                "contaminated": competing or monitor.free_floor_breached,
                "vectors": _vectors(records, kind=kind).tolist(),
            }
            if batches != expected_batches:
                raise RuntimeError(f"Timed {kind} forwards did not match the warmup")
            if monitor.peak_process_mib is None:
                raise RuntimeError(f"Missing forward or VRAM telemetry for {kind}")
    finally:
        model._run = forward
        backend.unload_gpu()
    return {
        "kernel": mode,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "precision": precision,
        "packages": {
            name: md.version(name)
            for name in (
                "transformers",
                "triton",
                "flash-linear-attention",
                "causal-conv1d",
                "flash-attn",
                "omnievie",
            )
        },
        "snapshot": snapshot.name,
        "snapshot_sha256": model_sha256,
        "dataset_sha256": hashlib.sha256(inputs).hexdigest(),
        "workload_fingerprints": fingerprints,
        "dispatch": dispatch,
        "baseline": baseline.summary(),
        "cpu_load": os.getloadavg(),
        "workloads": report,
    }


def run_block(block: int, dataset: Path, snapshot: Path, run_dir: Path) -> None:
    out = run_dir / f"block-{block:02d}"
    out.mkdir(parents=True, exist_ok=False)
    for leg, mode in enumerate(orders()[block]):
        result = out / f"leg-{leg}-{mode}.json"
        with result.with_suffix(".log").open("w", encoding="utf-8") as log:
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--dataset",
                str(dataset),
                "--snapshot",
                str(snapshot),
                "--kernel",
                mode,
                "--result",
                str(result),
            ]
            try:
                subprocess.run(
                    command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300
                )
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                _write_json(result, {"kernel": mode, "error": str(exc)})
                raise RuntimeError(f"Block {block} leg {leg} failed, see {log.name}") from exc


def summarize(run_dir: Path) -> dict[str, Any]:
    blocks = []
    for index, order in enumerate(orders()):
        paths = [
            run_dir / f"block-{index:02d}" / f"leg-{i}-{mode}.json" for i, mode in enumerate(order)
        ]
        if not all(path.is_file() for path in paths):
            continue
        rows = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
        if any("error" in row for row in rows):
            continue
        if tuple(row["kernel"] for row in rows) != order:
            raise ValueError(f"Kernel order mismatch in block {index}")
        if any(work["contaminated"] for row in rows for work in row["workloads"].values()):
            continue
        blocks.append(rows)
    if len(blocks) != BLOCKS:
        return {"clean_blocks": len(blocks), "planned_blocks": BLOCKS, "verdict": "inconclusive"}

    first = blocks[0][0]
    environment_keys = (
        "snapshot",
        "snapshot_sha256",
        "dataset_sha256",
        "workload_fingerprints",
        "torch",
        "cuda",
        "gpu",
        "packages",
        "precision",
    )
    manifest = {key: first[key] for key in environment_keys}
    if any(
        {key: row[key] for key in environment_keys} != manifest for block in blocks for row in block
    ):
        raise ValueError("The trial inputs or environment changed across arms")
    first_fla = {i for i, block in enumerate(blocks) if block[0]["kernel"] == "fla"}
    result: dict[str, Any] = {}
    for kind, count in COUNTS.items():
        arms: dict[str, list[dict[str, Any]]] = {"fla": [], "torch": []}
        log_rate_gaps = []
        for block in blocks:
            rates: dict[str, list[float]] = {"fla": [], "torch": []}
            for row in block:
                trial = row["workloads"][kind]
                check_gdn_launches(row["kernel"], row["dispatch"].get(kind, []))
                verify_forward_shapes(kind, trial["batches"], trial["expected_forward_rows"])
                if (
                    trial["items"] != count
                    or trial["expected_forward_rows"] < count
                    or (kind != "text" and trial["expected_forward_rows"] != count)
                    or trial["batches"] != first["workloads"][kind]["batches"]
                ):
                    raise ValueError(f"Unmatched work for {kind}")
                arms[row["kernel"]].append(trial)
                rates[row["kernel"]].append(math.log(count / trial["seconds"]))
            log_rate_gaps.append(statistics.mean(rates["fla"]) - statistics.mean(rates["torch"]))

        vectors = []
        for trial in (*arms["fla"], *arms["torch"]):
            means = np.asarray(trial["vectors"], dtype=np.float64)
            vectors.append(means / np.linalg.norm(means, axis=1, keepdims=True))
        cosine_min = min(
            float(np.sum(a * b, axis=1).min()) for a, b in itertools.combinations(vectors, 2)
        )
        result[kind] = {
            **paired_ratio(log_rate_gaps, first_fla),
            "min_mean_vector_cosine": cosine_min,
            "cosine_gate_passed": cosine_min >= MIN_COSINE,
            "arms": {
                arm: {
                    "items_per_s_median": statistics.median(count / t["seconds"] for t in trials),
                    "items_per_s_range": [
                        count / max(t["seconds"] for t in trials),
                        count / min(t["seconds"] for t in trials),
                    ],
                    "allocated_mib_max": max(t["peak_allocated_mib"] for t in trials),
                    "reserved_mib_max": max(t["peak_reserved_mib"] for t in trials),
                    "process_mib_max": max(t["telemetry"]["peak_process_vram_mib"] for t in trials),
                }
                for arm, trials in arms.items()
            },
        }
    return {"clean_blocks": len(blocks), "manifest": manifest, "workloads": result}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--snapshot", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--block", type=int, choices=range(BLOCKS))
    mode.add_argument("--kernel", choices=("torch", "fla"))
    mode.add_argument("--summarize", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--result", type=Path)
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "NO"
    if args.summarize is not None:
        print(json.dumps(summarize(args.summarize), indent=2))
        return
    if args.dataset is None or args.snapshot is None:
        parser.error("--dataset and --snapshot are required for GPU trials")
    if args.block is not None and args.run_dir is not None:
        run_block(args.block, args.dataset.resolve(), args.snapshot.resolve(), args.run_dir)
    elif args.kernel is not None and args.result is not None:
        if args.result.exists():
            parser.error("choose a new leg result path")
        _write_json(args.result, run_leg(args.dataset, args.snapshot.resolve(), args.kernel))
    else:
        parser.error("--block requires --run-dir, and --kernel requires --result")


if __name__ == "__main__":
    main()
