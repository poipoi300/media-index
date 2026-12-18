"""OmniEVIE-4B video segments with preprocessing and pooling beside the GPU (media-index#84).

Protocol (``benchmark-checklist``), the #77/#83 one with these sides on one loaded model:

- ``before``: the backend module as it was at ``--before-ref``, loaded from git under its own
  module name, called as the indexer called it there: ``encode_video_multi_vector([segment])``
  once per segment. Each segment's preprocessing, forward pass and Ward pooling run one after
  another on the calling thread.
- ``after``: this tree's backend with ``pool_workers=N``, called as this tree's indexer calls
  it: ``encode_video_segment_records`` on up to ``_VIDEO_SEGMENTS_PER_CALL`` segments at a time.
  One thread preprocesses the next segment during each forward pass, and ``N`` threads pool.
- ``serial``: this tree's ``pool_workers=0``, run once at each end. Every run's records are
  compared with the first ``before`` run, byte for byte.

Segments come from the indexer's own extractor (``extract_video_segments``: 4 frames per 60 s
at the file's resolution). A run times every video, each between ``torch.cuda.synchronize()``
calls; frames are decoded before. Two warm-ups per side are discarded, then ``--blocks`` ABBA
blocks (``before, after, after, before``). A forward-only pass runs before the first block and
after each one: this tree's forward passes over every segment, back to back, with the inputs
preprocessed beforehand, the GPU-bound ceiling at that load. Every run also sums the wall time
inside the model's forward passes, so ``after``'s forward inflation (the GIL work beside
them) shows against ``before``'s in the same block.

The decision rule is preregistered in ``evals/results/omnievie_video_overlap_v1.md``. A side
is faster when an exact (or, past ``EXACT_LABELINGS``, Monte Carlo) permutation test of the
side labels within each block rejects at 0.05 on the mean per-block log gap of a run's total
seconds, and the median gap is at least ``MIN_EFFECT``.

    python evals/omnievie_video_overlap.py --video-dir /path/to/momentbench/videos \\
        --out evals/results/omnievie_video_overlap_v1

The videos are public MomentBench files, checked by SHA-256 before use.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
for _p in (str(_HERE), str(_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from omnievie_preprocess_overlap import (  # noqa: E402
    SHARED,
    ForwardClock,
    blocked_permutation_p,
    load_before,
    mean_block_log_speedup,
)
from omnievie_throughput import MIN_EFFECT  # noqa: E402
from omnievie_ward_overlap import FOREIGN_HEAVY_MIB, GpuSampler, manifest  # noqa: E402

# MomentBench (Hugging Face mirror at 36b851acba1a287eb757cf87dad221d3aa684a62, ``videos/``):
# Cosmos Laundromat (Blender Foundation, CC BY) and Elephants Dream (CC BY 2.5), NASA videos
# (public domain). Picked for their resolutions: from 572 to 3,000 video tokens per segment.
VIDEOS = {
    "cosmos-laundromat.mp4": "ed4f43b895920072f8e995520d85f8470708a2909258ab5b6d102e7a3f5fca0f",
    "nasa-how-perseverance-drives.mp4": (
        "d8b3e0553b1606fdb304fcb93749cf20712627daf83e75ca215ba45eb734ea21"
    ),
    "nasa-how-to-recover-a-spacecraft.mp4": (
        "b4b43f5c48ecef9694f64036e35063b7521a061b92ba53aa4883ca80ac8ed39b"
    ),
    "nasa-artemis-ii-mission-recap.mp4": (
        "7aa1e2380756db5458bf248edfc380e9db4829febf434508d36de38d00fd58d8"
    ),
    "nasa-minute-2026-02-20.mp4": (
        "8d035866757d14d436ee2d581d6e6a6c2a14b50f857b7a353e33583643113dbb"
    ),
    "elephants-dream.mov": "6fc295e0e92835316ec95929ccfc664b05ed2434f673e6f5e684f98f7558a547",
}
# The old backend imports only ``QueryTarget`` and ``check_rtx5090_runtime`` from
# multimodal_backends, which #84 leaves as they were; it adds a function there.
SHARED_UNCHANGED = tuple(p for p in SHARED if not p.endswith("multimodal_backends.py"))
FORWARD_INFLATION_LIMIT = 1.05  # preregistered: above it, pool in worker processes (#83)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_videos(video_dir: Path) -> dict[str, list[list[Any]]]:
    """Each video's segment frames, as the indexer extracts them, after a hash check."""
    from media_index.audio import extract_video_segments

    videos: dict[str, list[list[Any]]] = {}
    for name, expected in VIDEOS.items():
        path = video_dir / name
        if sha256_file(path) != expected:
            raise SystemExit(f"{path} does not have the MomentBench SHA-256 {expected}")
        segments = extract_video_segments(path, include_jpeg=False)
        videos[name] = [list(seg.pil_frames) for seg in segments if seg.pil_frames]
    return videos


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--pool-workers", type=int, default=4)
    parser.add_argument("--before-ref", default="3c9ff91")
    parser.add_argument("--gdn-kernel", choices=("torch", "fla"), default="torch")
    args = parser.parse_args(argv)
    if args.gdn_kernel == "torch":
        sys.modules["fla"] = None  # type: ignore[assignment]

    import torch  # type: ignore[import-not-found]
    from omnievie import media  # type: ignore[import-not-found]

    from media_index.indexer import _VIDEO_SEGMENTS_PER_CALL
    from media_index.multimodal_backends import encode_video_segment_records
    from media_index.omnievie_backend import OmniEVIE4BBackend

    before_module, before_sha = load_before(args.before_ref, shared=SHARED_UNCHANGED)
    videos = load_videos(args.video_dir)
    sides: dict[str, Any] = {
        "before": before_module.OmniEVIE4BBackend(pool_workers=0, local_files_only=True),
        "after": OmniEVIE4BBackend(pool_workers=args.pool_workers, local_files_only=True),
        "serial": OmniEVIE4BBackend(pool_workers=0, local_files_only=True),
    }
    model = sides["before"]._ensure_loaded("gpu")
    for side in sides.values():
        side._model, side._gate, side._device_loaded = model, sides["before"]._gate, "gpu"
    clock = ForwardClock(model)

    def encode(side: str, segments: list[list[Any]]) -> list[bytes]:
        backend = sides[side]
        if side == "before":
            return [backend.encode_video_multi_vector([s]).to_bytes() for s in segments]
        out: list[bytes] = []
        for start in range(0, len(segments), _VIDEO_SEGMENTS_PER_CALL):
            chunk = segments[start : start + _VIDEO_SEGMENTS_PER_CALL]
            out += [
                r.to_bytes() for r in encode_video_segment_records(backend, chunk, device="gpu")
            ]
        return out

    def video_tokens(segments: list[list[Any]]) -> list[int]:
        out = []
        for frames in segments:
            clip = media.prepare_frames([f.convert("RGB") for f in frames], media.VIDEO_TOKEN_CAP)
            t, h, w = (int(v) for v in model.processor.video([clip])["video_grid_thw"][0])
            out.append(t * (h // 2) * (w // 2))
        return out

    report: dict[str, Any] = {
        "issue": "media-index#84",
        "videos": {
            name: {
                "sha256": VIDEOS[name],
                "segments": len(segments),
                "frame_size": list(segments[0][0].size),
                "video_tokens_per_segment": sorted(set(video_tokens(segments))),
            }
            for name, segments in videos.items()
        },
        "before_ref": before_sha,
        "blocks": args.blocks,
        "warmup_per_side": args.warmup,
        "min_effect": MIN_EFFECT,
        "forward_inflation_limit": FORWARD_INFLATION_LIMIT,
        "pool_workers": args.pool_workers,
        "segments_per_call": _VIDEO_SEGMENTS_PER_CALL,
        "gdn_kernel": args.gdn_kernel,
        "nproc": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "load_average_start": os.getloadavg(),
        "manifest": manifest(),
    }
    runs: list[dict[str, Any]] = []
    outputs: list[dict[str, list[bytes]]] = []
    ceilings: list[dict[str, Any]] = []

    def run(side: str, *, warmup: bool, block: int | None) -> None:
        load_start = os.getloadavg()[0]
        forward_before = clock.seconds
        c0 = time.process_time()
        per_video: dict[str, float] = {}
        records: dict[str, list[bytes]] = {}
        with GpuSampler() as gpu:
            for name, segments in videos.items():
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                records[name] = encode(side, segments)
                torch.cuda.synchronize()
                per_video[name] = time.perf_counter() - t0
        seconds = sum(per_video.values())
        entry = {
            "side": side,
            "warmup": warmup,
            "block": block,
            "seconds": seconds,
            "per_video_seconds": per_video,
            "forward_seconds": clock.seconds - forward_before,
            "process_cpu_per_wall": (time.process_time() - c0) / seconds,
            "load_1min": [load_start, os.getloadavg()[0]],
            "gpu_util_mean": float(np.mean(gpu.util)) if gpu.util else None,
            "foreign_vram_mib_max": max(gpu.foreign_mib, default=None),
        }
        runs.append(entry)
        outputs.append(records)
        print(json.dumps(entry), flush=True)

    def ceiling(block: int) -> None:
        """This tree's forward passes over every segment, inputs prepared beforehand."""
        load_start = os.getloadavg()[0]
        seconds = 0.0
        with GpuSampler() as gpu:
            for segments in videos.values():
                encs = [
                    model.processor.video(
                        [media.prepare_frames([f.convert("RGB") for f in s], media.VIDEO_TOKEN_CAP)]
                    )
                    for s in segments
                ]
                before = clock.seconds
                for enc in encs:
                    model._run(enc)
                seconds += clock.seconds - before
        entry = {
            "block": block,
            "forward_seconds": seconds,
            "load_1min": [load_start, os.getloadavg()[0]],
            "foreign_vram_mib_max": max(gpu.foreign_mib, default=None),
        }
        ceilings.append(entry)
        print(json.dumps({"ceiling": entry}), flush=True)

    run("before", warmup=False, block=None)  # the byte reference
    run("serial", warmup=False, block=None)
    for _ in range(args.warmup):
        run("before", warmup=True, block=None)
        run("after", warmup=True, block=None)
    ceiling(-1)
    for block in range(args.blocks):
        for side in ("before", "after", "after", "before"):
            run(side, warmup=False, block=block)
        ceiling(block)
    run("serial", warmup=False, block=None)

    reference = outputs[0]
    for r, out in zip(runs, outputs, strict=True):
        r["records_differing_from_reference"] = sum(
            a != b for name in reference for a, b in zip(out[name], reference[name], strict=True)
        )

    timed = [r for r in runs if not r["warmup"] and r["block"] is not None]
    times = {
        s: np.array([r["seconds"] for r in timed if r["side"] == s]) for s in ("before", "after")
    }
    a, b = times["before"], times["after"]
    p_value = blocked_permutation_p(timed)
    gap = 1.0 - float(np.median(b) / np.median(a))
    log_speedup = mean_block_log_speedup(timed)
    verdict = (
        ("after faster" if gap > 0 else "after slower")
        if p_value < 0.05 and abs(gap) >= MIN_EFFECT
        else (
            f"difference below {MIN_EFFECT:.0%}" if p_value < 0.05 else "no measurable difference"
        )
    )
    passes = {c["block"]: c["forward_seconds"] for c in ceilings}
    ceiling_forward = {k: (passes[k - 1] + passes[k]) / 2 for k in passes if k >= 0}

    def block_mean(side: str, key: str) -> dict[int, float]:
        return {
            k: float(np.mean([r[key] for r in timed if r["block"] == k and r["side"] == side]))
            for k in range(args.blocks)
        }

    fwd = {s: block_mean(s, "forward_seconds") for s in ("before", "after")}
    # After's forward seconds over before's in the same block: the forward passes' slowdown
    # from the preprocessing and pooling threads beside them.
    inflation = [fwd["after"][k] / fwd["before"][k] for k in range(args.blocks)]
    per_video_ratio = {
        name: float(
            np.median([r["per_video_seconds"][name] for r in timed if r["side"] == "after"])
            / np.median([r["per_video_seconds"][name] for r in timed if r["side"] == "before"])
        )
        for name in videos
    }
    foreign_heavy = sum((r.get("foreign_vram_mib_max") or 0) > FOREIGN_HEAVY_MIB for r in runs)
    foreign_heavy += sum((c.get("foreign_vram_mib_max") or 0) > FOREIGN_HEAVY_MIB for c in ceilings)
    differing = {
        s: sum(r["records_differing_from_reference"] for r in runs if r["side"] == s) for s in sides
    }
    shipped = bool(
        p_value < 0.05
        and gap >= MIN_EFFECT
        and log_speedup > 0
        and sum(differing.values()) == 0
        and foreign_heavy == 0
    )
    report["runs"] = runs
    report["ceilings"] = ceilings
    report["summary"] = {
        "seconds_median": {s: float(np.median(v)) for s, v in times.items()},
        "seconds_range": {s: [float(v.min()), float(v.max())] for s, v in times.items()},
        "median_gain": gap,
        "median_speedup": float(np.median(a) / np.median(b)),
        "mean_block_log_speedup": log_speedup,
        "p_value": p_value,
        "verdict": verdict,
        "per_video_after_over_before_median": per_video_ratio,
        "forward_inflation_by_block": inflation,
        "forward_inflation_median": float(np.median(inflation)),
        "forward_inflation_over_limit": bool(np.median(inflation) > FORWARD_INFLATION_LIMIT),
        "ceiling_forward_seconds_median": float(np.median(list(ceiling_forward.values()))),
        "share_of_block_ceiling_median": {
            s: float(
                np.median(
                    [ceiling_forward[r["block"]] / r["seconds"] for r in timed if r["side"] == s]
                )
            )
            for s in ("before", "after")
        },
        "process_cpu_per_wall_median": {
            s: float(np.median([r["process_cpu_per_wall"] for r in timed if r["side"] == s]))
            for s in ("before", "after")
        },
        "gpu_util_mean": {
            s: float(
                np.mean(
                    [
                        r["gpu_util_mean"]
                        for r in timed
                        if r["side"] == s and r["gpu_util_mean"] is not None
                    ]
                )
            )
            for s in ("before", "after")
        },
        "records_differing_from_reference": differing,
        "runs_with_foreign_heavy_gpu_use": foreign_heavy,
        "load_1min_range": [
            min(min(r["load_1min"]) for r in timed),
            max(max(r["load_1min"]) for r in timed),
        ],
        "ship": shipped,
    }
    report["load_average_end"] = os.getloadavg()
    report["peak_vram_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    print(json.dumps(report["summary"], indent=1), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
