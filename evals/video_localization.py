"""Known-film timestamp localization on the pinned MomentBench film cohort."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import subprocess
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from evals.multimodal_eval import span_iou
from evals.run_bakeoff import runtime_info, write_json
from PIL import Image

MOMENTBENCH_REVISION = "f5c39a6ffe9a9d104e59a0f8366e55d70421d160"
SOURCE_HASHES = {
    "sample_manifest.json": "9d133abb16f760f3ef0611882b43b604d9323702ebb0fd976b58ca6cab80b2cf",
    "film_v0.2_scored.json": "55c77588154db39206908ec5fbdd8c00a36d21fc7fcba425b8fce1347d60f0af",
}
MODEL_ID = "tencent/OmniEVIE-4B"
MODEL_REVISION = "5a23e3fef7af4c5938bb181eb5c6fbc7bf17e7b2"
OMNIEVIE_REVISION = "af998169e5c5edd50ab1f2b6aa21d2c47e21654a"
MODEL_HASHES = {
    "model.safetensors": "4ae9745b6a403a593b47c4a48ca78d02ff16e9a495880154223875d578d2cc9a",
    "query_gate.safetensors": "f0893ab8e0cdf4096878c3a83e1eda203c67fa207127b30295fed067346dc037",
    "config.json": "4cbb61b2d54ae7e6aa50781ece7b6e46ffae2f72ae28bdef1ebc4d8ed6e9065b",
    "processor_config.json": "c6420c5c83b775ef54535f4f88998b989bb3b2748cf71d66d0aac36122e86978",
    "tokenizer.json": "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523",
    "tokenizer_config.json": "de0f3d44f2a4c4bb415754f6d59f65b15cbdc6ab788892992665775e319951d3",
    "chat_template.jinja": "96bea55d993af1ddc0ee265e8fa7e64be48e371b3bec45d15940ac65d09d2335",
}
COHORT_COUNTS = {
    "big-buck-bunny": 12,
    "cosmos-laundromat": 9,
    "elephants-dream": 23,
    "sintel": 17,
    "tears-of-steel": 35,
}
SPAN_RATIO = 0.8
BASELINE_SECONDS = 7.5

Span = tuple[float, float]


@dataclass(frozen=True)
class Query:
    query_id: str
    text: str
    asset_id: str
    tier: int
    gold: tuple[Span, ...]


@dataclass(frozen=True)
class Segment:
    centers: np.ndarray
    centroids: np.ndarray
    group_ranges: np.ndarray


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def verify_file(path: Path, expected: str) -> None:
    if sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path.name}")


def verify_model_snapshot(snapshot: Path) -> None:
    if snapshot.name != MODEL_REVISION:
        raise ValueError(f"expected the local OmniEVIE-4B snapshot {MODEL_REVISION}")
    known_root_files = MODEL_HASHES.keys() | {
        ".gitattributes",
        "LICENSE.txt",
        "NOTICE",
        "README.md",
        "SHA256SUMS",
        "config_sentence_transformers.json",
        "modules.json",
        "sentence_bert_config.json",
    }
    unexpected = {path.name for path in snapshot.iterdir() if path.is_file()} - known_root_files
    if unexpected:
        raise ValueError(f"unexpected files in the pinned model snapshot: {sorted(unexpected)}")
    for filename, expected in MODEL_HASHES.items():
        verify_file(snapshot / filename, expected)


def load_cohort(directory: Path) -> tuple[dict[str, Any], list[Query]]:
    """Read the pinned metadata and verify each eligible movie before opening any of them."""
    inputs = {}
    for name, expected in SOURCE_HASHES.items():
        raw = (directory / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {name}")
        inputs[name] = json.loads(raw)
    assets = {
        asset["asset_id"]: asset
        for asset in inputs["sample_manifest.json"]
        if asset["source_id"] == "blender-open-movies"
        and asset["license"] == "cc_by"
        and asset["license_status"] == "confirmed"
    }
    queries = []
    for row in inputs["film_v0.2_scored.json"]:
        if row["vertical"] != "film" or row["split"] != "public" or not row["is_public"]:
            continue
        gold = row["gold_moments"]
        targets = {moment["asset_id"] for moment in gold}
        if len(targets) != 1 or not targets <= assets.keys():
            continue
        asset_id = next(iter(targets))
        spans = tuple((float(moment["t_in"]), float(moment["t_out"])) for moment in gold)
        if not all(0 <= start < end <= assets[asset_id]["duration_s"] for start, end in spans):
            raise ValueError(f"invalid gold timestamp: {row['query_id']}")
        queries.append(Query(row["query_id"], row["text"], asset_id, row["tier"], spans))
    if Counter(q.asset_id for q in queries) != COHORT_COUNTS or len(
        {q.query_id for q in queries}
    ) != len(queries):
        raise ValueError("unexpected MomentBench cohort")
    for asset in assets.values():
        file = asset["file"]
        verify_file(directory / "videos" / file["name"], file["sha256"])
    return assets, sorted(queries, key=lambda q: q.query_id)


def pair_centers(timestamps: Sequence[float]) -> np.ndarray:
    """Qwen temporal grids cover consecutive pairs, padding an odd last frame by repetition."""
    if not timestamps:
        raise ValueError("video window has no decoded frames")
    times = np.asarray(timestamps, dtype=np.float64)
    second = np.pad(times, (0, len(times) % 2), mode="edge")[1::2]
    return (times[::2] + second) / 2


def group_edges(centers: np.ndarray, duration: float) -> np.ndarray:
    if (
        not len(centers)
        or not (0 <= centers[0] <= centers[-1] < duration)
        or not np.all(np.diff(centers) > 0)
    ):
        raise ValueError("invalid frame-pair timeline")
    return np.concatenate(([0.0], (centers[:-1] + centers[1:]) / 2, [duration]))


def peak_span(heat: np.ndarray, edges: np.ndarray) -> Span | None:
    """Map the earliest positive peak and its contiguous 80% interval to seconds."""
    peak = int(np.argmax(heat))
    if heat[peak] <= 0:
        return None
    threshold = float(heat[peak]) * SPAN_RATIO
    lo = hi = peak
    while lo > 0 and float(heat[lo - 1]) >= threshold:
        lo -= 1
    while hi + 1 < len(heat) and float(heat[hi + 1]) >= threshold:
        hi += 1
    return float(edges[lo]), float(edges[hi + 1])


def prepare_segment(
    tokens: Any, grids: Sequence[Sequence[int]], timestamps: Sequence[float]
) -> Segment:
    from omnievie import localize, pooling  # type: ignore[import-not-found]

    centers = pair_centers(timestamps)
    if len(grids) != len(centers):
        raise ValueError("video token grid count does not match the decoded frame pairs")
    centroids, labels = pooling.video_segment(tokens, grids, return_labels=True)
    group_ids = np.repeat(
        np.arange(len(grids)),
        [(h // pooling.MERGE_SIZE) * (w // pooling.MERGE_SIZE) for _, h, w in grids],
    )
    lo = np.full(len(centroids), len(grids), dtype=np.int64)
    hi = np.zeros(len(centroids), dtype=np.int64)
    np.minimum.at(lo, labels.numpy(), group_ids)
    np.maximum.at(hi, labels.numpy(), group_ids)
    return Segment(
        centers, localize._quantize_centroids(centroids).numpy(), np.column_stack((lo, hi))
    )


def join_segments(segments: Sequence[Segment]) -> Segment:
    offsets = np.cumsum([0, *(len(segment.centers) for segment in segments)])
    return Segment(
        np.concatenate([segment.centers for segment in segments]),
        np.concatenate([segment.centroids for segment in segments]),
        np.concatenate(
            [
                segment.group_ranges + offset
                for segment, offset in zip(segments, offsets[:-1], strict=True)
            ]
        ),
    )


def evidence_heat(track: Segment, query: Any, weights: Any) -> np.ndarray:
    """Apply the pinned upstream evidence rule once across the whole film."""
    import torch  # type: ignore[import-not-found]
    from omnievie import localize

    normalized, kept_weights, _ = localize._prepare_query(query.vectors, weights, ~query.aug_mask)
    similarities, matches = (normalized @ torch.from_numpy(track.centroids).T).max(dim=-1)
    contributions = kept_weights * (similarities - localize.NOISE_THETA).relu()
    if not contributions.isfinite().all():
        raise ValueError("non-finite video evidence")
    heat = np.zeros(len(track.centers), dtype=np.float32)
    for (lo, hi), value in zip(
        track.group_ranges[matches.numpy()], contributions.tolist(), strict=True
    ):
        if value > 0:
            heat[lo : hi + 1] += value
    return heat


def decode_frame(path: Path, seek: float, *, origin: float = 0.0) -> tuple[Image.Image, float]:
    """Read the selected image and its presentation timestamp from the same FFmpeg process."""
    command = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "info",
        "-copyts",
        "-ss",
        f"{seek:.3f}",
        "-threads",
        "1",
        "-filter_threads",
        "1",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-an",
        "-vf",
        "showinfo",
        "-fps_mode",
        "passthrough",
        "-frames:v",
        "1",
        "-threads",
        "1",
        "-f",
        "image2pipe",
        "-c:v",
        "mjpeg",
        "-",
    ]
    decoded = subprocess.run(command, capture_output=True, check=False, timeout=30)
    pts = re.search(rb"\bpts_time:([\d.eE+-]+)", decoded.stderr)
    if decoded.returncode or pts is None or not decoded.stdout:
        raise ValueError(f"no decoded frame at {seek:.3f}s (ffmpeg exit {decoded.returncode})")
    with Image.open(io.BytesIO(decoded.stdout)) as image:
        return image.convert("RGB"), float(pts[1]) - origin


def sample_windows(path: Path) -> tuple[float, dict[int, list[float]]]:
    from omnievie import media

    probe = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=start_time,duration:stream=start_time,duration",
            "-select_streams",
            "v:0",
            "-of",
            "json",
            str(path),
        ],
        timeout=30,
    )
    info = json.loads(probe)
    container, video = info["format"], info["streams"][0]
    if any(float(entry.get("start_time", 0)) != 0.0 for entry in (container, video)):
        raise ValueError("pinned movies must have a zero-based video timeline")
    duration = float(container["duration"])
    visible_duration = min(duration, float(video.get("duration", duration)))
    windows: dict[int, list[float]] = {}
    for time_sec in media.select_frame_times(path, duration):
        if 0 <= time_sec < visible_duration:
            windows.setdefault(int(time_sec // media.SEGMENT_SECONDS), []).append(time_sec)
    if not windows:
        raise ValueError("no video samples inside the visible timeline")
    return visible_duration, windows


def save_segments(pending: list[tuple[Path, Segment]]) -> None:
    for path, segment in pending:
        temp = path.with_suffix(".tmp.npz")
        np.savez(
            temp,
            centers=segment.centers,
            centroids=segment.centroids,
            group_ranges=segment.group_ranges,
        )
        os.replace(temp, path)
    pending.clear()


def build_track(
    model: Any, path: Path, cache: Path, checkpoint_every: float
) -> tuple[Segment, np.ndarray]:
    from omnievie import media

    duration, windows = sample_windows(path)
    pending: list[tuple[Path, Segment]] = []
    segments = []
    saved_at = time.monotonic()
    for index, seeks in windows.items():
        part = cache / f"segment-{index}.npz"
        if part.exists():
            with np.load(part) as saved:
                segment = Segment(saved["centers"], saved["centroids"], saved["group_ranges"])
        else:
            frames, timestamps = zip(*(decode_frame(path, seek) for seek in seeks), strict=True)
            tokens, grids = model.video_tokens([media.scale_frame(frame) for frame in frames])
            segment = prepare_segment(tokens, grids, timestamps)
            pending.append((part, segment))
        segments.append(segment)
        if time.monotonic() - saved_at >= checkpoint_every:
            save_segments(pending)
            saved_at = time.monotonic()
    save_segments(pending)
    track = join_segments(segments)
    return track, group_edges(track.centers, duration)


def predict_film(
    model: Any,
    gate: Any,
    path: Path,
    cache: Path,
    texts: dict[str, str],
    checkpoint_every: float,
) -> tuple[dict[str, dict[str, Any]], np.ndarray | None]:
    """Checkpoint the timing grid and predictions, retrying only incomplete queries."""
    cache.mkdir(exist_ok=True)
    predictions_path = cache / "predictions.json"
    timing_path = cache / "timing.json"
    predictions = json.loads(predictions_path.read_text()) if predictions_path.exists() else {}
    edges = np.asarray(json.loads(timing_path.read_text())) if timing_path.exists() else None
    pending = {
        query_id: text
        for query_id, text in texts.items()
        if query_id not in predictions or predictions[query_id]["error"] is not None
    }
    if not pending and edges is not None:
        return predictions, edges
    try:
        track, edges = build_track(model, path, cache, checkpoint_every)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        print(f"{path.name}: video preparation failed: {exc}", flush=True)
        for query_id in pending:
            predictions[query_id] = {"pred_sec": None, "error": "video_preparation"}
    else:
        write_json(timing_path, edges.tolist())
        saved_at = time.monotonic()
        for query_id, text in pending.items():
            try:
                query = model.encode_query(text=text, target="video")
                weights = gate.weights(
                    query.vectors, query.vision_mask, query.aug_mask, query.has_text
                )
                span = peak_span(evidence_heat(track, query, weights), edges)
                predictions[query_id] = {"pred_sec": span, "error": None}
            except (OSError, RuntimeError, ValueError) as exc:
                print(f"{query_id}: query inference failed: {exc}", flush=True)
                predictions[query_id] = {"pred_sec": None, "error": "query_inference"}
            if time.monotonic() - saved_at >= checkpoint_every:
                write_json(predictions_path, predictions)
                saved_at = time.monotonic()
    write_json(predictions_path, predictions)
    return predictions, edges


def best_iou(prediction: Span | None, gold: Sequence[Span]) -> float:
    return max(span_iou(prediction, span) for span in gold) if prediction is not None else 0.0


def score_row(
    query: Query, prediction: dict[str, Any], duration: float, edges: np.ndarray | None
) -> dict[str, Any]:
    half = BASELINE_SECONDS / 2
    baseline = (max(0.0, duration / 2 - half), min(duration, duration / 2 + half))
    return {
        "query_id": query.query_id,
        "asset_id": query.asset_id,
        "tier": query.tier,
        "gold_sec": query.gold,
        **prediction,
        "iou": best_iou(prediction["pred_sec"], query.gold),
        "baseline_iou": best_iou(baseline, query.gold),
        "oracle_iou": max(
            (
                best_iou((float(lo), float(hi)), query.gold)
                for i, lo in enumerate(edges[:-1])
                for hi in edges[i + 1 :]
            ),
            default=0.0,
        )
        if edges is not None
        else None,
    }


def metrics(rows: Sequence[dict[str, Any]], field: str) -> dict[str, Any]:
    n = len(rows)
    values = [row[field] for row in rows]
    hits_50 = sum(value >= 0.5 for value in values)
    hits_70 = sum(value >= 0.7 for value in values)
    return {
        "queries": n,
        "hits_50": hits_50,
        "hits_70": hits_70,
        "r1_iou_50": hits_50 / n,
        "r1_iou_70": hits_70 / n,
        "mean_iou": math.fsum(values) / n,
    }


def render_report(result: dict[str, Any], json_name: str) -> str:
    def table_row(name: str, row: dict[str, Any]) -> str:
        n = row["queries"]
        return f"| {name} | {row['hits_50']}/{n} | {row['hits_70']}/{n} | {row['mean_iou']:.3f} |"

    header = [
        "| Condition | R@1 at 0.50 | R@1 at 0.70 | Mean tIoU |",
        "| --- | ---: | ---: | ---: |",
    ]
    oracle_row = (
        table_row("Timing-grid oracle", result["oracle"])
        if result["oracle"] is not None
        else "| Timing-grid oracle | unavailable | unavailable | unavailable |"
    )
    timing_coverage = f"{result['oracle_coverage']}/{result['model']['queries']}"
    return "\n".join(
        [
            "# OmniEVIE-4B known-film timestamp localization",
            "",
            "One visual-only pass over 96 public MomentBench positives from five CC BY films.",
            "The target film was supplied. Model-generated annotations await human review.",
            "See the [protocol](../README.md#media-index14-video-timestamp-localization).",
            "",
            *header,
            table_row("OmniEVIE-4B", result["model"]),
            table_row("Centered 7.5 s", result["baseline"]),
            oracle_row,
            "",
            f"Missing predictions: {result['no_prediction']}. Errors: {result['errors']}.",
            f"Timing grids were available for {timing_coverage} queries.",
            "",
            *header,
            *(table_row(name, row) for name, row in result["by_film"].items()),
            *(table_row(f"Tier {tier}", row) for tier, row in result["by_tier"].items()),
            "",
            f"See per-query spans, provenance, and hashes in the [JSON report]({json_name}).",
            "",
        ]
    )


def run(
    directory: Path, snapshot: Path, run_dir: Path, report_path: Path, checkpoint_every: float
) -> None:
    """Encode one pinned film at a time and checkpoint predictions before inspecting gold spans."""
    import omnievie
    import torch

    assets, queries = load_cohort(directory)
    verify_model_snapshot(snapshot)
    runtime = runtime_info()
    if runtime["packages"]["omnievie"] != "1.0.0":
        raise ValueError("this condition requires the pinned OmniEVIE 1.0.0 package")
    condition = {
        "dataset_revision": MOMENTBENCH_REVISION,
        "dataset_sha256": SOURCE_HASHES,
        "media_sha256": {key: entry["file"]["sha256"] for key, entry in assets.items()},
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "model_sha256": MODEL_HASHES,
        "omnievie_code_revision": OMNIEVIE_REVISION,
        "omnievie_python_sha256": {
            path.name: sha256(path) for path in sorted(Path(omnievie.__file__).parent.glob("*.py"))
        },
        "runner_sha256": sha256(Path(__file__)),
        "ffmpeg": subprocess.check_output(
            ["ffmpeg", "-version"], text=True, timeout=10
        ).splitlines()[0],
        "ffprobe": subprocess.check_output(
            ["ffprobe", "-version"], text=True, timeout=10
        ).splitlines()[0],
        "runtime": {
            key: value
            for key, value in runtime.items()
            if key not in {"load_average", "git_commit"}
        },
    }
    cache = run_dir / hashlib.sha256(json.dumps(condition, sort_keys=True).encode()).hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    write_json(cache / "condition.json", condition)
    model = omnievie.OmniEVIE.from_pretrained(snapshot, head_dim=64, device="cuda")
    gate = omnievie.QueryGate.from_pretrained(snapshot)
    torch.cuda.reset_peak_memory_stats()
    rows: list[dict[str, Any]] = []
    film_info = {}
    for asset_id, asset in sorted(assets.items()):
        selected = [query for query in queries if query.asset_id == asset_id]
        predictions, edges = predict_film(
            model,
            gate,
            directory / "videos" / asset["file"]["name"],
            cache / asset_id,
            {query.query_id: query.text for query in selected},
            checkpoint_every,
        )
        if edges is not None:
            film_info[asset_id] = {
                "temporal_groups": len(edges) - 1,
                "visible_duration_sec": float(edges[-1]),
            }
        rows.extend(
            score_row(query, predictions[query.query_id], asset["duration_s"], edges)
            for query in selected
        )
        print(f"{asset_id}: scored {len(selected)} queries", flush=True)
    rows.sort(key=lambda row: row["query_id"])
    oracle_rows = [row for row in rows if row["oracle_iou"] is not None]
    summary = {
        "condition": condition,
        "git_commit_at_run": runtime["git_commit"],
        "peak_cuda_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "by_film": {
            asset_id: metrics([r for r in rows if r["asset_id"] == asset_id], "iou")
            for asset_id in sorted(assets)
        },
        "by_tier": {
            tier: metrics([r for r in rows if r["tier"] == tier], "iou")
            for tier in sorted({q.tier for q in queries})
        },
        "films": film_info,
        "model": metrics(rows, "iou"),
        "baseline": metrics(rows, "baseline_iou"),
        "oracle": metrics(oracle_rows, "oracle_iou") if oracle_rows else None,
        "oracle_coverage": len(oracle_rows),
        "no_prediction": sum(r["pred_sec"] is None and r["error"] is None for r in rows),
        "errors": dict(Counter(r["error"] for r in rows if r["error"] is not None)),
        "rows": rows,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    output_json = report_path.with_suffix(".json")
    write_json(output_json, summary)
    report_path.with_suffix(".md").write_text(
        render_report(summary, output_json.name), encoding="utf-8"
    )
    if sum(summary["errors"].values()) == len(rows):
        raise RuntimeError("all video localization queries failed")
