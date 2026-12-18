"""Measure OmniEVIE batch parity and Torch/FLA agreement with named inputs and reductions.

``encode`` runs one kernel arm in a fresh process; run it under the host GPU lock. It records:

* the 2026-12-04 probe behind the historical 0.992 (FLA) and 0.9996 (Torch) figures: one
  29-token sentence repeated in an unpadded batch against the official ``omnievie``
  singleton path, reduced to the minimum per-token cosine of each row;
* a ladder that changes one condition at a time from that probe toward indexing: other
  texts of the same length, then right padding, and distinct images of one size;
* the #45 legacy replay: the 40 public inputs at batch caps 1 and 8, token cosines pooled
  over all visual or unpadded tokens; and
* the production records' mean vectors at both caps, the reduction of the ABBA cosine floor.

``summarize`` compares each run's caps and every pair of runs at the same cap.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_REPO), str(_REPO / "src")]

from evals.gdn_kernels import (  # noqa: E402
    _CUDA_MARKERS,
    GdnKernel,
    check_gdn_launches,
    select_gdn_kernel,
)
from evals.omnievie_gdn import COUNTS, load_trial_inputs, snapshot_digest  # noqa: E402
from evals.omnievie_page_vram import _write_json  # noqa: E402

CAPS = (1, 8)
PEAK_VRAM_MIB = 16384
MAX_IMAGE_TOKENS = 4096  # the #45 replay and ABBA trial setting, pinned against default changes
PROBE_TEXT = "Quarterly revenue grew 12% year over year, driven by cloud services and advertising."
PROBE_BATCHES = (4, 2)
LADDER_CAP = 4  # the probe sentence and three other rows in one forward
PROBE_IMAGE_SIZE = (640, 448)
PACKAGES = (
    "torch",
    "transformers",
    "triton",
    "flash-linear-attention",
    "causal-conv1d",
    "flash-attn",
    "omnievie",
)


def row_cosines(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine of each aligned row pair."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError(f"Expected aligned 2D rows, got shapes {a.shape} and {b.shape}")
    out: np.ndarray = np.sum(a * b, axis=1) / (
        np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    )
    return out


def cosine_stats(cosines: np.ndarray) -> dict[str, Any]:
    if not cosines.size or not np.all(np.isfinite(cosines)):
        raise ValueError("Cosines must be finite and non-empty")
    return {
        "tokens": int(cosines.size),
        "mean": float(cosines.mean()),
        "p01": float(np.quantile(cosines, 0.01)),
        "min": float(cosines.min()),
        "share_below_0_99": float(np.mean(cosines < 0.99)),
        "share_below_0_9": float(np.mean(cosines < 0.9)),
    }


def agreement(
    tokens_a: Sequence[np.ndarray],
    means_a: np.ndarray,
    tokens_b: Sequence[np.ndarray],
    means_b: np.ndarray,
) -> dict[str, Any]:
    """Token cosines pooled over items, the median item minimum, and the worst mean vector."""
    if len(tokens_a) != len(tokens_b) or len(means_a) != len(means_b):
        raise ValueError("Compared runs have different item counts")
    per_item = [row_cosines(x, y) for x, y in zip(tokens_a, tokens_b, strict=True)]
    return {
        "token": cosine_stats(np.concatenate(per_item)),
        "median_item_min": float(np.median([c.min() for c in per_item])),
        "min_mean_vector_cosine": float(row_cosines(means_a, means_b).min()),
    }


# ---------------------------------------------------------------------- GPU encoding


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            versions[name] = md.version(name)
        except md.PackageNotFoundError:
            versions[name] = None
    return versions


def _configure_kernel(mode: GdnKernel, *, legacy: bool) -> dict[str, Any]:
    """Select the arm before Qwen3.5 is imported and report what it resolved to.

    ``legacy`` reproduces the #45 replay's FLA arm on the Triton 3.6 stack, which has no
    causal-conv1d: Transformers' own selection, so native Gated DeltaNet, Torch convolution
    and FLA's default precision. Every other arm goes through ``select_gdn_kernel``.
    """
    import importlib
    import importlib.util
    import inspect

    os.environ["USE_HUB_KERNELS"] = "NO"
    if legacy:
        if mode != "fla" or importlib.util.find_spec("causal_conv1d") is not None:
            raise RuntimeError("Legacy selection is the FLA arm of a stack without causal-conv1d")
    else:
        select_gdn_kernel(mode)
    qwen = importlib.import_module("transformers.models.qwen3_5.modeling_qwen3_5")
    resolved = {}
    for attr in ("torch_chunk_gated_delta_rule", "causal_conv1d_fn"):
        wrapped = getattr(qwen, attr, None)
        closure = inspect.getclosurevars(wrapped).nonlocals if wrapped else {}
        if "implementation" in closure:
            resolved[attr] = closure["implementation"].__module__
    if legacy and not resolved.get("torch_chunk_gated_delta_rule", "").startswith("fla."):
        raise RuntimeError(f"Gated DeltaNet did not resolve to FLA: {resolved}")
    return {
        "mode": mode,
        "legacy_selection": legacy,
        "resolved": resolved,
        "precision": {
            name: os.environ.get(name) for name in ("FLA_TRIL_PRECISION", "TRITON_F32_DEFAULT")
        },
    }


def _check_launches(mode: GdnKernel, kernels: set[str], *, legacy: bool) -> list[str]:
    """The Gated DeltaNet and causal-convolution CUDA kernels a traced forward launched."""
    if not legacy:
        return check_gdn_launches(mode, sorted(kernels))
    gdn, conv = ({n for n in kernels if any(m in n for m in group)} for group in _CUDA_MARKERS)
    if not gdn or conv:
        raise RuntimeError("Legacy FLA needs native Gated DeltaNet with Torch convolution")
    return sorted(gdn)


def _same_length_texts(tokenizer: Any, texts: Sequence[str], suffix: str, length: int) -> list[str]:
    """Prefixes of other texts whose prompt has exactly ``length`` tokens, so nothing pads."""
    out = []
    for text in texts:
        ids = tokenizer(text)["input_ids"]
        for cut in range(length, 0, -1):
            prefix = tokenizer.decode(ids[:cut]).strip()
            if len(tokenizer(prefix + suffix)["input_ids"]) == length:
                out.append(prefix)
                break
        if len(out) == 3:
            return out
    raise RuntimeError("No public texts could match the probe length")


def _probe(model: Any, single: Any, batched: Any, texts: Sequence[str]) -> dict[str, Any]:
    """The historical probe and its ladder, each reduced to a min cosine per probe row."""
    from omnievie import prompts  # type: ignore[import-not-found]
    from PIL import Image

    def worst(x: Any, y: Any) -> float:
        return float(row_cosines(np.asarray(x), np.asarray(y)).min())

    reference = model.encode_texts([PROBE_TEXT])[0].numpy()
    out: dict[str, Any] = {"probe_tokens": int(reference.shape[0])}
    out["text_batch_min_cosine"] = {
        str(n): [
            worst(reference, row) for row in model._run(model.processor.texts([PROBE_TEXT] * n))
        ]
        for n in PROBE_BATCHES
    }
    suffix = prompts.AUG_TOKEN * prompts.AUG_COUNT
    length = len(model.processor.tokenizer(PROBE_TEXT + suffix)["input_ids"])
    singleton = single.text_token_vectors([PROBE_TEXT])[0]
    out["official_vs_backend_singleton"] = worst(reference, singleton)
    others = _same_length_texts(model.processor.tokenizer, texts, suffix, length)
    padded_rows = [t for t in texts if len(model.processor.tokenizer(t)["input_ids"]) > length][:3]
    if len(padded_rows) < 3:
        raise RuntimeError("Fewer than three public texts are longer than the probe")
    for name, rows in (("same_length_texts", others), ("right_padded_texts", padded_rows)):
        batch = [PROBE_TEXT, *rows]
        vectors = batched.text_token_vectors(batch)
        refs = single.text_token_vectors(batch)
        out[name] = [worst(r, v) for r, v in zip(refs, vectors, strict=True)]

    rng = np.random.default_rng(0)
    w, h = PROBE_IMAGE_SIZE
    images = [Image.fromarray((rng.random((h, w, 3)) * 255).astype("uint8")) for _ in range(3)]
    official = model.image_tokens(images[:1])[0][0].numpy()
    alone = [t.numpy() for t, _ in single._image_token_batches(images, device="gpu")]
    out["image_official_vs_backend_singleton"] = worst(official, alone[0])
    repeated = batched._image_token_batches([images[0]] * 3, device="gpu")
    out["same_image_x3_vs_official"] = [worst(official, t.numpy()) for t, _ in repeated]
    out["same_image_x3_vs_backend_singleton"] = [worst(alone[0], t.numpy()) for t, _ in repeated]
    distinct = batched._image_token_batches(images, device="gpu")
    out["distinct_images_x3"] = [
        worst(a, t.numpy()) for a, (t, _) in zip(alone, distinct, strict=True)
    ]
    return out


def autotune_choices(cache_dir: Path) -> list[dict[str, Any]]:
    """The fastest config Triton recorded for each autotuned kernel and key in a cache dir."""
    choices = []
    for path in sorted(cache_dir.rglob("*.autotune.json")):
        data = json.loads(path.read_text())
        best = min(data["configs_timings"], key=lambda pair: pair[1])[0]
        config = {k: v for k, v in best.items() if k not in ("pre_hook", "ir_override")}
        choices.append({"kernel": path.name, "key": data["key"], "config": config})
    return sorted(choices, key=lambda c: json.dumps(c, sort_keys=True, default=str))


def encode(
    dataset: Path,
    snapshot: Path,
    run_dir: Path,
    label: str,
    mode: GdnKernel,
    triton_cache: Path | None = None,
    *,
    legacy: bool = False,
) -> Path:
    """Run every measurement for one arm and write ``<label>.json`` and ``<label>.npz``.

    Without ``triton_cache`` the run autotunes from a private, empty Triton cache that it
    deletes afterwards (recorded as ``fresh``). Each run also records how many autotune
    results its cache held when it started. FLA keeps its autotune winners in the cache,
    so a shared ``triton_cache`` makes later runs reuse the first run's kernel configs.
    """
    outputs = [run_dir / f"{label}.json", run_dir / f"{label}.npz"]
    if any(path.exists() for path in outputs):
        raise FileExistsError(f"Outputs for {label} exist in {run_dir}; use a new label")
    run_dir.mkdir(parents=True, exist_ok=True)
    fresh = triton_cache is None
    cache = triton_cache or Path(tempfile.mkdtemp(prefix=f"{label}-triton-", dir=run_dir))
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["TRITON_CACHE_DIR"] = str(cache)
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        state = {"fresh": fresh, "autotune_entries_at_start": len(autotune_choices(cache))}
        return _encode(dataset, snapshot, run_dir, label, mode, cache, state, legacy)
    finally:
        if fresh:
            shutil.rmtree(cache, ignore_errors=True)


def _encode(
    dataset: Path,
    snapshot: Path,
    run_dir: Path,
    label: str,
    mode: GdnKernel,
    triton_cache: Path,
    cache_state: dict[str, Any],
    legacy: bool,
) -> Path:
    kernel = _configure_kernel(mode, legacy=legacy)
    import torch  # type: ignore[import-not-found]

    from media_index.omnievie_backend import OmniEVIE4BBackend

    if torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("This baseline is defined on an SM 12.0 GPU")
    inputs = dataset.read_bytes()
    work, fingerprints = load_trial_inputs(json.loads(inputs))
    backends = {
        cap: OmniEVIE4BBackend(
            model_id=str(snapshot),
            max_batch_size=cap,
            max_image_tokens=MAX_IMAGE_TOKENS,
            peak_vram_mib=PEAK_VRAM_MIB,
        )
        for cap in (*CAPS, LADDER_CAP)
    }
    single = backends[1]
    model = single._ensure_loaded("gpu")
    # One copy of the weights serves every cap; the backends differ only in batching.
    for backend in backends.values():
        backend._model, backend._gate, backend._device_loaded = model, single._gate, "gpu"

    forward = model._run
    shapes: list[list[int]] = []
    hashes: list[str] = []

    def tracked(batch: Any) -> Any:
        shapes.append([int(v) for v in batch["input_ids"].shape])
        digest = hashlib.sha256(batch["input_ids"].cpu().numpy().tobytes())
        if "pixel_values" in batch:
            digest.update(batch["pixel_values"].float().cpu().numpy().tobytes())
        hashes.append(digest.hexdigest())
        return forward(batch)

    model._run = tracked
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as trace:
            backends[8].text_token_vectors(work["text"][:4])
            torch.cuda.synchronize()
        launches = _check_launches(
            mode, {e.name for e in trace.events() if e.device_type.name == "CUDA"}, legacy=legacy
        )

        shapes.clear()
        probe = _probe(model, single, backends[LADDER_CAP], work["text"])
        probe["forward_shapes"] = shapes.copy()
        arrays: dict[str, np.ndarray] = {}
        forward_shapes: dict[str, dict[str, list[list[int]]]] = {}
        input_hashes: dict[str, dict[str, list[str]]] = {}
        for cap in CAPS:
            backend = backends[cap]
            forward_shapes[str(cap)] = {}
            input_hashes[str(cap)] = {}
            for kind, values in work.items():
                shapes.clear()
                hashes.clear()
                if kind == "text":
                    tokens = backend.text_token_vectors(values)
                    records = backend.encode_texts_multi_vector(values)
                else:
                    tokens = [
                        t.numpy() for t, _ in backend._image_token_batches(values, device="gpu")
                    ]
                    records = backend.encode_images_multi_vector(values)
                forward_shapes[str(cap)][kind] = shapes.copy()
                input_hashes[str(cap)][kind] = hashes.copy()
                for i, t in enumerate(tokens):
                    arrays[f"cap{cap}/{kind}/tokens/{i}"] = np.asarray(t, dtype=np.float32)
                arrays[f"cap{cap}/{kind}/means"] = np.stack([r.mean_f32 for r in records])
    finally:
        model._run = forward
    np.savez(run_dir / f"{label}.npz", **arrays)  # type: ignore[arg-type]

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(_REPO), *args], capture_output=True, text=True, check=False
        ).stdout.strip()

    meta_path = run_dir / f"{label}.json"
    _write_json(
        meta_path,
        {
            "label": label,
            "kernel": kernel,
            "packages": _package_versions(),
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(),
            "repo_head": git("rev-parse", "HEAD"),
            "code_dirty": bool(git("status", "--porcelain", "--", ":(glob)evals/*.py", "src")),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "snapshot": snapshot.name,
            "snapshot_sha256": snapshot_digest(snapshot),
            "dataset_sha256": hashlib.sha256(inputs).hexdigest(),
            "workload_fingerprints": fingerprints,
            "max_image_tokens": MAX_IMAGE_TOKENS,
            "peak_vram_mib": PEAK_VRAM_MIB,
            "gdn_launches": launches,
            "triton_cache": {**cache_state, "autotune": autotune_choices(triton_cache)},
            "probe": probe,
            "forward_shapes": forward_shapes,
            "input_hashes": input_hashes,
        },
    )
    return meta_path


# ---------------------------------------------------------------------- summary


def _load(run_dir: Path, label: str, cap: int) -> dict[str, tuple[list[np.ndarray], np.ndarray]]:
    with np.load(run_dir / f"{label}.npz") as data:
        return {
            kind: (
                [data[f"cap{cap}/{kind}/tokens/{i}"] for i in range(count)],
                data[f"cap{cap}/{kind}/means"],
            )
            for kind, count in COUNTS.items()
        }


def _compare(
    a: dict[str, tuple[list[np.ndarray], np.ndarray]],
    b: dict[str, tuple[list[np.ndarray], np.ndarray]],
) -> dict[str, Any]:
    return {kind: agreement(*a[kind], *b[kind]) for kind in COUNTS}


def summarize(run_dir: Path) -> dict[str, Any]:
    """Compare caps 1 and 8 within each run, and every pair of runs at each cap."""
    metas = {
        path.stem: json.loads(path.read_text())
        for path in sorted(run_dir.glob("*.json"))
        if path.with_suffix(".npz").is_file()
    }
    if not metas:
        raise ValueError(f"No runs in {run_dir}")
    keys = ("dataset_sha256", "snapshot_sha256", "workload_fingerprints", "input_hashes")
    if len({json.dumps([m.get(k) for k in keys], sort_keys=True) for m in metas.values()}) != 1:
        raise ValueError("Runs must encode the same inputs with the same snapshot")
    shapes = {
        json.dumps([m["forward_shapes"], m["probe"].get("forward_shapes")], sort_keys=True)
        for m in metas.values()
    }
    if len(shapes) != 1:
        raise ValueError("Runs used different forward shapes")
    low, high = CAPS
    runs = {}
    for label, meta in metas.items():
        runs[label] = {
            **{
                k: meta.get(k)
                for k in (
                    "kernel",
                    "packages",
                    "repo_head",
                    "code_dirty",
                    "script_sha256",
                    "gdn_launches",
                    "triton_cache",
                )
            },
            "probe": meta["probe"],
            "batch_parity": _compare(_load(run_dir, label, low), _load(run_dir, label, high)),
        }
    pairs = [
        {
            "a": a,
            "b": b,
            "cap": cap,
            "workloads": _compare(_load(run_dir, a, cap), _load(run_dir, b, cap)),
        }
        for a, b in itertools.combinations(sorted(metas), 2)
        for cap in CAPS
    ]
    first = next(iter(metas.values()))
    return {
        "inputs": {
            k: first.get(k)
            for k in (
                "dataset_sha256",
                "snapshot",
                "snapshot_sha256",
                "workload_fingerprints",
                "input_hashes",
                "forward_shapes",
                "max_image_tokens",
                "peak_vram_mib",
            )
        },
        "metric": {
            "token": "cosine of aligned visual or unpadded token vectors, pooled over items",
            "median_item_min": "median over items of each item's minimum token cosine",
            "min_mean_vector_cosine": "minimum over items of the production record mean_f32 cosine",
            "caps": list(CAPS),
        },
        "runs": runs,
        "pairs": pairs,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("encode", help="measure one kernel arm in this fresh process")
    run.add_argument("--dataset", type=Path, required=True)
    run.add_argument("--snapshot", type=Path, required=True)
    run.add_argument("--run-dir", type=Path, required=True)
    run.add_argument("--label", required=True)
    run.add_argument("--kernel", choices=("torch", "fla"), required=True)
    run.add_argument(
        "--triton-cache", type=Path, help="reuse this Triton cache instead of an empty one"
    )
    run.add_argument(
        "--legacy-selection",
        action="store_true",
        help="FLA on a stack without causal-conv1d, selected as the #45 replay did",
    )
    report = sub.add_parser("summarize", help="compare every run in a run directory")
    report.add_argument("--run-dir", type=Path, required=True)
    report.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "encode":
        print(
            encode(
                args.dataset,
                args.snapshot,
                args.run_dir,
                args.label,
                args.kernel,
                args.triton_cache,
                legacy=args.legacy_selection,
            )
        )
    else:
        _write_json(args.out, summarize(args.run_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
