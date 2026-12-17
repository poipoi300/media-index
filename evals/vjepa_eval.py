"""Score precomputed V-JEPA 2.1 and matched baseline vectors on CPU.

See ``evals/vjepa_protocol.md`` for the inputs, evaluation rules, and adoption gates.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit
from zipfile import BadZipFile

import numpy as np

if __package__ in (None, ""):
    repo = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(repo), str(repo / "src")]

from evals.multimodal_eval import knn_correct_3d, pca_3d_project
from evals.pca_gate import N_BOOT, TOLERANCE, K, bakeoff_items, paired_bootstrap_diff

from media_index.manifold import mix_space_vectors

SEED = 20261217
MODELS = ("qwen", "dinov2", "vjepa_mean", "vjepa_hierarchical")
TIE = 1e-10
GATE_EPS = 1e-12
METADATA_SHA256 = "6e937737375f77bffc939ba336001e0328fafdc1c844868a5e158ce4de4ce81f"
VIDEO_IDS_SHA256 = "01d59e2f367a2921a5aebfb49bcd16cb7209d55af9b039912f45e41e0a98e5c7"
MIXED_IDS_SHA256 = "34f0e860d45ac55010eba7786297d6d3b0b1b022ebf7d83063fa5edd90ca1612"


@dataclass(frozen=True)
class Clip:
    item_id: str
    source: str
    category: str


def _id_digest(ids: Sequence[str]) -> str:
    encoded = json.dumps(sorted(ids), separators=(",", ":")).encode()
    return sha256(encoded).hexdigest()


def load_cohort(dataset_path: Path, metadata_path: Path) -> tuple[list[Clip], int, dict[str, str]]:
    """Join the frozen PCA gate's video selection to source metadata by clip ID."""
    dataset = dataset_path.read_bytes()
    sets = bakeoff_items(json.loads(dataset))
    mixed_ids = [item["item_id"] for item in sets["mixed"]]
    if _id_digest(mixed_ids) != MIXED_IDS_SHA256:
        raise ValueError("PCA mixed item IDs differ from the preregistered cohort")
    items = sorted(sets["msrvtt"], key=lambda item: item["item_id"])
    if _id_digest([item["item_id"] for item in items]) != VIDEO_IDS_SHA256:
        raise ValueError("PCA video item IDs differ from the preregistered cohort")
    raw_metadata = metadata_path.read_bytes()
    metadata_digest = sha256(raw_metadata).hexdigest()
    if metadata_digest != METADATA_SHA256:
        raise ValueError("MSR-VTT metadata SHA-256 differs from the preregistered revision")
    rows = json.loads(raw_metadata)
    metadata = {row["video_id"]: row for row in rows}
    if len(metadata) != len(rows):
        raise ValueError("Duplicate clip IDs in MSR-VTT metadata")
    clips = []
    for item in items:
        item_id = item["item_id"]
        row = metadata.get(item_id.removeprefix("video:"))
        if row is None or item["category"] != f"msrvtt-{row['category']}":
            raise ValueError(f"Missing or mismatched MSR-VTT metadata for {item_id}")
        sources = parse_qs(urlsplit(row["url"]).query).get("v", [])
        if len(sources) != 1:
            raise ValueError(f"Expected one YouTube source ID for {item_id}")
        clips.append(Clip(item_id, sources[0], item["category"]))
    return (
        clips,
        len(mixed_ids),
        {"dataset": sha256(dataset).hexdigest(), "metadata": metadata_digest},
    )


def load_vectors(path: Path, item_ids: Sequence[str]) -> tuple[tuple[np.ndarray, np.ndarray], str]:
    """Read both clip orders and align one unit vector per ID to the cohort."""
    raw = path.read_bytes()
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        ids = archive["ids"]
        forward, reverse = archive["forward"], archive["reverse"]
    if ids.ndim != 1 or ids.dtype.kind != "U":
        raise ValueError(f"{path}: IDs must be a one-dimensional Unicode array")
    indices = {item_id: index for index, item_id in enumerate(ids.tolist())}
    if len(indices) != len(ids):
        raise ValueError(f"{path}: duplicate IDs")
    expected_ids = set(item_ids)
    missing, unexpected = expected_ids - indices.keys(), indices.keys() - expected_ids
    if missing or unexpected:
        raise ValueError(f"{path}: missing {len(missing)}, unexpected {len(unexpected)} clip IDs")
    if (
        forward.ndim != 2
        or forward.shape[0] != len(ids)
        or forward.shape != reverse.shape
        or forward.shape[1] == 0
    ):
        raise ValueError(f"{path}: forward and reverse must each have one vector per ID")
    order = [indices[item_id] for item_id in item_ids]
    matrices = []
    for data in (forward, reverse):
        if data.dtype.kind not in "fiu":
            raise ValueError(f"{path}: vectors must have a real numeric dtype")
        vectors = data[order].astype(np.float64)
        scale = np.max(np.abs(vectors), axis=1, keepdims=True)
        if not np.isfinite(scale).all() or (scale == 0).any():
            raise ValueError(f"{path}: expected finite nonzero vectors")
        vectors /= scale
        matrices.append(vectors / np.linalg.norm(vectors, axis=1, keepdims=True))
    return (matrices[0], matrices[1]), sha256(raw).hexdigest()


def _direction_votes(delta: np.ndarray) -> np.ndarray:
    return np.where(delta > TIE, 1.0, np.where(delta < -TIE, 0.0, 0.5))


def _category_precision(similarities: np.ndarray, relevant: np.ndarray) -> float:
    k = min(K, similarities.shape[1])
    cutoff = np.sort(similarities, axis=1)[:, [-k]]
    delta = similarities - cutoff
    higher = delta > TIE
    tied = np.abs(delta) <= TIE
    hits = (higher & relevant).sum(axis=1)
    hits = hits + (k - higher.sum(axis=1)) * (tied & relevant).sum(axis=1) / tied.sum(axis=1)
    return float(np.mean(hits / k))


def _pca_agreement(vectors: np.ndarray, labels: list[str], sources: list[str]) -> dict[str, float]:
    coords = pca_3d_project(vectors)
    return {
        "pca_5nn_agreement": float(knn_correct_3d(coords, labels, k=K, groups=sources).mean()),
        "pca_5nn_leave_one_out": float(knn_correct_3d(coords, labels, k=K).mean()),
    }


def score(
    clips: Sequence[Clip],
    matrices: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    mixed_count: int,
) -> dict[str, Any]:
    """Compute proxy, category and PCA metrics, plus the offline quality decisions."""
    source_keys = [clip.source for clip in clips]
    sources = np.asarray(source_keys)
    labels = [clip.category for clip in clips]
    categories = np.asarray(labels)
    groups = sorted(
        set(sources.tolist()), key=lambda s: (sha256(f"{SEED}:{s}".encode()).digest(), s)
    )
    if len(groups) < 2:
        raise ValueError("Need at least two video sources for a query/gallery split")
    query_groups, gallery_groups = groups[::2], groups[1::2]
    query = np.isin(sources, query_groups)
    gallery = ~query
    relevant = categories[query, None] == categories[None, gallery]
    matches = relevant.sum(axis=1)
    if (matches == 0).any():
        raise ValueError(f"{(matches == 0).sum()} queries have no same-category gallery clip")
    query_sources = sources[query]
    by_source = [query_sources == group for group in query_groups]

    forward_cosine = {
        name: forward[query] @ forward[gallery].T for name, (forward, _) in matrices.items()
    }
    models: dict[str, dict[str, float]] = {}
    source_agreement = {}
    for name, (forward, reverse) in matrices.items():
        similarities = forward_cosine[name]
        delta_forward = similarities - forward[query] @ reverse[gallery].T
        delta_reverse = reverse[query] @ reverse[gallery].T - reverse[query] @ forward[gallery].T
        chronological = (_direction_votes(delta_forward) * relevant).sum(axis=1) / matches
        reversed_order = (_direction_votes(delta_reverse) * relevant).sum(axis=1) / matches
        both = np.asarray([(chronological[m].mean(), reversed_order[m].mean()) for m in by_source])
        source_agreement[name] = both.mean(axis=1)
        models[name] = {
            "direction_agreement": float(source_agreement[name].mean()),
            "chronological_agreement": float(both[:, 0].mean()),
            "reversed_agreement": float(both[:, 1].mean()),
            "cosine_precision_at_5": _category_precision(similarities, relevant),
            **_pca_agreement(forward, labels, source_keys),
        }

    ids = [clip.item_id for clip in clips]
    _, blended = mix_space_vectors(
        {name: dict(zip(ids, matrices[name][0], strict=True)) for name in ("qwen", "vjepa_mean")},
        {"qwen": 1.0, "vjepa_mean": 1.0},
    )
    mixed_vectors = np.stack([blended[item_id] for item_id in ids])
    mixed = {
        "cosine_precision_at_5": _category_precision(
            (forward_cosine["qwen"] + forward_cosine["vjepa_mean"]) * 0.5, relevant
        ),
        **_pca_agreement(mixed_vectors, labels, source_keys),
    }
    primary = models["vjepa_mean"]
    qwen = models["qwen"]
    deltas = {
        name: paired_bootstrap_diff(
            source_agreement["vjepa_mean"], source_agreement[name], seed=SEED
        )
        for name in ("qwen", "dinov2")
    }
    dino_forward, dino_reverse = matrices["dinov2"]
    invariant_control = bool(np.allclose(dino_forward, dino_reverse, rtol=0, atol=TIE))
    return {
        "query_sources": query_groups,
        "gallery_sources": gallery_groups,
        "query_clips": int(query.sum()),
        "gallery_clips": int(gallery.sum()),
        "query_source_bootstraps": N_BOOT,
        "layout_coverage": {"common": len(blended), "mixed_total": mixed_count},
        "models": models,
        "pca_majority_category": max(Counter(labels).values()) / len(labels),
        "qwen_vjepa_equal_weight": mixed,
        "proxy_deltas": deltas,
        "dinov2_order_invariant": invariant_control,
        "proxy_passes": (
            primary["direction_agreement"] + GATE_EPS >= 0.60
            and invariant_control
            and models["dinov2"]["direction_agreement"] == 0.5
            and all(
                delta["diff"] + GATE_EPS >= 0.05 and delta["ci_low"] > GATE_EPS
                for delta in deltas.values()
            )
        ),
        "category_and_pca_passes": (
            primary["cosine_precision_at_5"] + TOLERANCE + GATE_EPS >= qwen["cosine_precision_at_5"]
            and mixed["pca_5nn_agreement"] + TOLERANCE + GATE_EPS >= qwen["pca_5nn_agreement"]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Public bakeoff dataset.json")
    parser.add_argument("--metadata", type=Path, required=True, help="MSR-VTT msrvtt_test_1k.json")
    for name in MODELS:
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path, required=True)
    args = parser.parse_args()
    paths = {name: getattr(args, name) for name in MODELS}
    try:
        clips, mixed_count, provenance = load_cohort(args.dataset, args.metadata)
        item_ids = [clip.item_id for clip in clips]
        matrices = {}
        for name, path in paths.items():
            matrices[name], provenance[name] = load_vectors(path, item_ids)
        report = score(clips, matrices, mixed_count=mixed_count)
    except (BadZipFile, EOFError, OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    report["input_sha256"] = provenance
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
