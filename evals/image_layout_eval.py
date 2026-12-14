"""Reproducible image-layout PCA evaluation and CPU/GPU VRAM latency benchmark.

Implements the image-only layout sub-gate (poipoi300/media-index#6) on the same
extensible harness intended for the full 4-modality bakeoff in media-index#2.

Selection and reporting protocol:
- Primary selection objective: 5-fold stratified 3D PCA k-NN accuracy (k=5,
  example-aggregated overall accuracy across all validation examples, fitting
  deterministic float64 thin-SVD PCA matching viewer/docs/pca.md on training
  folds only).
- Secondary quality metrics: 3D PCA Euclidean silhouette, full-D cosine k-NN
  accuracy (k=5), zero-shot text-to-image Top-1 accuracy, text-to-image
  Hit@1 / Hit@5 / Precision@10 / Recall@10 / MRR, and 3D PCA explained variance.
- Operational gates (for non-baseline neural candidates; selection inspects only
  validation and hardware evidence, never held-out test metrics):
  1. Zero candidate failures and zero validation/hardware encoding errors.
  2. Verified CUDA execution (supports_gpu=True) with finite calibrated peak GPU
     VRAM <= 8192 MiB across the stratified 32-image batch, a full production
     chunk of 2048x2048 images hitting Qwen3-VL's exact 1024-visual-token cap,
     and text encoding.
  3. Verified unload_gpu() reclamation: gpu_resident=False, finite post-unload
     PyTorch allocated & reserved VRAM <= 1.0 MiB, and (when NVML gating is
     enabled) finite positive NVML snapshot reclamation returning within +64 MiB
     of pre-load baseline.
  4. Finite GPU vs CPU agreement on the stratified 32-image + 10-prompt sample:
     identical layout_space_id and min cosine >= 0.999 for both images and texts.
  5. Finite warm in-memory single-image CPU fallback median latency
     <= 500 ms/image (evaluated with tuned CPU precision, including matched BF16).
- Smallest worthwhile quality gap to prefer a heavier/slower passing encoder:
  >= +2.00 percentage points (+200 bps) on validation 3D PCA k-NN accuracy.
- Final metrics are reported on an untouched held-out test split with zero byte
  overlap against validation.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import math
import os
import platform
import random
import shutil
import subprocess
import tarfile
import time
import urllib.request
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from itertools import batched
from pathlib import Path
from typing import Any, TypeGuard

import numpy as np
from PIL import Image

from media_index.backend import EmbeddingBackend, StubImageBackend
from media_index.protocol import DeviceUsed
from media_index.transformers_backend import (
    VISION_ONLY_PREPROCESS,
    TransformersLayoutBackend,
    _extract_feature_tensor,
    _resolve_dtype,
)

IMAGENETTE_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"
IMAGENETTE_CACHE_DIR = Path.home() / ".cache" / "media-index" / "evals" / "imagenette2-320"

IMAGENETTE_SYNSET_METADATA: dict[str, tuple[str, str]] = {
    "n01440764": ("tench", "a photo of a tench fish"),
    "n02102040": ("english_springer", "a photo of an English springer spaniel dog"),
    "n02979186": ("cassette_player", "a photo of a cassette player"),
    "n03000684": ("chain_saw", "a photo of a chainsaw"),
    "n03028079": ("church", "a photo of a church building"),
    "n03394916": ("french_horn", "a photo of a French horn"),
    "n03417042": ("garbage_truck", "a photo of a garbage truck"),
    "n03425413": ("gas_pump", "a photo of a gas pump"),
    "n03445777": ("golf_ball", "a photo of a golf ball"),
    "n03888257": ("parachute", "a photo of a parachute"),
}

IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"})

MAX_OPERATIONAL_VRAM_MIB = 8192
MAX_CPU_BATCH1_MS = 500.0
MIN_GPU_CPU_COSINE = 0.999
MIN_WORTHWHILE_ACCURACY_GAP_BPS = 200  # +2.00 percentage points
MAX_POST_UNLOAD_TORCH_MIB = 1.0
MAX_POST_UNLOAD_NVML_DRIFT_MIB = 64


@dataclass(frozen=True, slots=True)
class EvalSample:
    """One labeled image sample in a validation or held-out test split."""

    key: str
    path: Path
    class_idx: int
    class_name: str
    sha256: str


@dataclass(frozen=True, slots=True)
class DatasetSplit:
    """A stratified split of real photographic evaluation images."""

    name: str
    samples: tuple[EvalSample, ...]
    class_names: tuple[str, ...]
    class_prompts: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Pca3Frame:
    """Deterministic float64 3D PCA frame matching viewer/docs/pca.md."""

    mean: np.ndarray
    v3: np.ndarray
    rank: int
    scale: float
    explained_variance_3d: float
    fit_baseline_residual: float


@dataclass(frozen=True, slots=True)
class CandidateSpec:
    """One layout encoder configuration evaluated in the harness."""

    name: str
    kind: str  # "stub" | "transformers"
    model_id: str
    is_baseline: bool = False
    gpu_dtype: str | None = None
    cpu_dtype: str | None = None
    batch_size: int = 32


DEFAULT_CANDIDATES: tuple[CandidateSpec, ...] = (
    CandidateSpec(
        name="stub-visual-v1",
        kind="stub",
        model_id="stub-visual-v1",
        is_baseline=True,
        batch_size=32,
    ),
    CandidateSpec(
        name="siglip2-base-patch16-224-fp32",
        kind="transformers",
        model_id="google/siglip2-base-patch16-224",
        gpu_dtype="float32",
        cpu_dtype="float32",
        batch_size=32,
    ),
    CandidateSpec(
        name="siglip2-base-patch16-224-bf16",
        kind="transformers",
        model_id="google/siglip2-base-patch16-224",
        gpu_dtype="bfloat16",
        cpu_dtype="bfloat16",
        batch_size=32,
    ),
    CandidateSpec(
        name="siglip2-so400m-patch14-384-bf16",
        kind="transformers",
        model_id="google/siglip2-so400m-patch14-384",
        gpu_dtype="bfloat16",
        cpu_dtype="bfloat16",
        batch_size=16,
    ),
    CandidateSpec(
        name="qwen3-vl-embedding-2b-bf16",
        kind="transformers",
        model_id="Qwen/Qwen3-VL-Embedding-2B",
        gpu_dtype="bfloat16",
        cpu_dtype="bfloat16",
        batch_size=8,
    ),
)

VISION_ONLY_CANDIDATES: tuple[CandidateSpec, ...] = (
    CandidateSpec(
        name="dinov2-large-bf16",
        kind="transformers",
        model_id="facebook/dinov2-with-registers-large",
        gpu_dtype="bfloat16",
        cpu_dtype="bfloat16",
        batch_size=32,
    ),
    CandidateSpec(
        name="dinov3-vitb16-bf16",
        kind="transformers",
        model_id="facebook/dinov3-vitb16-pretrain-lvd1689m",
        gpu_dtype="bfloat16",
        cpu_dtype="bfloat16",
        batch_size=32,
    ),
    CandidateSpec(
        name="dinov3-vitl16-bf16",
        kind="transformers",
        model_id="facebook/dinov3-vitl16-pretrain-lvd1689m",
        gpu_dtype="bfloat16",
        cpu_dtype="bfloat16",
        batch_size=32,
    ),
    CandidateSpec(
        name="dinov3-vith16plus-bf16",
        kind="transformers",
        model_id="facebook/dinov3-vith16plus-pretrain-lvd1689m",
        gpu_dtype="bfloat16",
        cpu_dtype="bfloat16",
        batch_size=16,
    ),
    CandidateSpec(
        name="dinov3-convnext-large-bf16",
        kind="transformers",
        model_id="facebook/dinov3-convnext-large-pretrain-lvd1689m",
        gpu_dtype="bfloat16",
        cpu_dtype="bfloat16",
        batch_size=32,
    ),
    CandidateSpec(
        name="wd-eva02-large-bf16",
        kind="transformers",
        model_id="SmilingWolf/wd-eva02-large-tagger-v3",
        gpu_dtype="bfloat16",
        cpu_dtype="bfloat16",
        batch_size=32,
    ),
)

ALL_CANDIDATES: tuple[CandidateSpec, ...] = (*DEFAULT_CANDIDATES, *VISION_ONLY_CANDIDATES)


def ensure_imagenette2_320(
    cache_dir: Path = IMAGENETTE_CACHE_DIR,
    *,
    expected_sha256: str | None = None,
) -> Path:
    """Ensure fastai's Imagenette2-320 photographic dataset is cached outside the repo."""
    if (cache_dir / "train").is_dir() and (cache_dir / "val").is_dir():
        return cache_dir
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    archive = cache_dir.parent / "imagenette2-320.tgz"
    if not archive.exists():
        urllib.request.urlretrieve(IMAGENETTE_URL, archive)
    if expected_sha256 is not None:
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        if digest != expected_sha256.lower():
            archive.unlink(missing_ok=True)
            raise RuntimeError(
                f"Imagenette archive SHA-256 mismatch: expected {expected_sha256}, got {digest}"
            )
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(path=cache_dir.parent, filter="data")
    archive.unlink(missing_ok=True)
    if not (cache_dir / "train").is_dir() or not (cache_dir / "val").is_dir():
        raise RuntimeError(f"Imagenette extraction incomplete under {cache_dir}")
    return cache_dir


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sample_class_dirs(
    split_dir: Path,
    *,
    class_dirs: Sequence[Path],
    samples_per_class: int,
    seed: int,
    exclude_hashes: set[str] | None = None,
) -> list[EvalSample]:
    rng = random.Random(seed)
    excluded = exclude_hashes or set()
    chosen: list[EvalSample] = []
    for class_idx, cdir in enumerate(class_dirs):
        raw_name = cdir.name
        display_name = IMAGENETTE_SYNSET_METADATA.get(raw_name, (raw_name, ""))[0]
        files = sorted(p for p in cdir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        rng.shuffle(files)
        picked = 0
        seen_in_class: set[str] = set()
        for path in files:
            if picked >= samples_per_class:
                break
            digest = _sha256_file(path)
            if digest in excluded or digest in seen_in_class:
                continue
            seen_in_class.add(digest)
            chosen.append(
                EvalSample(
                    key=str(path.relative_to(split_dir.parent)),
                    path=path,
                    class_idx=class_idx,
                    class_name=display_name,
                    sha256=digest,
                )
            )
            picked += 1
        if picked < samples_per_class:
            raise RuntimeError(
                f"Class {raw_name!r} under {split_dir} only had {picked} unique images "
                f"(needed {samples_per_class})"
            )
    return chosen


def load_dataset_splits(
    *,
    dataset_dir: Path | None,
    samples_per_class: int = 50,
    seed: int = 42,
) -> tuple[str, DatasetSplit, DatasetSplit]:
    """Load disjoint stratified validation and held-out test photographic splits."""
    if dataset_dir is None:
        root = ensure_imagenette2_320()
        dataset_name = "imagenette2-320"
    else:
        root = dataset_dir.expanduser().resolve()
        dataset_name = root.name

    train_dir = root / "train"
    val_dir = root / "val"
    if train_dir.is_dir() and val_dir.is_dir():
        class_dirs_val = sorted(d for d in train_dir.iterdir() if d.is_dir())
        class_dirs_test = [val_dir / d.name for d in class_dirs_val if (val_dir / d.name).is_dir()]
        if len(class_dirs_test) != len(class_dirs_val) or not class_dirs_val:
            raise RuntimeError(f"Mismatched train/val class subdirectories under {root}")
        class_names = tuple(
            IMAGENETTE_SYNSET_METADATA.get(d.name, (d.name, f"a photo of {d.name}"))[0]
            for d in class_dirs_val
        )
        class_prompts = tuple(
            IMAGENETTE_SYNSET_METADATA.get(
                d.name, (d.name, f"a photo of {d.name.replace('_', ' ')}")
            )[1]
            for d in class_dirs_val
        )
        val_samples = _sample_class_dirs(
            train_dir,
            class_dirs=class_dirs_val,
            samples_per_class=samples_per_class,
            seed=seed,
        )
        val_hashes = {s.sha256 for s in val_samples}
        test_samples = _sample_class_dirs(
            val_dir,
            class_dirs=class_dirs_test,
            samples_per_class=samples_per_class,
            seed=seed + 10_000,
            exclude_hashes=val_hashes,
        )
    else:
        class_dirs = sorted(d for d in root.iterdir() if d.is_dir())
        if len(class_dirs) < 2:
            raise RuntimeError(
                f"Dataset directory {root} must contain either train/ & val/ or >=2 class folders"
            )
        class_names = tuple(d.name for d in class_dirs)
        class_prompts = tuple(f"a photo of {d.name.replace('_', ' ')}" for d in class_dirs)
        all_samples = _sample_class_dirs(
            root,
            class_dirs=class_dirs,
            samples_per_class=samples_per_class * 2,
            seed=seed,
        )
        val_samples = []
        test_samples = []
        for cidx in range(len(class_dirs)):
            cls_items = [s for s in all_samples if s.class_idx == cidx]
            val_samples.extend(cls_items[:samples_per_class])
            test_samples.extend(cls_items[samples_per_class : samples_per_class * 2])

    overlap = {s.sha256 for s in val_samples} & {s.sha256 for s in test_samples}
    if overlap:
        raise RuntimeError(f"Detected {len(overlap)} duplicate files across val/test splits")

    return (
        dataset_name,
        DatasetSplit("val", tuple(val_samples), class_names, class_prompts),
        DatasetSplit("test", tuple(test_samples), class_names, class_prompts),
    )


def select_benchmark_samples(
    split: DatasetSplit,
    *,
    count: int = 32,
    seed: int = 42,
) -> list[EvalSample]:
    """Select a stratified multi-class benchmark sample spanning varied resolutions."""
    rng = random.Random(seed + 777)
    by_class: dict[int, list[EvalSample]] = {}
    for sample in split.samples:
        by_class.setdefault(sample.class_idx, []).append(sample)

    ordered_classes = sorted(by_class)
    for cls_idx in ordered_classes:
        rng.shuffle(by_class[cls_idx])

    selected: list[EvalSample] = []
    round_idx = 0
    while len(selected) < count:
        added_any = False
        for cls_idx in ordered_classes:
            bucket = by_class[cls_idx]
            if round_idx < len(bucket):
                selected.append(bucket[round_idx])
                added_any = True
                if len(selected) >= count:
                    break
        if not added_any:
            break
        round_idx += 1
    return selected


def _build_max_token_stress_items(count: int, *, seed: int = 42) -> list[tuple[str, bytes]]:
    """Build deterministic 2048x2048 square RGB images hitting exact 1024-token cap."""
    rng = np.random.default_rng(seed + 999)
    tile = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
    full = np.tile(tile, (16, 16, 1))  # 2048x2048 -> smart_resize -> exact 1024x1024 (1024 tokens)
    items: list[tuple[str, bytes]] = []
    for idx in range(count):
        shifted = np.roll(full, shift=idx * 17, axis=1)
        buf = io.BytesIO()
        Image.fromarray(shifted, mode="RGB").save(buf, format="JPEG", quality=85)
        items.append((f"stress_2048sq_{idx}.jpg", buf.getvalue()))
    return items


def fit_deterministic_pca_3d(vectors: np.ndarray) -> Pca3Frame:
    """Fit exact float64 thin-SVD 3D PCA matching viewer/docs/pca.md."""
    arr = np.asarray(vectors, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1:
        raise ValueError("PCA fitting requires a non-empty 2D matrix")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    v_hat = arr / np.maximum(norms, 1e-12)
    mean = v_hat.mean(axis=0)
    centered = v_hat - mean

    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    total_energy = float(np.sum(centered * centered))
    if singular_values.size == 0 or singular_values[0] <= 1e-9:
        rank = 0
        v3 = np.zeros((arr.shape[1], 0), dtype=np.float64)
        explained_3d = 0.0
    else:
        threshold = max(1e-6 * float(singular_values[0]), 1e-9)
        rank = int(np.sum(singular_values > threshold))
        k3 = min(rank, 3)
        v3 = vt[:k3, :].T.copy()
        for col_idx in range(k3):
            col = v3[:, col_idx]
            abs_col = np.abs(col)
            max_abs = float(abs_col.max())
            pivot = int(np.flatnonzero(abs_col >= max_abs - 1e-6)[0])
            if col[pivot] < 0.0:
                v3[:, col_idx] = -col
        explained_3d = (
            float(np.sum(singular_values[:k3] ** 2) / total_energy) if total_energy > 0.0 else 0.0
        )

    z = _project_raw(centered, v3)
    radii = np.linalg.norm(z, axis=1)
    r95 = float(np.quantile(radii, 0.95, method="linear"))
    scale = 1.0 if rank == 0 or r95 < 1e-9 else 12.0 / r95

    recon = np.zeros_like(centered) if v3.shape[1] == 0 else (centered @ v3) @ v3.T
    err_num = np.sum((centered - recon) ** 2, axis=1)
    err_den = np.maximum(np.sum(centered * centered, axis=1), 1e-12)
    baseline_residual = float(np.mean(err_num / err_den))

    return Pca3Frame(
        mean=mean,
        v3=v3,
        rank=rank,
        scale=scale,
        explained_variance_3d=explained_3d,
        fit_baseline_residual=baseline_residual,
    )


def _project_raw(centered: np.ndarray, v3: np.ndarray) -> np.ndarray:
    n_rows = centered.shape[0]
    out = np.zeros((n_rows, 3), dtype=np.float64)
    k = v3.shape[1]
    if k > 0:
        out[:, :k] = centered @ v3
    return out


def project_deterministic_pca_3d(frame: Pca3Frame, vectors: np.ndarray) -> np.ndarray:
    """Project vectors into an existing deterministic 3D PCA frame."""
    arr = np.asarray(vectors, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    v_hat = arr / np.maximum(norms, 1e-12)
    centered = v_hat - frame.mean
    return _project_raw(centered, frame.v3) * frame.scale


def _knn_predict_euclidean(
    train_x: np.ndarray,
    train_y: np.ndarray,
    query_x: np.ndarray,
    *,
    k: int = 5,
) -> np.ndarray:
    diffs = query_x[:, None, :] - train_x[None, :, :]
    dists = np.linalg.norm(diffs, axis=2)
    preds = np.empty(query_x.shape[0], dtype=np.int64)
    k_eff = min(k, train_x.shape[0])
    for i in range(query_x.shape[0]):
        order = np.argsort(dists[i], kind="stable")[:k_eff]
        labels = train_y[order].tolist()
        counts = Counter(labels)
        best_count = max(counts.values())
        for lbl in labels:
            if counts[lbl] == best_count:
                preds[i] = lbl
                break
    return preds


def _knn_predict_cosine(
    train_x: np.ndarray,
    train_y: np.ndarray,
    query_x: np.ndarray,
    *,
    k: int = 5,
) -> np.ndarray:
    sims = query_x @ train_x.T
    preds = np.empty(query_x.shape[0], dtype=np.int64)
    k_eff = min(k, train_x.shape[0])
    for i in range(query_x.shape[0]):
        order = np.argsort(-sims[i], kind="stable")[:k_eff]
        labels = train_y[order].tolist()
        counts = Counter(labels)
        best_count = max(counts.values())
        for lbl in labels:
            if counts[lbl] == best_count:
                preds[i] = lbl
                break
    return preds


def _euclidean_silhouette(coords: np.ndarray, labels: np.ndarray) -> float:
    n = coords.shape[0]
    unique_labels = np.unique(labels)
    if n < 3 or unique_labels.size < 2:
        return 0.0
    diffs = coords[:, None, :] - coords[None, :, :]
    dmat = np.linalg.norm(diffs, axis=2)
    sil = np.zeros(n, dtype=np.float64)
    for i in range(n):
        same_mask = labels == labels[i]
        same_count = int(np.sum(same_mask)) - 1
        if same_count <= 0:
            sil[i] = 0.0
            continue
        a_i = float(np.sum(dmat[i, same_mask])) / same_count
        b_i = math.inf
        for other in unique_labels:
            if other == labels[i]:
                continue
            other_mask = labels == other
            mean_d = float(np.mean(dmat[i, other_mask]))
            if mean_d < b_i:
                b_i = mean_d
        denom = max(a_i, b_i)
        sil[i] = 0.0 if denom < 1e-12 else (b_i - a_i) / denom
    return float(np.mean(sil))


def _stratified_folds(samples: Sequence[EvalSample], *, n_folds: int, seed: int) -> list[list[int]]:
    rng = random.Random(seed)
    by_class: dict[int, list[int]] = {}
    for idx, sample in enumerate(samples):
        by_class.setdefault(sample.class_idx, []).append(idx)
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    for cls_idx in sorted(by_class):
        idxs = list(by_class[cls_idx])
        rng.shuffle(idxs)
        for pos, sample_idx in enumerate(idxs):
            folds[pos % n_folds].append(sample_idx)
    return folds


def _summarize_folds(
    values: Sequence[float],
    *,
    overall: float | None = None,
    correct_total: int | None = None,
    n_total: int | None = None,
) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    fold_mean = float(arr.mean()) if arr.size > 0 else 0.0
    headline = fold_mean if overall is None else float(overall)
    out: dict[str, Any] = {
        "mean": round(headline, 6),
        "fold_mean": round(fold_mean, 6),
        "std": round(float(arr.std(ddof=1) if arr.size > 1 else 0.0), 6),
        "min": round(float(arr.min()) if arr.size > 0 else 0.0, 6),
        "max": round(float(arr.max()) if arr.size > 0 else 0.0, 6),
        "folds": [round(float(v), 6) for v in arr.tolist()],
    }
    if correct_total is not None and n_total is not None:
        out["correct"] = int(correct_total)
        out["total"] = int(n_total)
    return out


def evaluate_split_quality(
    *,
    split: DatasetSplit,
    vectors_by_key: dict[str, np.ndarray],
    errors_by_key: dict[str, str],
    text_vectors: np.ndarray | None,
    n_folds: int = 5,
    k_neighbors: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute leak-free 5-fold 3D PCA layout quality and optional zero-shot text retrieval."""
    samples = split.samples
    n_total = len(samples)
    valid_flags = [(s.key in vectors_by_key and s.key not in errors_by_key) for s in samples]
    n_valid = sum(valid_flags)
    n_errors = n_total - n_valid
    if text_vectors is not None:
        dim = int(text_vectors.shape[1])
    else:
        first_valid = next(
            (vectors_by_key[s.key] for s, ok in zip(samples, valid_flags, strict=True) if ok),
            None,
        )
        dim = int(first_valid.shape[0]) if first_valid is not None else 0

    all_vecs = np.zeros((n_total, dim), dtype=np.float32)
    all_labels = np.asarray([s.class_idx for s in samples], dtype=np.int64)
    for idx, sample in enumerate(samples):
        if valid_flags[idx]:
            all_vecs[idx] = vectors_by_key[sample.key]

    folds = _stratified_folds(samples, n_folds=n_folds, seed=seed)
    pca3_knn_folds: list[float] = []
    pca3_sil_folds: list[float] = []
    full_knn_folds: list[float] = []
    zs_top1_folds: list[float] = []
    pca3_correct_total = 0
    full_correct_total = 0
    zs_correct_total = 0
    sil_weighted_sum = 0.0
    evaluated_total = 0

    for fold_idx in range(n_folds):
        val_indices = folds[fold_idx]
        if not val_indices:
            continue
        evaluated_total += len(val_indices)
        train_indices = [
            i for f_i, idxs in enumerate(folds) if f_i != fold_idx for i in idxs if valid_flags[i]
        ]
        valid_val = [i for i in val_indices if valid_flags[i]]
        if not train_indices or not valid_val:
            pca3_knn_folds.append(0.0)
            pca3_sil_folds.append(0.0)
            full_knn_folds.append(0.0)
            if text_vectors is not None:
                zs_top1_folds.append(0.0)
            continue

        train_x = all_vecs[train_indices]
        train_y = all_labels[train_indices]
        frame = fit_deterministic_pca_3d(train_x)
        train_pca3 = project_deterministic_pca_3d(frame, train_x)

        val_x = all_vecs[valid_val]
        val_y = all_labels[valid_val]
        val_pca3 = project_deterministic_pca_3d(frame, val_x)

        pred_pca3 = _knn_predict_euclidean(train_pca3, train_y, val_pca3, k=k_neighbors)
        pred_full = _knn_predict_cosine(train_x, train_y, val_x, k=k_neighbors)

        c_pca3 = int(np.sum(pred_pca3 == val_y))
        c_full = int(np.sum(pred_full == val_y))
        pca3_correct_total += c_pca3
        full_correct_total += c_full

        denom = len(val_indices)
        pca3_knn_folds.append(c_pca3 / denom)
        full_knn_folds.append(c_full / denom)
        if text_vectors is not None:
            zs_logits = val_x @ text_vectors.T
            pred_zs = np.argmax(zs_logits, axis=1)
            c_zs = int(np.sum(pred_zs == val_y))
            zs_correct_total += c_zs
            zs_top1_folds.append(c_zs / denom)
        raw_sil = _euclidean_silhouette(val_pca3, val_y)
        fold_sil = raw_sil * (len(valid_val) / denom)
        pca3_sil_folds.append(fold_sil)
        sil_weighted_sum += fold_sil * denom

    denom_all = max(1, evaluated_total)
    valid_indices = [i for i, ok in enumerate(valid_flags) if ok]
    if valid_indices:
        full_frame = fit_deterministic_pca_3d(all_vecs[valid_indices])
        explained_3d = round(full_frame.explained_variance_3d, 6)
        baseline_residual = round(full_frame.fit_baseline_residual, 6)
        pca3_rank = full_frame.rank
    else:
        explained_3d = 0.0
        baseline_residual = 1.0
        pca3_rank = 0

    zero_shot_summary: dict[str, Any] | None = None
    t2i_summary: dict[str, Any] | None = None
    if text_vectors is not None:
        t2i_h1: list[float] = []
        t2i_h5: list[float] = []
        t2i_p10: list[float] = []
        t2i_r10: list[float] = []
        t2i_mrr: list[float] = []
        valid_arr = np.asarray(valid_indices, dtype=np.int64)
        valid_vecs = (
            all_vecs[valid_arr] if valid_arr.size > 0 else np.zeros((0, dim), dtype=np.float32)
        )
        valid_labels = (
            all_labels[valid_arr] if valid_arr.size > 0 else np.zeros((0,), dtype=np.int64)
        )
        img_scores_by_prompt = text_vectors @ valid_vecs.T

        for cidx in range(len(split.class_names)):
            total_class_positives = int(np.sum(all_labels == cidx))
            if valid_arr.size == 0 or total_class_positives == 0:
                t2i_h1.append(0.0)
                t2i_h5.append(0.0)
                t2i_p10.append(0.0)
                t2i_r10.append(0.0)
                t2i_mrr.append(0.0)
                continue
            ranking = np.argsort(-img_scores_by_prompt[cidx], kind="stable")
            ranked_labels = valid_labels[ranking]
            hits = np.flatnonzero(ranked_labels == cidx)
            if hits.size == 0:
                t2i_h1.append(0.0)
                t2i_h5.append(0.0)
                t2i_p10.append(0.0)
                t2i_r10.append(0.0)
                t2i_mrr.append(0.0)
                continue
            first_rank = int(hits[0]) + 1
            top10_hits = int(np.sum(ranked_labels[:10] == cidx))
            t2i_h1.append(1.0 if first_rank <= 1 else 0.0)
            t2i_h5.append(1.0 if first_rank <= 5 else 0.0)
            t2i_p10.append(top10_hits / 10.0)
            t2i_r10.append(top10_hits / total_class_positives)
            t2i_mrr.append(1.0 / first_rank)

        zero_shot_summary = _summarize_folds(
            zs_top1_folds,
            overall=zs_correct_total / denom_all,
            correct_total=zs_correct_total,
            n_total=evaluated_total,
        )
        t2i_summary = {
            "hit_at_1": round(float(np.mean(t2i_h1)), 6),
            "hit_at_5": round(float(np.mean(t2i_h5)), 6),
            "precision_at_10": round(float(np.mean(t2i_p10)), 6),
            "recall_at_10": round(float(np.mean(t2i_r10)), 6),
            "mrr": round(float(np.mean(t2i_mrr)), 6),
        }

    return {
        "split": split.name,
        "n_total": n_total,
        "n_scored": n_valid,
        "n_errors": n_errors,
        "failed": n_valid == 0,
        "n_classes": len(split.class_names),
        "n_folds": len(pca3_knn_folds),
        "k_neighbors": k_neighbors,
        "pca3_knn_acc": _summarize_folds(
            pca3_knn_folds,
            overall=pca3_correct_total / denom_all,
            correct_total=pca3_correct_total,
            n_total=evaluated_total,
        ),
        "pca3_silhouette": _summarize_folds(
            pca3_sil_folds,
            overall=sil_weighted_sum / denom_all,
        ),
        "full_knn_acc": _summarize_folds(
            full_knn_folds,
            overall=full_correct_total / denom_all,
            correct_total=full_correct_total,
            n_total=evaluated_total,
        ),
        "zero_shot_top1_acc": zero_shot_summary,
        "text_to_image": t2i_summary,
        "pca3_explained_variance": explained_3d,
        "pca3_fit_baseline_residual": baseline_residual,
        "pca3_rank": pca3_rank,
    }


def _nvidia_smi_pid_vram_mib(pid: int, *, allow_absent: bool = False) -> int | None:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    proc = subprocess.run(
        [exe, "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=3.0,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return _parse_nvidia_smi_pid_output(proc.stdout, pid, allow_absent=allow_absent)


def _parse_nvidia_smi_pid_output(
    stdout: str,
    pid: int,
    *,
    allow_absent: bool = False,
) -> int | None:
    """Parse per-PID GPU memory lines; unreadable or missing active PID returns ``None``."""
    total = 0
    matched = False
    for line in stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 2:
            continue
        try:
            row_pid = int(parts[0])
        except ValueError:
            continue
        if row_pid != pid:
            continue
        matched = True
        try:
            val = float(parts[1])
        except ValueError:
            return None
        if not math.isfinite(val) or val < 0.0:
            return None
        total += int(val)
    if not matched:
        return 0 if allow_absent else None
    return total


def _nvidia_smi_gpu_info() -> dict[str, Any]:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return {"available": False}
    proc = subprocess.run(
        [
            exe,
            "--query-gpu=name,driver_version,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=3.0,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return {"available": False}
    parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
    return {
        "available": True,
        "name": parts[0],
        "driver_version": parts[1],
        "memory_total_mib": int(float(parts[2])),
        "memory_used_mib": int(float(parts[3])),
        "memory_free_mib": int(float(parts[4])),
        "utilization_gpu_pct": float(parts[5]),
        "temperature_c": float(parts[6]),
    }


def _resolve_hf_checkpoint_revision(model_id: str) -> str | None:
    hub_dir = (
        Path.home() / ".cache" / "huggingface" / "hub" / f"models--{model_id.replace('/', '--')}"
    )
    ref_main = hub_dir / "refs" / "main"
    if ref_main.is_file():
        return ref_main.read_text(encoding="utf-8").strip() or None
    return None


def _git_status_summary() -> tuple[str | None, bool]:
    repo_root = Path(__file__).resolve().parent.parent
    sha_proc = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        timeout=2.0,
        check=False,
    )
    dirty_proc = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--porcelain"],
        capture_output=True,
        text=True,
        timeout=2.0,
        check=False,
    )
    sha = sha_proc.stdout.strip() if sha_proc.returncode == 0 else None
    dirty = bool(dirty_proc.stdout.strip()) if dirty_proc.returncode == 0 else True
    return sha, dirty


def _evaluated_source_hashes() -> dict[str, str]:
    repo_root = Path(__file__).resolve().parent.parent
    rel_paths = (
        "evals/image_layout_eval.py",
        "src/media_index/transformers_backend.py",
        "src/media_index/backend.py",
    )
    hashes: dict[str, str] = {}
    for rel in rel_paths:
        p = repo_root / rel
        if p.is_file():
            hashes[rel] = _sha256_file(p)
    return hashes


def _sync_cuda_if_needed(device: str) -> None:
    if device != "gpu":
        return
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _time_call_ms(fn: Callable[[], Any], *, sync_gpu: bool) -> tuple[float, Any]:
    if sync_gpu:
        _sync_cuda_if_needed("gpu")
    t0 = time.perf_counter()
    res = fn()
    if sync_gpu:
        _sync_cuda_if_needed("gpu")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms, res


def _timing_summary(samples_ms: Sequence[float], *, batch_size: int) -> dict[str, Any]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    per_img = arr / batch_size
    med_batch = float(np.median(arr))
    med_img = float(np.median(per_img))
    return {
        "runs": len(samples_ms),
        "batch_size": batch_size,
        "median_batch_ms": med_batch,
        "min_batch_ms": float(arr.min()),
        "max_batch_ms": float(arr.max()),
        "median_ms_per_image": med_img,
        "min_ms_per_image": float(per_img.min()),
        "max_ms_per_image": float(per_img.max()),
        "median_images_per_sec": round(1000.0 / med_img if med_img > 0 else 0.0, 2),
        "raw_batch_ms": [round(float(x), 3) for x in arr.tolist()],
    }


def _mann_whitney_p(a: Sequence[float], b: Sequence[float]) -> float | None:
    try:
        from scipy import stats
    except ModuleNotFoundError:
        return None
    res = stats.mannwhitneyu(
        list(a),
        list(b),
        alternative="two-sided",
        method=stats.PermutationMethod(),
    )
    return round(float(res.pvalue), 6)


def _profile_transformers_stages(
    backend: TransformersLayoutBackend,
    items: Sequence[tuple[str, bytes]],
    *,
    device: str,
) -> dict[str, Any]:
    """Non-reported breakdown matching production chunking to name the true limiter."""
    import torch

    sync_gpu = device == "gpu"
    t0 = time.perf_counter()
    imgs = [backend._decode_image_for_model(raw) for _, raw in items]
    decode_ms = (time.perf_counter() - t0) * 1000.0

    preprocess_ms = 0.0
    h2d_ms = 0.0
    forward_ms = 0.0
    d2h_ms = 0.0

    processor = backend._get_processor()
    target_dtype = _resolve_dtype(torch, backend.gpu_dtype if sync_gpu else backend.cpu_dtype)
    with backend._use_model("gpu" if sync_gpu else "cpu") as (model, target_device):
        for chunk in batched(imgs, backend.batch_size):
            t1 = time.perf_counter()
            if backend.family == "qwen3_vl":
                raw_inputs = backend._prepare_qwen3_vl_inputs(
                    processor, images=chunk, already_resized=True
                )
            else:
                raw_inputs = backend._prepare_pixel_images(processor, chunk)
            preprocess_ms += (time.perf_counter() - t1) * 1000.0

            if sync_gpu:
                torch.cuda.synchronize()
            t2 = time.perf_counter()
            inputs = backend._move_inputs(raw_inputs, target_device)
            if backend.family in VISION_ONLY_PREPROCESS:
                inputs["pixel_values"] = inputs["pixel_values"].to(dtype=target_dtype)
            if sync_gpu:
                torch.cuda.synchronize()
            h2d_ms += (time.perf_counter() - t2) * 1000.0

            t3 = time.perf_counter()
            with torch.inference_mode():
                if backend.family == "qwen3_vl":
                    out = model(**inputs)
                    feats = backend._pool_last_token(
                        out.last_hidden_state, inputs["attention_mask"]
                    )
                elif backend.family == "wd_tagger":
                    feats = model.forward_head(
                        model.forward_features(inputs["pixel_values"]), pre_logits=True
                    )
                elif backend.family == "dinov3_convnext":
                    out = model(pixel_values=inputs["pixel_values"])
                    feats = getattr(out, "pooler_output", None)
                    if feats is None:
                        feats = out.last_hidden_state[:, 0, :]
                elif backend.family in VISION_ONLY_PREPROCESS:
                    hidden = model(pixel_values=inputs["pixel_values"]).last_hidden_state.to(
                        dtype=torch.float32
                    )
                    first_patch = 1 + int(getattr(model.config, "num_register_tokens", 0))
                    feats = torch.cat(
                        [hidden[:, 0, :], hidden[:, first_patch:, :].mean(dim=1)], dim=1
                    )
                else:
                    feats = _extract_feature_tensor(
                        model.get_image_features(pixel_values=inputs["pixel_values"])
                    )
            if sync_gpu:
                torch.cuda.synchronize()
            forward_ms += (time.perf_counter() - t3) * 1000.0

            t4 = time.perf_counter()
            _ = feats.detach().to(device="cpu", dtype=torch.float32).numpy()
            d2h_ms += (time.perf_counter() - t4) * 1000.0

    stages = {
        "decode_pil_ms": round(decode_ms, 3),
        "preprocess_ms": round(preprocess_ms, 3),
        "h2d_ms": round(h2d_ms, 3),
        "forward_ms": round(forward_ms, 3),
        "d2h_ms": round(d2h_ms, 3),
    }
    limiter_key = max(stages, key=lambda k: stages[k])
    total = sum(stages.values())
    return {
        "device": device,
        "batch_size": len(items),
        "chunk_size": backend.batch_size,
        "stages_ms": stages,
        "limiter": limiter_key,
        "limiter_share_pct": round((stages[limiter_key] / total * 100.0) if total > 0 else 0.0, 1),
    }


def _ceil_to_256(mib: float) -> int:
    return int(math.ceil(max(0.0, mib) / 256.0) * 256)


def _timed_cpu_batch(
    backend: EmbeddingBackend,
    items: list[tuple[str, bytes]],
    *,
    spec_name: str,
    warmup_runs: int,
    timed_runs: int,
) -> dict[str, Any]:
    for _ in range(warmup_runs):
        vecs, errs = backend.encode_image_bytes(items, device="cpu")
        if errs or len(vecs) != len(items):
            raise RuntimeError(f"CPU warmup error for {spec_name}: {errs}")
    times: list[float] = []
    for _ in range(timed_runs):
        dt_ms, (vecs, errs) = _time_call_ms(
            lambda: backend.encode_image_bytes(items, device="cpu"), sync_gpu=False
        )
        if errs or len(vecs) != len(items):
            raise RuntimeError(f"CPU timed error for {spec_name}: {errs}")
        times.append(dt_ms)
    return _timing_summary(times, batch_size=len(items))


def benchmark_candidate_hardware(
    spec: CandidateSpec,
    backend: EmbeddingBackend,
    *,
    bench_items: Sequence[tuple[str, bytes]],
    stress_items: Sequence[tuple[str, bytes]],
    prompts: Sequence[str],
    warmup_runs: int = 2,
    timed_runs: int = 7,
) -> dict[str, Any]:
    """Measure per-workload peak VRAM, unload reclamation, agreement, and ABBA latencies."""
    items_32 = list(bench_items[:32])
    items_4 = list(bench_items[:4])
    items_1 = list(bench_items[:1])
    pid = os.getpid()

    if not backend.supports_gpu:
        return {
            "supports_gpu": False,
            "vram": {
                "torch_peak_allocated_mib": 0.0,
                "torch_peak_reserved_mib": 0.0,
                "torch_post_unload_allocated_mib": 0.0,
                "torch_post_unload_reserved_mib": 0.0,
                "nvml_pid_before_snapshot_mib": 0,
                "nvml_pid_post_encode_snapshot_mib": 0,
                "nvml_pid_post_unload_snapshot_mib": 0,
                "nvml_reclaimed_snapshot_mib": 0,
                "per_workload_peaks": {},
                "gpu_resident_after_unload": False,
                "recommended_peak_vram_mib": 0,
            },
            "gpu_cpu_agreement": None,
            "batch_32_gpu": None,
            "batch_32_cpu": _timed_cpu_batch(
                backend,
                items_32,
                spec_name=spec.name,
                warmup_runs=warmup_runs,
                timed_runs=timed_runs,
            ),
            "batch_4": {
                "gpu": None,
                "cpu": _timed_cpu_batch(
                    backend,
                    items_4,
                    spec_name=spec.name,
                    warmup_runs=warmup_runs,
                    timed_runs=timed_runs,
                ),
                "p_value": None,
            },
            "batch_1": {
                "gpu": None,
                "cpu": _timed_cpu_batch(
                    backend,
                    items_1,
                    spec_name=spec.name,
                    warmup_runs=warmup_runs,
                    timed_runs=timed_runs,
                ),
                "p_value": None,
            },
            "profiler": {
                "cpu_batch_1": {"limiter": "pillow_resize_and_numpy_patch_stats"},
            },
        }

    import torch

    # 1. Measure per-workload peak GPU VRAM:
    #    (a) stratified 32-image real batch,
    #    (b) full production chunk of 2048x2048 square images hitting exact 1024-token cap,
    #    (c) text prompt batch.
    backend.unload_gpu()
    gc.collect()
    torch.cuda.empty_cache()
    nvml_before = _nvidia_smi_pid_vram_mib(pid, allow_absent=True)

    torch.cuda.reset_peak_memory_stats()
    gpu_vecs_32, gpu_errs_32 = backend.encode_image_bytes(items_32, device="gpu")
    torch.cuda.synchronize()
    if gpu_errs_32 or len(gpu_vecs_32) != len(items_32):
        raise RuntimeError(f"GPU benchmark encode errors for {spec.name}: {gpu_errs_32}")
    strat_peak_alloc = torch.cuda.max_memory_allocated() / (1024 * 1024)
    strat_peak_res = torch.cuda.max_memory_reserved() / (1024 * 1024)
    nvml_snap_32 = _nvidia_smi_pid_vram_mib(pid, allow_absent=False)

    supports_text = bool(getattr(backend, "supports_text", True))

    torch.cuda.reset_peak_memory_stats()
    stress_vecs, stress_errs = backend.encode_image_bytes(stress_items, device="gpu")
    torch.cuda.synchronize()
    if stress_errs or len(stress_vecs) != len(stress_items):
        raise RuntimeError(f"GPU max-token VRAM stress errors for {spec.name}: {stress_errs}")
    stress_peak_alloc = torch.cuda.max_memory_allocated() / (1024 * 1024)
    stress_peak_res = torch.cuda.max_memory_reserved() / (1024 * 1024)
    nvml_snap_stress = _nvidia_smi_pid_vram_mib(pid, allow_absent=False)

    gpu_texts: np.ndarray | None = None
    txt_peak_alloc = 0.0
    txt_peak_res = 0.0
    nvml_snap_txt: int | None = None
    if supports_text:
        torch.cuda.reset_peak_memory_stats()
        gpu_texts = backend.encode_texts(prompts, device="gpu")
        torch.cuda.synchronize()
        txt_peak_alloc = torch.cuda.max_memory_allocated() / (1024 * 1024)
        txt_peak_res = torch.cuda.max_memory_reserved() / (1024 * 1024)
        nvml_snap_txt = _nvidia_smi_pid_vram_mib(pid, allow_absent=False)

    peak_alloc_mib = max(strat_peak_alloc, stress_peak_alloc, txt_peak_alloc)
    peak_reserved_mib = max(strat_peak_res, stress_peak_res, txt_peak_res)
    nvml_snaps = [v for v in (nvml_snap_32, nvml_snap_stress, nvml_snap_txt) if v is not None]
    nvml_post_encode = max(nvml_snaps) if nvml_snaps else None

    per_workload_peaks: dict[str, Any] = {
        "stratified_32": {
            "batch_size": len(items_32),
            "torch_peak_allocated_mib": round(strat_peak_alloc, 1),
            "torch_peak_reserved_mib": round(strat_peak_res, 1),
            "nvml_snapshot_mib": nvml_snap_32,
        },
        "stress_max_tokens_2048sq": {
            "batch_size": len(stress_items),
            "image_size": [2048, 2048],
            "torch_peak_allocated_mib": round(stress_peak_alloc, 1),
            "torch_peak_reserved_mib": round(stress_peak_res, 1),
            "nvml_snapshot_mib": nvml_snap_stress,
        },
    }
    if supports_text:
        per_workload_peaks["texts"] = {
            "n_texts": len(prompts),
            "torch_peak_allocated_mib": round(txt_peak_alloc, 1),
            "torch_peak_reserved_mib": round(txt_peak_res, 1),
            "nvml_snapshot_mib": nvml_snap_txt,
        }

    # 2. Measure GPU vs CPU agreement on identical bytes (and texts when supported).
    cpu_vecs_32, cpu_errs_32 = backend.encode_image_bytes(items_32, device="cpu")
    if cpu_errs_32 or len(cpu_vecs_32) != len(items_32):
        raise RuntimeError(f"CPU benchmark encode errors for {spec.name}: {cpu_errs_32}")

    img_cosines = [float(np.dot(gpu_vecs_32[k], cpu_vecs_32[k])) for k, _ in items_32]
    img_diffs = [float(np.max(np.abs(gpu_vecs_32[k] - cpu_vecs_32[k]))) for k, _ in items_32]

    # Python min()/max() can silently ignore NaN when a finite value precedes it;
    # validate every element explicitly so any non-finite vector fails the gate.
    img_all_finite = (
        bool(img_cosines)
        and all(math.isfinite(x) for x in img_cosines)
        and all(math.isfinite(x) for x in img_diffs)
    )
    txt_cosines: list[float] = []
    txt_diff_val = 0.0
    txt_all_finite = True
    if supports_text:
        assert gpu_texts is not None
        cpu_texts = backend.encode_texts(prompts, device="cpu")
        txt_cosines = [float(np.dot(gpu_texts[i], cpu_texts[i])) for i in range(len(prompts))]
        txt_diff_val = float(np.max(np.abs(gpu_texts - cpu_texts))) if len(prompts) > 0 else 0.0
        txt_all_finite = (
            bool(txt_cosines)
            and all(math.isfinite(x) for x in txt_cosines)
            and math.isfinite(txt_diff_val)
        )

    agreement = {
        "layout_space_id": backend.layout_space_id("mean"),
        "supports_text": supports_text,
        "n_images": len(items_32),
        "n_texts": len(prompts) if supports_text else 0,
        "all_finite": img_all_finite and txt_all_finite,
        # Keep unrounded floats so threshold comparisons never admit 0.9989997 as 0.999,
        # and emit None (JSON null) rather than NaN for strict RFC 8259 JSON validity.
        "image_min_cosine": float(min(img_cosines)) if img_all_finite else None,
        "image_median_cosine": float(np.median(img_cosines)) if img_all_finite else None,
        "image_max_abs_diff": float(max(img_diffs)) if img_all_finite else None,
        "text_min_cosine": float(min(txt_cosines)) if (supports_text and txt_all_finite) else None,
        "text_max_abs_diff": float(txt_diff_val) if (supports_text and txt_all_finite) else None,
    }

    # 3. GPU batch-32 throughput (discard warmup, timed_runs with CUDA sync).
    for _ in range(warmup_runs):
        vecs, errs = backend.encode_image_bytes(items_32, device="gpu")
        if errs or len(vecs) != len(items_32):
            raise RuntimeError(f"Batch-32 warmup error for {spec.name}: {errs}")
    batch_32_gpu_ms: list[float] = []
    for _ in range(timed_runs):
        dt_ms, (vecs, errs) = _time_call_ms(
            lambda: backend.encode_image_bytes(items_32, device="gpu"),
            sync_gpu=True,
        )
        if errs or len(vecs) != len(items_32):
            raise RuntimeError(f"Batch-32 timed error for {spec.name}: {errs}")
        batch_32_gpu_ms.append(dt_ms)

    # 4. Interleaved ABBA GPU vs warm CPU latency for batch=4 and batch=1.
    def _run_abba(batch_items: list[tuple[str, bytes]]) -> tuple[list[float], list[float]]:
        for _ in range(warmup_runs):
            vg, eg = backend.encode_image_bytes(batch_items, device="gpu")
            vc, ec = backend.encode_image_bytes(batch_items, device="cpu")
            if eg or ec or len(vg) != len(batch_items) or len(vc) != len(batch_items):
                raise RuntimeError(f"ABBA warmup error for {spec.name}: gpu={eg} cpu={ec}")
        gpu_times: list[float] = []
        cpu_times: list[float] = []
        for idx in range(timed_runs):
            order: tuple[DeviceUsed, DeviceUsed] = (
                ("gpu", "cpu") if (idx % 2 == 0) else ("cpu", "gpu")
            )
            for dev in order:

                def _call_one(target_dev: DeviceUsed = dev) -> Any:
                    return backend.encode_image_bytes(batch_items, device=target_dev)

                dt_ms, (vecs, errs) = _time_call_ms(_call_one, sync_gpu=(dev == "gpu"))
                if errs or len(vecs) != len(batch_items):
                    raise RuntimeError(f"Timed {dev} error for {spec.name}: {errs}")
                if dev == "gpu":
                    gpu_times.append(dt_ms)
                else:
                    cpu_times.append(dt_ms)
        return gpu_times, cpu_times

    b4_gpu_ms, b4_cpu_ms = _run_abba(items_4)
    b1_gpu_ms, b1_cpu_ms = _run_abba(items_1)

    # 5. Separate non-reported stage profiler (chunked identically to production).
    profiler: dict[str, Any] = {}
    if isinstance(backend, TransformersLayoutBackend):
        profiler["gpu_batch_32"] = _profile_transformers_stages(backend, items_32, device="gpu")
        profiler["gpu_batch_1"] = _profile_transformers_stages(backend, items_1, device="gpu")
        profiler["cpu_batch_1"] = _profile_transformers_stages(backend, items_1, device="cpu")

    # 6. Verify real unload_gpu() memory reclamation.
    backend.unload_gpu()
    torch.cuda.synchronize()
    post_unload_alloc_mib = torch.cuda.memory_allocated() / (1024 * 1024)
    post_unload_reserved_mib = torch.cuda.memory_reserved() / (1024 * 1024)
    nvml_post_unload = _nvidia_smi_pid_vram_mib(pid, allow_absent=True)

    recommended_vram = _ceil_to_256(max(peak_reserved_mib, float(nvml_post_encode or 0)) + 256.0)

    return {
        "supports_gpu": True,
        "vram": {
            "torch_peak_allocated_mib": round(peak_alloc_mib, 1),
            "torch_peak_reserved_mib": round(peak_reserved_mib, 1),
            "torch_post_unload_allocated_mib": round(post_unload_alloc_mib, 1),
            "torch_post_unload_reserved_mib": round(post_unload_reserved_mib, 1),
            "nvml_pid_before_snapshot_mib": nvml_before,
            "nvml_pid_post_encode_snapshot_mib": nvml_post_encode,
            "nvml_pid_post_unload_snapshot_mib": nvml_post_unload,
            "nvml_reclaimed_snapshot_mib": (
                None
                if nvml_post_encode is None or nvml_post_unload is None
                else nvml_post_encode - nvml_post_unload
            ),
            "per_workload_peaks": per_workload_peaks,
            "gpu_resident_after_unload": backend.gpu_resident,
            "recommended_peak_vram_mib": recommended_vram,
        },
        "gpu_cpu_agreement": agreement,
        "batch_32_gpu": _timing_summary(batch_32_gpu_ms, batch_size=len(items_32)),
        "batch_4": {
            "gpu": _timing_summary(b4_gpu_ms, batch_size=len(items_4)),
            "cpu": _timing_summary(b4_cpu_ms, batch_size=len(items_4)),
            "p_value": _mann_whitney_p(b4_gpu_ms, b4_cpu_ms),
        },
        "batch_1": {
            "gpu": _timing_summary(b1_gpu_ms, batch_size=len(items_1)),
            "cpu": _timing_summary(b1_cpu_ms, batch_size=len(items_1)),
            "p_value": _mann_whitney_p(b1_gpu_ms, b1_cpu_ms),
        },
        "profiler": profiler,
    }


def _load_split_bytes(split: DatasetSplit) -> list[tuple[str, bytes]]:
    return [(sample.key, sample.path.read_bytes()) for sample in split.samples]


def _make_candidate_backend(spec: CandidateSpec) -> EmbeddingBackend:
    if spec.kind == "stub":
        return StubImageBackend(model_id=spec.model_id, simulate_gpu=False)
    return TransformersLayoutBackend(
        model_id=spec.model_id,
        gpu_dtype=spec.gpu_dtype,  # type: ignore[arg-type]
        cpu_dtype=spec.cpu_dtype,  # type: ignore[arg-type]
        batch_size=spec.batch_size,
        local_files_only=False,
    )


def _is_finite_number(value: Any) -> TypeGuard[int | float]:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def select_winner(
    results: Sequence[dict[str, Any]],
    *,
    require_nvml: bool = True,
) -> dict[str, Any]:
    """Apply finite operational gates and validation-only selection without touching test."""
    passing: list[dict[str, Any]] = []
    gate_notes: dict[str, list[str]] = {}

    for rec in results:
        name = rec["candidate"]["name"]
        reasons: list[str] = []
        is_baseline = bool(rec["candidate"]["is_baseline"])
        if is_baseline:
            reasons.append("trivial baseline (reference only)")
        if rec.get("failed", False):
            stage = rec.get("failure_stage", "unknown")
            reasons.append(f"candidate failed at {stage}: {rec.get('error', 'unknown error')}")
            gate_notes[name] = reasons
            continue

        val = rec.get("val")
        hw = rec.get("hardware")
        if not isinstance(val, dict) or not isinstance(hw, dict):
            reasons.append("missing validation or hardware metrics")
            gate_notes[name] = reasons
            continue

        val_errs = int(val.get("n_errors", 0))
        if val_errs > 0 or val.get("failed", False):
            reasons.append(f"validation encoding errors > 0 (val={val_errs})")
        val_acc_raw = val.get("pca3_knn_acc", {}).get("mean")
        if not _is_finite_number(val_acc_raw):
            reasons.append(f"non-finite validation 3D PCA k-NN accuracy ({val_acc_raw})")

        vram = hw.get("vram") or {}
        if not is_baseline:
            if not hw.get("supports_gpu"):
                reasons.append("missing GPU execution evidence (supports_gpu=False)")
            else:
                rec_vram_raw = vram.get("recommended_peak_vram_mib")
                if not _is_finite_number(rec_vram_raw) or float(rec_vram_raw) <= 0:
                    reasons.append(f"invalid recommended peak VRAM ({rec_vram_raw} MiB)")
                elif float(rec_vram_raw) > MAX_OPERATIONAL_VRAM_MIB:
                    reasons.append(
                        f"recommended peak VRAM {rec_vram_raw} MiB > {MAX_OPERATIONAL_VRAM_MIB} MiB"
                    )
                if vram.get("gpu_resident_after_unload", True):
                    reasons.append("gpu_resident remained True after unload_gpu()")

                post_alloc = vram.get("torch_post_unload_allocated_mib")
                post_res = vram.get("torch_post_unload_reserved_mib")
                if (
                    not _is_finite_number(post_alloc)
                    or not _is_finite_number(post_res)
                    or float(post_alloc) > MAX_POST_UNLOAD_TORCH_MIB
                    or float(post_res) > MAX_POST_UNLOAD_TORCH_MIB
                ):
                    reasons.append(
                        f"post-unload CUDA memory invalid or not reclaimed "
                        f"(alloc={post_alloc} MiB, reserved={post_res} MiB)"
                    )

                agr_raw = hw.get("gpu_cpu_agreement")
                supports_text = bool(
                    rec.get(
                        "supports_text",
                        agr_raw.get("supports_text", True) if isinstance(agr_raw, dict) else True,
                    )
                )
                nvml_before = vram.get("nvml_pid_before_snapshot_mib")
                nvml_post_enc = vram.get("nvml_pid_post_encode_snapshot_mib")
                nvml_post_un = vram.get("nvml_pid_post_unload_snapshot_mib")
                nvml_reclaimed = vram.get("nvml_reclaimed_snapshot_mib")
                per_wl = vram.get("per_workload_peaks")
                required_workloads: tuple[str, ...] = (
                    ("stratified_32", "stress_max_tokens_2048sq", "texts")
                    if supports_text
                    else ("stratified_32", "stress_max_tokens_2048sq")
                )
                workloads_have_nvml = isinstance(per_wl, dict) and all(
                    isinstance(per_wl.get(wl), dict)
                    and _is_finite_number(per_wl[wl].get("nvml_snapshot_mib"))
                    and float(per_wl[wl]["nvml_snapshot_mib"]) > 0.0
                    for wl in required_workloads
                )
                if (
                    _is_finite_number(nvml_before)
                    and _is_finite_number(nvml_post_enc)
                    and _is_finite_number(nvml_post_un)
                    and _is_finite_number(nvml_reclaimed)
                ):
                    if require_nvml and not workloads_have_nvml:
                        reasons.append(
                            "missing or non-finite NVML VRAM snapshot evidence "
                            "(aggregate or per-workload)"
                        )
                    else:
                        if float(nvml_reclaimed) <= 0:
                            reasons.append(
                                f"NVML snapshot showed no VRAM reclamation ({nvml_reclaimed} MiB)"
                            )
                        if (
                            float(nvml_post_un)
                            > float(nvml_before) + MAX_POST_UNLOAD_NVML_DRIFT_MIB
                        ):
                            reasons.append(
                                f"NVML post-unload snapshot {nvml_post_un} MiB exceeded baseline "
                                f"{nvml_before} MiB + {MAX_POST_UNLOAD_NVML_DRIFT_MIB} MiB"
                            )
                elif require_nvml:
                    reasons.append(
                        "missing or non-finite NVML VRAM snapshot evidence "
                        "(aggregate or per-workload)"
                    )

                agr = agr_raw
                if not isinstance(agr, dict):
                    reasons.append("missing GPU/CPU agreement check")
                else:
                    if agr.get("all_finite") is False:
                        reasons.append("non-finite GPU/CPU agreement vector(s)")
                    img_cos = agr.get("image_min_cosine")
                    img_med = agr.get("image_median_cosine", img_cos)
                    img_diff = agr.get("image_max_abs_diff", 0.0)
                    txt_cos = agr.get("text_min_cosine")
                    txt_diff = agr.get("text_max_abs_diff", 0.0)
                    if (
                        not _is_finite_number(img_cos)
                        or not _is_finite_number(img_med)
                        or not _is_finite_number(img_diff)
                        or float(img_cos) < MIN_GPU_CPU_COSINE
                    ):
                        reasons.append(f"GPU/CPU image min cosine {img_cos} < {MIN_GPU_CPU_COSINE}")
                    if supports_text and (
                        not _is_finite_number(txt_cos)
                        or not _is_finite_number(txt_diff)
                        or float(txt_cos) < MIN_GPU_CPU_COSINE
                    ):
                        reasons.append(f"GPU/CPU text min cosine {txt_cos} < {MIN_GPU_CPU_COSINE}")

        cpu_b1 = (hw.get("batch_1") or {}).get("cpu", {}).get("median_ms_per_image")
        if not _is_finite_number(cpu_b1):
            reasons.append(f"missing or non-finite warm CPU batch=1 latency ({cpu_b1})")
        elif float(cpu_b1) > MAX_CPU_BATCH1_MS:
            reasons.append(
                f"warm CPU batch=1 median {float(cpu_b1):.1f} ms > {MAX_CPU_BATCH1_MS:.0f} ms gate"
            )

        gate_notes[name] = reasons
        if not reasons:
            passing.append(rec)

    nvml_mode = "required" if require_nvml else "torch_only_fallback"
    if not passing:
        return {
            "winner": None,
            "winner_model_id": None,
            "winner_supports_text": None,
            "winner_gpu_dtype": None,
            "winner_cpu_dtype": None,
            "winner_recommended_peak_vram_mib": None,
            "nvml_gating": nvml_mode,
            "reason": "No candidate passed all operational gates.",
            "gate_notes": gate_notes,
        }

    # Order passing candidates fastest warm CPU fallback first, then lowest VRAM.
    # Prefer a heavier/slower passing configuration ONLY when validation 3D PCA k-NN
    # accuracy improves by >= +2.00 pp (+200 bps exact integer comparison).
    passing_by_speed = sorted(
        passing,
        key=lambda r: (
            float(r["hardware"]["batch_1"]["cpu"]["median_ms_per_image"]),
            int(r["hardware"]["vram"]["recommended_peak_vram_mib"]),
            r["candidate"]["name"],
        ),
    )
    fastest_passing = passing_by_speed[0]
    chosen = fastest_passing
    for cand in passing_by_speed[1:]:
        chosen_bps = round(float(chosen["val"]["pca3_knn_acc"]["mean"]) * 10_000)
        cand_bps = round(float(cand["val"]["pca3_knn_acc"]["mean"]) * 10_000)
        if cand_bps - chosen_bps >= MIN_WORTHWHILE_ACCURACY_GAP_BPS:
            chosen = cand

    paired_deltas_pp: list[float] | None = None
    provisional_heavier_default = False
    if chosen["candidate"]["name"] != fastest_passing["candidate"]["name"]:
        c_folds = chosen["val"]["pca3_knn_acc"].get("folds", [])
        f_folds = fastest_passing["val"]["pca3_knn_acc"].get("folds", [])
        if len(c_folds) == len(f_folds) and c_folds:
            paired_deltas_pp = [
                round((float(a) - float(b)) * 100.0, 2)
                for a, b in zip(c_folds, f_folds, strict=True)
            ]
            # Mark heavier default provisional when paired fold deltas cross zero.
            if any(d <= 0.0 for d in paired_deltas_pp):
                provisional_heavier_default = True

    return {
        "winner": chosen["candidate"]["name"],
        "winner_model_id": chosen["candidate"]["model_id"],
        "winner_supports_text": bool(chosen.get("supports_text", True)),
        "winner_gpu_dtype": chosen.get("runtime", {}).get("gpu_dtype"),
        "winner_cpu_dtype": chosen.get("runtime", {}).get("cpu_dtype"),
        "winner_recommended_peak_vram_mib": chosen["hardware"]["vram"]["recommended_peak_vram_mib"],
        "fastest_passing_candidate": fastest_passing["candidate"]["name"],
        "paired_val_fold_deltas_pp": paired_deltas_pp,
        "provisional_heavier_default": provisional_heavier_default,
        "nvml_gating": nvml_mode,
        "selection_objective": "val.pca3_knn_acc.mean (k=5, example-aggregated 5-fold 3D PCA)",
        "min_worthwhile_gap_bps": MIN_WORTHWHILE_ACCURACY_GAP_BPS,
        "gate_notes": gate_notes,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    """Format a concise, evidence-backed Markdown summary for evals/results/."""
    env = report["environment"]
    sel = report["selection"]
    ds = report["dataset"]
    bench_cfg = report["benchmark_config"]
    gpu_name = env["gpu"].get("name", "CPU")
    driver = env["gpu"].get("driver_version", "n/a")
    bench_classes = len({item["class_name"] for item in ds.get("benchmark_sample", [])})
    lines = [
        "# Image-Layout PCA Evaluation & CPU/GPU Latency Benchmark (`media-index#6`)",
        "",
        "## Selection Protocol & Environment",
        (
            f"- **Dataset:** `{ds['name']}` ({ds['val_size']} validation images across "
            f"{ds['n_classes']} classes from `train/`, {ds['test_size']} disjoint held-out "
            f"test images from `val/`, 0 duplicate byte overlaps, seed `{ds['seed']}`)."
        ),
        (
            f"- **Hardware benchmark workload:** Stratified 32-image sample spanning "
            f"{bench_classes}/{ds['n_classes']} classes (batch-4 spans 4 distinct classes), "
            "plus a full production chunk of `2048x2048` square images hitting Qwen3-VL's "
            "exact 1024-visual-token cap for peak VRAM calibration."
        ),
        (
            "- **Primary selection objective (validation only):** 5-fold stratified 3D PCA k-NN "
            "example-aggregated accuracy (`k=5`, exact float64 thin SVD matching "
            "`viewer/docs/pca.md`, fitted on training folds only). Held-out test metrics are "
            "reported only after selection."
        ),
        (
            f"- **Operational gates:** 0 validation/hardware errors, verified GPU execution with "
            f"finite calibrated peak VRAM `<= {MAX_OPERATIONAL_VRAM_MIB} MiB`, verified "
            f"`unload_gpu()` reclamation (`<= {MAX_POST_UNLOAD_TORCH_MIB:.0f} MiB` Torch "
            f"post-unload and NVML gating `{sel.get('nvml_gating', 'required')}`), finite GPU vs "
            f"CPU image min cosine `>= {MIN_GPU_CPU_COSINE}` (plus text min cosine "
            f"`>= {MIN_GPU_CPU_COSINE}` for text-capable models), and finite warm in-memory "
            f"CPU batch-1 median latency `<= {MAX_CPU_BATCH1_MS:.0f} ms/image`."
        ),
        (
            f"- **Minimum worthwhile gap for a heavier/slower configuration:** "
            f"`+{MIN_WORTHWHILE_ACCURACY_GAP_BPS / 100:.2f} pp` "
            f"(`{MIN_WORTHWHILE_ACCURACY_GAP_BPS}` bps) on validation 3D PCA k-NN accuracy."
        ),
        (
            f"- **Hardware:** `{gpu_name}` (driver `{driver}`), `{env['cpu_cores']}` CPU cores / "
            f"`{env.get('torch_num_threads', 'n/a')}` PyTorch CPU threads (host load avg "
            f"`{env['load_avg_1m_5m_15m']}`; GPU vs CPU runs interleaved ABBA to share host "
            f"noise), PyTorch `{env['torch_version']}`, "
            f"Transformers `{env['transformers_version']}`."
        ),
        "",
        "## Selection Decision",
        (
            f"- **Winner:** `{sel['winner_model_id']}` (`{sel['winner']}`, "
            f"`gpu={sel.get('winner_gpu_dtype')}`, `cpu={sel.get('winner_cpu_dtype')}`), "
            f"calibrated `peak_vram_mib = {sel['winner_recommended_peak_vram_mib']} MiB`."
        ),
    ]
    if sel.get("winner_supports_text") is False:
        lines.append(
            "- **Modality note:** Winner is vision-only (no text tower); text search and "
            "text axes are unavailable in this space alone."
        )
    if sel.get("provisional_heavier_default"):
        deltas = sel.get("paired_val_fold_deltas_pp")
        fastest = sel.get("fastest_passing_candidate")
        lines.append(
            f"- **Statistical qualification (provisional):** `{sel['winner']}` cleared the "
            f"point-estimate `+{MIN_WORTHWHILE_ACCURACY_GAP_BPS / 100:.2f} pp` validation rule "
            f"over `{fastest}`, but paired 5-fold validation deltas were `{deltas}` pp (crossing "
            "zero). Treat the heavier default as provisional pending a prospectively sized "
            "paired confirmation on the target catalog in `poipoi300/media-index#2`; "
            f"`{fastest}` remains selectable via `--model`."
        )
    lines.extend(
        [
            "",
            "## Quality Comparison - Validation Split (Model Selection)",
            "",
            (
                "| Candidate | Dtypes (GPU/CPU) | Dim | Val 3D PCA k-NN "
                "(overall, fold std [range]) | Val 3D Silhouette | Val Full-D k-NN | "
                "Val Zero-Shot Top-1 | Val T2I MRR | Gates |"
            ),
            "|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for rec in report["candidates"]:
        c = rec["candidate"]
        rt = rec.get("runtime") or {}
        dt_str = f"{rt.get('gpu_dtype') or '-'}/{rt.get('cpu_dtype') or 'fp32'}"
        notes = sel["gate_notes"].get(c["name"], [])
        gate_str = "PASS" if not notes else "; ".join(notes)
        if rec.get("failed"):
            lines.append(
                f"| `{c['name']}` | {dt_str} | {rec.get('dim', '-')} | FAILED | - | - | - | - | "
                f"{gate_str} |"
            )
            continue
        v = rec["val"]
        k3 = v["pca3_knn_acc"]
        sil = v["pca3_silhouette"]
        kf = v["full_knn_acc"]
        zs = v["zero_shot_top1_acc"]
        t2i = v["text_to_image"]
        k3_str = (
            f"{k3['mean'] * 100:.1f}% +/- {k3['std'] * 100:.1f}% "
            f"[{k3['min'] * 100:.1f}-{k3['max'] * 100:.1f}%]"
        )
        zs_str = f"{zs['mean'] * 100:.1f}%" if isinstance(zs, dict) else "n/a"
        mrr_str = f"{t2i['mrr']:.3f}" if isinstance(t2i, dict) else "n/a"
        lines.append(
            f"| `{c['name']}` | {dt_str} | {rec['dim']} | {k3_str} | "
            f"{sil['mean']:.3f} +/- {sil['std']:.3f} | "
            f"{kf['mean'] * 100:.1f}% | {zs_str} | "
            f"{mrr_str} | {gate_str} |"
        )

    lines.extend(
        [
            "",
            "## Final Quality - Untouched Held-Out Test Split",
            "",
            (
                "| Candidate | Errors | Test 3D PCA k-NN (overall, fold std [range]) | "
                "Test 3D Silhouette | Test Full-D k-NN | Test Zero-Shot Top-1 | "
                "Test T2I Hit@1 / Hit@5 / P@10 / R@10 / MRR | 3D PCA Expl. Var |"
            ),
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for rec in report["candidates"]:
        c = rec["candidate"]
        t = rec.get("test")
        if rec.get("failed") or not isinstance(t, dict):
            lines.append(f"| `{c['name']}` | FAILED | - | - | - | - | - | - |")
            continue
        k3 = t["pca3_knn_acc"]
        sil = t["pca3_silhouette"]
        kf = t["full_knn_acc"]
        zs = t["zero_shot_top1_acc"]
        t2i = t["text_to_image"]
        k3_str = (
            f"{k3['mean'] * 100:.1f}% +/- {k3['std'] * 100:.1f}% "
            f"[{k3['min'] * 100:.1f}-{k3['max'] * 100:.1f}%]"
        )
        zs_str = f"{zs['mean'] * 100:.1f}%" if isinstance(zs, dict) else "n/a"
        t2i_str = (
            f"{t2i['hit_at_1']:.2f} / {t2i['hit_at_5']:.2f} / "
            f"{t2i['precision_at_10']:.2f} / {t2i['recall_at_10']:.2f} / {t2i['mrr']:.3f}"
            if isinstance(t2i, dict)
            else "n/a"
        )
        lines.append(
            f"| `{c['name']}` | {t['n_errors']}/{t['n_total']} | {k3_str} | "
            f"{sil['mean']:.3f} +/- {sil['std']:.3f} | "
            f"{kf['mean'] * 100:.1f}% | {zs_str} | "
            f"{t2i_str} | {t['pca3_explained_variance'] * 100:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## RTX 5090 VRAM, Throughput, Warm CPU Fallback Latency & GPU/CPU Agreement",
            "",
            (
                f"Timed runs: `n={bench_cfg['timed_runs']}` per side after "
                f"`{bench_cfg['warmup_runs']}` discarded warmups; GPU vs warm in-memory CPU runs "
                "interleaved in ABBA order (image bytes already in memory, CPU weights warm in "
                "host RAM) with `torch.cuda.synchronize()` before every GPU clock read and exact "
                "two-sided Mann-Whitney U permutation tests. NVML values are per-PID post-encode "
                "and post-unload snapshots; Torch Alloc/Reserved are CUDA peak watermarks."
            ),
            "",
            (
                "| Candidate | Torch Peak Alloc / Res / NVML Snap (MiB) | Rec. Budget (MiB) | "
                "GPU Batch-32 (img/s) | Batch-4 GPU -> Warm CPU (ms/img, p) | "
                "Batch-1 GPU -> Warm CPU (ms/img, p) | GPU/CPU Min Cos (img / txt) | "
                "CPU Batch-1 Limiter |"
            ),
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for rec in report["candidates"]:
        c = rec["candidate"]
        if rec.get("failed"):
            lines.append(f"| `{c['name']}` | FAILED | - | - | - | - | - | - |")
            continue
        hw = rec["hardware"]
        vram = hw["vram"]
        if not hw["supports_gpu"]:
            b32_cpu = hw["batch_32_cpu"]["median_images_per_sec"]
            b4_cpu = hw["batch_4"]["cpu"]
            b1_cpu = hw["batch_1"]["cpu"]
            b4_rng = f"{b4_cpu['min_ms_per_image']:.2f}-{b4_cpu['max_ms_per_image']:.2f}"
            b1_rng = f"{b1_cpu['min_ms_per_image']:.2f}-{b1_cpu['max_ms_per_image']:.2f}"
            lim = hw["profiler"]["cpu_batch_1"]["limiter"]
            lines.append(
                f"| `{c['name']}` | 0 / 0 / 0 | 0 | CPU-only ({b32_cpu:.0f} img/s) | "
                f"CPU {b4_cpu['median_ms_per_image']:.2f} [{b4_rng}] | "
                f"CPU {b1_cpu['median_ms_per_image']:.2f} [{b1_rng}] | "
                f"n/a | `{lim}` |"
            )
            continue
        b32 = hw["batch_32_gpu"]
        b4g = hw["batch_4"]["gpu"]
        b4c = hw["batch_4"]["cpu"]
        b1g = hw["batch_1"]["gpu"]
        b1c = hw["batch_1"]["cpu"]
        agr = hw["gpu_cpu_agreement"]
        prof = hw["profiler"].get("cpu_batch_1", {})
        lim = f"`{prof.get('limiter', 'n/a')}` ({prof.get('limiter_share_pct', 0)}%)"
        vram_col = (
            f"{vram['torch_peak_allocated_mib']:.0f} / "
            f"{vram['torch_peak_reserved_mib']:.0f} / "
            f"{vram['nvml_pid_post_encode_snapshot_mib']}"
        )
        b32_lo = 1000.0 / b32["max_ms_per_image"]
        b32_hi = 1000.0 / b32["min_ms_per_image"]
        b4_col = (
            f"{b4g['median_ms_per_image']:.2f} -> {b4c['median_ms_per_image']:.2f} "
            f"(p={hw['batch_4']['p_value']})"
        )
        b1_col = (
            f"{b1g['median_ms_per_image']:.2f} -> {b1c['median_ms_per_image']:.2f} "
            f"(p={hw['batch_1']['p_value']})"
        )
        img_cos_str = (
            f"{agr['image_min_cosine']:.6f}"
            if _is_finite_number(agr.get("image_min_cosine"))
            else "n/a"
        )
        txt_cos_str = (
            f"{agr['text_min_cosine']:.6f}"
            if _is_finite_number(agr.get("text_min_cosine"))
            else "n/a"
        )
        lines.append(
            f"| `{c['name']}` | {vram_col} | {vram['recommended_peak_vram_mib']} | "
            f"{b32['median_images_per_sec']:.1f} [{b32_lo:.1f}-{b32_hi:.1f}] | "
            f"{b4_col} | {b1_col} | "
            f"{img_cos_str} / {txt_cos_str} | {lim} |"
        )

    lines.append("")
    return "\n".join(lines)


def run_evaluation(
    *,
    dataset_dir: Path | None = None,
    candidates: Sequence[CandidateSpec] = DEFAULT_CANDIDATES,
    samples_per_class: int = 50,
    seed: int = 42,
    warmup_runs: int = 2,
    timed_runs: int = 7,
    require_nvml: bool = True,
) -> dict[str, Any]:
    """Run the full validation + held-out test quality and hardware latency suite."""
    dataset_name, val_split, test_split = load_dataset_splits(
        dataset_dir=dataset_dir,
        samples_per_class=samples_per_class,
        seed=seed,
    )
    val_items = _load_split_bytes(val_split)

    bench_samples = select_benchmark_samples(val_split, count=32, seed=seed)
    val_bytes_by_key = dict(val_items)
    bench_items = [(s.key, val_bytes_by_key[s.key]) for s in bench_samples]
    bench_meta: list[dict[str, Any]] = []
    for sample in bench_samples:
        with Image.open(sample.path) as im:
            w, h = im.size
        bench_meta.append(
            {
                "key": sample.key,
                "class_name": sample.class_name,
                "sha256": sample.sha256,
                "width": w,
                "height": h,
            }
        )

    max_chunk = max((c.batch_size for c in candidates), default=32)
    stress_pool = _build_max_token_stress_items(max_chunk, seed=seed)

    torch_version = "not_installed"
    transformers_version = "not_installed"
    torch_num_threads: int | None = None
    try:
        import torch
        import transformers

        torch_version = str(torch.__version__)
        transformers_version = str(transformers.__version__)
        torch_num_threads = int(torch.get_num_threads())
    except ModuleNotFoundError:
        pass

    git_head, git_dirty = _git_status_summary()
    env = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu_cores": os.cpu_count() or 1,
        "torch_num_threads": torch_num_threads,
        "load_avg_1m_5m_15m": [round(x, 2) for x in os.getloadavg()],
        "torch_version": torch_version,
        "transformers_version": transformers_version,
        "git_head": git_head,
        "git_dirty": git_dirty,
        "source_sha256": _evaluated_source_hashes(),
        "gpu": _nvidia_smi_gpu_info(),
    }

    # Phase 1: Validation + hardware benchmarking + cleanup -> finalize selection BEFORE
    # reading or touching held-out test images so held-out failures can never affect selection.
    candidate_records: list[dict[str, Any]] = []
    text_vecs_by_candidate: dict[str, np.ndarray | None] = {}
    for spec in candidates:
        print(
            f"\n=== Phase 1 (Validation + Hardware): {spec.name} ({spec.model_id}, "
            f"gpu={spec.gpu_dtype}, cpu={spec.cpu_dtype}) ===",
            flush=True,
        )
        backend: EmbeddingBackend | None = None
        rec: dict[str, Any] | None = None
        stage = "init"
        try:
            backend = _make_candidate_backend(spec)
            supports_text = bool(getattr(backend, "supports_text", True))
            eval_device: DeviceUsed = "gpu" if backend.supports_gpu else "cpu"

            stage = "encode_val"
            t0 = time.perf_counter()
            val_vecs, val_errs = backend.encode_image_bytes(
                val_items, pool="mean", device=eval_device
            )
            _sync_cuda_if_needed(eval_device)
            val_encode_s = time.perf_counter() - t0

            text_vecs: np.ndarray | None = None
            if supports_text:
                stage = "encode_texts"
                text_vecs = backend.encode_texts(
                    val_split.class_prompts, pool="mean", device=eval_device
                )
                _sync_cuda_if_needed(eval_device)

            stage = "evaluate_val"
            val_metrics = evaluate_split_quality(
                split=val_split,
                vectors_by_key=val_vecs,
                errors_by_key=val_errs,
                text_vectors=text_vecs,
                seed=seed,
            )

            stage = "hardware_benchmark"
            hw_metrics = benchmark_candidate_hardware(
                spec,
                backend,
                bench_items=bench_items,
                stress_items=stress_pool[: spec.batch_size],
                prompts=val_split.class_prompts,
                warmup_runs=warmup_runs,
                timed_runs=timed_runs,
            )

            runtime_meta: dict[str, Any] = {
                "checkpoint_revision": (
                    _resolve_hf_checkpoint_revision(spec.model_id)
                    if spec.kind == "transformers"
                    else None
                ),
                "gpu_dtype": (
                    backend.gpu_dtype if isinstance(backend, TransformersLayoutBackend) else None
                ),
                "cpu_dtype": (
                    backend.cpu_dtype if isinstance(backend, TransformersLayoutBackend) else None
                ),
                "batch_size": (
                    backend.batch_size
                    if isinstance(backend, TransformersLayoutBackend)
                    else spec.batch_size
                ),
            }
            rec = {
                "candidate": asdict(spec),
                "runtime": runtime_meta,
                "supports_text": supports_text,
                "failed": False,
                "failure_stage": None,
                "error": None,
                "test_error": None,
                "test_cleanup_errors": [],
                "dim": backend.dim,
                "layout_space_id": backend.layout_space_id("mean"),
                "val_encode_seconds": round(val_encode_s, 3),
                "test_encode_seconds": None,
                "val": val_metrics,
                "test": None,
                "hardware": hw_metrics,
            }
            text_vecs_by_candidate[spec.name] = text_vecs
            print(
                f"  val pca3_knn={val_metrics['pca3_knn_acc']['mean'] * 100:.1f}% "
                f"vram_rec={hw_metrics['vram']['recommended_peak_vram_mib']} MiB "
                f"cpu_b1={hw_metrics['batch_1']['cpu']['median_ms_per_image']:.1f} ms",
                flush=True,
            )
        except Exception as exc:
            rec = {
                "candidate": asdict(spec),
                "runtime": {
                    "gpu_dtype": spec.gpu_dtype,
                    "cpu_dtype": spec.cpu_dtype,
                    "batch_size": spec.batch_size,
                },
                "supports_text": (
                    bool(getattr(backend, "supports_text", True)) if backend is not None else None
                ),
                "failed": True,
                "failure_stage": stage,
                "error": str(exc),
                "test_error": None,
                "test_cleanup_errors": [],
                "cleanup_errors": [],
                "dim": backend.dim if backend is not None else None,
                "layout_space_id": backend.layout_space_id("mean") if backend is not None else None,
                "val": None,
                "test": None,
                "hardware": None,
            }
            print(f"  FAILED at {stage}: {exc}", flush=True)
        finally:
            cleanup_errors: list[str] = []
            if backend is not None:
                try:
                    backend.unload_gpu()
                except Exception as cleanup_exc:
                    cleanup_errors.append(f"unload_gpu: {cleanup_exc}")
                if isinstance(backend, TransformersLayoutBackend):
                    try:
                        backend.unload_cpu()
                    except Exception as cleanup_exc:
                        cleanup_errors.append(f"unload_cpu: {cleanup_exc}")
            gc.collect()
            if rec is not None:
                if cleanup_errors:
                    rec.setdefault("cleanup_errors", []).extend(cleanup_errors)
                    if not rec.get("failed"):
                        rec["failed"] = True
                        rec["failure_stage"] = "cleanup"
                        rec["error"] = "; ".join(cleanup_errors)
                else:
                    rec.setdefault("cleanup_errors", [])

        assert rec is not None
        candidate_records.append(rec)

    selection = select_winner(candidate_records, require_nvml=require_nvml)

    # Phase 2: Held-out test preparation, inference, and cleanup strictly for reporting.
    # Neither held-out read failures nor post-test cleanup failures can modify ``selection``.
    test_items: list[tuple[str, bytes]] | None = None
    test_load_error: str | None = None
    try:
        test_items = _load_split_bytes(test_split)
    except Exception as load_exc:
        test_load_error = str(load_exc)

    for spec, rec in zip(candidates, candidate_records, strict=True):
        if rec.get("failed"):
            continue
        if test_items is None:
            rec["test_error"] = f"held-out test read failed: {test_load_error}"
            continue
        test_backend: EmbeddingBackend | None = None
        try:
            test_backend = _make_candidate_backend(spec)
            test_device: DeviceUsed = "gpu" if test_backend.supports_gpu else "cpu"
            t1 = time.perf_counter()
            test_vecs, test_errs = test_backend.encode_image_bytes(
                test_items, pool="mean", device=test_device
            )
            _sync_cuda_if_needed(test_device)
            rec["test_encode_seconds"] = round(time.perf_counter() - t1, 3)
            rec["test"] = evaluate_split_quality(
                split=test_split,
                vectors_by_key=test_vecs,
                errors_by_key=test_errs,
                text_vectors=text_vecs_by_candidate[spec.name],
                seed=seed + 1,
            )
            zs_test = rec["test"]["zero_shot_top1_acc"]
            zs_label = f"{zs_test['mean'] * 100:.1f}%" if isinstance(zs_test, dict) else "n/a"
            print(
                f"  [Phase 2 test] {spec.name}: "
                f"pca3_knn={rec['test']['pca3_knn_acc']['mean'] * 100:.1f}% "
                f"zs_top1={zs_label}",
                flush=True,
            )
        except Exception as test_exc:
            rec["test_error"] = str(test_exc)
            print(f"  [Phase 2 test] {spec.name}: FAILED ({test_exc})", flush=True)
        finally:
            test_cleanup: list[str] = []
            if test_backend is not None:
                try:
                    test_backend.unload_gpu()
                except Exception as cleanup_exc:
                    test_cleanup.append(f"unload_gpu: {cleanup_exc}")
                if isinstance(test_backend, TransformersLayoutBackend):
                    try:
                        test_backend.unload_cpu()
                    except Exception as cleanup_exc:
                        test_cleanup.append(f"unload_cpu: {cleanup_exc}")
            gc.collect()
            if test_cleanup:
                rec["test_cleanup_errors"] = test_cleanup
    return {
        "schema_version": 3,
        "dataset": {
            "name": dataset_name,
            "val_size": len(val_split.samples),
            "test_size": len(test_split.samples),
            "n_classes": len(val_split.class_names),
            "class_names": list(val_split.class_names),
            "class_prompts": list(val_split.class_prompts),
            "seed": seed,
            "samples_per_class": samples_per_class,
            "val_manifest_sha256": hashlib.sha256(
                "\n".join(s.sha256 for s in val_split.samples).encode("utf-8")
            ).hexdigest(),
            "test_manifest_sha256": hashlib.sha256(
                "\n".join(s.sha256 for s in test_split.samples).encode("utf-8")
            ).hexdigest(),
            "benchmark_sample": bench_meta,
        },
        "benchmark_config": {
            "warmup_runs": warmup_runs,
            "timed_runs": timed_runs,
            "require_nvml": require_nvml,
            "max_operational_vram_mib": MAX_OPERATIONAL_VRAM_MIB,
            "max_cpu_batch1_ms": MAX_CPU_BATCH1_MS,
            "min_gpu_cpu_cosine": MIN_GPU_CPU_COSINE,
            "min_worthwhile_accuracy_gap_bps": MIN_WORTHWHILE_ACCURACY_GAP_BPS,
            "max_post_unload_torch_mib": MAX_POST_UNLOAD_TORCH_MIB,
            "max_post_unload_nvml_drift_mib": MAX_POST_UNLOAD_NVML_DRIFT_MIB,
        },
        "environment": env,
        "selection": selection,
        "candidates": candidate_records,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the media-index#6 image-layout PCA & CPU/GPU VRAM latency benchmark."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Optional folder-per-class image dataset (defaults to cached Imagenette2-320).",
    )
    parser.add_argument("--samples-per-class", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup-runs", type=int, default=2)
    parser.add_argument("--timed-runs", type=int, default=7)
    parser.add_argument(
        "--allow-torch-only-vram",
        action="store_true",
        help="Allow Torch-only post-unload gating when NVML is unavailable.",
    )
    parser.add_argument(
        "--candidates",
        nargs="+",
        default=None,
        help="Optional subset of candidate names to run.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "image_layout_eval_v1.json",
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "image_layout_eval_v1.md",
    )
    args = parser.parse_args(argv)

    selected_candidates = DEFAULT_CANDIDATES
    if args.candidates:
        by_name = {c.name: c for c in ALL_CANDIDATES}
        unknown = [name for name in args.candidates if name not in by_name]
        if unknown:
            raise SystemExit(
                f"Unknown candidate(s) {unknown}. Available: {[c.name for c in ALL_CANDIDATES]}"
            )
        selected_candidates = tuple(dict.fromkeys(by_name[name] for name in args.candidates))

    report = run_evaluation(
        dataset_dir=args.dataset_dir,
        candidates=selected_candidates,
        samples_per_class=args.samples_per_class,
        seed=args.seed,
        warmup_runs=args.warmup_runs,
        timed_runs=args.timed_runs,
        require_nvml=not args.allow_torch_only_vram,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(render_markdown_report(report) + "\n", encoding="utf-8")
    print(f"\nWrote {args.out_json} and {args.out_md}", flush=True)
    print(
        f"Winner: {report['selection']['winner']} ({report['selection']['winner_model_id']})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
