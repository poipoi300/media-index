"""Reproducible multimodal retrieval & 4-way PCA layout benchmark harness for media-index#2.

Evaluates Apache-2.0 candidates (OmniEVIE-4B, WeMM-Embedding-4B, Ovis-Omni-Embedding-3B,
Qwen3-VL-Embedding-2B) on a fixed user query dataset:
  - Recall@10 and MRR (overall and per file kind)
  - Localization accuracy (page match, page bounding-box IoU, video timestamp span IoU)
  - Indexing throughput (files/s) and peak VRAM (MiB)
  - 4-way Spatial Renderer 3D PCA layout decision gate:
      (1) OmniEVIE 64D mu_avg
      (2) OmniEVIE mean-pooled high-D token vectors
      (3) MUVERA Fixed Dimensional Encoding (FDE) of OmniEVIE centroids
      (4) Single-vector baseline (WeMM-Embedding-4B)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from media_index.backend import (
    DOCUMENT_TEXT_INSTRUCTION,
    EmbeddingBackend,
    StubImageBackend,
)
from media_index.multimodal_backends import (
    MODEL_CANDIDATES,
    MultiVectorStubBackend,
    check_rtx5090_runtime,
)
from media_index.multivector import (
    MultiVectorRecord,
    ThreeStageMultiVectorIndex,
    l2_normalize_rows,
    muvera_fde,
)


@dataclass(frozen=True, slots=True)
class EvalItem:
    """One corpus item in the evaluation dataset."""

    item_id: str
    path: str
    kind: str  # "image" | "page" | "pdf" | "document" | "text" | "audio" | "video"
    category: str
    text: str = ""
    page: int | None = None
    box: tuple[float, float, float, float] | None = None
    time_range: tuple[float, float] | None = None


@dataclass(frozen=True, slots=True)
class EvalQuery:
    """One evaluation query with ground-truth relevant item IDs and optional locations."""

    query_id: str
    query: str
    kind: str
    relevant_ids: tuple[str, ...]
    target_page: int | None = None
    target_box: tuple[float, float, float, float] | None = None
    target_time_range: tuple[float, float] | None = None


@dataclass(frozen=True, slots=True)
class ModelEvalMetrics:
    """Aggregated retrieval, localization, and efficiency metrics for one model."""

    model_id: str
    representation: str
    num_items: int
    num_queries: int
    recall_at_10: float
    mrr: float
    page_accuracy: float | None
    mean_box_iou: float | None
    mean_span_iou: float | None
    throughput_files_per_sec: float
    peak_vram_mib: float
    per_kind_recall_at_10: dict[str, float]
    per_kind_mrr: dict[str, float]


@dataclass(frozen=True, slots=True)
class PcaGateResult:
    """4-way Spatial Renderer 3D PCA layout clustering comparison and decision."""

    scores: dict[str, float]
    best_omnievie_variant: str
    best_omnievie_score: float
    single_vector_baseline_score: float
    margin: float
    decision: str  # "single_model_omnievie" | "hybrid_omnievie_plus_single_vector"


def box_iou(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    """Compute intersection-over-union for two normalized ``(x0, y0, x1, y1)`` boxes."""
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 1e-12 else 0.0


def span_iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Compute temporal IoU for two ``(start_sec, end_sec)`` intervals."""
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 1e-12 else 0.0


def pca_3d_project(vectors: np.ndarray) -> np.ndarray:
    """Deterministic SVD-based 3D PCA projection matching Mixed-Media-Spatial-Renderer.

    Like the renderer's ``spatial_pca`` crate, every row is L2-normalized before centring.
    """
    mat = np.asarray(vectors, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)
    mat = mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12)
    centered = mat - mat.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    k = min(3, vt.shape[0])
    proj = centered @ vt[:k].T
    if k < 3:
        pad = np.zeros((proj.shape[0], 3 - k), dtype=np.float64)
        proj = np.concatenate([proj, pad], axis=1)
    return np.asarray(proj, dtype=np.float64)


def knn_correct_3d(
    coords_3d: np.ndarray,
    labels: Sequence[str],
    *,
    k: int = 5,
    groups: Sequence[str] | None = None,
) -> np.ndarray:
    """Per-item 3D k-NN vote correctness, optionally excluding same-group neighbors."""
    n = len(labels)
    if n < 2:
        return np.zeros(n, dtype=bool)
    eff_k = min(max(1, k), n - 1)
    diffs = coords_3d[:, None, :] - coords_3d[None, :, :]
    dists = np.sum(diffs * diffs, axis=2)
    np.fill_diagonal(dists, np.inf)
    if groups is not None:
        source_ids = np.asarray(groups)
        dists[source_ids[:, None] == source_ids[None, :]] = np.inf
    correct = np.zeros(n, dtype=bool)
    for i in range(n):
        nn = np.argsort(dists[i], kind="stable")[:eff_k]
        if groups is not None:
            nn = nn[np.isfinite(dists[i, nn])]
            if not nn.size:
                continue
        votes: dict[str, int] = defaultdict(int)
        for j in nn:
            votes[labels[int(j)]] += 1
        pred = max(sorted(votes), key=lambda lbl: votes[lbl])
        correct[i] = pred == labels[i]
    return correct


def knn_cluster_purity_3d(coords_3d: np.ndarray, labels: Sequence[str], *, k: int = 5) -> float:
    """Compute leave-one-out k-NN label purity in 3D PCA space as layout quality score."""
    if len(labels) < 2:
        return 0.0
    return float(knn_correct_3d(coords_3d, labels, k=k).mean())


def evaluate_pca_layout_gate(
    *,
    labels: Sequence[str],
    omnievie_mu_avg: np.ndarray,
    omnievie_mean_high_d: np.ndarray,
    omnievie_centroids: Sequence[np.ndarray],
    single_vector_baseline: np.ndarray,
    tolerance: float = 0.02,
) -> PcaGateResult:
    """Run the 4-way Spatial Renderer 3D PCA layout decision gate."""
    fde_mat = np.stack(
        [muvera_fde(c, num_repetitions=4, num_simhash_bits=4) for c in omnievie_centroids],
        axis=0,
    )
    variants = {
        "omnievie_64d_mu_avg": omnievie_mu_avg,
        "omnievie_mean_high_d": omnievie_mean_high_d,
        "omnievie_muvera_fde": fde_mat,
        "single_vector_baseline": single_vector_baseline,
    }
    scores = {
        name: round(knn_cluster_purity_3d(pca_3d_project(mat), labels), 6)
        for name, mat in variants.items()
    }
    omni_keys = ("omnievie_64d_mu_avg", "omnievie_mean_high_d", "omnievie_muvera_fde")
    best_omni = max(omni_keys, key=lambda key: scores[key])
    best_omni_score = scores[best_omni]
    baseline_score = scores["single_vector_baseline"]
    margin = round(best_omni_score - baseline_score, 6)
    decision = (
        "single_model_omnievie"
        if best_omni_score + tolerance >= baseline_score
        else "hybrid_omnievie_plus_single_vector"
    )
    return PcaGateResult(
        scores=scores,
        best_omnievie_variant=best_omni,
        best_omnievie_score=best_omni_score,
        single_vector_baseline_score=baseline_score,
        margin=margin,
        decision=decision,
    )


def evaluate_backend_on_dataset(
    backend: EmbeddingBackend,
    items: Sequence[EvalItem],
    queries: Sequence[EvalQuery],
    *,
    peak_vram_mib: float = 0.0,
) -> ModelEvalMetrics:
    """Benchmark one backend on corpus indexing throughput, retrieval, and localization."""
    t0 = time.perf_counter()
    encode_mv = getattr(backend, "encode_text_multi_vector", None)
    encode_q_tokens = getattr(backend, "encode_query_tokens", None)

    mv_index: ThreeStageMultiVectorIndex | None = None
    sv_matrix: np.ndarray | None = None
    item_by_id = {it.item_id: it for it in items}

    if callable(encode_mv) and callable(encode_q_tokens):
        mv_index = ThreeStageMultiVectorIndex(dim=backend.dim)
        for item in items:
            rec: MultiVectorRecord = encode_mv(item.text or item.path, device="cpu")
            mv_index.add(item.item_id, rec)
    else:
        texts = [it.text or it.path for it in items]
        sv_matrix = l2_normalize_rows(
            backend.encode_texts(texts, device="cpu", instruction=DOCUMENT_TEXT_INSTRUCTION)
        )

    elapsed = max(1e-6, time.perf_counter() - t0)
    throughput = len(items) / elapsed

    recalls: list[float] = []
    mrrs: list[float] = []
    per_kind_recalls: dict[str, list[float]] = defaultdict(list)
    per_kind_mrrs: dict[str, list[float]] = defaultdict(list)
    page_hits: list[float] = []
    box_ious: list[float] = []
    span_ious: list[float] = []

    for q in queries:
        if mv_index is not None and callable(encode_q_tokens):
            target = "video" if q.kind == "video" else "general"
            q_tok = encode_q_tokens(q.query, target=target, device="cpu")
            ranked = [uid for uid, _ in mv_index.search(q_tok, top_k=max(10, len(items)))]
        else:
            assert sv_matrix is not None
            q_vec = l2_normalize_rows(backend.encode_texts([q.query], device="cpu")[0])
            dots = sv_matrix @ q_vec
            order = np.argsort(-dots)
            ranked = [items[int(i)].item_id for i in order]

        rel_set = set(q.relevant_ids)
        top10 = ranked[:10]
        hit10 = 1.0 if any(rid in rel_set for rid in top10) else 0.0
        rr = 0.0
        for rank_idx, rid in enumerate(ranked, start=1):
            if rid in rel_set:
                rr = 1.0 / rank_idx
                break
        recalls.append(hit10)
        mrrs.append(rr)
        per_kind_recalls[q.kind].append(hit10)
        per_kind_mrrs[q.kind].append(rr)

        top_item = item_by_id[ranked[0]] if ranked else None
        if q.target_page is not None and top_item is not None:
            page_hits.append(1.0 if top_item.page == q.target_page else 0.0)
        if q.target_box is not None and top_item is not None and top_item.box is not None:
            box_ious.append(box_iou(top_item.box, q.target_box))
        if (
            q.target_time_range is not None
            and top_item is not None
            and top_item.time_range is not None
        ):
            span_ious.append(span_iou(top_item.time_range, q.target_time_range))

    return ModelEvalMetrics(
        model_id=backend.model_id,
        representation=backend.representation,
        num_items=len(items),
        num_queries=len(queries),
        recall_at_10=round(float(np.mean(recalls)) if recalls else 0.0, 6),
        mrr=round(float(np.mean(mrrs)) if mrrs else 0.0, 6),
        page_accuracy=round(float(np.mean(page_hits)), 6) if page_hits else None,
        mean_box_iou=round(float(np.mean(box_ious)), 6) if box_ious else None,
        mean_span_iou=round(float(np.mean(span_ious)), 6) if span_ious else None,
        throughput_files_per_sec=round(throughput, 2),
        peak_vram_mib=round(peak_vram_mib, 2),
        per_kind_recall_at_10={
            k: round(float(np.mean(v)), 6) for k, v in sorted(per_kind_recalls.items())
        },
        per_kind_mrr={k: round(float(np.mean(v)), 6) for k, v in sorted(per_kind_mrrs.items())},
    )


def render_markdown_report(
    metrics: Sequence[ModelEvalMetrics],
    pca_gate: PcaGateResult | None,
    runtime_info: dict[str, Any],
) -> str:
    """Render a clean Markdown report summarizing benchmark metrics and the PCA gate."""
    lines = [
        "# Multimodal Embedding Benchmark Report (`media-index#2`)",
        "",
        "## Runtime Environment",
        "",
        f"- CUDA available: `{runtime_info.get('cuda_available')}`",
        f"- GPU device: `{runtime_info.get('device_name')}` "
        f"(SM `{runtime_info.get('compute_capability')}`)",
        f"- `flash-attn`: `{runtime_info.get('flash_attn_installed')}`, "
        f"`sentence-transformers`: `{runtime_info.get('sentence_transformers_installed')}`",
        "",
        "## Retrieval & Localization Metrics",
        "",
        (
            "| Model | Repr | Recall@10 | MRR | Page Acc | Box IoU | Span IoU "
            "| Files/s | Peak VRAM (MiB) |"
        ),
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in metrics:
        pa = f"{m.page_accuracy:.3f}" if m.page_accuracy is not None else "n/a"
        bi = f"{m.mean_box_iou:.3f}" if m.mean_box_iou is not None else "n/a"
        si = f"{m.mean_span_iou:.3f}" if m.mean_span_iou is not None else "n/a"
        lines.append(
            f"| `{m.model_id}` | `{m.representation}` | {m.recall_at_10:.4f} | {m.mrr:.4f} "
            f"| {pa} | {bi} | {si} | {m.throughput_files_per_sec:.1f} | {m.peak_vram_mib:.1f} |"
        )
    if pca_gate is not None:
        lines.extend(
            [
                "",
                "## 4-Way Spatial Renderer PCA Layout Gate",
                "",
                "| Representation | 3D PCA 5-NN Purity |",
                "|---|---:|",
            ]
        )
        for name, score in pca_gate.scores.items():
            lines.append(f"| `{name}` | {score:.4f} |")
        lines.extend(
            [
                "",
                f"- Best OmniEVIE variant: `{pca_gate.best_omnievie_variant}` "
                f"(`{pca_gate.best_omnievie_score:.4f}` vs baseline "
                f"`{pca_gate.single_vector_baseline_score:.4f}`, margin `{pca_gate.margin:+.4f}`)",
                f"- Decision: **`{pca_gate.decision}`**",
            ]
        )
    lines.append("")
    return "\n".join(lines)


def load_eval_dataset(path: Path) -> tuple[list[EvalItem], list[EvalQuery]]:
    """Load an evaluation dataset JSON containing ``items`` and ``queries``."""
    data = json.loads(path.read_text(encoding="utf-8"))
    items = [
        EvalItem(
            item_id=str(raw["item_id"]),
            path=str(raw["path"]),
            kind=str(raw["kind"]),
            category=str(raw.get("category", raw["kind"])),
            text=str(raw.get("text", "")),
            page=int(raw["page"]) if raw.get("page") is not None else None,
            box=tuple(float(x) for x in raw["box"]) if raw.get("box") is not None else None,  # type: ignore[arg-type]
            time_range=(
                (float(raw["time_range"][0]), float(raw["time_range"][1]))
                if raw.get("time_range") is not None
                else None
            ),
        )
        for raw in data["items"]
    ]
    queries = [
        EvalQuery(
            query_id=str(raw["query_id"]),
            query=str(raw["query"]),
            kind=str(raw["kind"]),
            relevant_ids=tuple(str(r) for r in raw["relevant_ids"]),
            target_page=int(raw["target_page"]) if raw.get("target_page") is not None else None,
            target_box=(
                tuple(float(x) for x in raw["target_box"])  # type: ignore[arg-type]
                if raw.get("target_box") is not None
                else None
            ),
            target_time_range=(
                (float(raw["target_time_range"][0]), float(raw["target_time_range"][1]))
                if raw.get("target_time_range") is not None
                else None
            ),
        )
        for raw in data["queries"]
    ]
    return items, queries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run media-index#2 multimodal evaluation harness")
    parser.add_argument("--dataset", type=Path, required=True, help="Path to eval dataset JSON")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output report directory")
    parser.add_argument(
        "--stub",
        action="store_true",
        help="Run deterministic CPU stub backends (for CI and pre-GPU verification)",
    )
    args = parser.parse_args(argv)

    runtime = check_rtx5090_runtime()
    items, queries = load_eval_dataset(args.dataset)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.stub:
        backends: list[EmbeddingBackend] = [
            MultiVectorStubBackend(model_id="tencent/OmniEVIE-4B#stub"),
            StubImageBackend(dim=64, model_id="tencent/WeMM-Embedding-4B#stub"),
            StubImageBackend(dim=64, model_id="ATH-MaaS/Ovis-Omni-Embedding-3B#stub"),
            StubImageBackend(dim=64, model_id="Qwen/Qwen3-VL-Embedding-2B#stub"),
        ]
    else:
        if not runtime["cuda_available"]:
            print(
                "CUDA unavailable (check nvidia-smi / driver mismatch before live GPU eval). "
                f"Candidates registered: {[c.model_id for c in MODEL_CANDIDATES]}",
                file=sys.stderr,
            )
            return 2
        raise SystemExit("Live GPU weights require model download; run with --stub for CPU test.")

    metrics = [evaluate_backend_on_dataset(b, items, queries) for b in backends]
    report_json = {
        "runtime": runtime,
        "candidates": [asdict(c) for c in MODEL_CANDIDATES],
        "metrics": [asdict(m) for m in metrics],
    }
    (args.output_dir / "multimodal_eval.json").write_text(
        json.dumps(report_json, indent=2), encoding="utf-8"
    )
    (args.output_dir / "multimodal_eval.md").write_text(
        render_markdown_report(metrics, None, runtime), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
