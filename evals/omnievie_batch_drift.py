"""Measure how batch composition changes OmniEVIE's BF16 tokens and retrieval (``media-index#86``).

Every GPU subcommand runs one arm in a fresh process; run it under the host GPU lock with
``flock --close``, so the backend's worker processes do not inherit the lock.

* ``probe``: one numeric arm (precision, attention kernel, cuBLAS reduced-precision reduction)
  encodes three cases alone and as one batch of three: one random 640 x 448 image three times,
  three same-size public photos and three same-size public pages. For each image it compares
  the vision tower's merged output, the LM hidden state at its visual positions after every
  decoder layer, and the final 64D tokens. ``--ops`` instead reruns single modules on the
  input they saw in a singleton forward, alone and with the same rows stacked three times,
  with the reduction flag on and off, and records which CUDA kernels each ran.
* ``encode``: one index arm (batch cap, reduction flag) over the public bakeoff's photos,
  pages and texts, through the production entry points in calls of ``CALL_SIZE`` files in
  dataset order, as the indexer's default ``--batch-size`` sends them. It logs the batch each
  image rode in and encodes the extended query set once per flag setting. A run stops at a
  call boundary after ``--budget-s`` seconds and resumes there; it refuses another arm's
  checkpoints.
* ``summarize``: retrieval and record agreement between arms, and the preregistered verdict
  (``evals/results/omnievie_batch_drift_v1.md``).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata as md
import json
import math
import os
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_REPO), str(_REPO / "src")]

from evals.omnievie_batch_parity import cosine_stats, row_cosines  # noqa: E402
from evals.omnievie_page_vram import _write_json  # noqa: E402
from evals.run_bakeoff import load_reps, save_reps  # noqa: E402

from media_index.multivector import (  # noqa: E402
    OMNIEVIE_NOISE_BETA,
    OMNIEVIE_NOISE_THETA,
    MultiVectorRecord,
    ThreeStageMultiVectorIndex,
    l2_normalize_rows,
)

KINDS = ("image", "page", "text")
VISUAL_KINDS = ("image", "page")
CALL_SIZE = 32  # files per encode call: the indexer's default --batch-size
PEAK_VRAM_MIB = 16384  # pages ride in pairs at cap 8 (the default 12288 runs them alone)
MAX_IMAGE_TOKENS = 4096
QUERY_TARGET = "general"
MRR_MARGIN = 0.01
R10_MARGIN = 0.02
N_BOOT = 10_000
BOOT_SEED = 0
TOP_K = 10
PUBLIC_ROOT = Path.home() / ".cache" / "media-index" / "evals" / "public"
VIDORE_DOMAINS = ("vidore_v3_computer_science", "vidore_v3_hr")
PROBE_PHOTOS = ("image:1009434119.jpg", "image:1039637574.jpg", "image:107969134.jpg")
PROBE_PAGES = tuple(f"page:vidore_v3_computer_science:{i}" for i in range(3))
PROBE_ARMS: dict[str, dict[str, Any]] = {
    "production": {"dtype": "bf16", "attn": "flash_attention_2"},
    "sdpa": {"dtype": "bf16", "attn": "sdpa"},
    # flash-attn has no FP32 kernels, so FP32 runs with SDPA; production vs sdpa above
    # separates the attention kernel from precision.
    "fp32": {"dtype": "fp32", "attn": "sdpa"},
    "fp32-vision": {"dtype": "bf16", "vision_dtype": "fp32", "attn": "sdpa"},
    "flag-off": {"dtype": "bf16", "attn": "flash_attention_2", "reduced": False},
    "flag-off-gates-fp64": {
        "dtype": "bf16",
        "attn": "flash_attention_2",
        "reduced": False,
        "gates_fp64": True,
    },
}
GATE_PROJECTIONS = ("linear_attn.in_proj_a", "linear_attn.in_proj_b")
PACKAGES = ("torch", "transformers", "flash-attn", "omnievie")


# ---------------------------------------------------------------------- queries


def extended_queries(
    items: Sequence[dict[str, Any]],
    flickr_rows: Sequence[dict[str, str]],
    vidore: dict[str, list[tuple[str, str, list[str]]]],
    scifact_claims: dict[str, str],
    scifact_qrels: dict[str, list[str]],
) -> list[dict[str, Any]]:
    """Every source query whose relevant items are all in the corpus, in a fixed order.

    ``flickr_rows`` are the Flickr CSV rows (``filename``, ``raw`` = JSON list of captions);
    ``vidore`` maps a domain to ``(query_id, query, positive corpus ids)`` of its English
    queries; ``scifact_qrels`` maps a claim id to its positive abstract ids. Relevance is
    any positive qrel, as the bakeoff counts it.
    """
    present = {item["item_id"] for item in items}
    queries: list[dict[str, Any]] = []
    for row in flickr_rows:
        target = f"image:{row['filename']}"
        if target not in present:
            continue
        for j, caption in enumerate(json.loads(row["raw"])):
            queries.append(
                {
                    "query_id": f"image:{row['filename']}:{j}",
                    "query": caption,
                    "kind": "image",
                    "relevant_ids": [target],
                }
            )
    for domain in sorted(vidore):
        for qid, text, corpus_ids in vidore[domain]:
            relevant = [f"page:{domain}:{c}" for c in corpus_ids]
            if relevant and all(r in present for r in relevant):
                queries.append(
                    {
                        "query_id": f"page:{domain}:{qid}",
                        "query": text,
                        "kind": "page",
                        "relevant_ids": relevant,
                    }
                )
    for qid in sorted(scifact_qrels, key=lambda q: (len(q), q)):
        relevant = [f"text:{c}" for c in scifact_qrels[qid]]
        if relevant and all(r in present for r in relevant):
            queries.append(
                {
                    "query_id": f"text:{qid}",
                    "query": scifact_claims[qid],
                    "kind": "text",
                    "relevant_ids": relevant,
                }
            )
    return queries


def load_extended_queries(
    dataset: dict[str, Any], root: Path = PUBLIC_ROOT
) -> list[dict[str, Any]]:
    """:func:`extended_queries` from the cached public sources the bakeoff was built from."""
    import polars as pl  # type: ignore[import-not-found]

    flickr_csv = root / "flickr_1k_test_image_text_retrieval" / "test_1k_flickr.csv"
    with flickr_csv.open(encoding="utf-8") as fh:
        flickr_rows = list(csv.DictReader(fh))
    vidore: dict[str, list[tuple[str, str, list[str]]]] = {}
    for domain in VIDORE_DOMAINS:
        src = root / domain
        english = (
            pl.read_parquet(src / "queries" / "*.parquet")
            .filter(pl.col("language") == "english")
            .with_columns(pl.col("query_id").cast(pl.Utf8).alias("_qid"))
            .sort("_qid")
        )
        qrels = (
            pl.read_parquet(src / "qrels" / "*.parquet")
            .filter(pl.col("score") > 0)
            .with_columns(
                pl.col("query_id").cast(pl.Utf8).alias("_qid"),
                pl.col("corpus_id").cast(pl.Utf8).alias("_cid"),
            )
            .sort(["_qid", "_cid"])
        )
        positives: dict[str, list[str]] = {}
        for row in qrels.iter_rows(named=True):
            positives.setdefault(str(row["query_id"]), []).append(str(row["corpus_id"]))
        vidore[domain] = [
            (str(q["query_id"]), q["query"], positives[str(q["query_id"])])
            for q in english.iter_rows(named=True)
            if str(q["query_id"]) in positives
        ]
    sci = root / "scifact"
    claims = {
        q["_id"]: q["text"]
        for q in map(json.loads, (sci / "queries.jsonl").read_text(encoding="utf-8").splitlines())
    }
    qrels_sci: dict[str, list[str]] = {}
    with (sci / "qrels" / "test.tsv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if int(row["score"]) > 0:
                qrels_sci.setdefault(row["query-id"], []).append(row["corpus-id"])
    return extended_queries(dataset["items"], flickr_rows, vidore, claims, qrels_sci)


# ---------------------------------------------------------------------- scoring and metrics


def gated_scores(
    query_vectors: np.ndarray, query_weights: np.ndarray, codes: np.ndarray, valid: np.ndarray
) -> np.ndarray:
    """``gated_noise_floor_maxsim`` of one query against every item, vectorized.

    ``codes`` is ``(N, K_max, d)`` dequantized int8 centroids (``code / 127``) and ``valid``
    marks real centroids; the result equals the per-item function's scores.
    """
    q = l2_normalize_rows(np.atleast_2d(np.asarray(query_vectors, dtype=np.float32)))
    w = np.asarray(query_weights, dtype=np.float32)
    n, k, d = codes.shape
    sims = (codes.reshape(n * k, d) @ q.T).reshape(n, k, q.shape[0])
    sims = np.where(valid[:, :, None], sims, -np.inf)
    best = sims.max(axis=1)
    boosted = best + OMNIEVIE_NOISE_BETA * np.maximum(best - OMNIEVIE_NOISE_THETA, 0.0)
    scale = float(w.sum()) * (1.0 + OMNIEVIE_NOISE_BETA * (1.0 - OMNIEVIE_NOISE_THETA))
    scores: np.ndarray = np.clip((boosted @ w) / max(scale, 1e-12), 0.0, 1.0)
    return scores


def padded_codes(centroids: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Int8 centroid sets as dequantized ``(N, K_max, d)`` codes and their validity mask."""
    k_max = max(c.shape[0] for c in centroids)
    d = centroids[0].shape[1]
    codes = np.zeros((len(centroids), k_max, d), dtype=np.float32)
    valid = np.zeros((len(centroids), k_max), dtype=bool)
    for i, c in enumerate(centroids):
        codes[i, : c.shape[0]] = c.astype(np.float32) / 127.0
        valid[i, : c.shape[0]] = True
    return codes, valid


def ranking(scores: np.ndarray) -> np.ndarray:
    """Item positions by descending score; ties go to the earlier item, in every arm."""
    order: np.ndarray = np.lexsort((np.arange(scores.size), -scores))
    return order


def first_relevant_rank(order: np.ndarray, relevant: set[int]) -> int:
    """1-based rank of the first relevant item (every query has one in the corpus)."""
    for rank, pos in enumerate(order.tolist(), start=1):
        if pos in relevant:
            return rank
    raise ValueError("No relevant item in the ranking")


def top_ties(scores: np.ndarray, order: np.ndarray, k: int = TOP_K) -> bool:
    """Whether two of the top ``k + 1`` scores are equal, so the tie-break decides the top k."""
    top = scores[order[: k + 1]]
    return bool(np.any(top[1:] == top[:-1]))


def query_metrics(rank: int) -> dict[str, float]:
    return {"rr": 1.0 / rank, "r1": float(rank == 1), "r10": float(rank <= TOP_K)}


def bootstrap_mean_ci(
    diffs: np.ndarray,
    *,
    clusters: Sequence[Any] | None = None,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> dict[str, float]:
    """Mean of paired per-query differences and its 95% percentile bootstrap interval.

    When ``clusters`` is given (one cluster key per observation, e.g. target image for
    multi-caption photo queries), resamples whole clusters with replacement and computes
    the query-weighted mean of each resample.
    """
    d = np.asarray(diffs, dtype=np.float64)
    if d.ndim != 1 or d.size == 0:
        raise ValueError("Need a non-empty 1D array of paired differences")
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    if clusters is None:
        chunk = max(1, 2_000_000 // d.size)
        for start in range(0, n_boot, chunk):
            stop = min(n_boot, start + chunk)
            idx = rng.integers(0, d.size, size=(stop - start, d.size))
            means[start:stop] = d[idx].mean(axis=1)
    else:
        if len(clusters) != d.size:
            raise ValueError("clusters length must match diffs length")
        sums_by_cluster: dict[Any, float] = {}
        counts_by_cluster: dict[Any, int] = {}
        for key, val in zip(clusters, d.tolist(), strict=True):
            sums_by_cluster[key] = sums_by_cluster.get(key, 0.0) + val
            counts_by_cluster[key] = counts_by_cluster.get(key, 0) + 1
        c_sums = np.fromiter(sums_by_cluster.values(), dtype=np.float64)
        c_counts = np.fromiter(counts_by_cluster.values(), dtype=np.float64)
        n_clusters = c_sums.size
        chunk = max(1, 2_000_000 // n_clusters)
        for start in range(0, n_boot, chunk):
            stop = min(n_boot, start + chunk)
            idx = rng.integers(0, n_clusters, size=(stop - start, n_clusters))
            means[start:stop] = c_sums[idx].sum(axis=1) / c_counts[idx].sum(axis=1)
    return {
        "diff": float(d.mean()),
        "ci_low": float(np.percentile(means, 2.5)),
        "ci_high": float(np.percentile(means, 97.5)),
    }


def sign_test(better: int, worse: int) -> float:
    """Exact two-sided binomial p-value for ``better`` vs ``worse`` changed queries."""
    n = better + worse
    if n == 0:
        return 1.0
    k = min(better, worse)
    num = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, num / (1 << (n - 1)))


def verdict(mrr: dict[str, float], r10: dict[str, float]) -> str:
    """The preregistered verdict for one kind from its ΔMRR and ΔR@10 intervals.

    ``unaffected``: both intervals lie within their margins (bounds included). ``affected``:
    an interval excludes 0 and its point estimate lies outside the margin. Otherwise
    ``inconclusive``.
    """

    def inside(ci: dict[str, float], margin: float) -> bool:
        return -margin <= ci["ci_low"] and ci["ci_high"] <= margin

    def outside(ci: dict[str, float], margin: float) -> bool:
        excludes_zero = ci["ci_low"] > 0 or ci["ci_high"] < 0
        return excludes_zero and abs(ci["diff"]) > margin

    if inside(mrr, MRR_MARGIN) and inside(r10, R10_MARGIN):
        return "unaffected"
    if outside(mrr, MRR_MARGIN) or outside(r10, R10_MARGIN):
        return "affected"
    return "inconclusive"


def decision(verdicts: dict[str, str]) -> dict[str, str]:
    """The preregistered action. Visual kinds decide #86; text, outside its scope, decides
    whether a follow-up issue is filed."""
    visual = [verdicts[k] for k in VISUAL_KINDS]
    if all(v == "unaffected" for v in visual):
        issue = "unaffected: record it and close #86 with no change to the default path"
    else:
        issue = "measure the options (flag off at cap 8, throughput) and post them on #86"
    text = verdicts.get("text")
    follow_up = "none" if text in (None, "unaffected") else "file a follow-up issue for text"
    return {"visual": issue, "text": follow_up}


def best_match_cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Symmetric best-match agreement of two centroid sets (any K): the smaller of the mean,
    over each set's centroids, of the best cosine in the other set."""
    an, bn = l2_normalize_rows(a.astype(np.float64)), l2_normalize_rows(b.astype(np.float64))
    sims = an @ bn.T
    return float(min(sims.max(axis=1).mean(), sims.max(axis=0).mean()))


def record_agreement(
    cents_a: Sequence[np.ndarray],
    means_a: np.ndarray,
    cents_b: Sequence[np.ndarray],
    means_b: np.ndarray,
) -> dict[str, Any]:
    """How the same items' records differ between two arms."""
    if len(cents_a) != len(cents_b):
        raise ValueError("Compared arms have different item counts")
    same = [
        a.shape == b.shape and np.array_equal(a, b) for a, b in zip(cents_a, cents_b, strict=True)
    ]
    k_diff = [a.shape[0] != b.shape[0] for a, b in zip(cents_a, cents_b, strict=True)]
    match = np.array([best_match_cosine(a, b) for a, b in zip(cents_a, cents_b, strict=True)])
    mean_cos = row_cosines(means_a, means_b)

    def summary(values: np.ndarray) -> dict[str, float]:
        return {
            "min": float(values.min()),
            "p01": float(np.quantile(values, 0.01)),
            "median": float(np.median(values)),
        }

    return {
        "items": len(same),
        "share_identical": float(np.mean(same)),
        "share_k_differs": float(np.mean(k_diff)),
        "best_match_centroid_cosine": summary(match),
        "mean_vector_cosine": summary(mean_cos),
    }


# ---------------------------------------------------------------------- arm storage


@dataclass(frozen=True, slots=True)
class ArmData:
    """One arm's records of one kind, in dataset order, and the batch each item rode in."""

    ids: list[str]
    centroids: list[np.ndarray]
    means: np.ndarray
    batch: dict[str, int]


def _arm_dir(run_dir: Path, label: str) -> Path:
    return run_dir / label


def load_arm(run_dir: Path, label: str, kind: str, order: Sequence[str]) -> ArmData | None:
    """An arm's complete records of ``kind`` in the order of ``order``, or None if missing."""
    d = _arm_dir(run_dir, label)
    cents = load_reps(d / f"{kind}-centroids.npz", single_vector=False)
    means = load_reps(d / f"{kind}-means.npz", single_vector=True)
    if not cents:
        return None
    ids = [i for i in order if i in cents]
    batch_path = d / f"{kind}-batch.json"
    batch = json.loads(batch_path.read_text()) if batch_path.exists() else {}
    return ArmData(ids, [cents[i] for i in ids], np.stack([means[i] for i in ids]), batch)


def save_query_weights(path: Path, weights: dict[str, np.ndarray]) -> None:
    """Save variable-length 1D query weights as ``(L, 1)`` columns in ``save_reps`` format."""
    cols = {qid: np.asarray(w, dtype=np.float32).reshape(-1, 1) for qid, w in weights.items()}
    save_reps(path, cols)


def load_query_weights(path: Path) -> dict[str, np.ndarray]:
    """Load variable-length 1D query weights saved by :func:`save_query_weights`."""
    return {qid: arr.reshape(-1) for qid, arr in load_reps(path, single_vector=False).items()}


def load_queries(run_dir: Path, flag: str) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    vectors = load_reps(run_dir / f"queries-{flag}-vectors.npz", single_vector=False)
    weights = load_query_weights(run_dir / f"queries-{flag}-weights.npz")
    return vectors, weights


# ---------------------------------------------------------------------- summary


def _rank_arm(
    arm: ArmData,
    queries: Sequence[dict[str, Any]],
    vectors: dict[str, np.ndarray],
    weights: dict[str, np.ndarray],
) -> dict[str, dict[str, Any]]:
    codes, valid = padded_codes(arm.centroids)
    position = {item: i for i, item in enumerate(arm.ids)}
    out: dict[str, dict[str, Any]] = {}
    for q in queries:
        scores = gated_scores(vectors[q["query_id"]], weights[q["query_id"]], codes, valid)
        order = ranking(scores)
        rank = first_relevant_rank(order, {position[r] for r in q["relevant_ids"]})
        out[q["query_id"]] = {
            "rank": rank,
            "top": order[:TOP_K].tolist(),
            "tied_top": top_ties(scores, order),
            **query_metrics(rank),
        }
    return out


def _three_stage_top(
    arm: ArmData,
    queries: Sequence[dict[str, Any]],
    vectors: dict[str, np.ndarray],
    weights: dict[str, np.ndarray],
) -> dict[str, list[str]]:
    """Production search (mean shortlist, 1-bit rerank, int8 gated MaxSim) top 10."""
    index = ThreeStageMultiVectorIndex(dim=arm.means.shape[1])
    for item, cents, mean in zip(arm.ids, arm.centroids, arm.means, strict=True):
        signs = np.packbits((cents > 0).astype(np.uint8), axis=1)
        index.add(item, MultiVectorRecord(mean.astype(np.float32), signs, cents.astype(np.int8)))
    return {
        q["query_id"]: [
            uid
            for uid, _ in index.search(
                vectors[q["query_id"]], top_k=TOP_K, query_weights=weights[q["query_id"]]
            )
        ]
        for q in queries
    }


def compare_rankings(
    a: dict[str, dict[str, Any]],
    b: dict[str, dict[str, Any]],
    queries: Sequence[dict[str, Any]],
    subset: set[str] | None = None,
    *,
    cluster_by: Callable[[dict[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    """Paired retrieval differences ``b - a`` over ``queries`` (or the ``subset`` of ids)."""
    selected = [q for q in queries if subset is None or q["query_id"] in subset]
    ids = [q["query_id"] for q in selected]
    if not ids:
        return {"queries": 0}
    clusters = [cluster_by(q) for q in selected] if cluster_by is not None else None
    out: dict[str, Any] = {
        "queries": len(ids),
        "bootstrap_unit": "cluster" if clusters is not None else "query",
    }
    if clusters is not None:
        out["clusters"] = len(set(clusters))
    for metric in ("rr", "r1", "r10"):
        diffs = np.array([b[i][metric] - a[i][metric] for i in ids])
        name = {"rr": "mrr", "r1": "r1", "r10": "r10"}[metric]
        out[name] = {
            "a": float(np.mean([a[i][metric] for i in ids])),
            "b": float(np.mean([b[i][metric] for i in ids])),
            **bootstrap_mean_ci(diffs, clusters=clusters),
        }
    better = sum(b[i]["rank"] < a[i]["rank"] for i in ids)
    worse = sum(b[i]["rank"] > a[i]["rank"] for i in ids)
    out["rank_changed"] = {
        "better": better,
        "worse": worse,
        "sign_test_p": sign_test(better, worse),
    }
    overlap = [
        len(set(a[i]["top"]) & set(b[i]["top"])) / max(1, max(len(a[i]["top"]), len(b[i]["top"])))
        for i in ids
    ]
    out["top10_overlap_mean"] = float(np.mean(overlap))
    out["top10_identical_share"] = float(np.mean([a[i]["top"] == b[i]["top"] for i in ids]))
    out["tied_top10"] = {
        "a": sum(a[i]["tied_top"] for i in ids),
        "b": sum(b[i]["tied_top"] for i in ids),
    }
    return out


def _validate_arm_metadata(
    dataset_sha: str,
    run_dir: Path,
    *,
    reference: str,
    other: str,
    reference_flag: str,
    other_flag: str,
) -> None:
    """When ``arm.json`` exists, verify dataset, flag, snapshot and backend match."""
    configs: dict[str, dict[str, Any]] = {}
    for label, flag in ((reference, reference_flag), (other, other_flag)):
        path = _arm_dir(run_dir, label) / "arm.json"
        if not path.exists():
            continue
        cfg = json.loads(path.read_text())["config"]
        if cfg.get("dataset_sha256") != dataset_sha:
            raise ValueError(f"Arm {label!r} dataset_sha256 does not match the dataset file")
        expected_reduced = flag == "on"
        if cfg.get("reduced_precision_reduction") != expected_reduced:
            raise ValueError(
                f"Arm {label!r} has reduced_precision_reduction="
                f"{cfg.get('reduced_precision_reduction')}, does not match flag {flag!r}"
            )
        configs[label] = cfg
    if reference in configs and other in configs:
        for field in ("snapshot", "backend_sha256"):
            if configs[reference].get(field) != configs[other].get(field):
                raise ValueError(
                    f"Arms {reference!r} and {other!r} differ in {field}: "
                    f"{configs[reference].get(field)!r} vs {configs[other].get(field)!r}"
                )


def summarize(
    dataset_path: Path,
    run_dir: Path,
    *,
    reference: str,
    other: str,
    reference_flag: str = "on",
    other_flag: str = "on",
    three_stage: bool = True,
) -> dict[str, Any]:
    """Compare arm ``other`` against ``reference`` on every kind both have in full."""
    dataset_bytes = dataset_path.read_bytes()
    dataset = json.loads(dataset_bytes)
    _validate_arm_metadata(
        hashlib.sha256(dataset_bytes).hexdigest(),
        run_dir,
        reference=reference,
        other=other,
        reference_flag=reference_flag,
        other_flag=other_flag,
    )
    queries = json.loads((run_dir / "queries.json").read_text())
    qa = load_queries(run_dir, reference_flag)
    qb = load_queries(run_dir, other_flag)
    result: dict[str, Any] = {
        "reference": reference,
        "other": other,
        "margins": {"mrr": MRR_MARGIN, "r10": R10_MARGIN},
        "kinds": {},
    }
    verdicts: dict[str, str] = {}
    for kind in KINDS:
        order = [it["item_id"] for it in dataset["items"] if it["kind"] == kind]
        a = load_arm(run_dir, reference, kind, order)
        b = load_arm(run_dir, other, kind, order)
        if a is None or b is None or len(a.ids) != len(order) or len(b.ids) != len(order):
            continue
        kq = [q for q in queries if q["kind"] == kind]
        if not kq:
            continue
        ra = _rank_arm(a, kq, *qa)
        rb = _rank_arm(b, kq, *qb)
        exposed = {
            q["query_id"] for q in kq if any(b.batch.get(r, 1) > 1 for r in q["relevant_ids"])
        }
        # Flickr photos have 5 captions per image sharing the same indexed record, so cluster
        # by target image set to avoid underestimating CI width on photo queries.
        cluster_by = (lambda q: tuple(sorted(q["relevant_ids"]))) if kind == "image" else None
        entry: dict[str, Any] = {
            "items": len(order),
            "retrieval": compare_rankings(ra, rb, kq, cluster_by=cluster_by),
            "retrieval_relevant_batched": compare_rankings(
                ra, rb, kq, exposed, cluster_by=cluster_by
            ),
            "records": record_agreement(a.centroids, a.means, b.centroids, b.means),
            "batch_sizes": {
                str(size): sum(1 for v in b.batch.values() if v == size)
                for size in sorted(set(b.batch.values()))
            },
        }
        if three_stage:
            ta = _three_stage_top(a, kq, *qa)
            tb = _three_stage_top(b, kq, *qb)
            entry["three_stage_top10_overlap_mean"] = float(
                np.mean(
                    [len(set(ta[i]) & set(tb[i])) / max(1, max(len(ta[i]), len(tb[i]))) for i in ta]
                )
            )
            entry["three_stage_top10_identical_share"] = float(
                np.mean([ta[i] == tb[i] for i in ta])
            )
        retrieval = entry["retrieval"]
        entry["verdict"] = verdict(retrieval["mrr"], retrieval["r10"])
        verdicts[kind] = entry["verdict"]
        result["kinds"][kind] = entry
    if all(k in verdicts for k in VISUAL_KINDS):
        result["decision"] = decision(verdicts)
    return result


def reproducibility(run_dir: Path, dataset_path: Path, label: str, repeat: str) -> dict[str, Any]:
    """Whether ``repeat``, a second process encoding a prefix of ``label``'s calls, wrote the
    same bytes for every item it encoded."""
    dataset = json.loads(dataset_path.read_text())
    out: dict[str, Any] = {}
    for kind in KINDS:
        order = [it["item_id"] for it in dataset["items"] if it["kind"] == kind]
        a = load_arm(run_dir, label, kind, order)
        b = load_arm(run_dir, repeat, kind, order)
        if a is None or b is None:
            continue
        ref = dict(zip(a.ids, a.centroids, strict=True))
        means = dict(zip(a.ids, a.means, strict=True))
        same = [
            np.array_equal(ref[i], c) and np.array_equal(means[i], m)
            for i, c, m in zip(b.ids, b.centroids, b.means, strict=True)
        ]
        out[kind] = {"items": len(same), "identical": int(sum(same))}
    return out


# ---------------------------------------------------------------------- GPU: shared helpers


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(_REPO), *args], capture_output=True, text=True, check=False
    ).stdout.strip()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = None
    for dist in sorted(md.distributions(), key=lambda d: d.name or ""):
        if (dist.name or "").startswith("nvidia-cublas"):
            out[dist.name] = dist.version
    return out


def _provenance(torch: Any) -> dict[str, Any]:
    return {
        "repo_head": _git("rev-parse", "HEAD"),
        "code_dirty": bool(_git("status", "--porcelain", "--", ":(glob)evals/*.py", "src")),
        "script_sha256": _sha256(Path(__file__)),
        "backend_sha256": _sha256(_REPO / "src" / "media_index" / "omnievie_backend.py"),
        "packages": _versions(),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "matmul": {
            "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "allow_bf16_reduced_precision_reduction": (
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
            ),
        },
    }


def _foreign_vram_mib() -> int:
    """VRAM held by other processes, from ``nvidia-smi``."""
    out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    total = 0
    for line in out.splitlines():
        pid, _, used = line.partition(",")
        if pid.strip().isdigit() and int(pid) != os.getpid() and used.strip().isdigit():
            total += int(used)
    return total


def _items_by_id(dataset: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {it["item_id"]: it for it in dataset["items"]}


@contextmanager
def _reduction(torch: Any, allowed: bool) -> Iterator[None]:
    previous = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = allowed
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous


# ---------------------------------------------------------------------- GPU: probe


def _load_model(snapshot: Path, arm: dict[str, Any]) -> Any:
    import torch  # type: ignore[import-not-found]
    from omnievie import OmniEVIE  # type: ignore[import-not-found]
    from omnievie.backbone import OmniEVIEBackbone  # type: ignore[import-not-found]
    from omnievie.processing import OmniEVIEProcessor  # type: ignore[import-not-found]
    from transformers.models.qwen3_5 import Qwen3_5Config  # type: ignore[import-not-found]

    dtypes = {"bf16": torch.bfloat16, "fp32": torch.float32}
    backbone = OmniEVIEBackbone.from_pretrained(
        str(snapshot),
        config=Qwen3_5Config.from_pretrained(str(snapshot)),
        dtype=dtypes[arm["dtype"]],
        attn_implementation=arm["attn"],
    ).eval()
    backbone.enable_bidirectional_attention()
    backbone.set_head_dim(64)
    if "vision_dtype" in arm:
        backbone.visual.to(dtypes[arm["vision_dtype"]])
    if arm.get("gates_fp64"):

        def float64_linear(module: Any) -> Callable[[Any], Any]:
            def forward(x: Any) -> Any:
                bias = None if module.bias is None else module.bias.double()
                return torch.nn.functional.linear(x.double(), module.weight.double(), bias).to(
                    x.dtype
                )

            return forward

        for name, module in backbone.named_modules():
            if name.endswith(GATE_PROJECTIONS):
                module.forward = float64_linear(module)
    backbone.cuda()
    return OmniEVIE(backbone, OmniEVIEProcessor(str(snapshot), MAX_IMAGE_TOKENS), "cuda")


def _probe_cases(dataset: dict[str, Any]) -> dict[str, list[Any]]:
    from PIL import Image

    items = _items_by_id(dataset)

    def load(item_id: str) -> Any:
        with Image.open(items[item_id]["path"]) as image:
            return image.convert("RGB")

    rng = np.random.default_rng(0)
    noise = Image.fromarray((rng.random((448, 640, 3)) * 255).astype("uint8"))
    return {
        "random_x3": [noise, noise, noise],
        "photos": [load(i) for i in PROBE_PHOTOS],
        "pages": [load(i) for i in PROBE_PAGES],
    }


def probe(dataset_path: Path, snapshot: Path, arm_name: str, out: Path) -> None:
    """One numeric arm: each case alone and as one batch of three (module docstring)."""
    from evals.gdn_kernels import select_gdn_kernel

    select_gdn_kernel("torch")
    import torch

    arm = PROBE_ARMS[arm_name]
    out.parent.mkdir(parents=True, exist_ok=True)
    with _reduction(torch, arm.get("reduced", True)):
        model = _load_model(snapshot, arm)
        backbone = model.backbone
        captured: dict[str, list[Any]] = {"vision": [], "layers": []}

        def keep_vision(_module: Any, _args: Any, output: Any) -> None:
            captured["vision"].append(output.pooler_output.detach().float().cpu())

        def keep_layer(_module: Any, _args: Any, output: Any) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            captured["layers"].append(hidden.detach().float().cpu())

        backbone.visual.register_forward_hook(keep_vision)
        for layer in backbone.language_model.layers:
            layer.register_forward_hook(keep_layer)

        def run(images: list[Any]) -> list[dict[str, Any]]:
            captured["vision"].clear()
            captured["layers"].clear()
            enc = model.processor.document_images(images)
            emb = model._run(enc)
            [vision] = captured["vision"]
            rows = []
            offset = 0
            for r in range(len(images)):
                visual = enc["input_ids"][r] == model.processor.image_token_id
                n_vis = int(visual.sum())
                rows.append(
                    {
                        "final": emb[r][visual].numpy(),
                        "layers": [h[r][visual].numpy() for h in captured["layers"]],
                        "vision": vision[offset : offset + n_vis].numpy(),
                    }
                )
                offset += n_vis
            if offset != vision.shape[0]:
                raise RuntimeError(
                    f"Vision token count mismatch: sliced {offset}, got {vision.shape[0]}"
                )
            return rows

        dataset = json.loads(dataset_path.read_text())
        report: dict[str, Any] = {"arm": arm_name, "config": arm, "cases": {}}
        singletons: dict[str, np.ndarray] = {}
        for case, images in _probe_cases(dataset).items():
            alone = [run([image])[0] for image in images]
            batched = run(images)
            rerun = run([images[0]])[0]
            per_image = []
            for i, (s, b) in enumerate(zip(alone, batched, strict=True)):
                singletons[f"{case}/{i}"] = s["final"]
                per_image.append(
                    {
                        "final": cosine_stats(row_cosines(s["final"], b["final"])),
                        "final_max_abs": float(np.abs(s["final"] - b["final"]).max()),
                        "vision": cosine_stats(row_cosines(s["vision"], b["vision"])),
                        "vision_max_abs": float(np.abs(s["vision"] - b["vision"]).max()),
                        "layer_min_cosine": [
                            float(row_cosines(x, y).min())
                            for x, y in zip(s["layers"], b["layers"], strict=True)
                        ],
                    }
                )
            report["cases"][case] = {
                "singleton_rerun_max_abs": float(np.abs(rerun["final"] - alone[0]["final"]).max()),
                "images": per_image,
            }
        report["provenance"] = _provenance(torch)
        report["foreign_vram_mib"] = _foreign_vram_mib()
    np.savez(out.with_suffix(".npz"), **singletons)  # type: ignore[arg-type]
    _write_json(out, report)


def probe_ops(dataset_path: Path, snapshot: Path, out: Path) -> None:
    """Rerun single modules on their captured singleton input, alone and stacked x3, with the
    reduction flag on and off, and record the CUDA kernels each launched."""
    from evals.gdn_kernels import select_gdn_kernel

    select_gdn_kernel("torch")
    import torch

    out.parent.mkdir(parents=True, exist_ok=True)
    model = _load_model(snapshot, PROBE_ARMS["production"])
    backbone = model.backbone
    dataset = json.loads(dataset_path.read_text())
    page = _probe_cases(dataset)["pages"][0]
    wanted = {
        name: module
        for name, module in backbone.named_modules()
        if isinstance(module, torch.nn.Linear)
        and (
            name.startswith(("visual.blocks.0.", "visual.merger.", "custom_text_proj"))
            or name.startswith(("language_model.layers.0.", "language_model.layers.3."))
        )
    }
    inputs: dict[str, Any] = {}

    def keeper(name: str) -> Callable[[Any, Any], None]:
        def hook(_module: Any, args: Any) -> None:
            inputs.setdefault(name, args[0].detach().clone())

        return hook

    handles = [m.register_forward_pre_hook(keeper(n)) for n, m in wanted.items()]
    with _reduction(torch, True):
        model._run(model.processor.document_images([page]))
    for handle in handles:
        handle.remove()

    def kernels(fn: Callable[[], Any]) -> tuple[Any, list[str]]:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as trace:
            result = fn()
            torch.cuda.synchronize()
        names = sorted({e.name for e in trace.events() if e.device_type.name == "CUDA"})
        return result, names

    report: dict[str, Any] = {"modules": {}}
    with torch.inference_mode():
        for name, x in inputs.items():
            module = wanted[name]
            # Vision rows are packed (N, D): three times the rows. LM inputs are (1, T, D): a
            # batch of three. Either way the GEMM sees three times the rows.
            stacked = torch.cat([x, x, x])
            rows = x.shape[0]
            entry: dict[str, Any] = {"input_shape": list(x.shape), "k": module.in_features}
            for allowed in (True, False):
                with _reduction(torch, allowed):
                    one, one_kernels = kernels(partial(module, x))
                    three, three_kernels = kernels(partial(module, stacked))
                first = three[:rows]
                entry["reduced" if allowed else "full"] = {
                    "identical": bool(torch.equal(one, first)),
                    "max_abs": float((one.float() - first.float()).abs().max()),
                    "kernels_alone": one_kernels,
                    "kernels_stacked": three_kernels,
                }
            report["modules"][name] = entry
    report["provenance"] = _provenance(torch)
    _write_json(out, report)


# ---------------------------------------------------------------------- GPU: encode


def _arm_config(args: argparse.Namespace, dataset_sha: str, snapshot: Path) -> dict[str, Any]:
    return {
        "cap": args.cap,
        "reduced_precision_reduction": not args.flag_off,
        "peak_vram_mib": args.peak_vram_mib,
        "max_image_tokens": MAX_IMAGE_TOKENS,
        "call_size": CALL_SIZE,
        "limit": args.limit,
        "dataset_sha256": dataset_sha,
        "snapshot": snapshot.name,
        "script_sha256": _sha256(Path(__file__)),
        "backend_sha256": _sha256(_REPO / "src" / "media_index" / "omnievie_backend.py"),
    }


def calls(ids: Sequence[str], size: int = CALL_SIZE) -> list[list[str]]:
    """Fixed encode calls in dataset order, so a resumed arm keeps every call's neighbours."""
    return [list(ids[i : i + size]) for i in range(0, len(ids), size)]


def encode(args: argparse.Namespace) -> None:
    """Encode one arm's kinds, resuming at call boundaries (module docstring)."""
    from evals.gdn_kernels import select_gdn_kernel

    select_gdn_kernel("torch")
    import torch

    from media_index import omnievie_backend
    from media_index.omnievie_backend import OmniEVIE4BBackend

    started = time.monotonic()
    dataset_bytes = args.dataset.read_bytes()
    dataset = json.loads(dataset_bytes)
    arm_dir = _arm_dir(args.run_dir, args.label)
    arm_dir.mkdir(parents=True, exist_ok=True)
    config = _arm_config(args, hashlib.sha256(dataset_bytes).hexdigest(), args.snapshot)
    config_path = arm_dir / "arm.json"
    with _reduction(torch, not args.flag_off):
        if config_path.exists():
            if json.loads(config_path.read_text())["config"] != config:
                raise RuntimeError(f"{arm_dir} holds another arm's checkpoints; use a new label")
        else:
            _write_json(config_path, {"config": config, "provenance": _provenance(torch)})

        backend = OmniEVIE4BBackend(
            model_id=str(args.snapshot),
            max_batch_size=args.cap,
            max_image_tokens=MAX_IMAGE_TOKENS,
            peak_vram_mib=args.peak_vram_mib,
        )
        backend._ensure_loaded("gpu")
        log: dict[str, Any] = {"runs": []}
        log_path = arm_dir / "log.json"
        if log_path.exists():
            log = json.loads(log_path.read_text())
        run_log: dict[str, Any] = {
            "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "provenance": _provenance(torch),
            "foreign_vram_mib_start": _foreign_vram_mib(),
            "kinds": {},
        }
        log["runs"].append(run_log)

        current: list[str] = []
        window_docs: list[str] = []
        batch_sizes: dict[str, int] = {}
        image_tokens = backend._image_tokens

        def tracked(model: Any, indices: list[int], enc: Any, emb: Any) -> Any:
            for idx in indices:
                batch_sizes[current[idx]] = len(indices)
            return image_tokens(model, indices, enc, emb)

        text_batches: list[int] = []
        sorted_batches = omnievie_backend._length_sorted_batches

        def tracked_text(lengths: Sequence[int], **kw: int) -> list[list[int]]:
            result = sorted_batches(lengths, **kw)
            text_batches.extend(len(b) for b in result)
            if len(window_docs) == len(lengths):
                for batch in result:
                    size = len(batch)
                    for idx in batch:
                        doc_id = window_docs[idx]
                        batch_sizes[doc_id] = max(batch_sizes.get(doc_id, 0), size)
            return result

        def text_window_docs(call: Sequence[str], texts: Sequence[str]) -> list[str]:
            model = getattr(backend, "_model", None)
            if model is None or not hasattr(model, "tokenizer"):
                return list(call)
            from omnievie import media

            docs: list[str] = []
            for item_id, text in zip(call, texts, strict=True):
                chunks = media.chunk_text(text, model.tokenizer)
                n_windows = len(range(0, len(chunks), omnievie_backend.TEXT_WINDOW_CHUNKS))
                docs.extend([item_id] * n_windows)
            return docs

        stopped = False
        try:
            backend._image_tokens = tracked  # type: ignore[method-assign]
            omnievie_backend._length_sorted_batches = tracked_text
            items = _items_by_id(dataset)
            for kind in args.kinds:
                order = [it for it in dataset["items"] if it["kind"] == kind]
                if args.limit:
                    order = order[: args.limit]
                cents_path = arm_dir / f"{kind}-centroids.npz"
                means_path = arm_dir / f"{kind}-means.npz"
                batch_path = arm_dir / f"{kind}-batch.json"
                cents = load_reps(cents_path, single_vector=False)
                means = load_reps(means_path, single_vector=True)
                complete_ids = set(cents) & set(means)
                cents = {k: v for k, v in cents.items() if k in complete_ids}
                means = {k: v for k, v in means.items() if k in complete_ids}
                batch_sizes.clear()
                if batch_path.exists():
                    batch_sizes.update(json.loads(batch_path.read_text()))
                text_batches.clear()
                last_save = time.monotonic()
                encoded = 0
                kind_started = time.monotonic()

                def save(
                    cents: dict[str, np.ndarray] = cents,
                    means: dict[str, np.ndarray] = means,
                    cents_path: Path = cents_path,
                    means_path: Path = means_path,
                    batch_path: Path = batch_path,
                ) -> None:
                    # Write metadata and means before centroids so centroids is the commit point.
                    _write_json(batch_path, batch_sizes)
                    save_reps(means_path, means)
                    save_reps(cents_path, cents)

                for call in calls([it["item_id"] for it in order]):
                    if all(i in cents for i in call):
                        continue
                    if any(i in cents for i in call):
                        raise RuntimeError(f"Checkpoint splits the call starting at {call[0]}")
                    if time.monotonic() - started > args.budget_s:
                        stopped = True
                        break
                    current[:] = call
                    if kind == "text":
                        texts = [items[i]["text"] for i in call]
                        window_docs[:] = text_window_docs(call, texts)
                        records = dict(
                            zip(
                                call,
                                backend.encode_texts_multi_vector(texts),
                                strict=True,
                            )
                        )
                    else:
                        raw = [(i, Path(items[i]["path"]).read_bytes()) for i in call]
                        records, errors = backend.encode_image_bytes_with_records(raw)
                        if errors:
                            raise RuntimeError(f"Decode errors: {errors}")
                    for item_id in call:
                        cents[item_id] = records[item_id].centroids_i8
                        means[item_id] = records[item_id].mean_f32
                    encoded += len(call)
                    if time.monotonic() - last_save > 60:
                        save()
                        last_save = time.monotonic()
                save()
                run_log["kinds"][kind] = {
                    "encoded": encoded,
                    "seconds": round(time.monotonic() - kind_started, 1),
                    "complete": len(cents) == len(order),
                    "text_batch_sizes": {
                        str(s): text_batches.count(s) for s in sorted(set(text_batches))
                    },
                }
                if stopped:
                    break
            if args.queries and not stopped:
                stopped = _encode_queries(args, dataset, backend, arm_dir.parent, started=started)
        finally:
            backend._image_tokens = image_tokens  # type: ignore[method-assign]
            omnievie_backend._length_sorted_batches = sorted_batches
            run_log["foreign_vram_mib_end"] = _foreign_vram_mib()
            run_log["stopped_on_budget"] = stopped
            run_log["seconds"] = round(time.monotonic() - started, 1)
            _write_json(log_path, log)
            backend.unload_gpu()
    print(json.dumps(run_log["kinds"]), "stopped" if stopped else "done", flush=True)


def _encode_queries(
    args: argparse.Namespace,
    dataset: dict[str, Any],
    backend: Any,
    run_dir: Path,
    *,
    started: float | None = None,
) -> bool:
    """The extended query set, once per flag setting; later arms check a sample against it.

    Returns ``True`` if encoding stopped early on ``args.budget_s``.
    """
    queries_path = run_dir / "queries.json"
    if not queries_path.exists():
        _write_json(queries_path, load_extended_queries(dataset))
    queries = json.loads(queries_path.read_text())
    flag = "off" if args.flag_off else "on"
    vec_path = run_dir / f"queries-{flag}-vectors.npz"
    weight_path = run_dir / f"queries-{flag}-weights.npz"
    vectors = load_reps(vec_path, single_vector=False)
    weights = load_query_weights(weight_path)
    complete = set(vectors) & set(weights)
    vectors = {k: v for k, v in vectors.items() if k in complete}
    weights = {k: v for k, v in weights.items() if k in complete}
    if queries and all(q["query_id"] in complete for q in queries):
        for q in queries[:: max(1, len(queries) // 64)]:
            got = backend.encode_query_with_weights(q["query"], target=QUERY_TARGET)
            if not (
                np.array_equal(got.vectors, vectors[q["query_id"]])
                and np.array_equal(got.weights, weights[q["query_id"]])
            ):
                raise RuntimeError(f"Query {q['query_id']} encodes differently in this arm")
        return False
    t0 = time.monotonic() if started is None else started
    last_save = time.monotonic()
    stopped = False
    dirty = False
    for q in queries:
        qid = q["query_id"]
        if qid in vectors:
            continue
        if time.monotonic() - t0 > args.budget_s:
            stopped = True
            break
        got = backend.encode_query_with_weights(q["query"], target=QUERY_TARGET)
        vectors[qid] = got.vectors
        weights[qid] = got.weights
        dirty = True
        if time.monotonic() - last_save > 60:
            save_query_weights(weight_path, weights)
            save_reps(vec_path, vectors)
            last_save = time.monotonic()
            dirty = False
    if dirty or not vec_path.exists() or not weight_path.exists():
        save_query_weights(weight_path, weights)
        save_reps(vec_path, vectors)
    return stopped


# ---------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--dataset", type=Path, required=True)
        p.add_argument("--snapshot", type=Path, required=True)

    p_probe = sub.add_parser("probe", help="one numeric arm, alone vs batch of three")
    common(p_probe)
    p_probe.add_argument("--arm", choices=sorted(PROBE_ARMS))
    p_probe.add_argument("--ops", action="store_true", help="per-module rerun with kernel names")
    p_probe.add_argument("--out", type=Path, required=True)
    p_enc = sub.add_parser("encode", help="encode one index arm, resumably")
    common(p_enc)
    p_enc.add_argument("--run-dir", type=Path, required=True)
    p_enc.add_argument("--label", required=True)
    p_enc.add_argument("--cap", type=int, required=True)
    p_enc.add_argument("--flag-off", action="store_true", help="no BF16 reduced-precision sums")
    p_enc.add_argument("--peak-vram-mib", type=int, default=PEAK_VRAM_MIB)
    p_enc.add_argument("--kinds", type=lambda s: s.split(","), default=list(KINDS))
    p_enc.add_argument("--limit", type=int, default=0, help="only the first N items per kind")
    p_enc.add_argument("--budget-s", type=float, default=1200.0)
    p_enc.add_argument("--queries", action="store_true", help="also encode the query set")
    p_sum = sub.add_parser("summarize", help="compare two arms and apply the rule")
    p_sum.add_argument("--dataset", type=Path, required=True)
    p_sum.add_argument("--run-dir", type=Path, required=True)
    p_sum.add_argument("--reference", required=True)
    p_sum.add_argument("--other", required=True)
    p_sum.add_argument("--reference-flag", choices=("on", "off"), default="on")
    p_sum.add_argument("--other-flag", choices=("on", "off"), default="on")
    p_sum.add_argument("--repeat", help="an arm re-encoding a prefix of the reference")
    p_sum.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "probe":
        if args.ops:
            probe_ops(args.dataset, args.snapshot, args.out)
        else:
            if args.arm is None:
                parser.error("probe needs --arm or --ops")
            probe(args.dataset, args.snapshot, args.arm, args.out)
    elif args.command == "encode":
        encode(args)
    else:
        result = summarize(
            args.dataset,
            args.run_dir,
            reference=args.reference,
            other=args.other,
            reference_flag=args.reference_flag,
            other_flag=args.other_flag,
        )
        if args.repeat:
            result["reproducibility"] = reproducibility(
                args.run_dir, args.dataset, args.reference, args.repeat
            )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        _write_json(args.out, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
