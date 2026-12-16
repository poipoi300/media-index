"""Calibrated rerun of the ``media-index#2`` mixed-corpus bakeoff on fresh queries (``#10``).

The v1 corpus and its frozen corpus vectors are reused unchanged. The 400 v1 queries become the
fit split (they were already evaluated in v1), and ``build`` draws a fresh evaluation split that
shares no query text and no relevant item with them. Pre-registration: ``evals/README.md``.

    # CPU: fresh evaluation queries (needs polars for ViDoRe's parquet files)
    python evals/calibrated_bakeoff.py build
    # GPU, gpu-eval venv: query encodings and full score matrices against the frozen corpus
    HF_HUB_OFFLINE=1 python evals/calibrated_bakeoff.py encode
    # CPU: v1 reproduction gate and calibrator selection on the fit split only
    python evals/calibrated_bakeoff.py select
    # CPU: evaluation split, paired bootstrap and report (after the selection is committed)
    python evals/calibrated_bakeoff.py evaluate

``build`` reads the same public sources as ``public_bakeoff.py`` with a little duplicated
parsing on purpose: the v1 builder stays frozen so its seed can never resample the corpus.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling modules under ``python -I``

from run_bakeoff import (
    KINDS_ORDER,
    _delta,
    load_reps,
    macro,
    paired_bootstrap,
    per_query_metrics,
    write_json,
)
from score_calibration import (
    SELECTABLE,
    Calibration,
    apply,
    omnievie_production_scores,
    rank_rows,
    reproduction_gate,
    select_calibrator,
    select_rows,
    top_k_composition,
)

EVALS = Path.home() / ".cache" / "media-index" / "evals"
PUBLIC_ROOT = EVALS / "public"
V1_DATASET = EVALS / "public-bakeoff-v1" / "dataset.json"
V1_RUN_DIR = EVALS / "runs" / "public-bakeoff-v1"
DATASET = EVALS / "calibrated-bakeoff-v1" / "dataset.json"
RUN_DIR = EVALS / "runs" / "calibrated-bakeoff-v1"
RESULTS = Path(__file__).resolve().parent / "results"
SELECTION = RESULTS / "bakeoff_calibrated_v1_selection.json"
REPORT = RESULTS / "bakeoff_calibrated_v1"

SEED = 20261216
# Evaluation queries per (kind, stratum); None takes every eligible candidate.
EVAL_COUNTS: dict[tuple[str, str], int | None] = {
    ("image", "image"): 200,
    ("page", "computer_science"): 64,
    ("page", "hr"): 64,
    ("video", "video"): None,
    ("text", "text"): None,
}
MODELS = ("omnievie-4b", "qwen3-vl-2b")
VIDORE_DOMAINS = ("vidore_v3_computer_science", "vidore_v3_hr")


def sha256_json(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- build


@dataclass(frozen=True)
class Candidate:
    """One possible evaluation query from a public source."""

    source_id: str
    kind: str
    stratum: str
    query: str
    relevant_ids: tuple[str, ...]


def normalize_text(text: str) -> str:
    return " ".join(re.sub(r"[^0-9a-z]+", " ", text.lower()).split())


def draw_eval_queries(
    candidates: Iterable[Candidate],
    fit_queries: Sequence[dict[str, Any]],
    corpus_ids: set[str],
    counts: dict[tuple[str, str], int | None],
    seed: int,
) -> list[dict[str, Any]]:
    """Fresh evaluation queries that cannot overlap the fit split.

    In order: keep candidates whose relevant items are all in the corpus; drop every candidate
    whose normalized text is shared with another candidate of its kind (ambiguous ground
    truth, such as two MSR-VTT clips with one caption) or with any fit query; drop candidates
    sharing a relevant item with any fit query; then sample each stratum with its own seeded
    generator over the candidates sorted by source id.
    """
    fit_text = {normalize_text(q["query"]) for q in fit_queries}
    fit_targets = {r for q in fit_queries for r in q["relevant_ids"]}
    represented = [c for c in candidates if c.relevant_ids and set(c.relevant_ids) <= corpus_ids]
    seen: dict[tuple[str, str], int] = {}
    for c in represented:
        key = (c.kind, normalize_text(c.query))
        seen[key] = seen.get(key, 0) + 1
    eligible = [
        c
        for c in represented
        if seen[(c.kind, normalize_text(c.query))] == 1
        and normalize_text(c.query) not in fit_text
        and not fit_targets.intersection(c.relevant_ids)
    ]
    queries: list[dict[str, Any]] = []
    for kind in KINDS_ORDER:
        picked: list[Candidate] = []
        for (k, stratum), n in counts.items():
            if k != kind:
                continue
            pool = sorted(
                (c for c in eligible if (c.kind, c.stratum) == (k, stratum)),
                key=lambda c: c.source_id,
            )
            if n is not None and n > len(pool):
                raise ValueError(f"{k}/{stratum}: {n} queries requested, {len(pool)} eligible")
            picked += pool if n is None else random.Random(f"{seed}:{k}:{stratum}").sample(pool, n)
        queries += [
            {
                "query_id": f"e-{kind}-{i:03d}",
                "query": c.query,
                "kind": kind,
                "relevant_ids": list(c.relevant_ids),
                "source_id": c.source_id,
                "stratum": c.stratum,
            }
            for i, c in enumerate(picked)
        ]
    return queries


def _flickr_candidates(root: Path) -> list[Candidate]:
    src = root / "flickr_1k_test_image_text_retrieval" / "test_1k_flickr.csv"
    with src.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return [
        Candidate(
            r["filename"], "image", "image", json.loads(r["raw"])[0], (f"image:{r['filename']}",)
        )
        for r in rows
    ]


def _msrvtt_candidates(root: Path) -> list[Candidate]:
    rows = json.loads((root / "MSR-VTT" / "msrvtt_test_1k.json").read_text(encoding="utf-8"))
    return [
        Candidate(r["video_id"], "video", "video", r["caption"], (f"video:{r['video_id']}",))
        for r in rows
    ]


def _vidore_candidates(root: Path) -> list[Candidate]:
    import polars as pl

    out = []
    for domain in VIDORE_DOMAINS:
        queries = pl.read_parquet(root / domain / "queries" / "*.parquet").filter(
            pl.col("language") == "english"
        )
        qrels = pl.read_parquet(root / domain / "qrels" / "*.parquet").filter(pl.col("score") > 0)
        relevant: dict[str, list[str]] = {}
        for row in qrels.iter_rows(named=True):
            relevant.setdefault(str(row["query_id"]), []).append(
                f"page:{domain}:{row['corpus_id']}"
            )
        out += [
            Candidate(
                f"{domain}:{q['query_id']}",
                "page",
                domain.removeprefix("vidore_v3_"),
                q["query"],
                tuple(sorted(relevant.get(str(q["query_id"]), []))),
            )
            for q in queries.iter_rows(named=True)
        ]
    return out


def _scifact_candidates(root: Path) -> list[Candidate]:
    """SciFact test claims only: the train split may be in the models' training data."""
    src = root / "scifact"
    claims = {
        q["_id"]: q["text"]
        for q in map(json.loads, (src / "queries.jsonl").read_text(encoding="utf-8").splitlines())
    }
    relevant: dict[str, list[str]] = {}
    with (src / "qrels" / "test.tsv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if int(row["score"]) > 0:
                relevant.setdefault(row["query-id"], []).append(f"text:{row['corpus-id']}")
    return [
        Candidate(qid, "text", "text", claims[qid], tuple(sorted(rel)))
        for qid, rel in sorted(relevant.items())
    ]


def build(source_root: Path, v1_dataset: Path) -> dict[str, Any]:
    v1 = json.loads(v1_dataset.read_text(encoding="utf-8"))
    candidates = [
        *_flickr_candidates(source_root),
        *_vidore_candidates(source_root),
        *_msrvtt_candidates(source_root),
        *_scifact_candidates(source_root),
    ]
    corpus_ids = {it["item_id"] for it in v1["items"]}
    eval_queries = draw_eval_queries(candidates, v1["queries"], corpus_ids, EVAL_COUNTS, SEED)
    return {
        "name": "calibrated-bakeoff-v1",
        "seed": SEED,
        "corpus_from": str(v1_dataset),
        "corpus_sha256": sha256_json(v1["items"]),
        "fit_queries_sha256": sha256_json(v1["queries"]),
        "eval_counts": {f"{k}/{s}": n for (k, s), n in EVAL_COUNTS.items()},
        "eval_queries": eval_queries,
    }


@dataclass(frozen=True)
class Split:
    """The v1 corpus, the fit split (v1's queries) and the fresh evaluation split."""

    items: list[dict[str, Any]]
    fit_queries: list[dict[str, Any]]
    eval_queries: list[dict[str, Any]]
    sha256: str

    @property
    def item_ids(self) -> list[str]:
        return [it["item_id"] for it in self.items]

    @property
    def item_kinds(self) -> np.ndarray:
        return np.array([it["kind"] for it in self.items])

    @property
    def query_ids(self) -> list[str]:
        return [q["query_id"] for q in self.fit_queries + self.eval_queries]


def load_split(path: Path) -> Split:
    """Load the split, checking the referenced v1 corpus and queries by SHA-256."""
    data = json.loads(path.read_text(encoding="utf-8"))
    v1 = json.loads(Path(data["corpus_from"]).read_text(encoding="utf-8"))
    if sha256_json(v1["items"]) != data["corpus_sha256"]:
        raise ValueError(f"v1 corpus at {data['corpus_from']} changed since the split was built")
    if sha256_json(v1["queries"]) != data["fit_queries_sha256"]:
        raise ValueError(f"v1 queries at {data['corpus_from']} changed since the split was built")
    fit_ids = {q["query_id"] for q in v1["queries"]}
    if fit_ids & {q["query_id"] for q in data["eval_queries"]}:
        raise ValueError("evaluation query ids collide with fit query ids")
    return Split(v1["items"], v1["queries"], data["eval_queries"], sha256_file(path))


def relevance(queries: Sequence[dict[str, Any]], item_ids: Sequence[str]) -> np.ndarray:
    pos = {u: i for i, u in enumerate(item_ids)}
    rel = np.zeros((len(queries), len(item_ids)), dtype=bool)
    for i, q in enumerate(queries):
        rel[i, [pos[u] for u in q["relevant_ids"]]] = True
    return rel


# --------------------------------------------------------------------------- score matrices


def save_scores(
    path: Path,
    *,
    query_ids: Sequence[str],
    item_ids: Sequence[str],
    scores: np.ndarray,
    weight_sums: np.ndarray,
    meta: dict[str, Any],
) -> None:
    """Atomic ``.npz`` of one model's raw score matrix and the metadata that validates it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        query_ids=np.asarray(query_ids, dtype=np.str_),
        item_ids=np.asarray(item_ids, dtype=np.str_),
        scores=scores.astype(np.float32),
        weight_sums=weight_sums.astype(np.float64),
        meta=np.asarray(json.dumps(meta, sort_keys=True, default=str)),
    )
    os.replace(tmp, path)


@dataclass(frozen=True)
class Scores:
    raw: np.ndarray
    weight_sums: np.ndarray
    query_ids: list[str]
    meta: dict[str, Any]


def load_scores(path: Path, *, split: Split, expect: dict[str, Any]) -> Scores:
    """Read a score file, rejecting any that does not belong to this split, model and corpus."""
    with np.load(path) as z:
        query_ids = [str(q) for q in z["query_ids"]]
        item_ids = [str(u) for u in z["item_ids"]]
        raw, weight_sums = z["scores"], z["weight_sums"]
        meta = json.loads(str(z["meta"]))
    if query_ids != split.query_ids:
        raise ValueError(f"{path}: query ids differ from the split")
    if item_ids != split.item_ids:
        raise ValueError(f"{path}: item ids or their order differ from the v1 corpus")
    if raw.shape != (len(query_ids), len(item_ids)) or not np.isfinite(raw).all():
        raise ValueError(f"{path}: score matrix has shape {raw.shape} or non-finite values")
    expected_cols = 2 if expect.get("model") == "omnievie-4b" else None
    if (
        weight_sums.ndim != 2
        or weight_sums.shape[0] != len(query_ids)
        or (expected_cols is not None and weight_sums.shape[1] != expected_cols)
        or (expected_cols is None and weight_sums.shape[1] not in (0, 2))
        or not (np.isfinite(weight_sums).all() and (weight_sums > 0).all())
    ):
        raise ValueError(
            f"{path}: weight_sums has invalid shape {weight_sums.shape} or non-positive values"
        )
    wrong = {k: (meta.get(k), v) for k, v in expect.items() if meta.get(k) != v}
    if wrong:
        raise ValueError(f"{path}: metadata mismatch {wrong}")
    return Scores(raw, weight_sums, query_ids, meta)


def expected_meta(split: Split, v1_run_dir: Path, name: str) -> dict[str, Any]:
    reps = sorted((v1_run_dir / name).glob("reps-*.npz"))
    return {
        "model": name,
        "dataset_sha256": split.sha256,
        "reps_sha256": {p.name: sha256_file(p) for p in reps},
        "gdn_kernel": "torch",
    }


def production_scores(
    name: str, scores: Scores, rows: np.ndarray, is_video: np.ndarray
) -> np.ndarray:
    """The scores production merges: OmniEVIE's normalized gated MaxSim, Qwen3-VL's cosine."""
    raw = scores.raw[rows].astype(np.float64)
    if name == "omnievie-4b":
        return omnievie_production_scores(raw, scores.weight_sums[rows], is_video)
    return raw


def cached_revision(model_id: str) -> str:
    """Commit of the cached ``main`` snapshot (the weights loaded offline)."""
    from huggingface_hub.constants import HF_HUB_CACHE
    from huggingface_hub.file_download import repo_folder_name

    folder = repo_folder_name(repo_id=model_id, repo_type="model")
    return (Path(HF_HUB_CACHE) / folder / "refs" / "main").read_text(encoding="utf-8").strip()


def score_split(
    enc: Any, split: Split, corpus: dict[str, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Encode the fit then the evaluation queries in separate calls and score every item.

    Fit queries go in one call in v1's order so batching matches v1 (sentence-transformers sorts
    each call's inputs by length, so adding evaluation queries would change v1's batches).
    Columns follow the split's item order whatever the corpus dict's order. OmniEVIE query
    encodings are (general, video) pairs; their gate-weight sums are kept for normalization.
    """
    kinds = {it["item_id"]: it["kind"] for it in split.items}
    reps = list(enc.encode_queries([q["query"] for q in split.fit_queries]))
    reps += enc.encode_queries([q["query"] for q in split.eval_queries])
    multi = enc.representation != "single_vector"
    raw = np.empty((len(reps), len(split.items)), dtype=np.float32)
    weight_sums = np.zeros((len(reps), 2 if multi else 0))
    for i, rep in enumerate(reps):
        scored = enc.score(rep, corpus, kinds)
        raw[i] = [scored[u] for u in split.item_ids]
        if multi:
            weight_sums[i] = [float(np.asarray(e.weights, dtype=np.float32).sum()) for e in rep]
    return raw, weight_sums


def encode(split: Split, run_dir: Path, v1_run_dir: Path, models: Sequence[str]) -> None:
    """Score fit and evaluation queries against the frozen v1 corpus vectors, one model at a time.

    Each model's matrix is written when it finishes; a rerun skips models whose file still
    validates.
    """
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        raise SystemExit("run encode with HF_HUB_OFFLINE=1 so cached model snapshots are used")
    if (
        run_dir.resolve() == v1_run_dir.resolve()
        or v1_run_dir.resolve() in run_dir.resolve().parents
    ):
        raise SystemExit(f"refusing to write into the v1 run directory {v1_run_dir}")
    sys.modules["fla"] = None  # type: ignore[assignment]  # v1's --gdn-kernel torch
    import torch
    from bakeoff_encoders import make_encoder
    from run_bakeoff import runtime_info

    item_ids = set(split.item_ids)
    for name in models:
        out = run_dir / name / "scores.npz"
        expect = expected_meta(split, v1_run_dir, name)
        if out.exists():
            try:
                load_scores(out, split=split, expect=expect)
                print(f"[{name}] {out} is complete, skipping", flush=True)
                continue
            except ValueError as exc:
                print(f"[{name}] re-encoding: {exc}", flush=True)
        enc = make_encoder(name)
        revision = cached_revision(enc.model_id)
        single = enc.representation == "single_vector"
        corpus: dict[str, np.ndarray] = {}
        for kind in KINDS_ORDER:  # v1's corpus order (run_model)
            corpus.update(load_reps(v1_run_dir / name / f"reps-{kind}.npz", single_vector=single))
        if set(corpus) != item_ids:
            raise SystemExit(f"[{name}] frozen reps cover {len(corpus)} of {len(item_ids)} items")
        torch.cuda.reset_peak_memory_stats()
        enc.load()
        raw, weight_sums = score_split(enc, split, corpus)
        meta = {
            **expect,
            "model_id": enc.model_id,
            "revision": revision,
            "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
            "runtime": runtime_info(),
        }
        save_scores(
            out,
            query_ids=split.query_ids,
            item_ids=split.item_ids,
            scores=raw,
            weight_sums=weight_sums,
            meta=meta,
        )
        enc.unload()
        print(f"[{name}] wrote {out} {raw.shape}", flush=True)


# --------------------------------------------------------------------------- select


def select_model(
    name: str, split: Split, scores: Scores, v1_rankings: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Reproduction gate and calibrator selection for one model, from fit-split rows only."""
    fit_ids = [q["query_id"] for q in split.fit_queries]
    fit_kinds = np.array([q["kind"] for q in split.fit_queries])
    rows = select_rows(np.arange(len(scores.query_ids)), scores.query_ids, fit_ids)
    rel = relevance(split.fit_queries, split.item_ids)
    item_kinds = split.item_kinds
    v1_rows = rank_rows(
        scores.raw[rows].astype(np.float64), rel, split.item_ids, item_kinds, fit_kinds
    )
    gate = reproduction_gate(v1_rows, fit_ids, fit_kinds, v1_rankings)
    fit_scores = production_scores(name, scores, rows, item_kinds == "video")
    selection = select_calibrator(fit_scores, rel, split.item_ids, item_kinds, fit_kinds)
    return {"gate": gate, **selection.to_json()}


def select(split: Split, run_dir: Path, v1_run_dir: Path, models: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {"dataset_sha256": split.sha256, "models": {}}
    for name in models:
        path = run_dir / name / "scores.npz"
        scores = load_scores(path, split=split, expect=expected_meta(split, v1_run_dir, name))
        v1_rankings = json.loads((v1_run_dir / name / "rankings.json").read_text())
        out["models"][name] = {
            "scores_sha256": sha256_file(path),
            "revision": scores.meta.get("revision"),
            **select_model(name, split, scores, v1_rankings),
        }
        print(
            f"[{name}] gate {out['models'][name]['gate']['passed']}, "
            f"selected {out['models'][name]['selected']}",
            flush=True,
        )
    return out


# --------------------------------------------------------------------------- evaluate


def _config_metrics(
    rankings: dict[str, Any],
    queries: list[dict[str, Any]],
    kinds: list[str],
    kind_of: dict[str, str],
) -> dict[str, Any]:
    pq = per_query_metrics(rankings, queries)
    within = per_query_metrics(rankings, queries, "first_relevant_rank_within_kind")
    query_kinds = np.array([q["kind"] for q in queries])
    return {
        "macro_mrr": macro("rr", pq),
        "macro_recall_at_10": macro("r10", pq),
        "macro_recall_at_1": macro("r1", pq),
        "within_kind_macro_mrr": macro("rr", within),
        "per_kind": {
            k: {
                m: float(np.mean([r[m] for r in pq.values() if r["kind"] == k]))
                for m in ("rr", "r10", "r1")
            }
            for k in kinds
        },
        "within_kind_per_kind_mrr": {
            k: float(np.mean([r["rr"] for r in within.values() if r["kind"] == k])) for k in kinds
        },
        "top10_composition": top_k_composition(
            [rankings[q["query_id"]] for q in queries], query_kinds, kind_of
        ),
    }


def decide(primary: dict[str, float]) -> str:
    if primary["ci_low"] > 0:
        return "omnievie-ahead"
    if primary["ci_high"] < 0:
        return "qwen3-vl-ahead"
    return "no-significant-difference"


def evaluate(
    split: Split,
    run_dir: Path,
    v1_run_dir: Path,
    selection: dict[str, Any],
    models: Sequence[str] = MODELS,
) -> dict[str, Any]:
    """Score the evaluation split with the committed selection; never refits anything."""
    if selection["dataset_sha256"] != split.sha256:
        raise SystemExit("selection was made on a different split")
    queries = split.eval_queries
    eval_ids = [q["query_id"] for q in queries]
    eval_kinds = np.array([q["kind"] for q in queries])
    kinds = [k for k in KINDS_ORDER if k in set(eval_kinds)]
    kind_of = {it["item_id"]: it["kind"] for it in split.items}
    item_kinds = split.item_kinds
    rel = relevance(queries, split.item_ids)
    report: dict[str, Any] = {
        "dataset": "calibrated-bakeoff-v1",
        "num_items": len(split.items),
        "fit_queries": len(split.fit_queries),
        "eval_queries_per_kind": {k: int((eval_kinds == k).sum()) for k in kinds},
        "models": {},
    }
    pqs: dict[tuple[str, str], dict[str, Any]] = {}
    for name in models:
        sel = selection["models"][name]
        if sel["selected"] not in SELECTABLE:
            raise SystemExit(f"[{name}] selected calibrator {sel['selected']!r} is not selectable")
        if not sel["gate"]["passed"]:
            raise SystemExit(f"[{name}] the v1 reproduction gate failed; frozen vectors unproven")
        path = run_dir / name / "scores.npz"
        if sha256_file(path) != sel["scores_sha256"]:
            raise SystemExit(f"[{name}] {path} changed since the selection was made")
        scores = load_scores(path, split=split, expect=expected_meta(split, v1_run_dir, name))
        rows = select_rows(np.arange(len(scores.query_ids)), scores.query_ids, eval_ids)
        prod = production_scores(name, scores, rows, item_kinds == "video")
        configs = {
            m: apply(Calibration.from_json(c), prod, item_kinds)
            for m, c in sel["calibrations"].items()
        }
        if name == "omnievie-4b":
            configs["raw-v1-scoring"] = scores.raw[rows].astype(np.float64)
        entry: dict[str, Any] = {"selected": sel["selected"], "configs": {}}
        for cfg, calibrated in configs.items():
            ranked = rank_rows(calibrated, rel, split.item_ids, item_kinds, eval_kinds)
            rankings = dict(zip(eval_ids, ranked, strict=True))
            entry["configs"][cfg] = _config_metrics(rankings, queries, kinds, kind_of)
            pqs[(name, cfg)] = per_query_metrics(rankings, queries)
            if cfg in ("none", sel["selected"]):
                entry["configs"][cfg]["first_relevant_rank"] = {
                    q: r["first_relevant_rank"] for q, r in rankings.items()
                }
        report["models"][name] = entry
    omni, qwen = (selection["models"][m]["selected"] for m in models)
    a, b = (models[0], omni), (models[1], qwen)
    primary = {m: paired_bootstrap(pqs[a], pqs[b], m) for m in ("rr", "r10")}
    secondary = {
        label: paired_bootstrap(pqs[x], pqs[y], "rr")
        for label, x, y in (
            (f"OmniEVIE {omni} vs none", a, (models[0], "none")),
            (f"Qwen3-VL {qwen} vs none", b, (models[1], "none")),
            (f"OmniEVIE {omni} vs Qwen3-VL none", a, (models[1], "none")),
            ("OmniEVIE none vs Qwen3-VL none", (models[0], "none"), (models[1], "none")),
        )
    }
    report.update(
        primary=primary,
        secondary=secondary,
        decision=decide(primary["rr"]),
        eval_query_ids=eval_ids,
        selection=selection,
    )
    return report


def render_markdown(report: dict[str, Any]) -> str:
    kinds = list(report["eval_queries_per_kind"])
    sizes = ", ".join(f"{n} {k}" for k, n in report["eval_queries_per_kind"].items())
    lines = [
        "# Calibrated mixed-corpus bakeoff: `calibrated-bakeoff-v1` (`media-index#10`)",
        "",
        f"Corpus: the v1 corpus unchanged ({report['num_items']} items, frozen v1 corpus vectors). "
        f"Calibration fitted and selected on the {report['fit_queries']} v1 queries; evaluated "
        f"once on fresh queries that share no text or relevant item with them ({sizes}).",
        "",
        "## Decision comparison (pre-registered)",
        "",
    ]
    names = list(report["models"])
    omni, qwen = (report["models"][m]["selected"] for m in names)
    p = report["primary"]
    lines += [
        f"OmniEVIE-4B (`{omni}`) minus Qwen3-VL-Embedding-2B (`{qwen}`), paired bootstrap "
        "(10,000 resamples of evaluation queries within kind):",
        "",
        f"- Δ macro MRR: **{_delta(p['rr'], 3)}**",
        f"- Δ macro R@10: {_delta(p['r10'], 3)}",
        f"- Outcome: **{report['decision']}**",
        "",
        "Secondary comparisons (no decision weight), Δ macro MRR [95% CI]:",
        "",
    ]
    lines += [f"- {label}: {_delta(d, 3)}" for label, d in report["secondary"].items()]
    lines += [
        "",
        "## Every configuration on the evaluation split",
        "",
        "`none` is the production score (OmniEVIE: normalized gated MaxSim; Qwen3-VL: cosine). "
        "`raw-v1-scoring` is v1's unnormalized OmniEVIE sum. `query-zscore` is exploratory "
        "only. The within-kind column is each model's ceiling for any per-kind calibration.",
        "",
        "| Model | Calibration | Macro MRR | Macro R@10 | Macro R@1 | "
        + " | ".join(f"{k} MRR" for k in kinds)
        + " | Within-kind macro MRR |",
        "|---|---|---:|---:|---:|" + "---:|" * len(kinds) + "---:|",
    ]
    for name, entry in report["models"].items():
        for cfg, m in entry["configs"].items():
            mark = " (selected)" if cfg == entry["selected"] else ""
            cells = " | ".join(f"{m['per_kind'][k]['rr']:.3f}" for k in kinds)
            lines.append(
                f"| `{name}` | `{cfg}`{mark} | **{m['macro_mrr']:.3f}** | "
                f"{m['macro_recall_at_10']:.3f} | {m['macro_recall_at_1']:.3f} | {cells} | "
                f"{m['within_kind_macro_mrr']:.3f} |"
            )
    lines += [
        "",
        "## Top-10 slots by item kind (share per query kind)",
        "",
        "| Model | Calibration | Query kind | " + " | ".join(kinds) + " |",
        "|---|---|---|" + "---:|" * len(kinds),
    ]
    for name, entry in report["models"].items():
        for cfg in dict.fromkeys(("none", entry["selected"])):
            comp = entry["configs"][cfg]["top10_composition"]
            for qk in kinds:
                cells = " | ".join(f"{comp[qk].get(k, 0.0):.2f}" for k in kinds)
                lines.append(f"| `{name}` | `{cfg}` | {qk} | {cells} |")
    lines += ["", "## Fit split: selection and v1 reproduction gate", ""]
    for name, sel in report["selection"]["models"].items():
        g = sel["gate"]
        cv = ", ".join(f"`{m}` {v:.3f}" for m, v in sel["cv_macro_mrr"].items())
        deltas = ", ".join(f"{k} {v['delta']:+.4f}" for k, v in g["per_kind"].items())
        lines += [
            f"- `{name}`: 5-fold CV macro MRR {cv}; selected `{sel['selected']}`. Gate "
            f"{'passed' if g['passed'] else 'FAILED'}: per-kind MRR vs v1 {deltas}; mean top-10 "
            f"overlap {g['mean_top10_overlap']:.3f}; identical first relevant rank "
            f"{g['exact_first_rank_share']:.1%} (revision `{sel['revision']}`).",
        ]
    lines += [
        "",
        "Pre-registration, known limitations (reused corpus, 28 SciFact text claims over 23 "
        "abstracts, ViDoRe document clustering, fixed-calibrator CIs, v1 shared-instruction "
        "Qwen3-VL baseline) and the backend decision are recorded in "
        "[`evals/README.md`](../README.md).",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- cli


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--source-root", type=Path, default=PUBLIC_ROOT)
    b.add_argument("--v1-dataset", type=Path, default=V1_DATASET)
    b.add_argument("--out", type=Path, default=DATASET)
    for name in ("encode", "select", "evaluate"):
        p = sub.add_parser(name)
        p.add_argument("--dataset", type=Path, default=DATASET)
        p.add_argument("--run-dir", type=Path, default=RUN_DIR)
        p.add_argument("--v1-run-dir", type=Path, default=V1_RUN_DIR)
        if name == "encode":
            p.add_argument("--models", nargs="+", default=list(MODELS))
        else:
            p.add_argument("--selection", type=Path, default=SELECTION)
        if name == "evaluate":
            p.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args(argv)

    if args.command == "build":
        if args.out.exists():
            raise SystemExit(f"{args.out} exists; the evaluation split is built once")
        dataset = build(args.source_root, args.v1_dataset)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.out, dataset)
        counts: dict[str, int] = {}
        for q in dataset["eval_queries"]:
            counts[q["kind"]] = counts.get(q["kind"], 0) + 1
        print(f"evaluation queries {counts} -> {args.out}")
        return 0
    split = load_split(args.dataset)
    if args.command == "encode":
        encode(split, args.run_dir, args.v1_run_dir, args.models)
    elif args.command == "select":
        if args.selection.exists():
            raise SystemExit(f"{args.selection} exists; the selection is made once")
        args.selection.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.selection, select(split, args.run_dir, args.v1_run_dir, MODELS))
    else:
        selection = json.loads(args.selection.read_text(encoding="utf-8"))
        report = evaluate(split, args.run_dir, args.v1_run_dir, selection)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.report.with_suffix(".json"), report)
        md_path = args.report.with_suffix(".md")
        md_tmp = md_path.with_suffix(".tmp.md")
        md_tmp.write_text(render_markdown(report), encoding="utf-8")
        os.replace(md_tmp, md_path)
        print(f"decision: {report['decision']} {report['primary']['rr']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
