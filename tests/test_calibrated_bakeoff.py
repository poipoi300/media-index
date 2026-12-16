"""Fresh-split building, score files and the fit/evaluate boundary of the calibrated bakeoff."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))

import calibrated_bakeoff as cb  # type: ignore[import-not-found]
import score_calibration as sc  # type: ignore[import-not-found]

KINDS = ("image", "video")


# --------------------------------------------------------------------------- split drawing


def _candidate(sid: str, kind: str, query: str, *rel: str, stratum: str | None = None) -> Any:
    return cb.Candidate(sid, kind, stratum or kind, query, tuple(rel))


def test_draw_eval_queries_never_overlaps_the_fit_split() -> None:
    fit = [
        {
            "query_id": "q-image-000",
            "query": "A dog runs.",
            "kind": "image",
            "relevant_ids": ["image:1"],
        },
        {
            "query_id": "q-text-000",
            "query": "Drug X is effective.",
            "kind": "text",
            "relevant_ids": ["text:7"],
        },
    ]
    corpus = {f"image:{i}" for i in range(10)} | {f"text:{i}" for i in range(10)}
    candidates = [
        _candidate("i0", "image", "a dog  runs", "image:5"),  # same text as a fit query
        _candidate("i1", "image", "A cat sleeps", "image:1"),  # a fit query's target
        _candidate("i2", "image", "Two kids play", "image:2"),
        _candidate("i3", "image", "Two kids play!", "image:3"),  # duplicate text: both dropped
        _candidate("i4", "image", "A red car", "image:4"),
        _candidate("i5", "image", "A blue boat", "image:6"),
        _candidate("t0", "text", "Drug X is not effective.", "text:7"),  # shares the abstract
        _candidate("t1", "text", "Gene Y raises Z", "text:8", "text:99"),  # abstract missing
        _candidate("t2", "text", "Protein P binds Q", "text:9"),
    ]
    counts: dict[tuple[str, str], int | None] = {("image", "image"): 2, ("text", "text"): None}
    first = cb.draw_eval_queries(candidates, fit, corpus, counts, seed=1)
    assert first == cb.draw_eval_queries(list(reversed(candidates)), fit, corpus, counts, seed=1)
    assert {q["source_id"] for q in first if q["kind"] == "image"} <= {"i4", "i5"}
    assert [q["source_id"] for q in first if q["kind"] == "text"] == ["t2"]
    assert [q["query_id"] for q in first] == ["e-image-000", "e-image-001", "e-text-000"]
    with pytest.raises(ValueError, match="3 queries requested, 2 eligible"):
        cb.draw_eval_queries(candidates, fit, corpus, {("image", "image"): 3}, seed=1)


def test_draw_eval_queries_multi_stratum_and_empty_relevance() -> None:
    corpus = {f"page:{i}" for i in range(6)}
    candidates = [
        _candidate("p0", "page", "empty rel", stratum="cs"),  # no relevant_ids -> dropped
        _candidate("p1", "page", "cs query 1", "page:0", stratum="cs"),
        _candidate("p2", "page", "cs query 2", "page:1", stratum="cs"),
        _candidate("p3", "page", "hr query 1", "page:2", stratum="hr"),
        _candidate("p4", "page", "hr query 2", "page:3", stratum="hr"),
    ]
    counts: dict[tuple[str, str], int | None] = {("page", "cs"): 1, ("page", "hr"): 2}
    drawn = cb.draw_eval_queries(candidates, [], corpus, counts, seed=7)
    assert [q["query_id"] for q in drawn] == ["e-page-000", "e-page-001", "e-page-002"]
    assert [q["stratum"] for q in drawn] == ["cs", "hr", "hr"]
    assert all(q["source_id"] != "p0" for q in drawn)


def _write_world(tmp_path: Path, n_fit: int = 20, n_eval: int = 20) -> tuple[Path, Path, Any]:
    """A tiny v1 dataset (two kinds) and a split file referencing it."""
    items = [
        {"item_id": f"{k}:{i:02d}", "kind": k, "path": f"/x/{k}{i}"}
        for k in KINDS
        for i in range(12)
    ]
    rng = np.random.default_rng(0)

    def queries(prefix: str, n: int) -> list[dict[str, Any]]:
        return [
            {
                "query_id": f"{prefix}-{KINDS[i % 2]}-{i:03d}",
                "query": f"{prefix} query {i}",
                "kind": KINDS[i % 2],
                "relevant_ids": [f"{KINDS[i % 2]}:{int(rng.integers(0, 12)):02d}"],
            }
            for i in range(n)
        ]

    v1 = {"items": items, "queries": queries("q", n_fit)}
    v1_path = tmp_path / "v1.json"
    v1_path.write_text(json.dumps(v1))
    split = {
        "corpus_from": str(v1_path),
        "corpus_sha256": cb.sha256_json(items),
        "fit_queries_sha256": cb.sha256_json(v1["queries"]),
        "eval_queries": queries("e", n_eval),
    }
    split_path = tmp_path / "split.json"
    split_path.write_text(json.dumps(split))
    return v1_path, split_path, cb.load_split(split_path)


def test_load_split_rejects_a_changed_corpus_and_colliding_ids(tmp_path: Path) -> None:
    v1_path, split_path, split = _write_world(tmp_path)
    assert len(split.fit_queries) == 20 and len(split.eval_queries) == 20
    v1 = json.loads(v1_path.read_text())
    v1["items"][0]["path"] = "/elsewhere"
    v1_path.write_text(json.dumps(v1))
    with pytest.raises(ValueError, match="corpus"):
        cb.load_split(split_path)

    v1["items"][0]["path"] = "/x/image0"
    v1["queries"][0]["query"] = "altered fit query"
    v1_path.write_text(json.dumps(v1))
    with pytest.raises(ValueError, match="v1 queries"):
        cb.load_split(split_path)

    v1["queries"][0]["query"] = "q query 0"
    v1_path.write_text(json.dumps(v1))
    data = json.loads(split_path.read_text())
    data["eval_queries"][0]["query_id"] = v1["queries"][0]["query_id"]
    split_path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="collide"):
        cb.load_split(split_path)


# --------------------------------------------------------------------------- score files


def _scores_for(split: Any, *, seed: int, video_shift: float = -0.3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    kinds = split.item_kinds
    raw = rng.normal(0.4, 0.05, size=(len(split.query_ids), len(split.items)))
    raw[:, kinds == "video"] += video_shift
    rel = cb.relevance(split.fit_queries + split.eval_queries, split.item_ids)
    raw[rel] += 0.15
    return raw


def test_score_files_round_trip_and_reject_mismatches(tmp_path: Path) -> None:
    _, _, split = _write_world(tmp_path)
    raw = _scores_for(split, seed=1)
    meta = {
        "model": "qwen3-vl-2b",
        "dataset_sha256": split.sha256,
        "reps_sha256": {},
        "gdn_kernel": "torch",
    }
    path = tmp_path / "run" / "qwen3-vl-2b" / "scores.npz"

    def save(**over: Any) -> None:
        kw: dict[str, Any] = (
            dict(
                query_ids=split.query_ids,
                item_ids=split.item_ids,
                scores=raw,
                weight_sums=np.zeros((len(raw), 0)),
                meta=meta,
            )
            | over
        )
        cb.save_scores(path, **kw)

    save()
    assert sorted(p.name for p in path.parent.iterdir()) == ["scores.npz"]
    loaded = cb.load_scores(path, split=split, expect=meta)
    np.testing.assert_array_equal(loaded.raw, raw.astype(np.float32))
    bad: list[tuple[dict[str, Any], str]] = [
        ({"item_ids": list(reversed(split.item_ids))}, "item ids"),
        ({"query_ids": [*split.query_ids[:-1], "other"]}, "query ids"),
        ({"scores": np.where(np.eye(*raw.shape) > 0, np.nan, raw)}, "non-finite"),
        ({"weight_sums": np.zeros((1, 0))}, "weight_sums"),
        ({"weight_sums": np.full((len(raw), 2), np.nan)}, "weight_sums"),
        ({"weight_sums": np.zeros((len(raw), 2))}, "weight_sums"),
        ({"meta": meta | {"reps_sha256": {"reps-image.npz": "0"}}}, "metadata"),
    ]
    for over, message in bad:
        save(**over)
        with pytest.raises(ValueError, match=message):
            cb.load_scores(path, split=split, expect=meta)
    # OmniEVIE score files must carry both (general, video) weight sums.
    omni_meta = meta | {"model": "omnievie-4b"}
    save(meta=omni_meta, weight_sums=np.zeros((len(raw), 0)))
    with pytest.raises(ValueError, match="weight_sums"):
        cb.load_scores(path, split=split, expect=omni_meta)


@dataclass(frozen=True)
class _QueryEncoding:
    text: str
    weights: np.ndarray


class _FakeEncoder:
    """OmniEVIE-shaped: each query becomes a (general, video) pair; records each call."""

    representation = "multi_vector_int8"

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def encode_queries(self, queries: list[str]) -> list[tuple[_QueryEncoding, _QueryEncoding]]:
        self.calls.append(list(queries))
        return [
            (_QueryEncoding(q, np.ones(3, np.float32)), _QueryEncoding(q, np.ones(5, np.float32)))
            for q in queries
        ]

    def score(self, rep: Any, corpus: dict[str, Any], kinds: dict[str, str]) -> dict[str, float]:
        return {u: float(len(rep[0].text) * 100 + int(u.split(":")[1])) for u in corpus}


def test_score_split_encodes_fit_and_eval_queries_in_separate_calls(tmp_path: Path) -> None:
    _, _, split = _write_world(tmp_path)
    enc = _FakeEncoder()
    shuffled_corpus = {u: None for u in reversed(split.item_ids)}
    raw, weight_sums = cb.score_split(enc, split, shuffled_corpus)
    assert enc.calls == [
        [q["query"] for q in split.fit_queries],
        [q["query"] for q in split.eval_queries],
    ]
    q0 = split.fit_queries[0]["query"]
    assert raw[0].tolist() == [len(q0) * 100 + int(u.split(":")[1]) for u in split.item_ids]
    np.testing.assert_array_equal(weight_sums, np.tile([3.0, 5.0], (len(raw), 1)))


def test_encode_refuses_the_v1_run_dir_and_online_hub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, split = _write_world(tmp_path)
    v1_run = tmp_path / "runs" / "public-bakeoff-v1"
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    with pytest.raises(SystemExit, match="HF_HUB_OFFLINE"):
        cb.encode(split, tmp_path / "new", v1_run, ["qwen3-vl-2b"])
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    for target in (v1_run, v1_run / "nested"):
        with pytest.raises(SystemExit, match="v1 run directory"):
            cb.encode(split, target, v1_run, ["qwen3-vl-2b"])


# --------------------------------------------------------------------------- select / evaluate


def _write_scores(tmp_path: Path, split: Any, run_dir: Path, v1_run: Path) -> None:
    for seed, name in enumerate(cb.MODELS):
        raw = _scores_for(split, seed=seed + 10)
        weight_sums = np.full(
            (len(raw), 2), 1 / (1 + sc.OMNIEVIE_NOISE_BETA * (1 - sc.OMNIEVIE_NOISE_THETA))
        )
        meta = cb.expected_meta(split, v1_run, name) | {"revision": "abc"}
        cb.save_scores(
            run_dir / name / "scores.npz",
            query_ids=split.query_ids,
            item_ids=split.item_ids,
            scores=raw,
            weight_sums=weight_sums if name == "omnievie-4b" else np.zeros((len(raw), 0)),
            meta=meta,
        )
        fit_kinds = np.array([q["kind"] for q in split.fit_queries])
        rows = sc.rank_rows(
            raw[: len(split.fit_queries)],
            cb.relevance(split.fit_queries, split.item_ids),
            split.item_ids,
            split.item_kinds,
            fit_kinds,
        )
        (v1_run / name).mkdir(parents=True, exist_ok=True)
        (v1_run / name / "rankings.json").write_text(
            json.dumps({q["query_id"]: r for q, r in zip(split.fit_queries, rows, strict=True)})
        )


def test_selection_ignores_every_evaluation_row(tmp_path: Path) -> None:
    """Calibration is fitted without the evaluated queries: wild evaluation scores and moved
    labels leave the gate, the cross-validated scores and every fitted parameter unchanged."""
    _, _, split = _write_world(tmp_path)
    raw = _scores_for(split, seed=3)
    n_fit = len(split.fit_queries)
    weight_sums = np.full((len(raw), 2), 2.0)
    fit_kinds = np.array([q["kind"] for q in split.fit_queries])
    rows = sc.rank_rows(
        raw[:n_fit],
        cb.relevance(split.fit_queries, split.item_ids),
        split.item_ids,
        split.item_kinds,
        fit_kinds,
    )
    v1_rankings = {q["query_id"]: r for q, r in zip(split.fit_queries, rows, strict=True)}

    def run(matrix: np.ndarray, sums: np.ndarray, eval_queries: list[dict[str, Any]]) -> Any:
        s = cb.Split(split.items, split.fit_queries, eval_queries, split.sha256)
        return cb.select_model(
            "omnievie-4b", s, cb.Scores(matrix, sums, split.query_ids, {}), v1_rankings
        )

    base = run(raw, weight_sums, split.eval_queries)
    wild = raw.copy()
    wild[n_fit:] = np.random.default_rng(4).normal(50, 30, size=wild[n_fit:].shape)
    sums = weight_sums.copy()
    sums[n_fit:] = 0.01
    moved = [
        q | {"relevant_ids": [f"video:{(i * 7) % 12:02d}"]}
        for i, q in enumerate(split.eval_queries)
    ]
    assert run(wild, sums, moved) == base
    assert base["gate"]["passed"]


def test_evaluate_reports_and_refuses_unproven_or_changed_inputs(tmp_path: Path) -> None:
    _, _, split = _write_world(tmp_path, n_fit=40, n_eval=30)
    run_dir, v1_run = tmp_path / "run", tmp_path / "v1run"
    _write_scores(tmp_path, split, run_dir, v1_run)
    selection = cb.select(split, run_dir, v1_run, cb.MODELS)
    assert all(m["gate"]["passed"] for m in selection["models"].values())

    report = cb.evaluate(split, run_dir, v1_run, selection)
    assert report["decision"] == cb.decide(report["primary"]["rr"])
    assert report["eval_query_ids"] == [q["query_id"] for q in split.eval_queries]
    omni = report["models"]["omnievie-4b"]
    assert {"none", "kind-zscore", "kind-softmax", "query-zscore", "raw-v1-scoring"} == set(
        omni["configs"]
    )
    for entry in report["models"].values():
        for cfg in entry["configs"].values():
            assert cfg["macro_mrr"] <= cfg["within_kind_macro_mrr"] + 1e-12
    markdown = cb.render_markdown(report)
    assert "Decision comparison (pre-registered)" in markdown and "(selected)" in markdown

    failed = json.loads(json.dumps(selection))
    failed["models"]["qwen3-vl-2b"]["gate"]["passed"] = False
    with pytest.raises(SystemExit, match="gate failed"):
        cb.evaluate(split, run_dir, v1_run, failed)
    other_split = json.loads(json.dumps(selection)) | {"dataset_sha256": "0"}
    with pytest.raises(SystemExit, match="different split"):
        cb.evaluate(split, run_dir, v1_run, other_split)
    changed = json.loads(json.dumps(selection))
    changed["models"]["omnievie-4b"]["scores_sha256"] = "0"
    with pytest.raises(SystemExit, match="changed since the selection"):
        cb.evaluate(split, run_dir, v1_run, changed)
    exploratory = json.loads(json.dumps(selection))
    exploratory["models"]["omnievie-4b"]["selected"] = "query-zscore"
    with pytest.raises(SystemExit, match="not selectable"):
        cb.evaluate(split, run_dir, v1_run, exploratory)


def test_config_metrics_aligns_rankings_by_query_id() -> None:
    queries = [
        {"query_id": "q-img", "kind": "image"},
        {"query_id": "q-vid", "kind": "video"},
    ]
    # Reversed dict order relative to ``queries`` must not swap top-10 composition.
    rankings = {
        "q-vid": {
            "first_relevant_rank": 1,
            "first_relevant_rank_within_kind": 1,
            "top": ["video:0"],
        },
        "q-img": {
            "first_relevant_rank": 1,
            "first_relevant_rank_within_kind": 1,
            "top": ["image:0"],
        },
    }
    metrics = cb._config_metrics(
        rankings, queries, ["image", "video"], {"image:0": "image", "video:0": "video"}
    )
    assert metrics["top10_composition"] == {"image": {"image": 1.0}, "video": {"video": 1.0}}


@pytest.mark.parametrize(
    ("low", "high", "outcome"),
    [
        (0.01, 0.05, "omnievie-ahead"),
        (-0.01, 0.05, "no-significant-difference"),
        (-0.05, -0.01, "qwen3-vl-ahead"),
    ],
)
def test_decide_follows_the_ci(low: float, high: float, outcome: str) -> None:
    assert cb.decide({"diff": (low + high) / 2, "ci_low": low, "ci_high": high}) == outcome
