"""CPU checks for the batch-drift eval's queries, scoring, statistics and decision rule."""

import argparse
import hashlib
import json
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evals import omnievie_batch_drift as drift_mod
from evals.omnievie_batch_drift import (
    CALL_SIZE,
    MRR_MARGIN,
    R10_MARGIN,
    _encode_queries,
    _foreign_vram_mib,
    best_match_cosine,
    bootstrap_mean_ci,
    calls,
    decision,
    encode,
    extended_queries,
    first_relevant_rank,
    gated_scores,
    load_queries,
    load_query_weights,
    main,
    padded_codes,
    ranking,
    record_agreement,
    reproducibility,
    save_query_weights,
    sign_test,
    summarize,
    top_ties,
    verdict,
)
from evals.run_bakeoff import save_reps

from media_index import omnievie_backend
from media_index.multivector import gated_noise_floor_maxsim, record_from_unit_vectors
from media_index.omnievie_backend import (
    DEFAULT_OMNIEVIE_PEAK_VRAM_MIB,
    EncodedQueryTokens,
    OmniEVIE4BBackend,
)


def _ci(diff: float, low: float, high: float) -> dict[str, float]:
    return {"diff": diff, "ci_low": low, "ci_high": high}


def test_extended_queries_keep_only_complete_qrels_in_a_fixed_order() -> None:
    items = [
        {"item_id": "image:a.jpg"},
        {"item_id": "page:vidore_v3_hr:1"},
        {"item_id": "page:vidore_v3_hr:2"},
        {"item_id": "text:10"},
        {"item_id": "text:11"},
    ]
    flickr = [
        {"filename": "a.jpg", "raw": json.dumps(["one", "two"])},
        {"filename": "missing.jpg", "raw": json.dumps(["gone"])},
    ]
    vidore = {
        "vidore_v3_hr": [("q1", "both pages", ["1", "2"]), ("q2", "half missing", ["2", "9"])],
    }
    claims = {"7": "claim seven", "30": "claim thirty", "4": "claim four"}
    qrels = {"30": ["11"], "7": ["10", "11"], "4": ["12"]}
    queries = extended_queries(items, flickr, vidore, claims, qrels)
    assert [q["query_id"] for q in queries] == [
        "image:a.jpg:0",
        "image:a.jpg:1",
        "page:vidore_v3_hr:q1",
        "text:7",
        "text:30",
    ]
    assert queries[2]["relevant_ids"] == ["page:vidore_v3_hr:1", "page:vidore_v3_hr:2"]
    assert {q["kind"] for q in queries} == {"image", "page", "text"}


def test_gated_scores_equal_the_per_item_production_score() -> None:
    rng = np.random.default_rng(1)
    records = [
        record_from_unit_vectors(rng.standard_normal((k, 64)).astype(np.float32))
        for k in (3, 128, 40)
    ]
    query = rng.standard_normal((12, 64)).astype(np.float32)
    weights = rng.uniform(0.2, 1.8, 12).astype(np.float32)
    codes, valid = padded_codes([r.centroids_i8 for r in records])
    expected = [
        gated_noise_floor_maxsim(query, weights, r.dequantized_centroids()) for r in records
    ]
    assert gated_scores(query, weights, codes, valid) == pytest.approx(expected, abs=1e-6)


def test_ranking_breaks_ties_by_item_position() -> None:
    scores = np.array([0.5, 0.9, 0.9, 0.1, 0.9])
    order = ranking(scores)
    assert order.tolist() == [1, 2, 4, 0, 3]
    assert first_relevant_rank(order, {4, 0}) == 3
    assert top_ties(scores, order, k=2)
    # Boundary tie between rank k and k+1 also counts as a tie in the top k.
    boundary = np.array([0.9, 0.5, 0.5, 0.1])
    assert top_ties(boundary, ranking(boundary), k=2)
    assert not top_ties(np.array([0.3, 0.2, 0.1]), ranking(np.array([0.3, 0.2, 0.1])), k=2)
    with pytest.raises(ValueError, match="relevant"):
        first_relevant_rank(order, {9})


def test_bootstrap_of_no_change_is_exactly_zero() -> None:
    assert bootstrap_mean_ci(np.zeros(100), n_boot=200) == _ci(0.0, 0.0, 0.0)
    result = bootstrap_mean_ci(np.full(50, 0.25), n_boot=200)
    assert result == pytest.approx(_ci(0.25, 0.25, 0.25))
    with pytest.raises(ValueError, match="non-empty"):
        bootstrap_mean_ci(np.zeros(0))


def test_bootstrap_interval_covers_a_noisy_mean_and_is_seeded() -> None:
    diffs = np.random.default_rng(2).normal(0.05, 0.1, 400)
    first = bootstrap_mean_ci(diffs, n_boot=2000)
    assert first["ci_low"] < diffs.mean() < first["ci_high"]
    assert first["ci_high"] - first["ci_low"] == pytest.approx(4 * 0.1 / 20, rel=0.2)
    assert bootstrap_mean_ci(diffs, n_boot=2000) == first


def test_bootstrap_cluster_resampling_reflects_grouped_captions() -> None:
    rng = np.random.default_rng(7)
    per_image = rng.normal(0.0, 0.1, 200)
    diffs = np.repeat(per_image, 5)
    clusters = [f"image:{i}" for i in range(200) for _ in range(5)]
    iid = bootstrap_mean_ci(diffs, n_boot=2000, seed=0)
    clustered = bootstrap_mean_ci(diffs, clusters=clusters, n_boot=2000, seed=0)
    iid_width = iid["ci_high"] - iid["ci_low"]
    clustered_width = clustered["ci_high"] - clustered["ci_low"]
    assert clustered["diff"] == pytest.approx(iid["diff"])
    assert clustered_width / iid_width == pytest.approx(np.sqrt(5.0), rel=0.15)
    with pytest.raises(ValueError, match="clusters length"):
        bootstrap_mean_ci(diffs, clusters=clusters[:-1])


def test_sign_test_is_exact_and_two_sided() -> None:
    assert sign_test(0, 0) == 1.0
    assert sign_test(5, 0) == pytest.approx(2 / 32)
    assert sign_test(0, 10) == pytest.approx(2 / 1024)
    assert sign_test(3, 3) == 1.0
    # Large n (> 1024) must not overflow float conversion.
    assert sign_test(600, 600) == 1.0
    assert sign_test(2500, 2500) == 1.0
    p_large = sign_test(2400, 2600)
    assert 0.0 < p_large < 0.01


def test_query_weights_round_trip_variable_lengths(tmp_path: Path) -> None:
    path = tmp_path / "weights.npz"
    weights = {
        "q0": np.array([1.0], dtype=np.float32),
        "q1": np.array([0.25, 0.75, 1.5], dtype=np.float32),
        "q2": np.array([0.1, 0.2, 0.3, 0.4, 0.5], dtype=np.float32),
    }
    save_query_weights(path, weights)
    loaded = load_query_weights(path)
    assert list(loaded) == list(weights)
    for qid, expected in weights.items():
        assert loaded[qid].shape == expected.shape
        assert np.array_equal(loaded[qid], expected)


@pytest.mark.parametrize(
    ("mrr", "r10", "expected"),
    [
        (_ci(0.0, 0.0, 0.0), _ci(0.0, 0.0, 0.0), "unaffected"),
        # Bounds on the margins still count as inside.
        (_ci(0.0, -MRR_MARGIN, MRR_MARGIN), _ci(0.0, -R10_MARGIN, R10_MARGIN), "unaffected"),
        # Excludes 0 but lies within the margins: equivalent, not affected.
        (_ci(0.005, 0.002, 0.008), _ci(0.0, 0.0, 0.0), "unaffected"),
        # Straddles the margin with the point on it: inconclusive.
        (_ci(MRR_MARGIN, 0.005, 0.015), _ci(0.0, 0.0, 0.0), "inconclusive"),
        (_ci(0.0, -0.02, 0.02), _ci(0.0, 0.0, 0.0), "inconclusive"),
        (_ci(-0.03, -0.05, -0.012), _ci(0.0, 0.0, 0.0), "affected"),
        (_ci(0.0, 0.0, 0.0), _ci(0.03, 0.021, 0.04), "affected"),
        # Outside the margin but the interval reaches 0: not shown, so inconclusive.
        (_ci(-0.03, -0.06, 0.001), _ci(0.0, 0.0, 0.0), "inconclusive"),
    ],
)
def test_verdict_boundaries(mrr: dict[str, float], r10: dict[str, float], expected: str) -> None:
    assert verdict(mrr, r10) == expected


def test_decision_uses_visual_kinds_for_the_issue_and_text_for_a_follow_up() -> None:
    clean = decision({"image": "unaffected", "page": "unaffected", "text": "unaffected"})
    assert clean["visual"].startswith("unaffected") and clean["text"] == "none"
    mixed = decision({"image": "unaffected", "page": "inconclusive", "text": "affected"})
    assert mixed["visual"].startswith("measure the options")
    assert mixed["text"] == "file a follow-up issue for text"


def test_best_match_cosine_handles_different_centroid_counts() -> None:
    a = np.eye(4)[:2]
    assert best_match_cosine(a, a) == pytest.approx(1.0)
    # b has a's two centroids plus one orthogonal: a matches fully, b's extra matches nothing.
    b = np.eye(4)[:3]
    assert best_match_cosine(a, b) == pytest.approx(2 / 3)
    assert best_match_cosine(b, a) == pytest.approx(2 / 3)


def test_record_agreement_counts_identical_and_changed_records() -> None:
    cents = [np.eye(4, dtype=np.int8)[:2] * 127, np.eye(4, dtype=np.int8)[:3] * 127]
    means = np.eye(4)[:2]
    same = record_agreement(cents, means, [c.copy() for c in cents], means.copy())
    assert same["share_identical"] == 1.0 and same["share_k_differs"] == 0.0
    changed = record_agreement(cents, means, [cents[0], cents[1][:2]], means.copy())
    assert changed["share_identical"] == 0.5 and changed["share_k_differs"] == 0.5
    assert changed["best_match_centroid_cosine"]["min"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="item counts"):
        record_agreement(cents, means, cents[:1], means[:1])


def test_calls_are_fixed_dataset_order_chunks() -> None:
    ids = [str(i) for i in range(70)]
    chunks = calls(ids)
    assert [len(c) for c in chunks] == [CALL_SIZE, CALL_SIZE, 70 - 2 * CALL_SIZE]
    assert [i for c in chunks for i in c] == ids


@pytest.mark.parametrize("size", [(1700, 2200), (1654, 2339), (2339, 1654)])
def test_default_vram_runs_every_bakeoff_page_alone(size: tuple[int, int]) -> None:
    """The record's premise: at the default budget, cap 8 cannot batch these pages."""
    backend = OmniEVIE4BBackend(max_batch_size=8, peak_vram_mib=DEFAULT_OMNIEVIE_PEAK_VRAM_MIB)
    assert backend._image_batch_limit(*size) == 1
    assert OmniEVIE4BBackend(max_batch_size=8, peak_vram_mib=16384)._image_batch_limit(*size) == 2


# ---------------------------------------------------------------------- summarize end to end


def _fake_run(tmp_path: Path, *, flip: bool) -> tuple[Path, Path]:
    """Two arms over 6 photos, 4 pages and 4 texts; ``flip`` changes arm B's first photo."""
    rng = np.random.default_rng(3)
    kinds = {"image": 6, "page": 4, "text": 4}
    items = [{"item_id": f"{k}:{i}", "kind": k} for k, n in kinds.items() for i in range(n)]
    dataset = tmp_path / "dataset.json"
    dataset.write_text(json.dumps({"items": items}))
    run_dir = tmp_path / "run"
    queries: list[dict[str, Any]] = []
    vectors: dict[str, np.ndarray] = {}
    weights: dict[str, np.ndarray] = {}
    for label in ("A", "B"):
        (run_dir / label).mkdir(parents=True)
    for kind, n in kinds.items():
        cents_a: dict[str, np.ndarray] = {}
        means_a: dict[str, np.ndarray] = {}
        for i in range(n):
            rec = record_from_unit_vectors(rng.standard_normal((5, 64)).astype(np.float32))
            cents_a[f"{kind}:{i}"] = rec.centroids_i8
            means_a[f"{kind}:{i}"] = rec.mean_f32
            qid = f"q-{kind}-{i}"
            # Vary query token length across queries to exercise variable-length weight storage.
            q_len = 1 + (i % 4)
            vectors[qid] = np.repeat(rec.centroids_i8[:1].astype(np.float32), q_len, axis=0)
            weights[qid] = np.linspace(0.5, 1.5, q_len, dtype=np.float32)
            queries.append({"query_id": qid, "kind": kind, "relevant_ids": [f"{kind}:{i}"]})
        cents_b = {k: v.copy() for k, v in cents_a.items()}
        if kind == "image" and flip:
            # Arm B points the first photo's centroids away from its query.
            cents_b["image:0"] = -cents_a["image:0"]
        for label, cents in (("A", cents_a), ("B", cents_b)):
            save_reps(run_dir / label / f"{kind}-centroids.npz", cents)
            save_reps(run_dir / label / f"{kind}-means.npz", means_a)
        (run_dir / "B" / f"{kind}-batch.json").write_text(
            json.dumps({f"{kind}:{i}": 2 if i < 2 else 1 for i in range(n)})
        )
    (run_dir / "queries.json").write_text(json.dumps(queries))
    save_reps(run_dir / "queries-on-vectors.npz", vectors)
    save_query_weights(run_dir / "queries-on-weights.npz", weights)
    return dataset, run_dir


def test_summarize_finds_identical_arms_unaffected(tmp_path: Path) -> None:
    dataset, run_dir = _fake_run(tmp_path, flip=False)
    result = summarize(dataset, run_dir, reference="A", other="B")
    for kind in ("image", "page", "text"):
        entry = result["kinds"][kind]
        assert entry["verdict"] == "unaffected"
        assert entry["retrieval"]["mrr"] == pytest.approx({"a": 1, "b": 1, **_ci(0, 0, 0)})
        assert entry["retrieval"]["top10_overlap_mean"] == 1.0
        assert entry["records"]["share_identical"] == 1.0
        assert entry["three_stage_top10_overlap_mean"] == 1.0
        assert entry["three_stage_top10_identical_share"] == 1.0
        assert entry["retrieval_relevant_batched"]["queries"] == 2
        assert entry["batch_sizes"] == {"1": entry["items"] - 2, "2": 2}
    assert result["kinds"]["image"]["retrieval"]["bootstrap_unit"] == "cluster"
    assert result["kinds"]["image"]["retrieval"]["clusters"] == 6
    assert result["kinds"]["page"]["retrieval"]["bootstrap_unit"] == "query"
    assert result["decision"]["visual"].startswith("unaffected")


def test_summarize_reports_a_changed_record(tmp_path: Path) -> None:
    dataset, run_dir = _fake_run(tmp_path, flip=True)
    result = summarize(dataset, run_dir, reference="A", other="B", three_stage=False)
    image = result["kinds"]["image"]
    assert image["records"]["share_identical"] == pytest.approx(5 / 6)
    assert image["retrieval"]["rank_changed"] == {"better": 0, "worse": 1, "sign_test_p": 1.0}
    assert image["retrieval"]["mrr"]["diff"] < 0
    assert result["kinds"]["page"]["records"]["share_identical"] == 1.0


def test_reproducibility_compares_the_repeated_prefix(tmp_path: Path) -> None:
    dataset, run_dir = _fake_run(tmp_path, flip=True)
    assert reproducibility(run_dir, dataset, "A", "A") == {
        k: {"items": n, "identical": n} for k, n in (("image", 6), ("page", 4), ("text", 4))
    }
    assert reproducibility(run_dir, dataset, "A", "B")["image"] == {"items": 6, "identical": 5}


def test_summarize_cli_writes_the_report(tmp_path: Path) -> None:
    dataset, run_dir = _fake_run(tmp_path, flip=False)
    out = tmp_path / "nested" / "summary.json"
    argv = ["summarize", "--dataset", str(dataset), "--run-dir", str(run_dir)]
    argv += ["--reference", "A", "--other", "B", "--repeat", "B", "--out", str(out)]
    assert main(argv) == 0
    report = json.loads(out.read_text())
    assert report["kinds"]["page"]["verdict"] == "unaffected"
    assert report["reproducibility"]["text"] == {"items": 4, "identical": 4}


def test_summarize_validates_arm_metadata_and_supports_distinct_flags(tmp_path: Path) -> None:
    dataset, run_dir = _fake_run(tmp_path, flip=False)
    # Mirror queries for flag="off" so reference_flag != other_flag can be compared.
    vecs, wts = load_queries(run_dir, "on")
    save_reps(run_dir / "queries-off-vectors.npz", vecs)
    save_query_weights(run_dir / "queries-off-weights.npz", wts)
    dataset_sha = hashlib.sha256(dataset.read_bytes()).hexdigest()
    base_cfg = {
        "dataset_sha256": dataset_sha,
        "snapshot": "snap-1",
        "backend_sha256": "abc123",
    }
    (run_dir / "A" / "arm.json").write_text(
        json.dumps({"config": {**base_cfg, "reduced_precision_reduction": True}})
    )
    (run_dir / "B" / "arm.json").write_text(
        json.dumps({"config": {**base_cfg, "reduced_precision_reduction": False}})
    )

    ok = summarize(
        dataset, run_dir, reference="A", other="B", reference_flag="on", other_flag="off"
    )
    assert ok["kinds"]["image"]["verdict"] == "unaffected"

    # Wrong flag for arm B must fail fast.
    with pytest.raises(ValueError, match="reduced_precision_reduction"):
        summarize(dataset, run_dir, reference="A", other="B", reference_flag="on", other_flag="on")

    # Mismatched snapshot between arms must fail fast.
    (run_dir / "B" / "arm.json").write_text(
        json.dumps(
            {"config": {**base_cfg, "snapshot": "snap-2", "reduced_precision_reduction": False}}
        )
    )
    with pytest.raises(ValueError, match="snapshot"):
        summarize(dataset, run_dir, reference="A", other="B", reference_flag="on", other_flag="off")

    # Mismatched dataset sha must fail fast.
    (run_dir / "B" / "arm.json").write_text(
        json.dumps(
            {
                "config": {
                    **base_cfg,
                    "dataset_sha256": "deadbeef",
                    "reduced_precision_reduction": False,
                }
            }
        )
    )
    with pytest.raises(ValueError, match="dataset_sha256"):
        summarize(dataset, run_dir, reference="A", other="B", reference_flag="on", other_flag="off")

    # Empty queries for one kind are skipped without crashing.
    (run_dir / "B" / "arm.json").write_text(
        json.dumps({"config": {**base_cfg, "reduced_precision_reduction": False}})
    )
    queries = json.loads((run_dir / "queries.json").read_text())
    (run_dir / "queries.json").write_text(json.dumps([q for q in queries if q["kind"] != "text"]))
    no_text = summarize(
        dataset, run_dir, reference="A", other="B", reference_flag="on", other_flag="off"
    )
    assert "text" not in no_text["kinds"]
    assert "image" in no_text["kinds"]


def test_foreign_vram_mib_ignores_non_numeric_lines(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = types.SimpleNamespace(
        stdout="NVIDIA-SMI has failed, error\n999999, 512\nnot_a_pid, 128\n"
    )
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: fake)
    assert _foreign_vram_mib() == 512


def test_encode_cpu_stub_tracks_text_batches_provenance_flag_and_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Build a tiny fake torch module and fake OmniEVIE4BBackend so encode() runs on CPU.
    matmul = types.SimpleNamespace(allow_tf32=False, allow_bf16_reduced_precision_reduction=True)
    fake_torch = types.ModuleType("torch")
    fake_torch.version = types.SimpleNamespace(cuda="13.0")  # type: ignore[attr-defined]
    fake_torch.cuda = types.SimpleNamespace(get_device_name=lambda: "StubGPU")  # type: ignore[attr-defined]
    fake_torch.backends = types.SimpleNamespace(  # type: ignore[attr-defined]
        cuda=types.SimpleNamespace(matmul=matmul),
        cudnn=types.SimpleNamespace(allow_tf32=False),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    fake_gdn = types.ModuleType("evals.gdn_kernels")
    fake_gdn.select_gdn_kernel = lambda _k: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "evals.gdn_kernels", fake_gdn)
    monkeypatch.setattr(drift_mod, "_foreign_vram_mib", lambda: 0)

    rng = np.random.default_rng(11)
    records_by_text: dict[str, Any] = {}

    class StubBackend:
        def __init__(self, **kw: Any) -> None:
            self.kw = kw
            self._model = None
            self.unloaded = False

        def _ensure_loaded(self, _device: str) -> None:
            return None

        def unload_gpu(self) -> None:
            self.unloaded = True

        @staticmethod
        def _image_tokens(*_a: Any) -> list[Any]:
            return []

        def encode_texts_multi_vector(self, texts: list[str]) -> list[Any]:
            batches = omnievie_backend._length_sorted_batches(
                [len(t) for t in texts],
                max_batch_size=int(self.kw["max_batch_size"]),
                max_batch_tokens=4096,
            )
            assert sum(len(b) for b in batches) == len(texts)
            out = []
            for t in texts:
                if t not in records_by_text:
                    records_by_text[t] = record_from_unit_vectors(
                        rng.standard_normal((4, 64)).astype(np.float32)
                    )
                out.append(records_by_text[t])
            return out

        def encode_query_with_weights(self, text: str, *, target: str) -> EncodedQueryTokens:
            assert target == "general"
            length = max(1, len(text.split()))
            seed = sum(ord(ch) for ch in text)
            qrng = np.random.default_rng(seed)
            return EncodedQueryTokens(
                vectors=qrng.standard_normal((length, 64)).astype(np.float32),
                weights=np.linspace(0.5, 1.5, length, dtype=np.float32),
            )

    monkeypatch.setattr(omnievie_backend, "OmniEVIE4BBackend", StubBackend)
    original_sorter = omnievie_backend._length_sorted_batches

    dataset_path = tmp_path / "dataset.json"
    items = [{"item_id": f"text:{i}", "kind": "text", "text": f"doc {i} body"} for i in range(4)]
    dataset_path.write_text(json.dumps({"items": items}))
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    queries = [
        {"query_id": "q0", "query": "one", "kind": "text", "relevant_ids": ["text:0"]},
        {"query_id": "q1", "query": "two words here", "kind": "text", "relevant_ids": ["text:1"]},
    ]
    (run_dir / "queries.json").write_text(json.dumps(queries))
    snap = tmp_path / "snap"
    snap.mkdir()

    def make_args(**overrides: Any) -> argparse.Namespace:
        base = {
            "dataset": dataset_path,
            "snapshot": snap,
            "run_dir": run_dir,
            "label": "off-cap2",
            "cap": 2,
            "flag_off": True,
            "peak_vram_mib": 16384,
            "kinds": ["text"],
            "limit": 0,
            "budget_s": 1200.0,
            "queries": True,
        }
        base.update(overrides)
        return argparse.Namespace(**base)

    encode(make_args())
    # Global cuBLAS flag and module-level monkeypatch must be restored on exit.
    assert matmul.allow_bf16_reduced_precision_reduction is True
    assert omnievie_backend._length_sorted_batches is original_sorter

    arm_meta = json.loads((run_dir / "off-cap2" / "arm.json").read_text())
    assert arm_meta["config"]["reduced_precision_reduction"] is False
    assert arm_meta["provenance"]["matmul"]["allow_bf16_reduced_precision_reduction"] is False

    # text-batch.json must record each document's batch size (cap 2 -> two batches of 2).
    text_batch = json.loads((run_dir / "off-cap2" / "text-batch.json").read_text())
    assert text_batch == {f"text:{i}": 2 for i in range(4)}

    # Variable-length query weights round-tripped and saved under flag="off".
    q_vecs, q_wts = load_queries(run_dir, "off")
    assert q_wts["q0"].shape == (1,)
    assert q_wts["q1"].shape == (3,)
    assert q_vecs["q1"].shape == (3, 64)

    # Re-running the same arm verifies queries and skips completed items cleanly.
    encode(make_args())

    # Different config on the same label must fail fast.
    with pytest.raises(RuntimeError, match="another arm's checkpoints"):
        encode(make_args(cap=4))

    # Partial crash leaving orphan means without centroids re-encodes cleanly on resume.
    (run_dir / "off-cap2" / "text-centroids.npz").unlink()
    encode(make_args())
    assert (run_dir / "off-cap2" / "text-centroids.npz").exists()

    # A checkpoint that splits a single call must raise.
    partial_cents = {"text:0": records_by_text["doc 0 body"].centroids_i8}
    partial_means = {"text:0": records_by_text["doc 0 body"].mean_f32}
    save_reps(run_dir / "off-cap2" / "text-centroids.npz", partial_cents)
    save_reps(run_dir / "off-cap2" / "text-means.npz", partial_means)
    with pytest.raises(RuntimeError, match="splits the call"):
        encode(make_args())
    assert omnievie_backend._length_sorted_batches is original_sorter

    # _encode_queries rejects a mismatched query on rerun.
    class DriftingQueryBackend(StubBackend):
        def encode_query_with_weights(self, text: str, *, target: str) -> EncodedQueryTokens:
            got = super().encode_query_with_weights(text, target=target)
            return EncodedQueryTokens(vectors=got.vectors + 1.0, weights=got.weights)

    with pytest.raises(RuntimeError, match="encodes differently"):
        _encode_queries(
            make_args(), json.loads(dataset_path.read_text()), DriftingQueryBackend(), run_dir
        )
