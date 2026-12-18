"""CPU checks for the batch-parity reductions and run comparison."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evals.omnievie_batch_parity import (
    CAPS,
    _same_length_texts,
    agreement,
    autotune_choices,
    cosine_stats,
    encode,
    main,
    row_cosines,
    summarize,
)
from evals.omnievie_gdn import COUNTS


def _rotate(vectors: np.ndarray, cosine: float) -> np.ndarray:
    """Turn each unit row toward the last axis so its cosine to the original is exact."""
    angle = math.acos(cosine)
    out = vectors * math.cos(angle)
    out[:, -1] += math.sin(angle)
    return out


def test_row_cosines_ignore_scale_and_reject_mismatched_shapes() -> None:
    a = np.eye(4)[:3]
    assert row_cosines(a, 5 * a) == pytest.approx([1, 1, 1])
    assert row_cosines(a, _rotate(a, 0.5)) == pytest.approx([0.5] * 3)
    with pytest.raises(ValueError, match="shape"):
        row_cosines(a, np.eye(4))


def test_cosine_stats_reports_tail_not_only_mean() -> None:
    cosines = np.ones(1000)
    cosines[0] = -0.2
    stats = cosine_stats(cosines)
    assert stats == {
        "tokens": 1000,
        "mean": pytest.approx(1 - 1.2 / 1000),
        "p01": pytest.approx(1.0),
        "min": pytest.approx(-0.2),
        "share_below_0_99": pytest.approx(0.001),
        "share_below_0_9": pytest.approx(0.001),
    }


def test_agreement_pools_tokens_and_takes_worst_mean_vector() -> None:
    tokens = [np.eye(8)[:2], np.eye(8)[2:5]]
    means = np.eye(8)[:2]
    other_means = means.copy()
    other_means[1] = _rotate(means[1:2], 0.998)[0]
    result = agreement(tokens, means, [t.copy() for t in tokens], other_means)
    assert result["token"]["tokens"] == 5
    assert result["token"]["min"] == pytest.approx(1)
    assert result["min_mean_vector_cosine"] == pytest.approx(0.998)
    with pytest.raises(ValueError, match="item counts"):
        agreement(tokens, means, tokens[:1], other_means)


def _write_run(run_dir: Path, label: str, *, page_cosine: float, kernel: str) -> None:
    arrays: dict[str, np.ndarray] = {}
    shapes: dict[str, dict[str, list[list[int]]]] = {}
    for cap in CAPS:
        shapes[str(cap)] = {}
        for kind, count in COUNTS.items():
            items = [np.eye(64)[i : i + 2] for i in range(count)]
            means = np.eye(64)[:count]
            if kind == "page" and cap == max(CAPS):
                items = [_rotate(t, page_cosine) for t in items]
                means = _rotate(means, page_cosine)
            for i, tokens in enumerate(items):
                arrays[f"cap{cap}/{kind}/tokens/{i}"] = tokens
            arrays[f"cap{cap}/{kind}/means"] = means
            shapes[str(cap)][kind] = [[count if cap > 1 else 1, 16]]
    np.savez(run_dir / f"{label}.npz", **arrays)  # type: ignore[arg-type]
    meta = {
        "label": label,
        "kernel": kernel,
        "dataset_sha256": "dataset",
        "snapshot_sha256": "snapshot",
        "workload_fingerprints": {kind: ["item"] * n for kind, n in COUNTS.items()},
        "forward_shapes": shapes,
        "input_hashes": {
            str(cap): {kind: ["hash"] * n for kind, n in COUNTS.items()} for cap in CAPS
        },
        "probe": {"text_batch_min_cosine": {"4": [0.999] * 4}},
    }
    (run_dir / f"{label}.json").write_text(json.dumps(meta))


def test_summary_compares_within_and_across_runs(tmp_path: Path) -> None:
    _write_run(tmp_path, "torch-a", page_cosine=0.999, kernel="torch")
    _write_run(tmp_path, "fla-a", page_cosine=0.99, kernel="fla")
    summary = summarize(tmp_path)

    assert summary["inputs"]["dataset_sha256"] == "dataset"
    within = summary["runs"]["fla-a"]["batch_parity"]["page"]
    assert within["min_mean_vector_cosine"] == pytest.approx(0.99)
    assert summary["runs"]["torch-a"]["probe"] == {"text_batch_min_cosine": {"4": [0.999] * 4}}

    pairs = {(p["a"], p["b"], p["cap"]): p["workloads"] for p in summary["pairs"]}
    assert set(pairs) == {("fla-a", "torch-a", cap) for cap in CAPS}
    # Both runs agree at cap 1; at cap 8 the rotations differ in angle on the same axis.
    assert pairs["fla-a", "torch-a", 1]["page"]["min_mean_vector_cosine"] == pytest.approx(1)
    expected = math.cos(math.acos(0.99) - math.acos(0.999))
    assert pairs["fla-a", "torch-a", 8]["page"]["min_mean_vector_cosine"] == pytest.approx(expected)


@pytest.mark.parametrize(
    ("field", "value"),
    [("dataset_sha256", "other"), ("input_hashes", {"8": {"page": ["changed"]}})],
)
def test_summary_refuses_runs_on_different_inputs(
    tmp_path: Path, field: str, value: object
) -> None:
    _write_run(tmp_path, "torch-a", page_cosine=0.999, kernel="torch")
    _write_run(tmp_path, "torch-b", page_cosine=0.999, kernel="torch")
    meta = json.loads((tmp_path / "torch-b.json").read_text())
    meta[field] = value
    (tmp_path / "torch-b.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="same inputs"):
        summarize(tmp_path)


@pytest.mark.parametrize("where", ["encode", "probe"])
def test_summary_refuses_mismatched_forward_shapes(tmp_path: Path, where: str) -> None:
    _write_run(tmp_path, "torch-a", page_cosine=0.999, kernel="torch")
    _write_run(tmp_path, "torch-b", page_cosine=0.999, kernel="torch")
    meta = json.loads((tmp_path / "torch-b.json").read_text())
    if where == "encode":
        meta["forward_shapes"]["8"]["text"] = [[4, 16], [4, 16]]
    else:
        meta["probe"]["forward_shapes"] = [[4, 29]]
    (tmp_path / "torch-b.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="forward shapes"):
        summarize(tmp_path)


@pytest.mark.parametrize("leftover", ["torch-a.json", "torch-a.npz"])
def test_encode_refuses_to_overwrite_a_run(tmp_path: Path, leftover: str) -> None:
    (tmp_path / leftover).write_bytes(b"")
    with pytest.raises(FileExistsError, match="new label"):
        encode(tmp_path / "dataset.json", tmp_path, tmp_path, "torch-a", "torch")
    assert not list(tmp_path.glob("*triton*"))


def test_summary_with_no_runs_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No runs"):
        summarize(tmp_path)


def test_autotune_choices_keep_the_fastest_config_per_kernel_and_key(tmp_path: Path) -> None:
    entry = tmp_path / "abc" / "chunk_fwd.autotune.json"
    entry.parent.mkdir()
    slow, fast = {"num_warps": 2, "pre_hook": None}, {"num_warps": 4, "pre_hook": None}
    entry.write_text(
        json.dumps({"key": [64, "bf16"], "configs_timings": [[slow, [2.0]], [fast, [1.0]]]})
    )
    assert autotune_choices(tmp_path) == [
        {"kernel": "chunk_fwd.autotune.json", "key": [64, "bf16"], "config": {"num_warps": 4}}
    ]
    assert autotune_choices(tmp_path / "abc" / "missing") == []


def test_summarize_cli_writes_json_and_ignores_files_without_vectors(tmp_path: Path) -> None:
    _write_run(tmp_path, "torch-a", page_cosine=0.999, kernel="torch")
    _write_run(tmp_path, "fla-a", page_cosine=0.99, kernel="fla")
    out = tmp_path / "summary.json"
    assert main(["summarize", "--run-dir", str(tmp_path), "--out", str(out)]) == 0
    assert main(["summarize", "--run-dir", str(tmp_path), "--out", str(out)]) == 0
    assert set(json.loads(out.read_text())["runs"]) == {"torch-a", "fla-a"}


class _WordTokenizer:
    """One token per word, plus one for the prompt suffix."""

    def __call__(self, text: str) -> dict[str, list[str]]:
        return {"input_ids": text.replace("<aug>", " <aug>").split()}

    def decode(self, ids: list[str]) -> str:
        return " ".join(ids)


def test_same_length_texts_are_prefixes_with_the_probe_length() -> None:
    texts = ["one two", "a b c d e f g", "h i j k l m", "n o p q r", "s t u v w x y z"]
    out = _same_length_texts(_WordTokenizer(), texts, "<aug>", 5)
    assert out == ["a b c d", "h i j k", "n o p q"]
    with pytest.raises(RuntimeError, match="probe length"):
        _same_length_texts(_WordTokenizer(), texts[:2], "<aug>", 5)
