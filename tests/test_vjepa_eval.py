from __future__ import annotations

import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from evals import vjepa_eval
from evals.multimodal_eval import knn_correct_3d
from evals.vjepa_eval import Clip, _category_precision, load_vectors, score


@pytest.mark.parametrize(
    ("name", "required_option"),
    [("pca_gate", "--bakeoff-dataset"), ("vjepa_eval", "--vjepa-hierarchical")],
)
def test_eval_script_and_module_expose_cli(
    name: str, required_option: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = Path(__file__).resolve().parents[1]
    monkeypatch.delenv("PYTHONPATH", raising=False)
    script = subprocess.run(
        [sys.executable, str(repo / "evals" / f"{name}.py"), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    module = subprocess.run(
        [sys.executable, "-m", f"evals.{name}", "--help"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    for result in (script, module):
        assert result.returncode == 0, result.stderr
        assert required_option in result.stdout


def test_order_and_category_are_separate_and_source_split_is_disjoint() -> None:
    clips = [
        Clip(f"video:{source}:{label}", source, label)
        for source in ("a", "b", "c", "d", "e", "f", "g", "h")
        for label in ("cats", "dogs")
    ]
    forward = np.asarray([[1, 0, 1] if c.category == "cats" else [0, 1, 1] for c in clips])
    reverse = forward * [1, 1, -1]
    control = forward * [1, 1, 0]
    report = score(
        clips,
        {
            "qwen": (control, control),
            "dinov2": (control, control),
            "vjepa_mean": (forward, reverse),
            "vjepa_hierarchical": (control, control),
        },
        mixed_count=20,
    )
    assert set(report["query_sources"]).isdisjoint(report["gallery_sources"])
    assert len(report["query_sources"]) == len(report["gallery_sources"]) == 4
    assert report["layout_coverage"] == {"common": 16, "mixed_total": 20}
    assert report["dinov2_order_invariant"] is True
    assert report["models"]["dinov2"]["direction_agreement"] == 0.5
    assert report["models"]["qwen"]["cosine_precision_at_5"] == pytest.approx(0.8)
    assert report["models"]["vjepa_mean"]["direction_agreement"] == 1.0
    assert report["models"]["vjepa_mean"]["cosine_precision_at_5"] == pytest.approx(0.8)
    assert report["qwen_vjepa_equal_weight"]["cosine_precision_at_5"] == pytest.approx(0.8)
    assert report["proxy_deltas"]["qwen"] == {"diff": 0.5, "ci_low": 0.5, "ci_high": 0.5}
    assert report["proxy_passes"] is True


def test_query_with_no_cross_source_category_match_is_counted() -> None:
    clips = [Clip("video:a", "a", "only-a"), Clip("video:b", "b", "only-b")]
    with pytest.raises(ValueError, match="no same-category gallery clip"):
        score(clips, {}, mixed_count=2)


def test_layout_neighbors_exclude_all_clips_from_the_same_source() -> None:
    coords = np.asarray([[0, 0, 0], [0.01, 0, 0], [1, 0, 0], [1.01, 0, 0]])
    labels = ["cats", "cats", "dogs", "dogs"]
    assert knn_correct_3d(coords, labels, k=1).tolist() == [True] * 4
    assert knn_correct_3d(coords, labels, k=1, groups=["a", "a", "b", "b"]).tolist() == [False] * 4


def test_vector_input_aligns_by_id_and_normalizes_without_overflow(tmp_path: Path) -> None:
    path = tmp_path / "vectors.npz"
    np.savez(
        path,
        ids=np.asarray(["b", "a"]),
        forward=np.asarray([[1e300, 0], [0, 1e-300]]),
        reverse=np.asarray([[-1e300, 0], [0, -1e-300]]),
    )
    (forward, reverse), digest = load_vectors(path, ["a", "b"])
    assert digest == sha256(path.read_bytes()).hexdigest()
    np.testing.assert_array_equal(forward, [[0, 1], [1, 0]])
    np.testing.assert_array_equal(reverse, [[0, -1], [-1, 0]])


@pytest.mark.parametrize(
    ("ids", "rows", "error"),
    [
        (["a", "a"], [[1], [1]], "duplicate IDs"),
        (["a", "c"], [[1], [1]], "missing 1, unexpected 1"),
        (["a", "b", "c"], [[1], [1], [1]], "missing 0, unexpected 1"),
        (["a", "b"], [[1]], "one vector per ID"),
        (["a", "b"], [[1], [np.nan]], "finite nonzero"),
        (["a", "b"], [[1], [0]], "finite nonzero"),
        (["a", "b"], [[1], [1j]], "real numeric"),
    ],
)
def test_vector_input_rejects_incomplete_or_invalid_rows(
    tmp_path: Path, ids: list[str], rows: list[list[complex]], error: str
) -> None:
    path = tmp_path / "vectors.npz"
    np.savez(path, ids=np.asarray(ids), forward=np.asarray(rows), reverse=np.ones((len(ids), 1)))
    with pytest.raises(ValueError, match=error):
        load_vectors(path, ["a", "b"])


def test_same_source_decoys_do_not_help_retrieval_or_the_pca_gate() -> None:
    sources = "abcdefgh"
    angles = np.arange(len(sources)) * np.pi / 4
    vectors = np.repeat(np.column_stack((np.cos(angles), np.sin(angles))), 6, axis=0)
    clips = [
        Clip(f"video:{source}:{i}", source, "cats" if group % 2 == 0 else "dogs")
        for group, source in enumerate(sources)
        for i in range(6)
    ]
    matrices = dict.fromkeys(vjepa_eval.MODELS, (vectors, vectors))
    report = score(clips, matrices, mixed_count=len(clips))
    qwen = report["models"]["qwen"]
    assert qwen["pca_5nn_leave_one_out"] == 1.0
    assert qwen["pca_5nn_agreement"] == 0.0
    assert qwen["cosine_precision_at_5"] == 0.0


def test_precision_assigns_relevant_neighbor_next_to_tie_boundary() -> None:
    scores = np.asarray([[0.91, 0.90, 0.89, 0.5 + 1e-10, 0.5, 0.49]])
    relevant = np.asarray([[False, False, False, True, False, False]])
    assert _category_precision(scores, relevant) == pytest.approx(0.2)


def test_proxy_passes_at_exact_minimum_improvement() -> None:
    sources = sorted(
        (f"source-{i:02}" for i in range(40)),
        key=lambda s: sha256(f"{vjepa_eval.SEED}:{s}".encode()).digest(),
    )
    clips = [Clip(f"video:{source}", source, "action") for source in sources]

    def directions(matches: int) -> tuple[np.ndarray, np.ndarray]:
        signs = np.ones(len(sources))
        signs[matches * 2 + 1 :: 2] = -1
        forward = np.column_stack((signs, np.zeros(len(sources))))
        return forward, -forward

    constant, _ = directions(20)
    report = score(
        clips,
        {
            "qwen": directions(16),
            "dinov2": (constant, constant),
            "vjepa_mean": directions(17),
            "vjepa_hierarchical": directions(17),
        },
        mixed_count=len(clips),
    )
    assert report["proxy_deltas"]["qwen"]["diff"] == pytest.approx(0.05)
    assert report["proxy_passes"] is True


def test_pca_gate_includes_exact_two_point_margin(monkeypatch: pytest.MonkeyPatch) -> None:
    clips = [Clip(f"video:{i}", f"source-{i}", "action") for i in range(300)]
    constant = np.tile([1.0, 0.0], (len(clips), 1))
    matrices = dict.fromkeys(vjepa_eval.MODELS, (constant, constant))

    def pca_agreement(
        vectors: np.ndarray, labels: list[str], sources: list[str]
    ) -> dict[str, float]:
        hits = 73 if vectors.shape[1] == 2 else 67
        return {"pca_5nn_agreement": hits / len(clips)}

    monkeypatch.setattr(vjepa_eval, "_pca_agreement", pca_agreement)
    assert score(clips, matrices, mixed_count=len(clips))["category_and_pca_passes"] is True


def test_equal_weight_mix_preserves_precision_ties_of_identical_components() -> None:
    sources = sorted(
        (f"source-{i:02}" for i in range(12)),
        key=lambda s: sha256(f"{vjepa_eval.SEED}:{s}".encode()).digest(),
    )
    labels = ["cats", "dogs"] * 5 + ["cats", "cats"]
    clips = [Clip(f"video:{s}", s, label) for s, label in zip(sources, labels, strict=True)]
    vectors = np.tile([1.0, 0.0, 0.0, 0.0], (len(clips), 1))
    vectors[9] = [0.5, np.sqrt(0.75), 0.0, 0.0]
    vectors[11] = [0.5, np.sqrt(0.375), np.sqrt(0.375), 0.0]
    matrices = dict.fromkeys(vjepa_eval.MODELS, (vectors, vectors))
    report = score(clips, matrices, mixed_count=len(clips))
    assert report["models"]["qwen"]["cosine_precision_at_5"] == pytest.approx(0.1)
    assert report["qwen_vjepa_equal_weight"]["cosine_precision_at_5"] == pytest.approx(0.1)


def test_cli_binds_cohort_and_hashes_to_the_inputs_scored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ids = [f"video:video{i}" for i in range(8)]
    items = [{"item_id": item_id, "kind": "video", "category": "msrvtt-1"} for item_id in ids]
    image_ids = [f"image:{i:02}" for i in range(100)]
    images = [{"item_id": item_id, "kind": "image"} for item_id in image_ids]
    rows = [
        {
            "video_id": item_id.removeprefix("video:"),
            "category": 1,
            "url": f"https://www.youtube.com/watch?v=source{i}",
        }
        for i, item_id in enumerate(ids)
    ]
    dataset, metadata = tmp_path / "dataset.json", tmp_path / "metadata.json"
    dataset.write_text(json.dumps({"items": items + images}), encoding="utf-8")
    metadata.write_text(json.dumps(rows), encoding="utf-8")
    monkeypatch.setattr(
        vjepa_eval,
        "MIXED_IDS_SHA256",
        sha256(json.dumps(image_ids + ids, separators=(",", ":")).encode()).hexdigest(),
    )
    monkeypatch.setattr(
        vjepa_eval,
        "VIDEO_IDS_SHA256",
        sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest(),
    )
    monkeypatch.setattr(vjepa_eval, "METADATA_SHA256", sha256(metadata.read_bytes()).hexdigest())
    args = ["vjepa_eval", "--dataset", str(dataset), "--metadata", str(metadata)]
    paths = {name: tmp_path / f"{name}.npz" for name in vjepa_eval.MODELS}
    vectors = np.tile([1.0, 0.0], (len(ids), 1))
    for name, path in paths.items():
        np.savez(path, ids=np.asarray(ids), forward=vectors, reverse=vectors)
        args.extend([f"--{name.replace('_', '-')}", str(path)])
    monkeypatch.setattr(sys, "argv", args)
    qwen = paths["qwen"]
    original = sha256(qwen.read_bytes()).hexdigest()
    replacement = tmp_path / "replacement.npz"
    np.savez(replacement, ids=np.asarray(ids), forward=vectors[:, ::-1], reverse=vectors[:, ::-1])

    def replace_qwen_after_score(*args: Any, **kwargs: Any) -> dict[str, Any]:
        report = score(*args, **kwargs)
        replacement.replace(qwen)
        return report

    monkeypatch.setattr(vjepa_eval, "score", replace_qwen_after_score)
    vjepa_eval.main()
    assert json.loads(capsys.readouterr().out)["input_sha256"]["qwen"] == original
    assert sha256(qwen.read_bytes()).hexdigest() != original
    monkeypatch.setattr(vjepa_eval, "score", score)

    qwen.write_bytes(qwen.read_bytes()[:16])
    with pytest.raises(SystemExit, match="2"):
        vjepa_eval.main()
    assert "File is not a zip file" in capsys.readouterr().err

    np.savez(qwen, ids=np.asarray(ids[:-1]), forward=vectors[:-1], reverse=vectors[:-1])
    with pytest.raises(SystemExit, match="2"):
        vjepa_eval.main()
    assert "missing 1" in capsys.readouterr().err

    for path in paths.values():
        np.savez(path, ids=np.asarray(ids[:-1]), forward=vectors[:-1], reverse=vectors[:-1])
    dataset.write_text(json.dumps({"items": items[:-1] + images}), encoding="utf-8")
    with pytest.raises(SystemExit, match="2"):
        vjepa_eval.main()
    assert "mixed item IDs differ" in capsys.readouterr().err

    reclassified = {**items[-1], "kind": "image"}
    combined_image = {**images[0], "item_id": "\n".join(image_ids[:2])}
    dataset.write_text(
        json.dumps({"items": [*items[:-1], reclassified, combined_image, *images[2:]]}),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="2"):
        vjepa_eval.main()
    assert "mixed item IDs differ" in capsys.readouterr().err

    reclassified_image = {**images[-1], "kind": "video", "category": "msrvtt-1"}
    dataset.write_text(
        json.dumps({"items": [*items[:-1], reclassified, reclassified_image, *images[:-1]]}),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="2"):
        vjepa_eval.main()
    assert "video item IDs differ" in capsys.readouterr().err
