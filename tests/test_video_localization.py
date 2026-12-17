"""CPU proof for the MomentBench timestamp scorer and pinned OmniEVIE adapter."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evals import run_bakeoff  # noqa: E402
from evals import video_localization as video  # noqa: E402


def test_cli_dispatches_separate_video_condition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []
    monkeypatch.setitem(sys.modules, "fla", None)
    monkeypatch.setattr(video, "run", lambda *args: calls.append(args))
    output = tmp_path / "report"
    snapshot = tmp_path / "model"
    run_dir = tmp_path / "run"
    assert (
        run_bakeoff.main(
            [
                "--video-localization",
                str(tmp_path),
                "--video-model-snapshot",
                str(snapshot),
                "--run-dir",
                str(run_dir),
                "--report",
                str(output),
            ]
        )
        == 0
    )
    assert calls == [(tmp_path, snapshot, run_dir, output, 120.0)]


def test_group_timeline_pads_odd_frames_and_crosses_windows() -> None:
    centers = np.concatenate([video.pair_centers([52, 54, 58]), video.pair_centers([62, 64, 70])])
    np.testing.assert_array_equal(centers, [53, 58, 63, 70])
    edges = video.group_edges(centers, 74)
    np.testing.assert_array_equal(edges, [0, 55.5, 60.5, 66.5, 74])
    assert video.peak_span(np.array([0, 1, 0.8, 0]), edges) == (55.5, 66.5)
    assert video.peak_span(np.array([0, 1, 0, 1]), edges) == (55.5, 60.5)
    assert video.peak_span(np.zeros(4), edges) is None
    assert video.peak_span(np.array([1.1, 0.88], dtype=np.float32), np.arange(3)) == (0.0, 1.0)


def test_iou_and_recall_include_threshold_hits_and_missing_predictions() -> None:
    query = video.Query("test", "A staged test fixture", "film", 1, ((0, 10),))
    edges = np.array([0.0, 5.0, 7.0, 10.0, 20.0])
    rows = [
        video.score_row(query, {"pred_sec": span, "error": error}, 20, edges)
        for span, error in [((0, 5), None), ((0, 7), None), (None, "query_inference"), (None, None)]
    ]
    assert [row["iou"] for row in rows] == [0.5, 0.7, 0.0, 0.0]
    assert [row["oracle_iou"] for row in rows] == [1.0] * 4
    assert rows[2]["error"] == "query_inference"
    assert (
        video.score_row(query, {"pred_sec": None, "error": "video_preparation"}, 20, None)[
            "oracle_iou"
        ]
        is None
    )
    assert video.metrics(rows, "iou") == {
        "queries": 4,
        "hits_50": 2,
        "hits_70": 1,
        "r1_iou_50": 0.5,
        "r1_iou_70": 0.25,
        "mean_iou": 0.3,
    }


def test_unverified_source_is_rejected_before_parsing(tmp_path: Path) -> None:
    (tmp_path / "sample_manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match=r"SHA-256 mismatch: sample_manifest\.json"):
        video.load_cohort(tmp_path)


def test_model_snapshot_rejects_changed_inference_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = tmp_path / video.MODEL_REVISION
    snapshot.mkdir()
    config = snapshot / "tokenizer.json"
    config.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(video, "MODEL_HASHES", {config.name: video.sha256(config)})
    video.verify_model_snapshot(snapshot)
    config.write_text('{"changed": true}', encoding="utf-8")
    with pytest.raises(ValueError, match=r"SHA-256 mismatch: tokenizer\.json"):
        video.verify_model_snapshot(snapshot)


def test_resume_preserves_completed_predictions_when_preparation_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "predictions.json"
    saved = {"first": {"pred_sec": [0, 5], "error": None}}
    checkpoint.write_text(json.dumps(saved), encoding="utf-8")
    (tmp_path / "timing.json").write_text("[0, 5, 10]", encoding="utf-8")
    attempts = []

    def fail_probe(*_args: object) -> None:
        attempts.append(True)
        raise subprocess.TimeoutExpired("ffprobe", 30)

    monkeypatch.setattr(video, "build_track", fail_probe)
    inputs = (None, None, tmp_path / "film.mov", tmp_path)
    predictions, edges = video.predict_film(*inputs, {"first": "first text"}, 120)
    assert predictions == saved
    np.testing.assert_array_equal(edges, [0, 5, 10])
    assert not attempts
    predictions, edges = video.predict_film(
        *inputs, {"first": "first text", "second": "second text"}, 120
    )
    assert predictions["first"] == saved["first"]
    assert predictions["second"] == {"pred_sec": None, "error": "video_preparation"}
    np.testing.assert_array_equal(edges, [0, 5, 10])
    assert attempts == [True]
    assert json.loads(checkpoint.read_text()) == predictions


def test_decoded_frame_uses_presentation_time_and_rejects_missing_frame(tmp_path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg is required for the PTS fixture")
    path = tmp_path / "positive-origin.mkv"
    subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=s=32x32:r=2:d=3",
            "-vf",
            "setpts=PTS+5/TB",
            "-threads",
            "1",
            "-c:v",
            "ffv1",
            str(path),
        ],
        check=True,
        timeout=10,
    )
    frame, pts = video.decode_frame(path, 1.25, origin=5.0)
    assert frame.size == (32, 32)
    assert pts == 1.5
    with pytest.raises(ValueError, match="no decoded frame"):
        video.decode_frame(path, 4.0, origin=5.0)


def test_cached_heat_matches_official_across_competing_segments(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("omnievie")
    from omnievie import localize  # type: ignore[import-not-found]
    from omnievie.encoder import EncodedQuery  # type: ignore[import-not-found]

    raw = [
        (torch.tensor([[0.8, 0.0, 0.6], [0.0, 1.0, 0.0]]), [[1, 2, 2]] * 2),
        (torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]), [[1, 2, 2]] * 2),
    ]
    prepared = [
        video.prepare_segment(*raw[0], [51, 52, 59]),
        video.prepare_segment(*raw[1], [61, 62, 65, 66]),
    ]
    saved = tmp_path / "segment.npz"
    pending = [(saved, prepared[0])]
    video.save_segments(pending)
    assert not pending
    with np.load(saved) as segment:
        prepared[0] = video.Segment(
            segment["centers"], segment["centroids"], segment["group_ranges"]
        )
    track = video.join_segments(prepared)
    query = EncodedQuery(
        vectors=torch.eye(3),
        vision_mask=torch.zeros(3, dtype=torch.bool),
        aug_mask=torch.tensor([False, False, True]),
        has_text=True,
    )
    weights = torch.ones(3)
    expected = localize.localize_video(
        query.vectors, raw, 70.0, weights=weights, token_mask=~query.aug_mask
    )
    observed = video.evidence_heat(track, query, weights)
    np.testing.assert_array_equal(observed, expected.heat.numpy())
    assert observed[0] == observed[-1] == 0
    assert video.peak_span(observed, video.group_edges(track.centers, 70.0)) == (55.25, 63.5)
