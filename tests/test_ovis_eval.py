"""Regression coverage for Ovis pooling and the public eval conditions."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))

from ovis_protocol import (  # type: ignore[import-not-found]
    OVIS_LAST_TOKEN,
    OVIS_LEGACY,
    OVIS_NATIVE,
)


def test_ovis_pools_the_last_attended_token(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    from bakeoff_encoders import OvisOmniEncoder  # type: ignore[import-not-found]

    monkeypatch.setattr(torch.Tensor, "cuda", lambda tensor: tensor)
    mask = torch.tensor([[0, 1, 1], [1, 1, 0], [1, 1, 1]])
    hidden = torch.eye(3).repeat(3, 1, 1)
    enc = OvisOmniEncoder()
    enc.processor = lambda **kwargs: {"attention_mask": mask}
    enc.model = lambda **kwargs: SimpleNamespace(hidden_states=[hidden])

    np.testing.assert_array_equal(
        enc._embed(["left", "right", "unpadded"]),
        [[0, 0, 1], [0, 1, 0], [0, 0, 1]],
    )


def test_ovis_keeps_the_authors_prompt_and_puts_task_in_user_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("torch")
    from bakeoff_encoders import make_encoder
    from ovis_nsynth import QUERY_TEXT  # type: ignore[import-not-found]

    for name, legacy in ((OVIS_LAST_TOKEN, False), (OVIS_LEGACY, True)):
        encoder = make_encoder(name)
        assert (encoder.name, encoder.legacy) == (name, legacy)

    encoder = make_encoder(OVIS_LAST_TOKEN)
    prompts: list[str] = []

    def capture(batch: list[str], **kwargs: Any) -> list[np.ndarray]:
        prompts.extend(batch)
        return [np.zeros(2) for _ in batch]

    monkeypatch.setattr(encoder, "_embed", capture)
    encoder.encode_chunk("text", ["bass"])
    encoder.encode_native_audio([np.zeros(64000)], query_text=QUERY_TEXT)
    assert prompts[0] == (
        "<|im_start|>system\nRepresent the user's input.<|im_end|>\n"
        "<|im_start|>user\nbass<|im_end|>\n<|im_start|>assistant\n<|endoftext|>"
    )
    assert prompts[1] == prompts[0].replace(
        "bass", "<|audio_bos|><|AUDIO|><|audio_eos|>" + QUERY_TEXT
    )


def test_mixed_replay_checks_media_and_keeps_completed_results(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from run_bakeoff import (  # type: ignore[import-not-found]
        build_report,
        check_condition,
        ovis_mixed_condition,
        run_model,
        write_json,
    )

    source_dir = tmp_path / "sources"
    source_dir.mkdir()
    media = source_dir / "image.png"
    media.write_bytes(b"original image")
    dataset: dict[str, Any] = {
        "items": [{"item_id": "i", "kind": "image", "path": str(media)}],
        "queries": [{"query_id": "q", "kind": "image", "query": "bell", "relevant_ids": ["i"]}],
    }
    output = tmp_path / OVIS_LAST_TOKEN
    output.mkdir()
    write_json(output / "rankings.json", {"q": {"first_relevant_rank": 1}})
    with pytest.raises(ValueError, match="mismatched condition"):
        build_report(dataset, tmp_path, [OVIS_LAST_TOKEN])

    (output / "rankings.json").unlink()
    check_condition(output, ovis_mixed_condition(dataset), create=True)
    result = {
        "model": OVIS_LAST_TOKEN,
        "missing_items": [],
        "rankings": {
            "q": {
                "first_relevant_rank": 1,
            }
        },
    }
    write_json(output / "result.json", result)
    with pytest.raises(ValueError, match="incomplete"):
        build_report(dataset, tmp_path, [OVIS_LAST_TOKEN])
    write_json(output / "result.json", {**result, "num_corpus": 1})
    assert (
        build_report(dataset, tmp_path, [OVIS_LAST_TOKEN])["models"][OVIS_LAST_TOKEN]["metrics"][
            "macro_mrr"
        ]
        == 1.0
    )
    completed = (output / "result.json").read_bytes()

    def bad_load() -> None:
        raise RuntimeError("failed model load")

    fake = ModuleType("bakeoff_encoders")
    encoder = SimpleNamespace(model_id="test", representation="single_vector", load=bad_load)
    monkeypatch.setattr(fake, "make_encoder", lambda _: encoder, raising=False)
    monkeypatch.setitem(sys.modules, "bakeoff_encoders", fake)
    with pytest.raises(RuntimeError, match="failed model load"):
        run_model(OVIS_LAST_TOKEN, dataset, tmp_path, checkpoint_every=120)
    assert (output / "result.json").read_bytes() == completed

    alternate_dir = tmp_path / "alternate"
    alternate_dir.mkdir()
    (alternate_dir / media.name).write_bytes(b"replaced image")
    parked_dir = tmp_path / "parked"

    def encode_kind(
        kind: str, items: list[dict[str, Any]], done: dict[str, np.ndarray], **kwargs: Any
    ) -> SimpleNamespace:
        source_dir.rename(parked_dir)
        alternate_dir.rename(source_dir)
        try:
            assert Path(items[0]["path"]).read_bytes() == b"original image"
        finally:
            source_dir.rename(alternate_dir)
            parked_dir.rename(source_dir)
        done["i"] = np.ones(2)
        kwargs["checkpoint"](done)
        return SimpleNamespace(items=1, seconds=1, peak_vram_mib=0, errors=[])

    encoder.load = lambda: None
    encoder.encode_kind = encode_kind
    encoder.encode_queries = lambda _: [np.ones(2)]
    encoder.score = lambda *args: {"i": 1.0}
    encoder.unload = lambda: None
    fake_torch = ModuleType("torch")
    monkeypatch.setattr(
        fake_torch, "cuda", SimpleNamespace(memory_allocated=lambda: 0), raising=False
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    run_model(OVIS_LAST_TOKEN, dataset, tmp_path, checkpoint_every=120)
    assert (output / "reps-image.npz").exists()
    assert not list(output.glob("ovis-media-*"))
    assert (
        build_report(dataset, tmp_path, [OVIS_LAST_TOKEN])["models"][OVIS_LAST_TOKEN]["metrics"][
            "macro_mrr"
        ]
        == 1.0
    )

    media.write_bytes(b"replaced image")
    with pytest.raises(ValueError, match="mismatched condition"):
        build_report(dataset, tmp_path, [OVIS_LAST_TOKEN])
    with pytest.raises(ValueError, match="mismatched condition"):
        run_model(OVIS_LAST_TOKEN, dataset, tmp_path, checkpoint_every=120)


def test_native_ovis_replay_uses_its_own_result_and_checks_provenance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import audio_bakeoff  # type: ignore[import-not-found]

    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"audio")
    data = {"clotho": [{"id": "clip", "query": "bell", "path": str(audio)}]}
    old = tmp_path / "clotho-retrieval.json"
    old.write_text('{"systems":{"ovis-native-audio":{"ranks":[99]}}}', encoding="utf-8")
    original = old.read_bytes()
    enc = SimpleNamespace(
        load=lambda: None,
        unload=lambda: None,
        encode_native_audio=lambda _: [np.ones(2)],
        encode_queries=lambda _: [np.ones(2)],
    )
    fake = ModuleType("bakeoff_encoders")
    monkeypatch.setattr(fake, "OvisOmniEncoder", lambda: enc, raising=False)
    monkeypatch.setitem(sys.modules, "bakeoff_encoders", fake)

    def decode(path: str) -> np.ndarray:
        audio.write_bytes(b"transient replacement")
        try:
            assert Path(path).read_bytes() == b"audio"
        finally:
            audio.write_bytes(b"audio")
        return np.ones(32)

    monkeypatch.setattr(audio_bakeoff, "decode", decode)

    assert audio_bakeoff.native_ovis_retrieval(data, tmp_path) == [1]
    assert old.read_bytes() == original
    monkeypatch.delitem(sys.modules, "bakeoff_encoders")
    assert audio_bakeoff.native_ovis_retrieval(data, tmp_path) == [1]

    result_path = tmp_path / OVIS_NATIVE / "result.json"
    result = json.loads(result_path.read_text())
    result_path.write_text(json.dumps({**result, "ranks": [0]}))
    with pytest.raises(ValueError, match="Invalid native Ovis ranks"):
        audio_bakeoff.native_ovis_retrieval(data, tmp_path)
    audio.write_bytes(b"different audio")
    with pytest.raises(ValueError, match="mismatched condition"):
        audio_bakeoff.native_ovis_retrieval(data, tmp_path)


def test_nsynth_scores_all_candidates_and_rejects_invalid_scores() -> None:
    from ovis_nsynth import predictions

    scores = np.zeros((2, 10))
    scores[0, 6] = 0.9
    scores[1, 9] = 0.8
    np.testing.assert_array_equal(predictions(scores, 2), [6, 9])
    with pytest.raises(ValueError, match="Incomplete"):
        predictions(scores, 3)
    scores[0, 6] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        predictions(scores, 2)


def test_corrected_cli_runs_require_complete_matching_nsynth_pass(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import audio_bakeoff
    import run_bakeoff

    ovis_nsynth = importlib.import_module("evals.ovis_nsynth")
    parent = tmp_path / "nsynth"
    output = parent / ovis_nsynth.CONDITION
    output.mkdir(parents=True)
    rows: list[dict[str, Any]] = [
        {"query_id": str(i), "target": 0, "prediction": int(i >= 979)} for i in range(1000)
    ]
    result: dict[str, Any] = {
        **ovis_nsynth.identity(),
        "queries": 1000,
        "hits": 979,
        "passed": True,
        "predictions": rows,
    }
    monkeypatch.setattr(
        ovis_nsynth,
        "TARGETS_SHA256",
        ovis_nsynth.targets_sha256({row["query_id"]: row["target"] for row in rows}),
    )
    path = output / "result.json"
    path.write_text(json.dumps(result), encoding="utf-8")
    ovis_nsynth.require_pass(parent)

    for invalid in (
        {**result, "passed": False},
        {**result, "revision": "wrong"},
        {**result, "predictions": rows[:-1]},
        {
            **result,
            "predictions": [{**row, "query_id": f"wrong-{i}"} for i, row in enumerate(rows)],
        },
        {**result, "predictions": [dict(row, prediction=1) for row in rows]},
    ):
        path.write_text(json.dumps(invalid), encoding="utf-8")
        with pytest.raises(ValueError, match="valid NSynth pass"):
            ovis_nsynth.require_pass(parent)

    fake = ModuleType("bakeoff_encoders")
    monkeypatch.setattr(fake, "ENCODER_NAMES", [], raising=False)
    monkeypatch.setitem(sys.modules, "bakeoff_encoders", fake)
    bad_input = str(tmp_path / "should-not-read.json")
    args = ["--nsynth-run-dir", str(parent), "--run-dir", str(tmp_path / "out")]
    monkeypatch.setattr(audio_bakeoff, "load_dataset", lambda: pytest.fail("Unexpected audio load"))
    with pytest.raises(SystemExit) as mixed:
        run_bakeoff.main(["--dataset", bad_input, "--models", OVIS_LAST_TOKEN, *args])
    with pytest.raises(SystemExit) as audio:
        audio_bakeoff.main(["native-ovis", *args])
    assert mixed.value.code == audio.value.code == 2
