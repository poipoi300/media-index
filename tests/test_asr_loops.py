"""The #17 Whisper loop comparison: detector, scoring, run validation, the decode probe inside
the production backend, seeded runs and the report, on hand-built transcripts and fake models."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
import asr_loops  # type: ignore[import-not-found]
from asr_loops import (
    CONDITIONS,
    PRODUCTION_DECODE,
    DecodeProbe,
    loop_reasons,
    meets_bar,
    normalize_quotes,
    run_problems,
    score_run,
)
from audio_bakeoff import _normalize, word_errors  # type: ignore[import-not-found]


def _loops(ref: str, hyp: str) -> list[str]:
    return list(loop_reasons(_normalize(ref), _normalize(hyp)))


def test_a_repeated_clause_is_a_loop() -> None:
    # From the #3 large-v3 run (librispeech:7021-85628-0013).
    ref = (
        "THE PRINCESS CERTAINLY WAS BEAUTIFUL AND HE WOULD HAVE DEARLY LIKED TO BE KISSED BY HER "
        "BUT THE CAP WHICH HIS MOTHER HAD MADE HE WOULD NOT GIVE UP ON ANY CONDITION"
    )
    hyp = ref.lower() + " and he would not give up on any condition"
    assert _loops(ref, hyp) == ["repeat", "runaway", "appended"]


def test_a_short_repeat_below_the_runaway_margin_is_still_a_loop() -> None:
    ref = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen"
    hyp = ref + " eleven twelve thirteen fourteen"  # 4 extra words: under max(5, 4)
    assert _loops(ref, hyp) == ["repeat", "appended"]
    # The same repeat inside the sentence is caught by the 4-gram alone.
    words = ref.split()
    inside = " ".join([*words[:7], "four", "five", "six", "seven", *words[7:]])
    assert _loops(ref, inside) == ["repeat"]


def test_two_appended_words_and_short_insertions_are_below_the_detector() -> None:
    ref = "one two three four five six seven eight nine ten eleven twelve"
    assert _loops(ref, ref + " eleven twelve") == []
    words = ref.split()
    assert _loops(ref, " ".join([*words[:6], "very", "very", "much", *words[6:]])) == []


def test_trailing_insertions_count_words_after_the_reference_ends() -> None:
    ref = _normalize("HE WAS UNABLE TO DECIDE EXACTLY WHAT IT SHOULD BE")
    # From the #3 large-v3 run (librispeech:4970-29093-0004).
    hyp = _normalize("he was unable to decide exactly what it should be To be continued...")
    assert asr_loops.trailing_insertions(ref, hyp) == 3
    assert _loops(" ".join(ref), " ".join(hyp)) == ["appended"]
    assert asr_loops.trailing_insertions(ref, hyp[:-3]) == 0
    assert asr_loops.trailing_insertions(["a", "b"], ["a", "c"]) == 0  # a final substitution
    assert asr_loops.trailing_insertions(["a", "b"], ["a", "c", "d"]) == 1
    assert asr_loops.trailing_insertions([], ["x", "y"]) == 2
    assert asr_loops.trailing_insertions(["a"], []) == 0


def test_repeats_the_speaker_said_do_not_count() -> None:
    ref = "and the holy spirit and the holy spirit be with you"
    assert _loops(ref, ref) == []
    # One extra repetition over the reference does count.
    assert _loops(
        ref, "and the holy spirit and the holy spirit and the holy spirit be with you"
    ) == ["repeat"]


def test_appended_text_that_does_not_repeat_is_a_runaway() -> None:
    ref = "time rolled on the hour of her delivery arrived"
    hyp = ref + " in the name of the father amen"
    assert _loops(ref, hyp) == ["runaway", "appended"]


def test_runaway_margin_scales_with_the_reference() -> None:
    words = [f"w{i}" for i in range(40)]  # margin = max(5, 10) = 10
    ref = " ".join(words)

    def inserted(k: int) -> str:
        return " ".join([*words[:20], *(f"x{i}" for i in range(k)), *words[20:]])

    assert _loops(ref, inserted(9)) == []
    assert _loops(ref, inserted(10)) == ["runaway"]


def test_short_empty_and_substituted_hypotheses_are_not_loops() -> None:
    assert _loops("so it is said anders", "") == []
    assert _loops("hedge a fence", "hedge offense") == []
    assert _loops("that is very important said holmes", "that is very important in homes") == []


def test_quote_aware_normalizer_drops_nested_quote_marks_only() -> None:
    assert _normalize("\"'So it is,' said Anders.") == ["'so", "it", "is", "'", "said", "anders"]
    assert normalize_quotes("\"'So it is,' said Anders.") == ["so", "it", "is", "said", "anders"]
    assert normalize_quotes("JEWELER'S work") == ["jeweler's", "work"]
    assert normalize_quotes("rock \u2019n\u2019 roll") == ["rock", "n", "roll"]


def _row(uid: str, hyp: str, **kw: Any) -> dict[str, Any]:
    return {
        "id": uid,
        "hyp": hyp,
        "seconds": 0.5,
        "audio_seconds": 10.0,
        "timestamps_monotonic": True,
        "timestamps_in_range": True,
        "segments": [{"temperature": 0.0, "compression_ratio": 1.5, "avg_logprob": -0.3}],
        **kw,
    }


def test_score_run_rescores_wer_loops_and_the_clean_subset() -> None:
    refs = {"a": "one two three four five", "b": "six seven eight nine ten", "c": "x y z w v"}
    rows = [
        _row("a", "one two three four five two three four five", seconds=9.0),  # loop, warm-up
        _row("b", "six seven eight nine tin"),  # 1 substitution
        _row("c", "x 2 z w v"),  # digit, 1 substitution
    ]
    s = score_run(rows, refs)
    assert s["errors"] == 6 and s["ref_words"] == 15 and s["wer"] == pytest.approx(0.4)
    assert s["loops"] == {"a": ["repeat", "appended"]}
    assert s["wer_without_loops"] == pytest.approx(0.2)
    assert s["hypotheses_with_digits"] == 1
    assert s["high_wer_unflagged"] == {}  # 1 error in 5 words is not above 20%
    assert s["timestamps_ok"] and s["rtf_after_first"] == pytest.approx(0.05)


def test_score_run_lists_unflagged_high_wer_utterances_for_audit() -> None:
    s = score_run([_row("a", "one two six seven")], {"a": "one two three four five"})
    assert not s["loops"] and s["high_wer_unflagged"] == {"a": 0.6}


def test_run_problems_reject_anything_but_one_clean_row_per_utterance() -> None:
    ids = ["a", "b"]
    meta = {"condition": "c", "seed": 0}
    want = {"condition": "c", "seed": 0}
    ok = [_row("a", "x"), _row("b", "y")]
    assert run_problems(ok, ids, meta, want) == []
    assert run_problems(ok[:1], ids, meta, want) == ["1 utterances missing"]
    assert run_problems([*ok, _row("b", "y")], ids, meta, want) == ["duplicate rows: b"]
    assert run_problems([*ok, _row("z", "y")], ids, meta, want) == [
        "rows for unknown utterances: z"
    ]
    errored = [ok[0], {"id": "b", "error": "RuntimeError('oom')"}]
    assert run_problems(errored, ids, meta, want) == ["1 utterances raised: b"]
    assert run_problems(ok, ids, {**meta, "seed": 1}, want) == ["metadata seed=1, expected 0"]


def _seed(
    errors: int = 100, loops: dict[str, list[str]] | None = None, **kw: Any
) -> dict[str, Any]:
    return {"utterances": 200, "errors": errors, "loops": loops or {}, "timestamps_ok": True, **kw}


def test_the_bar_needs_every_seed_complete_at_or_under_the_baseline_and_loop_free() -> None:
    bar = {"utterances": 200, "max_errors": 139}
    assert meets_bar([_seed(139), _seed(120), _seed(100)], **bar)
    assert not meets_bar([_seed(139), _seed(140), _seed(100)], **bar)
    assert not meets_bar([_seed(), _seed(loops={"x": ["repeat"]}), _seed()], **bar)
    assert not meets_bar([_seed(), _seed(utterances=199), _seed()], **bar)
    assert not meets_bar([_seed(), _seed(timestamps_ok=False), _seed()], **bar)
    assert not meets_bar([], **bar)


def test_conditions_cover_the_issue_grid_with_unique_run_names() -> None:
    names = [c.name for c in CONDITIONS]
    assert len(set(names)) == len(names) == 8
    assert PRODUCTION_DECODE.name == "large-v3-cuda-float16-cpt1-hstnone"
    assert PRODUCTION_DECODE.decode_options == {
        "condition_on_previous_text": True,
        "hallucination_silence_threshold": None,
    }
    assert {c.model for c in CONDITIONS} == {"large-v3", "large-v3-turbo"}
    assert "large-v3-turbo-cuda-float16-cpt0-hst2" in names


# --------------------------------------------------------------------------- fake Whisper


class _FakeWhisper:
    """Records constructions and the kwargs of each transcribe call; raises on ``boom``."""

    events: ClassVar[list[str]] = []

    def __init__(self, *_a: object, **_k: object) -> None:
        self.calls: list[dict[str, Any]] = []
        _FakeWhisper.events.append("model")

    def transcribe(self, audio: np.ndarray, **kwargs: Any) -> tuple[Any, Any]:
        self.calls.append(kwargs)
        if audio.size == 7:
            raise RuntimeError("boom")
        word = SimpleNamespace(word="hello", start=0.1, end=0.9)
        seg = SimpleNamespace(
            text=" hello",
            words=[word],
            temperature=0.2,
            compression_ratio=1.5,
            avg_logprob=-0.3,
        )
        return iter([seg]), SimpleNamespace(language="en")


def test_decode_probe_adds_options_to_the_production_transcribe_call() -> None:
    from media_index.audio import FasterWhisperAsrBackend

    backend = FasterWhisperAsrBackend("large-v3")
    model = _FakeWhisper()
    probe = DecodeProbe(model, CONDITIONS[3].decode_options)
    backend._models["gpu"] = probe
    res = backend.transcribe(np.zeros(1600, dtype=np.float32), device="gpu")
    assert res.text == "hello" and [w.word for w in res.words] == ["hello"]
    assert model.calls == [
        {
            "word_timestamps": True,
            "vad_filter": True,
            "condition_on_previous_text": False,
            "hallucination_silence_threshold": 2.0,
        }
    ]
    assert probe.last_kwargs == model.calls[0]
    assert probe.segments == [{"temperature": 0.2, "compression_ratio": 1.5, "avg_logprob": -0.3}]


def test_decode_probe_refuses_to_override_a_production_option() -> None:
    probe = DecodeProbe(_FakeWhisper(), {"vad_filter": False})
    with pytest.raises(ValueError, match="vad_filter"):
        probe.transcribe(np.zeros(4), vad_filter=True)


@pytest.fixture
def fake_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A three-utterance dataset (the middle one raises) and fake ctranslate2/faster-whisper."""
    from media_index import audio

    _FakeWhisper.events = []
    ct2 = SimpleNamespace(
        __version__="ct2", set_random_seed=lambda s: _FakeWhisper.events.append(f"seed {s}")
    )
    fw = SimpleNamespace(__version__="fw", WhisperModel=_FakeWhisper)
    utils = SimpleNamespace(download_model=lambda m, local_files_only: f"/hub/snapshots/{m}-sha")
    monkeypatch.setitem(sys.modules, "ctranslate2", ct2)
    monkeypatch.setitem(sys.modules, "faster_whisper", fw)
    monkeypatch.setitem(sys.modules, "faster_whisper.utils", utils)
    monkeypatch.setattr(audio, "_load_cuda12_cublas", lambda: None)
    sizes = {"u1": 16000, "u2": 7, "u3": 1600}
    data = {"name": "t", "asr": [{"id": k, "path": k, "text": "hello"} for k in sizes]}
    monkeypatch.setattr(asr_loops.audio_bakeoff, "load_dataset", lambda: data)
    monkeypatch.setattr(asr_loops, "decode", lambda p: np.zeros(sizes[p], dtype=np.float32))
    monkeypatch.setattr(asr_loops, "RUNS", tmp_path)
    monkeypatch.setattr(asr_loops, "dataset_sha256", lambda: "sha")
    monkeypatch.setattr(asr_loops, "_git_state", lambda: {"git_sha": "abc", "git_dirty": False})

    class _NoPeak:
        foreign_peak_mib = 0

        def stop(self) -> int:
            return 0

    monkeypatch.setattr(asr_loops, "_ProcessVramPeak", _NoPeak)
    return tmp_path


def test_a_seeded_run_seeds_before_loading_and_restarts_instead_of_resuming(
    fake_runtime: Path,
) -> None:
    cond = CONDITIONS[1]  # large-v3, condition on previous text, threshold 2.0
    stale = fake_runtime / f"{cond.name}-seed2.partial.jsonl"
    stale.write_text(json.dumps({"id": "u1", "hyp": "stale"}) + "\n")
    asr_loops.run_condition(cond, 2)
    assert _FakeWhisper.events == ["seed 2", "model"]
    assert not stale.exists()
    rows = asr_loops._load_rows(fake_runtime / f"{cond.name}-seed2.jsonl")
    assert [r["id"] for r in rows] == ["u1", "u2", "u3"]
    assert rows[0]["hyp"] == "hello" and rows[0]["segments"][0]["temperature"] == 0.2
    assert rows[0]["timestamps_in_range"] is True
    assert rows[2]["timestamps_in_range"] is False  # word ends at 0.9 s past 0.1 s clip
    assert len(rows[2]["segments"]) == 1  # segments are per call, not carried over
    assert rows[1] == {"id": "u2", "audio_seconds": 7 / 16000, "error": "RuntimeError('boom')"}
    meta = json.loads((fake_runtime / f"{cond.name}-seed2.meta.json").read_text())
    assert meta["seed"] == 2 and meta["model_snapshot"] == "large-v3-sha"
    assert meta["transcribe_kwargs_seen"] == [
        {
            "condition_on_previous_text": True,
            "hallucination_silence_threshold": 2.0,
            "vad_filter": True,
            "word_timestamps": True,
        }
    ]
    # The errored utterance keeps the run from counting as complete.
    assert run_problems(rows, ["u1", "u2", "u3"], meta, {"seed": 2}) == ["1 utterances raised: u2"]
    _FakeWhisper.events = []
    asr_loops.run_condition(cond, 2)  # a finished run is not redone
    assert _FakeWhisper.events == []


# --------------------------------------------------------------------------- report


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_report_scores_complete_seeds_and_sets_aside_incomplete_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refs = {
        "a": "the old servant told him quietly as they crept back",
        "b": "he would not give up on any condition",
        "c": "time rolled on",
    }
    data = {"name": "t", "asr": [{"id": k, "text": v} for k, v in refs.items()]}
    monkeypatch.setattr(asr_loops.audio_bakeoff, "load_dataset", lambda: data)
    monkeypatch.setattr(asr_loops, "dataset_sha256", lambda: "sha")
    monkeypatch.setattr(asr_loops, "V1_RUNS", tmp_path / "v1")
    monkeypatch.setattr(asr_loops, "RUNS", tmp_path / "runs")

    def v1_rows(hyps: dict[str, str]) -> list[dict[str, Any]]:
        return [
            _row(k, h, errors=word_errors(_normalize(refs[k]), _normalize(h)))
            for k, h in hyps.items()
        ]

    looped = refs["b"].lower() + " he would not give up on any condition"
    _write_rows(tmp_path / "v1/asr-small-cpu-int8.jsonl", v1_rows({**refs, "c": "time rolled"}))
    _write_rows(tmp_path / "v1/asr-small-cuda-float16.jsonl", v1_rows(refs))
    _write_rows(tmp_path / "v1/asr-large-v3-cuda-float16.jsonl", v1_rows({**refs, "b": looped}))
    prod, fixed = PRODUCTION_DECODE.name, CONDITIONS[2].name  # cpt False, no threshold
    quoted = CONDITIONS[4].name  # turbo; nested quotes cost 2 errors with the #3 normalizer
    hst = CONDITIONS[3].name  # fixed with the 2.0 s threshold
    # The threshold run loops on "c" in seed 0, matches in seed 1 and has no metadata in seed 2.
    hst_c = {0: "time rolled on and on and on", 1: refs["c"], 2: refs["c"]}
    for seed in asr_loops.SEEDS:
        meta = {"seed": seed, "dataset_sha256": "sha", "peak_process_vram_mib": 4000}
        sampled = [{"temperature": 0.2, "compression_ratio": 2.6, "avg_logprob": -1.2}]
        _write_rows(
            tmp_path / f"runs/{prod}-seed{seed}.jsonl",
            [_row("a", refs["a"]), _row("b", looped, segments=sampled), _row("c", refs["c"])],
        )
        (tmp_path / f"runs/{prod}-seed{seed}.meta.json").write_text(
            json.dumps({**meta, "condition": prod})
        )
        rows = [_row(k, v) for k, v in refs.items()]
        if seed == 1:
            rows = rows[:2]  # crashed before the last utterance
        _write_rows(tmp_path / f"runs/{fixed}-seed{seed}.jsonl", rows)
        (tmp_path / f"runs/{fixed}-seed{seed}.meta.json").write_text(
            json.dumps({**meta, "condition": fixed})
        )
        _write_rows(
            tmp_path / f"runs/{quoted}-seed{seed}.jsonl",
            [_row("a", f"\"'{refs['a']}.'\""), _row("b", refs["b"]), _row("c", refs["c"])],
        )
        (tmp_path / f"runs/{quoted}-seed{seed}.meta.json").write_text(
            json.dumps({**meta, "condition": quoted})
        )
        _write_rows(
            tmp_path / f"runs/{hst}-seed{seed}.jsonl",
            [_row("a", refs["a"]), _row("b", refs["b"]), _row("c", hst_c[seed])],
        )
        if seed != 2:
            (tmp_path / f"runs/{hst}-seed{seed}.meta.json").write_text(
                json.dumps({**meta, "condition": hst})
            )
    interrupted = CONDITIONS[5].name
    _write_rows(tmp_path / f"runs/{interrupted}-seed0.partial.jsonl", [_row("a", refs["a"])])
    stale_sha = CONDITIONS[6].name
    _write_rows(
        tmp_path / f"runs/{stale_sha}-seed0.jsonl",
        [_row(k, v) for k, v in refs.items()],
    )
    (tmp_path / f"runs/{stale_sha}-seed0.meta.json").write_text(
        json.dumps(
            {
                "condition": stale_sha,
                "seed": 0,
                "dataset_sha256": "stale-sha",
                "peak_process_vram_mib": 4000,
            }
        )
    )

    rep = asr_loops.report(tmp_path / "out/asr_loops")

    assert rep["bar"] == {
        "baseline": "asr-small-cpu-int8",
        "max_errors": 1,
        "wer": 1 / 21,
        "max_errors_quote_aware": 1,
    }
    assert rep["v1"]["asr-large-v3-cuda-float16"]["loops"] == {
        "b": ["repeat", "runaway", "appended"]
    }
    c1 = rep["conditions"][prod]
    assert c1["complete_seeds"] == [0, 1, 2] and c1["loops_per_seed"] == [1, 1, 1]
    assert not c1["meets_bar"]
    assert [s["fallback_utterances"] for s in c1["per_seed"]] == [1, 1, 1]
    assert c1["wer_vs_incumbent"]["diff"] == pytest.approx(8 / 21)
    assert c1["wer_vs_baseline"]["diff"] == pytest.approx(7 / 21)
    fx = rep["conditions"][fixed]
    assert fx["complete_seeds"] == [0, 2]
    assert fx["incomplete_seeds"] == [{"seed": 1, "problems": ["1 utterances missing"]}]
    assert fx["wer_mean"] == 0.0 and not fx["meets_bar"]  # zero errors, but a seed is missing
    q = rep["conditions"][quoted]
    assert [s["errors"] for s in q["per_seed"]] == [2, 2, 2]
    assert not q["meets_bar"] and q["meets_bar_quote_aware"]
    assert q["loops_per_seed"] == [0, 0, 0] and q["short_appends_per_seed"] == [0, 0, 0]
    h = rep["conditions"][hst]
    assert h["complete_seeds"] == [0, 1] and h["loops_per_seed"] == [1, 0]
    assert h["incomplete_seeds"][0]["seed"] == 2
    assert h["incomplete_seeds"][0]["problems"][0] == f"metadata condition=None, expected {hst!r}"
    assert rep["conditions"][CONDITIONS[1].name]["incomplete_seeds"] == [
        {"seed": seed, "problems": ["not run"]} for seed in asr_loops.SEEDS
    ]
    assert rep["conditions"][interrupted]["incomplete_seeds"][0] == {
        "seed": 0,
        "problems": ["interrupted"],
    }
    assert rep["conditions"][stale_sha]["incomplete_seeds"][0] == {
        "seed": 0,
        "problems": ["metadata dataset_sha256='stale-sha', expected 'sha'"],
    }
    checks = rep["checks"]
    reproduced = checks["production_decode_reproduces_v1"]
    assert [r["temperature_0_identical_to_v1"] for r in reproduced] == [2, 2, 2]
    assert [r["temperature_0_utterances"] for r in reproduced] == [2, 2, 2]
    assert not checks["production_decode_ok"]  # 1 loop per seed is under the minimum of 5
    # Seed 0 is the only seed where both the threshold run and its counterpart are complete.
    assert checks["hallucination_threshold_effect"] == [
        {"condition": hst, "vs": fixed, "seed": 0, "differ": ["c"]}
    ]
    md = (tmp_path / "out/asr_loops.md").read_text()
    assert f"`{fixed}` seed 1: incomplete (1 utterances missing)" in md
    assert f"`{interrupted}` seed 0: incomplete (interrupted)" in md
    assert "6 of 8 configurations have incomplete seeds" in md
    assert "None of the 8 configurations meets the bar." in md
    assert f"With quote marks stripped from word ends, `{quoted}` would meet it" in md


def test_short_appends_are_reported_apart_from_loops_and_ignore_quote_marks() -> None:
    refs = {"a": "nothing more was said", "b": "he's not a man for country quarters"}
    rows = [
        _row("a", "nothing more was said you"),
        _row("b", "\"'He's not a man for country quarters.'"),  # stray closing quote mark
    ]
    s = score_run(rows, refs)
    assert not s["loops"] and s["short_appends"] == {"a": "you"}


def test_render_markdown_shows_passing_gap_and_shared_gpu_fraction() -> None:
    per = [
        {
            "seed": 0,
            "errors": 1,
            "wer_quote_aware": 0.01,
            "wer_without_loops": 0.01,
            "rtf_after_first": 0.02,
            "fallback_utterances": 0,
            "hypotheses_with_digits": 0,
            "peak_process_vram_mib": 2700,
            "foreign_gpu_peak_mib": 2048,
            "loops": {},
            "high_wer_unflagged": {},
        },
        {
            "seed": 1,
            "errors": 2,
            "wer_quote_aware": 0.02,
            "wer_without_loops": 0.02,
            "rtf_after_first": 0.02,
            "fallback_utterances": 0,
            "hypotheses_with_digits": 0,
            "peak_process_vram_mib": 2700,
            "foreign_gpu_peak_mib": 200,
            "loops": {},
            "high_wer_unflagged": {},
        },
        {
            "seed": 2,
            "errors": 2,
            "wer_quote_aware": 0.02,
            "wer_without_loops": 0.02,
            "rtf_after_first": 0.02,
            "fallback_utterances": 0,
            "hypotheses_with_digits": 0,
            "peak_process_vram_mib": 2700,
            "foreign_gpu_peak_mib": 200,
            "loops": {},
            "high_wer_unflagged": {},
        },
    ]
    per_next = [{**s, "errors": 2, "foreign_gpu_peak_mib": 0} for s in per]

    def cond(per_seed: list[dict[str, Any]], wer: float) -> dict[str, Any]:
        return {
            "complete_seeds": [0, 1, 2],
            "incomplete_seeds": [],
            "per_seed": per_seed,
            "wer_mean": wer,
            "wer_min": wer,
            "wer_max": wer,
            "wer_vs_baseline": None,
            "wer_vs_incumbent": None,
            "loops_per_seed": [0, 0, 0],
            "short_appends_per_seed": [0, 0, 0],
            "hypotheses_varying_across_seeds": [],
            "varying_without_fallback": [],
            "meets_bar": True,
            "meets_bar_quote_aware": True,
        }

    rep: dict[str, Any] = {
        "utterances": 3,
        "ref_words": 100,
        "seeds": [0, 1, 2],
        "bar": {
            "baseline": "asr-small-cpu-int8",
            "max_errors": 5,
            "wer": 0.05,
            "max_errors_quote_aware": 5,
        },
        "v1": {},
        "conditions": {"cond-a": cond(per, 0.0167), "cond-b": cond(per_next, 0.02)},
        "checks": {
            "production_decode_reproduces_v1": [],
            "production_decode_ok": True,
            "hallucination_threshold_effect": [],
        },
    }
    runs = {
        (k, seed): {"a": _row("a", "ok")} for k in ("cond-a", "cond-b") for seed in asr_loops.SEEDS
    }
    md = asr_loops.render_markdown(rep, runs, {})
    assert "0.0200 (1/3*)" in md
    assert "Lowest mean WER on this set: `cond-a` (mean 1.67 errors vs 2.00 for the next" in md
