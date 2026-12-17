"""Self-contained CPU unit tests for the ``media-index#35`` held-out GPU ASR eval harness."""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
import asr_heldout  # type: ignore[import-not-found]
import asr_loops  # type: ignore[import-not-found]
import audio_bakeoff  # type: ignore[import-not-found]


def _simple_norm(text: str) -> list[str]:
    return [w for w in text.lower().replace("\u2019", "'").split() if w]


def test_fast_myers_matches_reference_dp_and_trailing_insertions() -> None:
    cases: list[tuple[list[str], list[str]]] = [
        ([], []),
        ([], ["a", "b", "c"]),
        (["a", "b"], []),
        (["a", "b"], ["a", "c"]),
        (["a", "b"], ["a", "c", "d"]),
        (["the", "cat", "sat"], ["the", "cat", "sat", "to", "be", "continued"]),
        (["a"] * 10, ["a"] * 10 + ["x"] * 25),
    ]
    rng = random.Random(42)
    vocab = [f"w{i}" for i in range(12)]
    for _ in range(40):
        ref = [rng.choice(vocab) for _ in range(rng.randint(1, 30))]
        hyp = list(ref)
        for _ in range(rng.randint(0, 8)):
            op = rng.choice(["sub", "ins", "del"])
            if op == "sub" and hyp:
                hyp[rng.randrange(len(hyp))] = rng.choice(vocab)
            elif op == "ins":
                hyp.insert(rng.randrange(len(hyp) + 1), rng.choice(vocab))
            elif op == "del" and hyp:
                hyp.pop(rng.randrange(len(hyp)))
        if rng.random() < 0.5:
            hyp.extend(rng.choice(vocab) for _ in range(rng.randint(1, 15)))
        cases.append((ref, hyp))

    for ref, hyp in cases:
        err, tail = asr_heldout.fast_word_errors_and_trailing(ref, hyp)
        assert err == audio_bakeoff.word_errors(ref, hyp)
        assert tail == asr_loops.trailing_insertions(ref, hyp)


def test_fast_myers_handles_large_runaway_append_exactly() -> None:
    ref = [f"tok{i}" for i in range(400)]
    hyp = [*ref, *(f"extra{i}" for i in range(200))]
    err, tail = asr_heldout.fast_word_errors_and_trailing(ref, hyp)
    assert err == 200 and tail == 200


def test_long_form_loop_detector_catches_long_period_repeats_and_bursts() -> None:
    # A 25-word clause repeated twice has period 25 (> 23-word 4-gram/50 blind spot).
    base = [f"w{i}" for i in range(300)]
    clause = [f"rep{i}" for i in range(25)]
    ref = base[:100] + clause + base[100:]
    hyp = base[:100] + clause + clause + base[100:]
    res = asr_heldout.long_form_loop_analysis(ref, hyp)
    assert "local_repeat_8gram" in res["reasons"]
    assert "insertion_burst" in res["reasons"]
    assert res["episodes"] >= 2

    # Natural recurring 4-gram far apart in a long call does NOT trigger local_repeat_4gram.
    phrase = ["thank", "you", "very", "much"]
    long_ref = [*base[:120], *phrase, *base[120:240], *phrase, *base[240:]]
    long_hyp = [*long_ref[:260], *phrase, *long_ref[260:]]
    clean = asr_heldout.long_form_loop_analysis(long_ref, long_hyp)
    assert "local_repeat_4gram" not in clean["reasons"]
    assert "local_repeat_8gram" not in clean["reasons"]

    # 3x repetition of a 4-gram inside 50 words DOES trigger local_repeat_4gram (and if ref had
    # it 3x once, hyp repeating it 4x still triggers because hyp_max > max(2, ref_max)).
    ref_3x = [*phrase, "a", *phrase, "b", *phrase, *base[:80]]
    hyp_4x = [*phrase, "a", *phrase, "b", *phrase, "c", *phrase, *base[:80]]
    res_4x = asr_heldout.long_form_loop_analysis(ref_3x, hyp_4x)
    assert "local_repeat_4gram" in res_4x["reasons"]


def test_window_loop_detector_catches_6gram_repeat_silence_hallucination_and_tail_guard() -> None:
    # 2x repeat of a 10-word sentence in a 30s window triggers repeat_6gram.
    sent = [f"s{i}" for i in range(10)]
    r = asr_heldout.window_loop_reasons(
        sent + sent, duration_sec=30.0, is_silent_probe=False, speech_ratio=0.8, rms_dbfs=-20.0
    )
    assert "repeat_6gram" in r["loop_reasons"]

    # Short final window (1 s with 6 words = 360 wpm) must NOT false-trigger runaway_wpm.
    tail_r = asr_heldout.window_loop_reasons(
        ["one", "two", "three", "four", "five", "six"],
        duration_sec=1.0,
        is_silent_probe=False,
        speech_ratio=0.9,
        rms_dbfs=-20.0,
    )
    assert "runaway_wpm" not in tail_r["loop_reasons"]

    # Silence probe with >= 3 words flags silence_hallucination.
    sil = asr_heldout.window_loop_reasons(
        ["thank", "you", "for", "watching"],
        duration_sec=30.0,
        is_silent_probe=True,
        speech_ratio=0.0,
        rms_dbfs=-60.0,
    )
    assert sil["silent_eligible"] and sil["silence_hallucination"]

    # Speech-active window with empty transcript flags speech_active_empty.
    empty = asr_heldout.window_loop_reasons(
        [], duration_sec=30.0, is_silent_probe=False, speech_ratio=0.5, rms_dbfs=-22.0
    )
    assert empty["speech_active_empty"]


def test_timestamp_checker_catches_nan_non_monotonic_and_out_of_range() -> None:
    good = [
        {"start_sec": 0.1, "end_sec": 0.4},
        {"start_sec": 0.4, "end_sec": 0.9},
    ]
    g = asr_heldout.check_word_timestamps(good, duration_sec=1.0)
    assert g["timestamps_finite"] and g["timestamps_monotonic"] and g["timestamps_in_range"]
    assert g["timestamp_violations"] == 0

    bad_nan = [{"start_sec": math.nan, "end_sec": 0.5}]
    bn = asr_heldout.check_word_timestamps(bad_nan, duration_sec=1.0)
    assert not bn["timestamps_finite"] and bn["timestamp_violations"] == 1

    bad_order = [
        {"start_sec": 0.8, "end_sec": 0.9},
        {"start_sec": 0.5, "end_sec": 2.0},
    ]
    bo = asr_heldout.check_word_timestamps(bad_order, duration_sec=1.0)
    assert not bo["timestamps_monotonic"] and not bo["timestamps_in_range"]
    assert bo["timestamp_violations"] == 1


def test_sampling_is_deterministic_stratified_and_sanitizes_ids() -> None:
    rows_a = [
        {"id": f"spk{s:02d}-{i:03d}", "speaker_id": s, "text": "ok"}
        for s in range(10)
        for i in range(15)
    ]
    p1 = asr_heldout.sample_stratum_a(rows_a, 65, seed=20261216)
    p2 = asr_heldout.sample_stratum_a(rows_a, 65, seed=20261216)
    assert [r["id"] for r in p1] == [r["id"] for r in p2]
    assert len(p1) == 65 and len({r["speaker_id"] for r in p1}) == 10

    rows_b1 = [
        {"file_id": f"{sec}_{i}", "sector": sec, "audio_length": 1000 + i * 100}
        for sec in ("A", "B", "C", "D")
        for i in range(5)
    ]
    b1 = asr_heldout.sample_stratum_b1(rows_b1, 7, seed=20261216)
    assert len(b1) == 7 and {r["sector"] for r in b1} == {"A", "B", "C", "D"}

    assert asr_heldout.sanitize_id("1234-5678_0001") == "1234-5678_0001"
    with pytest.raises(ValueError, match="unsafe"):
        asr_heldout.sanitize_id("../escape")


def test_bracket_strip_ratio_and_ceil_256() -> None:
    assert asr_heldout.bracket_strip_ratio("hello [inaudible] world") > 0.2
    assert asr_heldout.bracket_strip_ratio("plain transcript without brackets") == 0.0
    assert asr_heldout.ceil_256(2100 * 1.15) == 2560
    assert asr_heldout.ceil_256(256.0) == 256
    assert asr_heldout.ceil_256(256.1) == 512


def test_heldout_decode_probe_enforces_exact_production_kwargs() -> None:
    class _StubModel:
        def transcribe(self, _audio: Any, **_kw: Any) -> tuple[Any, Any]:
            seg = SimpleNamespace(
                text=" hi",
                words=[SimpleNamespace(word="hi", start=0.1, end=0.5)],
                temperature=0.0,
                compression_ratio=1.1,
                avg_logprob=-0.2,
            )
            info = SimpleNamespace(
                duration=2.0, duration_after_vad=1.5, language="en", language_probability=0.99
            )
            return iter([seg]), info

    probe = asr_heldout.HeldoutDecodeProbe(_StubModel())
    segs, _ = probe.transcribe(
        np.zeros(1600, dtype=np.float32), word_timestamps=True, vad_filter=True
    )
    assert len(list(segs)) == 1
    assert probe.last_info["duration_after_vad"] == 1.5
    with pytest.raises(ValueError, match="unexpected production transcribe kwargs"):
        probe.transcribe(np.zeros(1600, dtype=np.float32), word_timestamps=True, vad_filter=False)


class _FakeWhisper:
    events: ClassVar[list[str]] = []

    def __init__(self, model_size: str, *_a: object, **_k: object) -> None:
        self.model_size = model_size
        _FakeWhisper.events.append(f"load:{model_size}")

    def transcribe(self, audio: np.ndarray, **_kw: Any) -> tuple[Any, Any]:
        dur = max(0.2, audio.size / 16000.0)
        text = (
            "the quick brown fox jumps"
            if self.model_size == "large-v3-turbo"
            else "the quik bron fox"
        )
        words = [
            SimpleNamespace(word=w, start=0.05 * i, end=min(dur, 0.05 * i + 0.04))
            for i, w in enumerate(text.split())
        ]
        seg = SimpleNamespace(
            text=" " + text,
            words=words,
            temperature=0.0,
            compression_ratio=1.2,
            avg_logprob=-0.25,
        )
        info = SimpleNamespace(
            duration=dur, duration_after_vad=dur, language="en", language_probability=0.98
        )
        return iter([seg]), info


def test_seeded_run_guarded_resume_and_full_report_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from media_index import audio

    _FakeWhisper.events = []
    ct2 = SimpleNamespace(
        __version__="4.9.2", set_random_seed=lambda s: _FakeWhisper.events.append(f"seed:{s}")
    )
    fw = SimpleNamespace(__version__="1.2.1", WhisperModel=_FakeWhisper)
    utils = SimpleNamespace(download_model=lambda m, local_files_only: f"/hub/{m}-snap")
    monkeypatch.setitem(sys.modules, "ctranslate2", ct2)
    monkeypatch.setitem(sys.modules, "faster_whisper", fw)
    monkeypatch.setitem(sys.modules, "faster_whisper.utils", utils)
    monkeypatch.setattr(audio, "_load_cuda12_cublas", lambda: None)

    root = tmp_path / "data"
    runs = tmp_path / "runs"
    root.mkdir()
    runs.mkdir()
    wav_path = root / "clip.wav"
    asr_heldout._write_pcm16_wav(wav_path, np.zeros(16000, dtype=np.float32))
    probe_path = root / "probe.wav"
    asr_heldout._write_pcm16_wav(probe_path, np.zeros(16000, dtype=np.float32))

    dataset = {
        "name": "asr-heldout-v1",
        "seed": asr_heldout.SEED,
        "normalizer_sha256": asr_heldout.NORMALIZER_SHA256,
        "disjoint_check": {
            "v1_dataset_checked": True,
            "speaker_overlap": 0,
            "utterance_overlap": 0,
        },
        "stratum_a": [
            {
                "id": f"a:{i}",
                "path": str(wav_path),
                "text": "the quick brown fox jumps",
                "speaker": i % 3,
            }
            for i in range(6)
        ],
        "stratum_b1": [
            {
                "id": f"b1:{i}",
                "file_id": f"{i}",
                "path": str(wav_path),
                "text": "the quick brown fox jumps",
                "sector": f"S{i}",
                "audio_length_sec": 1.0,
            }
            for i in range(3)
        ],
        "stratum_b2_calls": ["b1:0"],
        "stratum_b2_probes": [
            {
                "id": "probe:p0",
                "call_id": "probe",
                "window_index": 0,
                "path": str(probe_path),
                "start_sec": 0.0,
                "end_sec": 1.0,
                "is_silent_probe": True,
            }
        ],
    }
    (root / "dataset.json").write_text(json.dumps(dataset), encoding="utf-8")
    monkeypatch.setattr(asr_heldout, "ROOT", root)
    monkeypatch.setattr(asr_heldout, "RUNS", runs)
    monkeypatch.setattr(asr_heldout, "_git_state", lambda: {"git_sha": "abc", "git_dirty": False})

    class _NoPeak:
        foreign_peak_mib = 0

        def stop(self) -> int:
            return 2200

    monkeypatch.setattr(asr_heldout, "_ProcessVramPeak", _NoPeak)

    for stratum in ("a", "b1", "b2"):
        for model in asr_heldout.MODELS:
            for seed in asr_heldout.SEEDS:
                asr_heldout.run_stratum(model, stratum, seed)

    # Guarded resume skips verified complete run without reloading Whisper.
    _FakeWhisper.events = []
    asr_heldout.run_stratum("small", "a", 0)
    assert _FakeWhisper.events == []

    # Write mocked vram-check, abba-rtf, and cpu-sanity files to exercise full gate evaluation.
    (runs / "vram-check.json").write_text(
        json.dumps(
            {
                "in_process_delta": {
                    "small": {
                        "torch_ctx_mib": 620,
                        "peak_process_vram_mib": 1400,
                        "delta_above_torch_ctx_mib": 780,
                        "calibrated_budget_mib": 1024,
                        "after_unload_vram_mib": 700,
                        "reclaimed_mib": 700,
                    },
                    "large-v3-turbo": {
                        "torch_ctx_mib": 620,
                        "peak_process_vram_mib": 2800,
                        "delta_above_torch_ctx_mib": 2180,
                        "calibrated_budget_mib": 2560,
                        "after_unload_vram_mib": 700,
                        "reclaimed_mib": 2100,
                    },
                },
                "coresident_3model": {
                    "after_qwen3_vl_mib": 6200,
                    "after_clap_batch8_mib": 9300,
                    "with_all_3_models_mib": 11500,
                    "peak_3model_process_vram_mib": 11800,
                    "after_asr_unload_mib": 9500,
                    "asr_reclaimed_mib": 2000,
                },
            }
        ),
        encoding="utf-8",
    )
    (runs / "abba-rtf.json").write_text(
        json.dumps(
            {
                "any_contaminated": False,
                "small_median_rtf": 0.018,
                "small_min_rtf": 0.017,
                "small_max_rtf": 0.019,
                "turbo_median_rtf": 0.016,
                "turbo_min_rtf": 0.015,
                "turbo_max_rtf": 0.017,
                "rtf_ratio_turbo_over_small": 0.016 / 0.018,
                "mann_whitney_p": 0.0022,
                "runs": [{"gui_display_apps": [], "xid_check": 0}],
                "profiles": {
                    "small": {
                        "audio_seconds": 60.0,
                        "ablation": {
                            "vad0_ts0": {"rtf": 0.01, "cpu_ratio": 1.0, "words_per_sec": 100},
                            "vad1_ts0": {"rtf": 0.014, "cpu_ratio": 1.0, "words_per_sec": 100},
                            "vad1_ts1": {"rtf": 0.018, "cpu_ratio": 1.0, "words_per_sec": 100},
                        },
                    },
                    "large-v3-turbo": {
                        "audio_seconds": 60.0,
                        "ablation": {
                            "vad0_ts0": {"rtf": 0.009, "cpu_ratio": 1.0, "words_per_sec": 100},
                            "vad1_ts0": {"rtf": 0.012, "cpu_ratio": 1.0, "words_per_sec": 100},
                            "vad1_ts1": {"rtf": 0.016, "cpu_ratio": 1.0, "words_per_sec": 100},
                        },
                    },
                },
                "e2e": {
                    "small": {
                        "windows": 4,
                        "audio_seconds": 120.0,
                        "decode_s": 0.1,
                        "asr_s": 2.0,
                        "features_s": 0.1,
                        "clap_s": 0.3,
                        "qwen3_vl_embed_s": 0.5,
                        "total_s": 3.0,
                        "asr_share_pct": 66.7,
                    },
                    "large-v3-turbo": {
                        "windows": 4,
                        "audio_seconds": 120.0,
                        "decode_s": 0.1,
                        "asr_s": 1.8,
                        "features_s": 0.1,
                        "clap_s": 0.3,
                        "qwen3_vl_embed_s": 0.5,
                        "total_s": 2.8,
                        "asr_share_pct": 64.3,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (runs / "cpu-sanity.json").write_text(
        json.dumps(
            {
                "models": {
                    "small": {
                        "load_seconds": 0.5,
                        "wall_seconds": 2.0,
                        "audio_seconds": 10.0,
                        "rtf": 0.2,
                        "peak_rss_mib": 1200.0,
                    },
                    "large-v3-turbo": {
                        "load_seconds": 1.0,
                        "wall_seconds": 5.0,
                        "audio_seconds": 10.0,
                        "rtf": 0.5,
                        "peak_rss_mib": 2500.0,
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    out = tmp_path / "out" / "asr_heldout_v1"
    rep = asr_heldout.report(out, normalizer=_simple_norm)
    assert rep["gates"]["gate1_completeness_integrity"]["pass"] is True
    assert rep["gates"]["gate2_quality_wer"]["pass"] is True
    assert rep["gates"]["gate4_vram_budget"]["pass"] is True
    assert rep["gates"]["gate5_throughput_abba_rtf"]["pass"] is True
    assert rep["stratum_a"]["models"]["large-v3-turbo"]["wer_mean"] == 0.0
    assert rep["stratum_a"]["models"]["small"]["wer_mean"] == pytest.approx(0.6)
    md = out.with_suffix(".md").read_text(encoding="utf-8")
    assert "CC BY-SA 4.0" in md and "CC BY 4.0" in md


def test_real_whisper_normalizer_and_scipy_when_installed() -> None:
    pytest.importorskip("transformers")
    pytest.importorskip("scipy")
    norm = asr_heldout.load_whisper_normalizer()
    assert norm("\"'So it is,' said Anders.") == ["so", "it", "is", "said", "anders"]
    assert norm("won\u2019t don\u2019t") == ["will", "not", "do", "not"]
    assert norm("meter, roughly 1 yard 3 inches.") == norm("METER ROUGHLY ONE YARD THREE INCHES")
    p = asr_heldout.mann_whitney_permutation_p(
        [1.0, 1.1, 1.2, 1.3, 1.4, 1.5], [2.0, 2.1, 2.2, 2.3, 2.4, 2.5]
    )
    assert p < 0.01
