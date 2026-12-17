"""Whisper repetition loops on the GPU (``media-index#17``): decode options and large-v3-turbo.

In the ``#3`` bakeoff, faster-whisper ``large-v3`` (CUDA fp16) repeated the sentence or appended
unrelated text on some LibriSpeech utterances. This compares ``condition_on_previous_text``,
``hallucination_silence_threshold`` and ``large-v3-turbo`` on the same 200 utterances. Each
utterance goes through the production :meth:`FasterWhisperAsrBackend.transcribe` (word
timestamps, VAD filter); :class:`DecodeProbe` stands in for the loaded ``WhisperModel`` to add
the condition's options to that call and to record each segment's decoding temperature. The
protocol and decision rule are pre-registered in ``evals/README.md``. Scoring reuses the ``#3``
normalizer and WER so the numbers compare with its 3.4% bar; the ``#3`` runs are read, never
written.

Steps (gpu-eval venv, one GPU job at a time)::

    HF_HUB_OFFLINE=1 python evals/asr_loops.py run-all
    python evals/asr_loops.py report --out evals/results/asr_loops_v1

A run is one condition and seed in its own process. Its rows go to ``<run>.partial.jsonl``,
renamed to ``<run>.jsonl`` when every utterance is done. An interrupted run starts over: the
seeded sampler state carries from one utterance to the next, so a resumed run would not match an
uninterrupted one, and a run takes one to two minutes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
for _p in (str(_HERE), str(_REPO / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import audio_bakeoff  # noqa: E402
from audio_bakeoff import (  # noqa: E402
    SEED,
    JsonlSink,
    _normalize,
    _ProcessVramPeak,
    decode,
    paired_bootstrap_wer,
    word_errors,
)

RUNS = Path.home() / ".cache" / "media-index" / "evals" / "runs" / "asr-loops-v1"
V1_RUNS = audio_bakeoff.RUNS
SEEDS = (0, 1, 2)
# The bar from #17: small on CPU int8 in the #3 bakeoff (139 errors in 4090 reference words).
BASELINE = "asr-small-cpu-int8"
# What production runs today: small on the GPU slot (#3, added after its rule-4 decision).
INCUMBENT = "asr-small-cuda-float16"
V1_LARGE = "asr-large-v3-cuda-float16"
V1_REFERENCE_RUNS = (BASELINE, INCUMBENT, V1_LARGE)
LOOP_NGRAM = 4
APPENDED_WORDS = 3
# Condition 1 re-measures the #3 large-v3 run; fewer loops than this in a seed means the harness
# is not reproducing the failure and is investigated before any result is reported.
MIN_REPRODUCED_LOOPS = 5
# Unflagged utterances above this WER are listed, so loops the detector misses can be audited.
AUDIT_UTTERANCE_WER = 0.2
# Another process holding more than this during a run is flagged next to its RTF.
FOREIGN_GPU_MIB = 1024


@dataclass(frozen=True)
class Condition:
    """One pre-registered decode configuration; every other option is the production one."""

    model: str
    condition_on_previous_text: bool
    hallucination_silence_threshold: float | None

    @property
    def name(self) -> str:
        hst = self.hallucination_silence_threshold
        return (
            f"{self.model}-cuda-float16-cpt{int(self.condition_on_previous_text)}"
            f"-hst{'none' if hst is None else f'{hst:g}'}"
        )

    @property
    def decode_options(self) -> dict[str, Any]:
        return {
            "condition_on_previous_text": self.condition_on_previous_text,
            "hallucination_silence_threshold": self.hallucination_silence_threshold,
        }


CONDITIONS = tuple(
    Condition(model, cpt, hst)
    for model in ("large-v3", "large-v3-turbo")
    for cpt in (True, False)
    for hst in (None, 2.0)
)
PRODUCTION_DECODE = CONDITIONS[0]


def condition_by_name(name: str) -> Condition:
    for cond in CONDITIONS:
        if cond.name == name:
            return cond
    raise KeyError(name)


# --------------------------------------------------------------------------- scoring


def normalize_quotes(text: str) -> list[str]:
    """The ``#3`` normalizer, then quote apostrophes stripped from the ends of each token.

    ``_normalize`` keeps ``'`` for contractions, so a nested quote (``"'So it is,' said
    Anders."``) leaves ``'so`` and a bare ``'`` as tokens that count as errors. Secondary metric
    only: the bar is set with ``_normalize``.
    """
    return [w for w in (t.strip("'") for t in _normalize(text)) if w]


def _ngrams(words: Sequence[str], n: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(words[i : i + n]) for i in range(len(words) - n + 1))


def trailing_insertions(ref: Sequence[str], hyp: Sequence[str]) -> int:
    """Words the hypothesis adds after the end of the reference, in a minimum-edit alignment.

    The largest ``k`` for which aligning all of ``ref`` to ``hyp[:-k]`` and inserting the last
    ``k`` words costs no more than the best alignment, so a final substitution is not counted.
    """
    prev = list(range(len(hyp) + 1))  # last row of the word_errors table: ref vs hyp[:j]
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    m = len(hyp)
    return max(k for k in range(m + 1) if prev[m - k] + k == prev[m])


def loop_reasons(
    ref: Sequence[str], hyp: Sequence[str], *, trailing: int | None = None
) -> list[str]:
    """Why a hypothesis counts as a repetition loop (empty when it does not).

    - ``repeat``: a word 4-gram occurs at least twice in the hypothesis and more often than in
      the reference, so repeats the speaker said are not counted.
    - ``runaway``: the hypothesis is at least ``max(5, ceil(len(ref) / 4))`` words longer than
      the reference, which catches inserted text that does not repeat itself.
    - ``appended``: at least 3 words follow the end of the reference (``To be continued...``).
      Every utterance without a loop in the ``#3`` runs ends with 0 or 1.

    Shorter insertions pass all three; the report lists unflagged utterances above 20% WER so
    they can be audited.
    """
    reasons = []
    ref_grams = _ngrams(ref, LOOP_NGRAM)
    if any(c >= 2 and c > ref_grams[g] for g, c in _ngrams(hyp, LOOP_NGRAM).items()):
        reasons.append("repeat")
    if len(hyp) - len(ref) >= max(5, math.ceil(0.25 * len(ref))):
        reasons.append("runaway")
    if trailing is None:
        trailing = trailing_insertions(ref, hyp)
    if trailing >= APPENDED_WORDS:
        reasons.append("appended")
    return reasons


def run_problems(
    rows: Sequence[dict[str, Any]],
    ids: Sequence[str],
    meta: dict[str, Any],
    expected: dict[str, Any],
) -> list[str]:
    """Why a run cannot be scored as complete (empty when it can).

    A complete run has exactly one row per dataset utterance, none of them an error, and
    metadata naming the expected condition, seed and dataset.
    """
    problems = []
    seen = Counter(r["id"] for r in rows)
    if dupes := sorted(i for i, c in seen.items() if c > 1):
        problems.append(f"duplicate rows: {', '.join(dupes)}")
    if missing := sorted(set(ids) - set(seen)):
        problems.append(f"{len(missing)} utterances missing")
    if extra := sorted(set(seen) - set(ids)):
        problems.append(f"rows for unknown utterances: {', '.join(extra)}")
    if errored := [r["id"] for r in rows if r.get("error")]:
        problems.append(f"{len(errored)} utterances raised: {', '.join(errored)}")
    for key, want in expected.items():
        if meta.get(key) != want:
            problems.append(f"metadata {key}={meta.get(key)!r}, expected {want!r}")
    return problems


def score_run(rows: Iterable[dict[str, Any]], refs: dict[str, str]) -> dict[str, Any]:
    """Corpus WER, loops and timestamp checks of one complete run, rescored from its hypotheses."""
    rows = list(rows)
    errors = ref_words = q_errors = q_ref_words = 0
    loops: dict[str, list[str]] = {}
    appends: dict[str, str] = {}
    per_utt: dict[str, int] = {}
    for r in rows:
        ref, hyp = _normalize(refs[r["id"]]), _normalize(r["hyp"])
        e = word_errors(ref, hyp)
        per_utt[r["id"]] = e
        errors += e
        ref_words += len(ref)
        qref, qhyp = normalize_quotes(refs[r["id"]]), normalize_quotes(r["hyp"])
        q_errors += word_errors(qref, qhyp)
        q_ref_words += len(qref)
        # Quote-aware words, so a stray quote mark is not counted as an appended word.
        if reasons := loop_reasons(qref, qhyp):
            loops[r["id"]] = reasons
        elif tail := trailing_insertions(qref, qhyp):
            appends[r["id"]] = " ".join(qhyp[-tail:])
    clean = [r for r in rows if r["id"] not in loops]
    clean_words = sum(len(_normalize(refs[r["id"]])) for r in clean)
    later = rows[1:]  # the first utterance carries CUDA warm-up
    audit = {
        r["id"]: round(per_utt[r["id"]] / max(1, len(_normalize(refs[r["id"]]))), 3)
        for r in clean
        if per_utt[r["id"]] > AUDIT_UTTERANCE_WER * len(_normalize(refs[r["id"]]))
    }
    return {
        "utterances": len(rows),
        "errors": errors,
        "ref_words": ref_words,
        "wer": errors / ref_words if ref_words else None,
        "errors_quote_aware": q_errors,
        "wer_quote_aware": q_errors / q_ref_words if q_ref_words else None,
        "wer_without_loops": sum(per_utt[r["id"]] for r in clean) / clean_words
        if clean_words
        else None,
        "loops": loops,
        # Words appended past the end of the reference, too few for the loop rule (diagnostic).
        "short_appends": appends,
        "high_wer_unflagged": audit,
        "hypotheses_with_digits": sum(bool(re.search(r"\d", r["hyp"])) for r in rows),
        "timestamps_ok": all(r["timestamps_monotonic"] and r["timestamps_in_range"] for r in rows),
        "rtf_after_first": sum(r["seconds"] for r in later) / sum(r["audio_seconds"] for r in later)
        if later
        else None,
        "per_utterance_errors": per_utt,
    }


def meets_bar(
    seeds: Sequence[dict[str, Any]], *, utterances: int, max_errors: int, errors_key: str = "errors"
) -> bool:
    """The #17 bar: in every seed, every utterance scored, errors at or below the baseline's,
    no looping utterance, and every word timestamp monotonic and in range.

    ``errors_key="errors_quote_aware"`` applies the same bar with the quote-aware normalizer,
    which is reported only when the two verdicts differ.
    """
    return bool(seeds) and all(
        s["utterances"] == utterances
        and s[errors_key] <= max_errors
        and not s["loops"]
        and s["timestamps_ok"]
        for s in seeds
    )


# --------------------------------------------------------------------------- GPU runs


class DecodeProbe:
    """Stands in for a loaded ``WhisperModel`` inside the production backend.

    It adds the condition's decode options to the production ``transcribe`` call (refusing to
    override an option production sets), and records what each yielded segment's decode did:
    faster-whisper re-decodes a window by sampling at a higher temperature when its output
    compresses too well or scores too low, which is where the seed matters.
    """

    def __init__(self, model: Any, options: dict[str, Any]) -> None:
        self._model = model
        self._options = options
        self.last_kwargs: dict[str, Any] = {}
        self.segments: list[dict[str, float]] = []

    def transcribe(self, audio: Any, **kwargs: Any) -> tuple[Iterator[Any], Any]:
        if clash := sorted(set(kwargs) & set(self._options)):
            raise ValueError(f"production already sets {clash}")
        self.last_kwargs = {**kwargs, **self._options}
        self.segments = []
        segments, info = self._model.transcribe(audio, **self.last_kwargs)

        def observed() -> Iterator[Any]:
            for seg in segments:
                self.segments.append(
                    {
                        "temperature": float(seg.temperature),
                        "compression_ratio": round(float(seg.compression_ratio), 3),
                        "avg_logprob": round(float(seg.avg_logprob), 3),
                    }
                )
                yield seg

        return observed(), info


def dataset_sha256() -> str:
    return hashlib.sha256((audio_bakeoff.ROOT / "dataset.json").read_bytes()).hexdigest()


def _git_state() -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(_REPO), *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    return {"git_sha": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain"))}


def _model_snapshot(model: str) -> str:
    from faster_whisper.utils import download_model  # type: ignore[import-not-found]

    return Path(download_model(model, local_files_only=True)).name


def run_condition(cond: Condition, seed: int) -> None:
    """Transcribe every utterance with one condition and seed, from a fresh start."""
    import ctranslate2  # type: ignore[import-not-found]
    import faster_whisper  # type: ignore[import-not-found]

    from media_index.audio import FasterWhisperAsrBackend

    data = audio_bakeoff.load_dataset()
    name = f"{cond.name}-seed{seed}"
    final = RUNS / f"{name}.jsonl"
    partial = RUNS / f"{name}.partial.jsonl"
    if final.exists():
        print(f"[{name}] complete")
        return
    if partial.exists():
        print(f"[{name}] discarding an interrupted run; seeded runs restart, never resume")
        partial.unlink()
    # Before the model exists: ctranslate2 seeds a worker thread's sampler on its first use.
    ctranslate2.set_random_seed(seed)
    backend = FasterWhisperAsrBackend(cond.model, gpu_compute_type="float16")
    peak = _ProcessVramPeak()
    t0 = time.perf_counter()
    probe = DecodeProbe(backend._ensure_loaded("gpu"), cond.decode_options)
    load_s = time.perf_counter() - t0
    backend._models["gpu"] = probe
    sink = JsonlSink(partial)
    kwargs_seen: set[str] = set()
    for utt in data["asr"]:
        wav = decode(utt["path"])
        row: dict[str, Any] = {"id": utt["id"], "audio_seconds": wav.size / 16000}
        t = time.perf_counter()
        try:
            res = backend.transcribe(wav, device="gpu")
        except Exception as exc:  # recorded and counted: the run then fails the bar
            sink.write({**row, "error": repr(exc)})
            continue
        row["seconds"] = round(time.perf_counter() - t, 4)
        kwargs_seen.add(json.dumps(probe.last_kwargs, sort_keys=True))
        starts = [w.start_sec for w in res.words]
        sink.write(
            {
                **row,
                "hyp": res.text,
                "language": res.language,
                "words": len(res.words),
                "segments": probe.segments,
                "timestamps_monotonic": starts == sorted(starts),
                "timestamps_in_range": all(
                    0 <= w.start_sec <= w.end_sec <= wav.size / 16000 + 0.5 for w in res.words
                ),
            }
        )
    sink.close()
    meta = {
        "condition": cond.name,
        "decode_options": cond.decode_options,
        "transcribe_kwargs_seen": [json.loads(k) for k in sorted(kwargs_seen)],
        "seed": seed,
        "dataset_sha256": dataset_sha256(),
        "model_snapshot": _model_snapshot(cond.model),
        "faster_whisper": faster_whisper.__version__,
        "ctranslate2": ctranslate2.__version__,
        "load_seconds": round(load_s, 2),
        "peak_process_vram_mib": peak.stop(),
        "foreign_gpu_peak_mib": peak.foreign_peak_mib,
        **_git_state(),
    }
    (RUNS / f"{name}.meta.json").write_text(json.dumps(meta, indent=1))
    partial.rename(final)
    print(f"[{name}] done")


def run_all() -> None:
    """Every condition and seed, each in a fresh process (fresh seed, model unloaded).

    Seeds are the outer loop, so each pass covers all conditions and drift over the session
    spreads across them.
    """
    for seed in SEEDS:
        for cond in CONDITIONS:
            subprocess.run(
                [sys.executable, __file__, "run", "--condition", cond.name, "--seed", str(seed)],
                check=True,
            )


# --------------------------------------------------------------------------- report


def _load_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def _fell_back(row: dict[str, Any]) -> bool:
    return any(s["temperature"] > 0 for s in row.get("segments", ()))


def _differing(a: dict[str, dict[str, Any]], b: dict[str, dict[str, Any]]) -> list[str]:
    return sorted(uid for uid in a if uid in b and a[uid]["hyp"] != b[uid]["hyp"])


def report(out: Path) -> dict[str, Any]:
    data = audio_bakeoff.load_dataset()
    refs = {u["id"]: u["text"] for u in data["asr"]}
    ids = list(refs)
    n = len(ids)
    v1 = {name: _load_rows(V1_RUNS / f"{name}.jsonl") for name in V1_REFERENCE_RUNS}
    for name, rows in v1.items():  # stored v1 errors must equal a rescore with this code
        if problems := run_problems(rows, ids, {}, {}):
            raise SystemExit(f"{name}: {'; '.join(problems)}")
        stored, rescored = sum(r["errors"] for r in rows), score_run(rows, refs)["errors"]
        if stored != rescored:
            raise SystemExit(f"{name}: stored errors {stored}, rescored {rescored}")
    base = score_run(v1[BASELINE], refs)
    sha = dataset_sha256()
    rep: dict[str, Any] = {
        "dataset": data["name"],
        "dataset_sha256": sha,
        "utterances": n,
        "ref_words": base["ref_words"],
        "bar": {
            "baseline": BASELINE,
            "max_errors": base["errors"],
            "wer": base["wer"],
            "max_errors_quote_aware": base["errors_quote_aware"],
        },
        "seeds": list(SEEDS),
        "v1": {},
        "conditions": {},
    }
    for name, rows in v1.items():
        s = score_run(rows, refs)
        s.pop("per_utterance_errors")
        rep["v1"][name] = s
    runs: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}
    for cond in CONDITIONS:
        seeds: list[dict[str, Any]] = []
        incomplete: list[dict[str, Any]] = []
        for seed in SEEDS:
            path = RUNS / f"{cond.name}-seed{seed}.jsonl"
            if not path.exists():
                partial = path.with_name(f"{cond.name}-seed{seed}.partial.jsonl")
                problem = "interrupted" if partial.exists() else "not run"
                incomplete.append({"seed": seed, "problems": [problem]})
                continue
            rows = _load_rows(path)
            meta_path = RUNS / f"{cond.name}-seed{seed}.meta.json"
            meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
            expected = {"condition": cond.name, "seed": seed, "dataset_sha256": sha}
            if problems := run_problems(rows, ids, meta, expected):
                incomplete.append({"seed": seed, "problems": problems})
                continue
            runs[(cond.name, seed)] = {r["id"]: r for r in rows}
            s = score_run(rows, refs)
            s["seed"] = seed
            s["fallback_utterances"] = sum(_fell_back(r) for r in rows)
            for key in ("peak_process_vram_mib", "foreign_gpu_peak_mib", "load_seconds"):
                s[key] = meta.get(key)
            s["git_sha"], s["model_snapshot"] = meta.get("git_sha"), meta.get("model_snapshot")
            seeds.append(s)
        c: dict[str, Any] = {
            "model": cond.model,
            **cond.decode_options,
            "complete_seeds": [s["seed"] for s in seeds],
            "incomplete_seeds": incomplete,
            "meets_bar": len(seeds) == len(SEEDS)
            and meets_bar(seeds, utterances=n, max_errors=base["errors"]),
            "meets_bar_quote_aware": len(seeds) == len(SEEDS)
            and meets_bar(
                seeds,
                utterances=n,
                max_errors=base["errors_quote_aware"],
                errors_key="errors_quote_aware",
            ),
        }
        if seeds:
            wers = [s["wer"] for s in seeds]
            # Per-utterance errors averaged over seeds, paired with each reference run's.
            mean_rows = [
                {
                    "id": uid,
                    "errors": float(np.mean([s["per_utterance_errors"][uid] for s in seeds])),
                    "ref_words": len(_normalize(refs[uid])),
                }
                for uid in ids
            ]
            per_seed_rows = [runs[(cond.name, s["seed"])] for s in seeds]
            varying = [uid for uid in ids if len({r[uid]["hyp"] for r in per_seed_rows}) > 1]
            c |= {
                "wer_mean": float(np.mean(wers)),
                "wer_min": min(wers),
                "wer_max": max(wers),
                "loops_per_seed": [len(s["loops"]) for s in seeds],
                "looping_utterances": sorted({uid for s in seeds for uid in s["loops"]}),
                "short_appends_per_seed": [len(s["short_appends"]) for s in seeds],
                "hypotheses_varying_across_seeds": varying,
                # Seeds should only matter where a segment was sampled (temperature > 0).
                "varying_without_fallback": [
                    uid for uid in varying if not any(_fell_back(r[uid]) for r in per_seed_rows)
                ],
                "wer_vs_baseline": paired_bootstrap_wer(mean_rows, v1[BASELINE], seed=SEED),
                "wer_vs_incumbent": paired_bootstrap_wer(mean_rows, v1[INCUMBENT], seed=SEED),
                "per_seed": seeds,
            }
            for s in seeds:
                s.pop("per_utterance_errors")
        rep["conditions"][cond.name] = c
    rep["checks"] = _checks(rep, runs, {r["id"]: r for r in v1[V1_LARGE]})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    out.with_suffix(".md").write_text(render_markdown(rep, runs, v1), encoding="utf-8")
    print(out.with_suffix(".md").read_text())
    return rep


def _checks(
    rep: dict[str, Any],
    runs: dict[tuple[str, int], dict[str, dict[str, Any]]],
    v1_large: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Harness checks fixed before the runs, and what each decode option changed."""
    prod = PRODUCTION_DECODE.name
    reproduced = []
    for s in rep["conditions"].get(prod, {}).get("per_seed", []):
        rows = runs[(prod, s["seed"])]
        greedy = [uid for uid, r in rows.items() if not _fell_back(r)]
        reproduced.append(
            {
                "seed": s["seed"],
                "loops": len(s["loops"]),
                "temperature_0_utterances": len(greedy),
                "temperature_0_identical_to_v1": sum(
                    rows[uid]["hyp"] == v1_large[uid]["hyp"] for uid in greedy
                ),
            }
        )
    effects = []
    for cond in CONDITIONS:
        if cond.hallucination_silence_threshold is None:
            continue
        ref = Condition(cond.model, cond.condition_on_previous_text, None)
        for seed in SEEDS:
            if (cond.name, seed) in runs and (ref.name, seed) in runs:
                diff = _differing(runs[(cond.name, seed)], runs[(ref.name, seed)])
                effects.append(
                    {"condition": cond.name, "vs": ref.name, "seed": seed, "differ": diff}
                )
    return {
        "production_decode_reproduces_v1": reproduced,
        "production_decode_ok": len(reproduced) == len(SEEDS)
        and all(r["loops"] >= MIN_REPRODUCED_LOOPS for r in reproduced),
        "hallucination_threshold_effect": effects,
    }


def _fmt_ci(d: dict[str, float] | None) -> str:
    if not d:
        return "—"
    return f"{100 * d['diff']:+.2f} [{100 * d['ci_low']:+.2f}, {100 * d['ci_high']:+.2f}]"


def _shared_mark(per_seed: Sequence[dict[str, Any]]) -> str:
    shared = sum((s.get("foreign_gpu_peak_mib") or 0) > FOREIGN_GPU_MIB for s in per_seed)
    return f" ({shared}/{len(per_seed)}*)" if shared else ""


def _by_utterance(
    per_seed: Sequence[dict[str, Any]],
    runs: dict[tuple[str, int], dict[str, dict[str, Any]]],
    name: str,
    key: str,
) -> list[tuple[str, str, Any, str]]:
    """``(utterance, seeds, value, first seed's hypothesis)`` per utterance and value of a
    per-seed dict, so seeds that disagree on the value get rows of their own."""
    out: dict[tuple[str, str], tuple[str, str, Any, str]] = {}
    for s in per_seed:
        for uid, value in s[key].items():
            k = (uid, json.dumps(value))
            if k in out:
                _, seeds, _, hyp = out[k]
                out[k] = (uid, f"{seeds}, {s['seed']}", value, hyp)
            else:
                out[k] = (uid, str(s["seed"]), value, runs[(name, s["seed"])][uid]["hyp"])
    return list(out.values())


def _fmt_mean(values: Sequence[float | None], scale: float, digits: int) -> str:
    """Mean of ``values`` times ``scale``, or a dash when any is missing."""
    nums = [v for v in values if v is not None]
    if not values or len(nums) != len(values):
        return "—"
    return f"{scale * float(np.mean(nums)):.{digits}f}"


def _tail(text: str, words: int = 12) -> str:
    return " ".join(text.split()[-words:]).replace("|", "/")


def render_markdown(
    rep: dict[str, Any],
    runs: dict[tuple[str, int], dict[str, dict[str, Any]]],
    v1: dict[str, list[dict[str, Any]]],
) -> str:
    bar = rep["bar"]
    lines = [
        "# Whisper repetition loops on the GPU (`media-index#17`)",
        "",
        f"LibriSpeech test-clean, the {rep['utterances']} utterances of the `#3` bakeoff "
        f"({rep['ref_words']} reference words; one error = {100 / rep['ref_words']:.3f} pp WER). "
        "Every configuration runs CUDA float16 through the production "
        "`FasterWhisperAsrBackend.transcribe` (word timestamps, VAD filter), once per seed "
        f"({', '.join(map(str, rep['seeds']))}). WER uses the `#3` normalizer. A loop, on words "
        "with quote marks stripped from their ends, is a word 4-gram repeated in the hypothesis "
        "more often than in the reference (`repeat`), a hypothesis at least max(5, ⌈25%⌉ of the "
        "reference) words too long (`runaway`), or at least 3 words after the end of the "
        "reference (`appended`). Short appends are 1 or 2 such words, below the loop rule.",
        "",
        f"**Bar:** in every seed, all utterances scored, at most {bar['max_errors']} errors "
        f"(`{bar['baseline']}`, WER {100 * bar['wer']:.2f}%), no loops, and all word timestamps "
        "monotonic and in range.",
        "",
        "| Configuration | WER % mean [min, max] | ΔWER pp vs `asr-small-cpu-int8` [95% CI] | "
        "ΔWER pp vs `asr-small-cuda-float16` [95% CI] | Loops per seed | Short appends per "
        "seed | Sampled utterances per seed | Quote-aware WER % | WER % without loops | RTF | "
        "Peak VRAM MiB | Meets bar |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    done = {k: c for k, c in rep["conditions"].items() if c["complete_seeds"]}
    for name, c in sorted(done.items(), key=lambda kv: kv[1]["wer_mean"]):
        per = c["per_seed"]
        vram = max((s["peak_process_vram_mib"] or 0) for s in per) or "—"
        lines.append(
            f"| `{name}` | **{100 * c['wer_mean']:.2f}** [{100 * c['wer_min']:.2f}, "
            f"{100 * c['wer_max']:.2f}] | {_fmt_ci(c['wer_vs_baseline'])} | "
            f"{_fmt_ci(c['wer_vs_incumbent'])} | {' / '.join(map(str, c['loops_per_seed']))} | "
            f"{' / '.join(map(str, c['short_appends_per_seed']))} | "
            f"{' / '.join(str(s['fallback_utterances']) for s in per)} | "
            f"{100 * np.mean([s['wer_quote_aware'] for s in per]):.2f} | "
            f"{_fmt_mean([s['wer_without_loops'] for s in per], 100, 2)} | "
            f"{_fmt_mean([s['rtf_after_first'] for s in per], 1, 4)}{_shared_mark(per)} | {vram} | "
            f"{'yes' if c['meets_bar'] else 'no'} |"
        )
    for name, c in rep["conditions"].items():
        for bad in c["incomplete_seeds"]:
            lines.append(
                f"| `{name}` seed {bad['seed']}: incomplete ({'; '.join(bad['problems'])}) | "
                "| | | | | | | | | | no |"
            )
    lines += [
        "",
        "Means and ranges are over seeds. CIs are paired bootstraps over utterances (10,000 "
        "resamples) of per-utterance errors averaged over seeds, against one unseeded `#3` "
        "run; they are descriptive, not adjusted for eight configurations, and ignore that "
        "utterances share speakers. RTF excludes the first utterance (CUDA warm-up) and is one "
        "pass per seed, descriptive only. Sampled utterances have a kept segment decoded at "
        "temperature > 0; a sampled window whose text faster-whisper drops is not seen. "
        "(k/n*) marks how many seeds ran while another process held "
        f"over {FOREIGN_GPU_MIB} MiB of the GPU.",
        "",
        "`#3` runs rescored with the same rules (one unseeded run each):",
        "",
        "| Run | WER % | Loops | Short appends | Quote-aware WER % | WER % without loops | RTF |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in rep["v1"].items():
        lines.append(
            f"| `{name}` | {100 * s['wer']:.2f} | {len(s['loops'])} | {len(s['short_appends'])} | "
            f"{100 * s['wer_quote_aware']:.2f} | {_fmt_mean([s['wer_without_loops']], 100, 2)} | "
            f"{_fmt_mean([s['rtf_after_first']], 1, 4)} |"
        )
    checks = rep["checks"]
    passing = [k for k, c in rep["conditions"].items() if c["meets_bar"]]
    lines += ["", "## Outcome", ""]
    if len(checks["production_decode_reproduces_v1"]) < len(SEEDS):
        lines.append(
            f"The production decode (`{PRODUCTION_DECODE.name}`) is missing seeds, so the "
            "harness check could not run."
        )
    elif not checks["production_decode_ok"]:
        lines.append(
            f"The production decode (`{PRODUCTION_DECODE.name}`) did not reproduce the `#3` "
            f"loops (at least {MIN_REPRODUCED_LOOPS} per seed), so the harness is in question."
        )
    if unfinished := [k for k, c in rep["conditions"].items() if c["incomplete_seeds"]]:
        lines.append(
            f"{len(unfinished)} of {len(rep['conditions'])} configurations have incomplete "
            "seeds (listed in the table), so they cannot meet the bar."
        )
    if passing:
        by_wer = sorted(passing, key=lambda k: rep["conditions"][k]["wer_mean"])
        best = by_wer[0]
        best_errs = float(np.mean([s["errors"] for s in rep["conditions"][best]["per_seed"]]))
        gap = f"mean {best_errs:.2f} errors"
        if len(by_wer) > 1:
            next_errs = float(
                np.mean([s["errors"] for s in rep["conditions"][by_wer[1]]["per_seed"]])
            )
            gap += f" vs {next_errs:.2f} for the next passing configuration"
        lines.append(
            f"Meets the bar: {', '.join(f'`{k}`' for k in passing)}. Lowest mean WER on this "
            f"set: `{best}` ({gap})."
        )
        sampled = sorted(
            {
                uid
                for k in passing
                for seed in SEEDS
                for uid, r in runs[(k, seed)].items()
                if _fell_back(r)
            }
        )
        if sampled:
            lines.append(
                f"These configurations still re-decode {len(sampled)} utterance(s) by sampling "
                f"({', '.join(sampled)}), so no loop in {len(SEEDS)} seeds does not rule one out "
                "under other seeds."
            )
    else:
        lines.append(f"None of the {len(rep['conditions'])} configurations meets the bar.")
        # Pre-registered split verdict: a miss caused only by quote marks is named as such.
        if quote_only := [k for k, c in rep["conditions"].items() if c["meets_bar_quote_aware"]]:
            names = ", ".join(f"`{k}`" for k in quote_only)
            lines.append(
                f"With quote marks stripped from word ends, {names} would meet it (at most "
                f"{bar['max_errors_quote_aware']} errors, `{bar['baseline']}` scored the same "
                "way), so that miss comes from the `#3` normalizer, not from the transcripts."
            )
    lines += ["", "## Checks", ""]
    for r in checks["production_decode_reproduces_v1"]:
        lines.append(
            f"- `{PRODUCTION_DECODE.name}` seed {r['seed']}: {r['loops']} loops; "
            f"{r['temperature_0_identical_to_v1']} of {r['temperature_0_utterances']} "
            "utterances decoded at temperature 0 match the `#3` hypothesis exactly."
        )
    for name, c in done.items():
        lines.append(
            f"- `{name}`: {len(c['hypotheses_varying_across_seeds'])} hypotheses differ across "
            f"seeds, {len(c['varying_without_fallback'])} of them with no sampled segment; "
            "hypotheses with digits per seed: "
            f"{' / '.join(str(s['hypotheses_with_digits']) for s in c['per_seed'])}."
        )
    for e in checks["hallucination_threshold_effect"]:
        lines.append(
            f"- `{e['condition']}` vs `{e['vs']}` seed {e['seed']}: {len(e['differ'])} "
            "hypotheses differ."
        )
    lines += [
        "",
        "## Looping utterances",
        "",
        "One row per configuration, utterance and rule; the hypothesis is from the first listed "
        "seed.",
        "",
        "| Run | Seeds | Utterance | Rule | Hypothesis tail |",
        "|---|---|---|---|---|",
    ]
    for name, c in done.items():
        for uid, seeds, reasons, hyp in _by_utterance(c["per_seed"], runs, name, "loops"):
            lines.append(f"| `{name}` | {seeds} | {uid} | {', '.join(reasons)} | …{_tail(hyp)} |")
    for name, s in rep["v1"].items():
        hyps = {r["id"]: r["hyp"] for r in v1[name]}
        for uid, reasons in s["loops"].items():
            lines.append(
                f"| `{name}` (#3) | — | {uid} | {', '.join(reasons)} | …{_tail(hyps[uid])} |"
            )
    lines += [
        "",
        f"## Unflagged utterances above {100 * AUDIT_UTTERANCE_WER:.0f}% WER (possible misses)",
        "",
        "| Run | Seeds | Utterance | WER | Hypothesis |",
        "|---|---|---|---:|---|",
    ]
    for name, c in done.items():
        audit = _by_utterance(c["per_seed"], runs, name, "high_wer_unflagged")
        for uid, seeds, wer, hyp in audit:
            lines.append(f"| `{name}` | {seeds} | {uid} | {wer:.2f} | {_tail(hyp, 30)} |")
    for name, s in rep["v1"].items():
        hyps = {r["id"]: r["hyp"] for r in v1[name]}
        for uid, wer in s["high_wer_unflagged"].items():
            lines.append(f"| `{name}` (#3) | — | {uid} | {wer:.2f} | {_tail(hyps[uid], 30)} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--condition", choices=[c.name for c in CONDITIONS], required=True)
    run.add_argument("--seed", type=int, choices=SEEDS, required=True)
    sub.add_parser("run-all")
    rep = sub.add_parser("report")
    rep.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.cmd == "run":
        run_condition(condition_by_name(args.condition), args.seed)
    elif args.cmd == "run-all":
        run_all()
    else:
        report(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
