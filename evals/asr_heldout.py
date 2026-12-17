"""Held-out GPU ASR default evaluation (``media-index#35``): ``large-v3-turbo`` vs ``small``.

Pre-registered in ``evals/README.md``. Evaluates unmodified production
:meth:`media_index.audio.FasterWhisperAsrBackend.transcribe` (CUDA ``float16``,
``word_timestamps=True``, ``vad_filter=True``) on held-out public audio never used in
``#3`` or ``#17``:

- **Stratum A**: 600 LibriSpeech ``test-other`` utterances across all 33 speakers (CC BY 4.0).
- **Stratum B1**: 15 stratified-random Earnings-21 full recordings across all 9 sectors
  (CC BY-SA 4.0).
- **Stratum B2**: production 30 s overlapping windows (25 s hop) on 4 Stratum B1 calls plus 16
  deterministic synthetic silence/noise probe windows.

Steps (``gpu-eval`` venv, one GPU job at a time)::

    python -I evals/asr_heldout.py build
    HF_HUB_OFFLINE=1 python -I evals/asr_heldout.py run-all
    HF_HUB_OFFLINE=1 python -I evals/asr_heldout.py vram-check
    HF_HUB_OFFLINE=1 python -I evals/asr_heldout.py abba-rtf
    HF_HUB_OFFLINE=1 python -I evals/asr_heldout.py cpu-sanity
    python -I evals/asr_heldout.py report --out evals/results/asr_heldout_v1
"""

from __future__ import annotations

import os

for _THREAD_VAR in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "POLARS_MAX_THREADS",
    "RAYON_NUM_THREADS",
    "CT2_NUM_THREADS",
):
    os.environ.setdefault(_THREAD_VAR, "4")

import argparse  # noqa: E402
import cProfile  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import pstats  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import resource  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import wave  # noqa: E402
from bisect import bisect_left, bisect_right  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from collections.abc import Callable, Iterator, Sequence  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from itertools import combinations, pairwise  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
for _p in (str(_HERE), str(_REPO / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import audio_bakeoff  # noqa: E402
from asr_loops import (  # noqa: E402
    DecodeProbe,
    loop_reasons,
    normalize_quotes,
)
from audio_bakeoff import (  # noqa: E402
    JsonlSink,
    _normalize,
    _ProcessVramPeak,
)

from media_index.audio import (  # noqa: E402
    TARGET_SAMPLE_RATE,
    compute_deterministic_features,
    decode_audio_mono_16k,
    iter_audio_windows,
)

PUBLIC = Path.home() / ".cache" / "media-index" / "evals" / "public" / "asr-heldout-v1"
ROOT = Path(
    os.environ.get(
        "MEDIA_INDEX_ASR_HELDOUT_DATA",
        Path.home() / ".cache" / "media-index" / "evals" / "asr-heldout-v1",
    )
)
RUNS = Path(
    os.environ.get(
        "MEDIA_INDEX_ASR_HELDOUT_RUNS",
        Path.home() / ".cache" / "media-index" / "evals" / "runs" / "asr-heldout-v1",
    )
)

SEED = 20261216
SEEDS = (0, 1, 2)
MODELS = ("small", "large-v3-turbo")
STRATA = ("a", "b1", "b2")
PRODUCTION_DECODE_KWARGS = {"word_timestamps": True, "vad_filter": True}
STRATUM_A_UTTERANCES = 600
STRATUM_B1_CALLS = 15
STRATUM_B2_CALLS = 4
STRATUM_B2_SILENCE_PROBES = 16
ABBA_A_UTTERANCES = 100
ABBA_RUNS_PER_SIDE = 6
ABBA_ORDER = tuple(
    m
    for _ in range(ABBA_RUNS_PER_SIDE // 2)
    for m in ("small", "large-v3-turbo", "large-v3-turbo", "small")
)
CPU_SANITY_UTTERANCES = 15
N_BOOT = 10_000

NORMALIZER_REPO = "openai/whisper-large-v3-turbo"
NORMALIZER_FILE = "normalizer.json"
NORMALIZER_SHA256 = "bf1c507dc8724ca9cf9903640dacfb69dae2f00edee4f21ceba106a7392f26dd"

LIBRISPEECH_REPO = "openslr/librispeech_asr"
LIBRISPEECH_REVISION = "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"
LIBRISPEECH_OTHER_FILE = "all/test.other/0000.parquet"
EARNINGS21_REPO = "distil-whisper/earnings21"
EARNINGS21_REVISION = "5956ebd0b2ba89bbff20e6a001415b23b27fd4cb"
EARNINGS21_FILES = (
    "full/test-00000-of-00002-898460a55d4a6c5a.parquet",
    "full/test-00001-of-00002-86e85af4df8a40ca.parquet",
)

# Pre-registered thresholds (evals/README.md).
MIN_WER_GAIN = 0.0050
MAX_CALL_WER_REGRESSION = 0.0200
MAX_B1_TIMESTAMP_VIOLATION_RATE = 0.0001
MAX_BRACKET_STRIP_RATIO = 0.05
LOCAL_4GRAM_WINDOW = 50
LOCAL_8GRAM_WINDOW = 200
INSERTION_BURST_WORDS = 25
B1_RUNAWAY_MIN_WORDS = 20
B1_RUNAWAY_RATIO = 0.15
B1_APPENDED_WORDS = 5
B2_RUNAWAY_MIN_WORDS = 15
B2_RUNAWAY_WPM = 350.0
B2_SILENCE_HALLUCINATION_WORDS = 3
VRAM_BUDGET_LIMIT_MIB = 3584
CORESIDENT_PEAK_LIMIT_MIB = 14336
MAX_TURBO_RTF = 0.10
MAX_RTF_RATIO = 2.0
SPEED_EFFECT_REL = 0.10
AUDIT_WER = 0.20
CPU_GLOBAL_MAX_RTF = 0.75
CPU_GLOBAL_MAX_RSS_MIB = 4096

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_BRACKET_RE = re.compile(r"[<\[][^>\]]*[>\]]")
_PAREN_RE = re.compile(r"\(([^)]+?)\)")


# --------------------------------------------------------------------------- helpers & alignment


def ceil_256(mib: float) -> int:
    """Round ``mib`` up to the next 256 MiB boundary."""
    return max(256, math.ceil(mib / 256.0) * 256)


def sanitize_id(uid: str) -> str:
    """Validate dataset IDs before using them in cached filenames."""
    if not _SAFE_ID_RE.fullmatch(uid):
        raise ValueError(f"unsafe dataset identifier: {uid!r}")
    return uid


def bracket_strip_ratio(text: str) -> float:
    """Fraction of characters removed by Whisper's bracket/parenthesis regexes."""
    if not text:
        return 0.0
    stripped = _PAREN_RE.sub("", _BRACKET_RE.sub("", text))
    return max(0.0, (len(text) - len(stripped)) / len(text))


def load_whisper_normalizer(
    normalizer_json_path: Path | None = None,
) -> Callable[[str], list[str]]:
    """Load Whisper ``EnglishTextNormalizer`` with SHA-256-verified ``normalizer.json``."""
    from transformers.models.whisper.english_normalizer import (  # type: ignore[import-not-found]
        EnglishTextNormalizer,
    )

    path = normalizer_json_path or (PUBLIC / NORMALIZER_FILE)
    if not path.exists():
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

        downloaded = Path(
            hf_hub_download(
                repo_id=NORMALIZER_REPO,
                filename=NORMALIZER_FILE,
                local_files_only=os.environ.get("HF_HUB_OFFLINE") == "1",
            )
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(downloaded, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != NORMALIZER_SHA256:
        raise RuntimeError(
            f"normalizer.json SHA-256 mismatch: got {digest}, expected {NORMALIZER_SHA256}"
        )
    mapping = json.loads(path.read_text(encoding="utf-8"))
    norm = EnglishTextNormalizer(mapping)

    def _fn(text: str) -> list[str]:
        cleaned = text.replace("\u2019", "'").replace("\u2018", "'")
        return str(norm(cleaned)).split()

    return _fn


def fast_word_errors_and_trailing(
    ref: Sequence[str], hyp: Sequence[str], *, columns: list[tuple[int, int]] | None = None
) -> tuple[int, int]:
    """Exact word-level Levenshtein distance and trailing insertions via Myers bit-vector DP.

    Bit-for-bit identical to ``(audio_bakeoff.word_errors(ref, hyp),
    asr_loops.trailing_insertions(ref, hyp))`` while running in milliseconds on 10,000-word calls.
    """
    n, m = len(ref), len(hyp)
    all_mask = (1 << n) - 1
    if columns is not None:
        columns.append((all_mask, 0))
    if n == 0:
        return m, m
    if m == 0:
        return n, 0

    peq: dict[str, int] = {}
    for i, token in enumerate(ref):
        peq[token] = peq.get(token, 0) | (1 << i)

    high_bit = 1 << (n - 1)
    pv = all_mask
    mv = 0
    score = n
    last_row = [0] * (m + 1)
    last_row[0] = n

    for j, h in enumerate(hyp, 1):
        eq = peq.get(h, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = mv | (~(xh | pv) & all_mask)
        mh = pv & xh
        if ph & high_bit:
            score += 1
        elif mh & high_bit:
            score -= 1
        ph = ((ph << 1) | 1) & all_mask
        mh = (mh << 1) & all_mask
        pv = mh | (~(xv | ph) & all_mask)
        mv = ph & xv
        last_row[j] = score
        if columns is not None:
            columns.append((pv, mv))

    final = last_row[m]
    trailing = 0
    for k in range(m, -1, -1):
        if last_row[m - k] + k == final:
            trailing = k
            break
    return final, trailing


def _max_window_ngram_counts(
    words: Sequence[str], n: int, window: int
) -> tuple[dict[tuple[str, ...], int], dict[tuple[str, ...], list[int]]]:
    """Maximum count of each word ``n``-gram within any ``window``-word slice, plus positions."""
    num_grams = len(words) - n + 1
    if num_grams <= 0:
        return {}, {}
    span = max(1, window - n + 1)
    grams = [tuple(words[i : i + n]) for i in range(num_grams)]
    cur: Counter[tuple[str, ...]] = Counter()
    max_counts: dict[tuple[str, ...], int] = {}
    positions: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for i, g in enumerate(grams):
        cur[g] += 1
        positions[g].append(i)
        if i >= span:
            drop = grams[i - span]
            cur[drop] -= 1
            if cur[drop] == 0:
                del cur[drop]
        if cur[g] > max_counts.get(g, 0):
            max_counts[g] = cur[g]
    return max_counts, positions


def _local_repeat_spans(
    ref: Sequence[str], hyp: Sequence[str], n: int, window: int, minimum: int
) -> list[tuple[int, int]]:
    """Locate only the occurrences participating in an above-reference repeat."""
    ref_max, _ = _max_window_ngram_counts(ref, n, window)
    _, positions = _max_window_ngram_counts(hyp, n, window)
    spans = []
    for gram, occurrences in positions.items():
        offset = max(minimum, ref_max.get(gram, 0))
        spans.extend(
            (first, last + n)
            for first, last in zip(occurrences, occurrences[offset:], strict=False)
            if last + n - first <= window
        )
    return spans


def _merged_episode_count(spans: Sequence[tuple[int, int]]) -> int:
    count = 0
    end = 0
    for first, last in sorted(spans):
        if first >= end:
            count += 1
        end = max(end, last)
    return count


def contiguous_insertion_bursts(
    ref: Sequence[str], hyp: Sequence[str], min_words: int = INSERTION_BURST_WORDS
) -> list[dict[str, int]]:
    """Count consecutive insertions in an exact minimum-edit alignment.

    Use the longest optimal trailing insertion. Trace the remaining alignment
    backwards, preferring a match or substitution, then a deletion, then an insertion.
    """
    if not ref:
        n = len(hyp)
        return [{"hyp_start": 0, "hyp_end": n, "extra_words": n}] if n >= min_words else []

    columns: list[tuple[int, int]] = []
    score, trailing = fast_word_errors_and_trailing(ref, hyp, columns=columns)

    def distance(i: int, j: int) -> int:
        # Each bit tracks a +1 or -1 cost difference down the column.
        mask = (1 << i) - 1
        positive, negative = columns[j]
        return j + (positive & mask).bit_count() - (negative & mask).bit_count()

    runs = []
    i, j = len(ref), len(hyp) - trailing
    score -= trailing
    end = len(hyp)
    while i or j:
        if i and j and score == distance(i - 1, j - 1) + (ref[i - 1] != hyp[j - 1]):
            runs.append((j, end))
            score -= int(ref[i - 1] != hyp[j - 1])
            i -= 1
            j -= 1
            end = j
        elif i and score == distance(i - 1, j) + 1:
            runs.append((j, end))
            score -= 1
            i -= 1
            end = j
        else:
            score -= 1
            j -= 1
    runs.append((j, end))
    return [
        {"hyp_start": start, "hyp_end": end, "extra_words": end - start}
        for start, end in reversed(runs)
        if end - start >= min_words
    ]


def long_form_loop_analysis(
    ref: Sequence[str], hyp: Sequence[str], *, trailing: int | None = None
) -> dict[str, Any]:
    """Pre-registered Stratum B1 long-form loop detector (episodes + reasons)."""
    if trailing is None:
        _, trailing = fast_word_errors_and_trailing(ref, hyp)
    spans_4 = _local_repeat_spans(ref, hyp, 4, LOCAL_4GRAM_WINDOW, 2)
    spans_8 = _local_repeat_spans(ref, hyp, 8, LOCAL_8GRAM_WINDOW, 1)
    ep_4 = _merged_episode_count(spans_4)
    ep_8 = _merged_episode_count(spans_8)

    bursts = contiguous_insertion_bursts(ref, hyp, INSERTION_BURST_WORDS)
    runaway = len(hyp) - len(ref) >= max(
        B1_RUNAWAY_MIN_WORDS, math.ceil(B1_RUNAWAY_RATIO * len(ref))
    )
    appended = trailing >= B1_APPENDED_WORDS

    reasons: list[str] = []
    if ep_4:
        reasons.append("local_repeat_4gram")
    if ep_8:
        reasons.append("local_repeat_8gram")
    if bursts:
        reasons.append("insertion_burst")
    if runaway:
        reasons.append("runaway")
    if appended:
        reasons.append("appended")

    spans = spans_4 + spans_8 + [(burst["hyp_start"], burst["hyp_end"]) for burst in bursts]
    if appended:
        spans.append((len(hyp) - trailing, len(hyp)))
    total_episodes = _merged_episode_count(spans) or int(runaway)
    return {
        "reasons": reasons,
        "episodes": total_episodes,
        "repeat_4gram_episodes": ep_4,
        "repeat_8gram_episodes": ep_8,
        "insertion_bursts": len(bursts),
        "runaway": runaway,
        "appended": appended,
        "trailing_insertions": trailing,
    }


def window_loop_reasons(
    words: Sequence[str],
    *,
    duration_sec: float,
    is_silent_probe: bool,
    speech_ratio: float,
    rms_dbfs: float,
) -> dict[str, Any]:
    """Pre-registered Stratum B2 production 30 s window loop and hallucination checks."""
    reasons: list[str] = []
    c4 = Counter(tuple(words[i : i + 4]) for i in range(max(0, len(words) - 3)))
    c6 = Counter(tuple(words[i : i + 6]) for i in range(max(0, len(words) - 5)))
    if any(c >= 3 for c in c4.values()):
        reasons.append("repeat_4gram")
    if any(c >= 2 for c in c6.values()):
        reasons.append("repeat_6gram")
    wpm = (len(words) / (duration_sec / 60.0)) if duration_sec > 0 else 0.0
    if len(words) >= B2_RUNAWAY_MIN_WORDS and wpm > B2_RUNAWAY_WPM:
        reasons.append("runaway_wpm")
    silent_eligible = is_silent_probe or (speech_ratio < 0.05 and rms_dbfs <= -45.0)
    silence_hallucination = silent_eligible and len(words) >= B2_SILENCE_HALLUCINATION_WORDS
    speech_active_empty = (
        (not is_silent_probe) and speech_ratio >= 0.30 and rms_dbfs > -35.0 and len(words) == 0
    )
    return {
        "loop_reasons": reasons,
        "silent_eligible": silent_eligible,
        "silence_hallucination": silence_hallucination,
        "speech_active_empty": speech_active_empty,
    }


def check_word_timestamps(words: Sequence[Any], duration_sec: float) -> dict[str, Any]:
    """Check finite, monotonic, and in-range word timestamps; count exact violations."""
    violations = 0
    prev_start = -math.inf
    max_overshoot = 0.0
    overlaps = 0
    prev_end = -math.inf
    zero_dur = 0
    monotonic = True
    in_range = True
    finite = True
    for w in words:
        s = float(w["start_sec"] if isinstance(w, dict) else w.start_sec)
        e = float(w["end_sec"] if isinstance(w, dict) else w.end_sec)
        bad = False
        if not (math.isfinite(s) and math.isfinite(e)):
            finite = False
            in_range = False
            monotonic = False
            bad = True
        else:
            if s < prev_start:
                monotonic = False
                bad = True
            if s < prev_end - 1e-6:
                overlaps += 1
            if not (0.0 <= s <= e <= duration_sec + 0.5):
                in_range = False
                bad = True
            if e > duration_sec:
                max_overshoot = max(max_overshoot, e - duration_sec)
            if e <= s:
                zero_dur += 1
            prev_start = s
            prev_end = e
        if bad:
            violations += 1
    return {
        "timestamps_finite": finite,
        "timestamps_monotonic": monotonic,
        "timestamps_in_range": in_range,
        "timestamp_violations": violations,
        "timestamp_overlaps": overlaps,
        "zero_duration_words": zero_dur,
        "max_overshoot_sec": round(max_overshoot, 4),
    }


# --------------------------------------------------------------------------- dataset build


def _write_pcm16_wav(path: Path, samples: np.ndarray, sr: int = TARGET_SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _build_silence_probes(out_dir: Path) -> list[dict[str, Any]]:
    """16 deterministic synthetic 30 s non-speech / silence probe windows."""
    rng = np.random.default_rng(SEED)
    n = 30 * TARGET_SAMPLE_RATE
    t = np.arange(n, dtype=np.float32) / float(TARGET_SAMPLE_RATE)
    specs: list[tuple[str, np.ndarray]] = []
    for i in range(4):
        specs.append((f"silence-{i:02d}", np.zeros(n, dtype=np.float32)))
    for i, db in enumerate((-60.0, -55.0, -52.0, -48.0)):
        white = rng.standard_normal(n).astype(np.float32)
        # 1/f-ish low-pass smoothing (pink-like room floor).
        pink = np.cumsum(white)
        pink -= np.mean(pink)
        pink /= max(float(np.sqrt(np.mean(pink * pink))), 1e-9)
        amp = 10.0 ** (db / 20.0)
        specs.append((f"pink-{i:02d}", (pink * amp).astype(np.float32)))
    for i, db in enumerate((-58.0, -52.0, -48.0, -46.0)):
        amp = 10.0 ** (db / 20.0)
        hum = np.sin(2.0 * np.pi * 60.0 * t) + 0.5 * np.sin(2.0 * np.pi * 120.0 * t)
        hum /= max(float(np.sqrt(np.mean(hum * hum))), 1e-9)
        specs.append((f"hum-{i:02d}", (hum * amp).astype(np.float32)))
    for i, db in enumerate((-56.0, -50.0, -47.0, -46.0)):
        amp = 10.0 ** (db / 20.0)
        noise = rng.standard_normal(n).astype(np.float32)
        noise /= max(float(np.sqrt(np.mean(noise * noise))), 1e-9)
        specs.append((f"hiss-{i:02d}", (noise * amp).astype(np.float32)))

    items: list[dict[str, Any]] = []
    for label, wav in specs:
        uid = sanitize_id(f"probe-{label}")
        dest = out_dir / f"{uid}.wav"
        if not dest.exists():
            _write_pcm16_wav(dest, wav, TARGET_SAMPLE_RATE)
        items.append(
            {
                "id": f"probe:{uid}",
                "call_id": "probe",
                "window_index": len(items),
                "path": str(dest),
                "start_sec": 0.0,
                "end_sec": 30.0,
                "is_silent_probe": True,
            }
        )
    return items


def sample_stratum_a(rows: Sequence[dict[str, Any]], total: int, seed: int) -> list[dict[str, Any]]:
    """Pre-registered deterministic stratified sampling across all speakers in ``test.other``."""
    rng = random.Random(seed)
    by_speaker: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_speaker[int(r["speaker_id"])].append(r)
    speakers = sorted(by_speaker)
    for spk in speakers:
        by_speaker[spk].sort(key=lambda r: str(r["id"]))

    base = total // len(speakers)
    picked: list[dict[str, Any]] = []
    leftovers: dict[int, list[dict[str, Any]]] = {}
    for spk in speakers:
        pool = by_speaker[spk]
        k = min(base, len(pool))
        chosen = rng.sample(pool, k)
        chosen_ids = {c["id"] for c in chosen}
        picked.extend(chosen)
        rem = [r for r in pool if r["id"] not in chosen_ids]
        if rem:
            leftovers[spk] = rem

    need = total - len(picked)
    while need > 0 and leftovers:
        avail_spks = sorted(leftovers)
        draw_spks = avail_spks if len(avail_spks) <= need else rng.sample(avail_spks, need)
        for spk in draw_spks:
            item = rng.choice(leftovers[spk])
            picked.append(item)
            leftovers[spk] = [r for r in leftovers[spk] if r["id"] != item["id"]]
            if not leftovers[spk]:
                del leftovers[spk]
            need -= 1
            if need == 0:
                break

    rng.shuffle(picked)
    return picked


def sample_stratum_b1(
    rows: Sequence[dict[str, Any]], total: int, seed: int
) -> list[dict[str, Any]]:
    """Deterministic stratified sampling: 1 call per sector, then uniform remainder."""
    rng = random.Random(seed)
    by_sector: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_sector[str(r["sector"])].append(r)
    sectors = sorted(by_sector)
    for sec in sectors:
        by_sector[sec].sort(key=lambda r: str(r["file_id"]))

    picked: list[dict[str, Any]] = []
    picked_ids: set[str] = set()
    for sec in sectors:
        chosen = rng.choice(by_sector[sec])
        picked.append(chosen)
        picked_ids.add(str(chosen["file_id"]))

    remaining = sorted(
        (r for r in rows if str(r["file_id"]) not in picked_ids),
        key=lambda r: str(r["file_id"]),
    )
    extra = min(max(0, total - len(picked)), len(remaining))
    if extra > 0:
        picked.extend(rng.sample(remaining, extra))

    picked.sort(key=lambda r: str(r["file_id"]))
    return picked


def _guess_audio_ext(audio_obj: dict[str, Any], default: str) -> str:
    raw_path = str(audio_obj.get("path") or "")
    ext = Path(raw_path).suffix.lower()
    if ext in {".flac", ".mp3", ".ogg", ".opus", ".m4a", ".wav"}:
        return ext
    data = audio_obj.get("bytes") or b""
    if data[:4] == b"fLaC":
        return ".flac"
    if data[:4] == b"RIFF":
        return ".wav"
    if data[:3] == b"ID3" or (len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0):
        return ".mp3"
    if data[:4] == b"OggS":
        return ".ogg"
    return default


def _verify_v1_disjoint(stratum_a: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Assert zero speaker-ID and utterance-ID overlap with ``#3``/``#17`` test-clean."""
    v1_path = audio_bakeoff.ROOT / "dataset.json"
    baseline = json.loads(v1_path.read_text(encoding="utf-8"))["asr"]
    if not baseline:
        raise RuntimeError("The #3/#17 manifest has no ASR utterances")
    v1_ids = {u["id"].rsplit(":", 1)[-1] for u in baseline}
    v1_spks = {int(u["speaker"]) for u in baseline}
    a_ids = {u["id"].rsplit(":", 1)[-1] for u in stratum_a}
    a_spks = {int(u["speaker"]) for u in stratum_a}
    id_overlap = sorted(v1_ids & a_ids)
    spk_overlap = sorted(v1_spks & a_spks)
    if id_overlap or spk_overlap:
        raise RuntimeError(
            f"Leakage detected vs #3/#17: {len(id_overlap)} utterance overlaps, "
            f"{len(spk_overlap)} speaker overlaps"
        )
    return {"v1_dataset_checked": True, "speaker_overlap": 0, "utterance_overlap": 0}


def _decode_parity_check(paths: Sequence[str]) -> list[dict[str, Any]]:
    """Compare production ``decode_audio_mono_16k`` against ``librosa.load`` on a few clips."""
    import librosa  # type: ignore[import-not-found]

    from media_index.audio import _decode_audio_pyav

    checks: list[dict[str, Any]] = []
    for p in paths:
        path = Path(p)
        pyav_wav = _decode_audio_pyav(path, TARGET_SAMPLE_RATE)
        if pyav_wav is None:
            raise RuntimeError(f"PyAV failed to decode {path}; would fall back to ffmpeg")
        prod_wav, _ = decode_audio_mono_16k(path, target_rate=TARGET_SAMPLE_RATE)
        lib_wav, _ = librosa.load(str(path), sr=TARGET_SAMPLE_RATE, mono=True)
        lib_wav = lib_wav.astype(np.float32)
        n = min(prod_wav.size, lib_wav.size)
        corr = float(np.corrcoef(prod_wav[:n], lib_wav[:n])[0, 1]) if n > 10 else 1.0
        checks.append(
            {
                "file": path.name,
                "prod_samples": int(prod_wav.size),
                "librosa_samples": int(lib_wav.size),
                "sample_diff": abs(int(prod_wav.size) - int(lib_wav.size)),
                "pearson_r": round(corr, 6),
            }
        )
    return checks


def _file_sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _freeze_source(path: Path, content: bytes) -> str:
    digest = hashlib.sha256(content).hexdigest()
    if not path.exists():
        path.write_bytes(content)
    if _file_sha256(path) != digest:
        raise RuntimeError(f"Cached audio differs from the registered source: {path.name}")
    return digest


def build() -> dict[str, Any]:
    """Download raw parquet shards, verify provenance & disjointness, and build manifest."""
    import polars as pl  # type: ignore[import-not-found]
    from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

    if (ROOT / "dataset.json").exists():
        raise FileExistsError(
            "A manifest already exists. Use MEDIA_INDEX_ASR_HELDOUT_DATA for another build."
        )
    PUBLIC.mkdir(parents=True, exist_ok=True)
    ROOT.mkdir(parents=True, exist_ok=True)

    # 1. Whisper normalizer.json (verified SHA-256).
    norm_fn = load_whisper_normalizer()

    # 2. Download raw parquet shards directly (no executable dataset scripts).
    ls_pq = Path(
        hf_hub_download(
            repo_id=LIBRISPEECH_REPO,
            revision=LIBRISPEECH_REVISION,
            filename=LIBRISPEECH_OTHER_FILE,
            repo_type="dataset",
            local_dir=str(PUBLIC / "librispeech"),
        )
    )
    e21_pqs = [
        Path(
            hf_hub_download(
                repo_id=EARNINGS21_REPO,
                revision=EARNINGS21_REVISION,
                filename=fname,
                repo_type="dataset",
                local_dir=str(PUBLIC / "earnings21"),
            )
        )
        for fname in EARNINGS21_FILES
    ]

    # 3. Stratum A: 600 LibriSpeech test-other utterances across all speakers.
    ls_df = pl.read_parquet(ls_pq)
    ls_rows = list(ls_df.iter_rows(named=True))
    picked_a = sample_stratum_a(ls_rows, STRATUM_A_UTTERANCES, SEED)
    a_dir = ROOT / "librispeech-test-other"
    a_dir.mkdir(parents=True, exist_ok=True)
    stratum_a: list[dict[str, Any]] = []
    for r in picked_a:
        raw_id = sanitize_id(str(r["id"]))
        ext = _guess_audio_ext(r["audio"], ".flac")
        dest = a_dir / f"{raw_id}{ext}"
        source_digest = _freeze_source(dest, r["audio"]["bytes"])
        text = str(r["text"])
        if bracket_strip_ratio(text) >= MAX_BRACKET_STRIP_RATIO:
            raise RuntimeError(f"Stratum A {raw_id} exceeds bracket-strip sanity cap")
        if not norm_fn(text):
            raise RuntimeError(f"Stratum A {raw_id} normalized reference is empty")
        stratum_a.append(
            {
                "id": f"librispeech-other:{raw_id}",
                "path": str(dest),
                "audio_sha256": source_digest,
                "text": text,
                "speaker": int(r["speaker_id"]),
                "chapter": int(r["chapter_id"]),
            }
        )
    disjoint_info = _verify_v1_disjoint(stratum_a)

    # 4. Stratum B1: 15 stratified-random Earnings-21 full calls across all 9 sectors.
    e21_df = pl.concat([pl.read_parquet(p) for p in e21_pqs])
    e21_rows = list(e21_df.iter_rows(named=True))
    picked_b1 = sample_stratum_b1(e21_rows, STRATUM_B1_CALLS, SEED)
    b1_dir = ROOT / "earnings21"
    b1_dir.mkdir(parents=True, exist_ok=True)
    stratum_b1: list[dict[str, Any]] = []
    for r in picked_b1:
        fid = sanitize_id(str(r["file_id"]))
        ext = _guess_audio_ext(r["audio"], ".mp3")
        dest = b1_dir / f"{fid}{ext}"
        source_digest = _freeze_source(dest, r["audio"]["bytes"])
        text = str(r["transcription"])
        bstrip = bracket_strip_ratio(text)
        if bstrip >= MAX_BRACKET_STRIP_RATIO:
            raise RuntimeError(
                f"Stratum B1 {fid} bracket-strip ratio {bstrip:.3f} >= {MAX_BRACKET_STRIP_RATIO}"
            )
        norm_words = norm_fn(text)
        if not norm_words:
            raise RuntimeError(f"Stratum B1 {fid} normalized reference is empty")
        stratum_b1.append(
            {
                "id": f"earnings21:{fid}",
                "file_id": fid,
                "path": str(dest),
                "audio_sha256": source_digest,
                "text": text,
                "sector": str(r["sector"]),
                "audio_length_sec": float(r["audio_length"]),
                "source_sample_rate": int(r["sample_rate"]),
                "unique_speakers": int(r["unique_speakers"]),
                "speaker_switches": int(r["speaker_switches"]),
                "bracket_strip_ratio": round(bstrip, 5),
                "ref_words_whisper": len(norm_words),
            }
        )

    # 5. Stratum B2: first 4 Stratum B1 calls (sorted by file_id) + 16 silence probes.
    b2_calls = [c["id"] for c in sorted(stratum_b1, key=lambda x: x["file_id"])[:STRATUM_B2_CALLS]]
    b2_probes = _build_silence_probes(ROOT / "probes")

    # 6. Pre-registered ABBA slice: first 100 Stratum A (sorted by id) + shortest B2 call.
    abba_a_ids = [u["id"] for u in sorted(stratum_a, key=lambda x: x["id"])[:ABBA_A_UTTERANCES]]
    b2_by_id = {c["id"]: c for c in stratum_b1 if c["id"] in b2_calls}
    abba_b2_call = min(b2_by_id.values(), key=lambda c: (c["audio_length_sec"], c["file_id"]))["id"]

    # 7. CPU sanity slice: first 15 Stratum A (sorted by id).
    cpu_sanity_ids = abba_a_ids[:CPU_SANITY_UTTERANCES]

    # 8. Decode parity check (4 clips from Stratum A + 4 calls from Stratum B1).
    parity_a = _decode_parity_check([u["path"] for u in stratum_a[:4]])
    parity_b1 = _decode_parity_check([c["path"] for c in stratum_b1[:STRATUM_B2_CALLS]])
    b2_decoded_samples = {
        cid: parity["prod_samples"] for cid, parity in zip(b2_calls, parity_b1, strict=True)
    }
    for probe in b2_probes:
        probe["audio_sha256"] = _file_sha256(Path(probe["path"]))

    dataset = {
        "name": "asr-heldout-v1",
        "seed": SEED,
        "built_at_utc": datetime.now(UTC).isoformat(),
        "normalizer_sha256": NORMALIZER_SHA256,
        "disjoint_check": disjoint_info,
        "decode_parity": {"stratum_a": parity_a, "stratum_b1": parity_b1},
        "provenance": {
            "stratum_a": {
                "repo": LIBRISPEECH_REPO,
                "revision": LIBRISPEECH_REVISION,
                "file": LIBRISPEECH_OTHER_FILE,
                "license": "CC-BY-4.0",
                "citation": "Panayotov et al., LibriSpeech, ICASSP 2015 (OpenSLR SLR12)",
            },
            "stratum_b": {
                "repo": EARNINGS21_REPO,
                "revision": EARNINGS21_REVISION,
                "files": list(EARNINGS21_FILES),
                "license": "CC-BY-SA-4.0",
                "citation": (
                    "Del Rio et al., Earnings-21, Interspeech 2021 (revdotcom/speech-datasets)"
                ),
            },
        },
        "stratum_a": stratum_a,
        "stratum_b1": stratum_b1,
        "stratum_b2_calls": b2_calls,
        "stratum_b2_decoded_samples": b2_decoded_samples,
        "stratum_b2_probes": b2_probes,
        "abba_slice": {"stratum_a_ids": abba_a_ids, "stratum_b2_call_id": abba_b2_call},
        "cpu_sanity_ids": cpu_sanity_ids,
    }
    if problems := _dataset_problems(dataset):
        raise RuntimeError("Invalid held-out manifest: " + " | ".join(problems))
    manifest_path = ROOT / "dataset.json"
    tmp = manifest_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(dataset, indent=1), encoding="utf-8")
    os.replace(tmp, manifest_path)
    sha = dataset_sha256()
    print(
        f"Built asr-heldout-v1 (sha256={sha[:12]}): "
        f"A={len(stratum_a)} utts ({len({u['speaker'] for u in stratum_a})} spks), "
        f"B1={len(stratum_b1)} calls "
        f"({sum(c['audio_length_sec'] for c in stratum_b1) / 3600:.2f} h, "
        f"{len({c['sector'] for c in stratum_b1})} sectors), "
        f"B2={len(b2_calls)} calls + {len(b2_probes)} probes"
    )
    return dataset


def load_dataset() -> dict[str, Any]:
    return json.loads((ROOT / "dataset.json").read_text(encoding="utf-8"))


def dataset_sha256() -> str:
    return _file_sha256(ROOT / "dataset.json")


def _git_state() -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(_REPO), *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    return {"git_sha": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain"))}


def _model_snapshot(model: str) -> str:
    from faster_whisper.utils import download_model  # type: ignore[import-not-found]

    return Path(download_model(model, local_files_only=True)).name


def _decode_identity() -> dict[str, str]:
    import ctranslate2  # type: ignore[import-not-found]
    import faster_whisper  # type: ignore[import-not-found]

    from media_index import audio

    try:
        import av  # type: ignore[import-not-found]
    except ImportError:
        pyav = ""
    else:
        pyav = av.__version__
    ffmpeg = shutil.which("ffmpeg")
    pcm = f"{pyav}:{_file_sha256(Path(ffmpeg)) if ffmpeg else ''}"
    return {
        "pcm_decode_sha256": hashlib.sha256(pcm.encode("utf-8")).hexdigest(),
        "ctranslate2": ctranslate2.__version__,
        "faster_whisper": faster_whisper.__version__,
        "decode_source_sha256": _file_sha256(Path(audio.__file__)),
    }


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    os.replace(tmp, path)


# --------------------------------------------------------------------------- GPU probe & runs


class HeldoutDecodeProbe(DecodeProbe):
    """Non-mutating probe asserting unmodified production kwargs and capturing VAD info."""

    def __init__(self, model: Any) -> None:
        super().__init__(model, {})
        self.last_info: dict[str, Any] = {}

    def transcribe(self, audio: Any, **kwargs: Any) -> tuple[Iterator[Any], Any]:
        expected = PRODUCTION_DECODE_KWARGS
        if kwargs != expected:
            raise ValueError(f"unexpected production transcribe kwargs: {kwargs!r} != {expected!r}")
        observed, info = super().transcribe(audio, **kwargs)
        self.last_info = {
            "duration": round(float(getattr(info, "duration", 0.0)), 4),
            "duration_after_vad": round(float(getattr(info, "duration_after_vad", 0.0)), 4),
            "language": getattr(info, "language", None),
            "language_probability": round(float(getattr(info, "language_probability", 0.0)), 4),
        }
        return observed, info


def _load_rows(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def run_problems(
    rows: Sequence[dict[str, Any]],
    ids: Sequence[str],
    meta: dict[str, Any],
    expected: dict[str, Any],
) -> list[str]:
    """Validate that a completed run matches manifest IDs, zero errors, and metadata."""
    problems: list[str] = []
    seen = Counter(r["id"] for r in rows)
    if dupes := sorted(i for i, c in seen.items() if c > 1):
        problems.append(f"{len(dupes)} duplicate item IDs")
    if missing := sorted(set(ids) - set(seen)):
        problems.append(f"{len(missing)} items missing")
    if extra := sorted(set(seen) - set(ids)):
        problems.append(f"{len(extra)} unknown item IDs")
    if errored := [r["id"] for r in rows if r.get("error")]:
        problems.append(f"{len(errored)} items raised")
    if any(not isinstance(r.get("hyp"), str) for r in rows if not r.get("error")):
        problems.append("one or more transcripts are missing")
    if expected.get("stratum") == "b1" and not errored:
        counters = [(r.get("words"), r.get("timestamp_violations")) for r in rows]
        if not all(
            isinstance(words, int) and isinstance(violations, int) and 0 <= violations <= words
            for words, violations in counters
        ) or not sum(words for words, _ in counters):
            problems.append("full-call word timestamp counts are missing or invalid")
    for key, want in expected.items():
        if meta.get(key) != want:
            problems.append(f"metadata {key} differs")
    return problems


def _dataset_problems(data: dict[str, Any]) -> list[str]:
    counts = {
        "stratum_a": STRATUM_A_UTTERANCES,
        "stratum_b1": STRATUM_B1_CALLS,
        "stratum_b2_calls": STRATUM_B2_CALLS,
        "stratum_b2_probes": STRATUM_B2_SILENCE_PROBES,
    }
    problems = [
        f"{key}: {len(data[key])} items, expected {expected}"
        for key, expected in counts.items()
        if len(data[key]) != expected
    ]
    if data["normalizer_sha256"] != NORMALIZER_SHA256:
        problems.append("manifest normalizer SHA-256 differs from the registered digest")
    for item in data["stratum_a"] + data["stratum_b1"]:
        if bracket_strip_ratio(item["text"]) >= MAX_BRACKET_STRIP_RATIO:
            problems.append(f"{item['id']}: reference exceeds bracket-strip cap")
    try:
        _verify_v1_disjoint(data["stratum_a"])
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        problems.append(f"Prior split disjointness could not be verified ({type(exc).__name__})")
    return problems


def _b2_expected_ids(data: dict[str, Any]) -> list[str]:
    """Window IDs based on frozen sample counts from production decode."""
    calls = data["stratum_b2_calls"]
    samples = data.get("stratum_b2_decoded_samples")
    if samples is None:
        # Original v1 manifest captured the same clips in its decode-parity audit.
        by_file = {
            clip["file"]: clip["prod_samples"] for clip in data["decode_parity"]["stratum_b1"]
        }
        samples = {
            c["id"]: by_file[Path(c["path"]).name] for c in data["stratum_b1"] if c["id"] in calls
        }
    ids: list[str] = []
    window = 30 * TARGET_SAMPLE_RATE
    hop = 25 * TARGET_SAMPLE_RATE
    for cid in calls:
        size = samples[cid]
        if not isinstance(size, int) or size <= 0:
            raise ValueError(f"Invalid frozen sample count for {cid}")
        count = 1 + (max(0, size - window) + hop - 1) // hop
        ids.extend(f"{cid}#w{idx:04d}" for idx in range(count))
    ids.extend(probe["id"] for probe in data["stratum_b2_probes"])
    return ids


def _audio_integrity(data: dict[str, Any], stratum: str | None = None) -> bool:
    """Verify every bound source for the requested stratum, including the probes."""
    items = []
    if stratum in (None, "a"):
        items.extend(data["stratum_a"])
    if stratum in (None, "b1", "b2"):
        items.extend(
            c for c in data["stratum_b1"] if stratum != "b2" or c["id"] in data["stratum_b2_calls"]
        )
    if stratum in (None, "b2"):
        items.extend(data["stratum_b2_probes"])
    if not any("audio_sha256" in item for item in items):
        return False
    for item in items:
        if not item.get("audio_sha256") or _file_sha256(Path(item["path"])) != item["audio_sha256"]:
            raise ValueError("A cached audio file differs from its manifest SHA-256")
    return True


def _benchmark_dataset_sha256() -> str:
    if not _audio_integrity(load_dataset()):
        raise ValueError("Build a manifest binding the audio bytes before benchmarking")
    return dataset_sha256()


def _stratum_ids(data: dict[str, Any], stratum: str) -> list[str]:
    if stratum == "a":
        return [u["id"] for u in data["stratum_a"]]
    if stratum == "b1":
        return [c["id"] for c in data["stratum_b1"]]
    if stratum == "b2":
        return _b2_expected_ids(data)
    raise ValueError(stratum)


def run_stratum(model: str, stratum: str, seed: int) -> None:
    """Run one fresh-process ``(model, stratum, seed)`` evaluation with guarded resume."""
    import ctranslate2  # type: ignore[import-not-found]

    from media_index.audio import FasterWhisperAsrBackend

    if model not in MODELS:
        raise ValueError(f"unsupported model {model!r}")
    if stratum not in STRATA:
        raise ValueError(f"unsupported stratum {stratum!r}")

    data = load_dataset()
    sha = dataset_sha256()
    if not _audio_integrity(data, stratum):
        raise ValueError("Build a manifest containing source SHA-256 digests before inference")
    snap = _model_snapshot(model)
    name = f"{model}-stratum-{stratum}-seed{seed}"
    final = RUNS / f"{name}.jsonl"
    partial = RUNS / f"{name}.partial.jsonl"
    meta_path = RUNS / f"{name}.meta.json"
    expected_meta = {
        "model": model,
        "stratum": stratum,
        "seed": seed,
        "dataset_sha256": sha,
        "model_snapshot": snap,
        **_decode_identity(),
        "transcribe_kwargs_seen": [PRODUCTION_DECODE_KWARGS],
    }
    if final.exists():
        rows = _load_rows(final)
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        probs = run_problems(rows, _stratum_ids(data, stratum), meta, expected_meta)
        if not probs:
            print(f"[{name}] verified complete ({len(rows)} rows); skipping", flush=True)
            return
        raise RuntimeError(
            f"[{name}] cannot reuse existing run ({' | '.join(probs)}). "
            "Use MEDIA_INDEX_ASR_HELDOUT_RUNS for a separate run directory."
        )
    if partial.exists():
        saved_partial = partial.with_name(f"{partial.stem}.{time.time_ns()}.jsonl")
        partial.rename(saved_partial)
        print(f"[{name}] preserved {saved_partial.name}. Restarting the seed.", flush=True)

    ctranslate2.set_random_seed(seed)
    backend = FasterWhisperAsrBackend(model, gpu_compute_type="float16")
    peak = _ProcessVramPeak()
    t0 = time.perf_counter()
    probe = HeldoutDecodeProbe(backend._ensure_loaded("gpu"))
    load_s = time.perf_counter() - t0
    backend._models["gpu"] = probe

    sink = JsonlSink(partial)
    kwargs_seen: set[str] = set()
    t_run = time.perf_counter()

    def _record_item(
        item_id: str,
        wav: np.ndarray,
        *,
        run_features: bool,
        extra_fields: dict[str, Any] | None = None,
    ) -> None:
        dur = float(wav.size) / float(TARGET_SAMPLE_RATE)
        row: dict[str, Any] = {
            "id": item_id,
            "audio_seconds": round(dur, 4),
            **(extra_fields or {}),
        }
        if not wav.size:
            sink.write({**row, "error": "audio decoded to zero samples"})
            return
        t = time.perf_counter()
        try:
            res = backend.transcribe(wav, device="gpu")
        except Exception as exc:
            sink.write({**row, "error": repr(exc)})
            return
        dt = time.perf_counter() - t
        kwargs_seen.add(json.dumps(probe.last_kwargs, sort_keys=True))
        ts_info = check_word_timestamps(res.words, dur)
        out_row: dict[str, Any] = {
            **row,
            "seconds": round(dt, 4),
            "hyp": res.text,
            "language": res.language,
            "words": len(res.words),
            "segments": probe.segments,
            "vad_info": probe.last_info,
            **ts_info,
        }
        if run_features:
            feats = compute_deterministic_features(wav, TARGET_SAMPLE_RATE, asr_result=res)
            wpm_ok = feats.speaking_rate_wpm is None or math.isfinite(feats.speaking_rate_wpm)
            pauses_ok = all(math.isfinite(p) and p >= 0.0 for p in feats.pauses_sec)
            out_row["features_ok"] = bool(wpm_ok and pauses_ok)
            out_row["speech_ratio"] = round(feats.speech_ratio, 4)
            out_row["rms_dbfs"] = round(feats.rms_dbfs, 2)
            out_row["wpm"] = round(feats.speaking_rate_wpm, 1) if feats.speaking_rate_wpm else None
        sink.write(out_row)

    try:
        if stratum == "a":
            for idx, utt in enumerate(data["stratum_a"], 1):
                wav, _ = decode_audio_mono_16k(Path(utt["path"]), target_rate=TARGET_SAMPLE_RATE)
                _record_item(utt["id"], wav, run_features=True)
                if idx % 100 == 0 or idx == len(data["stratum_a"]):
                    print(
                        f"[{name}] {idx}/{len(data['stratum_a'])} "
                        f"({time.perf_counter() - t_run:.1f}s)",
                        flush=True,
                    )
        elif stratum == "b1":
            for idx, call in enumerate(data["stratum_b1"], 1):
                wav, _ = decode_audio_mono_16k(Path(call["path"]), target_rate=TARGET_SAMPLE_RATE)
                t_call = time.perf_counter()
                _record_item(call["id"], wav, run_features=False)
                dt_call = time.perf_counter() - t_call
                print(
                    f"[{name}] {idx}/{len(data['stratum_b1'])} {call['id']} "
                    f"({call['audio_length_sec'] / 60:.1f}m in {dt_call:.1f}s, "
                    f"RTF={dt_call / max(call['audio_length_sec'], 1.0):.4f})",
                    flush=True,
                )
        elif stratum == "b2":
            by_id = {c["id"]: c for c in data["stratum_b1"]}
            total_w = 0
            for cid in data["stratum_b2_calls"]:
                wav, sr = decode_audio_mono_16k(
                    Path(by_id[cid]["path"]), target_rate=TARGET_SAMPLE_RATE
                )
                windows = iter_audio_windows(wav, sr, window_sec=30.0, hop_sec=25.0)
                for w_idx, (s_sec, e_sec, chunk) in enumerate(windows):
                    _record_item(
                        f"{cid}#w{w_idx:04d}",
                        chunk,
                        run_features=True,
                        extra_fields={
                            "call_id": cid,
                            "window_index": w_idx,
                            "start_sec": s_sec,
                            "end_sec": e_sec,
                            "is_silent_probe": False,
                        },
                    )
                    total_w += 1
                print(f"[{name}] finished call {cid} ({total_w} windows so far)", flush=True)
            for probe_item in data["stratum_b2_probes"]:
                wav, _ = decode_audio_mono_16k(
                    Path(probe_item["path"]), target_rate=TARGET_SAMPLE_RATE
                )
                _record_item(
                    probe_item["id"],
                    wav,
                    run_features=True,
                    extra_fields={
                        "call_id": "probe",
                        "window_index": probe_item["window_index"],
                        "start_sec": 0.0,
                        "end_sec": 30.0,
                        "is_silent_probe": True,
                    },
                )
    finally:
        sink.close()

    meta = {
        **expected_meta,
        "transcribe_kwargs_seen": [json.loads(k) for k in sorted(kwargs_seen)],
        "load_seconds": round(load_s, 3),
        "wall_seconds": round(time.perf_counter() - t_run, 2),
        "peak_process_vram_mib": peak.stop(),
        "foreign_gpu_peak_mib": peak.foreign_peak_mib,
        **_git_state(),
    }
    _write_json_atomic(meta_path, meta)
    os.replace(partial, final)
    print(
        f"[{name}] done in {meta['wall_seconds']}s, peak VRAM={meta['peak_process_vram_mib']} MiB, "
        f"foreign={meta['foreign_gpu_peak_mib']} MiB",
        flush=True,
    )


def run_all() -> None:
    """Execute all ``(stratum, seed, model)`` runs in fresh subprocesses."""
    for stratum in ("a", "b2", "b1"):
        for seed in SEEDS:
            for model in MODELS:
                subprocess.run(
                    [
                        sys.executable,
                        "-I",
                        __file__,
                        "run",
                        "--model",
                        model,
                        "--stratum",
                        stratum,
                        "--seed",
                        str(seed),
                    ],
                    check=True,
                )


# --------------------------------------------------------------------------- VRAM calibration


def _query_self_vram_mib() -> int:
    pid = str(os.getpid())
    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError("nvidia-smi failed to read process VRAM")
    for line in proc.stdout.splitlines():
        p, _, mib = line.partition(", ")
        if p.strip() == pid and mib.strip().isdigit():
            return int(mib.strip())
    raise RuntimeError("No process VRAM sample while a CUDA context should be resident")


def _vram_single_worker(model: str) -> dict[str, Any]:
    """In-process VRAM delta above PyTorch's CUDA context on production A + B2 inputs."""
    import torch  # type: ignore[import-not-found]

    from media_index.audio import FasterWhisperAsrBackend

    torch.set_num_threads(4)
    data = load_dataset()
    # Initialize PyTorch CUDA context first (as production daemon does).
    _ = torch.zeros(1, device="cuda")
    torch.cuda.synchronize()
    time.sleep(0.15)
    torch_ctx_mib = _query_self_vram_mib()

    peak = _ProcessVramPeak(interval=0.05)
    backend = FasterWhisperAsrBackend(model, gpu_compute_type="float16")
    t0 = time.perf_counter()
    backend._ensure_loaded("gpu")
    load_s = time.perf_counter() - t0

    # Exercise 20 Stratum A short utterances + 20 full 30 s B2 windows.
    for utt in data["stratum_a"][:20]:
        wav, _ = decode_audio_mono_16k(Path(utt["path"]), target_rate=TARGET_SAMPLE_RATE)
        backend.transcribe(wav, device="gpu")
    by_id = {c["id"]: c for c in data["stratum_b1"]}
    cid = data["stratum_b2_calls"][0]
    wav, sr = decode_audio_mono_16k(Path(by_id[cid]["path"]), target_rate=TARGET_SAMPLE_RATE)
    for _, _, chunk in iter_audio_windows(wav, sr, window_sec=30.0, hop_sec=25.0)[:20]:
        backend.transcribe(chunk, device="gpu")

    before_unload_mib = _query_self_vram_mib()
    peak_mib = max(peak.stop(), before_unload_mib)
    delta_mib = peak_mib - torch_ctx_mib
    if delta_mib <= 0:
        raise RuntimeError("Measured Whisper peak did not exceed baseline process VRAM")
    calibrated_mib = ceil_256(delta_mib * 1.15)

    backend.unload_gpu()
    time.sleep(0.25)
    after_unload_mib = _query_self_vram_mib()

    return {
        "model": model,
        "model_snapshot": _model_snapshot(model),
        "torch_ctx_mib": torch_ctx_mib,
        "peak_process_vram_mib": peak_mib,
        "delta_above_torch_ctx_mib": delta_mib,
        "calibrated_budget_mib": calibrated_mib,
        "before_unload_vram_mib": before_unload_mib,
        "after_unload_vram_mib": after_unload_mib,
        "reclaimed_mib": max(0, before_unload_mib - after_unload_mib),
        "foreign_gpu_peak_mib": peak.foreign_peak_mib,
        "load_seconds": round(load_s, 3),
    }


def _vram_coresident_worker(model: str) -> dict[str, Any]:
    """Realistic live 3-model co-resident peak check: Qwen3-VL batch-8 + CLAP batch-8 + Whisper."""
    import torch  # type: ignore[import-not-found]
    from PIL import Image

    from media_index.audio import FasterWhisperAsrBackend
    from media_index.audio_captioners import ParaSpeechClapCaptioner
    from media_index.transformers_backend import (
        QWEN3_VL_DEFAULT_INSTRUCTION,
        TransformersLayoutBackend,
    )

    torch.set_num_threads(4)
    data = load_dataset()
    peak = _ProcessVramPeak(interval=0.05)

    embed = TransformersLayoutBackend(model_id="Qwen/Qwen3-VL-Embedding-2B")
    clap = ParaSpeechClapCaptioner()
    asr = FasterWhisperAsrBackend(model, gpu_compute_type="float16")

    # 1. Realistic Qwen3-VL batch-8 image + batch-8 text encoding.
    image_items: list[tuple[str, bytes]] = []
    for i in range(8):
        buf = io.BytesIO()
        Image.new("RGB", (640, 480), color=(i * 25 % 255, 80, 120)).save(buf, format="JPEG")
        image_items.append((f"img-{i}", buf.getvalue()))
    embed.encode_image_bytes(image_items, device="gpu")
    embed.encode_texts(
        [f"sample transcript window {i}" for i in range(8)],
        device="gpu",
        instruction=QWEN3_VL_DEFAULT_INSTRUCTION,
    )
    torch.cuda.synchronize()
    after_embed_mib = _query_self_vram_mib()

    # 2. Realistic ParaSpeechCLAP caption_batch(8 x 30 s windows).
    by_id = {c["id"]: c for c in data["stratum_b1"]}
    cid = data["stratum_b2_calls"][0]
    wav, sr = decode_audio_mono_16k(Path(by_id[cid]["path"]), target_rate=TARGET_SAMPLE_RATE)
    windows = [
        chunk for _, _, chunk in iter_audio_windows(wav, sr, window_sec=30.0, hop_sec=25.0)[:8]
    ]
    clap.caption_batch(windows, sr, device="gpu")
    torch.cuda.synchronize()
    after_clap_mib = _query_self_vram_mib()

    # 3. Whisper ASR on the 8 x 30 s windows while Qwen3-VL and CLAP stay resident.
    for chunk in windows:
        asr.transcribe(chunk, device="gpu")
    torch.cuda.synchronize()
    with_asr_mib = _query_self_vram_mib()
    peak_3model_mib = max(peak.stop(), with_asr_mib)

    # 4. Verify unload_gpu() reclaims Whisper VRAM while torch remains alive.
    asr.unload_gpu()
    time.sleep(0.25)
    after_asr_unload_mib = _query_self_vram_mib()

    clap.unload_gpu()
    embed.unload_gpu()
    torch.cuda.empty_cache()
    time.sleep(0.25)
    after_all_unload_mib = _query_self_vram_mib()

    return {
        "model": model,
        "after_qwen3_vl_mib": after_embed_mib,
        "after_clap_batch8_mib": after_clap_mib,
        "with_all_3_models_mib": with_asr_mib,
        "peak_3model_process_vram_mib": peak_3model_mib,
        "after_asr_unload_mib": after_asr_unload_mib,
        "asr_reclaimed_mib": max(0, with_asr_mib - after_asr_unload_mib),
        "asr_only_unload": True,
        "after_all_unload_mib": after_all_unload_mib,
        "foreign_gpu_peak_mib": peak.foreign_peak_mib,
    }


def run_vram_check() -> dict[str, Any]:
    """Run in-process VRAM calibration (both models) + live 3-model co-resident check."""
    sha = _benchmark_dataset_sha256()
    results: dict[str, Any] = {
        "dataset_sha256": sha,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "in_process_delta": {},
        "model_snapshots": {model: _model_snapshot(model) for model in MODELS},
        **_decode_identity(),
        **_git_state(),
    }
    for model in MODELS:
        proc = subprocess.run(
            [sys.executable, "-I", __file__, "_vram-single", "--model", model],
            capture_output=True,
            text=True,
            check=True,
        )
        results["in_process_delta"][model] = json.loads(proc.stdout.strip().splitlines()[-1])

    proc = subprocess.run(
        [sys.executable, "-I", __file__, "_vram-coresident", "--model", "large-v3-turbo"],
        capture_output=True,
        text=True,
        check=True,
    )
    results["coresident_3model"] = json.loads(proc.stdout.strip().splitlines()[-1])
    _write_json_atomic(RUNS / "vram-check.json", results)
    print(json.dumps(results, indent=2), flush=True)
    return results


# --------------------------------------------------------------------------- ABBA RTF & E2E


def _xid_count() -> int | None:
    """Count NVRM Xid kernel messages via dmesg or journalctl; return None if restricted."""
    for cmd in (["dmesg"], ["journalctl", "-k", "-b", "--no-pager"]):
        if shutil.which(cmd[0]) is None:
            continue
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=5.0)
        if proc.returncode == 0:
            return sum("NVRM: Xid" in line for line in proc.stdout.splitlines())
    return None


def _query_compute_apps() -> list[dict[str, Any]]:
    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=5.0,
    )
    if proc.returncode != 0:
        raise RuntimeError("nvidia-smi could not list GPU processes")
    apps = []
    for line in proc.stdout.splitlines():
        pid, _, rest = line.partition(",")
        command, _, mib = rest.rpartition(",")
        if not pid.strip().isdigit() or not mib.strip().isdigit():
            raise RuntimeError("GPU process telemetry contained an unreadable sample")
        # nvidia-smi on Linux can return the executable plus its command line.
        command_parts = command.strip().split(maxsplit=1)
        program = Path(command_parts[0]).name.lower() if command_parts else ""
        apps.append({"pid": int(pid), "name": program, "mib": int(mib)})
    return apps


_DISPLAY_PROGRAMS = {"xorg", "xwayland", "t3code", "chrome", "firefox", "sway", "niri"}


class _AbbaComputeMonitor:
    """Observe process identity and VRAM throughout one timed pass."""

    def __init__(self) -> None:
        self.pid = os.getpid()
        self.peak_mib = 0
        self.foreign_peak_mib = 0
        self.failed = False
        self.sample_times: list[tuple[float, float]] = []
        self.gui: dict[int, dict[str, Any]] = {}
        self.other: dict[int, dict[str, Any]] = {}
        self._done = threading.Event()
        self._sample()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def _sample(self) -> None:
        started = time.perf_counter()
        try:
            apps = _query_compute_apps()
        except (RuntimeError, OSError, subprocess.TimeoutExpired):
            self.failed = True
            return
        foreign_mib = 0
        for app in apps:
            pid, mib = app["pid"], app["mib"]
            if pid == self.pid:
                self.peak_mib = max(self.peak_mib, mib)
            elif mib > 0:
                foreign_mib += mib
                seen = self.gui if app["name"] in _DISPLAY_PROGRAMS else self.other
                if pid not in seen or mib > seen[pid]["mib"]:
                    seen[pid] = app
        self.foreign_peak_mib = max(self.foreign_peak_mib, foreign_mib)
        self.sample_times.append((started, time.perf_counter()))

    def _poll(self) -> None:
        while not self._done.wait(0.05):
            self._sample()

    def stop(self) -> None:
        self._done.set()
        self._thread.join()
        self._sample()


def _abba_poll_coverage(
    sample_times: Sequence[tuple[float, float]], start: float, end: float
) -> tuple[int, float]:
    """Measure gaps inside the timing interval, excluding the endpoint snapshots."""
    timed = [finished for started, finished in sample_times if start < started <= finished < end]
    times = [start, *timed, end]
    return len(timed), max(right - left for left, right in pairwise(times))


def _abba_worker(model: str, run_index: int) -> dict[str, Any]:
    """Single timed ABBA pass on pre-decoded held-out audio (no torch CUDA context)."""
    import ctranslate2  # type: ignore[import-not-found]

    from media_index.audio import FasterWhisperAsrBackend

    data = load_dataset()
    if not _audio_integrity(data, "a") or not _audio_integrity(data, "b2"):
        raise ValueError("The timing slice requires bound audio bytes")
    slice_cfg = data["abba_slice"]
    a_by_id = {u["id"]: u for u in data["stratum_a"]}
    b1_by_id = {c["id"]: c for c in data["stratum_b1"]}

    # Pre-decode ALL audio into float32 RAM before timing starts.
    wavs: list[np.ndarray] = []
    for uid in slice_cfg["stratum_a_ids"]:
        wav, _ = decode_audio_mono_16k(Path(a_by_id[uid]["path"]), target_rate=TARGET_SAMPLE_RATE)
        wavs.append(wav)
    b2_wav, sr = decode_audio_mono_16k(
        Path(b1_by_id[slice_cfg["stratum_b2_call_id"]]["path"]), target_rate=TARGET_SAMPLE_RATE
    )
    b2_windows = [
        chunk for _, _, chunk in iter_audio_windows(b2_wav, sr, window_sec=30.0, hop_sec=25.0)
    ]
    wavs.extend(b2_windows)
    total_audio_sec = sum(w.size for w in wavs) / float(TARGET_SAMPLE_RATE)

    ctranslate2.set_random_seed(0)
    backend = FasterWhisperAsrBackend(model, gpu_compute_type="float16")
    t_load = time.perf_counter()
    probe = HeldoutDecodeProbe(backend._ensure_loaded("gpu"))
    load_s = time.perf_counter() - t_load
    backend._models["gpu"] = probe

    # Warm up 1 short utterance + 1 full 30 s window (untimed, discarded).
    backend.transcribe(wavs[0], device="gpu")
    backend.transcribe(b2_windows[0], device="gpu")

    xid_before = _xid_count()
    loadavg_before = os.getloadavg()[0]
    monitor = _AbbaComputeMonitor()

    # Timed region: pure ASR transcription over pre-decoded float32 arrays.
    total_words = 0
    fallback_items = 0
    completed = 0
    cpu_t0 = time.process_time()
    t0 = time.perf_counter()
    try:
        for wav in wavs:
            res = backend.transcribe(wav, device="gpu")
            completed += 1
            total_words += len(res.words)
            if any(s["temperature"] > 0 for s in probe.segments):
                fallback_items += 1
        t_end = time.perf_counter()
        wall_s = t_end - t0
        cpu_s = time.process_time() - cpu_t0
    finally:
        monitor.stop()

    samples, max_gap = _abba_poll_coverage(monitor.sample_times, t0, t_end)
    xid_after = _xid_count()
    loadavg_after = os.getloadavg()[0]
    xid_delta = None if (xid_before is None or xid_after is None) else (xid_after - xid_before)
    contaminated = bool(monitor.other) or (xid_delta is not None and xid_delta > 0)

    if completed != len(wavs) or total_words <= 0:
        raise RuntimeError(
            f"ABBA sanity failed: completed={completed}/{len(wavs)}, words={total_words}"
        )

    return {
        "run_index": run_index,
        "model": model,
        "items": len(wavs),
        "audio_seconds": round(total_audio_sec, 3),
        "wall_seconds": round(wall_s, 4),
        "cpu_seconds": round(cpu_s, 4),
        "rtf": round(wall_s / total_audio_sec, 6),
        "load_seconds": round(load_s, 3),
        "total_words": total_words,
        "fallback_items": fallback_items,
        "peak_process_vram_mib": monitor.peak_mib,
        "foreign_gpu_peak_mib": monitor.foreign_peak_mib,
        "non_gui_foreign_apps": list(monitor.other.values()),
        "gui_display_apps": list(monitor.gui.values()),
        "timed_process_samples": samples,
        "largest_process_poll_gap_s": round(max_gap, 4),
        # Allow nvidia-smi query time and ordinary scheduling lag around a 50 ms poll.
        "timed_process_identities_sampled": (
            not monitor.failed and monitor.peak_mib > 0 and samples > 0 and max_gap <= 0.25
        ),
        "loadavg_before": round(loadavg_before, 2),
        "loadavg_after": round(loadavg_after, 2),
        "xid_check": "unavailable" if xid_delta is None else xid_delta,
        "contaminated": contaminated,
    }


def _gpu_activity_samples() -> list[dict[str, int]]:
    """Collect utilization concurrently with the untimed production-decode profile."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "dmon", "-s", "u", "-d", "1", "-c", "3"],
            capture_output=True,
            text=True,
            check=True,
            timeout=8.0,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return []
    samples = []
    for line in proc.stdout.splitlines():
        values = line.split()
        if len(values) >= 3 and all(value.isdigit() for value in values[:3]):
            samples.append(
                {
                    "device": int(values[0]),
                    "sm_pct": int(values[1]),
                    "memory_activity_pct": int(values[2]),
                }
            )
    return samples


def _observed_gpu_activity(samples: Sequence[dict[str, int]]) -> bool:
    return (
        len(samples) >= 2
        and len({sample["device"] for sample in samples}) == 1
        and any(sample["sm_pct"] > 0 for sample in samples)
    )


def _profile_limiter(stats: pstats.Stats, activity: list[dict[str, int]]) -> dict[str, Any] | None:
    """Identify a dominant stage only when CPU and GPU profile evidence exists."""
    if not _observed_gpu_activity(activity) or not stats.total_tt:
        return None
    names = {
        "generate_with_fallback": "CTranslate2 generation",
        "encode": "CTranslate2 encoding",
        "find_alignment": "CTranslate2 word alignment",
    }
    times: Counter[str] = Counter()
    for (filename, _, name), (_, _, exclusive, _, _) in stats.stats.items():
        if filename.endswith("/faster_whisper/transcribe.py") and name in names:
            times[names[name]] += exclusive
    if not times:
        return None
    stage, seconds = times.most_common(1)[0]
    share = seconds / stats.total_tt
    if share < 0.5:
        return None
    return {"stage": stage, "exclusive_profile_share": round(share, 3)}


def _profile_worker(model: str) -> dict[str, Any]:
    """Unreported limiter profile: 3-point VAD/timestamp ablation + cProfile hotspots."""
    import ctranslate2  # type: ignore[import-not-found]
    from faster_whisper import WhisperModel  # type: ignore[import-not-found]

    from media_index.audio import _load_cuda12_cublas

    data = load_dataset()
    b1_by_id = {c["id"]: c for c in data["stratum_b1"]}
    b2_wav, sr = decode_audio_mono_16k(
        Path(b1_by_id[data["abba_slice"]["stratum_b2_call_id"]]["path"]),
        target_rate=TARGET_SAMPLE_RATE,
    )
    windows = [
        chunk for _, _, chunk in iter_audio_windows(b2_wav, sr, window_sec=30.0, hop_sec=25.0)[:20]
    ]
    audio_sec = sum(w.size for w in windows) / float(TARGET_SAMPLE_RATE)

    ctranslate2.set_random_seed(0)
    _load_cuda12_cublas()
    wm = WhisperModel(model, device="cuda", compute_type="float16")
    # Warm up.
    list(wm.transcribe(windows[0], word_timestamps=True, vad_filter=True)[0])

    ablation: dict[str, Any] = {}
    for label, vad, ts in (
        ("vad0_ts0", False, False),
        ("vad1_ts0", True, False),
        ("vad1_ts1", True, True),
    ):
        cpu0 = time.process_time()
        t0 = time.perf_counter()
        words = 0
        for w in windows:
            segs, _ = wm.transcribe(w, word_timestamps=ts, vad_filter=vad)
            for s in segs:
                words += len((s.text or "").split())
        wall = time.perf_counter() - t0
        cpu = time.process_time() - cpu0
        ablation[label] = {
            "wall_s": round(wall, 4),
            "cpu_s": round(cpu, 4),
            "cpu_ratio": round(cpu / max(wall, 1e-6), 2),
            "rtf": round(wall / audio_sec, 6),
            "words": words,
            "words_per_sec": round(words / max(wall, 1e-6), 1),
        }

    # Profile production decode separately from the timed ABBA block.
    prof = cProfile.Profile()
    with ThreadPoolExecutor(max_workers=1) as executor:
        samples = executor.submit(_gpu_activity_samples)
        prof.enable()
        try:
            for w in windows[:10]:
                segs, _ = wm.transcribe(w, word_timestamps=True, vad_filter=True)
                for _ in segs:
                    pass
        finally:
            prof.disable()
        activity = samples.result()
    sio = io.StringIO()
    stats = pstats.Stats(prof, stream=sio).sort_stats("cumulative")
    stats.print_stats(12)
    return {
        "model": model,
        "audio_seconds": round(audio_sec, 2),
        "ablation": ablation,
        "cprofile_top12": sio.getvalue().splitlines()[:18],
        "gpu_activity_samples": activity,
        "limiter_evidence": _profile_limiter(stats, activity),
    }


def _e2e_worker(model: str) -> dict[str, Any]:
    """Warmed end-to-end production window pipeline breakdown including Qwen3-VL-Embedding-2B."""
    import torch  # type: ignore[import-not-found]

    from media_index.audio import (
        FasterWhisperAsrBackend,
        format_audio_window_document,
    )
    from media_index.audio_captioners import ParaSpeechClapCaptioner
    from media_index.transformers_backend import (
        QWEN3_VL_DEFAULT_INSTRUCTION,
        TransformersLayoutBackend,
    )

    torch.set_num_threads(4)
    data = load_dataset()
    b1_by_id = {c["id"]: c for c in data["stratum_b1"]}
    call_path = Path(b1_by_id[data["abba_slice"]["stratum_b2_call_id"]]["path"])

    embed = TransformersLayoutBackend(model_id="Qwen/Qwen3-VL-Embedding-2B")
    clap = ParaSpeechClapCaptioner()
    asr = FasterWhisperAsrBackend(model, gpu_compute_type="float16")

    # Warm every model on 2 windows before timing.
    wav_warm, sr = decode_audio_mono_16k(call_path, target_rate=TARGET_SAMPLE_RATE)
    warm_wins = iter_audio_windows(wav_warm, sr, window_sec=30.0, hop_sec=25.0)[:2]
    asr.transcribe(warm_wins[0][2], device="gpu")
    clap.caption_batch([w[2] for w in warm_wins], sr, device="gpu")
    embed.encode_texts(["warm document"], device="gpu", instruction=QWEN3_VL_DEFAULT_INSTRUCTION)
    torch.cuda.synchronize()

    # Timed warmed E2E over first 16 windows (~405 s = 6.75 min of real long-form audio).
    t0 = time.perf_counter()
    wav, sr = decode_audio_mono_16k(call_path, target_rate=TARGET_SAMPLE_RATE)
    all_wins = iter_audio_windows(wav, sr, window_sec=30.0, hop_sec=25.0)
    wins = all_wins[:16]
    t_decode = time.perf_counter() - t0
    # Scale decode proportionally to the 16-window slice.
    t_decode_scaled = t_decode * (len(wins) / max(1, len(all_wins)))

    t_asr0 = time.perf_counter()
    asr_results = [asr.transcribe(chunk, device="gpu") for _, _, chunk in wins]
    torch.cuda.synchronize()
    t_asr = time.perf_counter() - t_asr0

    t_feat0 = time.perf_counter()
    feats = [
        compute_deterministic_features(chunk, sr, asr_result=res)
        for (_, _, chunk), res in zip(wins, asr_results, strict=True)
    ]
    t_feat = time.perf_counter() - t_feat0

    t_clap0 = time.perf_counter()
    captions = clap.caption_batch([chunk for _, _, chunk in wins], sr, device="gpu")
    torch.cuda.synchronize()
    t_clap = time.perf_counter() - t_clap0

    docs = [
        format_audio_window_document(
            transcript=res.text, features=f, caption=cap, language=res.language
        )
        for res, f, cap in zip(asr_results, feats, captions, strict=True)
    ]
    t_emb0 = time.perf_counter()
    embed.encode_texts(docs, device="gpu", instruction=QWEN3_VL_DEFAULT_INSTRUCTION)
    torch.cuda.synchronize()
    t_emb = time.perf_counter() - t_emb0

    total = t_decode_scaled + t_asr + t_feat + t_clap + t_emb
    return {
        "model": model,
        "windows": len(wins),
        "audio_seconds": round(sum(chunk.size for _, _, chunk in wins) / float(sr), 2),
        "decode_s": round(t_decode_scaled, 4),
        "decode_prorated": True,
        "asr_s": round(t_asr, 4),
        "features_s": round(t_feat, 4),
        "clap_s": round(t_clap, 4),
        "qwen3_vl_embed_s": round(t_emb, 4),
        "total_s": round(total, 4),
        "asr_share_pct": round(100.0 * t_asr / max(total, 1e-6), 2),
    }


def mann_whitney_permutation_p(a: Sequence[float], b: Sequence[float]) -> float:
    """Exact two-sided label-permutation test of the rank sum for the fixed ABBA block."""
    samples = [*a, *b]
    ordered = sorted(samples)
    # Double the ranks to make tied midranks exact integers.
    ranks = [bisect_left(ordered, x) + bisect_right(ordered, x) + 1 for x in samples]
    observed = sum(ranks[: len(a)])
    rank_sums = [sum(group) for group in combinations(ranks, len(a))]
    low = sum(r <= observed for r in rank_sums)
    high = sum(r >= observed for r in rank_sums)
    return min(1.0, 2 * min(low, high) / len(rank_sums))


def _abba_rtf_summary(runs: Sequence[dict[str, Any]]) -> dict[str, float]:
    summary = {}
    for model, key in zip(MODELS, ("small", "turbo"), strict=True):
        rtfs = [run["rtf"] for run in runs if run["model"] == model]
        summary[f"{key}_median_rtf"] = float(np.median(rtfs))
        summary[f"{key}_min_rtf"] = min(rtfs)
        summary[f"{key}_max_rtf"] = max(rtfs)
    summary["rtf_ratio_turbo_over_small"] = (
        summary["turbo_median_rtf"] / summary["small_median_rtf"]
    )
    summary["mann_whitney_p"] = mann_whitney_permutation_p(
        [run["rtf"] for run in runs if run["model"] == "small"],
        [run["rtf"] for run in runs if run["model"] == "large-v3-turbo"],
    )
    return summary


def _abba_complete(runs: Sequence[dict[str, Any]]) -> bool:
    return (
        isinstance(runs, list)
        and len(runs) == len(ABBA_ORDER)
        and all(
            isinstance(run, dict)
            and run.get("run_index") == i
            and run.get("model") == model
            and isinstance(run.get("rtf"), (float, int))
            and math.isfinite(run["rtf"])
            and run["rtf"] > 0
            for i, (run, model) in enumerate(zip(runs, ABBA_ORDER, strict=True))
        )
    )


def run_abba_rtf() -> dict[str, Any]:
    """Run full 12-run ABBA RTF block, unreported limiter profile, and warmed E2E breakdown."""
    sha = _benchmark_dataset_sha256()
    runs: list[dict[str, Any]] = []
    for idx, model in enumerate(ABBA_ORDER):
        proc = subprocess.run(
            [
                sys.executable,
                "-I",
                __file__,
                "_abba-one",
                "--model",
                model,
                "--run-index",
                str(idx),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        row = json.loads(proc.stdout.strip().splitlines()[-1])
        runs.append(row)
        print(
            f"[abba {idx + 1:2d}/{len(ABBA_ORDER)}] {model}: RTF={row['rtf']:.5f} "
            f"({row['wall_seconds']:.2f}s, contaminated={row['contaminated']})",
            flush=True,
        )

    profiles: dict[str, Any] = {}
    e2e: dict[str, Any] = {}
    for model in MODELS:
        p_proc = subprocess.run(
            [sys.executable, "-I", __file__, "_profile-one", "--model", model],
            capture_output=True,
            text=True,
            check=True,
        )
        profiles[model] = json.loads(p_proc.stdout.strip().splitlines()[-1])
        e_proc = subprocess.run(
            [sys.executable, "-I", __file__, "_e2e-one", "--model", model],
            capture_output=True,
            text=True,
            check=True,
        )
        e2e[model] = json.loads(e_proc.stdout.strip().splitlines()[-1])

    payload = {
        "dataset_sha256": sha,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "order": list(ABBA_ORDER),
        "model_snapshots": {model: _model_snapshot(model) for model in MODELS},
        **_decode_identity(),
        "runs": runs,
        "any_contaminated": any(r["contaminated"] for r in runs),
        **_abba_rtf_summary(runs),
        "profiles": profiles,
        "e2e": e2e,
        **_git_state(),
    }
    _write_json_atomic(RUNS / "abba-rtf.json", payload)
    print(
        f"[abba] small median={payload['small_median_rtf']:.5f}, "
        f"turbo median={payload['turbo_median_rtf']:.5f}, "
        f"ratio={payload['rtf_ratio_turbo_over_small']:.3f}x, p={payload['mann_whitney_p']:.4f}",
        flush=True,
    )
    return payload


# --------------------------------------------------------------------------- CPU int8 sanity


def _cpu_sanity_worker(model: str) -> dict[str, Any]:
    """Un-gated 15-utterance CPU ``int8`` check (4 threads): RTF, peak RSS, load time."""
    from media_index.audio import FasterWhisperAsrBackend

    data = load_dataset()
    a_by_id = {u["id"]: u for u in data["stratum_a"]}
    wavs = [
        decode_audio_mono_16k(Path(a_by_id[uid]["path"]), target_rate=TARGET_SAMPLE_RATE)[0]
        for uid in data["cpu_sanity_ids"]
    ]
    audio_sec = sum(w.size for w in wavs) / float(TARGET_SAMPLE_RATE)
    backend = FasterWhisperAsrBackend(model, cpu_compute_type="int8")
    t0 = time.perf_counter()
    backend._ensure_loaded("cpu")
    load_s = time.perf_counter() - t0

    # 1 warm-up utterance + timed pass.
    backend.transcribe(wavs[0], device="cpu")
    t1 = time.perf_counter()
    words = 0
    for w in wavs:
        res = backend.transcribe(w, device="cpu")
        words += len(res.words)
    wall_s = time.perf_counter() - t1
    rss_mib = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    return {
        "model": model,
        "utterances": len(wavs),
        "audio_seconds": round(audio_sec, 2),
        "load_seconds": round(load_s, 3),
        "wall_seconds": round(wall_s, 3),
        "rtf": round(wall_s / audio_sec, 4),
        "peak_rss_mib": rss_mib,
        "words": words,
    }


def run_cpu_sanity() -> dict[str, Any]:
    sha = _benchmark_dataset_sha256()
    out: dict[str, Any] = {
        "dataset_sha256": sha,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "models": {},
        "model_snapshots": {model: _model_snapshot(model) for model in MODELS},
        **_decode_identity(),
        **_git_state(),
    }
    for model in MODELS:
        proc = subprocess.run(
            [sys.executable, "-I", __file__, "_cpu-sanity-one", "--model", model],
            capture_output=True,
            text=True,
            check=True,
        )
        out["models"][model] = json.loads(proc.stdout.strip().splitlines()[-1])
    _write_json_atomic(RUNS / "cpu-sanity.json", out)
    print(json.dumps(out, indent=2), flush=True)
    return out


# --------------------------------------------------------------------------- scoring & report


def paired_cluster_bootstrap_wer(
    clusters: Sequence[tuple[float, float, int]], *, seed: int = SEED, n_boot: int = N_BOOT
) -> dict[str, float]:
    """Paired cluster bootstrap on corpus ``ΔWER = WER_a - WER_b``.

    Each element of ``clusters`` is ``(errors_a, errors_b, ref_words)`` summed within one
    independent cluster (speaker on Stratum A, recording on Stratum B1).
    """
    ea = np.array([c[0] for c in clusters], dtype=np.float64)
    eb = np.array([c[1] for c in clusters], dtype=np.float64)
    nw = np.array([c[2] for c in clusters], dtype=np.float64)
    k = len(clusters)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(n_boot, k))
    denom = np.maximum(nw[idx].sum(axis=1), 1.0)
    diffs = (ea[idx].sum(axis=1) - eb[idx].sum(axis=1)) / denom
    obs = float((ea.sum() - eb.sum()) / max(nw.sum(), 1.0))
    return {
        "diff": obs,
        "ci_low": float(np.quantile(diffs, 0.025)),
        "ci_high": float(np.quantile(diffs, 0.975)),
    }


def paired_macro_bootstrap(
    diffs: Sequence[float], *, seed: int = SEED, n_boot: int = N_BOOT
) -> dict[str, float]:
    """Paired bootstrap of equal-weight macro mean difference across recordings."""
    arr = np.array(diffs, dtype=np.float64)
    k = arr.size
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(n_boot, k))
    means = arr[idx].mean(axis=1)
    return {
        "diff": float(arr.mean()),
        "ci_low": float(np.quantile(means, 0.025)),
        "ci_high": float(np.quantile(means, 0.975)),
    }


def score_stratum_a(
    rows: Sequence[dict[str, Any]],
    items: Sequence[dict[str, Any]],
    normalizer: Callable[[str], list[str]],
) -> dict[str, Any]:
    """Score one Stratum A seed run with Whisper normalizer (primary) and #3/#17 diagnostics."""
    refs = {u["id"]: u["text"] for u in items}
    errors = ref_words = s3_errors = s3_words = q_errors = q_words = 0
    loops: dict[str, list[str]] = {}
    short_appends: dict[str, str] = {}
    q_loops: dict[str, list[str]] = {}
    q_short_appends: dict[str, str] = {}
    per_item_errors: dict[str, int] = {}
    per_item_ref_words: dict[str, int] = {}
    high_wer_unflagged: dict[str, float] = {}
    non_en = 0
    fallback = 0
    digits = 0
    ts_ok = True
    ts_violations = 0
    total_words = 0
    features_ok = True

    for r in rows:
        uid = r["id"]
        ref_txt, hyp_txt = refs[uid], r["hyp"]
        ref_w, hyp_w = normalizer(ref_txt), normalizer(hyp_txt)
        e, tail = fast_word_errors_and_trailing(ref_w, hyp_w)
        per_item_errors[uid] = e
        per_item_ref_words[uid] = len(ref_w)
        errors += e
        ref_words += len(ref_w)

        r3, h3 = _normalize(ref_txt), _normalize(hyp_txt)
        e3, _ = fast_word_errors_and_trailing(r3, h3)
        s3_errors += e3
        s3_words += len(r3)

        rq, hq = normalize_quotes(ref_txt), normalize_quotes(hyp_txt)
        eq, tail_q = fast_word_errors_and_trailing(rq, hq)
        q_errors += eq
        q_words += len(rq)

        if reasons := loop_reasons(ref_w, hyp_w, trailing=tail):
            loops[uid] = reasons
        elif tail > 0:
            short_appends[uid] = " ".join(hyp_w[-tail:])
        elif len(ref_w) > 0 and e / len(ref_w) > AUDIT_WER:
            high_wer_unflagged[uid] = round(e / len(ref_w), 3)

        if reasons_q := loop_reasons(rq, hq, trailing=tail_q):
            q_loops[uid] = reasons_q
        elif tail_q > 0:
            q_short_appends[uid] = " ".join(hq[-tail_q:])

        if r.get("language") != "en":
            non_en += 1
        if any(s["temperature"] > 0 for s in r.get("segments", ())):
            fallback += 1
        if re.search(r"\d", hyp_txt):
            digits += 1
        if not (
            r.get("timestamps_finite", True)
            and r["timestamps_monotonic"]
            and r["timestamps_in_range"]
        ):
            ts_ok = False
        ts_violations += int(r.get("timestamp_violations", 0))
        total_words += int(r.get("words", 0))
        if not r.get("features_ok", True):
            features_ok = False

    clean_ids = [r["id"] for r in rows if r["id"] not in loops]
    clean_words = sum(per_item_ref_words[uid] for uid in clean_ids)
    wer_no_loops = (
        sum(per_item_errors[uid] for uid in clean_ids) / clean_words if clean_words else None
    )
    return {
        "utterances": len(rows),
        "errors": errors,
        "ref_words": ref_words,
        "wer": errors / ref_words if ref_words else None,
        "wer_v3_simple": s3_errors / s3_words if s3_words else None,
        "wer_quote_aware": q_errors / q_words if q_words else None,
        "wer_without_loops": wer_no_loops,
        "loops": loops,
        "loop_count": len(loops),
        "short_appends": short_appends,
        "short_append_count": len(short_appends),
        "quote_aware_loop_count": len(q_loops),
        "quote_aware_short_append_count": len(q_short_appends),
        "high_wer_unflagged": high_wer_unflagged,
        "non_english_count": non_en,
        "fallback_items": fallback,
        "hypotheses_with_digits": digits,
        "timestamps_ok": ts_ok,
        "timestamp_violations": ts_violations,
        "total_words": total_words,
        "features_ok": features_ok,
        "per_item_errors": per_item_errors,
        "per_item_ref_words": per_item_ref_words,
    }


def score_stratum_b1(
    rows: Sequence[dict[str, Any]],
    items: Sequence[dict[str, Any]],
    normalizer: Callable[[str], list[str]],
) -> dict[str, Any]:
    """Score one Stratum B1 long-form seed run."""
    refs = {c["id"]: c["text"] for c in items}
    errors = ref_words = 0
    per_item_errors: dict[str, int] = {}
    per_item_ref_words: dict[str, int] = {}
    per_item_wer: dict[str, float] = {}
    long_loops: dict[str, dict[str, Any]] = {}
    v17_loops: dict[str, list[str]] = {}
    short_appends: dict[str, str] = {}
    total_episodes = 0
    runaway_calls = 0
    non_en = 0
    fallback_calls = 0
    ts_violations = 0
    total_words = 0
    vad_ratios: list[float] = []

    for r in rows:
        cid = r["id"]
        ref_w, hyp_w = normalizer(refs[cid]), normalizer(r["hyp"])
        e, tail = fast_word_errors_and_trailing(ref_w, hyp_w)
        per_item_errors[cid] = e
        per_item_ref_words[cid] = len(ref_w)
        per_item_wer[cid] = e / max(1, len(ref_w))
        errors += e
        ref_words += len(ref_w)

        lf = long_form_loop_analysis(ref_w, hyp_w, trailing=tail)
        if lf["reasons"]:
            long_loops[cid] = lf
            total_episodes += lf["episodes"]
            if lf["runaway"]:
                runaway_calls += 1

        if v17 := loop_reasons(ref_w, hyp_w, trailing=tail):
            v17_loops[cid] = v17
        elif 0 < tail < B1_APPENDED_WORDS:
            short_appends[cid] = " ".join(hyp_w[-tail:])

        if r.get("language") != "en":
            non_en += 1
        if any(s["temperature"] > 0 for s in r.get("segments", ())):
            fallback_calls += 1
        ts_violations += int(r.get("timestamp_violations", 0))
        total_words += int(r.get("words", 0))
        vinfo = r.get("vad_info") or {}
        if vinfo.get("duration", 0) > 0:
            vad_ratios.append(vinfo.get("duration_after_vad", 0.0) / vinfo["duration"])

    return {
        "calls": len(rows),
        "errors": errors,
        "ref_words": ref_words,
        "wer": errors / ref_words if ref_words else None,
        "macro_wer": float(np.mean(list(per_item_wer.values()))) if per_item_wer else None,
        "long_loops": long_loops,
        "loop_call_count": len(long_loops),
        "total_loop_episodes": total_episodes,
        "runaway_calls": runaway_calls,
        "v17_loop_calls": len(v17_loops),
        "short_append_count": len(short_appends),
        "non_english_count": non_en,
        "fallback_calls": fallback_calls,
        "timestamp_violations": ts_violations,
        "total_words": total_words,
        "timestamp_violation_rate": ts_violations / max(1, total_words),
        "mean_vad_kept_ratio": round(float(np.mean(vad_ratios)), 4) if vad_ratios else None,
        "per_item_errors": per_item_errors,
        "per_item_ref_words": per_item_ref_words,
        "per_item_wer": per_item_wer,
    }


def score_stratum_b2(
    rows: Sequence[dict[str, Any]],
    normalizer: Callable[[str], list[str]],
) -> dict[str, Any]:
    """Score one Stratum B2 production 30 s overlapping-window + silence probe seed run."""
    real_rows = [r for r in rows if not r.get("is_silent_probe")]
    probe_rows = [r for r in rows if r.get("is_silent_probe")]
    loop_windows: dict[str, list[str]] = {}
    probe_hallucinations: dict[str, str] = {}
    real_silent_eligible = 0
    real_silent_hallucinations = 0
    speech_active_empty = 0
    non_en = 0
    fallback = 0
    ts_ok = True
    ts_violations = 0
    features_ok = True

    for r in rows:
        words = normalizer(r["hyp"])
        info = window_loop_reasons(
            words,
            duration_sec=float(r["audio_seconds"]),
            is_silent_probe=bool(r.get("is_silent_probe")),
            speech_ratio=float(r.get("speech_ratio", 1.0)),
            rms_dbfs=float(r.get("rms_dbfs", -20.0)),
        )
        if not r.get("is_silent_probe"):
            if info["loop_reasons"]:
                loop_windows[r["id"]] = info["loop_reasons"]
            if info["silent_eligible"]:
                real_silent_eligible += 1
                if info["silence_hallucination"]:
                    real_silent_hallucinations += 1
            if info["speech_active_empty"]:
                speech_active_empty += 1
            if r.get("language") != "en":
                non_en += 1
        elif info["silence_hallucination"]:
            probe_hallucinations[r["id"]] = " ".join(words[:12])
        if any(s["temperature"] > 0 for s in r.get("segments", ())):
            fallback += 1
        if not (
            r.get("timestamps_finite", True)
            and r["timestamps_monotonic"]
            and r["timestamps_in_range"]
        ):
            ts_ok = False
        ts_violations += int(r.get("timestamp_violations", 0))
        if not r.get("features_ok", True):
            features_ok = False

    return {
        "total_windows": len(rows),
        "real_windows": len(real_rows),
        "probe_windows": len(probe_rows),
        "loop_windows": loop_windows,
        "loop_window_count": len(loop_windows),
        "probe_hallucinations": probe_hallucinations,
        "probe_hallucination_count": len(probe_hallucinations),
        "real_silent_eligible": real_silent_eligible,
        "real_silent_hallucinations": real_silent_hallucinations,
        "speech_active_empty_count": speech_active_empty,
        "non_english_real_windows": non_en,
        "fallback_windows": fallback,
        "timestamps_ok": ts_ok,
        "timestamp_violations": ts_violations,
        "features_ok": features_ok,
    }


def _e2e_complete(e2e: dict[str, Any]) -> bool:
    total = e2e.get("total_s", 0)
    asr = e2e.get("asr_s", 0)
    return 0 < asr <= total and 0 < e2e.get("asr_share_pct", 0) <= 100


def _evaluate_gates(rep: dict[str, Any]) -> dict[str, Any]:
    """Evaluate all 5 pre-registered decision gates deterministically."""
    integrity = rep["input_integrity"]
    g1_ok = (
        rep["incomplete_runs"] == []
        and integrity["audio_bytes_bound"]
        and integrity["decode_fingerprint_present"]
        and rep["dataset"]["disjoint_check"]["v1_dataset_checked"]
        and rep["dataset"]["disjoint_check"]["speaker_overlap"] == 0
        and rep["dataset"]["disjoint_check"]["utterance_overlap"] == 0
        and rep["dataset"]["normalizer_sha256"] == NORMALIZER_SHA256
    )

    a = rep["stratum_a"]
    b1 = rep["stratum_b1"]
    b2 = rep["stratum_b2"]

    a_delta = a["delta_wer_speaker_ci"]
    b1_delta = b1["delta_wer_recording_ci"]
    a_small_mean = a["models"]["small"]["wer_mean"]
    b1_small_mean = b1["models"]["small"]["wer_mean"]
    a_turbo_seeds = [s["wer"] for s in a["models"]["large-v3-turbo"]["per_seed"]]
    b1_turbo_seeds = [s["wer"] for s in b1["models"]["large-v3-turbo"]["per_seed"]]
    max_call_reg = max(c["delta_wer"] for c in b1["per_recording"])

    g2_details = {
        "stratum_a_gain_ok": a_delta["diff"] <= -MIN_WER_GAIN,
        "stratum_a_ci_excludes_0": a_delta["ci_high"] < 0.0,
        "stratum_a_every_seed_beats_small": all(w < a_small_mean for w in a_turbo_seeds),
        "stratum_b1_gain_ok": b1_delta["diff"] <= -MIN_WER_GAIN,
        "stratum_b1_ci_excludes_0": b1_delta["ci_high"] < 0.0,
        "stratum_b1_every_seed_beats_small": all(w < b1_small_mean for w in b1_turbo_seeds),
        "stratum_b1_no_recording_regresses_gt_2pp": max_call_reg <= MAX_CALL_WER_REGRESSION,
    }
    g2_ok = all(g2_details.values())

    a_t = a["models"]["large-v3-turbo"]
    a_s = a["models"]["small"]
    b1_t = b1["models"]["large-v3-turbo"]
    b1_s = b1["models"]["small"]
    b2_t = b2["models"]["large-v3-turbo"]
    b2_s = b2["models"]["small"]
    n_a = rep["dataset"]["stratum_a_count"]
    n_b2_real = b2_t["per_seed"][0]["real_windows"] if b2_t["per_seed"] else 0

    b1_small_ep = b1_s["episodes_mean"]
    b1_turbo_ep = b1_t["episodes_mean"]
    b1_loops_ok = (
        b1_turbo_ep <= b1_small_ep
        if b1_small_ep > 0
        else all(
            s["runaway_calls"] == 0 and s["total_loop_episodes"] <= 1 for s in b1_t["per_seed"]
        )
    )
    g3_details = {
        "stratum_a_timestamps_100pct": all(s["timestamps_ok"] for s in a_t["per_seed"]),
        "stratum_b2_timestamps_100pct": all(s["timestamps_ok"] for s in b2_t["per_seed"]),
        "stratum_b1_timestamps_ok": all(
            challenger["timestamp_violation_rate"] <= incumbent["timestamp_violation_rate"]
            and challenger["timestamp_violation_rate"] < MAX_B1_TIMESTAMP_VIOLATION_RATE
            for challenger, incumbent in zip(b1_t["per_seed"], b1_s["per_seed"], strict=True)
        ),
        "stratum_a_loops_ok": (
            a_t["loops_mean"] <= max(a_s["loops_mean"], 1.0 / 3.0)
            and all(s["loop_count"] <= 0.01 * n_a for s in a_t["per_seed"])
        ),
        "stratum_a_short_appends_ok": (
            (a_t["short_appends_mean"] / max(1, n_a))
            <= max((a_s["short_appends_mean"] / max(1, n_a)) + 0.01, 0.02)
        ),
        "stratum_b1_loops_ok": b1_loops_ok,
        "stratum_b2_loops_ok": b2_t["loop_windows_mean"]
        <= max(b2_s["loop_windows_mean"], 0.005 * n_b2_real),
        "stratum_b2_silence_probes_ok": (
            b2_t["probe_hallucinations_mean"] <= max(b2_s["probe_hallucinations_mean"], 1.0)
        ),
    }
    g3_ok = all(g3_details.values())

    vram = rep.get("vram_check") or {}
    t_vram = (vram.get("in_process_delta") or {}).get("large-v3-turbo") or {}
    cores = vram.get("coresident_3model") or {}
    context_mib = t_vram.get("torch_ctx_mib", 0)
    peak_mib = t_vram.get("peak_process_vram_mib", 0)
    calibrated = t_vram.get("calibrated_budget_mib", 0)
    g4_details = {
        "runtime_and_snapshots_verified": vram.get("identity_verified") is True,
        "calibrated_budget_le_3584": (
            0 < context_mib < peak_mib
            and t_vram.get("delta_above_torch_ctx_mib") == peak_mib - context_mib
            and calibrated == ceil_256((peak_mib - context_mib) * 1.15)
            and calibrated <= VRAM_BUDGET_LIMIT_MIB
        ),
        "coresident_peak_le_14336": (
            cores.get("peak_3model_process_vram_mib") is not None
            and cores["peak_3model_process_vram_mib"] <= CORESIDENT_PEAK_LIMIT_MIB
        ),
        "unload_reclaims_vram": (
            0 < t_vram.get("after_unload_vram_mib", 0) < t_vram.get("before_unload_vram_mib", 0)
            and 0
            < cores.get("after_clap_batch8_mib", 0)
            <= cores.get("after_asr_unload_mib", 0)
            < cores.get("with_all_3_models_mib", 0)
            and cores.get("asr_only_unload") is True
        ),
    }
    g4_ok = all(g4_details.values())

    abba = rep.get("abba_rtf") or {}
    abba_runs = abba.get("runs") or []
    g5_details = {
        "runtime_and_snapshots_verified": abba.get("identity_verified") is True,
        "abba_complete": _abba_complete(abba_runs),
        "abba_uncontaminated": abba.get("any_contaminated") is False
        and all(
            run.get("contaminated") is False
            and run["other_gpu_process_count"] == 0
            and run.get("xid_check") in (0, "unavailable")
            for run in abba_runs
        ),
        "process_identities_sampled_during_all_runs": bool(abba_runs)
        and all(
            run.get("timed_process_identities_sampled") is True
            and isinstance(run.get("timed_process_samples"), int)
            and run["timed_process_samples"] > 0
            and isinstance(run.get("largest_process_poll_gap_s"), (int, float))
            and 0 < run["largest_process_poll_gap_s"] <= 0.25
            for run in abba_runs
        ),
        "turbo_median_rtf_le_0_10": (
            abba.get("turbo_median_rtf") is not None and abba["turbo_median_rtf"] <= MAX_TURBO_RTF
        ),
        "turbo_rtf_le_2x_small": (
            abba.get("rtf_ratio_turbo_over_small") is not None
            and abba["rtf_ratio_turbo_over_small"] <= MAX_RTF_RATIO
        ),
        "limiter_and_e2e_recorded": all(
            (abba.get("profiles", {}).get(model) or {}).get("limiter_evidence")
            and _observed_gpu_activity(
                (abba.get("profiles", {}).get(model) or {}).get("gpu_activity_samples", [])
            )
            and _e2e_complete(abba.get("e2e", {}).get(model) or {})
            for model in MODELS
        ),
    }
    g5_ok = all(g5_details.values())
    g5_inconclusive = not g5_ok and (
        not abba
        or all(
            g5_details[check]
            for check in (
                "abba_complete",
                "abba_uncontaminated",
                "turbo_median_rtf_le_0_10",
                "turbo_rtf_le_2x_small",
            )
        )
    )

    all_pass = g1_ok and g2_ok and g3_ok and g4_ok and g5_ok
    cpu = rep.get("cpu_sanity") or {}
    cpu_t = cpu.get("models", {}).get("large-v3-turbo") or {}
    cpu_global_ok = (
        cpu.get("identity_verified") is True
        and cpu_t.get("rtf") is not None
        and cpu_t["rtf"] <= CPU_GLOBAL_MAX_RTF
        and cpu_t.get("peak_rss_mib", 1e9) <= CPU_GLOBAL_MAX_RSS_MIB
    )
    if not all_pass:
        decision = "KEEP_SMALL"
    elif cpu_global_ok:
        decision = "SWITCH_GLOBAL_DEFAULT_TO_TURBO"
    else:
        decision = "SWITCH_GPU_DEFAULT_TO_TURBO_KEEP_CPU_SMALL"

    return {
        "gate1_completeness_integrity": {
            "pass": g1_ok,
            "inconclusive": not all(integrity.values()),
        },
        "gate2_quality_wer": {"pass": g2_ok, "details": g2_details},
        "gate3_reliability_loops_timestamps": {"pass": g3_ok, "details": g3_details},
        "gate4_vram_budget": {"pass": g4_ok, "details": g4_details},
        "gate5_throughput_abba_rtf": {
            "pass": g5_ok,
            "inconclusive": g5_inconclusive,
            "details": g5_details,
        },
        "all_gates_pass": all_pass,
        "cpu_global_default_ok": cpu_global_ok,
        "decision": decision,
    }


def _public_abba(abba: dict[str, Any]) -> dict[str, Any]:
    """Keep timing evidence while leaving process command lines and profiles in the local log."""
    if not abba:
        return {}
    runs = abba.get("runs") or []
    return {
        **abba,
        **(_abba_rtf_summary(runs) if _abba_complete(runs) else {}),
        "runs": [
            {
                **{
                    k: v
                    for k, v in run.items()
                    if k
                    not in (
                        "gui_display_apps",
                        "non_gui_foreign_apps",
                    )
                },
                "display_gpu_process_count": len(run.get("gui_display_apps") or []),
                "other_gpu_process_count": len(run.get("non_gui_foreign_apps") or []),
            }
            for run in runs
        ],
        "profiles": {
            model: {k: v for k, v in profile.items() if k != "cprofile_top12"}
            for model, profile in (abba.get("profiles") or {}).items()
        },
    }


def _fmt_ci_pp(d: dict[str, float]) -> str:
    return f"{100 * d['diff']:+.2f} [{100 * d['ci_low']:+.2f}, {100 * d['ci_high']:+.2f}]"


def _tail(text: str, words: int = 12) -> str:
    return " ".join(text.split()[-words:]).replace("|", "/")


def render_markdown(rep: dict[str, Any]) -> str:
    """Render compact dated Markdown report (zero Earnings-21 reference text excerpts)."""
    gates = rep["gates"]
    a = rep["stratum_a"]
    b1 = rep["stratum_b1"]
    b2 = rep["stratum_b2"]
    vram = rep.get("vram_check") or {}
    abba = rep.get("abba_rtf") or {}
    cpu = rep.get("cpu_sanity") or {}
    throughput = gates["gate5_throughput_abba_rtf"]
    timing_verdict = (
        "INCONCLUSIVE" if throughput["inconclusive"] else ("PASS" if throughput["pass"] else "FAIL")
    )
    timing_summary = (
        f"turbo `{abba['turbo_median_rtf']:.5f}` vs small `{abba['small_median_rtf']:.5f}` "
        f"({abba['rtf_ratio_turbo_over_small']:.2f}x, p = {abba['mann_whitney_p']:.4f})"
        if abba
        else "No timing block for this manifest"
    )

    def _pf(flag: bool) -> str:
        return "PASS" if flag else "FAIL"

    t_vram = (vram.get("in_process_delta") or {}).get("large-v3-turbo") or {}
    cores = vram.get("coresident_3model") or {}
    b1_ts_max = 100 * b1["models"]["large-v3-turbo"]["timestamp_violation_rate_max"]
    quality_foreign_vram = max(
        seed["foreign_gpu_peak_mib"] or 0
        for stratum in (a, b1, b2)
        for model in MODELS
        for seed in stratum["models"][model]["per_seed"]
    )
    integrity = gates["gate1_completeness_integrity"]
    integrity_verdict = "INCONCLUSIVE" if integrity["inconclusive"] else _pf(integrity["pass"])
    reliability = gates["gate3_reliability_loops_timestamps"]["details"]
    a_timestamps = _pf(reliability["stratum_a_timestamps_100pct"])
    b2_timestamps = _pf(reliability["stratum_b2_timestamps_100pct"])
    decision = {
        "KEEP_SMALL": "Keep `small` as the GPU ASR default.",
        "SWITCH_GLOBAL_DEFAULT_TO_TURBO": "Use `large-v3-turbo` as the ASR default.",
        "SWITCH_GPU_DEFAULT_TO_TURBO_KEEP_CPU_SMALL": (
            "Use `large-v3-turbo` for GPU ASR and `small` for CPU ASR."
        ),
    }[gates["decision"]]
    lines = [
        "# Held-out GPU ASR default evaluation (media-index #35)",
        "",
        f"**{decision}**",
        "",
        f"Generated {rep['reported_at_utc']} on the saved RTX 5090 runs.",
        "",
        f"The `{rep['dataset']['name']}` manifest has SHA-256 "
        f"`{rep['dataset']['sha256']}`. The Whisper English normalizer file has SHA-256 "
        f"`{rep['dataset']['normalizer_sha256']}`.",
        "",
        f"Peak sampled foreign GPU memory during the quality runs was "
        f"{quality_foreign_vram:,} MiB. Timing used the dedicated ABBA block.",
        "",
        "## Pre-registered gate summary",
        "",
        "| Gate | Result | Summary |",
        "|---|:---:|---|",
        f"| 1. Completeness & integrity | {integrity_verdict} "
        f"| {len(rep['incomplete_runs'])} incomplete runs and zero overlap with `#3`/`#17`. "
        + (
            "Original audio and decoder byte fingerprints are missing. |"
            if integrity["inconclusive"]
            else "Audio and decoder identities verified. |"
        ),
        f"| 2. Quality (Whisper WER) | {_pf(gates['gate2_quality_wer']['pass'])} "
        f"| A `ΔWER` {_fmt_ci_pp(a['delta_wer_speaker_ci'])} pp. "
        f"B1 `ΔWER` {_fmt_ci_pp(b1['delta_wer_recording_ci'])} pp |",
        f"| 3. Reliability, loops & timestamps "
        f"| {_pf(gates['gate3_reliability_loops_timestamps']['pass'])} "
        f"| Turbo timestamp checks A {a_timestamps}, B2 {b2_timestamps}. "
        f"B1 max violation rate {b1_ts_max:.4f}% |",
        f"| 4. VRAM budget (16 GiB slot) | {_pf(gates['gate4_vram_budget']['pass'])} "
        f"| calibrated `{t_vram.get('calibrated_budget_mib', '-')}` MiB (<= 3584). "
        f"3-model peak `{cores.get('peak_3model_process_vram_mib', '-')}` MiB (<= 14336) |",
        f"| 5. Throughput (ABBA RTF) | {timing_verdict} | {timing_summary} |",
        "",
        "## Stratum A - LibriSpeech `test-other` (600 utterances, 33 speakers, 3 seeds)",
        "",
        "| Model (CUDA fp16) | Whisper WER % mean [min, max] | `#3` WER % | Quote-aware WER % "
        "| Loops/seed | Short appends/seed | Sampled/seed | Non-EN/seed | Timestamps OK "
        "| Standalone peak VRAM MiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|",
    ]
    for m in MODELS:
        s = a["models"][m]
        per = s["per_seed"]
        lines.append(
            f"| `{m}` | **{100 * s['wer_mean']:.2f}** "
            f"[{100 * s['wer_min']:.2f}, {100 * s['wer_max']:.2f}] "
            f"| {100 * np.mean([x['wer_v3_simple'] for x in per]):.2f} "
            f"| {100 * np.mean([x['wer_quote_aware'] for x in per]):.2f} "
            f"| {' / '.join(str(x['loop_count']) for x in per)} "
            f"| {' / '.join(str(x['short_append_count']) for x in per)} "
            f"| {' / '.join(str(x['fallback_items']) for x in per)} "
            f"| {' / '.join(str(x['non_english_count']) for x in per)} "
            f"| {'yes' if all(x['timestamps_ok'] for x in per) else 'no'} "
            f"| {s['standalone_peak_vram_mib']} |"
        )
    lines += [
        "",
        "- Speaker-clustered `ΔWER` (`turbo - small`, 33 speakers) was "
        f"**{_fmt_ci_pp(a['delta_wer_speaker_ci'])} pp**. Utterance-level (secondary) "
        f"{_fmt_ci_pp(a['delta_wer_utterance_ci'])} pp.",
        "",
        "## Stratum B1 - Earnings-21 long-form (15 full calls, 9 sectors, 3 seeds)",
        "",
        "| Model (CUDA fp16) | Corpus WER % mean [min, max] | Macro WER % | Loop episodes/seed "
        "| Loop calls/seed | Runaway/seed | `#17` loop calls/seed | Short appends/seed "
        "| TS viol. rate | VAD kept | Standalone peak VRAM MiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in MODELS:
        s = b1["models"][m]
        per = s["per_seed"]
        lines.append(
            f"| `{m}` | **{100 * s['wer_mean']:.2f}** "
            f"[{100 * s['wer_min']:.2f}, {100 * s['wer_max']:.2f}] "
            f"| {100 * s['macro_wer_mean']:.2f} "
            f"| {' / '.join(str(x['total_loop_episodes']) for x in per)} "
            f"| {' / '.join(str(x['loop_call_count']) for x in per)} "
            f"| {' / '.join(str(x['runaway_calls']) for x in per)} "
            f"| {' / '.join(str(x['v17_loop_calls']) for x in per)} "
            f"| {' / '.join(str(x['short_append_count']) for x in per)} "
            f"| {100 * s['timestamp_violation_rate_max']:.4f}% "
            f"| {100 * np.mean([x['mean_vad_kept_ratio'] or 0.0 for x in per]):.1f}% "
            f"| {s['standalone_peak_vram_mib']} |"
        )
    lines += [
        "",
        "- Recording-level corpus-weighted `ΔWER` (`turbo - small`) was "
        f"**{_fmt_ci_pp(b1['delta_wer_recording_ci'])} pp**. Equal-weight macro "
        f"change was {_fmt_ci_pp(b1['delta_wer_macro_ci'])} pp. Calls with lower turbo WER "
        f"**{sum(c['delta_wer'] < 0 for c in b1['per_recording'])}/{len(b1['per_recording'])}**.",
        "",
        "| Call ID | Sector | Duration (min) | Ref words | `small` WER % "
        "| `turbo` WER % | `ΔWER` pp |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for c in b1["per_recording"]:
        lines.append(
            f"| `{c['id']}` | {c['sector']} | {c['audio_length_sec'] / 60:.1f} | {c['ref_words']} "
            f"| {100 * c['small_wer']:.2f} | {100 * c['turbo_wer']:.2f} "
            f"| {100 * c['delta_wer']:+.2f} |"
        )

    if not reliability["stratum_b1_timestamps_ok"]:
        lines.append("")
        for sm, turbo in zip(
            b1["models"]["small"]["per_seed"],
            b1["models"]["large-v3-turbo"]["per_seed"],
            strict=True,
        ):
            if (
                turbo["timestamp_violation_rate"] > sm["timestamp_violation_rate"]
                or turbo["timestamp_violation_rate"] >= MAX_B1_TIMESTAMP_VIOLATION_RATE
            ):
                lines.append(
                    f"- B1 seed {turbo['seed']} failed the timestamp check. "
                    f"Small had {sm['timestamp_violations']}/{sm['total_words']} violations "
                    f"and turbo had {turbo['timestamp_violations']}/{turbo['total_words']}.",
                )

    lines += [
        "",
        "## Stratum B2 - Production 30 s overlapping windows + 16 silence probes (3 seeds)",
        "",
        "| Model (CUDA fp16) | Real windows | Loop windows/seed "
        "| Silence-probe hallucinations/seed | Real silent hall./elig. "
        "| Speech-active empty/seed | Non-EN/seed | Timestamps OK | Standalone peak VRAM MiB |",
        "|---|---:|---:|---:|---:|---:|---:|:---:|---:|",
    ]
    for m in MODELS:
        s = b2["models"][m]
        per = s["per_seed"]
        lines.append(
            f"| `{m}` | {per[0]['real_windows']} "
            f"| {' / '.join(str(x['loop_window_count']) for x in per)} "
            f"| {' / '.join(str(x['probe_hallucination_count']) for x in per)} "
            f"| {per[0]['real_silent_hallucinations']}/{per[0]['real_silent_eligible']} "
            f"| {' / '.join(str(x['speech_active_empty_count']) for x in per)} "
            f"| {' / '.join(str(x['non_english_real_windows']) for x in per)} "
            f"| {'yes' if all(x['timestamps_ok'] for x in per) else 'no'} "
            f"| {s['standalone_peak_vram_mib']} |"
        )

    lines += ["", "## VRAM budget calibration & co-resident check", ""]
    if vram:
        lines += [
            "| Model | PyTorch CUDA ctx MiB | Peak w/ torch ctx MiB | In-process delta MiB "
            "| Calibrated budget (+15%, ceil 256) MiB | Post-unload MiB | VRAM drop MiB |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for m in MODELS:
            d = (vram.get("in_process_delta") or {}).get(m, {})
            lines.append(
                f"| `{m}` | {d.get('torch_ctx_mib', '-')} "
                f"| {d.get('peak_process_vram_mib', '-')} "
                f"| {d.get('delta_above_torch_ctx_mib', '-')} "
                f"| **{d.get('calibrated_budget_mib', '-')}** "
                f"| {d.get('after_unload_vram_mib', '-')} | {d.get('reclaimed_mib', '-')} |"
            )
        if cores:
            unload = (
                "ASR unload"
                if cores.get("asr_only_unload")
                else ("ASR unload and PyTorch cache flush")
            )
            lines += [
                "",
                "- **Realistic 3-model co-resident peak** (`Qwen3-VL-2B` batch-8 + "
                "`ParaSpeechCLAP` `caption_batch(8)` + `large-v3-turbo` 30 s windows): "
                f"**{cores.get('peak_3model_process_vram_mib')} MiB** "
                f"(after Qwen3-VL: {cores.get('after_qwen3_vl_mib')} MiB, "
                f"+CLAP: {cores.get('after_clap_batch8_mib')} MiB, "
                f"+turbo: {cores.get('with_all_3_models_mib')} MiB, "
                f"after {unload}: "
                f"{cores.get('after_asr_unload_mib')} MiB).",
            ]

    lines += ["", "## ABBA RTF throughput, limiter profile & warmed E2E share", ""]
    if abba:
        speed_note = "no timing difference established"
        rel_diff = abs(abba["turbo_median_rtf"] - abba["small_median_rtf"]) / max(
            abba["small_median_rtf"], 1e-9
        )
        if abba["mann_whitney_p"] < 0.05 and rel_diff >= SPEED_EFFECT_REL:
            speed_note = (
                "faster" if abba["turbo_median_rtf"] < abba["small_median_rtf"] else "slower"
            )
        elif abba["mann_whitney_p"] < 0.05:
            speed_note = "statistically different but below 10% smallest worthwhile effect"
        if not all(
            throughput["details"][check]
            for check in (
                "abba_complete",
                "abba_uncontaminated",
                "process_identities_sampled_during_all_runs",
            )
        ):
            speed_note = "timing difference unverified"
        lines += [
            f"- **ABBA verdict ({ABBA_RUNS_PER_SIDE} runs/side, "
            "exact permutation Mann-Whitney U):** "
            f"**{speed_note.capitalize()}** for `large-v3-turbo` vs `small` "
            f"(turbo median **{abba['turbo_median_rtf']:.5f}** "
            f"[range {abba['turbo_min_rtf']:.5f}-{abba['turbo_max_rtf']:.5f}] "
            f"vs small median **{abba['small_median_rtf']:.5f}** "
            f"[range {abba['small_min_rtf']:.5f}-{abba['small_max_rtf']:.5f}], "
            f"ratio `{abba['rtf_ratio_turbo_over_small']:.3f}x`, "
            f"two-sided `p = {abba['mann_whitney_p']:.4f}`, "
            f"contamination flagged: `{'yes' if abba['any_contaminated'] else 'no'}`).",
        ]
        for m in MODELS:
            e = (abba.get("e2e") or {}).get(m)
            if _e2e_complete(e or {}):
                lines.append(
                    f"- **Warmed E2E (`{m}`, {e['windows']} windows / {e['audio_seconds']} s):** "
                    f"total `{e['total_s']} s` "
                    f"(estimated decode `{e['decode_s']} s`, ASR `{e['asr_s']} s` "
                    f"[**{e['asr_share_pct']}%**], features `{e['features_s']} s`, "
                    f"ParaSpeechCLAP `{e['clap_s']} s`, Qwen3-VL-2B `{e['qwen3_vl_embed_s']} s`)."
                )
        for m in MODELS:
            p = (abba.get("profiles") or {}).get(m)
            if p:
                ab = p["ablation"]
                if limiter := p.get("limiter_evidence"):
                    share = limiter["exclusive_profile_share"]
                    lines.append(
                        f"- Profiled limiter for `{m}` was {limiter['stage']} "
                        f"at {share:.1%} of exclusive profile time."
                    )
                lines.append(
                    f"- **Unreported stage ablation (`{m}`, {p['audio_seconds']} s):** "
                    f"raw `{ab['vad0_ts0']['rtf']:.5f}` "
                    f"(CPU/wall `{ab['vad0_ts0']['cpu_ratio']}x`) -> "
                    f"+VAD `{ab['vad1_ts0']['rtf']:.5f}` -> "
                    f"+word_timestamps `{ab['vad1_ts1']['rtf']:.5f}` "
                    f"(`{ab['vad1_ts1']['words_per_sec']} words/s`)."
                )
        runs = abba["runs"]
        display_count = sum(r["display_gpu_process_count"] > 0 for r in runs)
        coverage = (
            "Process identity was sampled throughout the timed runs."
            if throughput["details"]["process_identities_sampled_during_all_runs"]
            else "Complete mid-run process identity coverage is missing."
        )
        foreign_peak = max((r["foreign_gpu_peak_mib"] for r in runs), default=0)
        xid_vals = sorted({str(r["xid_check"]) for r in runs})
        lines += [
            f"- Display GPU compute was observed in {display_count}/{len(runs)} runs. "
            f"Peak sampled foreign memory was {foreign_peak} MiB. {coverage} "
            f"Xid change: `{', '.join(xid_vals)}`.",
        ]
        if throughput["details"]["limiter_and_e2e_recorded"]:
            lines.append(
                "- GPU activity was sampled during the separate profile. "
                "The limiter labels identify the measured dominant software stages."
            )
        else:
            lines.append(
                "- The ablation measures VAD and word-timestamp effects. The saved profile "
                "lacks the GPU activity samples needed to resolve the GPU-side limiter."
            )

    if cpu and cpu.get("models"):
        lines += [
            "",
            "## CPU `int8` sanity check (un-gated, 15 Stratum A utterances, 4 threads)",
            "",
        ]
        lines += [
            "| Model (CPU int8) | Load s | Wall s | Audio s | RTF | Peak RSS MiB |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for m in MODELS:
            c = cpu["models"][m]
            lines.append(
                f"| `{m}` | {c['load_seconds']} | {c['wall_seconds']} | {c['audio_seconds']} "
                f"| {c['rtf']:.4f} | {c['peak_rss_mib']} |"
            )

    lines += [
        "",
        "## Provenance, licensing & known limitations",
        "",
        "- LibriSpeech `test-other` is from Panayotov et al. (ICASSP 2015), "
        "CC BY 4.0. [OpenSLR SLR12](https://www.openslr.org/12)",
        "- Earnings-21 is from Del Rio et al. (Interspeech 2021), CC BY-SA 4.0, "
        "from the [Distil-Whisper Parquet mirror](https://huggingface.co/datasets/"
        "distil-whisper/earnings21). The report contains aggregate call and window metrics. "
        "[Rev.ai dataset](https://github.com/revdotcom/speech-datasets/tree/main/earnings21)",
        "- **Model weights:** `Systran/faster-whisper-small` and "
        "`mobiuslabsgmbh/faster-whisper-large-v3-turbo` (MIT, CTranslate2 conversion of "
        "`openai/whisper-large-v3-turbo`), plus `openai/whisper-large-v3-turbo` "
        "`normalizer.json` (MIT).",
        "- Both datasets were held out from `#3` and `#17` configuration selection. "
        "Whisper pretraining overlap is unknown. B1 stresses full-recording multi-window "
        "decoding. B2 measures the overlapping 30 s windows used by `media-index` in production.",
    ]
    return "\n".join(lines) + "\n"


def _read_benchmark(name: str, sha: str) -> dict[str, Any]:
    try:
        result = json.loads((RUNS / name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(result, dict) or result.get("dataset_sha256") != sha:
        return {}
    return result


def _report_incomplete(
    out: Path, issues: list[dict[str, Any]], *, sha: str | None = None
) -> dict[str, Any]:
    timestamp = datetime.now(UTC).isoformat()
    result: dict[str, Any] = {
        "reported_at_utc": timestamp,
        "incomplete_runs": issues,
        "gates": {"all_gates_pass": False, "decision": "KEEP_SMALL"},
    }
    lines = [
        "# Held-out GPU ASR default evaluation (media-index #35)",
        "",
        f"Generated {timestamp}. The comparison is incomplete. Keep the `small` default.",
        "",
    ]
    lines.extend(f"- `{issue['run']}` — {' | '.join(issue['problems'])}" for issue in issues)
    if sha is not None:
        vram = _read_benchmark("vram-check.json", sha)
        cores = vram.get("coresident_3model")
        peak = cores.get("peak_3model_process_vram_mib") if isinstance(cores, dict) else None
        if isinstance(peak, int) and peak > 0:
            result["observed_coresident_peak_mib"] = peak
            lines += [
                "",
                f"The saved co-resident run for this manifest peaked at {peak:,} MiB. "
                f"The registered cap is {CORESIDENT_PEAK_LIMIT_MIB:,} MiB.",
            ]
        abba = _read_benchmark("abba-rtf.json", sha)
        if _abba_complete(abba.get("runs")):
            rtf = _abba_rtf_summary(abba["runs"])
            result["observed_abba_rtf"] = rtf
            lines += [
                "",
                f"The saved ABBA medians were {rtf['small_median_rtf']:.5f} for small and "
                f"{rtf['turbo_median_rtf']:.5f} for turbo. The timing gate is unverified.",
            ]
    _write_json_atomic(out.with_suffix(".json"), result)
    out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return result


def report(
    out: Path,
    *,
    normalizer: Callable[[str], list[str]] | None = None,
) -> dict[str, Any]:
    """Score artifacts, replacing an obsolete verdict if an input is unusable."""
    try:
        return _report(out, normalizer=normalizer)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        try:
            sha = dataset_sha256()
        except OSError:
            sha = None
        return _report_incomplete(
            out,
            [{"run": "evidence", "problems": ["measurement data could not be validated"]}],
            sha=sha,
        )


def _report(
    out: Path,
    *,
    normalizer: Callable[[str], list[str]] | None = None,
) -> dict[str, Any]:
    """Validate all completed runs, compute metrics & paired CIs, evaluate gates, write report."""
    try:
        data = load_dataset()
        sha = dataset_sha256()
        norm = normalizer or load_whisper_normalizer()
        stratum_ids = {s: _stratum_ids(data, s) for s in STRATA}
        problems = _dataset_problems(data)
        audio_bytes_bound = _audio_integrity(data)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        return _report_incomplete(
            out, [{"run": "manifest", "problems": ["manifest or cached input validation failed"]}]
        )
    if problems:
        return _report_incomplete(out, [{"run": "manifest", "problems": problems}], sha=sha)

    incomplete: list[dict[str, Any]] = []
    loaded: dict[tuple[str, str, int], tuple[list[dict[str, Any]], dict[str, Any]]] = {}

    for stratum in STRATA:
        for model in MODELS:
            for seed in SEEDS:
                name = f"{model}-stratum-{stratum}-seed{seed}"
                path = RUNS / f"{name}.jsonl"
                meta_path = RUNS / f"{name}.meta.json"
                if not path.exists():
                    partial = RUNS / f"{name}.partial.jsonl"
                    incomplete.append(
                        {
                            "run": name,
                            "problems": ["partial output only" if partial.exists() else "not run"],
                        }
                    )
                    continue
                try:
                    rows = _load_rows(path)
                    meta = (
                        json.loads(meta_path.read_text(encoding="utf-8"))
                        if meta_path.exists()
                        else {}
                    )
                    expected = {
                        "model": model,
                        "stratum": stratum,
                        "seed": seed,
                        "dataset_sha256": sha,
                        "transcribe_kwargs_seen": [PRODUCTION_DECODE_KWARGS],
                    }
                    probs = run_problems(rows, stratum_ids[stratum], meta, expected)
                except (OSError, ValueError, KeyError, TypeError, AttributeError):
                    probs = ["run or metadata could not be read"]
                if probs:
                    incomplete.append({"run": name, "problems": probs})
                    continue
                loaded[(model, stratum, seed)] = (rows, meta)

    if incomplete:
        return _report_incomplete(out, incomplete, sha=sha)

    metas = [meta for _, meta in loaded.values()]
    for field in ("ctranslate2", "faster_whisper"):
        signatures = {json.dumps(meta.get(field), sort_keys=True) for meta in metas}
        if len(signatures) != 1 or "null" in signatures:
            incomplete.append({"run": "all strata", "problems": [f"mixed or missing {field}"]})
    decode_fingerprints = {
        (meta.get("decode_source_sha256"), meta.get("pcm_decode_sha256")) for meta in metas
    }
    if len(decode_fingerprints) != 1 or (
        decode_fingerprints == {(None, None)}
        and (
            len({meta.get("git_sha") for meta in metas}) != 1
            or any(meta.get("git_dirty") is not False for meta in metas)
        )
    ):
        incomplete.append({"run": "all strata", "problems": ["mixed production decode sources"]})
    decode_source, pcm_decode = next(iter(decode_fingerprints))
    snapshots = {}
    for model in MODELS:
        snapshots_for_model = {
            meta.get("model_snapshot")
            for (run_model, _, _), (_, meta) in loaded.items()
            if run_model == model
        }
        if len(snapshots_for_model) != 1 or not all(snapshots_for_model):
            incomplete.append({"run": model, "problems": ["mixed or missing model snapshots"]})
        else:
            snapshots[model] = snapshots_for_model.pop()
    if incomplete:
        return _report_incomplete(out, incomplete, sha=sha)

    # Score Stratum A.
    a_models: dict[str, Any] = {}
    a_per_item_mean: dict[str, dict[str, float]] = {}
    a_ref_words: dict[str, int] = {}
    for model in MODELS:
        seeds_out = []
        for seed in SEEDS:
            rows, meta = loaded[(model, "a", seed)]
            s = score_stratum_a(rows, data["stratum_a"], norm)
            s["seed"] = seed
            s["peak_process_vram_mib"] = meta.get("peak_process_vram_mib")
            s["foreign_gpu_peak_mib"] = meta.get("foreign_gpu_peak_mib")
            s["model_snapshot"] = meta.get("model_snapshot")
            seeds_out.append(s)
        a_per_item_mean[model] = {
            u["id"]: float(np.mean([s["per_item_errors"][u["id"]] for s in seeds_out]))
            for u in data["stratum_a"]
        }
        a_ref_words = dict(seeds_out[0]["per_item_ref_words"])
        per_seed_maps = [{r["id"]: r for r in loaded[(model, "a", seed)][0]} for seed in SEEDS]
        varying = [
            u["id"]
            for u in data["stratum_a"]
            if len({m[u["id"]]["hyp"] for m in per_seed_maps}) > 1
        ]
        varying_no_fb = [
            uid
            for uid in varying
            if not any(
                any(seg["temperature"] > 0 for seg in m[uid].get("segments", ()))
                for m in per_seed_maps
            )
        ]
        wers = [s["wer"] for s in seeds_out]
        a_models[model] = {
            "wer_mean": float(np.mean(wers)),
            "wer_min": float(min(wers)),
            "wer_max": float(max(wers)),
            "loops_mean": float(np.mean([s["loop_count"] for s in seeds_out])),
            "short_appends_mean": float(np.mean([s["short_append_count"] for s in seeds_out])),
            "hypotheses_varying_across_seeds": len(varying),
            "varying_without_fallback": varying_no_fb,
            "standalone_peak_vram_mib": max(s["peak_process_vram_mib"] or 0 for s in seeds_out),
            "per_seed": [
                {k: v for k, v in s.items() if k not in ("per_item_errors", "per_item_ref_words")}
                for s in seeds_out
            ],
        }

    # Speaker-clustered and utterance-level paired bootstraps on Stratum A.
    by_spk: dict[int, list[str]] = defaultdict(list)
    for u in data["stratum_a"]:
        by_spk[int(u["speaker"])].append(u["id"])
    spk_clusters = [
        (
            sum(a_per_item_mean["large-v3-turbo"][uid] for uid in uids),
            sum(a_per_item_mean["small"][uid] for uid in uids),
            sum(a_ref_words[uid] for uid in uids),
        )
        for _, uids in sorted(by_spk.items())
    ]
    utt_clusters = [
        (
            a_per_item_mean["large-v3-turbo"][u["id"]],
            a_per_item_mean["small"][u["id"]],
            a_ref_words[u["id"]],
        )
        for u in data["stratum_a"]
    ]

    # Score Stratum B1.
    b1_models: dict[str, Any] = {}
    b1_per_item_mean: dict[str, dict[str, float]] = {}
    b1_ref_words: dict[str, int] = {}
    for model in MODELS:
        seeds_out = []
        for seed in SEEDS:
            rows, meta = loaded[(model, "b1", seed)]
            s = score_stratum_b1(rows, data["stratum_b1"], norm)
            s["seed"] = seed
            s["peak_process_vram_mib"] = meta.get("peak_process_vram_mib")
            s["foreign_gpu_peak_mib"] = meta.get("foreign_gpu_peak_mib")
            s["model_snapshot"] = meta.get("model_snapshot")
            seeds_out.append(s)
        b1_per_item_mean[model] = {
            c["id"]: float(np.mean([s["per_item_errors"][c["id"]] for s in seeds_out]))
            for c in data["stratum_b1"]
        }
        b1_ref_words = dict(seeds_out[0]["per_item_ref_words"])
        b1_maps = [{r["id"]: r for r in loaded[(model, "b1", seed)][0]} for seed in SEEDS]
        b1_varying = [
            c["id"] for c in data["stratum_b1"] if len({m[c["id"]]["hyp"] for m in b1_maps}) > 1
        ]
        b1_varying_no_fb = [
            cid
            for cid in b1_varying
            if not any(
                any(seg["temperature"] > 0 for seg in m[cid].get("segments", ())) for m in b1_maps
            )
        ]
        wers = [s["wer"] for s in seeds_out]
        b1_models[model] = {
            "wer_mean": float(np.mean(wers)),
            "wer_min": float(min(wers)),
            "wer_max": float(max(wers)),
            "macro_wer_mean": float(np.mean([s["macro_wer"] for s in seeds_out])),
            "episodes_mean": float(np.mean([s["total_loop_episodes"] for s in seeds_out])),
            "timestamp_violation_rate_max": max(s["timestamp_violation_rate"] for s in seeds_out),
            "hypotheses_varying_across_seeds": len(b1_varying),
            "varying_without_fallback": b1_varying_no_fb,
            "standalone_peak_vram_mib": max(s["peak_process_vram_mib"] or 0 for s in seeds_out),
            "per_seed": [
                {
                    k: v
                    for k, v in s.items()
                    if k not in ("per_item_errors", "per_item_ref_words", "per_item_wer")
                }
                for s in seeds_out
            ],
        }

    rec_clusters = [
        (
            b1_per_item_mean["large-v3-turbo"][c["id"]],
            b1_per_item_mean["small"][c["id"]],
            b1_ref_words[c["id"]],
        )
        for c in data["stratum_b1"]
    ]
    per_recording = []
    macro_diffs = []
    for c in data["stratum_b1"]:
        cid = c["id"]
        nw = max(1, b1_ref_words[cid])
        s_wer = b1_per_item_mean["small"][cid] / nw
        t_wer = b1_per_item_mean["large-v3-turbo"][cid] / nw
        diff = t_wer - s_wer
        macro_diffs.append(diff)
        per_recording.append(
            {
                "id": cid,
                "sector": c["sector"],
                "audio_length_sec": c["audio_length_sec"],
                "ref_words": nw,
                "small_wer": s_wer,
                "turbo_wer": t_wer,
                "delta_wer": diff,
            }
        )

    # Score Stratum B2.
    b2_models: dict[str, Any] = {}
    for model in MODELS:
        seeds_out = []
        for seed in SEEDS:
            rows, meta = loaded[(model, "b2", seed)]
            s = score_stratum_b2(rows, norm)
            s["seed"] = seed
            s["peak_process_vram_mib"] = meta.get("peak_process_vram_mib")
            s["foreign_gpu_peak_mib"] = meta.get("foreign_gpu_peak_mib")
            seeds_out.append(s)
        b2_models[model] = {
            "loop_windows_mean": float(np.mean([s["loop_window_count"] for s in seeds_out])),
            "probe_hallucinations_mean": float(
                np.mean([s["probe_hallucination_count"] for s in seeds_out])
            ),
            "standalone_peak_vram_mib": max(s["peak_process_vram_mib"] or 0 for s in seeds_out),
            "per_seed": seeds_out,
        }

    def _opt_json(filename: str) -> dict[str, Any]:
        result = _read_benchmark(filename, sha)
        if not result:
            return {}
        expected_identity = {
            "model_snapshots": snapshots,
            "decode_source_sha256": decode_source,
            "pcm_decode_sha256": pcm_decode,
            "faster_whisper": metas[0]["faster_whisper"],
            "ctranslate2": metas[0]["ctranslate2"],
        }
        if any(
            result.get(field) is not None and result[field] != expected
            for field, expected in expected_identity.items()
        ):
            print(f"Ignoring {filename}: evaluation identity differs", file=sys.stderr)
            return {}
        if filename == "vram-check.json":
            for model, measurement in result.get("in_process_delta", {}).items():
                if measurement.get("model_snapshot") != snapshots.get(model):
                    print(f"Ignoring {filename}: model snapshot differs", file=sys.stderr)
                    return {}
        result["identity_verified"] = bool(decode_source and pcm_decode) and all(
            result.get(field) == expected for field, expected in expected_identity.items()
        )
        if (
            filename == "vram-check.json"
            and (cores := result.get("coresident_3model"))
            and not cores.get("asr_only_unload")
            and "asr_reclaimed_mib" in cores
        ):
            cores["combined_unload_and_cache_flush_drop_mib"] = cores.pop("asr_reclaimed_mib")
        return result

    rep: dict[str, Any] = {
        "reported_at_utc": datetime.now(UTC).isoformat(),
        "dataset": {
            "name": data["name"],
            "sha256": sha,
            "normalizer_sha256": data["normalizer_sha256"],
            "disjoint_check": data["disjoint_check"],
            "decode_parity": data.get("decode_parity"),
            "provenance": data.get("provenance"),
            "stratum_a_count": len(data["stratum_a"]),
            "stratum_b1_count": len(data["stratum_b1"]),
            "stratum_b2_calls": data["stratum_b2_calls"],
            "stratum_b2_probes": len(data["stratum_b2_probes"]),
        },
        "incomplete_runs": incomplete,
        "input_integrity": {
            "audio_bytes_bound": audio_bytes_bound,
            "decode_fingerprint_present": bool(decode_source and pcm_decode),
        },
        "stratum_run_identity": {
            "model_snapshots": snapshots,
            "decode_source_sha256": decode_source,
            "pcm_decode_sha256": pcm_decode,
            "faster_whisper": metas[0]["faster_whisper"],
            "ctranslate2": metas[0]["ctranslate2"],
            "transcribe_kwargs": metas[0]["transcribe_kwargs_seen"],
            "git_commits": sorted({meta["git_sha"] for meta in metas}),
        },
        "stratum_a": {
            "models": a_models,
            "delta_wer_speaker_ci": paired_cluster_bootstrap_wer(spk_clusters, seed=SEED),
            "delta_wer_utterance_ci": paired_cluster_bootstrap_wer(utt_clusters, seed=SEED),
        },
        "stratum_b1": {
            "models": b1_models,
            "delta_wer_recording_ci": paired_cluster_bootstrap_wer(rec_clusters, seed=SEED),
            "delta_wer_macro_ci": paired_macro_bootstrap(macro_diffs, seed=SEED),
            "per_recording": per_recording,
        },
        "stratum_b2": {"models": b2_models},
        "vram_check": _opt_json("vram-check.json"),
        "abba_rtf": _public_abba(_opt_json("abba-rtf.json")),
        "cpu_sanity": _opt_json("cpu-sanity.json"),
    }
    rep["gates"] = _evaluate_gates(rep)

    out.parent.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(out.with_suffix(".json"), rep)
    md = render_markdown(rep)
    out.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)
    return rep


# --------------------------------------------------------------------------- CLI


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Held-out GPU ASR default evaluation (#35)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    run_p = sub.add_parser("run")
    run_p.add_argument("--model", choices=MODELS, required=True)
    run_p.add_argument("--stratum", choices=STRATA, required=True)
    run_p.add_argument("--seed", type=int, required=True)
    sub.add_parser("run-all")
    sub.add_parser("vram-check")
    sub.add_parser("abba-rtf")
    sub.add_parser("cpu-sanity")
    rep_p = sub.add_parser("report")
    rep_p.add_argument("--out", type=Path, required=True)

    # Internal fresh-subprocess workers.
    vs_p = sub.add_parser("_vram-single")
    vs_p.add_argument("--model", choices=MODELS, required=True)
    vc_p = sub.add_parser("_vram-coresident")
    vc_p.add_argument("--model", choices=MODELS, required=True)
    ab_p = sub.add_parser("_abba-one")
    ab_p.add_argument("--model", choices=MODELS, required=True)
    ab_p.add_argument("--run-index", type=int, required=True)
    pr_p = sub.add_parser("_profile-one")
    pr_p.add_argument("--model", choices=MODELS, required=True)
    e2_p = sub.add_parser("_e2e-one")
    e2_p.add_argument("--model", choices=MODELS, required=True)
    cp_p = sub.add_parser("_cpu-sanity-one")
    cp_p.add_argument("--model", choices=MODELS, required=True)

    args = parser.parse_args(argv)
    if args.cmd == "build":
        build()
    elif args.cmd == "run":
        run_stratum(args.model, args.stratum, args.seed)
    elif args.cmd == "run-all":
        run_all()
    elif args.cmd == "vram-check":
        run_vram_check()
    elif args.cmd == "abba-rtf":
        run_abba_rtf()
    elif args.cmd == "cpu-sanity":
        run_cpu_sanity()
    elif args.cmd == "report":
        return int(bool(report(args.out)["incomplete_runs"]))
    elif args.cmd == "_vram-single":
        print(json.dumps(_vram_single_worker(args.model)))
    elif args.cmd == "_vram-coresident":
        print(json.dumps(_vram_coresident_worker(args.model)))
    elif args.cmd == "_abba-one":
        print(json.dumps(_abba_worker(args.model, args.run_index)))
    elif args.cmd == "_profile-one":
        print(json.dumps(_profile_worker(args.model)))
    elif args.cmd == "_e2e-one":
        print(json.dumps(_e2e_worker(args.model)))
    elif args.cmd == "_cpu-sanity-one":
        print(json.dumps(_cpu_sanity_worker(args.model)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
