"""Live GPU audio bakeoff for ``media-index#3``: captioners, native audio retrieval and ASR.

Public stand-ins for the personal labelled recordings (protocol pre-registered in
``evals/README.md``):

- **Attributes**: CREMA-D (6 emotions; sex from ``VideoDemographics.csv``) and RAVDESS speech
  (8 emotions; sex from actor-id parity), balanced by emotion and sex. Free-text captions are
  scored with :mod:`audio_lexicon`.
- **Sounds**: Clotho evaluation clips, text -> audio retrieval with one held-out reference
  caption per clip as the query. Each captioner's text (inside the production window document)
  is embedded with OmniEVIE-4B; Ovis-Omni-Embedding-3B embeds the raw audio natively.
- **ASR**: LibriSpeech test-clean WER, real-time factor and word-timestamp sanity for
  ``faster-whisper``.

Steps (one GPU job at a time; outputs are appended per clip, so reruns resume)::

    python evals/audio_bakeoff.py build
    python evals/audio_bakeoff.py caption --model moss-4b        # gpu-eval venv
    <vllm venv>/python evals/audio_captioner_vllm.py ...           # Qwen3-Omni captioner
    python evals/audio_bakeoff.py asr --model large-v3 --device cuda
    python evals/audio_bakeoff.py retrieval
    python evals/audio_bakeoff.py report --out evals/results/audio_bakeoff_v1
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
import tarfile
import time
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
for _p in (str(_HERE), str(_REPO), str(_REPO / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audio_lexicon import (  # noqa: E402
    ACCENT_WORDS,
    AGE_WORDS,
    DATASET_EMOTIONS,
    first_emotion,
    first_gender,
    mentions,
)

from media_index.protocol import DeviceUsed  # noqa: E402

PUBLIC = Path.home() / ".cache" / "media-index" / "evals" / "public"
ROOT = Path.home() / ".cache" / "media-index" / "evals" / "audio-bakeoff-v1"
RUNS = Path.home() / ".cache" / "media-index" / "evals" / "runs" / "audio-bakeoff-v1"
# Retained for evals/audio_sound_pass.py's historical upstream parity diagnostic; MossCaptioner
# uses the vendored media_index.vendor.moss_audio implementation instead.
MOSS_SRC = Path.home() / ".cache" / "media-index" / "src" / "MOSS-Audio"
MOSS_LOADER_VERSION = "vendored-moss-sinusoids-v1"
_MOSS_CAPTIONERS = ("moss-4b", "moss-8b")
SEED = 20261204
PER_EMOTION = {"crema-d": 40, "ravdess": 24}
CLOTHO_CLIPS = 300
CLOTHO_CAPTIONS = 5
CLOTHO_CSV = PUBLIC / "clotho-csv" / "clotho_captions_validation.csv"
CLOTHO_SHARDS = ("test-00000-of-00005.parquet", "test-00001-of-00005.parquet")
ASR_UTTERANCES = 200
N_BOOT = 10_000

CREMA_EMOTION = {
    "ANG": "anger",
    "DIS": "disgust",
    "FEA": "fear",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad",
}
RAVDESS_EMOTION = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "anger",
    "06": "fear",
    "07": "disgust",
    "08": "surprise",
}
MOSS_PROMPT = (
    "Describe this audio in detail. If someone speaks, describe the speaker's gender, "
    "approximate age range, accent, emotion and tone, voice texture, pitch and speaking "
    "speed. Describe any background sounds, sound events or music."
)
CAPTIONERS = ("deterministic", "moss-4b", "moss-8b", "paraspeechclap", "qwen3-omni-captioner")


# --------------------------------------------------------------------------- build


def _balanced(rows: list[dict[str, Any]], per_emotion: int, rng: random.Random) -> list[dict]:
    out = []
    for emotion in sorted({r["emotion"] for r in rows}):
        for sex in ("female", "male"):
            pool = sorted(
                (r for r in rows if r["emotion"] == emotion and r["gender"] == sex),
                key=lambda r: r["id"],
            )
            out += rng.sample(pool, per_emotion // 2)
    return out


def _crema(rng: random.Random) -> list[dict[str, Any]]:
    src = PUBLIC / "crema-d"
    sex = {}
    with (src / "VideoDemographics.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            sex[row["ActorID"]] = {"Female": "female", "Male": "male"}[row["Sex"]]
            sex[row["ActorID"] + ":age"] = row["Age"]
    out_dir = ROOT / "crema-d"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with tarfile.open(src / "data" / "crema_d.tar.gz") as tar:
        members = {Path(m.name).name: m for m in tar.getmembers() if m.name.endswith(".wav")}
        for name in sorted(members):
            actor, _, emo, _ = Path(name).stem.split("_")
            rows.append(
                {
                    "id": f"crema-d:{Path(name).stem}",
                    "name": name,
                    "dataset": "crema-d",
                    "gender": sex[actor],
                    "age": int(sex[actor + ":age"]),
                    "emotion": CREMA_EMOTION[emo],
                }
            )
        picked = _balanced(rows, PER_EMOTION["crema-d"], rng)
        for r in picked:
            dest = out_dir / r["name"]
            if not dest.exists():
                fh = tar.extractfile(members[r["name"]])
                assert fh is not None
                dest.write_bytes(fh.read())
            r["path"] = str(dest)
    return picked


def _ravdess(rng: random.Random) -> list[dict[str, Any]]:
    rows = []
    for path in sorted((PUBLIC / "ravdess-audio" / "speech").rglob("*.wav")):
        parts = path.stem.split("-")
        if len(parts) != 7 or parts[0] != "03" or parts[1] != "01":  # audio-only speech
            continue
        actor = int(parts[6])
        rows.append(
            {
                "id": f"ravdess:{path.stem}",
                "path": str(path),
                "dataset": "ravdess",
                "gender": "male" if actor % 2 else "female",
                "emotion": RAVDESS_EMOTION[parts[2]],
            }
        )
    unique = {r["id"]: r for r in rows}  # the repo may hold the same clip in several folders
    return _balanced(sorted(unique.values(), key=lambda r: r["id"]), PER_EMOTION["ravdess"], rng)


def _split_captions_v1(text: str) -> list[str]:
    """The original splitter. It merges captions that lack final punctuation; it is kept only
    so the dataset's random stream (and the LibriSpeech sample after it) stays unchanged."""
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text) if s.strip()]


def official_clotho_captions() -> dict[str, list[str]]:
    """Whitespace-normalized joined text -> the five captions, from the official Clotho v2.1
    validation CSV (zenodo.org/records/4783391), whose clips the HF parquet re-hosts."""
    table: dict[str, list[str]] = {}
    with CLOTHO_CSV.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            caps = [row[f"caption_{i}"].strip() for i in range(1, CLOTHO_CAPTIONS + 1)]
            table[" ".join(" ".join(caps).split())] = caps
    return table


def _clotho(rng: random.Random) -> list[dict[str, Any]]:
    import polars as pl

    out_dir = ROOT / "clotho"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Exactly these shards: a glob would let any extra cached shard change the seeded sample.
    df = pl.concat([pl.read_parquet(PUBLIC / "clotho" / "data" / name) for name in CLOTHO_SHARDS])
    rows = sorted(df.iter_rows(named=True), key=lambda r: r["index"])
    official = official_clotho_captions()
    picked = rng.sample(rows, CLOTHO_CLIPS)
    out = []
    for r in picked:
        cid = r["index"].rsplit("_", 1)[-1]
        dest = out_dir / f"{cid}.wav"
        if not dest.exists():
            dest.write_bytes(r["audio"]["bytes"])
        rng.choice(_split_captions_v1(r["text"]))  # keeps the v1 random stream
        captions = official[" ".join(r["text"].split())]
        out.append(
            {
                "id": f"clotho:{cid}",
                "path": str(dest),
                "dataset": "clotho",
                # One held-out official reference caption per clip.
                "query": random.Random(f"{SEED}:clotho:{cid}").choice(captions),
                "num_captions": len(captions),
                "duration_sec": float(r["audio_len"]),
            }
        )
    return out


def _librispeech(rng: random.Random) -> list[dict[str, Any]]:
    import polars as pl

    out_dir = ROOT / "librispeech"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pl.read_parquet(PUBLIC / "librispeech" / "all" / "test.clean" / "0000.parquet")
    rows = sorted(df.iter_rows(named=True), key=lambda r: r["id"])
    out = []
    for r in rng.sample(rows, ASR_UTTERANCES):
        dest = out_dir / f"{r['id']}.flac"
        if not dest.exists():
            dest.write_bytes(r["audio"]["bytes"])
        out.append(
            {
                "id": f"librispeech:{r['id']}",
                "path": str(dest),
                "text": r["text"],
                "speaker": int(r["speaker_id"]),
            }
        )
    return out


def build() -> dict[str, Any]:
    rng = random.Random(SEED)
    dataset = {
        "name": "audio-bakeoff-v1",
        "seed": SEED,
        "attributes": _crema(rng) + _ravdess(rng),
        "clotho": _clotho(rng),
        "asr": _librispeech(rng),
    }
    (ROOT / "dataset.json").write_text(json.dumps(dataset, indent=1), encoding="utf-8")
    for key in ("attributes", "clotho", "asr"):
        print(
            key,
            len(dataset[key]),
            Counter(
                (r.get("dataset"), r.get("emotion"), r.get("gender")) for r in dataset[key]
            ).most_common(3),
        )
    return dataset


def load_dataset() -> dict[str, Any]:
    return json.loads((ROOT / "dataset.json").read_text(encoding="utf-8"))


def decode(path: str) -> np.ndarray:
    import librosa

    wav, _ = librosa.load(path, sr=16000, mono=True)
    return wav.astype(np.float32)


# --------------------------------------------------------------------------- captioners


class JsonlSink:
    """Append one JSON object per clip; flushing each line means a crash loses one clip."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.done: dict[str, dict[str, Any]] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.done[row["id"]] = row
        self._fh = path.open("a", encoding="utf-8")

    def write(self, row: dict[str, Any]) -> None:
        self._fh.write(json.dumps(row) + "\n")
        self._fh.flush()
        self.done[row["id"]] = row

    def close(self) -> None:
        self._fh.close()


class DeterministicCaptioner:
    name = "deterministic"

    def load(self) -> None:
        from media_index.audio import DeterministicAcousticCaptioner

        self._cap = DeterministicAcousticCaptioner()

    def caption(self, wav: np.ndarray) -> dict[str, Any]:
        from media_index.audio import compute_deterministic_features

        feats = compute_deterministic_features(wav, 16000)
        return {"caption": self._cap.caption(wav, 16000, feats)}


def verify_moss_sinusoidal_positions(model: Any) -> None:
    """Assert that MOSS audio encoder positional embeddings are finite, nonzero, and analytical.

    Guards against ``transformers >= 5.0`` meta-device loading leaving ``persistent=False``
    ``inv_timescales`` buffers zeroed or uninitialized (NaN/garbage).
    """
    import math

    import torch

    encoder = getattr(model, "audio_encoder", None)
    embed_positions = getattr(encoder, "embed_positions", None)
    if embed_positions is None:
        raise RuntimeError("MOSS model is missing audio_encoder.embed_positions")

    param = next(encoder.parameters(), next(model.parameters(), None))
    device = param.device if param is not None else torch.device("cpu")
    if device.type == "meta":
        raise RuntimeError("MOSS audio_encoder is still on the meta device")

    buf = getattr(embed_positions, "_buffers", {}).get("inv_timescales")
    if buf is not None:
        if buf.device != device:
            raise RuntimeError(
                f"MOSS SinusoidsPositionEmbedding.inv_timescales on {buf.device}, expected {device}"
            )
        if buf.ndim != 1 or buf.numel() < 2:
            raise RuntimeError(f"unexpected MOSS inv_timescales shape {tuple(buf.shape)}")
        if not torch.isfinite(buf).all() or float(buf.detach().abs().max().item()) == 0.0:
            raise RuntimeError(
                "MOSS SinusoidsPositionEmbedding.inv_timescales is zero or non-finite"
            )
        n_ch = int(buf.shape[0])
        expected_buf = torch.exp(
            -(math.log(10000.0) / (n_ch - 1))
            * torch.arange(n_ch, device=device, dtype=torch.float32)
        )
        buf_err = float((buf.detach().to(torch.float32) - expected_buf).abs().max().item())
        buf_tol = 1e-5 if buf.dtype in (torch.float32, torch.float64) else 2e-2
        if buf_err > buf_tol:
            raise RuntimeError(
                "MOSS SinusoidsPositionEmbedding.inv_timescales diverges from analytical "
                f"sinusoids (max_err={buf_err:.3e})"
            )

    seq_len = 4
    with torch.inference_mode():
        pos = embed_positions(seq_len, device)
    expected_dim = getattr(getattr(encoder, "config", None), "d_model", None)
    if (
        pos.ndim != 3
        or pos.shape[0] != 1
        or pos.shape[1] != seq_len
        or pos.shape[2] < 4
        or pos.shape[2] % 2 != 0
        or (isinstance(expected_dim, int) and pos.shape[2] != expected_dim)
    ):
        raise RuntimeError(f"unexpected MOSS positional embedding shape {tuple(pos.shape)}")
    if pos.device != device:
        raise RuntimeError(f"MOSS positional embeddings on {pos.device}, expected {device}")
    if not torch.isfinite(pos).all():
        raise RuntimeError("MOSS positional embeddings contain NaN or Inf")
    if float(pos.detach().abs().max().item()) == 0.0:
        raise RuntimeError("MOSS positional embeddings are all zero")

    half_dim = int(pos.shape[2]) // 2
    log_inc = math.log(10000.0) / (half_dim - 1)
    expected_inv = torch.exp(-log_inc * torch.arange(half_dim, device=device, dtype=torch.float32))
    scaled_time = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(
        1
    ) * expected_inv.unsqueeze(0)
    expected = torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=1).unsqueeze(0)
    max_err = float((pos.detach().to(torch.float32) - expected).abs().max().item())
    tol = 1e-5 if pos.dtype in (torch.float32, torch.float64) else 2e-2
    if max_err > tol:
        raise RuntimeError(
            f"MOSS positional embeddings diverge from analytical sinusoids (max_err={max_err:.3e})"
        )


class MossCaptioner:
    def __init__(
        self,
        size: str,
        *,
        model_id: str | None = None,
        device: str = "cuda:0",
        dtype: Any | None = None,
        local_files_only: bool = False,
        max_new_tokens: int = 512,
    ) -> None:
        self.name = f"moss-{size.lower()}"
        self.model_id = model_id or f"OpenMOSS-Team/MOSS-Audio-{size}-Instruct"
        self.device = device
        self.dtype = dtype
        self.local_files_only = local_files_only
        self.max_new_tokens = max(1, int(max_new_tokens))

    def load(self) -> None:
        import torch

        from media_index.vendor.moss_audio import (
            MelConfig,
            MossAudioModel,
            MossAudioProcessor,
        )

        target_dtype = torch.bfloat16 if self.dtype is None else self.dtype
        self.model = MossAudioModel.from_pretrained(
            self.model_id,
            trust_remote_code=False,
            dtype=target_dtype,
            device_map=self.device,
            local_files_only=self.local_files_only,
        ).eval()
        verify_moss_sinusoidal_positions(self.model)
        self.proc = MossAudioProcessor.from_pretrained(
            self.model_id,
            mel_config=MelConfig(mel_dtype=target_dtype),
            enable_time_marker=True,
            local_files_only=self.local_files_only,
        )
        if int(self.proc.config.mel_sr) != 16000:
            raise RuntimeError(f"unexpected MOSS sample rate {self.proc.config.mel_sr}")

    def caption(self, wav: np.ndarray) -> dict[str, Any]:
        import torch

        inp = self.proc(text=MOSS_PROMPT, audios=[wav], return_tensors="pt").to(self.model.device)
        inp["audio_data"] = inp["audio_data"].to(self.model.dtype)
        inp["audio_input_mask"] = inp["input_ids"] == self.proc.audio_token_id
        with torch.inference_mode():
            out = self.model.generate(
                **inp,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                num_beams=1,
                use_cache=True,
            )
        new = out[0, inp["input_ids"].shape[1] :]
        return {
            "caption": self.proc.decode(new, skip_special_tokens=True).strip(),
            "new_tokens": int(new.shape[0]),
            "loader": MOSS_LOADER_VERSION,
        }


class ClapTagger:
    """ParaSpeechCLAP-Combined zero-shot tags, through the production captioner."""

    name = "paraspeechclap"

    def load(self) -> None:
        from media_index.audio_captioners import ParaSpeechClapCaptioner

        self.cap = ParaSpeechClapCaptioner()
        self.cap.warm("gpu")

    def caption(self, wav: np.ndarray) -> dict[str, Any]:
        from media_index.audio_captioners import best_label, render_clap_caption

        scores = self.cap.scores(wav, device="gpu")
        return {
            "caption": render_clap_caption(scores),
            "scores": scores,
            "gender": best_label(scores, "gender:"),
            "emotion": {
                ds: best_label(scores, "emotion:", labels)
                for ds, labels in DATASET_EMOTIONS.items()
            },
        }


def make_captioner(name: str) -> Any:
    if name == "deterministic":
        return DeterministicCaptioner()
    if name in ("moss-4b", "moss-8b"):
        return MossCaptioner(name.split("-")[1].upper())
    if name == "paraspeechclap":
        return ClapTagger()
    raise ValueError(f"{name!r} runs elsewhere (qwen3-omni-captioner: audio_captioner_vllm.py)")


def _read_caption_rows(name: str, path: Path) -> list[dict[str, Any]]:
    """Read caption JSONL rows read-only and reject legacy pre-#40 MOSS caches."""
    rows = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    if name in _MOSS_CAPTIONERS and rows:
        mismatched = sum(1 for row in rows if row.get("loader") != MOSS_LOADER_VERSION)
        if mismatched:
            stats_path = path.with_name(f"stats-{name}.json")
            raise RuntimeError(
                f"Refusing to reuse or append to {path}: {mismatched}/{len(rows)} cached rows "
                f"do not match {MOSS_LOADER_VERSION!r} (likely pre-#40 zeroed-PE cache). "
                f"Archive or move both {path} and {stats_path} before re-captioning."
            )
    return rows


def _check_moss_stats_provenance(name: str, stats: dict[str, Any], path: Path) -> None:
    """Refuse to blend legacy pre-#40 MOSS stats runs with fixed runs."""
    runs = stats.get("runs", [])
    if name not in _MOSS_CAPTIONERS or not runs:
        return
    mismatched = sum(1 for run in runs if run.get("loader") != MOSS_LOADER_VERSION)
    if mismatched:
        captions_path = path.with_name(f"captions-{name}.jsonl")
        raise RuntimeError(
            f"Refusing to reuse or append to {path}: {mismatched}/{len(runs)} cached runs "
            f"do not match {MOSS_LOADER_VERSION!r} (likely pre-#40 zeroed-PE cache). "
            f"Archive or move both {captions_path} and {path} before re-captioning."
        )


def caption_clips(name: str) -> None:
    import torch

    data = load_dataset()
    clips = data["attributes"] + data["clotho"]
    captions_path = RUNS / f"captions-{name}.jsonl"
    stats_path = RUNS / f"stats-{name}.json"
    # Validate existing MOSS cache files read-only before opening JsonlSink in append mode.
    if captions_path.exists():
        _read_caption_rows(name, captions_path)
    stats = (
        json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {"runs": []}
    )
    _check_moss_stats_provenance(name, stats, stats_path)

    sink = JsonlSink(captions_path)
    try:
        todo = [c for c in clips if c["id"] not in sink.done]
        if not todo:
            print(f"[{name}] all {len(clips)} clips captioned")
            return
        cap = make_captioner(name)
        t0 = time.perf_counter()
        cap.load()
        load_s = time.perf_counter() - t0
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        run: dict[str, Any] = {
            "load_seconds": round(load_s, 2),
            "clips": 0,
            "audio_seconds": {},
            "compute_seconds": {},
            "errors": [],
        }
        if name in _MOSS_CAPTIONERS:
            run["loader"] = MOSS_LOADER_VERSION
        last = time.monotonic()
        for c in todo:
            try:
                wav = decode(c["path"])
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t = time.perf_counter()
                row = cap.caption(wav)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                dt = time.perf_counter() - t
            except Exception as exc:  # counted and reported, never silently dropped
                run["errors"].append(f"{c['id']}: {type(exc).__name__}: {exc}")
                continue
            ds = c["dataset"]
            run["audio_seconds"][ds] = run["audio_seconds"].get(ds, 0.0) + wav.size / 16000
            run["compute_seconds"][ds] = run["compute_seconds"].get(ds, 0.0) + dt
            run["clips"] += 1
            sink.write({"id": c["id"], "seconds": round(dt, 4), **row})
            if time.monotonic() - last > 60:
                print(f"[{name}] {len(sink.done)}/{len(clips)}", flush=True)
                last = time.monotonic()
        run["peak_vram_mib"] = (
            round(torch.cuda.max_memory_allocated() / 2**20, 1)
            if torch.cuda.is_available()
            else 0.0
        )
        stats["runs"].append(run)
        stats_path.write_text(json.dumps(stats, indent=1), encoding="utf-8")
        print(
            f"[{name}] done {run['clips']} clips, errors {len(run['errors'])}, "
            f"peak {run['peak_vram_mib']} MiB"
        )
    finally:
        sink.close()


# --------------------------------------------------------------------------- ASR


def _normalize(text: str) -> list[str]:
    text = text.lower().replace("\u2019", "'")
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return text.split()


def word_errors(ref: list[str], hyp: list[str]) -> int:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


class _ProcessVramPeak:
    """Peak GPU memory of this process (nvidia-smi, CUDA context included), sampled every
    ``interval`` seconds on a background thread, and the peak total of every other process on
    the card (``foreign_peak_mib``), so a run that shared the GPU can be flagged."""

    def __init__(self, interval: float = 0.05) -> None:
        import os
        import subprocess
        import threading

        self.peak_mib = 0
        self.foreign_peak_mib = 0
        self.interval = interval
        self._stop = threading.Event()
        pid = str(os.getpid())

        def sample() -> None:
            while not self._stop.wait(self.interval):
                out = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-compute-apps=pid,used_memory",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                ).stdout
                foreign = 0
                for line in out.splitlines():
                    p, _, mib = line.partition(", ")
                    if not mib.strip().isdigit():
                        continue
                    if p.strip() == pid:
                        self.peak_mib = max(self.peak_mib, int(mib))
                    else:
                        foreign += int(mib)
                self.foreign_peak_mib = max(self.foreign_peak_mib, foreign)

        self._thread = threading.Thread(target=sample, daemon=True)
        self._thread.start()

    def stop(self) -> int:
        self._stop.set()
        self._thread.join()
        return self.peak_mib


# Pre-registered rule-4 configurations; any other ASR run is reported as post hoc.
ASR_PREREGISTERED = ("asr-large-v3-cuda-float16", "asr-small-cpu-int8")
ASR_BASELINE = "asr-small-cpu-int8"


def run_asr(model_size: str, device: str, compute_type: str) -> None:
    from media_index.audio import FasterWhisperAsrBackend, compute_deterministic_features

    data = load_dataset()
    name = f"asr-{model_size}-{device}-{compute_type}"
    sink = JsonlSink(RUNS / f"{name}.jsonl")
    slot: DeviceUsed = "gpu" if device == "cuda" else "cpu"
    backend = FasterWhisperAsrBackend(
        model_size, cpu_compute_type=compute_type, gpu_compute_type=compute_type
    )
    meta_path = RUNS / f"{name}.meta.json"
    if all(utt["id"] in sink.done for utt in data["asr"]):
        sink.close()
        kept = "keeping" if meta_path.exists() else "no metadata saved for"
        print(f"[{name}] complete; {kept} {meta_path.name}")
        return
    peak = _ProcessVramPeak() if slot == "gpu" else None
    t0 = time.perf_counter()
    backend._ensure_loaded(slot)
    load_s = time.perf_counter() - t0
    for utt in data["asr"]:
        if utt["id"] in sink.done:
            continue
        wav = decode(utt["path"])
        t = time.perf_counter()
        res = backend.transcribe(wav, device=slot)
        dt = time.perf_counter() - t
        feats = compute_deterministic_features(wav, 16000, asr_result=res)
        starts = [w.start_sec for w in res.words]
        ok_ts = all(0 <= w.start_sec <= w.end_sec <= wav.size / 16000 + 0.5 for w in res.words)
        ref, hyp = _normalize(utt["text"]), _normalize(res.text)
        sink.write(
            {
                "id": utt["id"],
                "seconds": round(dt, 4),
                "audio_seconds": wav.size / 16000,
                "ref_words": len(ref),
                "errors": word_errors(ref, hyp),
                "hyp": res.text,
                "language": res.language,
                "words": len(res.words),
                "timestamps_monotonic": starts == sorted(starts),
                "timestamps_in_range": ok_ts,
                # Running process peak, saved with each row so an interrupted run keeps it.
                "peak_process_vram_mib": peak.peak_mib if peak is not None else None,
                "pauses": list(feats.pauses_sec),
                "wpm": feats.speaking_rate_wpm,
            }
        )
    sink.close()
    meta: dict[str, Any] = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta["load_seconds"] = round(load_s, 2)
    if peak is not None:
        meta["peak_process_vram_mib"] = asr_peak_vram_mib(
            list(sink.done.values()), {"peak_process_vram_mib": peak.stop(), **meta}
        )
        meta["vram_sample_interval_s"] = peak.interval
    meta_path.write_text(json.dumps(meta))
    rows = list(sink.done.values())
    print(
        f"[{name}] WER {sum(r['errors'] for r in rows) / sum(r['ref_words'] for r in rows):.4f}"
        f" RTF {sum(r['seconds'] for r in rows) / sum(r['audio_seconds'] for r in rows):.4f}"
    )


# --------------------------------------------------------------------------- Clotho retrieval


def clotho_manifest(data: dict[str, Any]) -> str:
    """Hash of the ordered Clotho corpus and queries that a set of ranks belongs to."""
    rows = [(c["id"], c["query"]) for c in data["clotho"]]
    return hashlib.sha256(json.dumps(rows).encode("utf-8")).hexdigest()


def _system_captions_digest(clips: list[dict[str, Any]], caps: dict[str, str]) -> str:
    """Hash a system's ordered Clotho captions for per-system retrieval cache validation."""
    ordered = [(c["id"], caps[c["id"]]) for c in clips]
    return hashlib.sha256(json.dumps(ordered).encode("utf-8")).hexdigest()


def _reconcile_retrieval_cache(
    captions_digests: dict[str, str],
    cached_results: dict[str, Any],
) -> tuple[list[str], bool]:
    """Prune orphaned ``omnievie+*`` cache entries and return systems that must be scored."""
    stale_keys = [
        s for s in list(cached_results) if s.startswith("omnievie+") and s not in captions_digests
    ]
    for s in stale_keys:
        cached_results.pop(s, None)
    todo = [
        s
        for s, digest in captions_digests.items()
        if s not in cached_results or cached_results[s].get("captions_sha256") != digest
    ]
    return todo, bool(stale_keys)


def _clotho_caption_digests(clips: list[dict[str, Any]]) -> dict[str, str]:
    """Return ``omnievie+<name> -> captions_sha256`` for every complete, valid caption file."""
    digests: dict[str, str] = {}
    for name in CAPTIONERS:
        path = RUNS / f"captions-{name}.jsonl"
        if not path.exists():
            continue
        rows = _read_caption_rows(name, path)
        caps = {r["id"]: r["caption"] for r in rows}
        if all(c["id"] in caps for c in clips):
            digests[f"omnievie+{name}"] = _system_captions_digest(clips, caps)
    return digests


def _ranks(scores: np.ndarray, targets: list[int]) -> list[int]:
    """1-based rank of each query's own clip (``targets[i]``) in row i, ties counted against."""
    return [
        int((row > row[t]).sum() + (row[np.arange(row.size) != t] == row[t]).sum()) + 1
        for t, row in zip(targets, scores, strict=True)
    ]


def native_ovis_retrieval(data: dict[str, Any], run_dir: Path) -> list[int]:
    """Rerun only corrected native Ovis on the original Clotho corpus and queries."""
    from ovis_protocol import OVIS_MODEL_ID, OVIS_NATIVE, OVIS_REVISION
    from run_bakeoff import (
        check_condition,
        load_reps,
        media_sha256,
        save_reps,
        snapshot_media,
        write_json,
    )

    clips = data["clotho"]
    ids = [clip["id"] for clip in clips]
    targets = [i for i, clip in enumerate(clips) if clip["query"]]
    if not targets or len(set(ids)) != len(ids):
        raise ValueError("Native Ovis requires queries and unique clip IDs")

    # The original rank manifest covers IDs and query order. Also bind the raw audio cache
    # to the actual clip bytes, so it cannot survive replacing a WAV at the same path.
    audio_paths = [Path(clip["path"]) for clip in clips]
    audio_hash = media_sha256(audio_paths)
    out = run_dir / OVIS_NATIVE
    out.mkdir(parents=True, exist_ok=True)
    identity = {
        "condition": OVIS_NATIVE,
        "model_id": OVIS_MODEL_ID,
        "revision": OVIS_REVISION,
        "manifest": clotho_manifest(data),
        "audio_sha256": audio_hash,
    }
    check_condition(out, identity, create=True)
    result_path = out / "result.json"
    if result_path.is_file():
        saved = json.loads(result_path.read_text(encoding="utf-8"))
        ranks = saved.get("ranks")
        if (
            any(saved.get(key) != value for key, value in identity.items())
            or not isinstance(ranks, list)
            or len(ranks) != len(targets)
            or any(type(rank) is not int or not 1 <= rank <= len(ids) for rank in ranks)
        ):
            raise ValueError(f"Invalid native Ovis ranks in {result_path}")
        return ranks

    from bakeoff_encoders import OvisOmniEncoder

    checkpoint = out / "clip-reps.npz"
    docs = load_reps(checkpoint, single_vector=True)
    if not docs.keys() <= set(ids):
        raise ValueError("Unexpected audio IDs in native Ovis checkpoint")
    with TemporaryDirectory(prefix="ovis-media-", dir=out) as media_dir:
        copied_audio = snapshot_media(audio_paths, Path(media_dir), audio_hash)
        remaining = [
            (uid, copy) for uid, copy in zip(ids, copied_audio, strict=True) if uid not in docs
        ]
        enc = OvisOmniEncoder()
        enc.load()
        try:
            last_save = time.monotonic()
            for start in range(0, len(remaining), 4):
                batch = remaining[start : start + 4]
                reps = enc.encode_native_audio([decode(str(copy)) for _, copy in batch])
                docs.update((uid, rep) for (uid, _), rep in zip(batch, reps, strict=True))
                if time.monotonic() - last_save >= 120:
                    save_reps(checkpoint, docs)
                    last_save = time.monotonic()
            save_reps(checkpoint, docs)
            queries = np.stack(enc.encode_queries([clips[i]["query"] for i in targets]))
        finally:
            enc.unload()

    scores = queries @ np.stack([docs[uid] for uid in ids]).T
    if scores.shape != (len(targets), len(ids)) or not np.isfinite(scores).all():
        raise ValueError("Incomplete or non-finite native Ovis scores")
    ranks = _ranks(scores, targets)
    write_json(result_path, {**identity, "ranks": ranks})
    return ranks


def retrieval(gdn_kernel: str = "torch") -> None:
    if gdn_kernel == "torch":
        sys.modules["fla"] = None  # type: ignore[assignment]
    from bakeoff_encoders import OvisOmniEncoder

    from media_index.audio import compute_deterministic_features, format_audio_window_document
    from media_index.multivector import gated_noise_floor_maxsim
    from media_index.omnievie_backend import OmniEVIE4BBackend

    data = load_dataset()
    clips = data["clotho"]
    targets = [i for i, c in enumerate(clips) if c["query"]]
    queries = [clips[i]["query"] for i in targets]
    manifest = clotho_manifest(data)
    wavs = [decode(c["path"]) for c in clips]
    feats = [compute_deterministic_features(w, 16000) for w in wavs]
    out_path = RUNS / "clotho-retrieval.json"
    saved = json.loads(out_path.read_text()) if out_path.exists() else {}
    # Cached ranks are reused only for the same corpus and queries.
    results: dict[str, Any] = saved.get("systems", {}) if saved.get("manifest") == manifest else {}

    def save() -> None:
        out_path.write_text(json.dumps({"manifest": manifest, "systems": results}), "utf-8")

    docs_by_system: dict[str, list[str]] = {}
    captions_digests: dict[str, str] = {}
    for name in CAPTIONERS:
        path = RUNS / f"captions-{name}.jsonl"
        if not path.exists():
            continue
        rows = _read_caption_rows(name, path)
        caps = {r["id"]: r["caption"] for r in rows}
        if not all(c["id"] in caps for c in clips):
            print(f"skip {name}: not every Clotho clip is captioned")
            continue
        system = f"omnievie+{name}"
        captions_digests[system] = _system_captions_digest(clips, caps)
        docs_by_system[system] = [
            format_audio_window_document(transcript="", features=f, caption=caps[c["id"]])
            for c, f in zip(clips, feats, strict=True)
        ]
    todo, pruned = _reconcile_retrieval_cache(captions_digests, results)
    if pruned and not todo:
        save()
    if todo:
        backend = OmniEVIE4BBackend()
        try:
            encoded = [backend.encode_query_with_weights(q) for q in queries]
            for system in todo:
                recs = backend.encode_texts_multi_vector(docs_by_system[system])
                cents = [r.dequantized_centroids() for r in recs]
                scores = np.array(
                    [
                        [gated_noise_floor_maxsim(q.vectors, q.weights, d) for d in cents]
                        for q in encoded
                    ]
                )
                results[system] = {
                    "ranks": _ranks(scores, targets),
                    "captions_sha256": captions_digests[system],
                }
                save()
        finally:
            backend.unload_gpu()
    if "ovis-native-audio" not in results:
        enc = OvisOmniEncoder(legacy=True)
        enc.load()
        try:
            docs = []
            for start in range(0, len(wavs), 4):
                docs += enc.encode_chunk("audio_native", wavs[start : start + 4])
            q = np.stack(enc.encode_queries(queries))
            results["ovis-native-audio"] = {"ranks": _ranks(q @ np.stack(docs).T, targets)}
            save()
        finally:
            enc.unload()
    for system, r in results.items():
        ranks = np.array(r["ranks"])
        print(
            f"{system}: MRR {np.mean(1 / ranks):.3f} R@1 {np.mean(ranks <= 1):.3f} "
            f"R@10 {np.mean(ranks <= 10):.3f}"
        )


# --------------------------------------------------------------------------- report


def balanced_accuracy(truth: list[str], pred: list[str | None], labels: Iterable[str]) -> float:
    recalls = []
    for label in labels:
        idx = [i for i, t in enumerate(truth) if t == label]
        if idx:
            recalls.append(np.mean([pred[i] == label for i in idx]))
    return float(np.mean(recalls))


def attribute_scores(name: str, data: dict[str, Any]) -> dict[str, Any] | None:
    path = RUNS / f"captions-{name}.jsonl"
    if not path.exists():
        return None
    rows = {r["id"]: r for r in _read_caption_rows(name, path)}
    out: dict[str, Any] = {}
    preds: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for ds in ("crema-d", "ravdess"):
        clips = [c for c in data["attributes"] if c["dataset"] == ds]
        if not all(c["id"] in rows for c in clips):
            return None
        caps = [rows[c["id"]] for c in clips]
        if name == "paraspeechclap":
            g_pred = [r["gender"] for r in caps]
            e_pred = [r["emotion"][ds] for r in caps]
        else:
            g_pred = [first_gender(r["caption"]) for r in caps]
            e_pred = [first_emotion(r["caption"], ds) for r in caps]
        g_true = [c["gender"] for c in clips]
        e_true = [c["emotion"] for c in clips]
        out[ds] = {
            "clips": len(clips),
            "gender_balanced_acc": balanced_accuracy(g_true, g_pred, ("female", "male")),
            "emotion_balanced_acc": balanced_accuracy(e_true, e_pred, DATASET_EMOTIONS[ds]),
            "gender_coverage": float(np.mean([p is not None for p in g_pred])),
            "emotion_coverage": float(np.mean([p is not None for p in e_pred])),
            "age_mention": float(np.mean([mentions(r["caption"], AGE_WORDS) for r in caps])),
            "accent_mention": float(np.mean([mentions(r["caption"], ACCENT_WORDS) for r in caps])),
            "emotion_confusion": Counter(
                f"{t}->{p}" for t, p in zip(e_true, e_pred, strict=True) if t != p
            ).most_common(6),
        }
        preds[ds] = {
            "gender": (np.array(g_true), np.array([p or "" for p in g_pred])),
            "emotion": (np.array(e_true), np.array([p or "" for p in e_pred])),
        }
    out["primary"] = float(
        np.mean(
            [
                0.5 * (out[ds]["gender_balanced_acc"] + out[ds]["emotion_balanced_acc"])
                for ds in ("crema-d", "ravdess")
            ]
        )
    )
    out["_preds"] = preds
    return out


def _boot_balanced_accuracy(
    truth: np.ndarray, pred: np.ndarray, labels: Iterable[str], idx: np.ndarray
) -> np.ndarray:
    """Balanced accuracy for each row of resampled clip indices ``idx`` (labels a resample
    misses are skipped, as :func:`balanced_accuracy` skips labels absent from the data)."""
    t, correct = truth[idx], (pred == truth)[idx]
    recalls = []
    for label in labels:
        m = t == label
        n = m.sum(axis=1)
        recalls.append(np.where(n > 0, (correct & m).sum(axis=1) / np.maximum(n, 1), np.nan))
    return np.asarray(np.nanmean(np.stack(recalls), axis=0))


def _boot_primary(preds: dict[str, Any], idx: dict[str, np.ndarray]) -> np.ndarray:
    per_ds = []
    for ds, ix in idx.items():
        g_true, g_pred = preds[ds]["gender"]
        e_true, e_pred = preds[ds]["emotion"]
        g = _boot_balanced_accuracy(g_true, g_pred, ("female", "male"), ix)
        e = _boot_balanced_accuracy(e_true, e_pred, DATASET_EMOTIONS[ds], ix)
        per_ds.append(0.5 * (g + e))
    return np.asarray(np.mean(per_ds, axis=0))


def paired_bootstrap_primary(
    a: dict[str, Any], b: dict[str, Any], *, seed: int = 0
) -> dict[str, float]:
    """Paired bootstrap of the primary-score difference, resampling clips within each dataset
    so the two datasets keep equal weight, as in the primary score itself."""
    rng = np.random.default_rng(seed)
    idx = {
        ds: rng.integers(0, a["_preds"][ds]["gender"][0].size, size=(N_BOOT, n))
        for ds, n in ((ds, a["_preds"][ds]["gender"][0].size) for ds in ("crema-d", "ravdess"))
    }
    boots = _boot_primary(a["_preds"], idx) - _boot_primary(b["_preds"], idx)
    return {
        "diff": a["primary"] - b["primary"],
        "ci_low": float(np.quantile(boots, 0.025)),
        "ci_high": float(np.quantile(boots, 0.975)),
    }


def asr_peak_vram_mib(rows: list[dict[str, Any]], meta: dict[str, Any]) -> int | None:
    """Highest process VRAM peak across a run's resumed segments: the per-row running peaks
    plus the one saved in its metadata (runs recorded before rows carried it)."""
    peaks = [r["peak_process_vram_mib"] for r in rows if r.get("peak_process_vram_mib")]
    if meta.get("peak_process_vram_mib"):
        peaks.append(meta["peak_process_vram_mib"])
    return max(peaks) if peaks else None


def paired_bootstrap_wer(
    a: list[dict[str, Any]], b: list[dict[str, Any]], *, seed: int = 0
) -> dict[str, float]:
    """Paired bootstrap of the corpus WER difference ``a - b``, resampling utterances."""
    by_id = {r["id"]: r for r in b}
    pairs = [(r, by_id[r["id"]]) for r in a if r["id"] in by_id]
    ea, eb, n = (
        np.array([x["errors"] for x, _ in pairs]),
        np.array([y["errors"] for _, y in pairs]),
        np.array([x["ref_words"] for x, _ in pairs]),
    )
    idx = np.random.default_rng(seed).integers(0, len(pairs), size=(N_BOOT, len(pairs)))
    boots = (ea[idx].sum(1) - eb[idx].sum(1)) / n[idx].sum(1)
    return {
        "diff": float((ea.sum() - eb.sum()) / n.sum()),
        "ci_low": float(np.quantile(boots, 0.025)),
        "ci_high": float(np.quantile(boots, 0.975)),
    }


def report(out: Path) -> None:
    data = load_dataset()
    rep: dict[str, Any] = {
        "dataset": data["name"],
        "seed": SEED,
        "captioners": {},
        "clotho": {},
        "asr": {},
    }
    for name in CAPTIONERS:
        scores = attribute_scores(name, data)
        stats_path = RUNS / f"stats-{name}.json"
        stats = (
            json.loads(stats_path.read_text(encoding="utf-8"))
            if stats_path.exists()
            else {"runs": []}
        )
        if scores is None:
            continue
        _check_moss_stats_provenance(name, stats, stats_path)
        runs = stats["runs"]
        audio = Counter()
        compute = Counter()
        for r in runs:
            audio.update(r["audio_seconds"])
            compute.update(r["compute_seconds"])
        scores["rtf"] = {ds: compute[ds] / audio[ds] for ds in audio if audio[ds]}
        scores["peak_vram_mib"] = max((r.get("peak_vram_mib", 0) for r in runs), default=None)
        scores["errors"] = sum(len(r["errors"]) for r in runs)
        rep["captioners"][name] = scores
    ref = rep["captioners"].get("moss-4b")
    for name, s in rep["captioners"].items():
        if ref is not None and name != "moss-4b":
            s["vs_moss_4b"] = paired_bootstrap_primary(s, ref)
    for s in rep["captioners"].values():
        s.pop("_preds")
    clotho_path = RUNS / "clotho-retrieval.json"
    saved = json.loads(clotho_path.read_text(encoding="utf-8")) if clotho_path.exists() else {}
    if saved and saved.get("manifest") != clotho_manifest(data):
        print("Clotho ranks are for another corpus or query set; rerun `retrieval`")
    elif saved:
        clotho_digests = _clotho_caption_digests(data["clotho"])
        for system, r in saved["systems"].items():
            if system.startswith("omnievie+") and (
                system not in clotho_digests or r.get("captions_sha256") != clotho_digests[system]
            ):
                print(f"{system}: cached Clotho ranks are stale; rerun `retrieval`")
                continue
            ranks = np.array(r["ranks"])
            rep["clotho"][system] = {
                "mrr": float(np.mean(1 / ranks)),
                "r1": float(np.mean(ranks <= 1)),
                "r10": float(np.mean(ranks <= 10)),
                "queries": len(ranks),
            }
    asr_rows = {
        path.stem: [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
        for path in sorted(RUNS.glob("asr-*.jsonl"))
    }
    for stem, rows in asr_rows.items():
        if not rows:  # a run that failed before its first utterance
            continue
        meta_path = RUNS / f"{stem}.meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        rep["asr"][stem] = {
            "preregistered": stem in ASR_PREREGISTERED,
            "rtf_after_first": sum(r["seconds"] for r in rows[1:])
            / sum(r["audio_seconds"] for r in rows[1:])
            if len(rows) > 1
            else None,
            "wer_vs_baseline": paired_bootstrap_wer(rows, asr_rows[ASR_BASELINE], seed=SEED)
            if stem != ASR_BASELINE and asr_rows.get(ASR_BASELINE)
            else None,
            "utterances": len(rows),
            "wer": sum(r["errors"] for r in rows) / sum(r["ref_words"] for r in rows),
            "rtf": sum(r["seconds"] for r in rows) / sum(r["audio_seconds"] for r in rows),
            "timestamps_monotonic": float(np.mean([r["timestamps_monotonic"] for r in rows])),
            "timestamps_in_range": float(np.mean([r["timestamps_in_range"] for r in rows])),
            "language_en": float(np.mean([r["language"] == "en" for r in rows])),
            **meta,
            "peak_process_vram_mib": asr_peak_vram_mib(rows, meta),
        }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    out.with_suffix(".md").write_text(render_markdown(rep, data), encoding="utf-8")
    print(out.with_suffix(".md").read_text())


def render_markdown(rep: dict[str, Any], data: dict[str, Any]) -> str:
    n = Counter(c["dataset"] for c in data["attributes"])
    lines = [
        "# Live GPU audio bakeoff (`media-index#3`)",
        "",
        f"Attribute clips: {n['crema-d']} CREMA-D and {n['ravdess']} RAVDESS speech clips, "
        "balanced by emotion and sex. Free-text captions are scored by their first gender word "
        "and first non-negated emotion word (`evals/audio_lexicon.py`); ParaSpeechCLAP is scored "
        "by zero-shot argmax over the same label sets. Primary = mean over both datasets of "
        "(gender balanced accuracy + emotion balanced accuracy) / 2. Chance: gender 0.50, "
        "emotion 0.167 (CREMA-D) and 0.125 (RAVDESS).",
        "",
        "| Captioner | Primary | Δ vs MOSS-4B [95% CI] | CREMA-D gender / emotion | "
        "RAVDESS gender / emotion | Emotion coverage | Age / accent mentioned | "
        "RTF (Clotho) | Peak VRAM MiB | Errors |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in sorted(rep["captioners"].items(), key=lambda kv: -kv[1]["primary"]):
        c, r = s["crema-d"], s["ravdess"]
        d = s.get("vs_moss_4b")
        delta = f"{d['diff']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]" if d else "ref"
        vram = s["peak_vram_mib"]
        lines.append(
            f"| `{name}` | **{s['primary']:.3f}** | {delta} | "
            f"{c['gender_balanced_acc']:.3f} / {c['emotion_balanced_acc']:.3f} | "
            f"{r['gender_balanced_acc']:.3f} / {r['emotion_balanced_acc']:.3f} | "
            f"{(c['emotion_coverage'] + r['emotion_coverage']) / 2:.2f} | "
            f"{(c['age_mention'] + r['age_mention']) / 2:.2f} / "
            f"{(c['accent_mention'] + r['accent_mention']) / 2:.2f} | "
            f"{s['rtf'].get('clotho', float('nan')):.3f} | "
            f"{vram if vram is not None else 'n/a'} | {s['errors']} |"
        )
    if rep["clotho"]:
        lines += [
            "",
            "## Clotho text -> audio retrieval "
            f"({len(data['clotho'])} clips; each query is one held-out official reference "
            "caption of its clip)",
            "",
            "| System | MRR | R@1 | R@10 |",
            "|---|---:|---:|---:|",
        ]
        for system, s in sorted(rep["clotho"].items(), key=lambda kv: -kv[1]["mrr"]):
            lines.append(f"| `{system}` | **{s['mrr']:.3f}** | {s['r1']:.3f} | {s['r10']:.3f} |")
    if rep["asr"]:
        lines += [
            "",
            f"## ASR: LibriSpeech test-clean ({len(data['asr'])} utterances)",
            "",
            f"| Configuration | WER | ΔWER vs `{ASR_BASELINE}` [95% CI] | RTF (incl. / excl. "
            "first utterance) | Timestamps monotonic / in range | Load s | Peak process VRAM MiB |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for name, s in rep["asr"].items():
            d = s.get("wer_vs_baseline")
            delta = f"{d['diff']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]" if d else "—"
            peak = s.get("peak_process_vram_mib")
            after = "—" if s["rtf_after_first"] is None else f"{s['rtf_after_first']:.4f}"
            lines.append(
                f"| `{name}`{'' if s.get('preregistered', True) else ' †'} | **{s['wer']:.4f}** "
                f"| {delta} | {s['rtf']:.4f} / {after} | "
                f"{s['timestamps_monotonic']:.2f} / {s['timestamps_in_range']:.2f} | "
                f"{s.get('load_seconds', float('nan')):.1f} | {peak if peak else '—'} |"
            )
        if not all(s.get("preregistered", True) for s in rep["asr"].values()):
            lines += [
                "",
                "† Added after the rule-4 decision (post hoc), when audio moved onto the GPU "
                "slot. Peak VRAM is the process total from nvidia-smi, CUDA context included.",
            ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    cap = sub.add_parser("caption")
    cap.add_argument(
        "--model", choices=[c for c in CAPTIONERS if c != "qwen3-omni-captioner"], required=True
    )
    asr = sub.add_parser("asr")
    asr.add_argument("--model", default="large-v3")
    asr.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    asr.add_argument("--compute-type", default="float16")
    ret = sub.add_parser("retrieval")
    ret.add_argument("--gdn-kernel", choices=("torch", "fla"), default="torch")
    native = sub.add_parser("native-ovis", help="Rerun only corrected Ovis on original Clotho")
    native.add_argument("--run-dir", type=Path, required=True)
    native.add_argument("--nsynth-run-dir", type=Path, required=True)
    rep = sub.add_parser("report")
    rep.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.cmd == "build":
        build()
    elif args.cmd == "caption":
        caption_clips(args.model)
    elif args.cmd == "asr":
        run_asr(args.model, args.device, args.compute_type)
    elif args.cmd == "retrieval":
        retrieval(args.gdn_kernel)
    elif args.cmd == "native-ovis":
        from evals.ovis_nsynth import require_pass

        try:
            require_pass(args.nsynth_run_dir)
        except ValueError as exc:
            parser.error(str(exc))
        ranks = np.array(native_ovis_retrieval(load_dataset(), args.run_dir))
        print(
            f"Ovis native Clotho ({len(ranks)} queries): MRR {np.mean(1 / ranks):.3f} "
            f"R@1 {np.mean(ranks == 1):.3f} R@10 {np.mean(ranks <= 10):.3f}"
        )
    else:
        report(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
