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
import json
import random
import re
import sys
import tarfile
import time
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
for _p in (str(_HERE), str(_REPO / "src")):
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

PUBLIC = Path.home() / ".cache" / "media-index" / "evals" / "public"
ROOT = Path.home() / ".cache" / "media-index" / "evals" / "audio-bakeoff-v1"
RUNS = Path.home() / ".cache" / "media-index" / "evals" / "runs" / "audio-bakeoff-v1"
MOSS_SRC = Path.home() / ".cache" / "media-index" / "src" / "MOSS-Audio"
CLAP_SRC = Path.home() / ".cache" / "media-index" / "src" / "paraspeechclap"
SEED = 20261204
PER_EMOTION = {"crema-d": 40, "ravdess": 24}
CLOTHO_CLIPS = 300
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


def _split_captions(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text) if s.strip()]


def _clotho(rng: random.Random) -> list[dict[str, Any]]:
    import polars as pl

    out_dir = ROOT / "clotho"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pl.read_parquet(PUBLIC / "clotho" / "data" / "*.parquet")
    rows = sorted(df.iter_rows(named=True), key=lambda r: r["index"])
    picked = rng.sample(rows, CLOTHO_CLIPS)
    out = []
    for r in picked:
        cid = r["index"].rsplit("_", 1)[-1]
        dest = out_dir / f"{cid}.wav"
        if not dest.exists():
            dest.write_bytes(r["audio"]["bytes"])
        captions = _split_captions(r["text"])
        out.append(
            {
                "id": f"clotho:{cid}",
                "path": str(dest),
                "dataset": "clotho",
                "query": rng.choice(captions),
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


class MossCaptioner:
    def __init__(self, size: str) -> None:
        self.name = f"moss-{size.lower()}"
        self.model_id = f"OpenMOSS-Team/MOSS-Audio-{size}-Instruct"

    def load(self) -> None:
        import torch
        from huggingface_hub import snapshot_download

        sys.path.insert(0, str(MOSS_SRC))
        from src.modeling_moss_audio import MossAudioModel  # type: ignore[import-not-found]
        from src.processing_moss_audio import (  # type: ignore[import-not-found]
            MossAudioProcessor,
        )

        root = snapshot_download(self.model_id)
        self.model = MossAudioModel.from_pretrained(
            root, trust_remote_code=True, dtype=torch.bfloat16, device_map="cuda:0"
        ).eval()
        self.proc = MossAudioProcessor.from_pretrained(
            root, trust_remote_code=True, enable_time_marker=True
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
                **inp, max_new_tokens=512, do_sample=False, num_beams=1, use_cache=True
            )
        new = out[0, inp["input_ids"].shape[1] :]
        return {
            "caption": self.proc.decode(new, skip_special_tokens=True).strip(),
            "new_tokens": int(new.shape[0]),
        }


CLAP_TEMPLATE = "A person is speaking in a {} style."
CLAP_GENDER = {"female": "A woman is speaking.", "male": "A man is speaking."}
# Emotion labels -> ParaSpeechCLAP's trained situational tags (``neutral`` and ``surprised``
# are not in its vocabulary and run zero-shot through the same template).
CLAP_EMOTION = {
    "anger": "angry",
    "disgust": "disgusted",
    "fear": "scared",
    "happy": "happy",
    "neutral": "neutral",
    "sad": "saddened",
    "calm": "calm",
    "surprise": "surprised",
}
CLAP_INTRINSIC = (
    "shrill",
    "nasal",
    "deep",
    "silky",
    "husky",
    "raspy",
    "guttural",
    "vocal-fry",
    "crisp",
    "slurred",
    "stammering",
    "flowing",
    "punctuated",
    "hesitant",
    "singsong",
    "monotonous",
    "booming",
    "authoritative",
    "loud",
    "soft",
)


class ClapTagger:
    """ParaSpeechCLAP-Combined zero-shot tags rendered as a short caption."""

    name = "paraspeechclap"

    def load(self) -> None:
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer, Wav2Vec2FeatureExtractor

        sys.path.insert(0, str(CLAP_SRC))
        from paraspeechclap.model import CLAP  # type: ignore[import-not-found]

        speech, text = "microsoft/wavlm-large", "ibm-granite/granite-embedding-278m-multilingual"
        self.model = CLAP(speech_name=speech, text_name=text, embedding_dim=768).float()
        ckpt = hf_hub_download("ajd12342/paraspeechclap-combined", "slap-combined.pth.tar")
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        state = state.get("state_dict", state) if isinstance(state, dict) else state
        missing, _unexpected = self.model.load_state_dict(state, strict=False)
        if missing:
            raise RuntimeError(
                f"ParaSpeechCLAP checkpoint missing {len(missing)} keys: {missing[:5]}"
            )
        self.model.cuda().eval()
        self.fe = Wav2Vec2FeatureExtractor.from_pretrained(speech)
        self.tok = AutoTokenizer.from_pretrained(text)
        prompts = {
            **{f"gender:{k}": v for k, v in CLAP_GENDER.items()},
            **{f"emotion:{k}": CLAP_TEMPLATE.format(v) for k, v in CLAP_EMOTION.items()},
            **{f"style:{t}": CLAP_TEMPLATE.format(t) for t in CLAP_INTRINSIC},
        }
        self.keys = list(prompts)
        with torch.inference_mode():
            t = self.tok(
                list(prompts.values()), padding="longest", truncation=True, return_tensors="pt"
            ).to("cuda")
            self.text_emb = self.model.get_text_embedding(t, normalize=True)

    def caption(self, wav: np.ndarray) -> dict[str, Any]:
        import torch

        x = self.fe(
            wav, sampling_rate=16000, return_tensors="pt", padding="do_not_pad"
        ).input_values.to("cuda")
        with torch.inference_mode():
            a = self.model.get_audio_embedding(x, normalize=True)
        scores = dict(zip(self.keys, (a @ self.text_emb.T).squeeze(0).tolist(), strict=True))

        def top(prefix: str, allowed: Iterable[str] | None = None) -> str:
            cands = {k.split(":", 1)[1]: v for k, v in scores.items() if k.startswith(prefix)}
            if allowed is not None:
                cands = {k: v for k, v in cands.items() if k in set(allowed)}
            return max(cands, key=lambda k: (cands[k], k))

        styles = sorted((k for k in scores if k.startswith("style:")), key=lambda k: -scores[k])
        gender = top("gender:")
        emotion = top("emotion:")
        caption = (
            f"A {gender} voice in a {CLAP_EMOTION[emotion]} style; "
            + ", ".join(s.split(":", 1)[1] for s in styles[:3])
            + "."
        )
        return {
            "caption": caption,
            "scores": scores,
            "gender": gender,
            "emotion": {ds: top("emotion:", labels) for ds, labels in DATASET_EMOTIONS.items()},
        }


def make_captioner(name: str) -> Any:
    if name == "deterministic":
        return DeterministicCaptioner()
    if name in ("moss-4b", "moss-8b"):
        return MossCaptioner(name.split("-")[1].upper())
    if name == "paraspeechclap":
        return ClapTagger()
    raise ValueError(f"{name!r} runs elsewhere (qwen3-omni-captioner: audio_captioner_vllm.py)")


def caption_clips(name: str) -> None:
    import torch

    data = load_dataset()
    clips = data["attributes"] + data["clotho"]
    sink = JsonlSink(RUNS / f"captions-{name}.jsonl")
    todo = [c for c in clips if c["id"] not in sink.done]
    stats_path = RUNS / f"stats-{name}.json"
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else {"runs": []}
    if not todo:
        print(f"[{name}] all {len(clips)} clips captioned")
        return
    cap = make_captioner(name)
    t0 = time.perf_counter()
    cap.load()
    load_s = time.perf_counter() - t0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    run = {
        "load_seconds": round(load_s, 2),
        "clips": 0,
        "audio_seconds": {},
        "compute_seconds": {},
        "errors": [],
    }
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
        round(torch.cuda.max_memory_allocated() / 2**20, 1) if torch.cuda.is_available() else 0.0
    )
    stats["runs"].append(run)
    stats_path.write_text(json.dumps(stats, indent=1), encoding="utf-8")
    sink.close()
    print(
        f"[{name}] done {run['clips']} clips, errors {len(run['errors'])}, "
        f"peak {run['peak_vram_mib']} MiB"
    )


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


def run_asr(model_size: str, device: str, compute_type: str) -> None:
    from media_index.audio import FasterWhisperAsrBackend, compute_deterministic_features

    data = load_dataset()
    name = f"asr-{model_size}-{device}-{compute_type}"
    sink = JsonlSink(RUNS / f"{name}.jsonl")
    backend = FasterWhisperAsrBackend(model_size, device=device, compute_type=compute_type)
    t0 = time.perf_counter()
    backend._ensure_loaded()
    load_s = time.perf_counter() - t0
    for utt in data["asr"]:
        if utt["id"] in sink.done:
            continue
        wav = decode(utt["path"])
        t = time.perf_counter()
        res = backend.transcribe(wav)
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
                "pauses": list(feats.pauses_sec),
                "wpm": feats.speaking_rate_wpm,
            }
        )
    sink.close()
    (RUNS / f"{name}.meta.json").write_text(json.dumps({"load_seconds": round(load_s, 2)}))
    rows = list(sink.done.values())
    print(
        f"[{name}] WER {sum(r['errors'] for r in rows) / sum(r['ref_words'] for r in rows):.4f}"
        f" RTF {sum(r['seconds'] for r in rows) / sum(r['audio_seconds'] for r in rows):.4f}"
    )


# --------------------------------------------------------------------------- Clotho retrieval


def _ranks(scores: np.ndarray) -> list[int]:
    """1-based rank of the diagonal (query i's own clip) in each row, ties counted against."""
    return [
        int((row > row[i]).sum() + (row[np.arange(row.size) != i] == row[i]).sum()) + 1
        for i, row in enumerate(scores)
    ]


def retrieval(gdn_kernel: str = "torch") -> None:
    if gdn_kernel == "torch":
        sys.modules["fla"] = None  # type: ignore[assignment]
    from bakeoff_encoders import OvisOmniEncoder

    from media_index.audio import compute_deterministic_features, format_audio_window_document
    from media_index.multivector import gated_noise_floor_maxsim
    from media_index.omnievie_backend import OmniEVIE4BBackend

    data = load_dataset()
    clips = data["clotho"]
    queries = [c["query"] for c in clips]
    wavs = [decode(c["path"]) for c in clips]
    feats = [compute_deterministic_features(w, 16000) for w in wavs]
    out_path = RUNS / "clotho-retrieval.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else {}

    docs_by_system: dict[str, list[str]] = {}
    for name in CAPTIONERS:
        path = RUNS / f"captions-{name}.jsonl"
        if not path.exists():
            continue
        caps = {r["id"]: r["caption"] for r in map(json.loads, path.read_text().splitlines())}
        if not all(c["id"] in caps for c in clips):
            print(f"skip {name}: not every Clotho clip is captioned")
            continue
        docs_by_system[f"omnievie+{name}"] = [
            format_audio_window_document(transcript="", features=f, caption=caps[c["id"]])
            for c, f in zip(clips, feats, strict=True)
        ]
    todo = [s for s in docs_by_system if s not in results]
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
                results[system] = {"ranks": _ranks(scores)}
                out_path.write_text(json.dumps(results), encoding="utf-8")
        finally:
            backend.unload_gpu()
    if "ovis-native-audio" not in results:
        enc = OvisOmniEncoder()
        enc.load()
        try:
            docs = []
            for start in range(0, len(wavs), 4):
                docs += enc.encode_chunk("audio_native", wavs[start : start + 4])
            q = np.stack(enc.encode_queries(queries))
            results["ovis-native-audio"] = {"ranks": _ranks(q @ np.stack(docs).T)}
            out_path.write_text(json.dumps(results), encoding="utf-8")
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
    rows = {r["id"]: r for r in map(json.loads, path.read_text().splitlines())}
    out: dict[str, Any] = {}
    per_clip: dict[str, list[float]] = {}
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
        per_clip[ds] = [
            0.5 * ((g == gt) + (e == et))
            for g, gt, e, et in zip(g_pred, g_true, e_pred, e_true, strict=True)
        ]
    out["primary"] = float(
        np.mean(
            [
                0.5 * (out[ds]["gender_balanced_acc"] + out[ds]["emotion_balanced_acc"])
                for ds in ("crema-d", "ravdess")
            ]
        )
    )
    out["_per_clip"] = per_clip
    return out


def paired_bootstrap(a: np.ndarray, b: np.ndarray, *, seed: int = 0) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    d = a - b
    boots = d[rng.integers(0, d.size, size=(N_BOOT, d.size))].mean(axis=1)
    return {
        "diff": float(d.mean()),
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
        stats = json.loads(stats_path.read_text()) if stats_path.exists() else {"runs": []}
        if scores is None:
            continue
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
            a = np.concatenate([s["_per_clip"][ds] for ds in ("crema-d", "ravdess")])
            b = np.concatenate([ref["_per_clip"][ds] for ds in ("crema-d", "ravdess")])
            s["vs_moss_4b"] = paired_bootstrap(a, b)
    for s in rep["captioners"].values():
        s.pop("_per_clip")
    clotho_path = RUNS / "clotho-retrieval.json"
    if clotho_path.exists():
        for system, r in json.loads(clotho_path.read_text()).items():
            ranks = np.array(r["ranks"])
            rep["clotho"][system] = {
                "mrr": float(np.mean(1 / ranks)),
                "r1": float(np.mean(ranks <= 1)),
                "r10": float(np.mean(ranks <= 10)),
                "queries": len(ranks),
            }
    for path in sorted(RUNS.glob("asr-*.jsonl")):
        rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
        meta_path = path.with_suffix(".meta.json")
        rep["asr"][path.stem] = {
            "utterances": len(rows),
            "wer": sum(r["errors"] for r in rows) / sum(r["ref_words"] for r in rows),
            "rtf": sum(r["seconds"] for r in rows) / sum(r["audio_seconds"] for r in rows),
            "timestamps_monotonic": float(np.mean([r["timestamps_monotonic"] for r in rows])),
            "timestamps_in_range": float(np.mean([r["timestamps_in_range"] for r in rows])),
            "language_en": float(np.mean([r["language"] == "en" for r in rows])),
            **(json.loads(meta_path.read_text()) if meta_path.exists() else {}),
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
            f"({len(data['clotho'])} clips, one held-out reference caption per clip)",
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
            "| Configuration | WER | RTF | Timestamps monotonic / in range | Load s |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, s in rep["asr"].items():
            lines.append(
                f"| `{name}` | **{s['wer']:.4f}** | {s['rtf']:.4f} | "
                f"{s['timestamps_monotonic']:.2f} / {s['timestamps_in_range']:.2f} | "
                f"{s.get('load_seconds', float('nan')):.1f} |"
            )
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
    asr.add_argument("--device", default="cuda")
    asr.add_argument("--compute-type", default="float16")
    ret = sub.add_parser("retrieval")
    ret.add_argument("--gdn-kernel", choices=("torch", "fla"), default="torch")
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
    else:
        report(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
