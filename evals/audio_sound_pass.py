"""Pre-registered evaluation for the ``media-index#16`` additive sound-description pass.

Reads the ``media-index#3`` public audio bakeoff dataset and cached captions read-only under
``~/.cache/media-index/evals/audio-bakeoff-v1`` and ``runs/audio-bakeoff-v1``, writes all new
run artifacts under ``~/.cache/media-index/evals/runs/audio-sound-pass-v1``, and records the
final comparison under ``evals/results/audio_sound_pass_v1.{json,md}``.

Protocol pre-registered in ``evals/README.md`` before any measurement run.

Usage (inside the GPU eval venv, serialized with host GPU lock)::

    HF_HUB_OFFLINE=1 python evals/audio_sound_pass.py retrieval
    HF_HUB_OFFLINE=1 python evals/audio_sound_pass.py verify-prod
    HF_HUB_OFFLINE=1 python evals/audio_sound_pass.py heldout
    python evals/audio_sound_pass.py report --out evals/results/audio_sound_pass_v1
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

# Bound CPU thread usage for analysis/eval per shared-host hygiene.
for _env_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_env_var, "4")

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
for _p in (str(_HERE), str(_REPO / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from audio_bakeoff import (  # noqa: E402
    CLOTHO_SHARDS,
    PUBLIC,
    SEED,
    JsonlSink,
    _ProcessVramPeak,
    _ranks,
    balanced_accuracy,
    clotho_manifest,
    decode,
    load_dataset,
    official_clotho_captions,
)
from audio_bakeoff import (  # noqa: E402
    RUNS as BAKEOFF_RUNS,
)
from audio_lexicon import (  # noqa: E402
    ACCENT_WORDS,
    AGE_WORDS,
    DATASET_EMOTIONS,
    first_emotion,
    first_gender,
    mentions,
)

from media_index.audio import (  # noqa: E402
    compute_deterministic_features,
    decode_audio_mono_16k,
    format_audio_window_document,
)
from media_index.backend import DOCUMENT_TEXT_INSTRUCTION  # noqa: E402
from media_index.sound_captioners import (  # noqa: E402
    MOSS_4B_MODEL_ID,
    MOSS_AUDIO_PROMPT,
    combine_voice_and_sound_caption,
)
from media_index.transformers_backend import QWEN3_VL_QUERY_INSTRUCTION  # noqa: E402

SOUND_PASS_RUNS = Path.home() / ".cache" / "media-index" / "evals" / "runs" / "audio-sound-pass-v1"
HELDOUT_DIR = SOUND_PASS_RUNS / "heldout-clotho"
N_BOOT = 10_000

BASE_CAPTIONERS = ("deterministic", "paraspeechclap", "moss-4b", "moss-8b", "qwen3-omni-captioner")
COMBINED_SPECS: tuple[tuple[str, str, str], ...] = (
    ("paraspeechclap+moss-4b", "paraspeechclap", "moss-4b"),
    ("paraspeechclap+moss-8b", "paraspeechclap", "moss-8b"),
    ("paraspeechclap+qwen3-omni-captioner", "paraspeechclap", "qwen3-omni-captioner"),
)
ALL_SYSTEMS = (
    "deterministic",
    "paraspeechclap",
    "moss-4b",
    "paraspeechclap+moss-4b",
    "moss-8b",
    "paraspeechclap+moss-8b",
    "qwen3-omni-captioner",
    "paraspeechclap+qwen3-omni-captioner",
)

# Pre-registered attribute prompts for dense-space zero-shot preservation scoring.
ATTR_GENDER_PROMPTS: dict[str, str] = {
    "female": "A female voice is speaking.",
    "male": "A male voice is speaking.",
}
ATTR_EMOTION_PROMPTS: dict[str, str] = {
    "anger": "A speaker with an angry tone.",
    "disgust": "A speaker with a disgusted tone.",
    "fear": "A speaker with a fearful or scared tone.",
    "happy": "A speaker with a happy or joyful tone.",
    "neutral": "A speaker with a neutral or matter-of-fact tone.",
    "sad": "A speaker with a sad or saddened tone.",
    "calm": "A speaker with a calm or relaxed tone.",
    "surprise": "A speaker with a surprised tone.",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_head() -> str:
    proc = subprocess.run(
        ["git", "-C", str(_REPO), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def _load_cached_captions() -> dict[str, dict[str, dict[str, Any]]]:
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for name in BASE_CAPTIONERS:
        path = BAKEOFF_RUNS / f"captions-{name}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"Missing cached bakeoff captions: {path}")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        out[name] = {r["id"]: r for r in rows}
    return out


def _system_captions(
    cached: dict[str, dict[str, dict[str, Any]]],
    clip_ids: list[str],
) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for name in BASE_CAPTIONERS:
        out[name] = {cid: str(cached[name][cid]["caption"]) for cid in clip_ids}
    for comb_name, voice_name, sound_name in COMBINED_SPECS:
        out[comb_name] = {
            cid: combine_voice_and_sound_caption(
                str(cached[voice_name][cid]["caption"]),
                str(cached[sound_name][cid]["caption"]),
            )
            for cid in clip_ids
        }
    return out


def _clotho_all_official_captions(data: dict[str, Any]) -> dict[str, list[str]]:
    """Map Clotho clip id -> its 5 official v2.1 validation captions."""
    import polars as pl

    official = official_clotho_captions()
    df = pl.concat([pl.read_parquet(PUBLIC / "clotho" / "data" / name) for name in CLOTHO_SHARDS])
    by_cid: dict[str, list[str]] = {}
    for r in df.iter_rows(named=True):
        cid = "clotho:" + r["index"].rsplit("_", 1)[-1]
        by_cid[cid] = official[" ".join(r["text"].split())]
    return {c["id"]: by_cid[c["id"]] for c in data["clotho"]}


def _actor_id(clip: dict[str, Any]) -> str:
    cid = str(clip["id"])
    if clip["dataset"] == "crema-d":
        return "crema-d:" + cid.split(":", 1)[1].split("_", 1)[0]
    return "ravdess:" + cid.rsplit("-", 1)[-1]


def _device_vram_used_mib() -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return int(out.splitlines()[0]) if out else 0


def _process_vram_used_mib(pid: int) -> int:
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
    for line in out.splitlines():
        p, _, mib = line.partition(", ")
        if p.strip() == str(pid):
            return int(mib)
    return 0


def _other_gpu_pids(my_pid: int) -> list[dict[str, Any]]:
    out = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    others: list[dict[str, Any]] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and parts[0].isdigit() and int(parts[0]) != my_pid:
            others.append({"pid": int(parts[0]), "name": parts[1], "used_mib": int(parts[2])})
    return others


def _dmesg_xid_count() -> int | None:
    proc = subprocess.run(
        ["dmesg", "-T"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return sum(1 for line in proc.stdout.splitlines() if "NVRM: Xid" in line)


class _ContentionMonitor:
    """Polls competing GPU compute processes and GPU util during timed runs."""

    def __init__(self, interval_s: float = 0.2) -> None:
        self._pid = os.getpid()
        self._interval = interval_s
        self._stop = threading.Event()
        self.other_compute_seen: list[list[dict[str, Any]]] = []
        self.gpu_utils: list[int] = []
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            others = _other_gpu_pids(self._pid)
            non_gui = [
                o for o in others if "t3code" not in o["name"] and "chromium" not in o["name"]
            ]
            if non_gui:
                self.other_compute_seen.append(non_gui)
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip()
            if out and out.splitlines()[0].strip().isdigit():
                self.gpu_utils.append(int(out.splitlines()[0].strip()))

    def __enter__(self) -> _ContentionMonitor:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()


# --------------------------------------------------------------------------- retrieval


def run_retrieval(gdn_kernel: str = "torch") -> None:
    import torch

    from media_index.transformers_backend import TransformersLayoutBackend

    SOUND_PASS_RUNS.mkdir(parents=True, exist_ok=True)
    data = load_dataset()
    cached = _load_cached_captions()
    clotho_clips = data["clotho"]
    attr_clips = data["attributes"]
    all_clip_ids = [c["id"] for c in clotho_clips + attr_clips]
    caps_by_sys = _system_captions(cached, all_clip_ids)
    manifest = clotho_manifest(data)

    clotho_feats = [compute_deterministic_features(decode(c["path"]), 16000) for c in clotho_clips]
    attr_feats = [compute_deterministic_features(decode(c["path"]), 16000) for c in attr_clips]

    clotho_docs_by_sys: dict[str, list[str]] = {
        sys_name: [
            format_audio_window_document(
                transcript="", features=f, caption=caps_by_sys[sys_name][c["id"]]
            )
            for c, f in zip(clotho_clips, clotho_feats, strict=True)
        ]
        for sys_name in ALL_SYSTEMS
    }
    attr_docs_by_sys: dict[str, list[str]] = {
        sys_name: [
            format_audio_window_document(
                transcript="", features=f, caption=caps_by_sys[sys_name][c["id"]]
            )
            for c, f in zip(attr_clips, attr_feats, strict=True)
        ]
        for sys_name in ALL_SYSTEMS
    }

    # --- 1. Production Qwen3-VL-Embedding-2B (Clotho primary + all-5 + symmetric + dense attrs) ---
    qwen_path = SOUND_PASS_RUNS / "qwen3-vl-eval.json"
    saved_qwen = json.loads(qwen_path.read_text(encoding="utf-8")) if qwen_path.exists() else {}
    if saved_qwen.get("manifest") != manifest:
        saved_qwen = {
            "manifest": manifest,
            "model_id": "Qwen/Qwen3-VL-Embedding-2B",
            "doc_instruction": DOCUMENT_TEXT_INSTRUCTION,
            "query_instruction": QWEN3_VL_QUERY_INSTRUCTION,
            "systems": {},
            "systems_all5": {},
            "systems_symmetric_query": {},
            "dense_attributes": {},
            "token_stats": {},
        }

    def save_qwen() -> None:
        qwen_path.write_text(json.dumps(saved_qwen, indent=1), encoding="utf-8")

    missing_qwen = [
        s
        for s in ALL_SYSTEMS
        if s not in saved_qwen["systems"]
        or s not in saved_qwen["systems_all5"]
        or s not in saved_qwen["systems_symmetric_query"]
        or s not in saved_qwen["dense_attributes"]
    ]
    if missing_qwen:
        backend = TransformersLayoutBackend(
            model_id="Qwen/Qwen3-VL-Embedding-2B",
            local_files_only=True,
        )
        try:
            targets = list(range(len(clotho_clips)))
            queries_primary = [c["query"] for c in clotho_clips]
            all5_map = _clotho_all_official_captions(data)
            queries_all5: list[str] = []
            targets_all5: list[int] = []
            for idx, c in enumerate(clotho_clips):
                for q in all5_map[c["id"]]:
                    queries_all5.append(q)
                    targets_all5.append(idx)

            q_primary_vecs = backend.encode_texts(
                queries_primary, instruction=QWEN3_VL_QUERY_INSTRUCTION, device="gpu"
            )
            q_sym_vecs = backend.encode_texts(
                queries_primary, instruction=DOCUMENT_TEXT_INSTRUCTION, device="gpu"
            )
            q_all5_vecs = backend.encode_texts(
                queries_all5, instruction=QWEN3_VL_QUERY_INSTRUCTION, device="gpu"
            )

            gender_keys = list(ATTR_GENDER_PROMPTS)
            gender_q_vecs = backend.encode_texts(
                [ATTR_GENDER_PROMPTS[k] for k in gender_keys],
                instruction=QWEN3_VL_QUERY_INSTRUCTION,
                device="gpu",
            )
            emo_keys = list(ATTR_EMOTION_PROMPTS)
            emo_q_vecs = backend.encode_texts(
                [ATTR_EMOTION_PROMPTS[k] for k in emo_keys],
                instruction=QWEN3_VL_QUERY_INSTRUCTION,
                device="gpu",
            )

            # Access loaded tokenizer for exact truncation verification.
            tok = backend._get_processor().tokenizer

            for sys_name in missing_qwen:
                c_docs = clotho_docs_by_sys[sys_name]
                # Measure exact token length under production formatting.
                doc_lens = [
                    len(tok.encode(d, add_special_tokens=True))
                    for d in c_docs + attr_docs_by_sys[sys_name]
                ]
                saved_qwen["token_stats"][sys_name] = {
                    "max_doc_tokens": max(doc_lens),
                    "p95_doc_tokens": int(np.percentile(doc_lens, 95)),
                    "truncated_at_2048": sum(1 for n in doc_lens if n > 2048),
                }

                c_vecs = backend.encode_texts(
                    c_docs, instruction=DOCUMENT_TEXT_INSTRUCTION, device="gpu"
                )
                saved_qwen["systems"][sys_name] = {
                    "ranks": _ranks(q_primary_vecs @ c_vecs.T, targets)
                }
                saved_qwen["systems_symmetric_query"][sys_name] = {
                    "ranks": _ranks(q_sym_vecs @ c_vecs.T, targets)
                }
                saved_qwen["systems_all5"][sys_name] = {
                    "ranks": _ranks(q_all5_vecs @ c_vecs.T, targets_all5),
                    "targets": targets_all5,
                }

                # Dense-space attribute scoring on CREMA-D + RAVDESS.
                a_vecs = backend.encode_texts(
                    attr_docs_by_sys[sys_name],
                    instruction=DOCUMENT_TEXT_INSTRUCTION,
                    device="gpu",
                )
                g_sims = a_vecs @ gender_q_vecs.T
                e_sims = a_vecs @ emo_q_vecs.T
                g_preds = [gender_keys[int(np.argmax(row))] for row in g_sims]
                e_preds: list[str] = []
                for clip, row in zip(attr_clips, e_sims, strict=True):
                    allowed = DATASET_EMOTIONS[clip["dataset"]]
                    best_k = max(allowed, key=lambda k: float(row[emo_keys.index(k)]))
                    e_preds.append(best_k)
                saved_qwen["dense_attributes"][sys_name] = {
                    "gender_pred": g_preds,
                    "emotion_pred": e_preds,
                }
                save_qwen()
                ranks = np.array(saved_qwen["systems"][sys_name]["ranks"])
                print(
                    f"[qwen3-vl] {sys_name}: MRR={np.mean(1 / ranks):.3f} "
                    f"R@1={np.mean(ranks <= 1):.3f} R@10={np.mean(ranks <= 10):.3f}",
                    flush=True,
                )
        finally:
            backend.unload_gpu()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # --- 2. OmniEVIE-4B continuity cross-check ---
    omni_path = SOUND_PASS_RUNS / "omnievie-clotho.json"
    saved_omni = json.loads(omni_path.read_text(encoding="utf-8")) if omni_path.exists() else {}
    if saved_omni.get("manifest") != manifest:
        saved_omni = {"manifest": manifest, "systems": {}}

    def save_omni() -> None:
        omni_path.write_text(json.dumps(saved_omni, indent=1), encoding="utf-8")

    missing_omni = [s for s in ALL_SYSTEMS if s not in saved_omni["systems"]]
    if missing_omni:
        if gdn_kernel == "torch":
            sys.modules["fla"] = None  # type: ignore[assignment]
        from media_index.multivector import gated_noise_floor_maxsim
        from media_index.omnievie_backend import OmniEVIE4BBackend

        targets = list(range(len(clotho_clips)))
        queries_primary = [c["query"] for c in clotho_clips]
        omni = OmniEVIE4BBackend()
        try:
            encoded = [omni.encode_query_with_weights(q) for q in queries_primary]
            for sys_name in missing_omni:
                recs = omni.encode_texts_multi_vector(clotho_docs_by_sys[sys_name])
                cents = [r.dequantized_centroids() for r in recs]
                scores = np.array(
                    [
                        [gated_noise_floor_maxsim(q.vectors, q.weights, d) for d in cents]
                        for q in encoded
                    ]
                )
                saved_omni["systems"][sys_name] = {"ranks": _ranks(scores, targets)}
                save_omni()
                ranks = np.array(saved_omni["systems"][sys_name]["ranks"])
                print(
                    f"[omnievie] {sys_name}: MRR={np.mean(1 / ranks):.3f} "
                    f"R@1={np.mean(ranks <= 1):.3f} R@10={np.mean(ranks <= 10):.3f}",
                    flush=True,
                )
        finally:
            omni.unload_gpu()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


# --------------------------------------------------------------------------- verify-prod


def _select_stratified_16(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Deterministically pick 16 clips: 2 longest Clotho + 6 Clotho + 4 CREMA-D + 4 RAVDESS."""
    rng = random.Random(SEED)
    clotho_sorted = sorted(
        data["clotho"], key=lambda c: (-float(c.get("duration_sec", 0.0)), c["id"])
    )
    longest_2 = clotho_sorted[:2]
    rest_clotho = sorted(clotho_sorted[2:], key=lambda c: c["id"])
    other_6 = rng.sample(rest_clotho, 6)
    crema = sorted(
        [c for c in data["attributes"] if c["dataset"] == "crema-d"],
        key=lambda c: c["id"],
    )
    rav = sorted(
        [c for c in data["attributes"] if c["dataset"] == "ravdess"],
        key=lambda c: c["id"],
    )
    return longest_2 + other_6 + rng.sample(crema, 4) + rng.sample(rav, 4)


def run_verify_prod() -> None:
    import torch
    import transformers

    from media_index.audio import (
        AudioPipelineOptions,
        FasterWhisperAsrBackend,
        process_audio_samples,
    )
    from media_index.audio_captioners import ParaSpeechClapCaptioner
    from media_index.sound_captioners import CompositeAudioCaptioner, MossAudio4BCaptioner
    from media_index.transformers_backend import TransformersLayoutBackend

    SOUND_PASS_RUNS.mkdir(parents=True, exist_ok=True)
    data = load_dataset()
    cached = _load_cached_captions()
    clips = _select_stratified_16(data)
    pid = os.getpid()

    xid_before = _dmesg_xid_count()
    # Initialize CUDA context first so we know baseline CUDA-context process footprint.
    _ = torch.zeros(1, device="cuda")
    torch.cuda.synchronize()
    ctx_mib = _process_vram_used_mib(pid)

    result: dict[str, Any] = {
        "seed": SEED,
        "git_head": _git_head(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda_device": torch.cuda.get_device_name(0),
        "cuda_context_baseline_mib": ctx_mib,
        "clips": [c["id"] for c in clips],
        "xid_before": xid_before,
        "errors": [],
    }

    # --- Step A: Single-model MOSS-4B peak VRAM + 16-clip fidelity ---
    peak_moss = _ProcessVramPeak(interval=0.05)
    torch.cuda.reset_peak_memory_stats()
    moss = MossAudio4BCaptioner(local_files_only=True)
    t_load0 = time.perf_counter()
    moss.warm("gpu")
    torch.cuda.synchronize()
    moss_load_s = time.perf_counter() - t_load0
    assert moss.gpu_resident and next(moss._states["gpu"].model.parameters()).device.type == "cuda"

    moss_live: dict[str, dict[str, Any]] = {}
    moss_decode_prod: dict[str, str] = {}
    for idx, c in enumerate(clips):
        wav = decode(c["path"])
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        text, n_tok = moss.generate_caption(wav, device="gpu")
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        moss_live[c["id"]] = {
            "caption": text,
            "new_tokens": n_tok,
            "seconds": round(dt, 4),
            "audio_seconds": round(wav.size / 16000.0, 3),
            "exact_match_cached": text == str(cached["moss-4b"][c["id"]]["caption"]).strip(),
            "hit_token_cap": n_tok >= moss.max_new_tokens,
        }
        if idx < 4:
            wav_prod, _ = decode_audio_mono_16k(Path(c["path"]))
            text_prod, _ = moss.generate_caption(wav_prod, device="gpu")
            moss_decode_prod[c["id"]] = text_prod

    moss_proc_peak_mib = peak_moss.stop()
    moss_alloc_mib = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    moss_res_mib = round(torch.cuda.max_memory_reserved() / 2**20, 1)
    moss_delta_above_ctx_mib = max(0, moss_proc_peak_mib - ctx_mib)
    result["moss_4b_only"] = {
        "load_seconds": round(moss_load_s, 2),
        "process_peak_vram_mib": moss_proc_peak_mib,
        "delta_above_cuda_context_mib": moss_delta_above_ctx_mib,
        "recommended_peak_vram_mib_plus_15pct": int(
            round((moss_delta_above_ctx_mib * 1.15) / 256) * 256
        ),
        "torch_max_allocated_mib": moss_alloc_mib,
        "torch_max_reserved_mib": moss_res_mib,
        "empty_captions": sum(1 for r in moss_live.values() if not r["caption"]),
        "hit_token_cap_count": sum(1 for r in moss_live.values() if r["hit_token_cap"]),
        "exact_match_count": sum(1 for r in moss_live.values() if r["exact_match_cached"]),
        "total_clips": len(clips),
    }

    # --- Step B: Co-resident ParaSpeechCLAP + MOSS-4B pair VRAM & fidelity ---
    peak_pair = _ProcessVramPeak(interval=0.05)
    torch.cuda.reset_peak_memory_stats()
    clap = ParaSpeechClapCaptioner()
    clap.warm("gpu")
    composite = CompositeAudioCaptioner(clap, moss)
    clap_worst_abs = 0.0
    clap_exact_matches = 0
    combined_live: dict[str, str] = {}
    for c in clips:
        wav = decode(c["path"])
        scores = clap.scores(wav, device="gpu")
        ref_scores = cached["paraspeechclap"][c["id"]]["scores"]
        clap_worst_abs = max(
            clap_worst_abs,
            max(abs(scores[k] - ref_scores[k]) for k in ref_scores),
        )
        feats = compute_deterministic_features(wav, 16000)
        voice_cap = clap.caption(wav, 16000, feats, device="gpu")
        if voice_cap == cached["paraspeechclap"][c["id"]]["caption"]:
            clap_exact_matches += 1
        combined_live[c["id"]] = combine_voice_and_sound_caption(
            voice_cap, moss_live[c["id"]]["caption"]
        )

    # Also run one full CompositeAudioCaptioner.caption() on the longest 30 s Clotho clip so
    # both models execute back-to-back while co-resident under peak_pair sampling.
    longest_clip = clips[0]
    longest_wav = decode(longest_clip["path"])
    longest_feats = compute_deterministic_features(longest_wav, 16000)
    torch.cuda.synchronize()
    longest_combined = composite.caption(longest_wav, 16000, longest_feats, device="gpu")
    torch.cuda.synchronize()
    assert longest_combined and "Audio description:" in longest_combined

    pair_proc_peak_mib = peak_pair.stop()
    pair_alloc_mib = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    pair_res_mib = round(torch.cuda.max_memory_reserved() / 2**20, 1)
    result["pair_clap_plus_moss_4b"] = {
        "process_peak_vram_mib": pair_proc_peak_mib,
        "fits_16gib_process_peak": pair_proc_peak_mib <= 16384,
        "torch_max_allocated_mib": pair_alloc_mib,
        "torch_max_reserved_mib": pair_res_mib,
        "clap_exact_matches": clap_exact_matches,
        "clap_worst_score_abs_diff": clap_worst_abs,
        "longest_clip_id": longest_clip["id"],
        "longest_clip_duration_s": round(longest_wav.size / 16000.0, 3),
        "longest_combined_len_chars": len(longest_combined),
    }

    # --- Step C: Benchmark-checklist timed Clotho runs (warmup + 5 runs) ---
    # Representative 8 Clotho clips (same 8 from stratified 16) timed as a fixed corpus.
    clotho_8 = [c for c in clips if c["dataset"] == "clotho"]
    clotho_8_wavs = [(c["id"], decode(c["path"])) for c in clotho_8]
    clotho_8_audio_s = sum(w.size / 16000.0 for _, w in clotho_8_wavs)

    # Unreported warmup + separate limiter check (1 run on clip 0 with GPU util monitor).
    with _ContentionMonitor(interval_s=0.1) as lim_mon:
        torch.cuda.synchronize()
        _ = composite.caption(
            clotho_8_wavs[0][1],
            16000,
            compute_deterministic_features(clotho_8_wavs[0][1], 16000),
            device="gpu",
        )
        torch.cuda.synchronize()
    limiter_gpu_utils = lim_mon.gpu_utils

    timed_runs: list[dict[str, Any]] = []
    # Run 5 timed passes over the 8 Clotho clips (warmup excluded, fresh generation each run).
    # Keep total time bounded (~5 * ~18s = ~90s).
    for run_idx in range(5):
        with _ContentionMonitor(interval_s=0.25) as mon:
            tot_tokens = 0
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _, w in clotho_8_wavs:
                feats = compute_deterministic_features(w, 16000)
                _v = clap.caption(w, 16000, feats, device="gpu")
                _s, n_tok = moss.generate_caption(w, device="gpu")
                assert _v and _s
                tot_tokens += n_tok
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
        timed_runs.append(
            {
                "run": run_idx + 1,
                "wall_seconds": round(dt, 4),
                "audio_seconds": round(clotho_8_audio_s, 3),
                "rtf": round(dt / clotho_8_audio_s, 5),
                "generated_tokens": tot_tokens,
                "tokens_per_sec": round(tot_tokens / dt, 2),
                "competing_gpu_compute_samples": len(mon.other_compute_seen),
                "gpu_util_median_pct": (
                    int(statistics.median(mon.gpu_utils)) if mon.gpu_utils else None
                ),
            }
        )

    rtfs = [r["rtf"] for r in timed_runs]
    tps = [r["tokens_per_sec"] for r in timed_runs]
    result["timed_clotho_8clips"] = {
        "n_runs": len(timed_runs),
        "n_clips": len(clotho_8_wavs),
        "audio_seconds_per_run": round(clotho_8_audio_s, 3),
        "rtf_median": round(statistics.median(rtfs), 5),
        "rtf_min": min(rtfs),
        "rtf_max": max(rtfs),
        "tokens_per_sec_median": round(statistics.median(tps), 2),
        "tokens_per_sec_min": min(tps),
        "tokens_per_sec_max": max(tps),
        "limiter_profile_gpu_util_pct": (
            int(statistics.median(limiter_gpu_utils)) if limiter_gpu_utils else None
        ),
        "limiter_note": (
            "Batch-1 autoregressive KV-cache decode in MOSS-Audio-4B-Instruct (Qwen3-4B "
            "weights ~8 GB bf16; RTX 5090 ~1.79 TB/s HBM ceiling ~220 tok/s, observed "
            "median tok/s reflects Python/HF generate loop + DeepStack prefill + memory BW)."
        ),
        "runs": timed_runs,
    }

    # --- Step D: End-to-end audio-window stage breakdown (benchmark-checklist Q6) ---
    # Time one 30 s Clotho clip across decode, ASR, features, CLAP, MOSS, and Qwen3-VL embed.
    e2e_clip = longest_clip
    t_dec0 = time.perf_counter()
    e2e_wav, _ = decode_audio_mono_16k(Path(e2e_clip["path"]))
    t_dec = time.perf_counter() - t_dec0

    asr = FasterWhisperAsrBackend("small")
    asr._ensure_loaded("gpu")
    # Untimed warmup so Step D reflects steady-state GPU transcription rather than first-call init.
    _ = asr.transcribe(e2e_wav[:16000], device="gpu")
    t_asr0 = time.perf_counter()
    asr_res = asr.transcribe(e2e_wav, device="gpu")
    t_asr = time.perf_counter() - t_asr0

    t_feat0 = time.perf_counter()
    e2e_feats = compute_deterministic_features(e2e_wav, 16000, asr_result=asr_res)
    t_feat = time.perf_counter() - t_feat0

    torch.cuda.synchronize()
    t_clap0 = time.perf_counter()
    e2e_voice = clap.caption(e2e_wav, 16000, e2e_feats, device="gpu")
    torch.cuda.synchronize()
    t_clap = time.perf_counter() - t_clap0

    torch.cuda.synchronize()
    t_moss0 = time.perf_counter()
    e2e_sound, e2e_toks = moss.generate_caption(e2e_wav, device="gpu")
    torch.cuda.synchronize()
    t_moss = time.perf_counter() - t_moss0

    e2e_doc = format_audio_window_document(
        transcript=asr_res.text,
        features=e2e_feats,
        caption=combine_voice_and_sound_caption(e2e_voice, e2e_sound),
        language=asr_res.language,
    )
    # Also verify full process_audio_samples works end-to-end with ASR + CompositeAudioCaptioner.
    e2e_units = process_audio_samples(
        e2e_wav,
        sample_rate=16000,
        options=AudioPipelineOptions(asr=asr, captioner=composite),
        device="gpu",
    )
    assert len(e2e_units) == 1 and "Audio description:" in e2e_units[0].document

    asr.unload_gpu()
    composite.unload_gpu()
    gc.collect()
    torch.cuda.empty_cache()

    # Now load Qwen3-VL-Embedding-2B to time document embed + score live-vs-cached fidelity.
    qwen = TransformersLayoutBackend(model_id="Qwen/Qwen3-VL-Embedding-2B", local_files_only=True)
    try:
        qwen.encode_texts(["warmup"], instruction=DOCUMENT_TEXT_INSTRUCTION, device="gpu")
        torch.cuda.synchronize()
        t_emb0 = time.perf_counter()
        _ = qwen.encode_texts([e2e_doc], instruction=DOCUMENT_TEXT_INSTRUCTION, device="gpu")
        torch.cuda.synchronize()
        t_emb = time.perf_counter() - t_emb0

        live_texts = [moss_live[c["id"]]["caption"] for c in clips]
        cached_texts = [str(cached["moss-4b"][c["id"]]["caption"]).strip() for c in clips]
        v_live = qwen.encode_texts(live_texts, instruction=DOCUMENT_TEXT_INSTRUCTION, device="gpu")
        v_cached = qwen.encode_texts(
            cached_texts, instruction=DOCUMENT_TEXT_INSTRUCTION, device="gpu"
        )
        cosines = [float(np.dot(a, b)) for a, b in zip(v_live, v_cached, strict=True)]
        result["moss_4b_only"]["live_vs_cached_qwen3_vl_cosine"] = {
            "median": round(statistics.median(cosines), 5),
            "min": round(min(cosines), 5),
            "max": round(max(cosines), 5),
            "per_clip": {c["id"]: round(cos, 5) for c, cos in zip(clips, cosines, strict=True)},
        }

        prod_ids = list(moss_decode_prod)
        v_prod = qwen.encode_texts(
            [moss_decode_prod[cid] for cid in prod_ids],
            instruction=DOCUMENT_TEXT_INSTRUCTION,
            device="gpu",
        )
        v_librosa = qwen.encode_texts(
            [moss_live[cid]["caption"] for cid in prod_ids],
            instruction=DOCUMENT_TEXT_INSTRUCTION,
            device="gpu",
        )
        dec_cos = [float(np.dot(a, b)) for a, b in zip(v_prod, v_librosa, strict=True)]
        result["decoder_parity_decode_audio_mono_16k_vs_librosa"] = {
            "n_clips": len(prod_ids),
            "exact_matches": sum(
                1 for cid in prod_ids if moss_decode_prod[cid] == moss_live[cid]["caption"]
            ),
            "cosine_median": round(statistics.median(dec_cos), 5),
            "cosine_min": round(min(dec_cos), 5),
        }
    finally:
        qwen.unload_gpu()
        gc.collect()
        torch.cuda.empty_cache()

    e2e_total = t_dec + t_asr + t_feat + t_clap + t_moss + t_emb
    result["e2e_window_breakdown"] = {
        "clip_id": e2e_clip["id"],
        "audio_seconds": round(e2e_wav.size / 16000.0, 3),
        "decode_s": round(t_dec, 4),
        "whisper_small_gpu_s": round(t_asr, 4),
        "deterministic_features_s": round(t_feat, 4),
        "paraspeechclap_gpu_s": round(t_clap, 4),
        "moss_4b_gpu_s": round(t_moss, 4),
        "moss_4b_new_tokens": e2e_toks,
        "qwen3_vl_embed_gpu_s": round(t_emb, 4),
        "total_s": round(e2e_total, 4),
        "moss_4b_share_pct": round(100.0 * t_moss / max(e2e_total, 1e-6), 1),
    }
    result["xid_after"] = _dmesg_xid_count()
    result["live_captions"] = moss_live

    out_path = SOUND_PASS_RUNS / "verify-prod.json"
    out_path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(
        f"[verify-prod] MOSS peak={moss_proc_peak_mib} MiB "
        f"(delta={moss_delta_above_ctx_mib} MiB), "
        f"pair peak={pair_proc_peak_mib} MiB, "
        f"RTF med={result['timed_clotho_8clips']['rtf_median']}, "
        f"cos med={result['moss_4b_only']['live_vs_cached_qwen3_vl_cosine']['median']}",
        flush=True,
    )


# --------------------------------------------------------------------------- heldout


def _build_heldout_clotho() -> list[dict[str, Any]]:
    import polars as pl

    HELDOUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = HELDOUT_DIR / "dataset.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    v1 = load_dataset()
    v1_ids = {c["id"] for c in v1["clotho"]}
    official = official_clotho_captions()
    df = pl.concat([pl.read_parquet(PUBLIC / "clotho" / "data" / name) for name in CLOTHO_SHARDS])
    rows = sorted(df.iter_rows(named=True), key=lambda r: r["index"])

    heldout: list[dict[str, Any]] = []
    for r in rows:
        cid_num = r["index"].rsplit("_", 1)[-1]
        cid = f"clotho:{cid_num}"
        if cid in v1_ids:
            continue
        dest = HELDOUT_DIR / f"{cid_num}.wav"
        if not dest.exists():
            dest.write_bytes(r["audio"]["bytes"])
        captions = official[" ".join(r["text"].split())]
        heldout.append(
            {
                "id": cid,
                "path": str(dest),
                "dataset": "clotho-heldout",
                "query": random.Random(f"{SEED}:heldout:{cid}").choice(captions),
                "all_captions": captions,
                "duration_sec": float(r["audio_len"]),
            }
        )
    assert not ({c["id"] for c in heldout} & v1_ids), "overlap with v1 Clotho!"
    manifest_path.write_text(json.dumps(heldout, indent=1), encoding="utf-8")
    return heldout


def run_heldout() -> None:
    import torch

    from media_index.audio import DeterministicAcousticCaptioner
    from media_index.audio_captioners import ParaSpeechClapCaptioner
    from media_index.sound_captioners import MossAudio4BCaptioner
    from media_index.transformers_backend import TransformersLayoutBackend

    SOUND_PASS_RUNS.mkdir(parents=True, exist_ok=True)
    clips = _build_heldout_clotho()
    print(f"[heldout] {len(clips)} untouched Clotho clips", flush=True)

    # 1. ParaSpeechCLAP captions (checkpointed per clip).
    clap_sink = JsonlSink(SOUND_PASS_RUNS / "heldout-captions-paraspeechclap.jsonl")
    todo_clap = [c for c in clips if c["id"] not in clap_sink.done]
    if todo_clap:
        clap = ParaSpeechClapCaptioner()
        try:
            clap.warm("gpu")
            for c in todo_clap:
                wav = decode(c["path"])
                feats = compute_deterministic_features(wav, 16000)
                cap = clap.caption(wav, 16000, feats, device="gpu")
                clap_sink.write({"id": c["id"], "caption": cap})
        finally:
            clap.unload_gpu()
            gc.collect()
            torch.cuda.empty_cache()
    clap_caps = {k: str(v["caption"]) for k, v in clap_sink.done.items()}
    clap_sink.close()

    # 2. Vendored MOSS-4B captions (checkpointed per clip).
    moss_sink = JsonlSink(SOUND_PASS_RUNS / "heldout-captions-moss-4b.jsonl")
    todo_moss = [c for c in clips if c["id"] not in moss_sink.done]
    if todo_moss:
        moss = MossAudio4BCaptioner(local_files_only=True)
        try:
            moss.warm("gpu")
            last = time.monotonic()
            for c in todo_moss:
                wav = decode(c["path"])
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                cap, n_tok = moss.generate_caption(wav, device="gpu")
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                moss_sink.write(
                    {
                        "id": c["id"],
                        "caption": cap,
                        "new_tokens": n_tok,
                        "seconds": round(dt, 4),
                        "audio_seconds": round(wav.size / 16000.0, 3),
                    }
                )
                if time.monotonic() - last > 30:
                    print(f"[heldout/moss-4b] {len(moss_sink.done)}/{len(clips)}", flush=True)
                    last = time.monotonic()
        finally:
            moss.unload_gpu()
            gc.collect()
            torch.cuda.empty_cache()
    moss_caps = {k: str(v["caption"]) for k, v in moss_sink.done.items()}
    moss_sink.close()

    # 3. Deterministic floor + combined docs + Qwen3-VL-Embedding-2B retrieval.
    det_cap = DeterministicAcousticCaptioner()
    feats = [compute_deterministic_features(decode(c["path"]), 16000) for c in clips]
    det_caps = {
        c["id"]: det_cap.caption(np.zeros(0, dtype=np.float32), 16000, f)
        for c, f in zip(clips, feats, strict=True)
    }

    heldout_systems = {
        "deterministic": det_caps,
        "paraspeechclap": clap_caps,
        "moss-4b": moss_caps,
        "paraspeechclap+moss-4b": {
            c["id"]: combine_voice_and_sound_caption(clap_caps[c["id"]], moss_caps[c["id"]])
            for c in clips
        },
    }
    manifest = hashlib.sha256(
        json.dumps([(c["id"], c["query"]) for c in clips]).encode("utf-8")
    ).hexdigest()

    qwen = TransformersLayoutBackend(model_id="Qwen/Qwen3-VL-Embedding-2B", local_files_only=True)
    try:
        targets = list(range(len(clips)))
        queries = [c["query"] for c in clips]
        queries_all5: list[str] = []
        targets_all5: list[int] = []
        for i, c in enumerate(clips):
            for q in c["all_captions"]:
                queries_all5.append(q)
                targets_all5.append(i)
        q_vecs = qwen.encode_texts(queries, instruction=QWEN3_VL_QUERY_INSTRUCTION, device="gpu")
        q_all5_vecs = qwen.encode_texts(
            queries_all5, instruction=QWEN3_VL_QUERY_INSTRUCTION, device="gpu"
        )
        out: dict[str, Any] = {
            "manifest": manifest,
            "n_clips": len(clips),
            "systems": {},
            "systems_all5": {},
        }
        for name, cmap in heldout_systems.items():
            docs = [
                format_audio_window_document(transcript="", features=f, caption=cmap[c["id"]])
                for c, f in zip(clips, feats, strict=True)
            ]
            d_vecs = qwen.encode_texts(docs, instruction=DOCUMENT_TEXT_INSTRUCTION, device="gpu")
            ranks = _ranks(q_vecs @ d_vecs.T, targets)
            ranks_all5 = _ranks(q_all5_vecs @ d_vecs.T, targets_all5)
            out["systems"][name] = {"ranks": ranks}
            out["systems_all5"][name] = {"ranks": ranks_all5, "targets": targets_all5}
            r_arr = np.array(ranks)
            print(
                f"[heldout/qwen3-vl] {name}: MRR={np.mean(1 / r_arr):.3f} "
                f"R@1={np.mean(r_arr <= 1):.3f} R@10={np.mean(r_arr <= 10):.3f}",
                flush=True,
            )
    finally:
        qwen.unload_gpu()
        gc.collect()
        torch.cuda.empty_cache()

    (SOUND_PASS_RUNS / "heldout-eval.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


# --------------------------------------------------------------------------- verify-fixed


def run_verify_fixed() -> None:
    """Measure the shipped fixed vendored MOSS-4B on 432 voice-attribute clips, warmed 8-clip E2E,
    and controlled upstream ``inv_timescales`` parity (all offline, checkpointed).
    """
    import math

    import torch
    from transformers import Qwen2Tokenizer

    from media_index.audio import FasterWhisperAsrBackend
    from media_index.audio_captioners import ParaSpeechClapCaptioner
    from media_index.sound_captioners import CompositeAudioCaptioner, MossAudio4BCaptioner
    from media_index.transformers_backend import TransformersLayoutBackend

    SOUND_PASS_RUNS.mkdir(parents=True, exist_ok=True)
    data = load_dataset()
    cached = _load_cached_captions()
    attr_clips = data["attributes"]
    stratified_16 = _select_stratified_16(data)
    clotho_8 = [c for c in stratified_16 if c["dataset"] == "clotho"]

    # --- 1. Fixed vendored MOSS-4B on all 432 CREMA-D + RAVDESS attribute clips (checkpointed) ---
    fixed_sink = JsonlSink(SOUND_PASS_RUNS / "fixed-captions-moss-4b.jsonl")
    todo_attr = [c for c in attr_clips if c["id"] not in fixed_sink.done]
    if todo_attr:
        moss = MossAudio4BCaptioner(local_files_only=True)
        try:
            moss.warm("gpu")
            last = time.monotonic()
            for c in todo_attr:
                wav = decode(c["path"])
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                cap, n_tok = moss.generate_caption(wav, device="gpu")
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                fixed_sink.write(
                    {
                        "id": c["id"],
                        "caption": cap,
                        "new_tokens": n_tok,
                        "seconds": round(dt, 4),
                        "audio_seconds": round(wav.size / 16000.0, 3),
                        "hit_token_cap": n_tok >= moss.max_new_tokens,
                    }
                )
                if time.monotonic() - last > 30:
                    print(
                        f"[verify-fixed/attrs] {len(fixed_sink.done)}/{len(attr_clips)}",
                        flush=True,
                    )
                    last = time.monotonic()
        finally:
            moss.unload_gpu()
            gc.collect()
            torch.cuda.empty_cache()
    fixed_attr_rows = dict(fixed_sink.done)
    fixed_sink.close()

    fixed_attr_path = SOUND_PASS_RUNS / "fixed-attributes-eval.json"
    if not fixed_attr_path.exists():
        attr_feats = [compute_deterministic_features(decode(c["path"]), 16000) for c in attr_clips]
        clap_caps = {c["id"]: str(cached["paraspeechclap"][c["id"]]["caption"]) for c in attr_clips}
        fixed_moss_caps = {c["id"]: str(fixed_attr_rows[c["id"]]["caption"]) for c in attr_clips}
        fixed_comb_caps = {
            c["id"]: combine_voice_and_sound_caption(clap_caps[c["id"]], fixed_moss_caps[c["id"]])
            for c in attr_clips
        }
        sys_caps = {
            "paraspeechclap": clap_caps,
            "moss-4b-fixed": fixed_moss_caps,
            "paraspeechclap+moss-4b-fixed": fixed_comb_caps,
        }
        qwen = TransformersLayoutBackend(
            model_id="Qwen/Qwen3-VL-Embedding-2B", local_files_only=True
        )
        try:
            gender_keys = list(ATTR_GENDER_PROMPTS)
            gender_q_vecs = qwen.encode_texts(
                [ATTR_GENDER_PROMPTS[k] for k in gender_keys],
                instruction=QWEN3_VL_QUERY_INSTRUCTION,
                device="gpu",
            )
            emo_keys = list(ATTR_EMOTION_PROMPTS)
            emo_q_vecs = qwen.encode_texts(
                [ATTR_EMOTION_PROMPTS[k] for k in emo_keys],
                instruction=QWEN3_VL_QUERY_INSTRUCTION,
                device="gpu",
            )
            tok = qwen._get_processor().tokenizer
            fixed_out: dict[str, Any] = {
                "n_clips": len(attr_clips),
                "empty_captions": sum(
                    1 for c in attr_clips if not fixed_moss_caps[c["id"]].strip()
                ),
                "hit_token_cap_count": sum(
                    1 for c in attr_clips if fixed_attr_rows[c["id"]].get("hit_token_cap")
                ),
                "dense_attributes": {},
                "token_stats": {},
            }
            for sname, cmap in sys_caps.items():
                docs = [
                    format_audio_window_document(transcript="", features=f, caption=cmap[c["id"]])
                    for c, f in zip(attr_clips, attr_feats, strict=True)
                ]
                lens = [len(tok.encode(d, add_special_tokens=True)) for d in docs]
                fixed_out["token_stats"][sname] = {
                    "max_doc_tokens": max(lens),
                    "p95_doc_tokens": int(np.percentile(lens, 95)),
                    "truncated_at_2048": sum(1 for n in lens if n > 2048),
                }
                a_vecs = qwen.encode_texts(
                    docs, instruction=DOCUMENT_TEXT_INSTRUCTION, device="gpu"
                )
                g_sims = a_vecs @ gender_q_vecs.T
                e_sims = a_vecs @ emo_q_vecs.T
                g_preds = [gender_keys[int(np.argmax(row))] for row in g_sims]
                e_preds: list[str] = []
                for clip, row in zip(attr_clips, e_sims, strict=True):
                    allowed = DATASET_EMOTIONS[clip["dataset"]]
                    e_preds.append(max(allowed, key=lambda k: float(row[emo_keys.index(k)])))
                fixed_out["dense_attributes"][sname] = {
                    "gender_pred": g_preds,
                    "emotion_pred": e_preds,
                }
            # Span-level contradiction & verbatim voice-prefix checks on fixed MOSS-4B.
            g_both = g_disagree = e_both = e_disagree = 0
            verbatim_ok = 0
            for c in attr_clips:
                ds = c["dataset"]
                vt = clap_caps[c["id"]].strip()
                st = fixed_moss_caps[c["id"]].strip()
                comb = fixed_comb_caps[c["id"]]
                if comb.startswith(" ".join(vt.split())):
                    verbatim_ok += 1
                vg, sg = first_gender(vt), first_gender(st)
                if vg is not None and sg is not None:
                    g_both += 1
                    if vg != sg:
                        g_disagree += 1
                ve, se = first_emotion(vt, ds), first_emotion(st, ds)
                if ve is not None and se is not None:
                    e_both += 1
                    if ve != se:
                        e_disagree += 1
            fixed_out["voice_prefix_verbatim_count"] = verbatim_ok
            fixed_out["span_contradictions"] = {
                "gender_both_named": g_both,
                "gender_contradiction_rate": g_disagree / max(g_both, 1),
                "emotion_both_named": e_both,
                "emotion_contradiction_rate": e_disagree / max(e_both, 1),
            }
        finally:
            qwen.unload_gpu()
            gc.collect()
            torch.cuda.empty_cache()
        fixed_attr_path.write_text(json.dumps(fixed_out, indent=1), encoding="utf-8")
        print("[verify-fixed/attrs] saved fixed-attributes-eval.json", flush=True)

    # --- 2. Warmed 8-clip E2E window breakdown (benchmark-checklist Q5/Q6) ---
    warmed_e2e_path = SOUND_PASS_RUNS / "warmed-e2e.json"
    if not warmed_e2e_path.exists():
        xid_before = _dmesg_xid_count()
        loadavg_before = [round(x, 2) for x in os.getloadavg()]
        asr = FasterWhisperAsrBackend("small")
        clap = ParaSpeechClapCaptioner()
        moss = MossAudio4BCaptioner(local_files_only=True)
        composite = CompositeAudioCaptioner(clap, moss)
        per_clip: list[dict[str, Any]] = []
        docs: list[str] = []
        try:
            asr._ensure_loaded("gpu")
            clap.warm("gpu")
            moss.warm("gpu")
            # Explicit untimed warmup for all three audio stages on clip 0.
            warm_wav, _ = decode_audio_mono_16k(Path(clotho_8[0]["path"]))
            warm_asr = asr.transcribe(warm_wav, device="gpu")
            warm_feats = compute_deterministic_features(warm_wav, 16000, asr_result=warm_asr)
            _ = clap.caption(warm_wav, 16000, warm_feats, device="gpu")
            _ = moss.generate_caption(warm_wav, device="gpu")
            torch.cuda.synchronize()

            with _ContentionMonitor(interval_s=0.25) as mon:
                for c in clotho_8:
                    t0 = time.perf_counter()
                    wav, _ = decode_audio_mono_16k(Path(c["path"]))
                    t_dec = time.perf_counter() - t0

                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    asr_res = asr.transcribe(wav, device="gpu")
                    torch.cuda.synchronize()
                    t_asr = time.perf_counter() - t0

                    t0 = time.perf_counter()
                    feats = compute_deterministic_features(wav, 16000, asr_result=asr_res)
                    t_feat = time.perf_counter() - t0

                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    voice = clap.caption(wav, 16000, feats, device="gpu")
                    torch.cuda.synchronize()
                    t_clap = time.perf_counter() - t0

                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    sound, n_tok = moss.generate_caption(wav, device="gpu")
                    torch.cuda.synchronize()
                    t_moss = time.perf_counter() - t0

                    docs.append(
                        format_audio_window_document(
                            transcript=asr_res.text,
                            features=feats,
                            caption=combine_voice_and_sound_caption(voice, sound),
                            language=asr_res.language,
                        )
                    )
                    per_clip.append(
                        {
                            "clip_id": c["id"],
                            "audio_seconds": round(wav.size / 16000.0, 3),
                            "decode_s": round(t_dec, 4),
                            "whisper_small_gpu_s": round(t_asr, 4),
                            "deterministic_features_s": round(t_feat, 4),
                            "paraspeechclap_gpu_s": round(t_clap, 4),
                            "moss_4b_gpu_s": round(t_moss, 4),
                            "moss_4b_new_tokens": n_tok,
                        }
                    )
            competing_samples = len(mon.other_compute_seen)
            gpu_util_med = int(statistics.median(mon.gpu_utils)) if mon.gpu_utils else None
        finally:
            asr.unload_gpu()
            composite.unload_gpu()
            gc.collect()
            torch.cuda.empty_cache()

        qwen = TransformersLayoutBackend(
            model_id="Qwen/Qwen3-VL-Embedding-2B", local_files_only=True
        )
        try:
            qwen.encode_texts(["warmup"], instruction=DOCUMENT_TEXT_INSTRUCTION, device="gpu")
            for row, doc in zip(per_clip, docs, strict=True):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = qwen.encode_texts([doc], instruction=DOCUMENT_TEXT_INSTRUCTION, device="gpu")
                torch.cuda.synchronize()
                t_emb = time.perf_counter() - t0
                row["qwen3_vl_embed_gpu_s"] = round(t_emb, 4)
                tot = (
                    row["decode_s"]
                    + row["whisper_small_gpu_s"]
                    + row["deterministic_features_s"]
                    + row["paraspeechclap_gpu_s"]
                    + row["moss_4b_gpu_s"]
                    + row["qwen3_vl_embed_gpu_s"]
                )
                row["total_s"] = round(tot, 4)
                row["moss_4b_share_pct"] = round(100.0 * row["moss_4b_gpu_s"] / max(tot, 1e-6), 1)
        finally:
            qwen.unload_gpu()
            gc.collect()
            torch.cuda.empty_cache()

        tot_audio = sum(r["audio_seconds"] for r in per_clip)
        tot_stage = {
            k: round(sum(r[k] for r in per_clip), 4)
            for k in (
                "decode_s",
                "whisper_small_gpu_s",
                "deterministic_features_s",
                "paraspeechclap_gpu_s",
                "moss_4b_gpu_s",
                "qwen3_vl_embed_gpu_s",
                "total_s",
            )
        }
        tot_stage["moss_4b_share_pct"] = round(
            100.0 * tot_stage["moss_4b_gpu_s"] / max(tot_stage["total_s"], 1e-6), 1
        )
        warmed_out = {
            "n_clips": len(per_clip),
            "total_audio_seconds": round(tot_audio, 3),
            "corpus_totals": tot_stage,
            "median_clip_moss_4b_share_pct": round(
                statistics.median(r["moss_4b_share_pct"] for r in per_clip), 1
            ),
            "median_clip_moss_4b_tokens": int(
                statistics.median(r["moss_4b_new_tokens"] for r in per_clip)
            ),
            "competing_gpu_compute_samples": competing_samples,
            "gpu_util_median_pct": gpu_util_med,
            "cpu_loadavg_before": loadavg_before,
            "cpu_loadavg_after": [round(x, 2) for x in os.getloadavg()],
            "dmesg_readable": xid_before is not None,
            "xid_before": xid_before,
            "xid_after": _dmesg_xid_count(),
            "per_clip": per_clip,
        }
        warmed_e2e_path.write_text(json.dumps(warmed_out, indent=1), encoding="utf-8")
        print(
            f"[verify-fixed/e2e] corpus MOSS share={tot_stage['moss_4b_share_pct']}% "
            f"(median clip {warmed_out['median_clip_moss_4b_share_pct']}%)",
            flush=True,
        )

    # --- 3. Controlled upstream inv_timescales parity check (4/4 zeroed, 16/16 restored) ---
    parity_path = SOUND_PASS_RUNS / "upstream-parity.json"
    if not parity_path.exists():
        from audio_bakeoff import MOSS_SRC

        verify_data = json.loads((SOUND_PASS_RUNS / "verify-prod.json").read_text(encoding="utf-8"))
        live_caps = verify_data["live_captions"]
        if str(MOSS_SRC) not in sys.path:
            sys.path.insert(0, str(MOSS_SRC))
        from src.modeling_moss_audio import (  # type: ignore[import-not-found]
            MossAudioModel as OrigMossModel,
        )
        from src.processing_moss_audio import (  # type: ignore[import-not-found]
            MossAudioProcessor as OrigMossProcessor,
        )

        tok = Qwen2Tokenizer.from_pretrained(MOSS_4B_MODEL_ID, local_files_only=True)
        orig_proc = OrigMossProcessor(tok, enable_time_marker=True)

        def _gen_orig(model: Any, wav: np.ndarray) -> str:
            inp = orig_proc(
                text=MOSS_AUDIO_PROMPT,
                audios=[np.asarray(wav, dtype=np.float32)],
                return_tensors="pt",
            ).to("cuda")
            if "audio_data" in inp:
                inp["audio_data"] = inp["audio_data"].to(dtype=model.dtype)
            inp["audio_input_mask"] = inp["input_ids"] == orig_proc.audio_token_id
            with torch.inference_mode():
                out = model.generate(
                    **inp,
                    max_new_tokens=512,
                    do_sample=False,
                    num_beams=1,
                    use_cache=True,
                )
            return str(
                orig_proc.decode(out[0, inp["input_ids"].shape[1] :], skip_special_tokens=True)
            ).strip()

        orig_model = OrigMossModel.from_pretrained(
            MOSS_4B_MODEL_ID,
            dtype=torch.bfloat16,
            device_map="cuda:0",
            local_files_only=True,
        ).eval()
        try:
            pe = orig_model.audio_encoder.embed_positions
            zeroed_absmax = float(pe.inv_timescales.detach().abs().max().item())
            check_4_ids = [
                stratified_16[0]["id"],
                "clotho:5663"
                if any(c["id"] == "clotho:5663" for c in stratified_16)
                else stratified_16[1]["id"],
                stratified_16[8]["id"],
                stratified_16[12]["id"],
            ]
            clip_by_id = {c["id"]: c for c in stratified_16}
            zeroed_matches = 0
            for cid in check_4_ids:
                txt = _gen_orig(orig_model, decode(clip_by_id[cid]["path"]))
                if txt == str(cached["moss-4b"][cid]["caption"]).strip():
                    zeroed_matches += 1

            # Restore inv_timescales to its sinusoidal formula and compare 16/16 vs vendored.
            n_ch = int(pe.inv_timescales.shape[0])
            log_inc = math.log(10000.0) / max(n_ch - 1, 1)
            restored = torch.exp(
                -log_inc * torch.arange(n_ch, device=pe.inv_timescales.device, dtype=torch.float32)
            )
            pe.inv_timescales.copy_(restored.to(dtype=pe.inv_timescales.dtype))
            restored_absmax = float(pe.inv_timescales.detach().abs().max().item())

            restored_matches = 0
            for c in stratified_16:
                txt = _gen_orig(orig_model, decode(c["path"]))
                if txt == str(live_caps[c["id"]]["caption"]).strip():
                    restored_matches += 1
        finally:
            del orig_model
            gc.collect()
            torch.cuda.empty_cache()

        parity_out = {
            "upstream_repo": "OpenMOSS-Team/MOSS-Audio@66326e6",
            "zeroed_inv_timescales_absmax": zeroed_absmax,
            "zeroed_vs_issue3_cache_checked_ids": check_4_ids,
            "zeroed_vs_issue3_cache_exact_matches": zeroed_matches,
            "restored_inv_timescales_absmax": round(restored_absmax, 6),
            "restored_vs_vendored_exact_matches": restored_matches,
            "restored_vs_vendored_total_clips": len(stratified_16),
        }
        parity_path.write_text(json.dumps(parity_out, indent=1), encoding="utf-8")
        print(
            f"[verify-fixed/parity] zeroed={zeroed_matches}/{len(check_4_ids)} vs #3 cache "
            f"(absmax={zeroed_absmax}), restored={restored_matches}/{len(stratified_16)} "
            "vs vendored",
            flush=True,
        )


# --------------------------------------------------------------------------- statistics & report


def _mrr_metrics(ranks: list[int]) -> dict[str, Any]:
    arr = np.asarray(ranks, dtype=np.float64)
    return {
        "mrr": float(np.mean(1.0 / arr)),
        "r1": float(np.mean(arr <= 1.0)),
        "r10": float(np.mean(arr <= 10.0)),
        "queries": int(arr.size),
    }


def _paired_boot_mrr(
    ranks_a: list[int],
    ranks_b: list[int],
    *,
    seed: int = SEED,
    cluster_ids: list[int] | None = None,
) -> dict[str, float]:
    ra = 1.0 / np.asarray(ranks_a, dtype=np.float64)
    rb = 1.0 / np.asarray(ranks_b, dtype=np.float64)
    diff_vec = ra - rb
    rng = np.random.default_rng(seed)
    if cluster_ids is None:
        idx = rng.integers(0, diff_vec.size, size=(N_BOOT, diff_vec.size))
        boots = diff_vec[idx].mean(axis=1)
    else:
        # Clip-clustered bootstrap: average diff within each clip, then resample clips.
        by_cluster: dict[int, list[float]] = {}
        for cid, d in zip(cluster_ids, diff_vec, strict=True):
            by_cluster.setdefault(cid, []).append(float(d))
        c_means = np.array([float(np.mean(by_cluster[k])) for k in sorted(by_cluster)])
        idx = rng.integers(0, c_means.size, size=(N_BOOT, c_means.size))
        boots = c_means[idx].mean(axis=1)
    return {
        "diff": float(diff_vec.mean()),
        "ci_low": float(np.quantile(boots, 0.025)),
        "ci_high": float(np.quantile(boots, 0.975)),
    }


def _boot_bal_acc(
    truth: np.ndarray, pred: np.ndarray, labels: Iterable[str], idx: np.ndarray
) -> np.ndarray:
    t, correct = truth[idx], (pred == truth)[idx]
    recalls = []
    for label in labels:
        m = t == label
        n = m.sum(axis=1)
        recalls.append(np.where(n > 0, (correct & m).sum(axis=1) / np.maximum(n, 1), np.nan))
    return np.asarray(np.nanmean(np.stack(recalls), axis=0))


def _dense_attr_summary(
    attr_clips: list[dict[str, Any]],
    g_preds: list[str],
    e_preds: list[str],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    summary: dict[str, Any] = {}
    arrays: dict[str, dict[str, Any]] = {}
    for ds in ("crema-d", "ravdess"):
        ix = [i for i, c in enumerate(attr_clips) if c["dataset"] == ds]
        g_true = [attr_clips[i]["gender"] for i in ix]
        e_true = [attr_clips[i]["emotion"] for i in ix]
        gp = [g_preds[i] for i in ix]
        ep = [e_preds[i] for i in ix]
        actors = [_actor_id(attr_clips[i]) for i in ix]
        summary[ds] = {
            "clips": len(ix),
            "gender_balanced_acc": balanced_accuracy(g_true, gp, ("female", "male")),
            "emotion_balanced_acc": balanced_accuracy(e_true, ep, DATASET_EMOTIONS[ds]),
        }
        arrays[ds] = {
            "gender": (np.array(g_true), np.array(gp)),
            "emotion": (np.array(e_true), np.array(ep)),
            "actors": actors,
        }
    summary["primary"] = float(
        np.mean(
            [
                0.5 * (summary[ds]["gender_balanced_acc"] + summary[ds]["emotion_balanced_acc"])
                for ds in ("crema-d", "ravdess")
            ]
        )
    )
    return summary, arrays


def _paired_boot_attr(
    arr_a: dict[str, dict[str, Any]],
    arr_b: dict[str, dict[str, Any]],
    *,
    seed: int = SEED,
    actor_clustered: bool = False,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)

    def eval_boots(arr: dict[str, dict[str, Any]], idx_map: dict[str, np.ndarray]) -> np.ndarray:
        per_ds = []
        for ds, ix in idx_map.items():
            gt, gp = arr[ds]["gender"]
            et, ep = arr[ds]["emotion"]
            g = _boot_bal_acc(gt, gp, ("female", "male"), ix)
            e = _boot_bal_acc(et, ep, DATASET_EMOTIONS[ds], ix)
            per_ds.append(0.5 * (g + e))
        return np.asarray(np.mean(per_ds, axis=0))

    if not actor_clustered:
        idx_map = {
            ds: rng.integers(
                0,
                arr_a[ds]["gender"][0].size,
                size=(N_BOOT, arr_a[ds]["gender"][0].size),
            )
            for ds in ("crema-d", "ravdess")
        }
        boots = eval_boots(arr_a, idx_map) - eval_boots(arr_b, idx_map)
    else:
        # Actor-clustered bootstrap: resample unique actors with replacement per dataset.
        boots_list = np.zeros(N_BOOT, dtype=np.float64)
        for ds in ("crema-d", "ravdess"):
            actors = arr_a[ds]["actors"]
            uniq = sorted(set(actors))
            by_actor = {a: [i for i, x in enumerate(actors) if x == a] for a in uniq}
            gt_a, gp_a = arr_a[ds]["gender"]
            et_a, ep_a = arr_a[ds]["emotion"]
            _, gp_b = arr_b[ds]["gender"]
            _, ep_b = arr_b[ds]["emotion"]
            n_act = len(uniq)
            ds_diffs = np.empty(N_BOOT, dtype=np.float64)
            for b in range(N_BOOT):
                chosen = rng.integers(0, n_act, size=n_act)
                ix_list: list[int] = []
                for c_idx in chosen:
                    ix_list.extend(by_actor[uniq[int(c_idx)]])
                ix_arr = np.asarray(ix_list, dtype=np.int64)[None, :]
                sa = 0.5 * (
                    _boot_bal_acc(gt_a, gp_a, ("female", "male"), ix_arr)[0]
                    + _boot_bal_acc(et_a, ep_a, DATASET_EMOTIONS[ds], ix_arr)[0]
                )
                sb = 0.5 * (
                    _boot_bal_acc(gt_a, gp_b, ("female", "male"), ix_arr)[0]
                    + _boot_bal_acc(et_a, ep_b, DATASET_EMOTIONS[ds], ix_arr)[0]
                )
                ds_diffs[b] = sa - sb
            boots_list += 0.5 * ds_diffs
        boots = boots_list

    # Point estimate directly on full arrays.
    pa = float(
        np.mean(
            [
                0.5
                * (
                    balanced_accuracy(
                        arr_a[ds]["gender"][0].tolist(),
                        arr_a[ds]["gender"][1].tolist(),
                        ("female", "male"),
                    )
                    + balanced_accuracy(
                        arr_a[ds]["emotion"][0].tolist(),
                        arr_a[ds]["emotion"][1].tolist(),
                        DATASET_EMOTIONS[ds],
                    )
                )
                for ds in ("crema-d", "ravdess")
            ]
        )
    )
    pb = float(
        np.mean(
            [
                0.5
                * (
                    balanced_accuracy(
                        arr_b[ds]["gender"][0].tolist(),
                        arr_b[ds]["gender"][1].tolist(),
                        ("female", "male"),
                    )
                    + balanced_accuracy(
                        arr_b[ds]["emotion"][0].tolist(),
                        arr_b[ds]["emotion"][1].tolist(),
                        DATASET_EMOTIONS[ds],
                    )
                )
                for ds in ("crema-d", "ravdess")
            ]
        )
    )
    return {
        "diff": pa - pb,
        "ci_low": float(np.quantile(boots, 0.025)),
        "ci_high": float(np.quantile(boots, 0.975)),
    }


def _lexicon_and_contradiction_diagnostics(
    attr_clips: list[dict[str, Any]],
    cached: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    """Diagnostic-only lexicon scoring and span-level {voice} vs {sound} contradiction rates."""
    all_ids = [c["id"] for c in attr_clips]
    caps_by_sys = _system_captions(cached, all_ids)
    diag: dict[str, Any] = {"lexicon_primary": {}, "span_contradictions": {}}

    for sys_name in ALL_SYSTEMS:
        per_ds = []
        age_hits = 0
        accent_hits = 0
        for ds in ("crema-d", "ravdess"):
            ds_clips = [c for c in attr_clips if c["dataset"] == ds]
            g_true = [c["gender"] for c in ds_clips]
            e_true = [c["emotion"] for c in ds_clips]
            texts = [caps_by_sys[sys_name][c["id"]] for c in ds_clips]
            g_pred = [first_gender(t) for t in texts]
            e_pred = [first_emotion(t, ds) for t in texts]
            age_hits += sum(1 for t in texts if mentions(t, AGE_WORDS))
            accent_hits += sum(1 for t in texts if mentions(t, ACCENT_WORDS))
            per_ds.append(
                0.5
                * (
                    balanced_accuracy(g_true, g_pred, ("female", "male"))
                    + balanced_accuracy(e_true, e_pred, DATASET_EMOTIONS[ds])
                )
            )
        diag["lexicon_primary"][sys_name] = {
            "primary_rendered_text": float(np.mean(per_ds)),
            "age_mention_rate": age_hits / len(attr_clips),
            "accent_mention_rate": accent_hits / len(attr_clips),
        }

    # Span-level {voice} vs {sound} contradiction rates on CREMA-D + RAVDESS.
    for comb_name, voice_name, sound_name in COMBINED_SPECS:
        g_both = g_disagree = 0
        e_both = e_disagree = 0
        for c in attr_clips:
            ds = c["dataset"]
            vt = str(cached[voice_name][c["id"]]["caption"])
            st = str(cached[sound_name][c["id"]]["caption"])
            vg, sg = first_gender(vt), first_gender(st)
            if vg is not None and sg is not None:
                g_both += 1
                if vg != sg:
                    g_disagree += 1
            ve, se = first_emotion(vt, ds), first_emotion(st, ds)
            if ve is not None and se is not None:
                e_both += 1
                if ve != se:
                    e_disagree += 1
        diag["span_contradictions"][comb_name] = {
            "gender_both_named": g_both,
            "gender_contradiction_rate": g_disagree / max(g_both, 1),
            "emotion_both_named": e_both,
            "emotion_contradiction_rate": e_disagree / max(e_both, 1),
        }
    return diag


def run_report(out_stem: Path) -> None:
    data = load_dataset()
    cached = _load_cached_captions()
    qwen_data = json.loads((SOUND_PASS_RUNS / "qwen3-vl-eval.json").read_text(encoding="utf-8"))
    omni_data = json.loads((SOUND_PASS_RUNS / "omnievie-clotho.json").read_text(encoding="utf-8"))
    verify_data = json.loads((SOUND_PASS_RUNS / "verify-prod.json").read_text(encoding="utf-8"))
    heldout_data = json.loads((SOUND_PASS_RUNS / "heldout-eval.json").read_text(encoding="utf-8"))

    # Verify exact reproduction of #3's authoritative OmniEVIE Clotho scores.
    v1_results = json.loads(
        (_REPO / "evals" / "results" / "audio_bakeoff_v1.json").read_text(encoding="utf-8")
    )
    omni_parity: dict[str, float] = {}
    for base_name in BASE_CAPTIONERS:
        new_mrr = _mrr_metrics(omni_data["systems"][base_name]["ranks"])["mrr"]
        old_mrr = float(v1_results["clotho"][f"omnievie+{base_name}"]["mrr"])
        omni_parity[base_name] = round(abs(new_mrr - old_mrr), 6)

    # Selection-set Clotho MRR (sorted by primary Qwen3-VL-Embedding-2B MRR).
    qwen_clotho: dict[str, Any] = {}
    omni_clotho: dict[str, Any] = {}
    base_q_ranks = qwen_data["systems"]["paraspeechclap"]["ranks"]
    base_o_ranks = omni_data["systems"]["paraspeechclap"]["ranks"]
    base_q_all5 = qwen_data["systems_all5"]["paraspeechclap"]["ranks"]
    targets_all5 = qwen_data["systems_all5"]["paraspeechclap"]["targets"]

    for sys_name in ALL_SYSTEMS:
        qr = qwen_data["systems"][sys_name]["ranks"]
        or_ = omni_data["systems"][sys_name]["ranks"]
        q_all5 = qwen_data["systems_all5"][sys_name]["ranks"]
        q_sym = qwen_data["systems_symmetric_query"][sys_name]["ranks"]
        qwen_clotho[sys_name] = {
            **_mrr_metrics(qr),
            "vs_paraspeechclap": (
                None if sys_name == "paraspeechclap" else _paired_boot_mrr(qr, base_q_ranks)
            ),
            "all5_mrr": _mrr_metrics(q_all5)["mrr"],
            "all5_vs_paraspeechclap": (
                None
                if sys_name == "paraspeechclap"
                else _paired_boot_mrr(q_all5, base_q_all5, cluster_ids=targets_all5)
            ),
            "symmetric_query_mrr": _mrr_metrics(q_sym)["mrr"],
            "token_stats": qwen_data["token_stats"][sys_name],
        }
        omni_clotho[sys_name] = {
            **_mrr_metrics(or_),
            "vs_paraspeechclap": (
                None if sys_name == "paraspeechclap" else _paired_boot_mrr(or_, base_o_ranks)
            ),
        }

    # Combination dilution diagnostics: MRR(paraspeechclap+X) - MRR(X).
    dilution: dict[str, Any] = {}
    for comb_name, _, sound_name in COMBINED_SPECS:
        dilution[comb_name] = {
            "qwen3_vl": _paired_boot_mrr(
                qwen_data["systems"][comb_name]["ranks"],
                qwen_data["systems"][sound_name]["ranks"],
            ),
            "omnievie": _paired_boot_mrr(
                omni_data["systems"][comb_name]["ranks"],
                omni_data["systems"][sound_name]["ranks"],
            ),
        }

    # Qwen3-Omni vs MOSS-4B (pre-registered Rule 2).
    qwen_omni_vs_moss4b = _paired_boot_mrr(
        qwen_data["systems"]["paraspeechclap+qwen3-omni-captioner"]["ranks"],
        qwen_data["systems"]["paraspeechclap+moss-4b"]["ranks"],
    )

    # Dense-space voice-attribute preservation (CREMA-D + RAVDESS).
    attr_clips = data["attributes"]
    dense_attrs: dict[str, Any] = {}
    dense_arrays: dict[str, dict[str, dict[str, Any]]] = {}
    for sys_name in ALL_SYSTEMS:
        entry = qwen_data["dense_attributes"][sys_name]
        summ, arrs = _dense_attr_summary(attr_clips, entry["gender_pred"], entry["emotion_pred"])
        dense_attrs[sys_name] = summ
        dense_arrays[sys_name] = arrs
    for sys_name in ALL_SYSTEMS:
        if sys_name == "paraspeechclap":
            dense_attrs[sys_name]["vs_paraspeechclap_clip"] = None
            dense_attrs[sys_name]["vs_paraspeechclap_actor"] = None
        else:
            dense_attrs[sys_name]["vs_paraspeechclap_clip"] = _paired_boot_attr(
                dense_arrays[sys_name], dense_arrays["paraspeechclap"], actor_clustered=False
            )
            dense_attrs[sys_name]["vs_paraspeechclap_actor"] = _paired_boot_attr(
                dense_arrays[sys_name], dense_arrays["paraspeechclap"], actor_clustered=True
            )

    # Held-out 118-clip Clotho check (including token-cap audit from raw JSONL).
    heldout_summary: dict[str, Any] = {"n_clips": heldout_data["n_clips"], "systems": {}}
    ho_moss_jsonl = SOUND_PASS_RUNS / "heldout-captions-moss-4b.jsonl"
    if ho_moss_jsonl.exists():
        ho_rows = [
            json.loads(line)
            for line in ho_moss_jsonl.read_text(encoding="utf-8").splitlines()
            if line
        ]
        ho_cap_ids = [r["id"] for r in ho_rows if int(r.get("new_tokens", 0)) >= 512]
        heldout_summary["moss_4b_token_cap_hits"] = len(ho_cap_ids)
        heldout_summary["moss_4b_token_cap_clip_ids"] = ho_cap_ids
        heldout_summary["moss_4b_empty_captions"] = sum(
            1 for r in ho_rows if not str(r.get("caption", "")).strip()
        )
    ho_base = heldout_data["systems"]["paraspeechclap"]["ranks"]
    ho_base_all5 = heldout_data["systems_all5"]["paraspeechclap"]["ranks"]
    ho_t_all5 = heldout_data["systems_all5"]["paraspeechclap"]["targets"]
    for name in ("deterministic", "paraspeechclap", "moss-4b", "paraspeechclap+moss-4b"):
        r = heldout_data["systems"][name]["ranks"]
        r5 = heldout_data["systems_all5"][name]["ranks"]
        heldout_summary["systems"][name] = {
            **_mrr_metrics(r),
            "vs_paraspeechclap": None if name == "paraspeechclap" else _paired_boot_mrr(r, ho_base),
            "all5_mrr": _mrr_metrics(r5)["mrr"],
            "all5_vs_paraspeechclap": (
                None
                if name == "paraspeechclap"
                else _paired_boot_mrr(r5, ho_base_all5, cluster_ids=ho_t_all5)
            ),
        }
    heldout_summary["dilution_moss_4b"] = _paired_boot_mrr(
        heldout_data["systems"]["paraspeechclap+moss-4b"]["ranks"],
        heldout_data["systems"]["moss-4b"]["ranks"],
    )

    # Programmatic verbatim voice-prefix check across all 732 selection clips.
    all_sel_ids = [c["id"] for c in data["clotho"] + attr_clips]
    sel_caps = _system_captions(cached, all_sel_ids)
    voice_prefix_verbatim_count = sum(
        1
        for cid in all_sel_ids
        if sel_caps["paraspeechclap+moss-4b"][cid].startswith(
            " ".join(str(cached["paraspeechclap"][cid]["caption"]).split())
        )
    )

    # Optional shipped fixed-model verification artifacts (from verify-fixed).
    fixed_attr_path = SOUND_PASS_RUNS / "fixed-attributes-eval.json"
    fixed_attr_summary: dict[str, Any] | None = None
    if fixed_attr_path.exists():
        fa_raw = json.loads(fixed_attr_path.read_text(encoding="utf-8"))
        fa_systems: dict[str, Any] = {}
        fa_arrays: dict[str, dict[str, dict[str, Any]]] = {}
        for sname in ("paraspeechclap", "moss-4b-fixed", "paraspeechclap+moss-4b-fixed"):
            entry = fa_raw["dense_attributes"][sname]
            summ, arrs = _dense_attr_summary(
                attr_clips, entry["gender_pred"], entry["emotion_pred"]
            )
            fa_systems[sname] = summ
            fa_arrays[sname] = arrs
        for sname in ("paraspeechclap", "moss-4b-fixed", "paraspeechclap+moss-4b-fixed"):
            if sname == "paraspeechclap":
                fa_systems[sname]["vs_paraspeechclap_clip"] = None
                fa_systems[sname]["vs_paraspeechclap_actor"] = None
            else:
                fa_systems[sname]["vs_paraspeechclap_clip"] = _paired_boot_attr(
                    fa_arrays[sname], fa_arrays["paraspeechclap"], actor_clustered=False
                )
                fa_systems[sname]["vs_paraspeechclap_actor"] = _paired_boot_attr(
                    fa_arrays[sname], fa_arrays["paraspeechclap"], actor_clustered=True
                )
        fixed_attr_summary = {
            "n_clips": fa_raw["n_clips"],
            "empty_captions": fa_raw["empty_captions"],
            "hit_token_cap_count": fa_raw["hit_token_cap_count"],
            "voice_prefix_verbatim_count": fa_raw["voice_prefix_verbatim_count"],
            "token_stats": fa_raw["token_stats"],
            "span_contradictions": fa_raw["span_contradictions"],
            "systems": fa_systems,
        }

    warmed_e2e_path = SOUND_PASS_RUNS / "warmed-e2e.json"
    warmed_e2e_data: dict[str, Any] | None = (
        json.loads(warmed_e2e_path.read_text(encoding="utf-8"))
        if warmed_e2e_path.exists()
        else None
    )
    parity_path = SOUND_PASS_RUNS / "upstream-parity.json"
    parity_data: dict[str, Any] | None = None
    if parity_path.exists():
        raw_parity = json.loads(parity_path.read_text(encoding="utf-8"))
        # Never leak local developer filesystem paths into committed eval JSON.
        raw_parity.pop("upstream_src_dir", None)
        raw_parity.setdefault("upstream_repo", "OpenMOSS-Team/MOSS-Audio@66326e6")
        parity_data = raw_parity

    # Pre-registered gate evaluation for paraspeechclap+moss-4b.
    m4_q = qwen_clotho["paraspeechclap+moss-4b"]["vs_paraspeechclap"]
    m4_o = omni_clotho["paraspeechclap+moss-4b"]["vs_paraspeechclap"]
    m4_attr = dense_attrs["paraspeechclap+moss-4b"]["vs_paraspeechclap_clip"]
    m4_ho = heldout_summary["systems"]["paraspeechclap+moss-4b"]["vs_paraspeechclap"]
    m4_cos = verify_data["moss_4b_only"]["live_vs_cached_qwen3_vl_cosine"]
    gates: dict[str, bool] = {
        "vram_pair_le_16384_mib": bool(
            verify_data["pair_clap_plus_moss_4b"]["fits_16gib_process_peak"]
        ),
        "fidelity_zero_errors_and_cosine": bool(
            not verify_data.get("errors")
            and verify_data["moss_4b_only"]["empty_captions"] == 0
            and verify_data["pair_clap_plus_moss_4b"]["clap_exact_matches"]
            == verify_data["moss_4b_only"]["total_clips"]
            and verify_data["pair_clap_plus_moss_4b"]["clap_worst_score_abs_diff"] < 1e-4
            and m4_cos["median"] >= 0.95
            and m4_cos["min"] >= 0.85
        ),
        "rtf_le_0_25": bool(verify_data["timed_clotho_8clips"]["rtf_median"] <= 0.25),
        "clotho_mrr_qwen3_vl_ge_plus_0_10_and_ci_gt_0": bool(
            m4_q["diff"] >= 0.10 and m4_q["ci_low"] > 0.0
        ),
        "clotho_mrr_omnievie_ge_plus_0_10_and_ci_gt_0": bool(
            m4_o["diff"] >= 0.10 and m4_o["ci_low"] > 0.0
        ),
        "dense_attr_preserved": bool(m4_attr["diff"] >= -0.02 or m4_attr["ci_low"] >= -0.03),
        "voice_prefix_verbatim_all_selection_clips": bool(
            voice_prefix_verbatim_count == len(all_sel_ids)
        ),
        "heldout_clotho_ci_gt_0": bool(m4_ho["ci_low"] > 0.0),
        "rule2_qwen_omni_followup_triggered": bool(
            qwen_omni_vs_moss4b["diff"] >= 0.05 and qwen_omni_vs_moss4b["ci_low"] > 0.0
        ),
    }
    if fixed_attr_summary is not None:
        fm_attr = fixed_attr_summary["systems"]["paraspeechclap+moss-4b-fixed"][
            "vs_paraspeechclap_clip"
        ]
        gates["fixed_model_dense_attr_preserved"] = bool(
            (fm_attr["diff"] >= -0.02 or fm_attr["ci_low"] >= -0.03)
            and fixed_attr_summary["voice_prefix_verbatim_count"] == fixed_attr_summary["n_clips"]
        )
    gates["rule1_in_budget_moss_4b_passed"] = all(
        gates[k]
        for k in (
            "vram_pair_le_16384_mib",
            "fidelity_zero_errors_and_cosine",
            "rtf_le_0_25",
            "clotho_mrr_qwen3_vl_ge_plus_0_10_and_ci_gt_0",
            "clotho_mrr_omnievie_ge_plus_0_10_and_ci_gt_0",
            "dense_attr_preserved",
            "voice_prefix_verbatim_all_selection_clips",
            "heldout_clotho_ci_gt_0",
        )
    )

    provenance = {
        "git_head": _git_head(),
        "seed": SEED,
        "n_boot": N_BOOT,
        "clotho_manifest_sha256": qwen_data["manifest"],
        "heldout_manifest_sha256": heldout_data["manifest"],
        "moss_4b_model_id": MOSS_4B_MODEL_ID,
        "moss_prompt": MOSS_AUDIO_PROMPT,
        "doc_instruction": DOCUMENT_TEXT_INSTRUCTION,
        "query_instruction": QWEN3_VL_QUERY_INSTRUCTION,
        "attr_gender_prompts": ATTR_GENDER_PROMPTS,
        "attr_emotion_prompts": ATTR_EMOTION_PROMPTS,
        "cached_caption_sha256": {
            name: _sha256_file(BAKEOFF_RUNS / f"captions-{name}.jsonl") for name in BASE_CAPTIONERS
        },
        "voice_prefix_verbatim_selection_count": voice_prefix_verbatim_count,
        "voice_prefix_verbatim_selection_total": len(all_sel_ids),
        "omnievie_v1_parity_max_abs_diff": max(omni_parity.values()),
        "omnievie_v1_parity_by_system": omni_parity,
    }

    report: dict[str, Any] = {
        "provenance": provenance,
        "gates": gates,
        "selection_clotho_qwen3_vl": qwen_clotho,
        "selection_clotho_omnievie": omni_clotho,
        "combination_dilution": dilution,
        "qwen3_omni_vs_moss_4b_combined": qwen_omni_vs_moss4b,
        "dense_attributes_qwen3_vl": dense_attrs,
        "lexicon_and_contradiction_diagnostics": _lexicon_and_contradiction_diagnostics(
            attr_clips, cached
        ),
        "heldout_clotho_qwen3_vl": heldout_summary,
        "verify_prod": {k: v for k, v in verify_data.items() if k != "live_captions"},
    }
    if fixed_attr_summary is not None:
        report["fixed_model_dense_attributes_qwen3_vl"] = fixed_attr_summary
    if warmed_e2e_data is not None:
        report["warmed_e2e_8clips"] = warmed_e2e_data
    if parity_data is not None:
        report["upstream_inv_timescales_parity"] = parity_data

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    out_stem.with_suffix(".json").write_text(json.dumps(report, indent=1), encoding="utf-8")

    # Render concise Markdown report (primary objective first, sorted by Qwen3-VL Clotho MRR).
    def fmt_ci(d: dict[str, float] | None) -> str:
        if d is None:
            return "—"
        return f"{d['diff']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]"

    ordered_systems = sorted(ALL_SYSTEMS, key=lambda s: qwen_clotho[s]["mrr"], reverse=True)
    random_mrr_300 = float(sum(1.0 / k for k in range(1, 301)) / 300.0)
    random_mrr_118 = float(sum(1.0 / k for k in range(1, 119)) / 118.0)

    lines = [
        "# Sound-description pass evaluation (`media-index#16`)",
        "",
        f"Verdict (pre-registered Rule 1, `paraspeechclap+moss-4b`): "
        f"**{'PASS' if gates['rule1_in_budget_moss_4b_passed'] else 'FAIL'}**.",
        "",
        "Selection-set disclosure: the 300 Clotho and 432 CREMA-D/RAVDESS clips are the same "
        "public clips used in `#3` (`seed = 20261204`; 0 dropped examples), so selection-set "
        "scores are optimistic for model-family choice. Out-of-sample generalization is tested "
        f"separately on the {heldout_summary['n_clips']} untouched Clotho clips below.",
        "",
        "## 1. Clotho text → audio retrieval — primary (`Qwen/Qwen3-VL-Embedding-2B`, 300 clips)",
        "",
        f"Random chance expectation over 300 clips: MRR `{random_mrr_300:.4f}`, R@1 `0.0033`, "
        "R@10 `0.0333`. Production document instruction: `Represent the user's input.`; query "
        "instruction: `Retrieve images relevant to the user's query.` (`truncated_at_2048 = 0` "
        "across all systems). All CIs are 10,000-resample paired bootstraps (`seed = 20261204`).",
        "",
        "| System | Qwen3-VL MRR | Δ vs `paraspeechclap` [95% CI] | R@1 | R@10 "
        "| All-5 MRR (1500q) | Sym-query MRR | OmniEVIE MRR | OmniEVIE Δ [95% CI] |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in ordered_systems:
        q = qwen_clotho[s]
        o = omni_clotho[s]
        lines.append(
            f"| `{s}` | **{q['mrr']:.3f}** | {fmt_ci(q['vs_paraspeechclap'])} | "
            f"{q['r1']:.3f} | {q['r10']:.3f} | {q['all5_mrr']:.3f} | "
            f"{q['symmetric_query_mrr']:.3f} | {o['mrr']:.3f} | {fmt_ci(o['vs_paraspeechclap'])} |"
        )

    lines += [
        "",
        f"OmniEVIE-4B continuity parity vs `#3` `audio_bakeoff_v1.json`: max abs ΔMRR = "
        f"`{provenance['omnievie_v1_parity_max_abs_diff']:.6f}`.",
        "",
        "### Combination dilution diagnostic (`MRR(paraspeechclap+X) - MRR(X)`)",
        "",
        "| Combined vs Sound-Only | Qwen3-VL ΔMRR [95% CI] | OmniEVIE ΔMRR [95% CI] |",
        "|---|---:|---:|",
    ]
    for comb_name, _, sound_name in COMBINED_SPECS:
        d = dilution[comb_name]
        lines.append(
            f"| `{comb_name}` vs `{sound_name}` "
            f"| {fmt_ci(d['qwen3_vl'])} | {fmt_ci(d['omnievie'])} |"
        )

    lines += [
        "",
        f"Rule 2 (`paraspeechclap+qwen3-omni-captioner` vs `paraspeechclap+moss-4b` on Qwen3-VL): "
        f"`{fmt_ci(qwen_omni_vs_moss4b)}` (follow-up triggered: "
        f"`{gates['rule2_qwen_omni_followup_triggered']}`).",
        "",
        f"## 2. Held-out Clotho retrieval (out-of-sample, {heldout_summary['n_clips']} untouched "
        "clips, `Qwen3-VL-Embedding-2B`)",
        "",
        f"Zero overlap with `#3`'s 300 Clotho clips. "
        f"Random chance expectation: MRR `{random_mrr_118:.4f}`.",
        "",
        "| System | MRR | Δ vs `paraspeechclap` [95% CI] | R@1 | R@10 | All-5 MRR |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s in sorted(
        heldout_summary["systems"],
        key=lambda k: heldout_summary["systems"][k]["mrr"],
        reverse=True,
    ):
        h = heldout_summary["systems"][s]
        lines.append(
            f"| `{s}` | **{h['mrr']:.3f}** | {fmt_ci(h['vs_paraspeechclap'])} | "
            f"{h['r1']:.3f} | {h['r10']:.3f} | {h['all5_mrr']:.3f} |"
        )
    lines.append("")
    ho_cap_note = ""
    if "moss_4b_token_cap_hits" in heldout_summary:
        cap_hits = heldout_summary["moss_4b_token_cap_hits"]
        cap_ids = heldout_summary["moss_4b_token_cap_clip_ids"]
        id_str = f" ({', '.join(cap_ids)})" if cap_ids else ""
        ho_cap_note = (
            f" Held-out `MOSS-4B` empty=`{heldout_summary['moss_4b_empty_captions']}`, "
            f"token-cap hits=`{cap_hits}/{heldout_summary['n_clips']}`{id_str}."
        )
    lines.append(
        f"Held-out dilution (`paraspeechclap+moss-4b` vs `moss-4b`): "
        f"`{fmt_ci(heldout_summary['dilution_moss_4b'])}`.{ho_cap_note}"
    )

    lines += [
        "",
        "## 3. Voice-attribute preservation — `#3` cache "
        "(CREMA-D 240 + RAVDESS 192, dense `Qwen3-VL-Embedding-2B`)",
        "",
        "Falsifiable dense-space zero-shot scoring of the full rendered window document against "
        "fixed attribute prompts (evaluated here on `#3`'s cached captions; note `#3`'s "
        "`moss-4b`/`moss-8b` caches had zeroed `inv_timescales`, so Section 6 separately "
        "scores the shipped fixed vendored `MossAudio4BCaptioner` on all 432 clips). "
        "`#3` structured ParaSpeechCLAP argmax (`0.627`) is unchanged by construction; "
        "rendered-text lexicon score is shown as a diagnostic only.",
        "",
        "| System | Dense Primary | Δ vs `paraspeechclap` (clip 95% CI) "
        "| Δ (actor-clustered 95% CI) | CREMA-D g / e | RAVDESS g / e | Lexicon diag |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    lex_diag = report["lexicon_and_contradiction_diagnostics"]["lexicon_primary"]
    for s in ordered_systems:
        a = dense_attrs[s]
        cg, ce = a["crema-d"]["gender_balanced_acc"], a["crema-d"]["emotion_balanced_acc"]
        rg, re_ = a["ravdess"]["gender_balanced_acc"], a["ravdess"]["emotion_balanced_acc"]
        lines.append(
            f"| `{s}` | **{a['primary']:.3f}** | {fmt_ci(a['vs_paraspeechclap_clip'])} | "
            f"{fmt_ci(a['vs_paraspeechclap_actor'])} | "
            f"{cg:.3f} / {ce:.3f} | {rg:.3f} / {re_:.3f} | "
            f"{lex_diag[s]['primary_rendered_text']:.3f} |"
        )

    lines += [
        "",
        "Span-level `{voice}` vs `{sound}` contradiction diagnostics (CREMA-D + RAVDESS):",
        "",
        "| Combined system | Gender contradiction (n) | Emotion contradiction (n) |",
        "|---|---:|---:|",
    ]
    for comb_name, cstats in report["lexicon_and_contradiction_diagnostics"][
        "span_contradictions"
    ].items():
        g_rate, g_n = cstats["gender_contradiction_rate"], cstats["gender_both_named"]
        e_rate, e_n = cstats["emotion_contradiction_rate"], cstats["emotion_both_named"]
        lines.append(f"| `{comb_name}` | {g_rate:.3f} ({g_n}) | {e_rate:.3f} ({e_n}) |")

    m_only = verify_data["moss_4b_only"]
    pair_v = verify_data["pair_clap_plus_moss_4b"]
    t8 = verify_data["timed_clotho_8clips"]
    e2e = verify_data["e2e_window_breakdown"]
    dpar = verify_data["decoder_parity_decode_audio_mono_16k_vs_librosa"]
    rec_budget = m_only["recommended_peak_vram_mib_plus_15pct"]
    daemon_total_mib = 7168 + 1536 + 3584 + rec_budget + 2048
    lines += [
        "",
        "## 4. Production verification, VRAM & speed (`verify-prod`, RTX 5090, `HF_HUB_OFFLINE=1`)",
        "",
        f"- **Hardware / software:** `{verify_data['cuda_device']}`, "
        f"torch `{verify_data['torch_version']}`, "
        f"transformers `{verify_data['transformers_version']}`, "
        f"CUDA context baseline `{verify_data['cuda_context_baseline_mib']} MiB`.",
        "- **MOSS-Audio-4B alone (vendored, zero `trust_remote_code`):** `nvidia-smi` process "
        f"peak `{m_only['process_peak_vram_mib']} MiB` "
        f"(delta above context `{m_only['delta_above_cuda_context_mib']} MiB`, "
        f"+15% calibrated budget `{rec_budget} MiB`), "
        f"torch allocated `{m_only['torch_max_allocated_mib']} MiB`, "
        f"reserved `{m_only['torch_max_reserved_mib']} MiB`, load `{m_only['load_seconds']} s`.",
        f"- **Co-resident pair (`ParaSpeechCLAP + MOSS-4B`):** `nvidia-smi` process peak "
        f"`{pair_v['process_peak_vram_mib']} MiB` (<= 16,384 MiB audio-pair bar: "
        f"`{pair_v['fits_16gib_process_peak']}`), "
        f"torch allocated `{pair_v['torch_max_allocated_mib']} MiB`, "
        f"reserved `{pair_v['torch_max_reserved_mib']} MiB`.",
        "- **Full co-resident daemon note:** keeping `Qwen3-VL-Embedding-2B` (7,168 MiB) + "
        f"`Whisper small` (1,536 MiB) + `ParaSpeechCLAP` (3,584 MiB) + `MOSS-4B` "
        f"(`{rec_budget} MiB`) + 2,048 MiB headroom co-resident requires "
        f"`{daemon_total_mib} MiB` driver-free VRAM under `device=auto` "
        "(fits 32 GiB RTX 5090; falls back to CPU on 16-24 GiB cards).",
        f"- **Fidelity (16 stratified clips):** `ParaSpeechCLAP` exact match "
        f"`{pair_v['clap_exact_matches']}/{m_only['total_clips']}` (max abs score diff "
        f"`{pair_v['clap_worst_score_abs_diff']:.2e}`); "
        f"`MOSS-4B` empty=`{m_only['empty_captions']}`, "
        f"token-cap hits=`{m_only['hit_token_cap_count']}`, exact match vs `#3` cache "
        f"`{m_only['exact_match_count']}/{m_only['total_clips']}`, `Qwen3-VL-Embedding-2B` "
        f"cosine median `{m4_cos['median']:.4f}` "
        f"(min `{m4_cos['min']:.4f}`, max `{m4_cos['max']:.4f}`). "
        f"Decoder parity (`decode_audio_mono_16k` vs `librosa`, {dpar['n_clips']} clips): "
        f"exact `{dpar['exact_matches']}/{dpar['n_clips']}`, "
        f"cosine median `{dpar['cosine_median']:.4f}` (min `{dpar['cosine_min']:.4f}`).",
    ]
    xid_before_str = (
        str(verify_data["xid_before"])
        if verify_data["xid_before"] is not None
        else "unreadable (unprivileged dmesg)"
    )
    xid_after_str = (
        str(verify_data["xid_after"])
        if verify_data["xid_after"] is not None
        else "unreadable (unprivileged dmesg)"
    )
    run_gpu_utils = [
        r["gpu_util_median_pct"] for r in t8["runs"] if r.get("gpu_util_median_pct") is not None
    ]
    run_gpu_util_str = f"{int(statistics.median(run_gpu_utils))}%" if run_gpu_utils else "n/a"
    lim_gpu_util = t8.get("limiter_profile_gpu_util_pct")
    lim_gpu_util_str = f"{lim_gpu_util}%" if lim_gpu_util is not None else "n/a"
    step_d_cold_note = ", unwarmed Whisper first call" if e2e["whisper_small_gpu_s"] > 1.5 else ""
    whisper_cold_suffix = " (cold first call)" if e2e["whisper_small_gpu_s"] > 1.5 else ""
    lines += [
        f"- **Timed Clotho speed (descriptive, {t8['n_runs']} runs x {t8['n_clips']} clips = "
        f"{t8['audio_seconds_per_run']} s audio/run, warmup excluded):** "
        f"RTF median **`{t8['rtf_median']:.4f}`** "
        f"(range `{t8['rtf_min']:.4f}` to `{t8['rtf_max']:.4f}`), "
        f"`{t8['tokens_per_sec_median']:.1f}` tok/s "
        f"(range `{t8['tokens_per_sec_min']:.1f}` to `{t8['tokens_per_sec_max']:.1f}`), "
        f"GPU util median `{run_gpu_util_str}` (separate limiter profile `{lim_gpu_util_str}`), "
        f"Xid before/after `{xid_before_str}` / `{xid_after_str}`. "
        f"Limiter: {t8['limiter_note']}",
        f"- **Original `verify-prod` single-clip Step D (`{e2e['clip_id']}`, "
        f"{e2e['audio_seconds']} s{step_d_cold_note} + short "
        f"{e2e['moss_4b_new_tokens']}-token MOSS output):** "
        f"decode `{e2e['decode_s']} s`, Whisper small GPU `{e2e['whisper_small_gpu_s']} s`"
        f"{whisper_cold_suffix}, deterministic `{e2e['deterministic_features_s']} s`, "
        f"ParaSpeechCLAP `{e2e['paraspeechclap_gpu_s']} s`, "
        f"MOSS-4B `{e2e['moss_4b_gpu_s']} s` "
        f"({e2e['moss_4b_share_pct']}% of `{e2e['total_s']} s`), "
        f"Qwen3-VL embed `{e2e['qwen3_vl_embed_gpu_s']} s`.",
    ]
    if warmed_e2e_data is not None:
        wt = warmed_e2e_data["corpus_totals"]
        w_gpu_util = warmed_e2e_data.get("gpu_util_median_pct")
        w_gpu_util_str = f"{w_gpu_util}%" if w_gpu_util is not None else "n/a"
        lines.append(
            f"- **Warmed 8-clip E2E window breakdown ({warmed_e2e_data['n_clips']} stratified "
            f"Clotho clips, {warmed_e2e_data['total_audio_seconds']} s audio, explicit untimed "
            f"warmup on Whisper + ParaSpeechCLAP + MOSS-4B + Qwen3-VL):** "
            f"corpus totals: decode `{wt['decode_s']} s`, Whisper small GPU "
            f"`{wt['whisper_small_gpu_s']} s`, deterministic `{wt['deterministic_features_s']} s`, "
            f"ParaSpeechCLAP `{wt['paraspeechclap_gpu_s']} s`, MOSS-4B `{wt['moss_4b_gpu_s']} s` "
            f"(**{wt['moss_4b_share_pct']}%** of `{wt['total_s']} s`; per-clip median MOSS-4B "
            f"share **{warmed_e2e_data['median_clip_moss_4b_share_pct']}%**, median "
            f"`{warmed_e2e_data['median_clip_moss_4b_tokens']}` tokens/clip), "
            f"Qwen3-VL embed `{wt['qwen3_vl_embed_gpu_s']} s`; "
            f"GPU util median `{w_gpu_util_str}`, "
            f"CPU loadavg before/after `{warmed_e2e_data['cpu_loadavg_before']}` / "
            f"`{warmed_e2e_data['cpu_loadavg_after']}`, "
            f"competing GPU compute samples `{warmed_e2e_data['competing_gpu_compute_samples']}`, "
            f"dmesg readable `{warmed_e2e_data['dmesg_readable']}`."
        )

    lines += [
        "",
        "## 5. Pre-registered gate summary",
        "",
    ]
    for k, v in gates.items():
        lines.append(f"- `{k}`: **{v}**")

    if parity_data is not None or fixed_attr_summary is not None:
        lines += [
            "",
            "## 6. Post-hoc shipped fixed-model verification & `#3` cache root cause",
            "",
            "Disclosure: Sections 1, 3, and Rule 2 above scored `#3`'s cached "
            "`captions-moss-4b.jsonl` and `captions-moss-8b.jsonl` (which were generated with "
            "zeroed sinusoidal `inv_timescales`, so Rule 2's `+0.115` Qwen3-Omni lead over "
            "`moss-4b` compares working Qwen3-Omni against zeroed-PE MOSS-4B and is likely "
            "overstated). Section 2 (118 held-out Clotho clips) and the checks below evaluate "
            "the shipped fixed vendored `MossAudio4BCaptioner`.",
        ]
    if parity_data is not None:
        lines += [
            "",
            "### Controlled upstream `inv_timescales` parity check (RTX 5090, `transformers "
            f"{verify_data['transformers_version']}`)",
            "",
            f'- Upstream `MossAudioModel.from_pretrained(..., device_map="cuda:0")` (`#3`\'s '
            f"loader) left `SinusoidsPositionEmbedding.inv_timescales` at **`absmax = "
            f"{parity_data['zeroed_inv_timescales_absmax']}`**, reproducing `#3`'s cached "
            f"`captions-moss-4b.jsonl` **`{parity_data['zeroed_vs_issue3_cache_exact_matches']}/"
            f"{len(parity_data['zeroed_vs_issue3_cache_checked_ids'])}`** "
            f"(`{', '.join(parity_data['zeroed_vs_issue3_cache_checked_ids'])}`, including "
            f"`clotho:5663` where `#3` hallucinated a male speaker on a chiming tower bell).",
            f"- Restoring `inv_timescales` (`absmax = "
            f"{parity_data['restored_inv_timescales_absmax']}`) in upstream `MossAudioModel` "
            f"matched our shipped vendored `MossAudio4BCaptioner` **"
            f"`{parity_data['restored_vs_vendored_exact_matches']}/"
            f"{parity_data['restored_vs_vendored_total_clips']}`** (`100%` exact match across "
            "all 16 stratified clips).",
        ]
    if fixed_attr_summary is not None:
        lines += [
            "",
            "### Shipped fixed vendored `MossAudio4BCaptioner` dense voice-attribute preservation "
            f"(all {fixed_attr_summary['n_clips']} CREMA-D + RAVDESS clips, "
            "`Qwen3-VL-Embedding-2B`)",
            "",
            f"Empty captions: `{fixed_attr_summary['empty_captions']}`, token-cap hits: "
            f"`{fixed_attr_summary['hit_token_cap_count']}`, verbatim ParaSpeechCLAP voice "
            f"prefix preserved: `{fixed_attr_summary['voice_prefix_verbatim_count']}/"
            f"{fixed_attr_summary['n_clips']}`.",
            "",
            "| System | Dense Primary | Δ vs `paraspeechclap` (clip 95% CI) "
            "| Δ (actor-clustered 95% CI) | CREMA-D g / e | RAVDESS g / e |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for sname in ("paraspeechclap", "paraspeechclap+moss-4b-fixed", "moss-4b-fixed"):
            a = fixed_attr_summary["systems"][sname]
            cg, ce = a["crema-d"]["gender_balanced_acc"], a["crema-d"]["emotion_balanced_acc"]
            rg, re_ = a["ravdess"]["gender_balanced_acc"], a["ravdess"]["emotion_balanced_acc"]
            lines.append(
                f"| `{sname}` | **{a['primary']:.3f}** | {fmt_ci(a['vs_paraspeechclap_clip'])} | "
                f"{fmt_ci(a['vs_paraspeechclap_actor'])} | "
                f"{cg:.3f} / {ce:.3f} | {rg:.3f} / {re_:.3f} |"
            )
        sc = fixed_attr_summary["span_contradictions"]
        lines.append("")
        lines.append(
            "Span-level `{voice}` vs `{sound}` contradiction diagnostics (fixed vendored MOSS-4B): "
            f"gender `{sc['gender_contradiction_rate']:.3f}` (n={sc['gender_both_named']}), "
            f"emotion `{sc['emotion_contradiction_rate']:.3f}` (n={sc['emotion_both_named']})."
        )

    out_stem.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[report] wrote {out_stem}.json and {out_stem}.md", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_ret = sub.add_parser("retrieval", help="Clotho MRR (Qwen3-VL + OmniEVIE) & dense attrs")
    p_ret.add_argument("--gdn-kernel", choices=("torch", "fla"), default="torch")
    sub.add_parser("verify-prod", help="Live offline RTX 5090 fidelity, VRAM, and timed RTF")
    sub.add_parser("heldout", help="Score 118 untouched held-out Clotho clips")
    sub.add_parser(
        "verify-fixed",
        help="Shipped fixed-model 432-clip attrs, warmed 8-clip E2E, and upstream parity",
    )
    p_rep = sub.add_parser("report", help="Write evals/results/audio_sound_pass_v1.{json,md}")
    p_rep.add_argument(
        "--out",
        type=Path,
        default=_REPO / "evals" / "results" / "audio_sound_pass_v1",
    )

    args = parser.parse_args(argv)
    if args.cmd == "retrieval":
        run_retrieval(gdn_kernel=args.gdn_kernel)
    elif args.cmd == "verify-prod":
        run_verify_prod()
    elif args.cmd == "heldout":
        run_heldout()
    elif args.cmd == "verify-fixed":
        run_verify_fixed()
    elif args.cmd == "report":
        run_report(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
