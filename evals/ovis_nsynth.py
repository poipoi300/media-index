"""Reproduce the published MMEB-v3 NSynth test score using the pinned Ovis checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
from pathlib import Path
from typing import Any, cast

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE.parent), str(_HERE)]

from evals.ovis_protocol import OVIS_LAST_TOKEN, OVIS_MODEL_ID, OVIS_REVISION  # noqa: E402
from evals.run_bakeoff import (  # noqa: E402
    check_condition,
    load_reps,
    runtime_info,
    save_reps,
    write_json,
)

CONDITION = f"{OVIS_LAST_TOKEN}-nsynth-test"
QUERY_TEXT = "Recognize the musical instrument category of the audio."
QUERIES = 1000
PUBLISHED_HITS = 979
TOLERANCE_HITS = 20
TARGETS_SHA256 = "525ab3efd974862b4ac3e0a10a0a19c31f1272add9b3a9511fbcaa7d604db907"
FILES = {
    "query": "591481e2a607fbcd15e363013861a9bda6317d984775fc5593cf890b169f8e79",
    "qrels": "10f6d56229d5a04aa5eb74ba71c96261ceb73541fc27fa117496a300ada596e5",
    "corpus_labels": "0a03bb62ca672c2d9c46a8d0c1c262a2189756e8285cf73b526c6f61d02238df",
}


def identity() -> dict[str, Any]:
    return {
        "condition": CONDITION,
        "model": OVIS_MODEL_ID,
        "revision": OVIS_REVISION,
        "query_text": QUERY_TEXT,
        "files_sha256": FILES,
    }


def within_tolerance(hits: int) -> bool:
    return abs(hits - PUBLISHED_HITS) <= TOLERANCE_HITS


def targets_sha256(targets: dict[str, int]) -> str:
    raw = json.dumps(targets, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def require_pass(run_dir: Path) -> None:
    """Require the pinned NSynth condition to have a complete passing result."""
    path = run_dir / CONDITION / "result.json"
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
        rows = result["predictions"]
        targets = {row["query_id"]: row["target"] for row in rows}
        hits = sum(row["target"] == row["prediction"] for row in rows)
        valid = (
            all(result.get(key) == value for key, value in identity().items())
            and result.get("passed") is True
            and result.get("queries") == len(targets) == len(rows) == QUERIES
            and all(isinstance(qid, str) and qid for qid in targets)
            and all(
                type(row[key]) is int and 0 <= row[key] < 10
                for row in rows
                for key in ("target", "prediction")
            )
            and result.get("hits") == hits
            and within_tolerance(hits)
            and targets_sha256(targets) == TARGETS_SHA256
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"A valid NSynth pass is required at {path}") from exc
    if not valid:
        raise ValueError(f"A valid NSynth pass is required at {path}")


def load_task(task_dir: Path) -> tuple[Any, list[str], dict[str, int]]:
    """Read the three official files from the extracted NSynth test archive."""
    import polars as pl  # type: ignore[import-not-found]

    tables = {}
    for name, expected in FILES.items():
        path = task_dir / f"{name}.parquet"
        with path.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                raise ValueError(f"MMEB-v3 NSynth test file does not match: {path}")
        tables[name] = pl.read_parquet(path)

    queries = tables["query"]
    ids = queries["query-id"].to_list()
    labels = tables["corpus_labels"].sort(pl.col("corpus-id").cast(pl.Int32))
    corpus = labels["text"].to_list()
    cols = {cid: i for i, cid in enumerate(labels["corpus-id"])}
    targets = {
        qid: cols[cid] for qid, cid, relevance in tables["qrels"].iter_rows() if relevance == 1
    }
    if len(ids) != QUERIES or len(targets) != QUERIES or set(ids) != targets.keys():
        raise ValueError("Incomplete NSynth test queries or relevance judgments")
    if len(corpus) != 10 or len(set(corpus)) != 10:
        raise ValueError("Expected ten distinct NSynth test instrument labels")
    if [corpus[targets[qid]] for qid in ids] != queries["label"].to_list() or targets_sha256(
        targets
    ) != TARGETS_SHA256:
        raise ValueError("NSynth query labels and relevance judgments disagree")
    return queries.select("query-id", "audio"), corpus, targets


def decode_query(audio: dict[str, Any]) -> np.ndarray:
    import soundfile as sf  # type: ignore[import-not-found]

    waveform = np.asarray(audio["array"], dtype=np.float32)
    if audio["sampling_rate"] != 16000 or waveform.shape != (64000,):
        raise ValueError("Expected a four-second, 16 kHz mono NSynth waveform")
    # Match VLM2Vec's PCM16 WAV materialization of the parquet arrays.
    buffer = io.BytesIO()
    sf.write(buffer, waveform, 16000, format="WAV", subtype="PCM_16")
    buffer.seek(0)
    return cast(np.ndarray, sf.read(buffer, dtype="float32")[0])


def predictions(scores: np.ndarray, expected_queries: int) -> np.ndarray:
    if scores.shape != (expected_queries, 10) or not np.isfinite(scores).all():
        raise ValueError("Incomplete or non-finite NSynth scores")
    return np.argsort(-scores, axis=1)[:, 0]


def run(task_dir: Path, run_dir: Path) -> bool:
    from bakeoff_encoders import OvisOmniEncoder  # type: ignore[import-not-found]

    queries, labels, targets_by_id = load_task(task_dir)
    ids = queries["query-id"].to_list()
    output = run_dir / CONDITION
    output.mkdir(parents=True, exist_ok=True)
    condition = identity()
    check_condition(output, condition, create=True)
    checkpoint = output / "query-reps.npz"
    encoded = load_reps(checkpoint, single_vector=True)
    if not encoded.keys() <= targets_by_id.keys():
        raise ValueError("NSynth checkpoint contains unexpected queries")
    enc = OvisOmniEncoder()
    enc.load()
    try:
        label_reps = np.stack(enc.encode_chunk("text", labels))
        last_save = time.monotonic()
        for batch in queries.iter_slices(enc.batch_size):
            rows = [(qid, audio) for qid, audio in batch.iter_rows() if qid not in encoded]
            if not rows:
                continue
            reps = enc.encode_native_audio(
                [decode_query(audio) for _, audio in rows], query_text=QUERY_TEXT
            )
            encoded.update((row[0], rep) for row, rep in zip(rows, reps, strict=True))
            if time.monotonic() - last_save >= 120:
                save_reps(checkpoint, encoded)
                last_save = time.monotonic()
        save_reps(checkpoint, encoded)
    finally:
        enc.unload()

    scores = np.stack([encoded[qid] for qid in ids]) @ label_reps.T
    answers = np.array([targets_by_id[qid] for qid in ids])
    predicted = predictions(scores, len(ids))
    hits = int(np.count_nonzero(predicted == answers))
    passed = within_tolerance(hits)
    write_json(
        output / "result.json",
        {
            **condition,
            "published_hits": PUBLISHED_HITS,
            "tolerance_hits": TOLERANCE_HITS,
            "queries": len(ids),
            "hits": hits,
            "hit_at_1": hits / len(ids),
            "passed": passed,
            "labels": labels,
            "predictions": [
                {"query_id": qid, "target": int(expected), "prediction": int(actual)}
                for qid, expected, actual in zip(ids, answers, predicted, strict=True)
            ],
            "runtime": runtime_info(),
        },
    )
    print(f"{CONDITION}: {hits}/{len(ids)} Hit@1 (published {PUBLISHED_HITS}/{QUERIES})")
    return passed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-dir", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    return 0 if run(args.task_dir, args.run_dir) else 1


if __name__ == "__main__":
    raise SystemExit(main())
