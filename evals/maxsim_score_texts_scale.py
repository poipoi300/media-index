"""Whole-index OmniEVIE text axes and search: store reads and end-to-end time (media-index#92).

Protocol: each run is a fresh process that imports one side's ``media_index`` source tree,
opens a copy of an OmniEVIE index (opened once beforehand, so no run migrates it) and calls
the real ``MediaIndexer.score_texts`` or ``MediaIndexer.search`` over the whole root. Only
the query encoder is replaced: the backend returns fixed pseudo-random gated query tokens
(and a fixed query vector for ``search``), seeded by the text, so no GPU or model is used
and both sides score the same queries. The store methods each call uses are wrapped to time
the store reads apart from decoding and scoring.

A ``cold`` run syncs the database and drops it from the page cache with
``posix_fadvise(DONTNEED)`` after the store is opened and before the timed call. A ``warm``
run makes the call once untimed, then times it. Sides run in ABBA order within each pair
(the side that goes first alternates), for every (index, call, cold or warm) condition. A
side is called faster for a condition when an exact two-sided sign-flip permutation test on
the paired log ratios of the end-to-end times rejects at 0.05; 6 pairs give a smallest
p-value of 2/64. Each run's reply is hashed as serialized JSON, dict order included, so the
two sides must agree byte for byte. Load evidence: 1-minute load average and 60 s I/O
pressure (``some``) before and after each run.

    python evals/maxsim_score_texts_scale.py --db netpad=/copy/netpad.db \\
        --db synth50k=/copy/synth50k.db --root /photos \\
        --side main=/main/src --side branch=/branch/src --pairs 6 \\
        --out evals/results/maxsim_score_texts_scale_v1

Each run's JSON line is appended to ``OUT.jsonl`` as it ends; ``--summarize`` rebuilds
``OUT.json`` from that file alone. Only counts and hashes are recorded, never file names.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import itertools
import json
import math
import os
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

SPACE = "tencent/OmniEVIE-4B:multi_vector_int8:omnievie-v2-d64:mean"
TEXTS = ["a dog on a beach", "red car at night", "handwritten notes"]
QUERY = "a dog on a beach"
STORE_READS = (
    "load_vectors",
    "layout_stamps",
    "load_unit_vectors",
    "load_unit_scoring_rows",
    "unit_texts",
    "fts_search_units",
)
CALLS = ("score_texts", "search")
TEMPS = ("cold", "warm")
WARM_SCORE = ("score_texts", "warm")


def _seed(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "little")


class FixedQueryBackend:
    """The OmniEVIE backend's layout identity and text-axis flag, with fixed queries."""

    model_id = "tencent/OmniEVIE-4B"
    dim = 64
    maxsim_text_axes = True

    def layout_space_id(self, pool: str) -> str:
        return SPACE

    def encode_query_with_weights(
        self, text: str, *, target: str = "general", device: str = "cpu"
    ) -> SimpleNamespace:
        rng = np.random.default_rng(_seed(f"{target}:{text}"))
        n = 12
        return SimpleNamespace(
            vectors=rng.standard_normal((n, self.dim)).astype(np.float32),
            weights=rng.random(n).astype(np.float32),
        )

    def encode_texts(self, texts: list[str], **_: object) -> np.ndarray:
        rows = []
        for text in texts:
            v = np.random.default_rng(_seed(text)).standard_normal(self.dim).astype(np.float32)
            rows.append(v / np.linalg.norm(v))
        return np.stack(rows)


class CpuSlot:
    @contextlib.asynccontextmanager
    async def inference_slot(self, device: str) -> AsyncIterator[str]:
        yield "cpu"


def _load_and_io() -> tuple[float, float]:
    load = float(Path("/proc/loadavg").read_text().split()[0])
    io = 0.0
    with contextlib.suppress(OSError):
        for line in Path("/proc/pressure/io").read_text().splitlines():
            if line.startswith("some"):
                io = float(line.split()[2].split("=")[1])
    return load, io


def _drop_cache(db: Path) -> None:
    for p in (db, Path(f"{db}-wal")):
        if p.exists():
            fd = os.open(p, os.O_RDONLY)
            try:
                os.fsync(fd)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)


def child(src: str, db: str, root: str, call: str, temp: str) -> None:
    """One timed call with the ``media_index`` under ``src``; print it as JSON."""
    sys.path.insert(0, src)
    import media_index
    from media_index.indexer import MediaIndexer
    from media_index.store import MediaIndexStore

    store = MediaIndexStore(Path(db))
    reads: defaultdict[str, float] = defaultdict(float)
    for name in STORE_READS:
        method = getattr(store, name, None)
        if method is None:
            continue

        def timed(*args: Any, _m: Callable[..., Any] = method, _n: str = name, **kw: Any) -> Any:
            t0 = time.perf_counter()
            try:
                return _m(*args, **kw)
            finally:
                reads[_n] += time.perf_counter() - t0

        setattr(store, name, timed)
    indexer = object.__new__(MediaIndexer)
    indexer.store = store
    indexer.backend = FixedQueryBackend()  # type: ignore[assignment]
    indexer.gpu = CpuSlot()  # type: ignore[assignment]
    indexer.default_pool = "mean"

    async def once() -> dict[str, Any]:
        if call == "score_texts":
            return await indexer.score_texts(roots=[root], texts=TEXTS)
        return await indexer.search(query=QUERY, roots=[root], limit=50)

    if temp == "warm":
        asyncio.run(once())
    else:
        _drop_cache(Path(db))
    reads.clear()
    t0 = time.perf_counter()
    reply = asyncio.run(once())
    total = time.perf_counter() - t0
    store.close()
    body = json.dumps(reply).encode()
    count = len(reply["scores"]) if call == "score_texts" else len(reply["hits"])
    print(
        json.dumps(
            {
                "src": media_index.__file__,
                "total_s": round(total, 4),
                "store_s": {k: round(v, 4) for k, v in reads.items()},
                "store_total_s": round(sum(reads.values()), 4),
                "items": count,
                "reply_sha": hashlib.sha256(body).hexdigest()[:16],
            }
        )
    )


def sign_flip_p(diffs: list[float]) -> float:
    """Exact two-sided sign-flip permutation p-value for the mean of paired differences."""
    observed = abs(sum(diffs))
    hits = total = 0
    for signs in itertools.product((1.0, -1.0), repeat=len(diffs)):
        total += 1
        hits += abs(sum(s * d for s, d in zip(signs, diffs, strict=True))) >= observed - 1e-12
    return hits / total


def summarize(runs: list[dict[str, Any]], labels: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    conditions = sorted({(r["db"], r["call"], r["temp"]) for r in runs})
    for cond in conditions:
        by = {(r["label"], r["pair"]): r for r in runs if (r["db"], r["call"], r["temp"]) == cond}
        pairs = sorted({p for _, p in by if all((lab, p) in by for lab in labels)})
        entry: dict[str, Any] = {"pairs": len(pairs)}
        for lab in labels:
            rs = [by[(lab, p)] for p in pairs]
            entry[lab] = {
                "total_s_median": statistics.median(r["res"]["total_s"] for r in rs),
                "total_s_range": [
                    min(r["res"]["total_s"] for r in rs),
                    max(r["res"]["total_s"] for r in rs),
                ],
                "store_s_median": statistics.median(r["res"]["store_total_s"] for r in rs),
                "store_s_range": [
                    min(r["res"]["store_total_s"] for r in rs),
                    max(r["res"]["store_total_s"] for r in rs),
                ],
                "items": sorted({r["res"]["items"] for r in rs}),
                "reply_sha": sorted({r["res"]["reply_sha"] for r in rs}),
                "load_1m": [min(min(r["load_1m"]) for r in rs), max(max(r["load_1m"]) for r in rs)],
                "io_some_avg60": [
                    min(min(r["io_some_avg60"]) for r in rs),
                    max(max(r["io_some_avg60"]) for r in rs),
                ],
            }
        if len(labels) == 2 and pairs:
            a, b = labels
            for key in ("total_s", "store_total_s"):
                logs = [math.log(by[(b, p)]["res"][key] / by[(a, p)]["res"][key]) for p in pairs]
                entry[f"{key}_ratio_{b}_over_{a}"] = {
                    "geomean": round(math.exp(statistics.fmean(logs)), 4),
                    "p_sign_flip": sign_flip_p(logs),
                }
            entry["identical_replies"] = entry[a]["reply_sha"] == entry[b]["reply_sha"]
        out["/".join(cond)] = entry
    return out


def main() -> None:
    if sys.argv[1:2] == ["--child"]:
        child(*sys.argv[2:7])
        return
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", action="append", default=[], help="LABEL=DB (an OmniEVIE index)")
    ap.add_argument("--root", help="the indexed root every call scores")
    ap.add_argument("--side", action="append", required=True, help="LABEL=SRC_DIR, twice")
    ap.add_argument("--pairs", type=int, default=6)
    ap.add_argument("--out", type=Path, required=True, help="path stem for .jsonl and .json")
    ap.add_argument("--summarize", action="store_true", help="only summarize OUT.jsonl")
    args = ap.parse_args()
    sides = [tuple(s.split("=", 1)) for s in args.side]
    labels = [lab for lab, _ in sides]
    jsonl = args.out.with_suffix(".jsonl")
    if not args.summarize:
        if not args.db or not args.root:
            ap.error("--db and --root are required unless --summarize")
        dbs = [tuple(d.split("=", 1)) for d in args.db]
        script = str(Path(__file__).resolve())
        for _, db in dbs:  # migrate once, so no timed run writes
            subprocess.run(
                [sys.executable, "-I", script, "--child", sides[0][1], db, args.root, *WARM_SCORE],
                check=True,
                capture_output=True,
            )
        nice_child = ["nice", "-n", "10", sys.executable, "-I", script, "--child"]
        for pair in range(args.pairs):
            for (db_label, db), call, temp in itertools.product(dbs, CALLS, TEMPS):
                order = sides if pair % 2 == 0 else sides[::-1]
                for label, src in order:
                    before = _load_and_io()
                    res = subprocess.run(
                        [*nice_child, str(Path(src).resolve()), db, args.root, call, temp],
                        check=True,
                        capture_output=True,
                        text=True,
                    ).stdout
                    after = _load_and_io()
                    run = {
                        "label": label,
                        "pair": pair,
                        "db": db_label,
                        "call": call,
                        "temp": temp,
                        "load_1m": [before[0], after[0]],
                        "io_some_avg60": [before[1], after[1]],
                        "res": json.loads(res),
                    }
                    with jsonl.open("a") as f:
                        f.write(json.dumps(run) + "\n")
                    r = run["res"]
                    print(
                        f"pair {pair} {db_label} {call} {temp} {label}: {r['total_s']} s, "
                        f"store {r['store_total_s']} s, {r['items']} items, "
                        f"sha {r['reply_sha']}, load {run['load_1m']}",
                        flush=True,
                    )
    runs = [json.loads(line) for line in jsonl.read_text().splitlines() if line.strip()]
    summary = summarize(runs, labels)
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
