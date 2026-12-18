"""How long upgrading an index holds the write lock against another writer (media-index#93).

Protocol: each run byte-copies an index from before ``file_vectors.model_id`` next to it,
syncs the copy and drops it from the page cache, then opens it with one side's source tree
while a second process takes the write lock (``BEGIN IMMEDIATE`` and ``COMMIT``) every 50 ms
and records each wait. That writer starts before the copy is opened and stops once
``MediaIndexStore`` has returned and closed. The opener wraps ``_write_transaction`` and
``_init_schema`` to time, per phase of the post-init fills, the work each write transaction
does before COMMIT and the COMMIT itself (WAL writes, then any automatic checkpoint).

Sides run in ABBA order (``--pairs`` pairs; the side that goes first alternates). The
reported effect is on two per-run maxima: the longest model id fill chunk's work before COMMIT
and the writer's longest wait. Each is tested with an exact two-sided sign-flip permutation
test on the paired differences. Every run also hashes ``(path, layout_space_id, model_id)``
over all file vectors and counts rows left without a model id, so a side that fills less
cannot pass. 6 pairs give a smallest p-value of 2/64. Each writer wait over 1 s is split by
what the opener was doing meanwhile, from wall-clock timelines both processes record (see
``attribute``). Load evidence: the 1-minute load average and the 60 s I/O pressure
(``some``) before and after each run.

    python evals/model_id_fill_lock.py --db /path/to/legacy.db \\
        --side main=/path/to/main/src --side branch=/path/to/branch/src --pairs 6 \\
        --out evals/results/model_id_fill_lock_v1

Each run's JSON line is appended to ``OUT.jsonl`` as it ends, so a stopped run keeps every
finished one; ``--summarize`` rebuilds ``OUT.json`` and prints it from that file alone.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import itertools
import json
import os
import shutil
import sqlite3
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

PHASES = (
    ("file_vectors_model_id_decide", "decide"),
    ("file_vectors_model_id_backfill", "model_fill"),
    ("alpha_image_ephemeral_vectors_evict", "evict"),
    ("alpha_image_variant_vectors_evict", "evict"),
    ("file_vectors_alpha_unchecked_mark", "mark"),
    ("file_vectors_unit_count_backfill", "unit_count"),
    ("video_visual_file_vectors_repool", "video"),
    ("video_visual_variant_vectors_repool", "video"),
    ("video_visual_ephemeral_vectors_evict", "video"),
)
WRITER_PERIOD_S = 0.05


def _load_and_io() -> tuple[float, float]:
    load = float(Path("/proc/loadavg").read_text().split()[0])
    io = 0.0
    with contextlib.suppress(OSError):
        for line in Path("/proc/pressure/io").read_text().splitlines():
            if line.startswith("some"):
                io = float(line.split()[2].split("=")[1])
    return load, io


def writer(db: str, stop: str) -> None:
    """Take the write lock every 50 ms until ``stop`` exists; print the waits as JSON."""
    conn = sqlite3.connect(db, timeout=30, isolation_level=None)
    waits: list[float] = []
    long_waits: list[list[float]] = []  # [wall start, BEGIN s, COMMIT s] of waits over 0.5 s
    busy = 0
    while not os.path.exists(stop):
        wall = time.time()
        t0 = time.perf_counter()
        try:
            conn.execute("BEGIN IMMEDIATE")
            t1 = time.perf_counter()
            conn.execute("COMMIT")
            t2 = time.perf_counter()
            waits.append(t2 - t0)
            if t2 - t0 > 0.5:
                long_waits.append([round(wall, 3), round(t1 - t0, 3), round(t2 - t1, 3)])
        except sqlite3.OperationalError:
            busy += 1
        time.sleep(WRITER_PERIOD_S)
    waits.sort()
    print(
        json.dumps(
            {
                "max_wait_s": round(max(waits, default=0.0), 3),
                "p99_wait_s": round(waits[int(len(waits) * 0.99)] if waits else 0.0, 3),
                "waits_over_1s": sum(w > 1.0 for w in waits),
                "attempts": len(waits),
                "busy_timeouts": busy,
                "long_waits": long_waits,
            }
        )
    )


def opener(db: str, src: str) -> None:
    """Open ``db`` with the ``media_index`` under ``src``; print its lock holds as JSON."""
    sys.path.insert(0, src)
    from media_index import store as store_module
    from media_index.store import MediaIndexStore

    work: defaultdict[str, list[float]] = defaultdict(list)
    commits: defaultdict[str, list[float]] = defaultdict(list)
    write_transaction = MediaIndexStore._write_transaction
    init_schema = MediaIndexStore._init_schema
    init_s: list[float] = []
    # [phase, wall times: lock requested, lock held, work done, COMMIT returned]
    timeline: list[tuple[str, float, float, float, float]] = []

    def phase(store: MediaIndexStore) -> str:
        keys = {str(r[0]) for r in store._conn.execute("SELECT key FROM store_meta")}
        return next((name for key, name in PHASES if key in keys), "other")

    @contextlib.contextmanager
    def timed(store: MediaIndexStore) -> Iterator[float]:
        name = phase(store)
        requested = time.time()
        with write_transaction(store) as now:
            held = time.time()
            t0 = time.perf_counter()
            yield now
            t1 = time.perf_counter()
            done = time.time()
        work[name].append(t1 - t0)
        commits[name].append(time.perf_counter() - t1)
        timeline.append((name, requested, held, done, time.time()))

    def timed_init(store: MediaIndexStore) -> None:
        wall = time.time()
        t0 = time.perf_counter()
        init_schema(store)
        init_s.append(time.perf_counter() - t0)
        timeline.append(("init", wall, wall, wall + init_s[-1], wall + init_s[-1]))

    MediaIndexStore._write_transaction = timed  # type: ignore[method-assign,assignment]
    MediaIndexStore._init_schema = timed_init  # type: ignore[method-assign,assignment]
    t0 = time.perf_counter()
    MediaIndexStore(Path(db)).close()
    total = time.perf_counter() - t0

    h = hashlib.sha256()
    with contextlib.closing(sqlite3.connect(db)) as conn:
        for row in conn.execute(
            "SELECT path, layout_space_id, model_id FROM file_vectors ORDER BY 1, 2"
        ):
            h.update(repr(row).encode())
        unfilled = int(
            conn.execute("SELECT COUNT(*) FROM file_vectors WHERE model_id IS NULL").fetchone()[0]
        )
        rows = int(conn.execute("SELECT COUNT(*) FROM file_vectors").fetchone()[0])
        meta = sorted(str(r[0]) for r in conn.execute("SELECT key FROM store_meta"))
    print(
        json.dumps(
            {
                "src": store_module.__file__,
                "chunk_rows": getattr(store_module, "_MODEL_ID_BACKFILL_CHUNK_ROWS", None),
                "open_s": round(total, 3),
                "init_s": round(init_s[0], 3),
                "txs": {k: len(v) for k, v in work.items()},
                "max_work_s": {k: round(max(v), 3) for k, v in work.items()},
                "sum_work_s": {k: round(sum(v), 3) for k, v in work.items()},
                "max_commit_s": {k: round(max(v), 3) for k, v in commits.items()},
                "file_vectors": rows,
                "unfilled": unfilled,
                "model_ids_sha": h.hexdigest()[:16],
                "meta_keys": meta,
                "timeline": [[t[0], *(round(x, 3) for x in t[1:])] for t in timeline],
            }
        )
    )


def _drop_cache(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def run_once(base: Path, label: str, src: Path, pair: int) -> dict[str, Any]:
    """Open a cold copy of ``base`` with ``src`` against the 50 ms writer."""
    db = base.with_name(f"fill-lock-{label}-{pair}.db")
    stop = base.with_name(f"fill-lock-{label}-{pair}.stop")
    paths = [db, Path(f"{db}-wal"), Path(f"{db}-shm"), stop]
    for p in paths:
        p.unlink(missing_ok=True)
    try:
        shutil.copyfile(base, db)
        _drop_cache(db)
        with contextlib.closing(sqlite3.connect(db)) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
        before = _load_and_io()
        script = str(Path(__file__).resolve())
        nice = ["nice", "-n", "10", sys.executable, "-I", script]
        w = subprocess.Popen([*nice, "--writer", str(db), str(stop)], stdout=subprocess.PIPE)
        time.sleep(0.3)
        out = subprocess.run(
            [*nice, "--opener", str(db), str(src)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        stop.touch()
        w_out, _ = w.communicate()
        after = _load_and_io()
        return {
            "label": label,
            "pair": pair,
            "load_1m": [before[0], after[0]],
            "io_some_avg60": [before[1], after[1]],
            "open": json.loads(out),
            "writer": json.loads(w_out),
        }
    finally:
        for p in paths:
            p.unlink(missing_ok=True)


def sign_flip_p(diffs: list[float]) -> float:
    """Exact two-sided sign-flip permutation p-value for the mean of paired differences."""
    observed = abs(sum(diffs))
    hits = total = 0
    for signs in itertools.product((1.0, -1.0), repeat=len(diffs)):
        total += 1
        hits += abs(sum(s * d for s, d in zip(signs, diffs, strict=True))) >= observed - 1e-12
    return hits / total


def attribute(run: dict[str, Any], min_wait_s: float = 1.0) -> list[dict[str, Any]]:
    """Split each writer wait over ``min_wait_s`` by what the opener did meanwhile: waiting
    for the lock, a phase's work before COMMIT, its COMMIT (WAL writes, then any automatic
    checkpoint, which runs after the lock is released), or nothing (the pauses)."""
    out = []
    for start, begin_s, commit_s in run["writer"]["long_waits"]:
        if begin_s + commit_s < min_wait_s:
            continue
        end = start + begin_s + commit_s
        parts: defaultdict[str, float] = defaultdict(float)
        for name, requested, held, done, committed in run["open"]["timeline"]:
            for part, lo, hi in (
                ("lock_wait", requested, held),
                (f"work:{name}", held, done),
                (f"commit:{name}", done, committed),
            ):
                parts[part] += max(0.0, min(hi, end) - max(lo, start))
        parts["other"] = max(0.0, end - start - sum(parts.values()))
        out.append(
            {
                "wait_s": round(end - start, 3),
                "begin_s": begin_s,
                "commit_s": commit_s,
                "overlap_s": {k: round(v, 3) for k, v in sorted(parts.items()) if v >= 0.005},
            }
        )
    return out


def summarize(runs: list[dict[str, Any]], labels: list[str]) -> dict[str, Any]:
    by: dict[tuple[str, int], dict[str, Any]] = {(r["label"], r["pair"]): r for r in runs}
    pairs = sorted({r["pair"] for r in runs if all((lab, r["pair"]) in by for lab in labels)})
    metrics: dict[str, Callable[[dict[str, Any]], float]] = {
        "model_fill_max_work_s": lambda r: r["open"]["max_work_s"].get("model_fill", 0.0),
        "model_fill_max_commit_s": lambda r: r["open"]["max_commit_s"].get("model_fill", 0.0),
        "writer_max_wait_s": lambda r: r["writer"]["max_wait_s"],
        "writer_waits_over_1s": lambda r: r["writer"]["waits_over_1s"],
        "open_s": lambda r: r["open"]["open_s"],
    }
    out: dict[str, Any] = {"pairs": len(pairs), "sides": {}, "paired": {}, "long_waits": {}}
    for lab in labels:
        rs = [by[(lab, p)] for p in pairs]
        out["sides"][lab] = {
            name: {
                "median": statistics.median(f(r) for r in rs),
                "min": min(f(r) for r in rs),
                "max": max(f(r) for r in rs),
            }
            for name, f in metrics.items()
        } | {
            "model_fill_txs": sorted({r["open"]["txs"].get("model_fill", 0) for r in rs}),
            "unfilled": sorted({r["open"]["unfilled"] for r in rs}),
            "model_ids_sha": sorted({r["open"]["model_ids_sha"] for r in rs}),
            "load_1m": [min(min(r["load_1m"]) for r in rs), max(max(r["load_1m"]) for r in rs)],
            "io_some_avg60": [
                min(min(r["io_some_avg60"]) for r in rs),
                max(max(r["io_some_avg60"]) for r in rs),
            ],
        }
        out["long_waits"][lab] = {str(p): attribute(by[(lab, p)]) for p in pairs}
    if len(labels) == 2:
        a, b = labels
        for name, f in metrics.items():
            diffs = [f(by[(b, p)]) - f(by[(a, p)]) for p in pairs]
            out["paired"][name] = {
                "diffs": [round(d, 3) for d in diffs],
                "p_sign_flip": sign_flip_p(diffs) if diffs else None,
            }
    return out


def main() -> None:
    if sys.argv[1:2] == ["--writer"]:
        writer(sys.argv[2], sys.argv[3])
        return
    if sys.argv[1:2] == ["--opener"]:
        opener(sys.argv[2], sys.argv[3])
        return
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", type=Path, help="index from before file_vectors.model_id")
    ap.add_argument("--side", action="append", required=True, help="LABEL=SRC_DIR, twice")
    ap.add_argument("--pairs", type=int, default=6)
    ap.add_argument("--first-pair", type=int, default=0, help="to add pairs to OUT.jsonl")
    ap.add_argument("--out", type=Path, required=True, help="path stem for .jsonl and .json")
    ap.add_argument("--summarize", action="store_true", help="only summarize OUT.jsonl")
    args = ap.parse_args()
    sides = [tuple(s.split("=", 1)) for s in args.side]
    labels = [lab for lab, _ in sides]
    jsonl = args.out.with_suffix(".jsonl")
    if not args.summarize:
        if args.db is None:
            ap.error("--db is required unless --summarize")
        for pair in range(args.first_pair, args.first_pair + args.pairs):
            order = sides if pair % 2 == 0 else sides[::-1]
            for label, src in order:
                run = run_once(args.db.resolve(), label, Path(src).resolve(), pair)
                with jsonl.open("a") as f:
                    f.write(json.dumps(run) + "\n")
                o, w = run["open"], run["writer"]
                print(
                    f"pair {pair} {label}: fill max work {o['max_work_s'].get('model_fill')} s "
                    f"over {o['txs'].get('model_fill')} txs, writer max wait "
                    f"{w['max_wait_s']} s, open {o['open_s']} s, load {run['load_1m']}",
                    flush=True,
                )
    runs = [json.loads(line) for line in jsonl.read_text().splitlines() if line.strip()]
    summary = summarize(runs, labels)
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
