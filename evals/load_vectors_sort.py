"""``load_vectors`` with its SQL sort and with a Python sort (media-index#97).

Protocol: each run is a fresh process that imports one side's ``media_index`` source tree,
opens a copy of an index (opened once beforehand, so no run migrates it) and times one
``MediaIndexStore.load_vectors`` call shaped as its callers make it. A ``cold`` run syncs the
database and drops it from the page cache with ``posix_fadvise(DONTNEED)`` after the store is
opened; a ``warm`` run makes the call once untimed, then times it. Every returned row is
hashed, all fields in order and the vector's bytes included, so both sides must return the
same rows in the same order.

Both sides run once per pair for every (case, cold or warm) condition, in ABBA order: the side
that goes first alternates from pair to pair. The decision rule is preregistered in
``evals/results/load_vectors_sort_v1.md`` before any run: an exact two-sided sign-flip
permutation test on the paired log ratios, from ``maxsim_score_texts_scale``. Load evidence:
1-minute load average and 60 s I/O pressure (``some``) before and after each run.

    python evals/load_vectors_sort.py --case netpad=/copy/netpad.db@SPACE@ROOT \\
        --side main=/main/src --side branch=/branch/src --pairs 6 \\
        --out evals/results/load_vectors_sort_v1

A case is ``LABEL=DB@SPACES@ROOT[@SINCE]``: SPACES is one space id or several joined by ``+``,
an empty ROOT reads every root and SINCE is an update cursor (``since_updated_at``). Each
run's JSON line is appended to ``OUT.jsonl`` as it ends; ``--summarize`` rebuilds ``OUT.json``
from that file alone. Only counts and hashes are recorded, never file names.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))  # children run with -I
from maxsim_score_texts_scale import _drop_cache, _load_and_io, sign_flip_p

TEMPS = ("cold", "warm")


def child(src: str, db: str, spaces: str, root: str, since: str, temp: str) -> None:
    """One timed ``load_vectors`` call with the ``media_index`` under ``src``, as JSON."""
    sys.path.insert(0, src)
    import media_index
    from media_index.store import MediaIndexStore

    ids = spaces.split("+")
    store = MediaIndexStore(Path(db))

    def call() -> list[Any]:
        return store.load_vectors(
            layout_space_id=ids[0] if len(ids) == 1 else ids,
            roots=[root] if root else None,
            since_updated_at=float(since) if since else None,
        )

    if temp == "warm":
        call()
    else:
        _drop_cache(Path(db))
    t0 = time.perf_counter()
    rows = call()
    total = time.perf_counter() - t0
    store.close()
    h = hashlib.sha256()
    for r in rows:
        h.update(repr((r.path, r.root_path, r.kind, r.layout_space_id)).encode())
        h.update(repr((r.updated_at, r.source_sha256, r.unit_count)).encode())
        h.update(r.vector.tobytes())
    print(
        json.dumps(
            {
                "src": media_index.__file__,
                "total_s": round(total, 4),
                "rows": len(rows),
                "blob_mb": round(sum(r.vector.nbytes for r in rows) / 1e6, 1),
                "rows_sha": h.hexdigest()[:16],
            }
        )
    )


def summarize(runs: list[dict[str, Any]], labels: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cond in sorted({(r["case"], r["temp"]) for r in runs}):
        by = {(r["label"], r["pair"]): r for r in runs if (r["case"], r["temp"]) == cond}
        pairs = sorted({p for _, p in by if all((lab, p) in by for lab in labels)})
        entry: dict[str, Any] = {"pairs": len(pairs)}
        for lab in labels:
            rs = [by[(lab, p)] for p in pairs]
            times = [r["res"]["total_s"] for r in rs]
            entry[lab] = {
                "total_s_median": statistics.median(times),
                "total_s_range": [min(times), max(times)],
                "rows": sorted({r["res"]["rows"] for r in rs}),
                "blob_mb": sorted({r["res"]["blob_mb"] for r in rs}),
                "rows_sha": sorted({r["res"]["rows_sha"] for r in rs}),
                "load_1m": [min(min(r["load_1m"]) for r in rs), max(max(r["load_1m"]) for r in rs)],
                "io_some_avg60": [
                    min(min(r["io_some_avg60"]) for r in rs),
                    max(max(r["io_some_avg60"]) for r in rs),
                ],
            }
        if len(labels) == 2 and pairs:
            a, b = labels
            logs = [
                math.log(by[(b, p)]["res"]["total_s"] / by[(a, p)]["res"]["total_s"]) for p in pairs
            ]
            entry[f"ratio_{b}_over_{a}"] = {
                "geomean": round(math.exp(statistics.fmean(logs)), 4),
                "pairs_lower": sum(x < 0 for x in logs),
                "p_sign_flip": sign_flip_p(logs),
            }
            entry["identical_rows"] = entry[a]["rows_sha"] == entry[b]["rows_sha"]
        out["/".join(cond)] = entry
    return out


def main() -> None:
    if sys.argv[1:2] == ["--child"]:
        child(*sys.argv[2:8])
        return
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--case", action="append", default=[], help="LABEL=DB@SPACES@ROOT[@SINCE]")
    ap.add_argument("--side", action="append", required=True, help="LABEL=SRC_DIR, twice")
    ap.add_argument("--pairs", type=int, default=6)
    ap.add_argument("--out", type=Path, required=True, help="path stem for .jsonl and .json")
    ap.add_argument("--summarize", action="store_true", help="only summarize OUT.jsonl")
    args = ap.parse_args()
    sides = [tuple(s.split("=", 1)) for s in args.side]
    labels = [lab for lab, _ in sides]
    jsonl = args.out.with_suffix(".jsonl")
    if not args.summarize:
        if not args.case:
            ap.error("--case is required unless --summarize")
        cases = []
        for c in args.case:
            label, spec = c.split("=", 1)
            db, spaces, root, since = [*spec.split("@"), ""][:4]
            cases.append((label, db, spaces, root, since))
        script = str(Path(__file__).resolve())
        child_cmd = [sys.executable, "-I", script, "--child"]
        for _, db, spaces, root, since in cases:  # migrate once, so no timed run writes
            subprocess.run(
                [*child_cmd, sides[0][1], db, spaces, root, since, "warm"],
                check=True,
                capture_output=True,
            )
        for pair in range(args.pairs):
            for (case, db, spaces, root, since), temp in itertools.product(cases, TEMPS):
                order = sides if pair % 2 == 0 else sides[::-1]
                for label, src in order:
                    before = _load_and_io()
                    argv = [str(Path(src).resolve()), db, spaces, root, since, temp]
                    res = subprocess.run(
                        ["nice", "-n", "10", *child_cmd, *argv],
                        check=True,
                        capture_output=True,
                        text=True,
                    ).stdout
                    after = _load_and_io()
                    run = {
                        "label": label,
                        "pair": pair,
                        "case": case,
                        "temp": temp,
                        "load_1m": [before[0], after[0]],
                        "io_some_avg60": [before[1], after[1]],
                        "res": json.loads(res),
                    }
                    with jsonl.open("a") as f:
                        f.write(json.dumps(run) + "\n")
                    r = run["res"]
                    print(
                        f"pair {pair} {case} {temp} {label}: {r['total_s']} s, {r['rows']} rows, "
                        f"sha {r['rows_sha']}, load {run['load_1m']}",
                        flush=True,
                    )
    runs = [json.loads(line) for line in jsonl.read_text().splitlines() if line.strip()]
    summary = summarize(runs, labels)
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
