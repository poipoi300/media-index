# Model id fill: write-lock holds against another writer (media-index#93)

`_fill_model_id_chunk` sets `file_vectors.model_id` on rows from before that column, one chunk
per write transaction. Each row's whole vector blob is rewritten, because `model_id` comes after
it. This compares chunks of 256 rows (`main`, 3c9ff91) with 64 rows (`chunk64`).

Harness: [`evals/model_id_fill_lock.py`](../model_id_fill_lock.py). Raw runs:
`model_id_fill_lock_v1.jsonl`; summary: `model_id_fill_lock_v1.json`.

## Setup

- **Index:** byte copies of the real 313 MB index, with 9,655 file vectors, taken from before
  `model_id` and the transparency marks. Each run syncs its copy and drops it from the page
  cache before opening it.
- **Contention:** a second process takes the write lock (`BEGIN IMMEDIATE`, `COMMIT`) every
  50 ms from before the open until the store closes. It records each wait.
- **Design:** 6 ABBA pairs, with the side that goes first alternating. Both processes run
  under `nice -n 10`.
- **Load:** 1-minute load average 40-74 and 60 s I/O pressure (`some`) 39-74% around the
  runs. About 15 other agents shared the machine.
- **Correctness:** both sides filled every row (0 left without a model id). In all 12 runs,
  `(path, layout_space_id, model_id)` hashed to the same value (`78b0aeefc633d4ad`).

## Result

Each per-run maximum below is a median over 6 runs, with the range in brackets. *p* is an
exact two-sided sign-flip test on the paired differences; with 6 pairs the smallest possible
*p* is 0.031.

| per-run maximum | main (256 rows) | chunk64 | *p* |
|---|---|---|---|
| fill chunk work before COMMIT | 6.81 s [1.95-11.13] | **0.32 s** [0.11-0.38] | **0.031** (6/6 lower) |
| fill chunk COMMIT (WAL writes, then any checkpoint) | 17.3 s [5.4-46.3] | 6.1 s [6.0-26.1] | 0.38 |
| other writer's longest wait | 15.6 s [2.5-27.6] | 3.5 s [1.6-11.3] | 0.16 |
| other writer's waits over 1 s | 19.5 [15-24] | 19 [14-23] | 0.81 |
| opening the index (all fills) | 159 s [100-244] | 150 s [127-248] | 0.91 |

- **Chunk work is bounded.** Under the lock, before COMMIT, the longest chunk now does at most
  0.38 s of work, against up to 11.1 s with 256 rows. That is less than init (0.9-2.8 s) or the
  decision transaction that builds the (space, model) index (0.70-0.80 s).
- **Fill transactions:** 152 instead of 39, with no measurable change in the time to open.
- **main's worst waits were longer than any chunk64 wait.** In 3 of 6 runs main's writer
  waited 22-28 s. One of its tries also gave up at the 30 s busy timeout (pair 3); that try is
  counted under `busy_timeouts`, not in the wait figures. chunk64 had no busy timeout. Its
  worst wait was 11.3 s, in the most loaded pair (pair 4), and that pair is why the wait
  difference is not significant.

## What sets the remaining waits

The harness stamps each opener transaction's lock request, lock, end of work and COMMIT end on
the wall clock, and the writer stamps each long wait. Matched up, 29 of the 32 chunk64 waits over 2 s
overlapped mostly a fill chunk's **COMMIT**, not its work. Of the other three, two overlapped
init and one the decision transaction's COMMIT. Fill COMMITs have a median near zero and a
tail of 29-38 per run over 1 s, about one per automatic checkpoint (every 1,000 WAL pages). With
`synchronous=NORMAL` SQLite fsyncs the WAL header when a write reuses the WAL after a
checkpoint, and it does so while holding the write lock (the cost #87 item 2 records for init).

Diagnostic variants of chunk64, 2 runs each at I/O pressure 69-80%
(`model_id_fill_lock_v1_diag.json`). They are diagnostics, not proposals:

| variant | longest wait | waits over 1 s | fill COMMITs over 1 s | open |
|---|---|---|---|---|
| chunk64 | 2.44-2.53 s | 17, 17 | 33, 34 | 139-145 s |
| `synchronous=OFF` | 1.53-2.33 s | 2, 8 | 2, 11 | 44-57 s |
| no automatic checkpoint during the fill, one after | 2.11-2.23 s | 1, 5 | 0, 3 | 44-138 s |

- Without checkpoints during the fill, nearly all long COMMITs go. The longest waits left then
  overlap init and the index build.
- The price is a WAL that grows to the whole rewrite (about 85 MB here) until the single
  checkpoint, and a longer recovery if the process dies before it.
- That trade belongs with #87's open choice on the fsync, so it is tracked separately rather
  than made here.
