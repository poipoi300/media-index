# load_vectors: SQL sort vs Python sort (#97)

## Preregistration (written and committed before any timed run)

**Change.** `MediaIndexStore.load_vectors` drops `ORDER BY f.path, v.layout_space_id` from its
SQL and sorts the fetched rows in Python by the same key. In SQL, that sort builds a temporary
B-tree that copies every selected vector blob. Python orders `str` by code point, the same
order as SQLite's BINARY collation on UTF-8 text. `tests/test_load_vectors_order.py` checks
that the rows and their order match main's query.

**Sides.** `main` is a snapshot of `src/` at origin/main `13ed6e9`. `branch` is a snapshot
of `src/` at the commit that adds this file.

**Harness.** `evals/load_vectors_sort.py`. Each run is a fresh process that times one
`load_vectors` call, shaped as indexer.py's callers make it, on a copy of an index. The copy
was opened once beforehand, so no run migrates it. `cold` drops the database from the page
cache after the store opens; `warm` makes the call once untimed, then times it. Each condition
gets 6 pairs, with the side that runs first alternating from pair to pair (ABBA). Every run
hashes every returned row: all fields in order, plus the vector bytes.

**Cases** (copies in `~/.cache/media-index/scratch-97`; never the live index):

| case | index | spaces | roots | since | rows |
|---|---|---|---|---|---|
| synth50k | synthetic, 51,990 files | OmniEVIE 64D | Netpad | none | ~52k |
| netpad | OmniEVIE copy, 8,665 files | OmniEVIE 64D | Netpad | none | ~8.7k |
| live-qwen | copy of the live index | Qwen3-VL 2048D | Netpad | none | ~9.1k |
| live-siglip | same | SigLIP 1152D (the smaller of 2 spaces) | Netpad | none | ~0.3k |
| live-mix | same | Qwen3-VL + SigLIP | all | none | ~9.7k |
| live-qwen-since | same | Qwen3-VL 2048D | Netpad | 90th-percentile stamp (1797095724.5371494) | ~1k |

`live-siglip` and `live-qwen-since` test whether dropping ORDER BY changes SQLite's plan for
the worse when the target space is small, or when the cursor keeps few rows.

**Decision rule.** Ratio = branch time / main time per pair. Test: exact two-sided
sign-flip permutation test on the 6 paired log ratios (smallest possible p = 2/64 = 0.031).

1. **Identity (required).** In every condition, every run on both sides returns the same
   row hash.
2. **Primary claim.** `synth50k / warm`: branch faster, with geometric-mean ratio < 1 and
   p ≤ 0.031.
3. **No regression (required).** No condition has a geometric-mean ratio > 1.10 with
   p ≤ 0.031.
4. **Secondary.** Report every other condition. Claim a speedup only where p ≤ 0.031.

The fix ships if 1 and 3 hold. If 2 fails but 1 and 3 hold, it ships only as a
memory/temp-space change, and this file says so. Load average and I/O pressure are recorded
before and after each run and reported. A run under heavy contention is not discarded:
that would make the analysis depend on the results.

## Results (2026-12-18, run after the preregistration commit `bf383f8`)

There were 144 runs: 12 conditions, 6 pairs each, both sides. Raw runs are in
`load_vectors_sort_v1.jsonl` and the summary is in `load_vectors_sort_v1.json`.

**Load.** The machine was busy with sibling work (GPU eval, builds and two code reviews of
this change running tests). The 1-minute load average was 31-55 across all runs, and I/O
pressure (`some`, avg60) was 25-63 %. The pairing absorbs drift between pairs. It cannot
remove noise within a pair, which shows up in main's wider ranges.

Times are medians in seconds, with the [min, max] range. The ratio is the geometric mean of
branch/main over the 6 pairs. "lower" counts the pairs where branch was faster.

| condition | rows | blobs | main | branch | ratio | lower | p |
|---|---|---|---|---|---|---|---|
| synth50k / cold | 51,990 | 13.3 MB | 8.18 [7.35, 8.78] | 7.75 [7.11, 9.26] | 0.97 | 4/6 | 0.31 |
| **synth50k / warm** | 51,990 | 13.3 MB | 1.09 [0.84, 1.62] | 0.23 [0.21, 0.25] | **0.20** | 6/6 | **0.031** |
| netpad / cold | 8,665 | 2.2 MB | 1.37 [1.29, 1.91] | 0.86 [0.82, 1.12] | 0.60 | 6/6 | 0.031 |
| netpad / warm | 8,665 | 2.2 MB | 0.33 [0.029, 0.63] | 0.026 [0.023, 0.039] | 0.16 | 5/6 | 0.094 |
| live-qwen / cold | 9,118 | 74.7 MB | 4.80 [4.44, 6.65] | 2.40 [2.36, 2.61] | 0.47 | 6/6 | 0.031 |
| live-qwen / warm | 9,118 | 74.7 MB | 1.05 [0.62, 1.81] | 0.049 [0.046, 0.055] | 0.047 | 6/6 | 0.031 |
| live-siglip / cold | 277 | 1.3 MB | 0.100 [0.074, 0.134] | 0.076 [0.044, 0.107] | 0.71 | 5/6 | 0.13 |
| live-siglip / warm | 277 | 1.3 MB | 0.0011 [0.0010, 0.0015] | 0.0014 [0.0010, 0.0022] | 1.16 | 3/6 | 0.41 |
| live-mix / cold | 9,655 | 78.1 MB | 6.13 [4.83, 8.57] | 2.47 [2.39, 2.80] | 0.40 | 6/6 | 0.031 |
| live-mix / warm | 9,655 | 78.1 MB | 1.23 [0.86, 1.86] | 0.060 [0.050, 0.093] | 0.051 | 6/6 | 0.031 |
| live-qwen-since / cold | 977 | 8.0 MB | 1.52 [0.81, 2.61] | 0.82 [0.59, 1.09] | 0.56 | 5/6 | 0.062 |
| live-qwen-since / warm | 977 | 8.0 MB | 0.011 [0.008, 0.014] | 0.0056 [0.0051, 0.0118] | 0.57 | 6/6 | 0.031 |

**Against the rule.**

1. **Identity holds.** Each condition produced a single row hash, and both sides matched it
   on every run.
2. **The primary claim holds.** On synth50k warm, branch took 0.20× main's time, faster in
   all 6 pairs (p = 0.031).
3. **No regression.** Only one condition has a ratio above 1: live-siglip warm, at 1.16
   (1.1 ms vs 1.4 ms, 3 of 6 pairs, p = 0.41). That is noise at the millisecond scale, not a
   significant slowdown. The small target space does not get a worse plan: `EXPLAIN QUERY PLAN`
   searches `file_vectors` by space index on both sides (`idx_vectors_space_updated` without
   ORDER BY, `idx_vectors_space` with it). The only other difference is main's
   `USE TEMP B-TREE FOR ORDER BY`.
4. **Secondary.** Six more conditions are faster with p = 0.031. On the live copy's 2048D
   Qwen3-VL space, a warm read falls from about 1 s to 50 ms, and a cold read halves (4.8 s
   to 2.4 s). Cold synth50k is dominated by reading 52k rows from disk and does not change
   (p = 0.31).

**Observation, not part of the rule.** Main's warm netpad time is bimodal: about 0.03 s in
pairs 0-1 and 0.29-0.63 s in pairs 2-5, while branch stayed at 0.023-0.039 s throughout. The
temporary B-tree's cost depends on memory and I/O pressure; a sort in Python of the fetched
rows does not.

**Exploratory follow-up (not preregistered).** Rule 3 as written cannot detect a small
steady slowdown: with 6 pairs, p ≤ 0.031 needs every pair to go the same way. The
live-siglip warm per-pair ratios were 2.0, 0.92, 0.91, 1.6, 1.15 and 0.8, at a scale of
1 ms. Each of those runs timed a single call.

I therefore reran that condition with `--repeat 200`: each run reports the median of 200
warm calls, over 6 ABBA pairs at load 60-64. The results are in
`load_vectors_sort_v1_siglip_repeat.{json,jsonl}`:

- main: 0.84-1.41 ms; branch: 0.88-1.34 ms.
- Geometric-mean ratio 1.04, with branch lower in 1 of 6 pairs (p = 0.63).
- Per-pair ratios ranged from 0.64 to 1.52.
- Identical rows.

That is no detectable difference, but not a bound either: at this load the pair-to-pair
noise exceeds any sub-millisecond effect. The query plan gives no mechanism for a slowdown.
Future preregistrations should state no-regression as a bound, such as a
ratio ≤ 1.10 in at least 5 of 6 pairs. The fallback in the rule ("ships only as a
memory/temp-space change") was not needed; the harness measures no memory, so it could not
have been checked.

The fix ships.
