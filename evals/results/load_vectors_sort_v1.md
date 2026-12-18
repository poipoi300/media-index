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
| live-qwen-since | same | Qwen3-VL 2048D | Netpad | 90th-percentile stamp | ~1k |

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
