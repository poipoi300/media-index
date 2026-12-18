# Whole-index OmniEVIE text axes and search: lean store reads (media-index#92)

This compares `main` (3c9ff91) with `branch` (#92) on two indexes. On `main`, whole-index
`score_texts` and `search` read units through `load_unit_vectors`, which returns every unit's
text and sorts in SQL. That `ORDER BY` copies every selected multi-vector blob into a temporary
B-tree. On `branch`, ranking reads `load_unit_scoring_rows`, which reads no text and sorts in
Python. `search` then reads text only for the hits it returns, and `score_texts` takes its
paths from `layout_stamps` instead of reading each file's vector.

Harness: [`evals/maxsim_score_texts_scale.py`](../maxsim_score_texts_scale.py). Raw runs:
`maxsim_score_texts_scale_v1.jsonl`; summary: `maxsim_score_texts_scale_v1.json`.

## Setup

- **Indexes:**
  - `netpad`: a copy of a real OmniEVIE-4B index of 8,665 photos, one unit each, with at most
    128 x 64D int8 vectors per unit (82 MB of multi-vector blobs, 111 MB file).
  - `synth50k`: the same index with every file added again under 5 more folders, giving 51,990
    files (644 MB). The rows go in file by file, as indexing writes them, so the pages of the
    four tables interleave as in a real index.
- **Calls:** each run is a fresh process that calls the real `MediaIndexer.score_texts`
  (3 texts) or `search` (`hybrid`, limit 50) over the whole root.
- **What is stubbed:** only the query encoder. It returns fixed pseudo-random gated query
  tokens, so no GPU is used, and model load and query encoding are excluded. The gated MaxSim
  scoring and the record decoding on CPU are included.
- **Cold and warm:** a cold run drops the database from the OS page cache after opening the
  store. A warm run times a second call.
- **Design:** 6 ABBA pairs per (index, call, cold or warm), with the side that goes first
  alternating. *p* is an exact two-sided sign-flip test on paired log ratios; with 6 pairs the
  smallest possible *p* is 0.031.
- **Load:** 1-minute load average 31-167 and 60 s I/O pressure (`some`) 38-87%, with about 15
  other agents on the machine. The widest ranges below are load spikes.
- **Correctness:** every condition's replies hash the same on both sides. The hash is over the
  serialized JSON, dict order included.

## Result

Times are medians of 6 runs, with the range in brackets. "store" is the time spent in the store
reads alone.

| index / call / cache | main | branch | branch / main | *p* |
|---|---|---|---|---|
| synth50k `score_texts` cold | 36.1 s [28.4-41.0], store 32.9 | **15.1 s** [14.6-17.2], store 12.4 | 0.43 | 0.031 |
| synth50k `score_texts` warm | 22.3 s [14.1-151.9], store 18.1 | **3.8 s** [3.2-6.1], store 1.2 | 0.14 | 0.031 |
| synth50k `search` cold | 20.4 s [15.9-32.9], store 18.8 | 7.4 s [6.9-50.1], store 5.9 | 0.52 | 0.094 |
| synth50k `search` warm | 34.8 s [10.2-54.4], store 33.3 | 3.0 s [2.1-4.0], store 1.6 | 0.11 | 0.031 |
| netpad `score_texts` cold | 6.5 s [3.8-44.8], store 6.0 | 2.2 s [2.1-2.6], store 1.8 | 0.27 | 0.031 |
| netpad `score_texts` warm | 3.5 s [1.2-10.1], store 3.1 | 0.49 s [0.45-0.73], store 0.05 | 0.15 | 0.031 |
| netpad `search` cold | 6.5 s [4.0-9.1], store 6.2 | 2.6 s [1.8-3.2], store 2.3 | 0.39 | 0.031 |
| netpad `search` warm | 2.4 s [1.7-10.4], store 2.0 | 0.84 s [0.45-1.44], store 0.59 | 0.29 | 0.031 |

- **#92's bar.** A whole-index `score_texts` on the 52k-file index finished in 14.6-17.2 s
  cold and 3.2-6.1 s warm on `branch`. `main` took 28.4-41.0 s cold, past the renderer's 30 s
  `TEXT_TIMEOUT` in 5 of 6 runs. This excludes query encoding, which #92 measured at about
  0.14 s of scoring per prompt once the model is loaded. Loading the model on the first call
  adds about 20 s, as before.
- **What is left warm.** Most of `branch`'s warm `score_texts` time is dequantizing and
  scoring on CPU: 3.8 s in total against 1.2 s in the store. Cold, the store still reads every
  multi-vector page: 12.4 s for 51,990 units here.
- **`search` cold on synth50k** is not significant (*p* = 0.094) because of one 50.1 s branch
  run during a load spike (load 119). The other five branch runs took 6.9-13.0 s.
- **`search` still reads every file's vector through `load_vectors`,** whose SQL `ORDER BY`
  also sorts every vector blob. That is most of `branch`'s remaining `search` store time
  (0.54 of 0.59 s warm on `netpad`, 1.19 of 1.55 s on `synth50k`) and is left to a follow-up.
