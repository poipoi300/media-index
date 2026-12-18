# OmniEVIE video segments: preprocessing and pooling beside the GPU (media-index#84)

## Preregistration

Written and committed before any timed run of `evals/omnievie_video_overlap.py`.

**What was known.** Before the rule was written, one untimed probe on main's code path
(machine load average 59-72) had measured each step of a segment separately. The medians per
segment were:

| Video tokens per segment | Preprocessing | Forward pass | Ward pooling |
| ---: | ---: | ---: | ---: |
| 3,000 | 0.048 s | 0.247 s | 0.094 s |
| 1,760 | 0.024 s | 0.134 s | 0.030 s |
| 1,292 | 0.017 s | 0.096 s | 0.017 s |

At the 3,600-token cap, pooling takes about 40% as long as the forward pass, not "about as
long" as the issue estimated. The probe sets a ceiling: overlapping preprocessing and pooling
with the forward passes could save at most about 15-35% per segment. No pipelined timing had
been run.

**Sides.**

- `before`: the backend at main `3c9ff91`, called as main's indexer calls it, with
  `encode_video_multi_vector([segment])` once per segment.
- `after`: this tree's backend with `pool_workers=4`, called as this tree's indexer calls it,
  with `encode_video_segment_records` on up to 8 segments per call.

Both sides use one loaded model on the RTX 5090. The GDN kernel is the torch fallback, as in
#83.

**Videos.** Six public MomentBench videos, pinned by SHA-256 in the script, give 41 segments.
Each segment is extracted by the indexer's own extractor: 4 frames per 60 s, at the file's
resolution. Video tokens per segment range from 572 to 3,000.

**Design.**

- 2 warm-ups per side are discarded.
- Then 8 ABBA blocks run, each `before, after, after, before`.
- A forward-only ceiling pass runs before the first block and after each block.
- One run encodes all six videos, and a run's time is the sum of the six.

**Primary metric.** Wall seconds per run.

**Test.** The statistic is the mean per-block log speedup of `before` over `after`. Its
p-value comes from a permutation test of the side labels within each block. 8 blocks give
6^8 labelings, so the test samples 200,000 of them with a fixed seed. The test is two-sided.

**Decision rule.**

1. **Ship.** The change ships when all of these hold:
   - p < 0.05;
   - the median gain, 1 - median(after) / median(before), is at least 10% (`MIN_EFFECT`, the
     #65, #77 and #83 bar);
   - the mean block log speedup is above 0;
   - every record of every run is byte-identical to the first `before` run, including
     `pool_workers=0` on this tree;
   - no run saw more than 4 GiB of foreign VRAM.
2. **Forward inflation.** This is each block's `after` forward-pass seconds over its `before`
   forward-pass seconds. If its median is above 1.05, the change still ships when rule 1 holds.
   A follow-up issue then moves video pooling to the worker processes (#83).
3. **Failure.** If rule 1 fails, the pipelining is not merged. Only this eval and its record
   are committed, and the issue is answered with the numbers.

Load, nproc, foreign VRAM, GPU utilization and process CPU are recorded with every run. Rule 1
judges the GPU only through the foreign VRAM check. A loaded CPU is reported and left in.

## Results

Pending: the timed run follows this commit.
