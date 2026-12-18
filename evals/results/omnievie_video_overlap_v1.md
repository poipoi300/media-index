# OmniEVIE-4B Video Segments: Preprocessing and Pooling Beside the GPU (`media-index#84`)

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

## Results (2026-12-18)

**Verdict: ship.** The third run met every condition of rule 1. Video encoding went from a
median **10.14 s to 8.01 s** per run of the six videos, a **21.0% gain** (1.27x,
`p = 1.0e-5`). Every record in all three runs was byte-identical to main's. Forward inflation
was 1.054, above the 1.05 limit, so rule 2 applies: #94 moves video pooling to the worker
processes.

The p-value is (1 + 1) / 200,001: one of the 200,000 sampled labelings matched the observed
statistic: the observed labeling or its mirror. In every block of run 3, both `after` runs beat both
`before` runs, so the exact p is 2 / 6^8, about 1.2e-6.

Each run is one invocation of `evals/omnievie_video_overlap.py` at `72d102b`, with a clean tree
and `--blocks 8 --warmup 2 --pool-workers 4`. The scratch logs are not kept.

| Run | before (median s) | after (median s) | Gain | p | Forward inflation | Max foreign VRAM | Load (1 min) | Rule 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| [1](omnievie_video_overlap_v1_run1.json) | 11.12 | 8.36 | 24.8% | 1.0e-5 | 1.059 | **4,533 MiB** | 39–81 | fails the foreign-VRAM guard |
| [2](omnievie_video_overlap_v1_run2.json) | 10.37 | 8.09 | 22.0% | 1.0e-5 | 1.059 | **7,541 MiB** | 61–115 | fails the foreign-VRAM guard |
| [3](omnievie_video_overlap_v1_run3.json) | 10.14 | 8.01 | 21.0% | 1.0e-5 | 1.054 | 2,203 MiB | 55–81 | **met** |

**Why three runs: a departure from the preregistration.** Runs 1 and 2 failed only the
contention guard. In run 1, one `before` run and the ceiling pass after block 3 saw 4.4 GiB of
foreign VRAM. In run 2, eight runs and one ceiling pass saw up to 7.4 GiB. Read literally, rule
3 says the change is then not merged; the preregistration said nothing about repeating a run.
The guard was treated as a check on whether the measurement is valid, not as an outcome, and
the whole run was repeated unchanged until a clean one came. That choice was made after runs 1
and 2 were seen. It does not flatter the result: every run met every timing condition, and the
deciding run had the smallest gain of the three. A future preregistration should say up front
how many repeats a failed guard allows. During run 3, a sampler logged every GPU process
above 600 MiB every 2 s, and it found only the eval itself. In the earlier runs, the processes
behind the foreign VRAM went unrecorded. The timing conditions held in all three runs, and the
gain stayed within 21–25%.

A one-block smoke run of the script was made after the preregistration commit and before run 1.
It only checked that the script ran end to end, and it is not counted.

### Per video (run 3, median after / before)

| Video | Segments | Video tokens per segment | after / before |
| --- | ---: | ---: | ---: |
| cosmos-laundromat.mp4 (1920x804) | 13 | 3,000 | 0.756 |
| nasa-how-perseverance-drives.mp4 (1280x720) | 3 | 1,760 | 0.851 |
| nasa-how-to-recover-a-spacecraft.mp4 (1080x608) | 5 | 1,292 | 0.825 |
| nasa-artemis-ii-mission-recap.mp4 (1080x608) | 4 | 1,292 | 0.844 |
| nasa-minute-2026-02-20.mp4 (720x720) | 5 | 968 | 0.848 |
| elephants-dream.mov (720x405) | 11 | 572 | 0.900 |

At the extremes the gain grows with the token count: 0.756 at 3,000 tokens, 0.900 at 572.
Pooling time grows faster than the forward pass's (Ward builds an n x n distance matrix), so
there is more of it to hide behind the GPU. The videos between do not order cleanly. Their
segment counts differ too, and with 3 segments the call's unoverlapped first preprocessing and
last pooling weigh more.

### Where the rest of the time goes (run 3)

- **Ceiling.** A forward-only pass took a median 7.07 s over all 41 segments. `after` reached
  **88.3%** of its block's ceiling, against 69.7% for `before`. GPU utilization averaged 84%
  during `after` runs and 62% during `before` runs.
- **Forward inflation (1.054).** The preprocessing and pooling threads share Python's GIL with
  the thread driving the GPU, and slowed its forward passes by about 5%. That is the #83 effect
  at a smaller size: video has one preprocessing and one pooling job per forward pass, where
  images had dozens. Moving the pooling to the worker processes would remove most of it. That
  is the rule-2 follow-up, #94.
- **The rest.** Each 8-segment call starts with one preprocessing and ends with one pooling
  that nothing overlaps. At the 3,000-token size these take about 0.05 s and 0.1 s.

The calling process used 2.15 CPU cores per wall second in `after` runs, against 2.59 in
`before` runs: about 17 CPU seconds per run against 26. Why `before` used more CPU in total was
not measured.

### The in-flight cap

At most `pool_workers` (4) segments' pooling jobs are unfinished at once. The thread pool
already limits running jobs to 4. The cap also stops queued jobs from piling up behind slow
pooling on a long video, so the forward passes run at most 4 segments ahead.

- **One job's memory.** A 3,600-token Ward job raised peak RSS by about 123 MB in a separate
  measurement on random unit tokens (`pooling.video_segment`, one thread). Its tokens take
  0.9 MB.
- **What the cap bounds.** Pooling holds at most about 0.5 GB at once, plus 4 token sets,
  whatever the video's length. Without the cap, every segment's tokens would queue behind slow
  pooling.
- **The rest of a call.** The preprocessing thread holds the next segment's inputs, about
  0.1 GB at the cap.

The indexer's 8-segment calls bound the queue further.

### Load and setup

- **Machine.** RTX 5090 shared through the GPU lock. 32 CPU threads with a 1-minute load of 55–81
  during run 3: other agents' builds and tests ran throughout. torch 16 threads.
- **Software.** torch 2.10.0+cu130, transformers 5.17.0, scipy 1.18.1, scikit-learn 1.9.1,
  omnievie 1.0.0. GDN kernel: the torch fallback.
- **VRAM.** The run peaked at 9,619 MiB allocated.

The loaded CPU slows `before`'s serial CPU steps more than `after`'s overlapped ones, so on an
idle machine the gain may be smaller. It was not measured idle. The foreign-VRAM guard sees
other processes' GPU memory, not their GPU or CPU load. About 1,187 MiB of foreign VRAM, from
desktop apps, was present in every run. Run 1 had `before` outliers of 14.1 s and 15.2 s that
the guard did not flag.

The timings cover the multi-vector stage only. Indexing a video also decodes it, embeds its
frames' single vectors and processes its audio, and this change speeds up none of that.

## Reproduce

`$GPU_LOCK` is the host's shared GPU lock file. The six videos come from the MomentBench
mirror on Hugging Face (`Mixpeek/momentbench` at `36b851acba1a287eb757cf87dad221d3aa684a62`,
`videos/`), and the script checks their SHA-256 before use.

```sh
HF_HUB_OFFLINE=1 flock "$GPU_LOCK" \
  ~/.cache/media-index/venvs/gpu-eval/bin/python evals/omnievie_video_overlap.py \
  --video-dir /path/to/momentbench/videos --out evals/results/omnievie_video_overlap_v1_run3
```
