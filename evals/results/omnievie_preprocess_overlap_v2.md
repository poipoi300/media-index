# OmniEVIE-4B Decode, Preprocessing and Pooling in Worker Processes (`media-index#83`)

- **Verdict:** **about 6–9% less time per call, short of the 95% bar and of the protocol's
  10% bar for calling a side faster.** Image indexing on the #65 photos moved decode,
  one-image preprocessing and Ward pooling from threads into 4 worker processes. The final run
  went from **2.19 to 2.32 images/s**, a 1.06x median speedup, `p = 0.072` on its own (12
  timed runs per side in 6 ABBA blocks). Across the three runs, `after` beat `before` in 17 of
  18 blocks, and the median time per call fell by 8.3%, 9.5% and 6.4%. The script's `done` is
  false in all three runs.
- **Share of the GPU-bound ceiling:** the final run reached a median **92.8%** of its block's
  forward-only ceiling (range 73–97%), against **86.9%** for #77's thread path. The three runs
  of this change reached 93.6%, 95.4% and 92.8%. Only the 95.4% run met the bar, and it does
  not count because other processes held up to 7.5 GiB of VRAM during it. #83 asked for about
  95%, so the bar is not met reliably.
- **What the change fixed:** the forward passes no longer slow down beside the CPU work.
  Forward inflation fell from **1.11–1.13** to **1.01–1.02** in all three runs. Python's global
  interpreter lock (GIL) was the limiter #77 left (see the Limiter section below), and this
  removes most of it.
- **What remains, about 0.4–0.7 s per call:**
  - GPU idle time outside the forward passes: a median 0.33–0.52 s per call, against 0.25 s
    for the thread path. That is the first image's decode and preprocessing, waiting on the
    workers' hand-offs, and the tail after the last forward pass.
  - A small but systematic forward slowdown of about 2% (0.15–0.25 s, see Limiter).
- **Vectors:** all 93 runs across the three measurements wrote records byte-identical to the
  serial path: `0` differing records and `0` errors. The real-weight GPU tests
  `test_pipelined_ward_pooling_gives_the_serial_records` and
  `test_worker_inputs_equal_the_processor_on_the_whole_batch` pass on the final code.
- **Costs:**
  - **Memory:** the 4 workers held **3.6 GiB** of RAM (PSS, sampled after each call) in total,
    about 0.9 GiB each. Peak memory within a call was not measured; a worker decoding the
    102 MP photo holds more while it does.
  - **Startup:** starting the workers adds **3.5–5.6 s** to the first window after each model
    load. The first `after` call took 14.0–16.1 s, against 10.3–10.6 s for the next one.
    Calls save 0.6–0.95 s each, so the startup pays for itself only after about 4–9 windows
    (100–220 images) per model load. For a small incremental run, or when the model unloads
    often, this change is slower than #77's path. That case was not measured.
  - **CPU:** the main process's CPU fell from 1.95 to 1.60 cores. With the workers' 0.97
    cores, the total CPU per call rose by about 0.6 cores.
  - Raw images pass through `/dev/shm`.
  - `pool_workers=0` still gives the serial path. #77's thread path for raw bytes is gone.

## Workload

- **Images:** the #65 set: 24 photos drawn with `random.Random(65)` from the user's private
  photo folder, selection hash `c5af8ff2…`. That is 173 MiB in 18 distinct pixel sizes, one
  of them above Pillow's decompression-bomb warning (102 MP). No file names are recorded.
- **Call timed:** `encode_image_bytes_with_records` on raw bytes, the call the indexer's GPU
  consumer makes for a window. File reads happen before the timed region.
- **Sides,** sharing one loaded bf16 model with the torch Gated DeltaNet path:
  - `before`: the backend at `ac57fd6` (main before this change), loaded from git under its own
    module name. This is #77's path with `pool_workers=4`:
    - 4 threads decode.
    - One thread preprocesses batch N+1 while the GPU runs batch N.
    - 4 threads run Ward pooling.

    All of these threads are in the GPU's process.
  - `after`: this change, with `pool_workers=4`.
    - 4 spawn-context worker processes, each with 1 torch thread and no CUDA device.
    - Each worker reads a raw image staged in `/dev/shm`, decodes it, preprocesses it alone
      and returns the inputs. The pixel values come back as a shared-memory tensor.
    - The calling thread prepares the first image itself, so the first forward pass does not
      wait for workers to pick up jobs.
    - One thread stacks each batch's inputs, and the workers run Ward pooling on each
      batch's tokens.
    - At most 2 images per worker are prepared ahead of the forward passes.

    One-image preprocessing equals the whole-batch processor byte for byte (a real-processor
    test checks this), so batches and records do not change.
  - `reference`: `ac57fd6` with `pool_workers=0`, the serial path. Its first run is the byte
    reference for every other run.
  - `serial`: this change with `pool_workers=0`, run once.
- **Order:**
  - One reference run first.
  - 2 warm-ups per timed side, discarded. The first `after` warm-up starts the workers and is
    reported apart.
  - A forward-only ceiling pass.
  - 6 blocks of `before, after, after, before`, each followed by another ceiling pass.
  - The `serial` run, then a second reference run.
- **Ceiling:** each ceiling pass runs this change's batches of the window back to back on the
  GPU. The inputs are preprocessed beforehand, and nothing runs beside the forward passes.
  Each timed run is compared with the mean of the two passes around its block, under the same
  load.

## Result

Final code (`omnievie_preprocess_overlap_v2.json`):

| Side | Median images/s | Range | Share of block ceiling | Seconds outside forward | Forward inflation | GPU util |
|---|---:|---:|---:|---:|---:|---:|
| `before` | **2.19** | 1.81–2.31 | 86.9% (74–94%) | 0.26 | 1.13 | 82.1% |
| `after` | **2.32** | 1.78–2.41 | **92.8%** (73–97%) | 0.52 | 1.02 | 89.9% |

**Ceiling:** 2.51 images/s median (2.44–2.52 across blocks), about 9.57 s per call.

Per-run seconds:
- `before`: 11.92, 12.20, 10.41, 10.39, 12.86, 10.69, 10.84, 10.61, 11.08, 11.74, 10.44, 13.28.
- `after`: 10.84, 10.62, 11.09, 10.37, 10.28, 10.22, 9.96, 10.08, 10.11, 10.57, 10.13, 13.45.

Block 5 ran slow on both sides as the load rose from 27 to 57. Its last `after` run took
13.45 s and its last `before` run 13.28 s, and its ceiling pass was the slowest (10.14 s).

### All three runs

| Run | Code | Load (1 min) | `after` share | `before` share | Forward inflation (before / after) | Outside forward (before / after) | Speedup | `p` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | before staging and first-image prep; `before` at `b360a9d` | 41–77 | 93.6% (90–95%) | 86.2% | 1.13 / 1.02 | 0.28 / 0.51 s | 1.09x | 0.00017 |
| 2 | final, minus an unload-ordering fix; `before` at `b360a9d` | 66–100 | 95.4% (90–96%) | 87.0% | 1.11 / 1.01 | 0.25 / 0.33 s | 1.10x | 0.00004 |
| 3 | final | 19–57 | 92.8% (73–97%) | 86.9% | 1.13 / 1.02 | 0.26 / 0.52 s | 1.06x | 0.072 |

- **Runs 2 and 3 share the timed code path.** The fix between them only changes when
  `unload_gpu` waits for idle workers to exit. Runs 1 and 2 used `b360a9d` as `before`.
  `b360a9d` → `ac57fd6` only adds the `maxsim_text_axes` property, so all three runs compare
  the same `before` path. Runs 1 and 2 recorded `git_head` `ce0be70` with uncommitted
  changes, so their JSON does not name the code that ran. The script now records
  `git_dirty`.
- **Run 2 does not count toward the bar.** Its blocks 1 and 2 saw 2.5–7.5 GiB of VRAM held by
  another process, a test in another worktree, so 7 runs or ceiling passes broke the
  pre-registered limit of 4 GiB. Its `after` runs took 9.98–10.02 s in those blocks and
  9.95–10.56 s in blocks 0, 3, 4 and 5, so the foreign use does not appear to have slowed them.
  Its raw runs are in
  [`omnievie_preprocess_overlap_v2_run2.json`](omnievie_preprocess_overlap_v2_run2.json).
- **Run 1** used earlier code: raw bytes went to the workers through the pipe, and the first
  image was prepared in a worker. Its raw runs are in
  [`omnievie_preprocess_overlap_v2_run1.json`](omnievie_preprocess_overlap_v2_run1.json).
- **Pooled runs:** the same blocked permutation test, with labels permuted only within each
  block, gives `p = 0.00007` for runs 2 and 3 over 24 blocks. That p is Monte Carlo: there are
  more than 200,000 labelings, so the script samples them. The mean block log speedup is
  0.076, a 1.079x speedup or 7.3% less time. Run 2 counts here because foreign VRAM matters
  for the ceiling, not for the A/B within a block. Without run 2, runs 1 and 3 pooled give
  `p = 0.00026`. The pooling was chosen after seeing run 3, so treat it as secondary.

## Limiter

**Inside the forward passes, the GIL is no longer the limiter.** Forward inflation fell from
1.11–1.13 to 1.01–1.02. A small residual is systematic, though:
- 34 of the 36 `after` runs were at 1.008 or more.
- In runs 1 and 2, the median `after` forward time (about 9.68 s) is above every ceiling pass
  (at most 9.57 s).
- The final run's `serial` and second `reference` runs, with nothing beside them, took
  9.47 s of forward time, at 0.99 of the median ceiling pass.

That residual is about 2%, 0.15–0.25 s per call, as large as option 2 below. Likely causes are
the main process's remaining work beside the forward passes: stacking each batch's inputs and
receiving the workers' results. This was not probed.

The CPU-only probe behind this design ran a loop of small torch ops standing in for the GDN
forward's kernel dispatch. It timed the loop alone, then beside each kind of work, under a
load of 56–71:

| Beside the loop | Loop time vs alone |
|---|---:|
| 4 threads decoding photos | 1.60x |
| `document_images` in a thread | 1.77–1.86x |
| 4 threads running Ward pooling | 12x |
| 4 processes running Ward pooling, 1 torch thread each | 1.00x |
| preprocessing in 2 processes, default torch threads | 1.35x |
| preprocessing in 2 processes, 1 torch thread each | 1.00x |

The workers use 1 torch thread each for that reason. With default threads, each worker would
spread over every core and slow the loop through CPU contention instead.

**Outside the forward passes, the GPU waits on the workers.** In the final run that idle time
is 0.28–1.88 s per call, with a median of 0.52 s. Scratch probes on this set examined it. They
are not kept, so their numbers are not reproducible from the repository:

- **Head of the call:** about 0.2–0.3 s before the first forward pass, the first image's
  decode and preprocessing. The ceiling leaves this out by construction. Preparing the first
  image in the calling thread instead of in a worker shortened it.
- **Gaps between forward passes:** about 5–6 ms each, spent waiting rather than working.
  They vanished in a probe where no new images went to the workers. Pickling each raw image
  into the worker pipe was the main cause, and staging raw images in `/dev/shm` halved the
  gaps. Each prepared image's pixel values still come back as a shared-memory tensor, which
  costs a socket round trip per tensor (torch's file-descriptor sharing).
- **Ruled out by probes:**
  - A gate holding batch stacking until the GPU thread started: no change in a paired A/B.
  - A copy-free merge: no change.
  - Garbage collection: not the cause.

The head and the gaps (about 17 gaps, roughly 0.1 s) leave about 0.1–0.15 s of the 0.52 s
median unexplained. That is likely the tail after the last forward pass: the last batch's tokens
go to a worker for Ward pooling. None of the options below targets it. It is also not known
why the outside-forward time was larger at low load (run 3) than at high load (run 2). One
untested hypothesis is wake-up latency on idle cores.

**Options for the rest, with these numbers:**
1. **Return pixel values through a `/dev/shm` file the main process maps,** as the raw images
   already travel, rather than torch's shared-memory tensors. This targets the per-image round
   trip. Expected effect: unmeasured, at most the gaps, about 0.1–0.2 s per call.
2. **Prepare the next window's first images during the current window's forward passes,** in
   the indexer. This removes the per-call head, 0.2–0.3 s or about 2–3 points of share. It
   needs a cross-call prefetch, and this per-call eval cannot show it.
3. **Accept about 93–95%:** the measured state with this change.

The ~2% forward residual and the tail after the last forward pass are not targeted by these
options.

Faster forward passes (#85's FLA kernels) would shrink the ceiling's 9.5 s. The idle time
would stay the same, so the share would drop unless option 1 or 2 lands too.

## Load during the measurement

- **CPU:** the final run's 1-minute load average ranged **19–57 on 32 cores** across the timed
  runs, with agents' builds and tests sharing the machine. Runs 1 and 2 saw 41–77 and 66–100.
- **GPU:** the benchmark held the shared GPU lock. In the final run, no run or ceiling pass saw
  more than 2.1 GiB of VRAM held by other processes. Peak allocated VRAM was 10,000 MiB.
  Torch used 16 intra-op threads in the main process and 1 in each worker.
- **Memory and CPU:** after a call, the main process held at most 7.3 GiB PSS (8.6 GiB on the
  thread path). These maxima come from one shared process and vary by 1.1–1.8 GiB between
  runs. The workers held 3.6 GiB together, for as long as the model stays loaded. Together
  they used a median 0.97 CPU cores over a call, and the main process's CPU fell from 1.95 to
  1.60 cores.

## Reproduce

`$GPU_LOCK` is the host's shared GPU lock file.

```sh
HF_HUB_OFFLINE=1 flock "$GPU_LOCK" \
  ~/.cache/media-index/venvs/gpu-eval/bin/python -I evals/omnievie_preprocess_overlap.py \
  --image-dir /path/to/photos --count 24 --seed 65 --runs 12 \
  --out evals/results/omnievie_preprocess_overlap_v2
```

The final run used this commit's code with torch 2.10.0+cu130, transformers 5.17.0, scipy
1.18.1, scikit-learn 1.9.1 and omnievie 1.0.0 on an RTX 5090. The raw runs are in
[`omnievie_preprocess_overlap_v2.json`](omnievie_preprocess_overlap_v2.json).
