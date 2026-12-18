# OmniEVIE-4B Preprocessing and Decode Beside GPU Encoding (`media-index#77`)

- **Verdict:** **after faster.** On the #65 photos, image indexing went from **1.85 to 2.26
  images/s**, a **1.22x** median speedup. There were 12 timed runs per side in 6 ABBA blocks.
  An exact two-sided permutation test of the side labels within each block gives
  `p = 0.00009`.
- **Share of the GPU-bound ceiling:** the median run reached **90%** of the forward-only
  ceiling measured in its own block (range 73–95%), up from **73%** before. The range also
  carries the ceiling's own noise: the 95% run is in block 1, whose ceiling was the second
  slowest. In blocks 2 and 5, whose `after` runs and ceiling passes saw no foreign VRAM above
  1.4 GiB, `after` reached 88–90%. #77 asked for "within about 10%", so it is met at the
  median, right at the edge.
- **Vectors:** all 31 runs wrote records byte-identical to the #65 serial path (`pool_workers=0`
  at `1a56bec`): `0` differing records and `0` errors. The real-weight GPU test
  `test_pipelined_ward_pooling_gives_the_serial_records` also passes. It now includes
  one-image batches, a broken file, and an input reordered so the batches run in another order.
- **What remains:** forward passes run about **8% slower** beside the CPU threads than alone.
  A CPU probe ties that to Python's global interpreter lock, not to CPU time (see Limiter).

## Workload

- **Images:** the #65 set. These are 24 photos drawn with `random.Random(65)` from the user's
  private photo folder, with selection hash `c5af8ff2…` (SHA-256 of the sorted per-file
  SHA-256s), the same as in `omnievie_ward_overlap_v1.md`. That is 173 MiB of JPEG/PNG in
  18 distinct pixel sizes. No file names are recorded.
- **Call timed:** `encode_image_bytes_with_records` on raw bytes, the call the indexer's GPU
  consumer makes for a window. File reads happen before the timed region.
- **Sides,** sharing one loaded bf16 model with the torch Gated DeltaNet path:
  - `before`: the backend at `1a56bec`, loaded from git under its own module name. This is
    the #65 pipelined path with `pool_workers=4`, plus the exact-size grouping fix in
    `1a56bec` (identical batches on this set). All decodes finish before the first forward,
    and preprocessing runs on the GPU thread under the model lock.
  - `after`: this change (`f940408`), with `pool_workers=4`.
    - One thread preprocesses batch N+1 while the GPU runs batch N.
    - A batch goes to preprocessing once its images are decoded and it is full.
  - `reference`: `1a56bec` with `pool_workers=0`, the serial path. Its first run is the byte
    reference for every other run.
  - `serial`: this change with `pool_workers=0`, run once.
- **Order:**
  - One reference run first.
  - 2 warm-ups per timed side, discarded.
  - 6 blocks of `before, after, after, before`, each followed by a forward-only ceiling pass.
  - The `serial` run, then a second reference run.
- **Ceiling:** each block's ceiling pass runs this change's batches of the window back to back
  on the GPU. The inputs are preprocessed beforehand, and nothing runs beside the forward
  passes. Each timed run is compared with the ceiling from its own block, under the same load.

## Result

| Side | Median images/s | Range | Share of block ceiling | Seconds outside forward | Forward inflation | GPU util |
|---|---:|---:|---:|---:|---:|---:|
| `before` | **1.85** | 1.48–2.03 | 73% (59–81%) | 2.92 | 1.04 | 69.9% |
| `after` | **2.26** | 1.85–2.32 | **90%** (73–95%) | 0.23 | 1.08 | 84.3% |

**Ceiling:** 2.50 images/s median (2.42–2.53 across blocks), 9.50–9.90 s per call.

**Forward inflation:** forward-pass seconds within a timed run, divided by the same batches'
seconds in that block's ceiling pass.

**Seconds outside forward:** wall time outside the forward passes. That is GPU idle time,
less any stall inside a forward pass.

Per-run seconds:
- `before`: 12.74, 11.85, 12.42, 14.92, 13.09, 13.34, 16.27, 12.82, 14.09, 12.68, 12.76, 13.12.
- `after`: 10.44, 10.64, 10.42, 10.36, 10.71, 10.84, 12.99, 12.42, 10.62, 10.84, 10.63, 10.58.

The overlap took the time outside forward passes from 2.9 s to 0.23 s per call. Part of the
time saved came back as slower forward passes: 1.08x against 1.04x before.

## Limiter

**Forward passes slow down beside the CPU threads.** The GDN forward is Python-heavy: it
dispatches many small kernels from the GPU thread. Preprocessing and decode now run during
the forward passes rather than between them, so they compete with it.

To tell CPU contention from contention for the global interpreter lock (GIL), a CPU-only probe
ran a loop of small torch ops standing in for that dispatch. It timed the loop alone, then
beside the real work in another thread, then beside the same work in another process. The
load was 56–71.

| Beside the loop | Loop time vs alone |
|---|---:|
| `document_images` on 6 photos, in a thread | 1.77x |
| the same, in another process | 1.25x |
| 4 threads decoding photos (`decode_upright_rgb`) | 1.60x |
| 4 processes decoding photos | 1.00x |

Most of the slowdown comes from sharing the GIL, not from CPU time. Moving decode and
preprocessing out of the process, or into code that releases the GIL, is what could close
the last 10%. `media-index#83` tracks that work. Video segments, which #77 also named, are
`media-index#84`.

Two more probes ran as scratch variants of this script. Same set, 8 timed runs per side,
load 32–165. Neither these probes nor the CPU probe above are kept in the repository; the
CPU probe's script and timings are posted on `media-index#83`.

- **Lowering the worker threads' OS priority** (Linux per-thread `nice 10`): no difference
  against `after` (`p = 0.96`). This is not adopted.
- **Decoding every image before the first forward,** as #65 did, with preprocessing still
  overlapped: 1.0 s per call slower than `after` (`p = 0.003`, blocks paired). Overlapping
  decode with the forward passes pays for itself despite the GIL.

## Load during the measurement

- **CPU:** the 1-minute load average ranged **76–168 on 32 cores** across the timed runs.
  About 15 agents' builds and tests share the machine. ABBA blocks spread drift over both sides,
  and the test permutes labels only within blocks.
- **GPU:** the benchmark held the shared GPU lock. Even so, 8 runs or ceiling passes saw more
  than 4 GiB of VRAM held by other processes, up to 7.4 GiB: 5 in block 4, 1 in block 3 (its
  ceiling pass) and 2 outside the timed blocks (the first reference run and the first
  `before` warm-up). The holder was not identified. Block 4's `after` runs still reached
  88–90% of its ceiling.
- **Block 3:** both sides ran slow there (`before` 16.27 s, `after` 12.99 and 12.42 s, or
  73–77% of its ceiling). Its `after` runs saw at most 2.3 GiB of foreign VRAM and its
  `before` runs at most 4.0 GiB, against 7.4 GiB in block 4. The cause was not identified.
- Peak allocated VRAM was 9,999.5 MiB. Torch used 16 intra-op threads.

## Reproduce

`$GPU_LOCK` is the host's shared GPU lock file.

```sh
HF_HUB_OFFLINE=1 flock "$GPU_LOCK" \
  ~/.cache/media-index/venvs/gpu-eval/bin/python -I evals/omnievie_preprocess_overlap.py \
  --image-dir /path/to/photos --count 24 --seed 65 --runs 12 \
  --out evals/results/omnievie_preprocess_overlap_v1
```

The run used `f940408` plus this script, committed right after it, with torch 2.10.0+cu130,
transformers 5.17.0, scipy 1.18.1, scikit-learn 1.9.1 and omnievie 1.0.0 on an RTX 5090. The raw runs are in
[`omnievie_preprocess_overlap_v1.json`](omnievie_preprocess_overlap_v1.json).
