# OmniEVIE-4B Ward Pooling Overlapped with GPU Encoding (`media-index#65`)

- **Verdict:** **pipelined faster.** Throughput went from **1.44 to 1.90 images/s**, a **1.32x**
  median speedup (7 timed runs per side, two-sided Mann-Whitney permutation `p = 0.0006`).
  The two sides' run ranges do not overlap.
- **Vectors:** all 18 runs (warm-ups included) wrote records byte-identical to the first serial
  run: `0` differing records and `0` errors. Two further checks cover the same property: a
  real-weight GPU test (`test_pipelined_ward_pooling_gives_the_serial_records`) and a CPU test
  that runs the official pooling on worker threads at 1 and 4 torch threads. That test
  needs `omnievie`, so it ran in the GPU venv; the default test env skips it.
- **Share of the GPU-bound ceiling:** throughput rose from **57% to 75%** of the forward-only
  rate (2.52 images/s on this set).

## Workload

- **Images:** 24 photos drawn with `random.Random(65)` from the image files of the user's
  private photo folder. These are the issue's real images, not public stand-ins. The record
  keeps no file names, only the selection hash `c5af8ff2…` (SHA-256 of the sorted per-file
  SHA-256s).
- **Size:** 173 MiB of JPEG/PNG, 18 distinct pixel sizes from 556x367 to 8742x11656. Sixteen
  images reach about 4,000 visual tokens (`max_image_tokens=4096`); the smallest has 187. At
  the default 12 GiB budget every image runs one per forward pass.
- **Call timed:** the call the indexer's GPU consumer makes for a window,
  `encode_image_bytes_with_records` on raw bytes. It covers decode, preprocessing, the GPU
  forward pass, ST-HAC Ward pooling and int8 packing. File reads happen before the timed
  region, as the indexer's DataLoader runs them ahead of the GPU.
- **Sides:** both share one loaded bf16 model with the torch Gated DeltaNet path
  (`--gdn-kernel torch`).
  - `serial`: `pool_workers=0`, the pre-#65 path. Decode and pooling run on the calling thread.
  - `pipelined`: `pool_workers=4`. Decode runs on 4 threads before the first forward pass;
    each batch's pooling runs while the GPU encodes the next batch.
- **Order:** 2 warm-up runs per side were discarded, then the runs went in ABBA order.

## Result

| Side | Median images/s | Range | Median s/run | GPU util (mean) | CPU/wall |
|---|---:|---:|---:|---:|---:|
| `serial` | **1.44** | 1.17–1.47 | 16.65 | 52.7% | 1.64 |
| `pipelined` | **1.90** | 1.65–1.97 | 12.66 | 68.4% | 1.68 |

Per-run seconds, serial: 17.36, 16.96, 20.54, 16.65, 16.29, 16.32, 16.59. Pipelined: 12.36,
12.66, 14.54, 13.65, 12.19, 13.27, 12.50.

## Limiter

One instrumented serial pass, run warm after the timed runs, split the time per image:

| Stage | s/image | Where it runs after #65 |
|---|---:|---|
| GPU forward (`model._run`) | 0.397 | calling thread, under the model lock |
| Ward pooling (`pooling.image`) | 0.147 | worker threads, overlapped with the next forward |
| Decode (`decode_upright_rgb`) | 0.093 | 4 worker threads, before the first forward |
| Preprocessing (`document_images`) | 0.053 | calling thread, under the model lock |

The decode figure includes one redundant full-image RGB copy that this pass made and the
script no longer makes, so true decode time is a little lower.

- **Serial side.** The stages add up to 0.69 s/image, or 1.45 images/s. The timed serial
  median is 1.44, so the breakdown accounts for the whole run.
- **Ceiling with this design.** Forward plus preprocessing still run in series: 0.45 s/image,
  or 2.22 images/s. The pipelined side reaches 85% of that.
- **What makes up the rest.** Each 24-image call still has some work that doesn't overlap the
  GPU:
  - parallel decode before the first forward, about 0.6 s at 4 threads;
  - the last image's Ward pooling, about 0.15 s.

  The remaining ~1.15 s per call is unexplained, about 9% of the run. The likely cause is CPU
  contention on the forward pass's Python-heavy torch GDN dispatch at a load of 57–134. No
  profiler ran in a timed run, so that cause is not confirmed.
- **Next limiter.** Preprocessing under the model lock is the largest serial stage left beside
  the forward pass. Overlapping it needs the processor and tokenizer state to stop sharing the
  model lock, because the text path changes the tokenizer's `padding_side` under that lock.
  That work is `media-index#77`.

## Load during the measurement

- **CPU:** the machine is shared with about 15 agents' builds and tests. The 1-minute load
  average ranged **57–134 on 32 cores** across the timed runs.
  - Timed runs 3–5 slowed while the load climbed from 83 to 134 (serial 20.5 s, pipelined 14.5
    and 13.7 s). Later runs at loads of 92–134 were back to their usual times.
  - ABBA order spreads that drift over both sides, but it widens the ranges. Absolute rates on
    a quiet machine may differ from these.
- **GPU:** the benchmark held the shared GPU lock. Other processes held at most 1,943 MiB of
  VRAM (desktop apps); no run saw foreign use above 4 GiB. Peak allocated VRAM was 9,999.5 MiB.

## Reproduce

`$GPU_LOCK` is the host's shared GPU lock file.

```sh
HF_HUB_OFFLINE=1 flock "$GPU_LOCK" \
  ~/.cache/media-index/venvs/gpu-eval/bin/python -I evals/omnievie_ward_overlap.py \
  --image-dir /path/to/photos --count 24 --seed 65 --out evals/results/omnievie_ward_overlap_v1
```

This ran on the #65 working tree on top of `b0c0b2c`, with torch 2.10.0+cu130, transformers
5.17.0, scipy 1.18.1, scikit-learn 1.9.1 and omnievie 1.0.0 on an RTX 5090. The raw runs are in
[`omnievie_ward_overlap_v1.json`](omnievie_ward_overlap_v1.json).
