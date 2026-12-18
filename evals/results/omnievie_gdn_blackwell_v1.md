# OmniEVIE Gated DeltaNet on RTX 5090

[Issue #13](https://github.com/poipoi300/media-index/issues/13) records a historical
singleton-to-batch cosine of 0.992 for FLA on Triton 3.6 and 0.9996 for the Torch
implementation. This protocol tests whether a supported FLA stack preserves
batch consistency and improves indexing throughput or memory use. The two
arms compare the joint effect of FLA and causal-conv1d.

## Protocol fixed before running on the GPU

- **Model.** Tencent OmniEVIE-4B safetensors snapshot
  `5a23e3fef7af4c5938bb181eb5c6fbc7bf17e7b2`. The weights have SHA-256
  `4ae9745b6a403a593b47c4a48ca78d02ff16e9a495880154223875d578d2cc9a`.
  The full snapshot manifest has SHA-256
  `30ca3b98ccfd132fbac7565703470aeecd32bb32061a23891538f1b1d5d1b54b`.
  The loader is [OmniEVIE 1.0.0](https://github.com/Tencent/OmniEVIE/tree/af998169e5c5edd50ab1f2b6aa21d2c47e21654a)
  (Apache-2.0). Run offline with the cached model, processor, and query gate
  from that snapshot. Both arms use BF16, the same FlashAttention 2 dense
  attention, a batch cap of 8, and the 16 GiB indexing configuration.
- **Inputs.** Use the first eight pages in the most common page geometry and
  the first 16 photos and 16 texts from the cached
  [public bakeoff](../README.md#media-index2-live-gpu-bakeoff-pre-registered-2026-12-04).
  The original dataset JSON on the evaluation host has SHA-256
  `46b71b1f33dc0cacc64fd7f3c07ed35ae86078690746befa65e29bd8ef7b3b33`.
  The pages are 1700 × 2200. The input sample manifest records ordered item
  IDs and content hashes. These measurements cover OmniEVIE only. The WeMM
  bakeoff loader executes custom model code, which requires its own qualification.
- **Correctness.** The FLA run must execute the native Gated DeltaNet and
  causal-conv1d CUDA kernels on BF16 text and photos. Keep the real-weight
  GPU suite's existing FP32 padding, BF16 retrieval, localization, and VRAM
  assertions, including the known strict xfail. Unexpected skips invalidate
  acceptance. Record legacy singleton-to-batch token cosine against Torch
  2.10/CUDA 13.0 with Triton 3.6, FLA 0.6.1, and Torch causal convolution.
  Compare the modern matched arms using the minimum cosine of aligned
  per-item normalized mean vectors for each workload, with a 0.999 floor.
- **Timing and memory.** Shuffle four Torch–FLA–FLA–Torch and four reverse
  blocks with seed `20261216`. Use a new process per leg, two warm-ups per
  kind, and a synchronized indexing call including pooling and packing.
  Decode inputs and profile dispatch outside the timed window. Record the
  realized batch sizes, allocator peaks, and 200 ms process VRAM samples.
  The effect estimate is the geometric mean of the eight block throughput
  ratios. Use the two-sided randomization test over all 70 balanced schedules.
  Keep failed or contaminated trials and require all eight clean blocks for
  a decisive comparison.
- **Decision.** Pages are the primary throughput workload because they
  dominate indexing time in the original comparison. Report photos and text
  individually as secondary results. The observed targets are at least 10%
  more page throughput or 1 GiB less page peak allocated memory, with no
  workload more than 5% slower or using 256 MiB more peak reserved memory.
  These observed guardrails do not establish statistical noninferiority.
  Default promotion also requires held-out retrieval with existing Torch-built
  indexes. The trial uses an isolated optional environment.

## Live acceptance

On the RTX 5090 with driver `620.85.02`, the default-precision FLA suite
finished with **6 passed, 3 failed, and 1 expected failure**. The BF16
retrieval test traced both native CUDA kernels on real text and photos. The
mixed-page memory probe and the positive control for padding leakage passed.

| Existing check | FLA with causal-conv1d | Matched Torch control |
| --- | --- | --- |
| FP32 right-padded text, maximum batch-to-singleton absolute difference below 0.0001 | 0.00201336 | Passed |
| FP32 same-geometry images, minimum batch-to-singleton token cosine above 0.9999 | 0.99987316 | Passed |
| BF16 Denmark table, top localization centered on the DK row | Center at (0.404, 0.105), above the annotated row at y = 0.396–0.426 | Passed |

The control used the same Torch 2.15.0, Transformers 5.24.1, weights, and
dense attention. Its three targeted tests passed. This isolates the
regressions to the joint FLA and causal-conv1d configuration at package
default precision.

Before any timed leg, a native FLA diagnostic set `FLA_TRIL_PRECISION=ieee`
and `TRITON_F32_DEFAULT=ieee`. All three former failures and the BF16
retrieval and dispatch check passed. The explicit FLA test mode uses those
precision settings by default. The documented ABBA invocation fixes them
in both arms and records the effective settings in each result. This compares the
validated IEEE FLA and causal-conv1d configuration against Torch. The
correctness thresholds and production default remain in effect.

The complete suite then passed with **9 passed, 1 expected failure, and
zero skips** in 72.28 seconds. Both precision variables were unset before
launching pytest so the run verified the selector's own default behavior.
The existing FDA localization xfail remained in place, and the FP32,
BF16, localization, and mixed-page VRAM checks all ran.

## ABBA results

**All eight planned blocks finished cleanly**, with 16 legs per arm and
all 40 inputs completed in each leg. The effective batch shapes matched
across arms. Each leg used four 2-page forwards, eight photo forwards
with 1–6 photos each, and two 8-window text forwards. Every measured leg
passed its untimed dispatch and coverage checks. The locked GPU preflights
recorded 30,337–30,410 MiB free and 0–14% device utilization.

Three measured attempts were excluded in full. Block 1 saw an unadmitted
CUDA context. A new 708 MiB desktop context appeared in all three timed
workloads of block 4's first leg and failed admission for the next leg.
Block 7 saw a 518 MiB CUDA context from a separate `ffmpeg`
process during the third leg's page measurement. Each replacement reused
the assigned order. Two GUI-lock conflicts stopped launches before any
measured leg. Accepted block 1 saw two 9 MiB contexts in one pre-model
baseline, with neither present in timed samples.

Rates are medians with observed minima and maxima. The paired ratio uses
the geometric mean across blocks. Its range shows the observed block
ratios. The exact p-value tests the 70 balanced assignments. Pages were the
preregistered primary workload. Photo and text comparisons are descriptive
secondary results.

| Workload | Torch items/s | IEEE FLA items/s | FLA/Torch paired ratio (block range) | Exact two-sided p | Minimum mean-vector cosine |
| --- | --- | --- | --- | --- | --- |
| Page | 1.409 (1.226–1.540) | 1.635 (1.262–1.798) | 1.139 (1.027–1.263) | 0.0286 | 0.997688 |
| Photo | 31.443 (21.386–36.518) | 41.611 (20.463–46.277) | 1.289 (0.817–1.918) | 0.0286 | 0.999306 |
| Text | 21.561 (19.771–23.211) | 32.089 (29.622–34.643) | 1.495 (1.453–1.568) | 0.0286 | 0.998976 |

The table below reports maxima in MiB across the 16 legs for each arm.
Process VRAM was sampled every 200 ms and can miss brief allocations.
The warmed allocator carries cached blocks from pages into the following
photo and text workloads within a leg.

| Workload | Torch allocated / reserved / process | IEEE FLA allocated / reserved / process |
| --- | --- | --- |
| Page | 10,863.6 / 11,250 / 11,966 | 10,333.8 / 10,608 / 11,322 |
| Photo | 9,218.7 / 11,250 / 11,966 | 9,013.1 / 10,612 / 11,328 |
| Text | 10,267.3 / 11,250 / 11,966 | 9,544.1 / 10,612 / 11,328 |

The primary page throughput gain was **13.9%**. Peak page allocation
fell by 529.8 MiB, below the alternative 1 GiB target. Each paired workload
estimate met the observed slowdown and reserved-memory guardrails, although
one photo block was 18.3% slower. Pages and text failed the 0.999
mean-vector agreement floor. The daemon keeps its Torch default. Held-out
retrieval against existing Torch-built indexes was outside this comparison.

The per-leg measurements, realized batch shapes, and preregistered conditions
are in the [results JSON](omnievie_gdn_blackwell_v1.json).

## Legacy Triton 3.6 control

Both arms completed on Torch `2.10.0+cu130`, Triton `3.6.0`,
Transformers `5.17.0`, and FlashAttention `2.8.3`. A BF16 text trace
confirmed native Gated DeltaNet for FLA `0.6.1` and reference Gated
DeltaNet for Torch. Both used the Torch causal convolution. FLA emitted
its Blackwell minimum-version warning during import.

For each arm, encode the same 40 inputs at batch caps of 1 and 8. Compute
cosine between each aligned pair of token vectors, including only visual
tokens for images and unpadded tokens for text. Each arm completed the same
forward shapes at each respective cap. Realized multi-item batches used
two pages, up to six photos, and eight text items.

| Workload | Aligned tokens | Torch mean / 1st percentile / min | FLA mean / 1st percentile / min |
| --- | ---: | ---: | ---: |
| Page | 29,256 | 0.955131 / 0.220678 / -0.201345 | 0.955148 / 0.212500 / -0.202922 |
| Photo | 2,880 | 0.985872 / 0.416256 / -0.008972 | 0.986272 / 0.488507 / -0.001870 |
| Text | 6,122 | 0.998897 / 0.986255 / 0.513542 | 0.998219 / 0.985679 / 0.352385 |

In this sample, FLA had slightly lower mean text agreement. Visual
lower-tail agreement was poor in both legacy arms. This replay could not
reproduce the issue's historical 0.992 and 0.9996 figures because they used
a different probe and reduction. [`media-index#67`](omnievie_batch_parity_v1.md)
traced them to one 29-token sentence repeated in an unpadded batch, reduced
to its minimum per-token cosine. It reproduced both those figures and this
table on the same environments and checkpoint. The historical replay
used token-level singleton-to-batch cosine. The modern ABBA table
measures agreement of per-item mean vectors at matched batch shapes.

The legacy Torch and FLA arms peaked at 12,902 and 11,504 MiB of sampled
process VRAM across the complete replay, including loading and tracing.
These peaks use a different measurement window from the modern table.

## Reproduction

Build a separate Python 3.12 environment with `UV_PROJECT_ENVIRONMENT`
pointing at its directory and `uv sync --locked --extra gpu --extra eval`.
The comparison uses PyTorch `2.15.0+cu132`, Triton `3.9.0`, Transformers
`5.24.1`, FLA `0.6.1`, `causal-conv1d` `1.7.0`, and FlashAttention 2
`2.8.3.post2`. Install `flash-linear-attention[cuda]==0.6.1` and
`sentence-transformers==6.3.0` under the project's exported constraints.
The [historical GPU environment](../README.md#gpu-environment-rtx-5090-sm-120)
is used for the legacy replay.

Build the two native extensions against that exact PyTorch wheel and CUDA
13.2 using GCC 15, `wheel==0.48.0`, `ninja==1.13.2`, and up to four jobs.
The release source archives are
`causal_conv1d-1.7.0.tar.gz` (SHA-256
`3202758494eaa7b597ce1c282dfa188889506bfcb92cad3c407d26736bfcd32b`) and
`flash_attn-2.8.3.post2.tar.gz` (SHA-256
`d0f9f0b08a986cdeadbffcf5ec8b3a8f514366c68ad1853d3ab061bc83cc340b`).
Set `CUDA_HOME` to the matching toolkit, `MAX_JOBS=4`,
`CAUSAL_CONV1D_FORCE_BUILD=TRUE`, `FLASH_ATTENTION_FORCE_BUILD=TRUE`,
`FLASH_ATTN_CUDA_ARCHS=120`, and `NVCC_THREADS=1`. In FlashAttention's CUDA
build configuration, set both its host and device flags to `-std=c++20`
for PyTorch's headers. Build with `python setup.py bdist_wheel` from each
verified source directory in the test environment. Install the resulting
wheels and OmniEVIE `af99816` in that environment. Record the resolved
package hashes and the build toolchain alongside the run.

On the evaluation host, the extensions built with CUDA `13.2.86` and GCC
`15.2.1`. Both binaries contained `sm_120` GPU code and imported with the
locked PyTorch wheel. The first FlashAttention build failed because its
CUDA build flags still selected C++17. The C++20 build succeeded.

| Locally built wheel | SHA-256 |
| --- | --- |
| causal-conv1d 1.7.0 | `6c9e6aa5642db2d164c29b81c595d38521817fbecb3248e81477ed4d3ab8f82d` |
| FlashAttention 2.8.3.post2 | `52d0dfebbfa671a451dd840acf6de189c33ed51b67f3b6b861a11e1a0d61a494` |
| OmniEVIE 1.0.0 | `cf32f59b9d49e8ec9591c641587df84b2d8b9a3bdcdb5bd0171659481eb653fc` |

Keep the allocator, model, and dependencies identical in both arms. In a
serialized GPU window use a new run directory. Run only one block at a time.

```sh
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO MEDIA_INDEX_GPU_TESTS=1
export MEDIA_INDEX_OMNIEVIE_MODEL_PATH="$SNAPSHOT"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
env -u FLA_TRIL_PRECISION -u TRITON_F32_DEFAULT \
    python -m pytest -q -rxXs tests/test_omnievie_gpu.py --gdn-kernel fla
export FLA_TRIL_PRECISION=ieee TRITON_F32_DEFAULT=ieee
python evals/omnievie_gdn.py --dataset "$DATASET" --snapshot "$SNAPSHOT" \
    --run-dir "$RUN_DIR" --block 0
# Repeat for the remaining blocks, 1 through 7.
python evals/omnievie_gdn.py --summarize "$RUN_DIR"
```
