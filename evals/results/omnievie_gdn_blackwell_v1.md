# OmniEVIE Gated DeltaNet on RTX 5090

[Issue #13](https://github.com/poipoi300/media-index/issues/13) records a historical
singleton-to-batch cosine of 0.992 for FLA on Triton 3.6 and 0.9996 for the Torch
implementation. This protocol tests whether a supported FLA stack preserves
batch consistency and improves indexing throughput or memory use. The two
arms compare the joint effect of FLA and causal-conv1d.

## Protocol fixed before running on the GPU

- **Model.** Tencent OmniEVIE-4B safetensors snapshot
  `5a23e3fef7af4c5938bb181eb5c6fbc7bf17e7b2`, SHA-256
  `4ae9745b6a403a593b47c4a48ca78d02ff16e9a495880154223875d578d2cc9a`.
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

## Partial ABBA results

**Four of eight planned blocks finished cleanly.** The accepted set is
blocks 0–3, with eight measured legs per arm and all 40 inputs completed
in every leg. One block 1 attempt was excluded after its monitor found an
unrelated CUDA context. Its replacement used the originally assigned order.
Block 4 stopped after its first leg when a new desktop graphics context
held 708 MiB. That leg is preserved and excluded from the table.

Observed items per second are shown as median (minimum–maximum). The
four-block sample is descriptive. It cannot support the preregistered
eight-block timing decision.

| Workload | Torch items/s | IEEE FLA items/s | Minimum mean-vector cosine |
| --- | ---: | ---: | ---: |
| Page | 1.372 (1.322–1.424) | 1.575 (1.262–1.726) | 0.997688 |
| Photo | 28.370 (21.386–32.997) | 40.851 (30.152–42.893) | 0.999306 |
| Text | 20.461 (19.771–20.937) | 31.016 (29.622–32.329) | 0.998976 |

Allocator and process values are maxima in MiB across the eight accepted
legs for each arm. The process peak is sampled every 200 ms, so it can
miss brief allocations. The warmed allocator carries cached blocks from
pages into the following photo and text workloads within a leg.

| Workload | Torch allocated / reserved / process | IEEE FLA allocated / reserved / process |
| --- | ---: | ---: |
| Page | 10,863.6 / 11,250 / 11,966 | 10,333.8 / 10,608 / 11,322 |
| Photo | 9,218.7 / 11,250 / 11,966 | 9,013.1 / 10,612 / 11,328 |
| Text | 10,267.3 / 11,250 / 11,966 | 9,544.1 / 10,612 / 11,328 |

Pages and text fell below the 0.999 mean-vector agreement floor in the
accepted blocks. The complete eight-block comparison and the separately
preregistered legacy Triton 3.6 replay are pending a GPU window.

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
