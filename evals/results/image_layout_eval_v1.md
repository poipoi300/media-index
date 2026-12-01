# Image-Layout PCA Evaluation & CPU/GPU Latency Benchmark (`media-index#6`)

## Selection Protocol & Environment
- **Dataset:** `imagenette2-320` (500 validation images across 10 classes from `train/`, 500 disjoint held-out test images from `val/`, 0 duplicate byte overlaps, seed `42`).
- **Hardware benchmark workload:** Stratified 32-image sample spanning 10/10 classes (batch-4 spans 4 distinct classes), plus a full production chunk of `2048x2048` square images hitting Qwen3-VL's exact 1024-visual-token cap for peak VRAM calibration.
- **Primary selection objective (validation only):** 5-fold stratified 3D PCA k-NN example-aggregated accuracy (`k=5`, exact float64 thin SVD matching `viewer/docs/pca.md`, fitted on training folds only). Held-out test metrics are reported only after selection.
- **Operational gates:** 0 validation/hardware errors, verified GPU execution with finite calibrated peak VRAM `<= 8192 MiB`, verified `unload_gpu()` reclamation (`<= 1 MiB` Torch post-unload and NVML gating `required`), finite GPU vs CPU image & text min cosine `>= 0.999`, and finite warm in-memory CPU batch-1 median latency `<= 500 ms/image`.
- **Minimum worthwhile gap for a heavier/slower configuration:** `+2.00 pp` (`200` bps) on validation 3D PCA k-NN accuracy.
- **Hardware:** `NVIDIA GeForce RTX 5090` (driver `620.70.06`), `32` CPU cores / `16` PyTorch CPU threads (host load avg `[22.41, 26.74, 23.55]`; GPU vs CPU runs interleaved ABBA to share host noise), PyTorch `2.15.0+cu132`, Transformers `5.23.0`.

## Selection Decision
- **Winner:** `google/siglip2-so400m-patch14-384` (`siglip2-so400m-patch14-384-bf16`, `gpu=bfloat16`, `cpu=bfloat16`), calibrated `peak_vram_mib = 3840 MiB`.
- **Statistical qualification (provisional):** `siglip2-so400m-patch14-384-bf16` cleared the point-estimate `+2.00 pp` validation rule over `siglip2-base-patch16-224-bf16`, but paired 5-fold validation deltas were `[1.0, 2.0, -1.0, 6.0, 2.0]` pp (crossing zero). Treat the heavier default as provisional pending a prospectively sized paired confirmation on the target catalog in `poipoi300/media-index#2`; `siglip2-base-patch16-224-bf16` remains selectable via `--model`.

## Quality Comparison - Validation Split (Model Selection)

| Candidate | Dtypes (GPU/CPU) | Dim | Val 3D PCA k-NN (overall, fold std [range]) | Val 3D Silhouette | Val Full-D k-NN | Val Zero-Shot Top-1 | Val T2I MRR | Gates |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `stub-visual-v1` | -/fp32 | 64 | 16.6% +/- 2.5% [13.0-19.0%] | -0.144 +/- 0.014 | 22.6% | 8.0% | 0.191 | trivial baseline (reference only) |
| `siglip2-base-patch16-224-fp32` | float32/float32 | 768 | 91.2% +/- 2.5% [87.0-93.0%] | 0.388 +/- 0.029 | 99.2% | 100.0% | 1.000 | PASS |
| `siglip2-base-patch16-224-bf16` | bfloat16/bfloat16 | 768 | 91.4% +/- 2.6% [87.0-93.0%] | 0.386 +/- 0.027 | 99.2% | 100.0% | 1.000 | PASS |
| `siglip2-so400m-patch14-384-bf16` | bfloat16/bfloat16 | 1152 | 93.4% +/- 1.5% [92.0-95.0%] | 0.428 +/- 0.033 | 99.8% | 99.8% | 1.000 | PASS |
| `qwen3-vl-embedding-2b-bf16` | bfloat16/bfloat16 | 2048 | 94.2% +/- 1.5% [92.0-96.0%] | 0.441 +/- 0.021 | 99.6% | 99.8% | 1.000 | GPU/CPU image min cosine 0.9980467557907104 < 0.999 |

## Final Quality - Untouched Held-Out Test Split

| Candidate | Errors | Test 3D PCA k-NN (overall, fold std [range]) | Test 3D Silhouette | Test Full-D k-NN | Test Zero-Shot Top-1 | Test T2I Hit@1 / Hit@5 / P@10 / R@10 / MRR | 3D PCA Expl. Var |
|---|---:|---:|---:|---:|---:|---:|---:|
| `stub-visual-v1` | 0/500 | 19.4% +/- 3.0% [16.0-24.0%] | -0.166 +/- 0.026 | 21.6% | 8.4% | 0.10 / 0.30 / 0.08 / 0.02 / 0.231 | 63.7% |
| `siglip2-base-patch16-224-fp32` | 0/500 | 90.2% +/- 5.5% [83.0-97.0%] | 0.351 +/- 0.064 | 98.4% | 99.0% | 1.00 / 1.00 / 1.00 / 0.20 / 1.000 | 20.6% |
| `siglip2-base-patch16-224-bf16` | 0/500 | 90.4% +/- 5.5% [83.0-97.0%] | 0.348 +/- 0.064 | 98.4% | 99.0% | 1.00 / 1.00 / 1.00 / 0.20 / 1.000 | 20.6% |
| `siglip2-so400m-patch14-384-bf16` | 0/500 | 89.8% +/- 2.2% [87.0-92.0%] | 0.384 +/- 0.039 | 99.8% | 99.8% | 1.00 / 1.00 / 1.00 / 0.20 / 1.000 | 19.5% |
| `qwen3-vl-embedding-2b-bf16` | 0/500 | 95.0% +/- 2.3% [93.0-99.0%] | 0.481 +/- 0.033 | 99.4% | 99.8% | 1.00 / 1.00 / 1.00 / 0.20 / 1.000 | 21.5% |

## RTX 5090 VRAM, Throughput, Warm CPU Fallback Latency & GPU/CPU Agreement

Timed runs: `n=7` per side after `2` discarded warmups; GPU vs warm in-memory CPU runs interleaved in ABBA order (image bytes already in memory, CPU weights warm in host RAM) with `torch.cuda.synchronize()` before every GPU clock read and exact two-sided Mann-Whitney U permutation tests. NVML values are per-PID post-encode and post-unload snapshots; Torch Alloc/Reserved are CUDA peak watermarks.

| Candidate | Torch Peak Alloc / Res / NVML Snap (MiB) | Rec. Budget (MiB) | GPU Batch-32 (img/s) | Batch-4 GPU -> Warm CPU (ms/img, p) | Batch-1 GPU -> Warm CPU (ms/img, p) | GPU/CPU Min Cos (img / txt) | CPU Batch-1 Limiter |
|---|---:|---:|---:|---:|---:|---:|---|
| `stub-visual-v1` | 0 / 0 / 0 | 0 | CPU-only (1606 img/s) | CPU 0.58 [0.57-0.61] | CPU 0.56 [0.55-0.57] | n/a | `pillow_resize_and_numpy_patch_stats` |
| `siglip2-base-patch16-224-fp32` | 1671 / 1822 / 2522 | 2816 | 591.2 [569.6-605.4] | 2.75 -> 40.91 (p=0.000583) | 5.60 -> 52.32 (p=0.000583) | 0.999998 / 1.000000 | `forward_ms` (97.2%) |
| `siglip2-base-patch16-224-bf16` | 859 / 922 / 1624 | 2048 | 880.9 [604.4-897.7] | 1.70 -> 14.60 (p=0.000583) | 3.63 -> 20.53 (p=0.000583) | 0.999196 / 0.999911 | `forward_ms` (95.1%) |
| `siglip2-so400m-patch14-384-bf16` | 2513 / 2644 / 3346 | 3840 | 175.2 [162.1-177.1] | 6.82 -> 269.21 (p=0.000583) | 9.59 -> 269.79 (p=0.000583) | 0.999723 / 0.999927 | `forward_ms` (99.3%) |
| `qwen3-vl-embedding-2b-bf16` | 5916 / 6194 / 6900 | 7168 | 99.2 [60.2-102.2] | 11.98 -> 318.24 (p=0.000583) | 21.62 -> 351.72 (p=0.000583) | 0.998047 / 0.999655 | `forward_ms` (99.1%) |

