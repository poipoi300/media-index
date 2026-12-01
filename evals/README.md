# `media-index` Embedding Evaluations (`evals/`)

Reproducible benchmark harness for selecting and verifying `media-index` embedding
backends. Starts with the image-layout sub-gate (`poipoi300/media-index#6`) and is
structured so the full 4-modality bakeoff (`poipoi300/media-index#2`) extends the
same dataset split, deterministic 3D PCA evaluator, and hardware timing harness.

## Running the Image-Layout Sub-Gate (`#6`)

Using an environment with `torch`, `transformers`, and `scipy` installed (for
example `uv sync --extra gpu --extra eval` or a CUDA PyTorch virtualenv with
`scipy` for exact Mann-Whitney U permutation tests):

```sh
PYTHONPATH=src python evals/image_layout_eval.py
```

By default the script caches fastai's 10-class real-photograph `imagenette2-320`
dataset under `~/.cache/media-index/evals/imagenette2-320` (outside this git
repository), samples 500 stratified validation photos from `train/` and 500
disjoint held-out test photos from `val/` (verifying zero SHA-256 byte overlap),
and evaluates both FP32 and matched BF16 CPU/GPU configurations across:

1. `stub-visual-v1` (trivial RGB-patch baseline)
2. `google/siglip2-base-patch16-224` (`768D`, FP32 and matched BF16)
3. `google/siglip2-so400m-patch14-384` (`1152D`, matched BF16)
4. `Qwen/Qwen3-VL-Embedding-2B` (`2048D`, matched BF16)

To evaluate on your own labeled image folders (`<dir>/<class>/*.jpg` or
`<dir>/{train,val}/<class>/*.jpg`):

```sh
PYTHONPATH=src python evals/image_layout_eval.py --dataset-dir /path/to/labeled-photos
```

## Recorded Results

- Machine-readable JSON: [`results/image_layout_eval_v1.json`](results/image_layout_eval_v1.json)
- Summary report: [`results/image_layout_eval_v1.md`](results/image_layout_eval_v1.md)

## Extending for `media-index#2` (Full 4-Modality Bakeoff)

`#2` plugs multi-vector and 4-modality encoders (`tencent/OmniEVIE-4B` in 64D
`mu_avg`, 2048D mean-pool, and MUVERA FDE modes; `tencent/WeMM-Embedding-4B`;
`Ovis-Omni-Embedding-3B`) into `CandidateSpec` / `evaluate_split_quality` /
`benchmark_candidate_hardware` alongside screenshots, PDFs, audio, and video
queries, reusing the exact `viewer/docs/pca.md` deterministic float64 3D PCA
projection and RTX 5090 VRAM/latency protocol established here.
